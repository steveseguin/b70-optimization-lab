#pragma once
// shared/xe2_gemv.hpp — Unified High-Bandwidth Strict-IEEE Xe2 SYCL GEMV/GEMM Core:
//   1. Decode (M=1): Barrier-free Gemv1R (R=4 rows/SG) for Q8_0/Q4_0/Q5_0/IQ4_NL/NVFP4/F16/BF16/F32
//      and SLM-tiled R=2 rows/SG for 256-elem superblocks (Q4_K/Q5_K/IQ4_XS/Q6_K).
//   2. Xe2 XMX DPAS Exact-Split Prefill & Wide-Batch GEMM (M >= 8) for Q8_0 / BF16 / F16 / NVFP4 / Q4_K / Q5_K / Q6_K:
//      uses sycl::ext::oneapi::experimental::matrix::joint_matrix (8x16 x 16x16 -> 8x16) with
//      exact 3-part FP32->BF16 split (bf16_split3, matching inkling2/src/xmx_dense.hpp bit-for-bit),
//      WG-shared double-buffered A-tile SLM, and M_TILE = 8 / 16 / 32 weight reuse.
//   3. Batched SIMD16 Weight-Reusing GEMM fallback (M=2..7 or K-quants).
//   4. Fused 3D MoE Expert GEMV/GEMM (Gate+Up+GeGLU/SwiGLU & Deterministic Weighted Down-Reduce).
//   5. GPU Embedding Lookup (with optional scale) & Deterministic Argmax.
#include "gguf.hpp"
#include <string_view>

#ifndef B70_SHARED_HOST_ONLY
#include "device.hpp"
#include "xe2_xebit4.hpp"
#include "xe2_gguf_moe_fast.hpp"
#include "xe2_iquant_gguf.hpp"
#include "iquant_lut_cache.hpp"
#include "iq3s_gu_stats_sink.hpp"
#include "kernel_plan_config.hpp"
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <cmath>
#include <cstdint>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <vector>
#endif

namespace b70 {

#ifndef B70_SHARED_HOST_ONLY
constexpr int B70_SG = 16;
constexpr int B70_WG_ROWS = 16;

// Fast 2-byte-aligned 16-bit & 32-bit loads for Q8_0 (34B) / Q6_K (210B) blocks.
// Note: rd_u32_a2 requires ptr to be 2B-aligned, W to be 4B-aligned, and +2B past ptr+3 in-bounds
// (guaranteed for Q6_K ql[0..127] and qh[0..63] inside 210B blocks since sc[16]+d[2] follow).
inline uint16_t rd_u16_a2(const uint8_t* ptr) {
    return *reinterpret_cast<const uint16_t*>(ptr);
}

inline uint32_t rd_u32_a2(const uint8_t* ptr) {
    uintptr_t a = reinterpret_cast<uintptr_t>(ptr);
    const uint32_t* p4 = reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3));
    if ((a & 2u) == 0u) return p4[0];
    return (p4[0] >> 16) | (p4[1] << 16);
}

// -----------------------------------------------------------------------------
// 0. Load-Time Planar Q8_0 Repacking (Q8_0 -> GGML_Q8_0_P, 0 extra VRAM, lossless!)
//    Layout: [N, K] contiguous int8 qs at offset 0 (64B+ row-aligned for K%64==0),
//            followed by [N, K/32] contiguous uint16 fp16 scales at offset N*K.
//    Enables 64B coalesced uint32_t weight loads (2 blocks/load) + 16-block scale broadcasts!
// -----------------------------------------------------------------------------
struct RepackQ8ToPlanarKernel {
    const uint8_t* src_q8;
    uint8_t* dst_planar;
    int N, K, n_blocks;
    size_t total_blocks;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const size_t blk_idx = static_cast<size_t>(it.get_group(0)) * 8u
                             + static_cast<size_t>(sg.get_group_linear_id());
        if (blk_idx >= total_blocks) return;
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const size_t row = blk_idx / static_cast<size_t>(n_blocks);
        const size_t b   = blk_idx % static_cast<size_t>(n_blocks);
        const uint8_t* sblk = src_q8 + blk_idx * 34u;
        uint16_t* dst_q16 = reinterpret_cast<uint16_t*>(dst_planar + row * static_cast<size_t>(K) + b * 32u);
        dst_q16[lane] = reinterpret_cast<const uint16_t*>(sblk + 2)[lane];
        if (lane == 0) {
            uint16_t* dst_d = reinterpret_cast<uint16_t*>(dst_planar + static_cast<size_t>(N) * static_cast<size_t>(K));
            dst_d[blk_idx] = rd_u16_a2(sblk);
        }
    }
};

inline void launch_repack_q8_0_to_planar(
    sycl::queue& q, const uint8_t* src_q8, uint8_t* dst_planar, int N, int K
) {
    const int n_blocks = K / 32;
    const size_t total_blocks = static_cast<size_t>(N) * static_cast<size_t>(n_blocks);
    constexpr size_t WG_SG = 8;
    const size_t num_wgs = (total_blocks + WG_SG - 1) / WG_SG;
    q.parallel_for(
        sycl::nd_range<1>(num_wgs * WG_SG * B70_SG, WG_SG * B70_SG),
        RepackQ8ToPlanarKernel{src_q8, dst_planar, N, K, n_blocks, total_blocks}
    );
}

inline void repack_q8_0_dev_weight(DeviceContext& dev, DevWeight& w, uint8_t*& tmp_buf, size_t& tmp_cap) {
    if (!w.ptr || w.type != GGML_Q8_0 || w.n_experts != 1 || w.N <= 0 || w.K <= 0 || (w.K % 64) != 0) return;
    if (w.nbytes > tmp_cap) {
        if (!vram_alloc_fits(dev.vram_limit(), dev.total_vram_bytes, w.nbytes)) return;
        if (tmp_buf) { dev.q.wait(); sycl::free(tmp_buf, dev.ctx); tmp_buf = nullptr; tmp_cap = 0; }
        tmp_buf = sycl::malloc_device<uint8_t>(w.nbytes, dev.dev, dev.ctx);
        if (!tmp_buf) return; // gracefully fall back to un-repacked Q8_0 if near VRAM cap
        tmp_cap = w.nbytes;
    }
    launch_repack_q8_0_to_planar(dev.q, w.ptr, tmp_buf, w.N, w.K);
    dev.q.memcpy(w.ptr, tmp_buf, w.nbytes);
    dev.q.wait();
    w.type = GGML_Q8_0_P;
}

// -----------------------------------------------------------------------------
// 0b. Load-Time In-Place Planar K-Quant Repacking (0 B extra permanent VRAM, lossless!)
//     Works identically for 2D weights (lm_head, TP row/col slices) AND 3D MoE experts
//     (TP=1, TP=2, TP=4 n_ff/EP slices)! Every plane is 16B+ aligned for coalesced uint4 loads!
//       - GGML_Q6_K_P (210 B/blk): [B_exp, 128B ql | 64B qh | 16B sc | 2B d]
//       - GGML_Q5_K_P (176 B/blk): [B_exp, 128B qs | 32B qh | 16B hdr]
//       - GGML_Q4_K_P (144 B/blk): [B_exp, 128B qs | 16B hdr]
// -----------------------------------------------------------------------------
struct RepackQ6KToPlanarKernel {
    const uint8_t* src;
    uint8_t* dst;
    size_t b_per_exp;
    size_t exp_bytes;
    size_t total_blocks;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const size_t gblk = static_cast<size_t>(it.get_group(0)) * 8u
                          + static_cast<size_t>(sg.get_group_linear_id());
        if (gblk >= total_blocks) return;
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const size_t e = gblk / b_per_exp;
        const size_t b = gblk % b_per_exp;
        const uint8_t* sblk = src + e * exp_bytes + b * 210u;
        uint8_t* dexp       = dst + e * exp_bytes;
        // ql: 128B = 16 lanes x 8B (4 x u16 safe for 2B-aligned src)
        uint16_t* d_ql = reinterpret_cast<uint16_t*>(dexp + b * 128u);
        const uint16_t* s_ql = reinterpret_cast<const uint16_t*>(sblk);
        d_ql[lane * 4 + 0] = s_ql[lane * 4 + 0];
        d_ql[lane * 4 + 1] = s_ql[lane * 4 + 1];
        d_ql[lane * 4 + 2] = s_ql[lane * 4 + 2];
        d_ql[lane * 4 + 3] = s_ql[lane * 4 + 3];
        // qh: 64B = 16 lanes x 4B (2 x u16 safe for 2B-aligned src)
        uint16_t* d_qh = reinterpret_cast<uint16_t*>(dexp + b_per_exp * 128u + b * 64u);
        const uint16_t* s_qh = reinterpret_cast<const uint16_t*>(sblk + 128u);
        d_qh[lane * 2 + 0] = s_qh[lane * 2 + 0];
        d_qh[lane * 2 + 1] = s_qh[lane * 2 + 1];
        // sc: 16B = 16 lanes x 1B
        dexp[b_per_exp * 192u + b * 16u + static_cast<size_t>(lane)] = sblk[192u + static_cast<size_t>(lane)];
        // d: 2B
        if (lane == 0) {
            uint16_t* d_d = reinterpret_cast<uint16_t*>(dexp + b_per_exp * 208u);
            d_d[b] = rd_u16_a2(sblk + 208u);
        }
    }
};

struct RepackQ5KToPlanarKernel {
    const uint8_t* src;
    uint8_t* dst;
    size_t b_per_exp;
    size_t exp_bytes;
    size_t total_blocks;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const size_t gblk = static_cast<size_t>(it.get_group(0)) * 8u
                          + static_cast<size_t>(sg.get_group_linear_id());
        if (gblk >= total_blocks) return;
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const size_t e = gblk / b_per_exp;
        const size_t b = gblk % b_per_exp;
        const uint8_t* sblk = src + e * exp_bytes + b * 176u;
        uint8_t* dexp       = dst + e * exp_bytes;
        // qs: 128B (16B-aligned in both src+48 and dst!) -> 16 lanes x 8B (uint2)
        reinterpret_cast<sycl::uint2*>(dexp + b * 128u)[lane] =
            reinterpret_cast<const sycl::uint2*>(sblk + 48u)[lane];
        // qh: 32B (16B-aligned!) -> 16 lanes x 2B
        reinterpret_cast<uint16_t*>(dexp + b_per_exp * 128u + b * 32u)[lane] =
            reinterpret_cast<const uint16_t*>(sblk + 16u)[lane];
        // hdr (d, dmin, scales[12]): 16B -> 16 lanes x 1B
        dexp[b_per_exp * 160u + b * 16u + static_cast<size_t>(lane)] = sblk[static_cast<size_t>(lane)];
    }
};

struct RepackQ4KToPlanarKernel {
    const uint8_t* src;
    uint8_t* dst;
    size_t b_per_exp;
    size_t exp_bytes;
    size_t total_blocks;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const size_t gblk = static_cast<size_t>(it.get_group(0)) * 8u
                          + static_cast<size_t>(sg.get_group_linear_id());
        if (gblk >= total_blocks) return;
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const size_t e = gblk / b_per_exp;
        const size_t b = gblk % b_per_exp;
        const uint8_t* sblk = src + e * exp_bytes + b * 144u;
        uint8_t* dexp       = dst + e * exp_bytes;
        // qs: 128B (16B-aligned in both src+16 and dst!) -> 16 lanes x 8B (uint2)
        reinterpret_cast<sycl::uint2*>(dexp + b * 128u)[lane] =
            reinterpret_cast<const sycl::uint2*>(sblk + 16u)[lane];
        // hdr (d, dmin, scales[12]): 16B -> 16 lanes x 1B
        dexp[b_per_exp * 128u + b * 16u + static_cast<size_t>(lane)] = sblk[static_cast<size_t>(lane)];
    }
};

inline void repack_kquant_dev_weight(
    DeviceContext& dev, DevWeight& w, uint8_t*& tmp_buf, size_t& tmp_cap,
    bool allow_q6k = true, bool allow_q5k = true, bool allow_q4k = true
) {
    if (!w.ptr || w.N <= 0 || w.K <= 0 || (w.K % 256) != 0 || w.n_experts <= 0) return;
    uint32_t target_type = 0;
    if (w.type == GGML_Q6_K && allow_q6k)      target_type = GGML_Q6_K_P;
    else if (w.type == GGML_Q5_K && allow_q5k) target_type = GGML_Q5_K_P;
    else if (w.type == GGML_Q4_K && allow_q4k) target_type = GGML_Q4_K_P;
    else return;

    const size_t nb = static_cast<size_t>(w.K) / 256u;
    const size_t b_per_exp = static_cast<size_t>(w.N) * nb;
    // Guarantee 16B alignment of every expert & every sub-plane (Q6_K: 210*8=1680%16==0!)
    if (target_type == GGML_Q6_K_P && (b_per_exp % 8u) != 0u) return;

    const size_t exp_bytes = w.expert_bytes;
    if (exp_bytes == 0) return;
    // For 3D MoE experts, stream chunks fitting in <= 16 MiB temp scratch; for 2D weights, check VRAM headroom.
    constexpr size_t MOE_CHUNK_BYTES = 16u << 20;
    const int chunk_exps = (w.n_experts > 1)
        ? std::max(1, std::min(w.n_experts, static_cast<int>(MOE_CHUNK_BYTES / exp_bytes)))
        : 1;
    const size_t need_bytes = static_cast<size_t>(chunk_exps) * exp_bytes;
    if (need_bytes > tmp_cap) {
        const size_t lim = dev.vram_limit();
        if (!vram_alloc_fits(lim, dev.total_vram_bytes, need_bytes)) return; // stay strictly inside reserve guard
        if (tmp_buf) { dev.q.wait(); sycl::free(tmp_buf, dev.ctx); tmp_buf = nullptr; tmp_cap = 0; }
        tmp_buf = sycl::malloc_device<uint8_t>(need_bytes, dev.dev, dev.ctx);
        if (!tmp_buf) return;
        tmp_cap = need_bytes;
    }

    constexpr size_t WG_SG = 8;
    int e = 0;
    while (e < w.n_experts) {
        const int cnt = std::min(chunk_exps, w.n_experts - e);
        const size_t chunk_b = static_cast<size_t>(cnt) * exp_bytes;
        const size_t total_blocks = static_cast<size_t>(cnt) * b_per_exp;
        const size_t num_wgs = (total_blocks + WG_SG - 1) / WG_SG;
        uint8_t* w_chunk = w.ptr + static_cast<size_t>(e) * exp_bytes;
        if (target_type == GGML_Q6_K_P) {
            dev.q.parallel_for(
                sycl::nd_range<1>(num_wgs * WG_SG * B70_SG, WG_SG * B70_SG),
                RepackQ6KToPlanarKernel{w_chunk, tmp_buf, b_per_exp, exp_bytes, total_blocks}
            );
        } else if (target_type == GGML_Q5_K_P) {
            dev.q.parallel_for(
                sycl::nd_range<1>(num_wgs * WG_SG * B70_SG, WG_SG * B70_SG),
                RepackQ5KToPlanarKernel{w_chunk, tmp_buf, b_per_exp, exp_bytes, total_blocks}
            );
        } else {
            dev.q.parallel_for(
                sycl::nd_range<1>(num_wgs * WG_SG * B70_SG, WG_SG * B70_SG),
                RepackQ4KToPlanarKernel{w_chunk, tmp_buf, b_per_exp, exp_bytes, total_blocks}
            );
        }
        dev.q.memcpy(w_chunk, tmp_buf, chunk_b);
        dev.q.wait();
        e += cnt;
    }
    w.type = target_type;
}

// -----------------------------------------------------------------------------
// 0c. 128-bit Coalesced Planar K-Quant Dot Helpers (0 B spill, 16B-aligned uint4!)
//     Dual-path: even nb -> 2-block uint4 (256B/SG coalesced!), odd nb -> 1-block aligned u32 (TP=2/4 FF=256!)
// -----------------------------------------------------------------------------
template <int CNT>
inline void dot_q6kp_row_multi(
    int lane,
    const uint8_t* ql_row, const uint8_t* qh_row, const int8_t* sc_row, const uint16_t* d_row,
    int nb, const float* const (&xp)[CNT], float (&acc)[CNT]
) {
    if ((nb & 1) == 0) {
        const int blk_i     = lane >> 3;
        const int half_i    = (lane >> 2) & 1;
        const int q_sel     = (lane >> 1) & 1;
        const int is_sub    = lane & 1;
        const int qh_sh_lo  = q_sel * 2;
        const int qh_sh_hi  = 4 + q_sel * 2;
        const int sc_idx_lo = (lane >> 2) * 8 + (lane & 3);
        const int sc_idx_hi = sc_idx_lo + 4;
        const int ql_lane_b = lane * 16;
        const int qh_lane_b = (lane >> 2) * 32 + is_sub * 16;
        const int x_lane_lo = blk_i * 256 + half_i * 128 + q_sel * 32 + is_sub * 16;

        for (int b = 0; b < nb; b += 2) {
            const float d     = f16_bits_to_f32(d_row[b + blk_i]);
            const float sc_lo = d * static_cast<float>(sc_row[b * 16 + sc_idx_lo]);
            const float sc_hi = d * static_cast<float>(sc_row[b * 16 + sc_idx_hi]);
            const sycl::uint4 ql4 = *reinterpret_cast<const sycl::uint4*>(ql_row + b * 128 + ql_lane_b);
            const sycl::uint4 qh4 = *reinterpret_cast<const sycl::uint4*>(qh_row + b * 64  + qh_lane_b);
            const int x_base = b * 256 + x_lane_lo;

            float dl[CNT], dh[CNT];
            #pragma unroll
            for (int c = 0; c < CNT; ++c) { dl[c] = 0.0f; dh[c] = 0.0f; }

            auto accum_w = [&](uint32_t qlv, uint32_t qhv, int w_off) {
                const float wl0 = static_cast<float>(static_cast<int>(((qlv >>  0) & 0xFu) | (((qhv >> ( 0 + qh_sh_lo)) & 3u) << 4)) - 32);
                const float wh0 = static_cast<float>(static_cast<int>(((qlv >>  4) & 0xFu) | (((qhv >> ( 0 + qh_sh_hi)) & 3u) << 4)) - 32);
                const float wl1 = static_cast<float>(static_cast<int>(((qlv >>  8) & 0xFu) | (((qhv >> ( 8 + qh_sh_lo)) & 3u) << 4)) - 32);
                const float wh1 = static_cast<float>(static_cast<int>(((qlv >> 12) & 0xFu) | (((qhv >> ( 8 + qh_sh_hi)) & 3u) << 4)) - 32);
                const float wl2 = static_cast<float>(static_cast<int>(((qlv >> 16) & 0xFu) | (((qhv >> (16 + qh_sh_lo)) & 3u) << 4)) - 32);
                const float wh2 = static_cast<float>(static_cast<int>(((qlv >> 20) & 0xFu) | (((qhv >> (16 + qh_sh_hi)) & 3u) << 4)) - 32);
                const float wl3 = static_cast<float>(static_cast<int>(((qlv >> 24) & 0xFu) | (((qhv >> (24 + qh_sh_lo)) & 3u) << 4)) - 32);
                const float wh3 = static_cast<float>(static_cast<int>(((qlv >> 28) & 0xFu) | (((qhv >> (24 + qh_sh_hi)) & 3u) << 4)) - 32);
                #pragma unroll
                for (int c = 0; c < CNT; ++c) {
                    const float* xm = xp[c] + x_base + w_off;
                    const sycl::float4 xl = *reinterpret_cast<const sycl::float4*>(xm);
                    const sycl::float4 xh = *reinterpret_cast<const sycl::float4*>(xm + 64);
                    dl[c] += mac(mac(mac(wl0 * xl.x(), wl1, xl.y()), wl2, xl.z()), wl3, xl.w());
                    dh[c] += mac(mac(mac(wh0 * xh.x(), wh1, xh.y()), wh2, xh.z()), wh3, xh.w());
                }
            };
            accum_w(ql4.x(), qh4.x(),  0);
            accum_w(ql4.y(), qh4.y(),  4);
            accum_w(ql4.z(), qh4.z(),  8);
            accum_w(ql4.w(), qh4.w(), 12);
            #pragma unroll
            for (int c = 0; c < CNT; ++c) {
                acc[c] = mac(mac(acc[c], sc_lo, dl[c]), sc_hi, dh[c]);
            }
        }
    } else {
        const int q_sel     = lane >> 3;
        const int l4        = (lane & 7) * 4;
        const int is_sub    = (lane >> 2) & 1;
        const int qh_sh_lo  = q_sel * 2;
        const int qh_sh_hi  = 4 + q_sel * 2;
        const int sc_idx_lo = q_sel * 2 + is_sub;
        const int sc_idx_hi = 4 + q_sel * 2 + is_sub;

        for (int b = 0; b < nb; ++b) {
            const float d = f16_bits_to_f32(d_row[b]);
            #pragma unroll
            for (int half_i = 0; half_i < 2; ++half_i) {
                const int8_t* sc_h = sc_row + b * 16 + half_i * 8;
                const float sc_lo = d * static_cast<float>(sc_h[sc_idx_lo]);
                const float sc_hi = d * static_cast<float>(sc_h[sc_idx_hi]);
                const uint32_t qlv = *reinterpret_cast<const uint32_t*>(ql_row + b * 128 + half_i * 64 + lane * 4);
                const uint32_t qhv = *reinterpret_cast<const uint32_t*>(qh_row + b * 64  + half_i * 32 + l4);
                const float wl0 = static_cast<float>(static_cast<int>(((qlv >>  0) & 0xFu) | (((qhv >> ( 0 + qh_sh_lo)) & 3u) << 4)) - 32);
                const float wh0 = static_cast<float>(static_cast<int>(((qlv >>  4) & 0xFu) | (((qhv >> ( 0 + qh_sh_hi)) & 3u) << 4)) - 32);
                const float wl1 = static_cast<float>(static_cast<int>(((qlv >>  8) & 0xFu) | (((qhv >> ( 8 + qh_sh_lo)) & 3u) << 4)) - 32);
                const float wh1 = static_cast<float>(static_cast<int>(((qlv >> 12) & 0xFu) | (((qhv >> ( 8 + qh_sh_hi)) & 3u) << 4)) - 32);
                const float wl2 = static_cast<float>(static_cast<int>(((qlv >> 16) & 0xFu) | (((qhv >> (16 + qh_sh_lo)) & 3u) << 4)) - 32);
                const float wh2 = static_cast<float>(static_cast<int>(((qlv >> 20) & 0xFu) | (((qhv >> (16 + qh_sh_hi)) & 3u) << 4)) - 32);
                const float wl3 = static_cast<float>(static_cast<int>(((qlv >> 24) & 0xFu) | (((qhv >> (24 + qh_sh_lo)) & 3u) << 4)) - 32);
                const float wh3 = static_cast<float>(static_cast<int>(((qlv >> 28) & 0xFu) | (((qhv >> (24 + qh_sh_hi)) & 3u) << 4)) - 32);
                const int x_off = b * 256 + half_i * 128 + q_sel * 32 + l4;
                #pragma unroll
                for (int c = 0; c < CNT; ++c) {
                    const float* xm = xp[c] + x_off;
                    const sycl::float4 xl = *reinterpret_cast<const sycl::float4*>(xm);
                    const sycl::float4 xh = *reinterpret_cast<const sycl::float4*>(xm + 64);
                    const float dl = mac(mac(mac(wl0 * xl.x(), wl1, xl.y()), wl2, xl.z()), wl3, xl.w());
                    const float dh = mac(mac(mac(wh0 * xh.x(), wh1, xh.y()), wh2, xh.z()), wh3, xh.w());
                    acc[c] = mac(mac(acc[c], sc_lo, dl), sc_hi, dh);
                }
            }
        }
    }
}

// Fused R-row 128-bit coalesced Q6_K_P dot helper: loads X ONCE per w=0..3 chunk across all R rows!
template <int R, int CNT>
inline void dot_q6kp_rows_multi(
    int lane,
    const uint8_t* ql_base, const uint8_t* qh_base, const int8_t* sc_base, const uint16_t* d_base,
    const size_t (&blk0)[R], int nb, const float* const (&xp)[CNT], float (&acc)[R][CNT]
) {
    if constexpr (R == 1) {
        dot_q6kp_row_multi<CNT>(lane,
            ql_base + blk0[0] * 128u, qh_base + blk0[0] * 64u,
            sc_base + blk0[0] * 16u,  d_base  + blk0[0], nb, xp, acc[0]);
        return;
    }
    if ((nb & 1) == 0) {
        const int blk_i     = lane >> 3;
        const int half_i    = (lane >> 2) & 1;
        const int q_sel     = (lane >> 1) & 1;
        const int is_sub    = lane & 1;
        const int qh_sh_lo  = q_sel * 2;
        const int qh_sh_hi  = 4 + q_sel * 2;
        const int sc_idx_lo = (lane >> 2) * 8 + (lane & 3);
        const int sc_idx_hi = sc_idx_lo + 4;
        const int ql_lane_b = lane * 16;
        const int qh_lane_b = (lane >> 2) * 32 + is_sub * 16;
        const int x_lane_lo = blk_i * 256 + half_i * 128 + q_sel * 32 + is_sub * 16;

        for (int b = 0; b < nb; b += 2) {
            float sc_lo[R], sc_hi[R];
            sycl::uint4 ql4[R], qh4[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const size_t rb = blk0[r] + static_cast<size_t>(b);
                const float d = f16_bits_to_f32(d_base[rb + blk_i]);
                sc_lo[r] = d * static_cast<float>(sc_base[rb * 16u + sc_idx_lo]);
                sc_hi[r] = d * static_cast<float>(sc_base[rb * 16u + sc_idx_hi]);
                ql4[r] = *reinterpret_cast<const sycl::uint4*>(ql_base + rb * 128u + ql_lane_b);
                qh4[r] = *reinterpret_cast<const sycl::uint4*>(qh_base + rb * 64u  + qh_lane_b);
            }
            const int x_base = b * 256 + x_lane_lo;
            auto step_w = [&](auto w_tag) {
                constexpr int W = decltype(w_tag)::value;
                sycl::float4 xl[CNT], xh[CNT];
                #pragma unroll
                for (int c = 0; c < CNT; ++c) {
                    const float* xm = xp[c] + x_base + W * 4;
                    xl[c] = *reinterpret_cast<const sycl::float4*>(xm);
                    xh[c] = *reinterpret_cast<const sycl::float4*>(xm + 64);
                }
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint32_t qlv = (W == 0) ? ql4[r].x() : ((W == 1) ? ql4[r].y() : ((W == 2) ? ql4[r].z() : ql4[r].w()));
                    const uint32_t qhv = (W == 0) ? qh4[r].x() : ((W == 1) ? qh4[r].y() : ((W == 2) ? qh4[r].z() : qh4[r].w()));
                    const float wl0 = static_cast<float>(static_cast<int>(((qlv >>  0) & 0xFu) | (((qhv >> ( 0 + qh_sh_lo)) & 3u) << 4)) - 32);
                    const float wh0 = static_cast<float>(static_cast<int>(((qlv >>  4) & 0xFu) | (((qhv >> ( 0 + qh_sh_hi)) & 3u) << 4)) - 32);
                    const float wl1 = static_cast<float>(static_cast<int>(((qlv >>  8) & 0xFu) | (((qhv >> ( 8 + qh_sh_lo)) & 3u) << 4)) - 32);
                    const float wh1 = static_cast<float>(static_cast<int>(((qlv >> 12) & 0xFu) | (((qhv >> ( 8 + qh_sh_hi)) & 3u) << 4)) - 32);
                    const float wl2 = static_cast<float>(static_cast<int>(((qlv >> 16) & 0xFu) | (((qhv >> (16 + qh_sh_lo)) & 3u) << 4)) - 32);
                    const float wh2 = static_cast<float>(static_cast<int>(((qlv >> 20) & 0xFu) | (((qhv >> (16 + qh_sh_hi)) & 3u) << 4)) - 32);
                    const float wl3 = static_cast<float>(static_cast<int>(((qlv >> 24) & 0xFu) | (((qhv >> (24 + qh_sh_lo)) & 3u) << 4)) - 32);
                    const float wh3 = static_cast<float>(static_cast<int>(((qlv >> 28) & 0xFu) | (((qhv >> (24 + qh_sh_hi)) & 3u) << 4)) - 32);
                    #pragma unroll
                    for (int c = 0; c < CNT; ++c) {
                        const float dl = mac(mac(mac(wl0 * xl[c].x(), wl1, xl[c].y()), wl2, xl[c].z()), wl3, xl[c].w());
                        const float dh = mac(mac(mac(wh0 * xh[c].x(), wh1, xh[c].y()), wh2, xh[c].z()), wh3, xh[c].w());
                        acc[r][c] = mac(mac(acc[r][c], sc_lo[r], dl), sc_hi[r], dh);
                    }
                }
            };
            step_w(std::integral_constant<int, 0>{});
            step_w(std::integral_constant<int, 1>{});
            step_w(std::integral_constant<int, 2>{});
            step_w(std::integral_constant<int, 3>{});
        }
    } else {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            dot_q6kp_row_multi<CNT>(lane,
                ql_base + blk0[r] * 128u, qh_base + blk0[r] * 64u,
                sc_base + blk0[r] * 16u,  d_base  + blk0[r], nb, xp, acc[r]);
        }
    }
}

template <bool IS_Q5, int CNT>
inline void dot_k45p_row_multi(
    int lane,
    const uint8_t* qs_row, const uint8_t* qh_row, const sycl::uint4* hdr_row,
    int nb, const float* const (&xp)[CNT], float (&acc)[CNT]
) {
    if ((nb & 1) == 0) {
        const int blk_i   = lane >> 3;
        const int grp     = (lane >> 1) & 3;
        const int half_g  = lane & 1;
        const int qs_off  = lane * 16;
        const int qh_off  = blk_i * 32 + half_g * 16;
        const int x_lane  = blk_i * 256 + grp * 64 + half_g * 16;
        const uint32_t u1 = 1u << (grp * 2);
        const uint32_t u2 = 2u << (grp * 2);

        for (int b = 0; b < nb; b += 2) {
            const sycl::uint4 hdr = hdr_row[b + blk_i];
            const uint32_t h0 = hdr.x(), s0 = hdr.y(), s1 = hdr.z(), s2 = hdr.w();
            const float d    = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
            const float dmin = f16_bits_to_f32(static_cast<uint16_t>(h0 >> 16));
            uint32_t sc0, mn0, sc1, mn1;
            if (grp < 2) {
                const int sh = grp * 16;
                sc0 = (s0 >> (sh + 0)) & 63u; mn0 = (s1 >> (sh + 0)) & 63u;
                sc1 = (s0 >> (sh + 8)) & 63u; mn1 = (s1 >> (sh + 8)) & 63u;
            } else {
                const int sh = (grp - 2) * 16;
                const uint32_t b0s = (s2 >> (sh + 0)) & 0xFFu;
                const uint32_t b1s = (s2 >> (sh + 8)) & 0xFFu;
                sc0 = (b0s & 0xFu) | (((s0 >> (sh + 0)) & 0xC0u) >> 2);
                mn0 = (b0s >> 4)   | (((s1 >> (sh + 0)) & 0xC0u) >> 2);
                sc1 = (b1s & 0xFu) | (((s0 >> (sh + 8)) & 0xC0u) >> 2);
                mn1 = (b1s >> 4)   | (((s1 >> (sh + 8)) & 0xC0u) >> 2);
            }
            const float d1  = d    * static_cast<float>(sc0);
            const float dm1 = dmin * static_cast<float>(mn0);
            const float d2  = d    * static_cast<float>(sc1);
            const float dm2 = dmin * static_cast<float>(mn1);

            const sycl::uint4 qs4 = *reinterpret_cast<const sycl::uint4*>(qs_row + b * 128 + qs_off);
            const uint32_t qsw[4] = {qs4.x(), qs4.y(), qs4.z(), qs4.w()};
            uint32_t qhw[4] = {0, 0, 0, 0};
            if constexpr (IS_Q5) {
                const sycl::uint4 qh4 = *reinterpret_cast<const sycl::uint4*>(qh_row + b * 32 + qh_off);
                qhw[0] = qh4.x(); qhw[1] = qh4.y(); qhw[2] = qh4.z(); qhw[3] = qh4.w();
            }

            float sl[CNT], sh_a[CNT], xl_s[CNT], xh_s[CNT];
            #pragma unroll
            for (int c = 0; c < CNT; ++c) { sl[c] = 0.0f; sh_a[c] = 0.0f; xl_s[c] = 0.0f; xh_s[c] = 0.0f; }

            const int x_base = b * 256 + x_lane;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t qv = qsw[w];
                const uint32_t hv = IS_Q5 ? qhw[w] : 0u;
                auto ql = [&](int i) -> float {
                    uint32_t by = (qv >> (i * 8)) & 0xFu;
                    if constexpr (IS_Q5) by += (((hv >> (i * 8)) & u1) ? 16u : 0u);
                    return static_cast<float>(by);
                };
                auto qh = [&](int i) -> float {
                    uint32_t by = (qv >> (i * 8 + 4)) & 0xFu;
                    if constexpr (IS_Q5) by += (((hv >> (i * 8)) & u2) ? 16u : 0u);
                    return static_cast<float>(by);
                };
                const float wl0 = ql(0), wl1 = ql(1), wl2 = ql(2), wl3 = ql(3);
                const float wh0 = qh(0), wh1 = qh(1), wh2 = qh(2), wh3 = qh(3);
                #pragma unroll
                for (int c = 0; c < CNT; ++c) {
                    const float* xm = xp[c] + x_base + w * 4;
                    const sycl::float4 xl = *reinterpret_cast<const sycl::float4*>(xm);
                    const sycl::float4 xh = *reinterpret_cast<const sycl::float4*>(xm + 32);
                    sl[c]   += mac(mac(mac(wl0 * xl.x(), wl1, xl.y()), wl2, xl.z()), wl3, xl.w());
                    sh_a[c] += mac(mac(mac(wh0 * xh.x(), wh1, xh.y()), wh2, xh.z()), wh3, xh.w());
                    xl_s[c] += (xl.x() + xl.y()) + (xl.z() + xl.w());
                    xh_s[c] += (xh.x() + xh.y()) + (xh.z() + xh.w());
                }
            }
            #pragma unroll
            for (int c = 0; c < CNT; ++c) {
                acc[c] = mac(mac(mac(mac(acc[c], d1, sl[c]), -dm1, xl_s[c]), d2, sh_a[c]), -dm2, xh_s[c]);
            }
        }
    } else {
        const int grp2 = lane >> 3;
        const int l4   = (lane & 7) * 4;
        const int sh   = grp2 * 16;

        for (int b = 0; b < nb; ++b) {
            const sycl::uint4 hdr = hdr_row[b];
            const uint32_t h0 = hdr.x(), s0 = hdr.y(), s1 = hdr.z(), s2 = hdr.w();
            const float d    = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
            const float dmin = f16_bits_to_f32(static_cast<uint16_t>(h0 >> 16));
            const uint32_t* q32 = reinterpret_cast<const uint32_t*>(qs_row + b * 128);
            const uint32_t hv = IS_Q5 ? reinterpret_cast<const uint32_t*>(qh_row + b * 32)[lane & 7] : 0u;
            const int k_base = b * 256;

            {
                const float d1  = d    * static_cast<float>((s0 >> (sh + 0)) & 63u);
                const float dm1 = dmin * static_cast<float>((s1 >> (sh + 0)) & 63u);
                const float d2  = d    * static_cast<float>((s0 >> (sh + 8)) & 63u);
                const float dm2 = dmin * static_cast<float>((s1 >> (sh + 8)) & 63u);
                const uint32_t qv = q32[lane];
                const uint32_t u1 = 1u << (grp2 * 2), u2 = 2u << (grp2 * 2);
                auto ql = [&](int i) -> float { uint32_t by = (qv >> (i * 8)) & 0xFu; if constexpr (IS_Q5) by += (((hv >> (i * 8)) & u1) ? 16u : 0u); return static_cast<float>(by); };
                auto qh = [&](int i) -> float { uint32_t by = (qv >> (i * 8 + 4)) & 0xFu; if constexpr (IS_Q5) by += (((hv >> (i * 8)) & u2) ? 16u : 0u); return static_cast<float>(by); };
                const float wl0 = ql(0), wl1 = ql(1), wl2 = ql(2), wl3 = ql(3);
                const float wh0 = qh(0), wh1 = qh(1), wh2 = qh(2), wh3 = qh(3);
                const int off0 = k_base + grp2 * 64 + l4;
                #pragma unroll
                for (int c = 0; c < CNT; ++c) {
                    const sycl::float4 xl = *reinterpret_cast<const sycl::float4*>(xp[c] + off0);
                    const sycl::float4 xh = *reinterpret_cast<const sycl::float4*>(xp[c] + off0 + 32);
                    const float sl = mac(mac(mac(wl0 * xl.x(), wl1, xl.y()), wl2, xl.z()), wl3, xl.w());
                    const float sha = mac(mac(mac(wh0 * xh.x(), wh1, xh.y()), wh2, xh.z()), wh3, xh.w());
                    acc[c] = mac(mac(mac(mac(acc[c], d1, sl), -dm1, (xl.x() + xl.y()) + (xl.z() + xl.w())), d2, sha), -dm2, (xh.x() + xh.y()) + (xh.z() + xh.w()));
                }
            }
            {
                const uint32_t b_lo0 = (s2 >> (sh + 0)) & 0xFFu, b_lo1 = (s2 >> (sh + 8)) & 0xFFu;
                const float d1  = d    * static_cast<float>((b_lo0 & 0xFu) | (((s0 >> (sh + 0)) & 0xC0u) >> 2));
                const float dm1 = dmin * static_cast<float>((b_lo0 >> 4)   | (((s1 >> (sh + 0)) & 0xC0u) >> 2));
                const float d2  = d    * static_cast<float>((b_lo1 & 0xFu) | (((s0 >> (sh + 8)) & 0xC0u) >> 2));
                const float dm2 = dmin * static_cast<float>((b_lo1 >> 4)   | (((s1 >> (sh + 8)) & 0xC0u) >> 2));
                const uint32_t qv = q32[16 + lane];
                const uint32_t u1 = 1u << ((2 + grp2) * 2), u2 = 2u << ((2 + grp2) * 2);
                auto ql = [&](int i) -> float { uint32_t by = (qv >> (i * 8)) & 0xFu; if constexpr (IS_Q5) by += (((hv >> (i * 8)) & u1) ? 16u : 0u); return static_cast<float>(by); };
                auto qh = [&](int i) -> float { uint32_t by = (qv >> (i * 8 + 4)) & 0xFu; if constexpr (IS_Q5) by += (((hv >> (i * 8)) & u2) ? 16u : 0u); return static_cast<float>(by); };
                const float wl0 = ql(0), wl1 = ql(1), wl2 = ql(2), wl3 = ql(3);
                const float wh0 = qh(0), wh1 = qh(1), wh2 = qh(2), wh3 = qh(3);
                const int off1 = k_base + (2 + grp2) * 64 + l4;
                #pragma unroll
                for (int c = 0; c < CNT; ++c) {
                    const sycl::float4 xl = *reinterpret_cast<const sycl::float4*>(xp[c] + off1);
                    const sycl::float4 xh = *reinterpret_cast<const sycl::float4*>(xp[c] + off1 + 32);
                    const float sl = mac(mac(mac(wl0 * xl.x(), wl1, xl.y()), wl2, xl.z()), wl3, xl.w());
                    const float sha = mac(mac(mac(wh0 * xh.x(), wh1, xh.y()), wh2, xh.z()), wh3, xh.w());
                    acc[c] = mac(mac(mac(mac(acc[c], d1, sl), -dm1, (xl.x() + xl.y()) + (xl.z() + xl.w())), d2, sha), -dm2, (xh.x() + xh.y()) + (xh.z() + xh.w()));
                }
            }
        }
    }
}

// One subgroup covers a 16-element sub-block. Dense and expert dots visit
// weights in the same order, including across consecutive 110-byte Q3_K blocks.
template <uint32_t WType, typename F>
inline void visit_k23_lane(const uint8_t* row, int n_blocks, int lane, F&& visit) {
    static_assert(WType == GGML_Q2_K || WType == GGML_Q3_K);
    constexpr int bytes = WType == GGML_Q2_K ? 84 : 110;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row + static_cast<size_t>(b) * bytes;
        for (int i = lane; i < 256; i += B70_SG) {
            visit(b * 256 + i, dequant_k23_value<WType>(blk, i));
        }
    }
}

// -----------------------------------------------------------------------------
// 1. Unified Barrier-Free Weight-Once GemvMR<WType, M_BATCH, R> (grf_size<128>, 0 B spill!)
//    Covers M=1 AND M=2..4 for Q8_0, Q4_K, Q5_K, Q6_K, BF16, F16, F32.
//    Decodes every weight block EXACTLY ONCE via wide coalesced loads and accumulates
//    all M_BATCH dot products in compile-time unrolled scalar SSA registers.
// -----------------------------------------------------------------------------
template <uint32_t WType, int M_BATCH, int R>
struct GemvMRKernel {
    static constexpr int WG_SG = 8;
    static constexpr int WG_ROWS = WG_SG * R;

    const uint8_t* W;
    const float* X;
    float* Y;
    const float* bias;
    size_t row_bytes;
    int N, K, n_blocks;
    bool add_to_y;

    // Wave-8C: M_BATCH = 5..8 with R > 1 is only reached by verify mode (Q6_K_P
    // keeps M=1's R so its lane-to-K mapping matches); give it the wide GRF.
    static constexpr int GRF = (M_BATCH > 4 && R > 1) ? B70_VERIFY_WIDE_GRF : 128;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int row0  = static_cast<int>(it.get_group(0)) * WG_ROWS + sg_id * R;
        if (row0 >= N) return;

        int n_act = N - row0;
        if (n_act > R) n_act = R;
        const uint8_t* wr[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            wr[r] = W + static_cast<size_t>(r < n_act ? (row0 + r) : row0) * row_bytes;
        }

        float acc[R][M_BATCH];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int m = 0; m < M_BATCH; ++m) acc[r][m] = 0.0f;
        }

        if constexpr (WType == GGML_Q2_K || WType == GGML_Q3_K) {
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                visit_k23_lane<WType>(wr[r], n_blocks, lane, [&](int k, float weight) {
                    #pragma unroll
                    for (int m = 0; m < M_BATCH; ++m) {
                        acc[r][m] = mac(acc[r][m], weight, X[static_cast<size_t>(m) * K + k]);
                    }
                });
            }
        } else if constexpr (WType == GGML_Q8_0_P) {
            // 64B coalesced uint32_t loads of planar qs (2 blocks/iter) + 16-block scale broadcast + float4 X loads!
            const uint8_t* qs_base = W;
            const uint16_t* ds_base = reinterpret_cast<const uint16_t*>(W + static_cast<size_t>(N) * static_cast<size_t>(K));
            const int blk_half = lane >> 3; // 0 for lanes 0..7 (block b), 1 for lanes 8..15 (block b+1)
            const uint8_t* qr[R];
            const uint16_t* dr[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const int rr = (r < n_act) ? (row0 + r) : row0;
                qr[r] = qs_base + static_cast<size_t>(rr) * static_cast<size_t>(K);
                dr[r] = ds_base + static_cast<size_t>(rr) * static_cast<size_t>(n_blocks);
            }
            for (int b0 = 0; b0 < n_blocks; b0 += 16) {
                const int rem_b = n_blocks - b0;
                const int lim_b = (rem_b < 16) ? rem_b : 16;
                float d_vec[R];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    d_vec[r] = (lane < lim_b) ? f16_bits_to_f32(dr[r][b0 + lane]) : 0.0f;
                }
                for (int bi = 0; bi < lim_b; bi += 2) {
                    const int k_off = (b0 + bi) * 32 + lane * 4;
                    const uint32_t d_lane = static_cast<uint32_t>(bi + blk_half);
                    if constexpr (R == 1 && M_BATCH >= 5) {
                        const uint32_t q4 = *reinterpret_cast<const uint32_t*>(qr[0] + k_off);
                        const float d = sycl::select_from_group(sg, d_vec[0], d_lane);
                        const float w0 = static_cast<float>(static_cast<int8_t>( q4        & 0xFFu));
                        const float w1 = static_cast<float>(static_cast<int8_t>((q4 >>  8) & 0xFFu));
                        const float w2 = static_cast<float>(static_cast<int8_t>((q4 >> 16) & 0xFFu));
                        const float w3 = static_cast<float>(static_cast<int8_t>((q4 >> 24) & 0xFFu));
                        #pragma unroll
                        for (int m = 0; m < M_BATCH; ++m) {
                            const sycl::float4 xv = *reinterpret_cast<const sycl::float4*>(X + static_cast<size_t>(m) * K + k_off);
                            const float dot4 = mac(mac(mac(w0 * xv.x(), w1, xv.y()), w2, xv.z()), w3, xv.w());
                            acc[0][m] = mac(acc[0][m], d, dot4);
                        }
                    } else {
                        sycl::float4 xv[M_BATCH];
                        #pragma unroll
                        for (int m = 0; m < M_BATCH; ++m) {
                            xv[m] = *reinterpret_cast<const sycl::float4*>(X + static_cast<size_t>(m) * K + k_off);
                        }
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const uint32_t q4 = *reinterpret_cast<const uint32_t*>(qr[r] + k_off);
                            const float d = sycl::select_from_group(sg, d_vec[r], d_lane);
                            const float w0 = static_cast<float>(static_cast<int8_t>( q4        & 0xFFu));
                            const float w1 = static_cast<float>(static_cast<int8_t>((q4 >>  8) & 0xFFu));
                            const float w2 = static_cast<float>(static_cast<int8_t>((q4 >> 16) & 0xFFu));
                            const float w3 = static_cast<float>(static_cast<int8_t>((q4 >> 24) & 0xFFu));
                            #pragma unroll
                            for (int m = 0; m < M_BATCH; ++m) {
                                const float dot4 = mac(mac(mac(w0 * xv[m].x(), w1, xv[m].y()), w2, xv[m].z()), w3, xv[m].w());
                                acc[r][m] = mac(acc[r][m], d, dot4);
                            }
                        }
                    }
                }
            }
        } else if constexpr (WType == GGML_Q8_0) {
            // 32B coalesced uint16_t loads of qs (2 int8s/lane) + 8B float2 loads of X!
            for (int b = 0; b < n_blocks; ++b) {
                const int k0 = b * 32 + lane * 2;
                const size_t boff = static_cast<size_t>(b) * 34;
                if constexpr (R == 1 && M_BATCH >= 5) {
                    const uint8_t* blk = wr[0] + boff;
                    const float d = f16_bits_to_f32(rd_u16_a2(blk));
                    const uint16_t qpair = reinterpret_cast<const uint16_t*>(blk + 2)[lane];
                    const float w0 = static_cast<float>(static_cast<int8_t>(qpair & 0xFFu));
                    const float w1 = static_cast<float>(static_cast<int8_t>(qpair >> 8));
                    #pragma unroll
                    for (int m = 0; m < M_BATCH; ++m) {
                        const sycl::float2 xv = *reinterpret_cast<const sycl::float2*>(X + static_cast<size_t>(m) * K + k0);
                        acc[0][m] = mac(acc[0][m], d, w0 * xv.x() + w1 * xv.y());
                    }
                } else {
                    float x0[M_BATCH], x1[M_BATCH];
                    #pragma unroll
                    for (int m = 0; m < M_BATCH; ++m) {
                        sycl::float2 xv = *reinterpret_cast<const sycl::float2*>(X + static_cast<size_t>(m) * K + k0);
                        x0[m] = xv.x();
                        x1[m] = xv.y();
                    }
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint8_t* blk = wr[r] + boff;
                        const float d = f16_bits_to_f32(rd_u16_a2(blk));
                        const uint16_t qpair = reinterpret_cast<const uint16_t*>(blk + 2)[lane];
                        const float w0 = static_cast<float>(static_cast<int8_t>(qpair & 0xFFu));
                        const float w1 = static_cast<float>(static_cast<int8_t>(qpair >> 8));
                        #pragma unroll
                        for (int m = 0; m < M_BATCH; ++m) {
                            acc[r][m] = mac(acc[r][m], d, w0 * x0[m] + w1 * x1[m]);
                        }
                    }
                }
            }
        } else if constexpr (WType == GGML_Q4_K || WType == GGML_Q5_K) {
            const int grp2 = lane >> 3;
            const int l4   = (lane & 7) * 4;
            const int sh   = grp2 * 16;
            constexpr size_t BLK_BYTES = (WType == GGML_Q4_K) ? 144 : 176;
            constexpr size_t QOFF      = (WType == GGML_Q4_K) ? 16  : 48;

            for (int b = 0; b < n_blocks; ++b) {
                const size_t boff = static_cast<size_t>(b) * BLK_BYTES;
                const int k_base = b * 256;
                if constexpr (M_BATCH == 1) {
                    const int off0 = k_base + grp2 * 64 + l4;
                    const int off1 = k_base + (2 + grp2) * 64 + l4;
                    const sycl::float4 xl0 = *reinterpret_cast<const sycl::float4*>(X + off0);
                    const sycl::float4 xh0 = *reinterpret_cast<const sycl::float4*>(X + off0 + 32);
                    const sycl::float4 xl1 = *reinterpret_cast<const sycl::float4*>(X + off1);
                    const sycl::float4 xh1 = *reinterpret_cast<const sycl::float4*>(X + off1 + 32);
                    const float xl0_s = xl0.x() + xl0.y() + xl0.z() + xl0.w();
                    const float xh0_s = xh0.x() + xh0.y() + xh0.z() + xh0.w();
                    const float xl1_s = xl1.x() + xl1.y() + xl1.z() + xl1.w();
                    const float xh1_s = xh1.x() + xh1.y() + xh1.z() + xh1.w();

                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint8_t* blk = wr[r] + boff;
                        const sycl::uint4 hdr = *reinterpret_cast<const sycl::uint4*>(blk);
                        const uint32_t h0 = hdr.x(), s0 = hdr.y(), s1 = hdr.z(), s2 = hdr.w();
                        const float d    = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
                        const float dmin = f16_bits_to_f32(static_cast<uint16_t>(h0 >> 16));
                        const uint32_t* q32 = reinterpret_cast<const uint32_t*>(blk + QOFF);
                        uint32_t hv = 0;
                        if constexpr (WType == GGML_Q5_K) hv = reinterpret_cast<const uint32_t*>(blk + 16)[lane & 7];

                        {
                            const float d1  = d    * static_cast<float>((s0 >> (sh + 0)) & 63u);
                            const float dm1 = dmin * static_cast<float>((s1 >> (sh + 0)) & 63u);
                            const float d2  = d    * static_cast<float>((s0 >> (sh + 8)) & 63u);
                            const float dm2 = dmin * static_cast<float>((s1 >> (sh + 8)) & 63u);
                            const uint32_t qv = q32[lane];
                            const uint32_t u1 = 1u << (grp2 * 2), u2 = 2u << (grp2 * 2);
                            auto q_lo = [&](int i) -> float {
                                uint32_t by = (qv >> (i * 8)) & 0xFu;
                                if constexpr (WType == GGML_Q5_K) by += (((hv >> (i * 8)) & u1) ? 16u : 0u);
                                return static_cast<float>(by);
                            };
                            auto q_hi = [&](int i) -> float {
                                uint32_t by = (qv >> (i * 8 + 4)) & 0xFu;
                                if constexpr (WType == GGML_Q5_K) by += (((hv >> (i * 8)) & u2) ? 16u : 0u);
                                return static_cast<float>(by);
                            };
                            const float sl   = mac(mac(mac(q_lo(0) * xl0.x(), q_lo(1), xl0.y()), q_lo(2), xl0.z()), q_lo(3), xl0.w());
                            const float sh_a = mac(mac(mac(q_hi(0) * xh0.x(), q_hi(1), xh0.y()), q_hi(2), xh0.z()), q_hi(3), xh0.w());
                            acc[r][0] = mac(mac(mac(mac(acc[r][0], d1, sl), -dm1, xl0_s), d2, sh_a), -dm2, xh0_s);
                        }
                        {
                            const uint32_t b_lo0 = (s2 >> (sh + 0)) & 0xFFu, b_lo1 = (s2 >> (sh + 8)) & 0xFFu;
                            const float d1  = d    * static_cast<float>((b_lo0 & 0xFu) | (((s0 >> (sh + 0)) & 0xC0u) >> 2));
                            const float dm1 = dmin * static_cast<float>((b_lo0 >> 4)   | (((s1 >> (sh + 0)) & 0xC0u) >> 2));
                            const float d2  = d    * static_cast<float>((b_lo1 & 0xFu) | (((s0 >> (sh + 8)) & 0xC0u) >> 2));
                            const float dm2 = dmin * static_cast<float>((b_lo1 >> 4)   | (((s1 >> (sh + 8)) & 0xC0u) >> 2));
                            const uint32_t qv = q32[16 + lane];
                            const uint32_t u1 = 1u << ((2 + grp2) * 2), u2 = 2u << ((2 + grp2) * 2);
                            auto q_lo = [&](int i) -> float {
                                uint32_t by = (qv >> (i * 8)) & 0xFu;
                                if constexpr (WType == GGML_Q5_K) by += (((hv >> (i * 8)) & u1) ? 16u : 0u);
                                return static_cast<float>(by);
                            };
                            auto q_hi = [&](int i) -> float {
                                uint32_t by = (qv >> (i * 8 + 4)) & 0xFu;
                                if constexpr (WType == GGML_Q5_K) by += (((hv >> (i * 8)) & u2) ? 16u : 0u);
                                return static_cast<float>(by);
                            };
                            const float sl   = mac(mac(mac(q_lo(0) * xl1.x(), q_lo(1), xl1.y()), q_lo(2), xl1.z()), q_lo(3), xl1.w());
                            const float sh_a = mac(mac(mac(q_hi(0) * xh1.x(), q_hi(1), xh1.y()), q_hi(2), xh1.z()), q_hi(3), xh1.w());
                            acc[r][0] = mac(mac(mac(mac(acc[r][0], d1, sl), -dm1, xl1_s), d2, sh_a), -dm2, xh1_s);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint8_t* blk = wr[r] + boff;
                        const sycl::uint4 hdr = *reinterpret_cast<const sycl::uint4*>(blk);
                        const uint32_t h0 = hdr.x(), s0 = hdr.y(), s1 = hdr.z(), s2 = hdr.w();
                        const float d    = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
                        const float dmin = f16_bits_to_f32(static_cast<uint16_t>(h0 >> 16));
                        const uint32_t* q32 = reinterpret_cast<const uint32_t*>(blk + QOFF);
                        uint32_t hv = 0;
                        if constexpr (WType == GGML_Q5_K) hv = reinterpret_cast<const uint32_t*>(blk + 16)[lane & 7];

                        {
                            const float d1  = d    * static_cast<float>((s0 >> (sh + 0)) & 63u);
                            const float dm1 = dmin * static_cast<float>((s1 >> (sh + 0)) & 63u);
                            const float d2  = d    * static_cast<float>((s0 >> (sh + 8)) & 63u);
                            const float dm2 = dmin * static_cast<float>((s1 >> (sh + 8)) & 63u);
                            const uint32_t qv = q32[lane];
                            const uint32_t u1 = 1u << (grp2 * 2), u2 = 2u << (grp2 * 2);
                            auto q_lo = [&](int i) -> float {
                                uint32_t by = (qv >> (i * 8)) & 0xFu;
                                if constexpr (WType == GGML_Q5_K) by += (((hv >> (i * 8)) & u1) ? 16u : 0u);
                                return static_cast<float>(by);
                            };
                            auto q_hi = [&](int i) -> float {
                                uint32_t by = (qv >> (i * 8 + 4)) & 0xFu;
                                if constexpr (WType == GGML_Q5_K) by += (((hv >> (i * 8)) & u2) ? 16u : 0u);
                                return static_cast<float>(by);
                            };
                            const float wl0 = q_lo(0), wl1 = q_lo(1), wl2 = q_lo(2), wl3 = q_lo(3);
                            const float wh0 = q_hi(0), wh1 = q_hi(1), wh2 = q_hi(2), wh3 = q_hi(3);
                            const int off0 = k_base + grp2 * 64 + l4;
                            #pragma unroll
                            for (int m = 0; m < M_BATCH; ++m) {
                                const float* xm = X + static_cast<size_t>(m) * K + off0;
                                const sycl::float4 xl = *reinterpret_cast<const sycl::float4*>(xm);
                                const sycl::float4 xh = *reinterpret_cast<const sycl::float4*>(xm + 32);
                                const float sl   = mac(mac(mac(wl0 * xl.x(), wl1, xl.y()), wl2, xl.z()), wl3, xl.w());
                                const float xl_s = xl.x() + xl.y() + xl.z() + xl.w();
                                const float sh_a = mac(mac(mac(wh0 * xh.x(), wh1, xh.y()), wh2, xh.z()), wh3, xh.w());
                                const float xh_s = xh.x() + xh.y() + xh.z() + xh.w();
                                acc[r][m] = mac(mac(mac(mac(acc[r][m], d1, sl), -dm1, xl_s), d2, sh_a), -dm2, xh_s);
                            }
                        }
                        {
                            const uint32_t b_lo0 = (s2 >> (sh + 0)) & 0xFFu, b_lo1 = (s2 >> (sh + 8)) & 0xFFu;
                            const float d1  = d    * static_cast<float>((b_lo0 & 0xFu) | (((s0 >> (sh + 0)) & 0xC0u) >> 2));
                            const float dm1 = dmin * static_cast<float>((b_lo0 >> 4)   | (((s1 >> (sh + 0)) & 0xC0u) >> 2));
                            const float d2  = d    * static_cast<float>((b_lo1 & 0xFu) | (((s0 >> (sh + 8)) & 0xC0u) >> 2));
                            const float dm2 = dmin * static_cast<float>((b_lo1 >> 4)   | (((s1 >> (sh + 8)) & 0xC0u) >> 2));
                            const uint32_t qv = q32[16 + lane];
                            const uint32_t u1 = 1u << ((2 + grp2) * 2), u2 = 2u << ((2 + grp2) * 2);
                            auto q_lo = [&](int i) -> float {
                                uint32_t by = (qv >> (i * 8)) & 0xFu;
                                if constexpr (WType == GGML_Q5_K) by += (((hv >> (i * 8)) & u1) ? 16u : 0u);
                                return static_cast<float>(by);
                            };
                            auto q_hi = [&](int i) -> float {
                                uint32_t by = (qv >> (i * 8 + 4)) & 0xFu;
                                if constexpr (WType == GGML_Q5_K) by += (((hv >> (i * 8)) & u2) ? 16u : 0u);
                                return static_cast<float>(by);
                            };
                            const float wl0 = q_lo(0), wl1 = q_lo(1), wl2 = q_lo(2), wl3 = q_lo(3);
                            const float wh0 = q_hi(0), wh1 = q_hi(1), wh2 = q_hi(2), wh3 = q_hi(3);
                            const int off1 = k_base + (2 + grp2) * 64 + l4;
                            #pragma unroll
                            for (int m = 0; m < M_BATCH; ++m) {
                                const float* xm = X + static_cast<size_t>(m) * K + off1;
                                const sycl::float4 xl = *reinterpret_cast<const sycl::float4*>(xm);
                                const sycl::float4 xh = *reinterpret_cast<const sycl::float4*>(xm + 32);
                                const float sl   = mac(mac(mac(wl0 * xl.x(), wl1, xl.y()), wl2, xl.z()), wl3, xl.w());
                                const float xl_s = xl.x() + xl.y() + xl.z() + xl.w();
                                const float sh_a = mac(mac(mac(wh0 * xh.x(), wh1, xh.y()), wh2, xh.z()), wh3, xh.w());
                                const float xh_s = xh.x() + xh.y() + xh.z() + xh.w();
                                acc[r][m] = mac(mac(mac(mac(acc[r][m], d1, sl), -dm1, xl_s), d2, sh_a), -dm2, xh_s);
                            }
                        }
                    }
                }
            }
        } else if constexpr (WType == GGML_Q6_K) {
            // Barrier-free coalesced 64B Q6_K decoder:
            //   lane 0..7  (q_sel=0) -> ql_h[0..31],  qh bits (0..1, 4..5), X offsets (0..31, 64..95)
            //   lane 8..15 (q_sel=1) -> ql_h[32..63], qh bits (2..3, 6..7), X offsets (32..63, 96..127)
            const int q_sel     = lane >> 3;
            const int l4        = (lane & 7) * 4;
            const int is        = (lane >> 2) & 1;
            const int qh_sh_lo  = q_sel * 2;
            const int qh_sh_hi  = 4 + q_sel * 2;
            const int sc_idx_lo = q_sel * 2 + is;
            const int sc_idx_hi = 4 + q_sel * 2 + is;

            for (int b = 0; b < n_blocks; ++b) {
                const size_t boff = static_cast<size_t>(b) * 210;
                const int k_base = b * 256;
                float d_r[R];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    d_r[r] = f16_bits_to_f32(rd_u16_a2(wr[r] + boff + 208));
                }
                #pragma unroll
                for (int half_i = 0; half_i < 2; ++half_i) {
                    const int x_off = k_base + half_i * 128 + q_sel * 32 + l4;
                    if constexpr (R == 1 && M_BATCH >= 5) {
                        const uint8_t* blk = wr[0] + boff;
                        const int8_t* sc_h = reinterpret_cast<const int8_t*>(blk + 192 + half_i * 8);
                        const float sc_lo = d_r[0] * static_cast<float>(sc_h[sc_idx_lo]);
                        const float sc_hi = d_r[0] * static_cast<float>(sc_h[sc_idx_hi]);
                        const uint32_t qlv = rd_u32_a2(blk + half_i * 64 + lane * 4);
                        const uint32_t qhv = rd_u32_a2(blk + 128 + half_i * 32 + l4);
                        const float wl0 = static_cast<float>(static_cast<int>(((qlv >>  0) & 0xFu) | (((qhv >> ( 0 + qh_sh_lo)) & 3u) << 4)) - 32);
                        const float wh0 = static_cast<float>(static_cast<int>(((qlv >>  4) & 0xFu) | (((qhv >> ( 0 + qh_sh_hi)) & 3u) << 4)) - 32);
                        const float wl1 = static_cast<float>(static_cast<int>(((qlv >>  8) & 0xFu) | (((qhv >> ( 8 + qh_sh_lo)) & 3u) << 4)) - 32);
                        const float wh1 = static_cast<float>(static_cast<int>(((qlv >> 12) & 0xFu) | (((qhv >> ( 8 + qh_sh_hi)) & 3u) << 4)) - 32);
                        const float wl2 = static_cast<float>(static_cast<int>(((qlv >> 16) & 0xFu) | (((qhv >> (16 + qh_sh_lo)) & 3u) << 4)) - 32);
                        const float wh2 = static_cast<float>(static_cast<int>(((qlv >> 20) & 0xFu) | (((qhv >> (16 + qh_sh_hi)) & 3u) << 4)) - 32);
                        const float wl3 = static_cast<float>(static_cast<int>(((qlv >> 24) & 0xFu) | (((qhv >> (24 + qh_sh_lo)) & 3u) << 4)) - 32);
                        const float wh3 = static_cast<float>(static_cast<int>(((qlv >> 28) & 0xFu) | (((qhv >> (24 + qh_sh_hi)) & 3u) << 4)) - 32);
                        #pragma unroll
                        for (int m = 0; m < M_BATCH; ++m) {
                            const float* xm = X + static_cast<size_t>(m) * K + x_off;
                            const sycl::float4 xl = *reinterpret_cast<const sycl::float4*>(xm);
                            const sycl::float4 xh = *reinterpret_cast<const sycl::float4*>(xm + 64);
                            const float dl = mac(mac(mac(wl0 * xl.x(), wl1, xl.y()), wl2, xl.z()), wl3, xl.w());
                            const float dh = mac(mac(mac(wh0 * xh.x(), wh1, xh.y()), wh2, xh.z()), wh3, xh.w());
                            acc[0][m] = mac(mac(acc[0][m], sc_lo, dl), sc_hi, dh);
                        }
                    } else {
                        sycl::float4 xl[M_BATCH], xh[M_BATCH];
                        #pragma unroll
                        for (int m = 0; m < M_BATCH; ++m) {
                            const float* xm = X + static_cast<size_t>(m) * K + x_off;
                            xl[m] = *reinterpret_cast<const sycl::float4*>(xm);
                            xh[m] = *reinterpret_cast<const sycl::float4*>(xm + 64);
                        }
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const uint8_t* blk = wr[r] + boff;
                            const int8_t* sc_h = reinterpret_cast<const int8_t*>(blk + 192 + half_i * 8);
                            const float sc_lo = d_r[r] * static_cast<float>(sc_h[sc_idx_lo]);
                            const float sc_hi = d_r[r] * static_cast<float>(sc_h[sc_idx_hi]);
                            const uint32_t qlv = rd_u32_a2(blk + half_i * 64 + lane * 4);
                            const uint32_t qhv = rd_u32_a2(blk + 128 + half_i * 32 + l4);
                            const float wl0 = static_cast<float>(static_cast<int>(((qlv >>  0) & 0xFu) | (((qhv >> ( 0 + qh_sh_lo)) & 3u) << 4)) - 32);
                            const float wh0 = static_cast<float>(static_cast<int>(((qlv >>  4) & 0xFu) | (((qhv >> ( 0 + qh_sh_hi)) & 3u) << 4)) - 32);
                            const float wl1 = static_cast<float>(static_cast<int>(((qlv >>  8) & 0xFu) | (((qhv >> ( 8 + qh_sh_lo)) & 3u) << 4)) - 32);
                            const float wh1 = static_cast<float>(static_cast<int>(((qlv >> 12) & 0xFu) | (((qhv >> ( 8 + qh_sh_hi)) & 3u) << 4)) - 32);
                            const float wl2 = static_cast<float>(static_cast<int>(((qlv >> 16) & 0xFu) | (((qhv >> (16 + qh_sh_lo)) & 3u) << 4)) - 32);
                            const float wh2 = static_cast<float>(static_cast<int>(((qlv >> 20) & 0xFu) | (((qhv >> (16 + qh_sh_hi)) & 3u) << 4)) - 32);
                            const float wl3 = static_cast<float>(static_cast<int>(((qlv >> 24) & 0xFu) | (((qhv >> (24 + qh_sh_lo)) & 3u) << 4)) - 32);
                            const float wh3 = static_cast<float>(static_cast<int>(((qlv >> 28) & 0xFu) | (((qhv >> (24 + qh_sh_hi)) & 3u) << 4)) - 32);
                            #pragma unroll
                            for (int m = 0; m < M_BATCH; ++m) {
                                const float dl = mac(mac(mac(wl0 * xl[m].x(), wl1, xl[m].y()), wl2, xl[m].z()), wl3, xl[m].w());
                                const float dh = mac(mac(mac(wh0 * xh[m].x(), wh1, xh[m].y()), wh2, xh[m].z()), wh3, xh[m].w());
                                acc[r][m] = mac(mac(acc[r][m], sc_lo, dl), sc_hi, dh);
                            }
                        }
                    }
                }
            }
        } else if constexpr (WType == GGML_Q6_K_P) {
            const size_t b_tot = static_cast<size_t>(N) * static_cast<size_t>(n_blocks);
            const uint8_t*  ql_base = W;
            const uint8_t*  qh_base = W + b_tot * 128u;
            const int8_t*   sc_base = reinterpret_cast<const int8_t*>(W + b_tot * 192u);
            const uint16_t* d_base  = reinterpret_cast<const uint16_t*>(W + b_tot * 208u);
            const float* xp[M_BATCH];
            #pragma unroll
            for (int m = 0; m < M_BATCH; ++m) xp[m] = X + static_cast<size_t>(m) * K;
            size_t blk0[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const int rr = (r < n_act) ? (row0 + r) : row0;
                blk0[r] = static_cast<size_t>(rr) * static_cast<size_t>(n_blocks);
            }
            dot_q6kp_rows_multi<R, M_BATCH>(lane, ql_base, qh_base, sc_base, d_base, blk0, n_blocks, xp, acc);
        } else if constexpr (WType == GGML_Q4_K_P || WType == GGML_Q5_K_P) {
            constexpr bool IS_Q5 = (WType == GGML_Q5_K_P);
            const size_t b_tot = static_cast<size_t>(N) * static_cast<size_t>(n_blocks);
            const uint8_t* qs_base = W;
            const uint8_t* qh_base = IS_Q5 ? (W + b_tot * 128u) : nullptr;
            const sycl::uint4* hdr_base = reinterpret_cast<const sycl::uint4*>(W + b_tot * (IS_Q5 ? 160u : 128u));
            const float* xp[M_BATCH];
            #pragma unroll
            for (int m = 0; m < M_BATCH; ++m) xp[m] = X + static_cast<size_t>(m) * K;
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const int rr = (r < n_act) ? (row0 + r) : row0;
                const size_t blk0 = static_cast<size_t>(rr) * static_cast<size_t>(n_blocks);
                dot_k45p_row_multi<IS_Q5, M_BATCH>(lane, qs_base + blk0 * 128u,
                                                   IS_Q5 ? (qh_base + blk0 * 32u) : nullptr,
                                                   hdr_base + blk0, n_blocks, xp, acc[r]);
            }
        } else if constexpr (WType == GGML_BF16 || WType == GGML_F16) {
            const bool vec8 = (WType == GGML_BF16) && ((K & 127) == 0)
                           && ((reinterpret_cast<uintptr_t>(W) & 15u) == 0u)
                           && ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u);
            const bool vec4 = ((K & 63) == 0)
                           && ((reinterpret_cast<uintptr_t>(W) & 7u) == 0u)
                           && ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u);
            if (vec8) {
                for (int k = lane * 8; k < K; k += B70_SG * 8) {
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const sycl::uint4 raw = *reinterpret_cast<const sycl::uint4*>(wr[r] + static_cast<size_t>(k) * 2);
                        const float w0 = bf16_bits_to_f32(static_cast<uint16_t>(raw.x() & 0xFFFFu));
                        const float w1 = bf16_bits_to_f32(static_cast<uint16_t>(raw.x() >> 16));
                        const float w2 = bf16_bits_to_f32(static_cast<uint16_t>(raw.y() & 0xFFFFu));
                        const float w3 = bf16_bits_to_f32(static_cast<uint16_t>(raw.y() >> 16));
                        const float w4 = bf16_bits_to_f32(static_cast<uint16_t>(raw.z() & 0xFFFFu));
                        const float w5 = bf16_bits_to_f32(static_cast<uint16_t>(raw.z() >> 16));
                        const float w6 = bf16_bits_to_f32(static_cast<uint16_t>(raw.w() & 0xFFFFu));
                        const float w7 = bf16_bits_to_f32(static_cast<uint16_t>(raw.w() >> 16));
                        #pragma unroll
                        for (int m = 0; m < M_BATCH; ++m) {
                            const float* xp = X + static_cast<size_t>(m) * K + k;
                            const sycl::float4 x0 = *reinterpret_cast<const sycl::float4*>(xp);
                            const sycl::float4 x1 = *reinterpret_cast<const sycl::float4*>(xp + 4);
                            float a = acc[r][m];
                            a = mac(a, w0, x0.x());
                            a = mac(a, w1, x0.y());
                            a = mac(a, w2, x0.z());
                            a = mac(a, w3, x0.w());
                            a = mac(a, w4, x1.x());
                            a = mac(a, w5, x1.y());
                            a = mac(a, w6, x1.z());
                            a = mac(a, w7, x1.w());
                            acc[r][m] = a;
                        }
                    }
                }
            } else if (vec4) {
                for (int k = lane * 4; k < K; k += B70_SG * 4) {
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const sycl::uint2 raw = *reinterpret_cast<const sycl::uint2*>(wr[r] + static_cast<size_t>(k) * 2);
                        float w0, w1, w2, w3;
                        if constexpr (WType == GGML_BF16) {
                            w0 = bf16_bits_to_f32(static_cast<uint16_t>(raw.x() & 0xFFFFu));
                            w1 = bf16_bits_to_f32(static_cast<uint16_t>(raw.x() >> 16));
                            w2 = bf16_bits_to_f32(static_cast<uint16_t>(raw.y() & 0xFFFFu));
                            w3 = bf16_bits_to_f32(static_cast<uint16_t>(raw.y() >> 16));
                        } else {
                            w0 = f16_bits_to_f32(static_cast<uint16_t>(raw.x() & 0xFFFFu));
                            w1 = f16_bits_to_f32(static_cast<uint16_t>(raw.x() >> 16));
                            w2 = f16_bits_to_f32(static_cast<uint16_t>(raw.y() & 0xFFFFu));
                            w3 = f16_bits_to_f32(static_cast<uint16_t>(raw.y() >> 16));
                        }
                        #pragma unroll
                        for (int m = 0; m < M_BATCH; ++m) {
                            const sycl::float4 xv = *reinterpret_cast<const sycl::float4*>(X + static_cast<size_t>(m) * K + k);
                            acc[r][m] = mac(acc[r][m], w0, xv.x());
                            acc[r][m] = mac(acc[r][m], w1, xv.y());
                            acc[r][m] = mac(acc[r][m], w2, xv.z());
                            acc[r][m] = mac(acc[r][m], w3, xv.w());
                        }
                    }
                }
            } else {
                for (int k = lane; k < K; k += B70_SG) {
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint16_t bits = reinterpret_cast<const uint16_t*>(wr[r])[k];
                        const float wv = (WType == GGML_BF16) ? bf16_bits_to_f32(bits) : f16_bits_to_f32(bits);
                        #pragma unroll
                        for (int m = 0; m < M_BATCH; ++m) {
                            acc[r][m] = mac(acc[r][m], wv, X[static_cast<size_t>(m) * K + k]);
                        }
                    }
                }
            }
        } else if constexpr (WType == GGML_F32) {
            const bool vec4 = ((K & 63) == 0)
                           && ((reinterpret_cast<uintptr_t>(W) & 15u) == 0u)
                           && ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u);
            if (vec4) {
                for (int k = lane * 4; k < K; k += B70_SG * 4) {
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const sycl::float4 wv = *reinterpret_cast<const sycl::float4*>(wr[r] + static_cast<size_t>(k) * 4);
                        #pragma unroll
                        for (int m = 0; m < M_BATCH; ++m) {
                            const sycl::float4 xv = *reinterpret_cast<const sycl::float4*>(X + static_cast<size_t>(m) * K + k);
                            acc[r][m] = mac(acc[r][m], wv.x(), xv.x());
                            acc[r][m] = mac(acc[r][m], wv.y(), xv.y());
                            acc[r][m] = mac(acc[r][m], wv.z(), xv.z());
                            acc[r][m] = mac(acc[r][m], wv.w(), xv.w());
                        }
                    }
                }
            } else {
                for (int k = lane; k < K; k += B70_SG) {
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const float wv = reinterpret_cast<const float*>(wr[r])[k];
                        #pragma unroll
                        for (int m = 0; m < M_BATCH; ++m) {
                            acc[r][m] = mac(acc[r][m], wv, X[static_cast<size_t>(m) * K + k]);
                        }
                    }
                }
            }
        } else if constexpr (WType == GGML_NVFP4) {
            // Match the lane mapping and both scaled MACs of the single-row R=4 kernel.
            const int s0 = lane >> 3;
            const int j = lane & 7;
            for (int b = 0; b < n_blocks; ++b) {
                const size_t boff = static_cast<size_t>(b) * 36;
                const int k0 = b * 64 + s0 * 16 + j;
                const int k1 = k0 + 32;
                if constexpr (R == 1 && M_BATCH >= 5) {
                    const uint8_t* blk = wr[0] + boff;
                    const float d0 = ue4m3_to_f32(blk[s0]), d1 = ue4m3_to_f32(blk[s0 + 2]);
                    const uint8_t q0 = blk[4 + s0 * 8 + j], q1 = blk[4 + (s0 + 2) * 8 + j];
                    const float wa0 = nvfp4_val(q0 & 0x0F), wb0 = nvfp4_val(q0 >> 4);
                    const float wa1 = nvfp4_val(q1 & 0x0F), wb1 = nvfp4_val(q1 >> 4);
                    #pragma unroll
                    for (int m = 0; m < M_BATCH; ++m) {
                        const float* xm = X + static_cast<size_t>(m) * K;
                        acc[0][m] = mac(acc[0][m], d0, wa0 * xm[k0] + wb0 * xm[k0 + 8]);
                        acc[0][m] = mac(acc[0][m], d1, wa1 * xm[k1] + wb1 * xm[k1 + 8]);
                    }
                } else {
                    float xa0[M_BATCH], xb0[M_BATCH], xa1[M_BATCH], xb1[M_BATCH];
                    #pragma unroll
                    for (int m = 0; m < M_BATCH; ++m) {
                        const float* xm = X + static_cast<size_t>(m) * K;
                        xa0[m] = xm[k0]; xb0[m] = xm[k0 + 8];
                        xa1[m] = xm[k1]; xb1[m] = xm[k1 + 8];
                    }
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint8_t* blk = wr[r] + boff;
                        const float d0 = ue4m3_to_f32(blk[s0]), d1 = ue4m3_to_f32(blk[s0 + 2]);
                        const uint8_t q0 = blk[4 + s0 * 8 + j], q1 = blk[4 + (s0 + 2) * 8 + j];
                        const float wa0 = nvfp4_val(q0 & 0x0F), wb0 = nvfp4_val(q0 >> 4);
                        const float wa1 = nvfp4_val(q1 & 0x0F), wb1 = nvfp4_val(q1 >> 4);
                        #pragma unroll
                        for (int m = 0; m < M_BATCH; ++m) {
                            acc[r][m] = mac(acc[r][m], d0, wa0 * xa0[m] + wb0 * xb0[m]);
                            acc[r][m] = mac(acc[r][m], d1, wa1 * xa1[m] + wb1 * xb1[m]);
                        }
                    }
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            const float bv = (bias && r < n_act) ? bias[row] : 0.0f;
            #pragma unroll
            for (int m = 0; m < M_BATCH; ++m) {
                const float tot = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>());
                if (lane == 0 && r < n_act) {
                    const size_t idx = static_cast<size_t>(m) * N + row;
                    if (add_to_y) Y[idx] += tot + bv;
                    else          Y[idx]  = tot + bv;
                }
            }
        }
    }
};

template <uint32_t WType, int M_BATCH, int R>
inline void launch_gemv_mr(
    sycl::queue& q,
    const uint8_t* W,
    const float* X,
    float* Y,
    int N, int K,
    const float* bias = nullptr,
    bool add_to_y = false
) {
    constexpr int WG_SG = GemvMRKernel<WType, M_BATCH, R>::WG_SG;
    constexpr int WG_ROWS = GemvMRKernel<WType, M_BATCH, R>::WG_ROWS;
    const size_t row_bytes = ggml_row_bytes(WType, K);
    const int n_blocks = K / static_cast<int>(ggml_block_elems(WType));
    const int num_wgs = (N + WG_ROWS - 1) / WG_ROWS;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(num_wgs * WG_SG * B70_SG, WG_SG * B70_SG),
        GemvMRKernel<WType, M_BATCH, R>{W, X, Y, bias, row_bytes, N, K, n_blocks, add_to_y}
    ));
}

template <uint32_t WType>
constexpr bool gemv_mr_supported() {
    return WType == GGML_Q8_0_P || WType == GGML_Q8_0 || WType == GGML_Q4_K || WType == GGML_Q5_K ||
           WType == GGML_Q6_K || WType == GGML_Q4_K_P || WType == GGML_Q5_K_P || WType == GGML_Q6_K_P ||
           WType == GGML_BF16 || WType == GGML_F16 || WType == GGML_F32 || WType == GGML_NVFP4;
}

// High-BW ESIMD Planar Q8_0_P Decode GEMV (1 thread/row, grf_size<128>, 0 B spill, 128B LSC bursts!)
// Per-row arithmetic is independent of M_CONST and identical to the R=2 kernel
// below, so verify mode may run M = 1..8 rows in one weight pass (Wave-8C);
// M_CONST > 4 compiles in the wide GRF (verify-only instantiations).
template <int M_CONST>
struct GemvQ8PEsimdKernel {
    const uint8_t* W;
    const float* X;
    float* Y;
    const float* bias;
    int N, K, n_blocks;
    bool add_to_y;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<::b70::verify_wide_grf(M_CONST, 4)>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<16>};
        const int row = static_cast<int>(it.get_global_id(0));
        if (row >= N) return;

        const uint8_t* qr = W + static_cast<size_t>(row) * static_cast<size_t>(K);
        const uint16_t* dr = reinterpret_cast<const uint16_t*>(W + static_cast<size_t>(N) * static_cast<size_t>(K))
                           + static_cast<size_t>(row) * static_cast<size_t>(n_blocks);

        es::simd<float, 32> acc[M_CONST];
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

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
                    for (int m = 0; m < M_CONST; ++m) {
                        const es::simd<float, 32> xf = es::block_load<float, 32>(X + static_cast<size_t>(m) * K + k_off, al);
                        acc[m] += wfd * xf;
                    }
                }
            }
        }

        const float bv = bias ? bias[row] : 0.0f;
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const float tot = es::reduce<float>(acc[m], std::plus<>{}) + bv;
            const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(row);
            if (add_to_y) Y[idx] += tot;
            else          Y[idx]  = tot;
        }
    }
};

// High-BW ESIMD R=2 Planar Q8_0_P Decode GEMV (2 rows/thread, halves X traffic + 2x weight MLP, grf_size<128>!)
template <int M_CONST>
struct GemvQ8PR2EsimdKernel {
    const uint8_t* W;
    const float* X;
    float* Y;
    const float* bias;
    int N, K, n_blocks;
    bool add_to_y;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<::b70::verify_wide_grf(M_CONST, 4)>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<16>};
        const int row0 = static_cast<int>(it.get_global_id(0)) * 2;
        if (row0 >= N) return;
        const int row1 = (row0 + 1 < N) ? (row0 + 1) : row0;

        const uint8_t* qr0 = W + static_cast<size_t>(row0) * static_cast<size_t>(K);
        const uint8_t* qr1 = W + static_cast<size_t>(row1) * static_cast<size_t>(K);
        const uint16_t* ds_base = reinterpret_cast<const uint16_t*>(W + static_cast<size_t>(N) * static_cast<size_t>(K));
        const uint16_t* dr0 = ds_base + static_cast<size_t>(row0) * static_cast<size_t>(n_blocks);
        const uint16_t* dr1 = ds_base + static_cast<size_t>(row1) * static_cast<size_t>(n_blocks);

        es::simd<float, 32> acc0[M_CONST], acc1[M_CONST];
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

        for (int b0 = 0; b0 < n_blocks; b0 += 8) {
            es::simd<uint16_t, 8> d0_u = es::block_load<uint16_t, 8>(dr0 + b0, al);
            es::simd<uint16_t, 8> d1_u = es::block_load<uint16_t, 8>(dr1 + b0, al);
            const es::simd<float, 8> df0 = es::simd<sycl::half, 8>(d0_u.bit_cast_view<sycl::half>());
            const es::simd<float, 8> df1 = es::simd<sycl::half, 8>(d1_u.bit_cast_view<sycl::half>());
            #pragma unroll
            for (int s4 = 0; s4 < 2; ++s4) {
                const int b_base = b0 + s4 * 4;
                es::simd<uint32_t, 32> qw0 = es::block_load<uint32_t, 32>(
                    reinterpret_cast<const uint32_t*>(qr0 + static_cast<size_t>(b_base) * 32u), al);
                es::simd<uint32_t, 32> qw1 = es::block_load<uint32_t, 32>(
                    reinterpret_cast<const uint32_t*>(qr1 + static_cast<size_t>(b_base) * 32u), al);
                auto cb0 = qw0.bit_cast_view<int8_t>();
                auto cb1 = qw1.bit_cast_view<int8_t>();
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const es::simd<float, 32> w0 = es::simd<float, 32>(cb0.template select<32, 1>(j * 32)) * float(df0[s4 * 4 + j]);
                    const es::simd<float, 32> w1 = es::simd<float, 32>(cb1.template select<32, 1>(j * 32)) * float(df1[s4 * 4 + j]);
                    const int k_off = (b_base + j) * 32;
                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) {
                        const es::simd<float, 32> xf = es::block_load<float, 32>(X + static_cast<size_t>(m) * K + k_off, al);
                        acc0[m] += w0 * xf;
                        acc1[m] += w1 * xf;
                    }
                }
            }
        }

        const float bv0 = bias ? bias[row0] : 0.0f;
        const float bv1 = (bias && row0 + 1 < N) ? bias[row1] : 0.0f;
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const float t0 = es::reduce<float>(acc0[m], std::plus<>{}) + bv0;
            const size_t i0 = static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(row0);
            if (add_to_y) Y[i0] += t0;
            else          Y[i0]  = t0;
            if (row0 + 1 < N) {
                const float t1 = es::reduce<float>(acc1[m], std::plus<>{}) + bv1;
                const size_t i1 = i0 + 1u;
                if (add_to_y) Y[i1] += t1;
                else          Y[i1]  = t1;
            }
        }
    }
};

template <int M_CONST>
inline void launch_gemv_q8p_esimd(
    sycl::queue& q,
    const uint8_t* W, const float* X, float* Y,
    int N, int K,
    const float* bias = nullptr,
    bool add_to_y = false
) {
    constexpr int WG = 16;  // <= 32 threads: also valid for the 256-GRF M_CONST > 4 instantiations
    const int n_blocks = K / 32;
    if constexpr (M_CONST <= 2 || M_CONST >= 5) {
        if (N >= 4096 && K >= 2048) {
            const int n_pairs = (N + 1) / 2;
            const size_t glob = static_cast<size_t>((n_pairs + WG - 1) / WG) * WG;
            prof_emit(q.parallel_for(
                sycl::nd_range<1>(glob, WG),
                GemvQ8PR2EsimdKernel<M_CONST>{W, X, Y, bias, N, K, n_blocks, add_to_y}
            ));
            return;
        }
    }
    const size_t glob = static_cast<size_t>((N + WG - 1) / WG) * WG;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(glob, WG),
        GemvQ8PEsimdKernel<M_CONST>{W, X, Y, bias, N, K, n_blocks, add_to_y}
    ));
}

// High-BW ESIMD Planar Q4_0_P Decode GEMV (output-row tiles, 128 GRF for every M).
// Within each 16-K group, dword 0 packs K+0..3 low / K+4..7 high and dword 1
// packs K+8..11 low / K+12..15 high; dequantization is (nibble - 8) * fp16_scale.
// Shared block-major Q4_0_P tile: SIMD lanes are output rows, not K. Quant
// dwords are [K/16][2][N], scales are [K/32][N]. KS partial sums reduce in SLM.
template <int M_CONST, int NT, int KS, int TPW>
SYCL_ESIMD_FUNCTION inline void q40p_tiled_rows(
    sycl::nd_item<1> it, const uint8_t* W, const float* X, float* Y,
    const float* bias, int N, int K, int n_blocks, bool add_to_y
) {
    namespace es = sycl::ext::intel::esimd;
    constexpr auto al = es::properties{es::alignment<16>};
    static_assert(NT == 16 || NT == 32);
    es::slm_init(TPW * KS * M_CONST * NT * sizeof(float));
    const int lid = static_cast<int>(it.get_local_id(0));
    const int lt = lid / KS;
    const int ks = lid - lt * KS;
    const int n0 = (static_cast<int>(it.get_group(0)) * TPW + lt) * NT;
    const uint32_t* qp = reinterpret_cast<const uint32_t*>(W);
    const uint16_t* dp = reinterpret_cast<const uint16_t*>(W + static_cast<size_t>(N) * static_cast<size_t>(K / 2));

    es::simd<float, NT> acc[M_CONST];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;
    for (int ur = ks; ur < n_blocks / 2; ur += KS) {
        es::simd<uint16_t, NT> du0 = es::block_load<uint16_t, NT>(dp + static_cast<size_t>(ur * 2) * N + n0, al);
        es::simd<uint16_t, NT> du1 = es::block_load<uint16_t, NT>(dp + static_cast<size_t>(ur * 2 + 1) * N + n0, al);
        const es::simd<float, NT> df0 = es::simd<sycl::half, NT>(du0.template bit_cast_view<sycl::half>());
        const es::simd<float, NT> df1 = es::simd<sycl::half, NT>(du1.template bit_cast_view<sycl::half>());
        const int r_ur = ur * 8;
        es::simd<uint32_t, NT> qw0 = es::block_load<uint32_t, NT>(qp + static_cast<size_t>(r_ur) * N + n0, al);
        es::simd<uint32_t, NT> qw1 = es::block_load<uint32_t, NT>(qp + static_cast<size_t>(r_ur + 1) * N + n0, al);
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const es::simd<float, NT> df = (g < 2) ? df0 : df1;
            const int kg = ur * 64 + g * 16;
            es::simd<float, 16> xv[M_CONST];
            float sx[M_CONST];
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                xv[m] = es::block_load<float, 16>(X + static_cast<size_t>(m) * K + kg, al);
                sx[m] = es::reduce<float>(xv[m], std::plus<>{});
            }
            es::simd<uint32_t, NT> qw0_n = 0u, qw1_n = 0u;
            if (g < 3) {
                const int rn = r_ur + (g + 1) * 2;
                qw0_n = es::block_load<uint32_t, NT>(qp + static_cast<size_t>(rn) * N + n0, al);
                qw1_n = es::block_load<uint32_t, NT>(qp + static_cast<size_t>(rn + 1) * N + n0, al);
            }
            es::simd<float, NT> gacc[M_CONST];
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) gacc[m] = 0.0f;
            {
                es::simd<uint32_t, NT> lo4 = qw0 & 0x0F0F0F0Fu;
                es::simd<uint32_t, NT> hi4 = (qw0 >> 4u) & 0x0F0F0F0Fu;
                auto lb = lo4.template bit_cast_view<uint8_t>();
                auto hb = hi4.template bit_cast_view<uint8_t>();
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const es::simd<float, NT> ql = es::simd<float, NT>(lb.template select<NT, 4>(j));
                    const es::simd<float, NT> qh = es::simd<float, NT>(hb.template select<NT, 4>(j));
                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) {
                        gacc[m] += ql * static_cast<float>(xv[m][j]);
                        gacc[m] += qh * static_cast<float>(xv[m][4 + j]);
                    }
                }
            }
            {
                es::simd<uint32_t, NT> lo4 = qw1 & 0x0F0F0F0Fu;
                es::simd<uint32_t, NT> hi4 = (qw1 >> 4u) & 0x0F0F0F0Fu;
                auto lb = lo4.template bit_cast_view<uint8_t>();
                auto hb = hi4.template bit_cast_view<uint8_t>();
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const es::simd<float, NT> ql = es::simd<float, NT>(lb.template select<NT, 4>(j));
                    const es::simd<float, NT> qh = es::simd<float, NT>(hb.template select<NT, 4>(j));
                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) {
                        gacc[m] += ql * static_cast<float>(xv[m][8 + j]);
                        gacc[m] += qh * static_cast<float>(xv[m][12 + j]);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) acc[m] += (gacc[m] - 8.0f * sx[m]) * df;
            if (g < 3) { qw0 = qw0_n; qw1 = qw1_n; }
        }
    }

    const uint32_t slm_base = static_cast<uint32_t>((lt * KS + ks) * M_CONST * NT * sizeof(float));
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m)
        es::slm_block_store<float, NT>(slm_base + static_cast<uint32_t>(m * NT * sizeof(float)), acc[m]);
    es::barrier();
    if (ks == 0) {
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            #pragma unroll
            for (int t = 1; t < KS; ++t) {
                const uint32_t off = static_cast<uint32_t>(((lt * KS + t) * M_CONST + m) * NT * sizeof(float));
                acc[m] += es::slm_block_load<float, NT>(off);
            }
            if (bias) acc[m] += es::block_load<float, NT>(bias + n0, al);
            float* ym = Y + static_cast<size_t>(m) * N + n0;
            if (add_to_y) acc[m] += es::block_load<float, NT>(ym, al);
            es::block_store<float, NT>(ym, acc[m], al);
        }
    }
}

template <int M_CONST, int KS = 16, int TPW = 1>
struct GemvQ40PEsimdKernel {
    static_assert(M_CONST >= 1 && M_CONST <= 8);
    const uint8_t* W;
    const float* X;
    float* Y;
    const float* bias;
    int N, K, n_blocks;
    bool add_to_y;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        q40p_tiled_rows<M_CONST, 16, KS, TPW>(it, W, X, Y, bias, N, K, n_blocks, add_to_y);
    }
};

// Two-row-tile variant: 32 output rows per thread, four tiles per workgroup.
template <int M_CONST, int KS = 4, int TPW = 4>
struct GemvQ40PR2EsimdKernel {
    static_assert(M_CONST >= 1 && M_CONST <= 8);
    const uint8_t* W;
    const float* X;
    float* Y;
    const float* bias;
    int N, K, n_blocks;
    bool add_to_y;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        q40p_tiled_rows<M_CONST, 32, KS, TPW>(it, W, X, Y, bias, N, K, n_blocks, add_to_y);
    }
};

template <int M_CONST>
inline void launch_gemv_q40p_esimd(
    sycl::queue& q,
    const uint8_t* W, const float* X, float* Y,
    int N, int K,
    const float* bias = nullptr,
    bool add_to_y = false
) {
    static_assert(M_CONST >= 1 && M_CONST <= 8);
    constexpr int WG = 16;
    const int n_blocks = K / 32;
    if (N >= 4096 && (N % 128) == 0) {
        if constexpr (M_CONST == 8) {
            const size_t glob = static_cast<size_t>(N / 16) * 8;
            prof_emit(q.parallel_for(
                sycl::nd_range<1>(glob, WG),
                GemvQ40PEsimdKernel<M_CONST, 8, 2>{W, X, Y, bias, N, K, n_blocks, add_to_y}
            ));
        } else if constexpr (M_CONST == 7) {
            const size_t glob = static_cast<size_t>(N / 32) * 8;
            prof_emit(q.parallel_for(
                sycl::nd_range<1>(glob, WG),
                GemvQ40PR2EsimdKernel<M_CONST, 8, 2>{W, X, Y, bias, N, K, n_blocks, add_to_y}
            ));
        } else {
            const size_t glob = static_cast<size_t>(N / 32) * 4;
            prof_emit(q.parallel_for(
                sycl::nd_range<1>(glob, WG),
                GemvQ40PR2EsimdKernel<M_CONST>{W, X, Y, bias, N, K, n_blocks, add_to_y}
            ));
        }
        return;
    }
    const size_t glob = static_cast<size_t>(N / 16) * WG;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(glob, WG),
        GemvQ40PEsimdKernel<M_CONST>{W, X, Y, bias, N, K, n_blocks, add_to_y}
    ));
}

// High-BW ESIMD Lossless BF16 Decode GEMV (1 thread/row, grf_size<128>, 0 B spill, 128B LSC bursts!)
// PAIR (Wave-8C, verify only): every row uses the M=1 per-128-K pair form
// acc += w0*x0 + w1*x1 when K % 128 == 0, so M = 2..8 verify rows get the bits
// serial M=1 decode gets from this kernel. PAIR=false keeps the original
// one-product-per-64-K form for M > 1 (identical to the R=2 kernel below).
template <int M_CONST, bool PAIR = false>
struct GemvBf16EsimdKernel {
    const uint16_t* W;
    const float* X;
    float* Y;
    const float* bias;
    int N, K;
    bool add_to_y;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<::b70::verify_wide_grf(M_CONST, 4)>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<16>};
        const int row = static_cast<int>(it.get_global_id(0));
        if (row >= N) return;

        const uint16_t* wr = W + static_cast<size_t>(row) * static_cast<size_t>(K);
        es::simd<float, 64> acc[M_CONST];
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

        if constexpr (M_CONST == 1) {
            if ((K & 127) == 0) {
                for (int k = 0; k < K; k += 128) {
                    es::simd<uint16_t, 64> b0 = es::block_load<uint16_t, 64>(wr + k,      al);
                    es::simd<uint16_t, 64> b1 = es::block_load<uint16_t, 64>(wr + k + 64, al);
                    es::simd<float, 64> x0 = es::block_load<float, 64>(X + k,      al);
                    es::simd<float, 64> x1 = es::block_load<float, 64>(X + k + 64, al);
                    es::simd<uint32_t, 64> u0 = es::simd<uint32_t, 64>(b0) << 16u;
                    es::simd<uint32_t, 64> u1 = es::simd<uint32_t, 64>(b1) << 16u;
                    acc[0] += u0.bit_cast_view<float>() * x0 + u1.bit_cast_view<float>() * x1;
                }
            } else {
                for (int k = 0; k < K; k += 64) {
                    es::simd<uint16_t, 64> b0 = es::block_load<uint16_t, 64>(wr + k, al);
                    es::simd<float, 64> x0 = es::block_load<float, 64>(X + k, al);
                    es::simd<uint32_t, 64> u0 = es::simd<uint32_t, 64>(b0) << 16u;
                    acc[0] += u0.bit_cast_view<float>() * x0;
                }
            }
        } else if constexpr (PAIR) {
            if ((K & 127) == 0) {
                for (int k = 0; k < K; k += 128) {
                    es::simd<uint16_t, 64> b0 = es::block_load<uint16_t, 64>(wr + k,      al);
                    es::simd<uint16_t, 64> b1 = es::block_load<uint16_t, 64>(wr + k + 64, al);
                    es::simd<uint32_t, 64> u0 = es::simd<uint32_t, 64>(b0) << 16u;
                    es::simd<uint32_t, 64> u1 = es::simd<uint32_t, 64>(b1) << 16u;
                    const es::simd<float, 64> w0 = u0.bit_cast_view<float>();
                    const es::simd<float, 64> w1 = u1.bit_cast_view<float>();
                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) {
                        const float* xm = X + static_cast<size_t>(m) * K + k;
                        es::simd<float, 64> x0 = es::block_load<float, 64>(xm,      al);
                        es::simd<float, 64> x1 = es::block_load<float, 64>(xm + 64, al);
                        acc[m] += w0 * x0 + w1 * x1;
                    }
                }
            } else {
                for (int k = 0; k < K; k += 64) {
                    es::simd<uint16_t, 64> b0 = es::block_load<uint16_t, 64>(wr + k, al);
                    es::simd<uint32_t, 64> u0 = es::simd<uint32_t, 64>(b0) << 16u;
                    const es::simd<float, 64> wv = u0.bit_cast_view<float>();
                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) {
                        acc[m] += wv * es::block_load<float, 64>(X + static_cast<size_t>(m) * K + k, al);
                    }
                }
            }
        } else {
            for (int k = 0; k < K; k += 64) {
                es::simd<uint16_t, 64> b0 = es::block_load<uint16_t, 64>(wr + k, al);
                es::simd<uint32_t, 64> u0 = es::simd<uint32_t, 64>(b0) << 16u;
                const es::simd<float, 64> wv = u0.bit_cast_view<float>();
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    acc[m] += wv * es::block_load<float, 64>(X + static_cast<size_t>(m) * K + k, al);
                }
            }
        }

        const float bv = bias ? bias[row] : 0.0f;
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const float tot = es::reduce<float>(acc[m], std::plus<>{}) + bv;
            const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(row);
            if (add_to_y) Y[idx] += tot;
            else          Y[idx]  = tot;
        }
    }
};

// High-BW ESIMD R=2 Lossless BF16 Decode GEMV (2 rows/thread, halves X traffic + 2x weight MLP, grf_size<128>!)
template <int M_CONST>
struct GemvBf16R2EsimdKernel {
    const uint16_t* W;
    const float* X;
    float* Y;
    const float* bias;
    int N, K;
    bool add_to_y;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<::b70::verify_wide_grf(M_CONST, 4)>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<16>};
        const int row0 = static_cast<int>(it.get_global_id(0)) * 2;
        if (row0 >= N) return;
        const int row1 = (row0 + 1 < N) ? (row0 + 1) : row0;

        const uint16_t* wr0 = W + static_cast<size_t>(row0) * static_cast<size_t>(K);
        const uint16_t* wr1 = W + static_cast<size_t>(row1) * static_cast<size_t>(K);
        es::simd<float, 64> acc0[M_CONST], acc1[M_CONST];
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

        for (int k = 0; k < K; k += 64) {
            es::simd<uint16_t, 64> b0 = es::block_load<uint16_t, 64>(wr0 + k, al);
            es::simd<uint16_t, 64> b1 = es::block_load<uint16_t, 64>(wr1 + k, al);
            es::simd<uint32_t, 64> u0 = es::simd<uint32_t, 64>(b0) << 16u;
            es::simd<uint32_t, 64> u1 = es::simd<uint32_t, 64>(b1) << 16u;
            const es::simd<float, 64> w0 = u0.bit_cast_view<float>();
            const es::simd<float, 64> w1 = u1.bit_cast_view<float>();
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                const es::simd<float, 64> xf = es::block_load<float, 64>(X + static_cast<size_t>(m) * K + k, al);
                acc0[m] += w0 * xf;
                acc1[m] += w1 * xf;
            }
        }

        const float bv0 = bias ? bias[row0] : 0.0f;
        const float bv1 = (bias && row0 + 1 < N) ? bias[row1] : 0.0f;
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const float t0 = es::reduce<float>(acc0[m], std::plus<>{}) + bv0;
            const size_t i0 = static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(row0);
            if (add_to_y) Y[i0] += t0;
            else          Y[i0]  = t0;
            if (row0 + 1 < N) {
                const float t1 = es::reduce<float>(acc1[m], std::plus<>{}) + bv1;
                const size_t i1 = i0 + 1u;
                if (add_to_y) Y[i1] += t1;
                else          Y[i1]  = t1;
            }
        }
    }
};

// NEO serializes multi-card ESIMD launches at 16 work-items. Kernels that
// split K keep their logical partition count when using a smaller workgroup.
inline int bf16_decode_workgroup(int width = 16) {
    return width == 16 && xebit4_is_multi_gpu() ? 8 : width;
}

// Wave-8C: calls f(std::integral_constant<int, rows>{}) for a runtime row
// chunk of 1..8 (values above 8 are a caller bug and map to 8). Used by the
// launchers whose verify chunks may now reach 8 rows.
template <class F>
inline void with_rows_1to8(int rows, F&& f) {
    switch (rows) {
        case 1:  f(std::integral_constant<int, 1>{}); break;
        case 2:  f(std::integral_constant<int, 2>{}); break;
        case 3:  f(std::integral_constant<int, 3>{}); break;
        case 4:  f(std::integral_constant<int, 4>{}); break;
        case 5:  f(std::integral_constant<int, 5>{}); break;
        case 6:  f(std::integral_constant<int, 6>{}); break;
        case 7:  f(std::integral_constant<int, 7>{}); break;
        default: f(std::integral_constant<int, 8>{}); break;
    }
}

template <int M_CONST>
inline void launch_gemv_bf16_esimd(
    sycl::queue& q,
    const uint16_t* W, const float* X, float* Y,
    int N, int K,
    const float* bias = nullptr,
    bool add_to_y = false
) {
    const int WG = bf16_decode_workgroup();
    // M=1 runs R2 (one product per 64 K) on this shape and the R1 pair form
    // otherwise. Wave-8C verify rows follow that: R2 or the PAIR=false R1
    // kernel (same per-row arithmetic as R2) on the R2 shape, PAIR=true R1
    // elsewhere. M_CONST >= 5 is reached from verify mode only.
    const bool r2_shape = (N >= 4096 && K >= 1024);
    if constexpr (M_CONST <= 2 || M_CONST >= 5) {
        if (r2_shape) {
            const int n_pairs = (N + 1) / 2;
            const size_t glob = static_cast<size_t>((n_pairs + WG - 1) / WG) * WG;
            prof_emit(q.parallel_for(
                sycl::nd_range<1>(glob, WG),
                GemvBf16R2EsimdKernel<M_CONST>{W, X, Y, bias, N, K, add_to_y}
            ));
            return;
        }
    }
    const size_t glob = static_cast<size_t>((N + WG - 1) / WG) * WG;
    if constexpr (M_CONST >= 5) {
        prof_emit(q.parallel_for(
            sycl::nd_range<1>(glob, WG),
            GemvBf16EsimdKernel<M_CONST, true>{W, X, Y, bias, N, K, add_to_y}
        ));
        return;
    } else {
        if constexpr (M_CONST > 1) {
            if (!r2_shape && ::b70::verify_mode_on()) {
                prof_emit(q.parallel_for(
                    sycl::nd_range<1>(glob, WG),
                    GemvBf16EsimdKernel<M_CONST, true>{W, X, Y, bias, N, K, add_to_y}
                ));
                return;
            }
        }
        prof_emit(q.parallel_for(
            sycl::nd_range<1>(glob, WG),
            GemvBf16EsimdKernel<M_CONST>{W, X, Y, bias, N, K, add_to_y}
        ));
    }
}

// Fused Q+K+V Lossless BF16 ESIMD Decode GEMV (1 launch instead of 3, eliminates 20 launches/tok on Qwen4 QSA!, grf_size<128>, 0 B spill!)
// PAIR: as GemvBf16EsimdKernel, every row uses the M=1 pair form (Wave-8C verify).
template <int M_CONST, bool PAIR = false>
struct QkvBf16EsimdKernel {
    const uint16_t* Wq;
    const uint16_t* Wk;
    const uint16_t* Wv;
    const float* X;
    float* Yq;
    float* Yk;
    float* Yv;
    int Nq, Nkv, K;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<::b70::verify_wide_grf(M_CONST, 4)>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<16>};
        const int g = static_cast<int>(it.get_global_id(0));
        const int total_n = Nq + 2 * Nkv;
        if (g >= total_n) return;

        const uint16_t* wr = nullptr;
        float* y_base = nullptr;
        int y_stride = 0;
        int row = 0;
        if (g < Nq) {
            row = g;
            wr = Wq + static_cast<size_t>(row) * static_cast<size_t>(K);
            y_base = Yq;
            y_stride = Nq;
        } else if (g < Nq + Nkv) {
            row = g - Nq;
            wr = Wk + static_cast<size_t>(row) * static_cast<size_t>(K);
            y_base = Yk;
            y_stride = Nkv;
        } else {
            row = g - Nq - Nkv;
            wr = Wv + static_cast<size_t>(row) * static_cast<size_t>(K);
            y_base = Yv;
            y_stride = Nkv;
        }

        es::simd<float, 64> acc[M_CONST];
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

        if constexpr (M_CONST == 1) {
            if ((K & 127) == 0) {
                for (int k = 0; k < K; k += 128) {
                    es::simd<uint16_t, 64> b0 = es::block_load<uint16_t, 64>(wr + k,      al);
                    es::simd<uint16_t, 64> b1 = es::block_load<uint16_t, 64>(wr + k + 64, al);
                    es::simd<float, 64> x0 = es::block_load<float, 64>(X + k,      al);
                    es::simd<float, 64> x1 = es::block_load<float, 64>(X + k + 64, al);
                    es::simd<uint32_t, 64> u0 = es::simd<uint32_t, 64>(b0) << 16u;
                    es::simd<uint32_t, 64> u1 = es::simd<uint32_t, 64>(b1) << 16u;
                    acc[0] += u0.bit_cast_view<float>() * x0 + u1.bit_cast_view<float>() * x1;
                }
            } else {
                for (int k = 0; k < K; k += 64) {
                    es::simd<uint16_t, 64> b0 = es::block_load<uint16_t, 64>(wr + k, al);
                    es::simd<float, 64> x0 = es::block_load<float, 64>(X + k, al);
                    es::simd<uint32_t, 64> u0 = es::simd<uint32_t, 64>(b0) << 16u;
                    acc[0] += u0.bit_cast_view<float>() * x0;
                }
            }
        } else if constexpr (PAIR) {
            if ((K & 127) == 0) {
                for (int k = 0; k < K; k += 128) {
                    es::simd<uint16_t, 64> b0 = es::block_load<uint16_t, 64>(wr + k,      al);
                    es::simd<uint16_t, 64> b1 = es::block_load<uint16_t, 64>(wr + k + 64, al);
                    es::simd<uint32_t, 64> u0 = es::simd<uint32_t, 64>(b0) << 16u;
                    es::simd<uint32_t, 64> u1 = es::simd<uint32_t, 64>(b1) << 16u;
                    const es::simd<float, 64> w0 = u0.bit_cast_view<float>();
                    const es::simd<float, 64> w1 = u1.bit_cast_view<float>();
                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) {
                        const float* xm = X + static_cast<size_t>(m) * K + k;
                        es::simd<float, 64> x0 = es::block_load<float, 64>(xm,      al);
                        es::simd<float, 64> x1 = es::block_load<float, 64>(xm + 64, al);
                        acc[m] += w0 * x0 + w1 * x1;
                    }
                }
            } else {
                for (int k = 0; k < K; k += 64) {
                    es::simd<uint16_t, 64> b0 = es::block_load<uint16_t, 64>(wr + k, al);
                    es::simd<uint32_t, 64> u0 = es::simd<uint32_t, 64>(b0) << 16u;
                    const es::simd<float, 64> wv = u0.bit_cast_view<float>();
                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) {
                        acc[m] += wv * es::block_load<float, 64>(X + static_cast<size_t>(m) * K + k, al);
                    }
                }
            }
        } else {
            for (int k = 0; k < K; k += 64) {
                es::simd<uint16_t, 64> b0 = es::block_load<uint16_t, 64>(wr + k, al);
                es::simd<uint32_t, 64> u0 = es::simd<uint32_t, 64>(b0) << 16u;
                const es::simd<float, 64> wv = u0.bit_cast_view<float>();
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    acc[m] += wv * es::block_load<float, 64>(X + static_cast<size_t>(m) * K + k, al);
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            y_base[static_cast<size_t>(m) * static_cast<size_t>(y_stride) + static_cast<size_t>(row)] =
                es::reduce<float>(acc[m], std::plus<>{});
        }
    }
};

inline void launch_qkv_bf16_esimd(
    sycl::queue& q,
    const uint8_t* Wq, const uint8_t* Wk, const uint8_t* Wv,
    const float* X, float* Yq, float* Yk, float* Yv,
    int Nq, int Nkv, int K, int M
) {
    const int WG = bf16_decode_workgroup();
    const int total_n = Nq + 2 * Nkv;
    const size_t glob = static_cast<size_t>((total_n + WG - 1) / WG) * WG;
    const uint16_t* wq16 = reinterpret_cast<const uint16_t*>(Wq);
    const uint16_t* wk16 = reinterpret_cast<const uint16_t*>(Wk);
    const uint16_t* wv16 = reinterpret_cast<const uint16_t*>(Wv);
    auto go = [&](auto m_tag, auto pair_tag) {
        constexpr int MC = decltype(m_tag)::value;
        constexpr bool PR = decltype(pair_tag)::value;
        prof_emit(q.parallel_for(
            sycl::nd_range<1>(glob, WG),
            QkvBf16EsimdKernel<MC, PR>{wq16, wk16, wv16, X, Yq, Yk, Yv, Nq, Nkv, K}
        ));
    };
    using IC1 = std::integral_constant<int, 1>;
    using IC2 = std::integral_constant<int, 2>;
    using IC3 = std::integral_constant<int, 3>;
    using IC4 = std::integral_constant<int, 4>;
    // Outside verify mode rows run in chunks of <= 4 (the original variants).
    // Wave-8C verify mode: chunks of up to min(B70_VERIFY_CHUNK, 8) rows of the
    // PAIR kernel, whose per-row arithmetic is the M=1 kernel's (vmax = 8), so
    // the whole verify block reads Wq/Wk/Wv once.
    const bool vmode = ::b70::verify_mode_on();
    const int max_ch = vmode ? ::b70::verify_chunk_cap(::b70::kVerifyChunkMax, ::b70::kVerifyChunkMax) : 4;
    const float* X0 = X;
    float* Yq0 = Yq;
    float* Yk0 = Yk;
    float* Yv0 = Yv;
    for (int off = 0; off < M;) {
        const int rem = M - off;
        const int chunk = (rem > max_ch) ? max_ch : rem;
        X  = X0  + static_cast<size_t>(off) * static_cast<size_t>(K);
        Yq = Yq0 + static_cast<size_t>(off) * static_cast<size_t>(Nq);
        Yk = Yk0 + static_cast<size_t>(off) * static_cast<size_t>(Nkv);
        Yv = Yv0 + static_cast<size_t>(off) * static_cast<size_t>(Nkv);
        if (chunk == 1) {
            go(IC1{}, std::false_type{});
        } else if (!vmode) {
            if (chunk == 2)      go(IC2{}, std::false_type{});
            else if (chunk == 3) go(IC3{}, std::false_type{});
            else                 go(IC4{}, std::false_type{});
        } else {
            switch (chunk) {
                case 2:  go(IC2{}, std::true_type{}); break;
                case 3:  go(IC3{}, std::true_type{}); break;
                case 4:  go(IC4{}, std::true_type{}); break;
                case 5:  go(std::integral_constant<int, 5>{}, std::true_type{}); break;
                case 6:  go(std::integral_constant<int, 6>{}, std::true_type{}); break;
                case 7:  go(std::integral_constant<int, 7>{}, std::true_type{}); break;
                default: go(std::integral_constant<int, 8>{}, std::true_type{}); break;
            }
        }
        off += chunk;
    }
}

template <uint32_t WType>
inline void launch_gemv_m1_r4(sycl::queue& q, const uint8_t* W, const float* X, float* Y,
                              int N, int K, const float* bias = nullptr, bool add_to_y = false);

template <uint32_t WType, int M_BATCH>
inline void dispatch_gemv_mr(
    sycl::queue& q,
    const uint8_t* W, const float* X, float* Y,
    int N, int K,
    const float* bias = nullptr,
    bool add_to_y = false
) {
    if constexpr (WType == GGML_NVFP4 && M_BATCH == 1) {
        launch_gemv_m1_r4<GGML_NVFP4>(q, W, X, Y, N, K, bias, add_to_y);
        return;
    }
    // Wave-8C verify mode (M_BATCH = 1..8 rows of one DFlash-2 verify block):
    // the ESIMD and SIMT families differ in reduction order, so the family
    // follows the M=1 rule; inside a family the per-row arithmetic does not
    // depend on M_BATCH (ESIMD R1/R2, SIMT GemvMRKernel for every R except the
    // Q6_K_P lane map, which keeps M=1's R below). M_BATCH >= 5 reaches the
    // ESIMD kernels only in verify mode or (B70_DF2_ESIMD_M8) inside a
    // DrafterScope, so target short prefills and MTP keep their codegen.
    const bool vmode = ::b70::verify_mode_on();
    (void)vmode;  // unused for weight types without a verify-specific rule
    if constexpr (WType == GGML_Q8_0_P && M_BATCH >= 1 && M_BATCH <= ::b70::kVerifyChunkMax) {
        static const bool use_esimd = env_flag("B70_ESIMD_DECODE", true);
        static const bool df_esimd  = env_flag("B70_DF2_ESIMD_M8", true);
        const bool m1_shape_ok = (M_BATCH > 1 && !vmode) || (N >= 4096) || (K <= 1024);
        if (use_esimd && (M_BATCH <= 4 || vmode || (df_esimd && ::b70::drafter_mode_on())) && m1_shape_ok && N >= 1024 && (K % 256) == 0 &&
            ((reinterpret_cast<uintptr_t>(W) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u)) {
            launch_gemv_q8p_esimd<M_BATCH>(q, W, X, Y, N, K, bias, add_to_y);
            return;
        }
    }
    if constexpr (WType == GGML_BF16 && M_BATCH >= 1 && M_BATCH <= ::b70::kVerifyChunkMax) {
        static const bool use_esimd = env_flag("B70_ESIMD_DECODE", true);
        static const bool df_esimd  = env_flag("B70_DF2_ESIMD_M8", true);
        if (use_esimd && (M_BATCH <= 4 || vmode || (df_esimd && ::b70::drafter_mode_on())) && N >= 1024 && (K % 64) == 0 &&
            ((reinterpret_cast<uintptr_t>(W) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u)) {
            launch_gemv_bf16_esimd<M_BATCH>(q, reinterpret_cast<const uint16_t*>(W), X, Y, N, K, bias, add_to_y);
            return;
        }
    }
    if constexpr (WType == GGML_Q6_K_P && M_BATCH >= 5 && M_BATCH <= ::b70::kVerifyChunkMax) {
        // dot_q6kp_rows_multi maps lanes to K differently for R = 1 and R >= 2.
        // (Bounded to verify widths: no R = 2 instantiation for the 16/32-row prefill chunks.)
        if (vmode && N >= 4096) {
            launch_gemv_mr<WType, M_BATCH, 2>(q, W, X, Y, N, K, bias, add_to_y);
            return;
        }
    }
    // Full 2048-thread Xe2 occupancy rule:
    //   N >= 4096 -> R = 2 (>= 2048 SGs, halves X L1 traffic, hits 510+ GB/s on Q8_0 & Q6_K!)
    //   N <  4096 -> R = 1 (gives N=2048 short-K matrices like shexp_down full 2048-SG occupancy!)
    //   For planar Q8_0_P with M_BATCH <= 2 and N >= 2048 AND K >= 2048 (gdn_out/qsa_gate_out K=4096),
    //   R = 2 halves X L1 traffic and hits 472+ GB/s; short-K (shexp_down K=512) & M>=3 stay R = 1!
    if constexpr (M_BATCH >= 5) {
        launch_gemv_mr<WType, M_BATCH, 1>(q, W, X, Y, N, K, bias, add_to_y);
    } else if constexpr (WType == GGML_Q8_0_P && M_BATCH <= 2) {
        if (N >= 2048 && K >= 2048) launch_gemv_mr<WType, M_BATCH, 2>(q, W, X, Y, N, K, bias, add_to_y);
        else                        launch_gemv_mr<WType, M_BATCH, 1>(q, W, X, Y, N, K, bias, add_to_y);
    } else if constexpr (M_BATCH == 4 && (WType == GGML_Q4_K || WType == GGML_Q5_K || WType == GGML_Q4_K_P || WType == GGML_Q5_K_P)) {
        launch_gemv_mr<WType, 4, 1>(q, W, X, Y, N, K, bias, add_to_y);
    } else if constexpr (WType == GGML_Q6_K && (M_BATCH == 2 || M_BATCH == 3)) {
        if (N >= 16384)     launch_gemv_mr<WType, M_BATCH, 4>(q, W, X, Y, N, K, bias, add_to_y);
        else if (N >= 4096) launch_gemv_mr<WType, M_BATCH, 2>(q, W, X, Y, N, K, bias, add_to_y);
        else                launch_gemv_mr<WType, M_BATCH, 1>(q, W, X, Y, N, K, bias, add_to_y);
    } else if constexpr (WType == GGML_Q6_K_P && (M_BATCH == 2 || M_BATCH == 3)) {
        if (N >= 4096) launch_gemv_mr<WType, M_BATCH, 2>(q, W, X, Y, N, K, bias, add_to_y);
        else           launch_gemv_mr<WType, M_BATCH, 1>(q, W, X, Y, N, K, bias, add_to_y);
    } else {
        if (N >= 4096) launch_gemv_mr<WType, M_BATCH, 2>(q, W, X, Y, N, K, bias, add_to_y);
        else           launch_gemv_mr<WType, M_BATCH, 1>(q, W, X, Y, N, K, bias, add_to_y);
    }
}

// -----------------------------------------------------------------------------
// 1b. M=1 Barrier-Free Gemv1R (R=4 rows/SG, 8 SGs = 32 rows/WG) for Q4_0/Q5_0/IQ4_NL/NVFP4
// -----------------------------------------------------------------------------
template <uint32_t WType>
inline void launch_gemv_m1_r4(
    sycl::queue& q,
    const uint8_t* W,
    const float* X,
    float* Y,
    int N, int K,
    const float* bias,
    bool add_to_y
) {
    constexpr int R = 4;
    constexpr int WG_SG = 8;
    constexpr int WG_ROWS = WG_SG * R;
    const size_t row_bytes = ggml_row_bytes(WType, K);
    const int n_blocks = K / static_cast<int>(ggml_block_elems(WType));
    const int num_wgs = (N + WG_ROWS - 1) / WG_ROWS;

    prof_emit(q.parallel_for(
        sycl::nd_range<1>(num_wgs * WG_SG * B70_SG, WG_SG * B70_SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(B70_SG)]] {
            auto sg = it.get_sub_group();
            int sg_id = static_cast<int>(sg.get_group_linear_id());
            int lane  = static_cast<int>(sg.get_local_linear_id());
            int row0  = static_cast<int>(it.get_group(0)) * WG_ROWS + sg_id * R;
            if (row0 >= N) return;

            int n_act = N - row0;
            if (n_act > R) n_act = R;
            const uint8_t* wr[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                wr[r] = W + static_cast<size_t>(r < n_act ? (row0 + r) : row0) * row_bytes;
            }
            float acc[R] = {0.0f, 0.0f, 0.0f, 0.0f};

            if constexpr (WType == GGML_Q8_0) {
                for (int b = 0; b < n_blocks; ++b) {
                    int k0 = b * 32 + lane;
                    float x0 = X[k0];
                    float x1 = X[k0 + 16];
                    size_t boff = static_cast<size_t>(b) * 34;
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint8_t* blk = wr[r] + boff;
                        float d = f16_bits_to_f32(rd_u16(blk));
                        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                        acc[r] = mac(acc[r], d, static_cast<float>(qs[lane]) * x0 + static_cast<float>(qs[lane + 16]) * x1);
                    }
                }
            } else if constexpr (WType == GGML_Q4_0) {
                for (int b = 0; b < n_blocks; ++b) {
                    int k0 = b * 32 + lane;
                    float x0 = X[k0], x1 = X[k0 + 16];
                    size_t boff = static_cast<size_t>(b) * 18;
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint8_t* blk = wr[r] + boff;
                        float d = f16_bits_to_f32(rd_u16(blk));
                        uint8_t v = blk[2 + lane];
                        float w0 = static_cast<float>(static_cast<int>(v & 0x0F) - 8);
                        float w1 = static_cast<float>(static_cast<int>(v >> 4)   - 8);
                        acc[r] = mac(acc[r], d, w0 * x0 + w1 * x1);
                    }
                }
            } else if constexpr (WType == GGML_Q5_0) {
                for (int b = 0; b < n_blocks; ++b) {
                    int k0 = b * 32 + lane;
                    float x0 = X[k0], x1 = X[k0 + 16];
                    size_t boff = static_cast<size_t>(b) * 22;
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint8_t* blk = wr[r] + boff;
                        float d = f16_bits_to_f32(rd_u16(blk));
                        uint32_t qh = static_cast<uint32_t>(blk[2]) | (static_cast<uint32_t>(blk[3]) << 8)
                                    | (static_cast<uint32_t>(blk[4]) << 16) | (static_cast<uint32_t>(blk[5]) << 24);
                        uint8_t v = blk[6 + lane];
                        int xh0 = static_cast<int>(((qh >> lane) << 4) & 0x10u);
                        int xh1 = static_cast<int>((qh >> (lane + 12)) & 0x10u);
                        float w0 = static_cast<float>(((v & 0x0F) | xh0) - 16);
                        float w1 = static_cast<float>(((v >> 4)   | xh1) - 16);
                        acc[r] = mac(acc[r], d, w0 * x0 + w1 * x1);
                    }
                }
            } else if constexpr (WType == GGML_IQ4_NL) {
                for (int b = 0; b < n_blocks; ++b) {
                    int k0 = b * 32 + lane;
                    float x0 = X[k0], x1 = X[k0 + 16];
                    size_t boff = static_cast<size_t>(b) * 18;
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint8_t* blk = wr[r] + boff;
                        float d = f16_bits_to_f32(rd_u16(blk));
                        uint8_t v = blk[2 + lane];
                        acc[r] = mac(acc[r], d, iq4nl_val(v & 0x0F) * x0 + iq4nl_val(v >> 4) * x1);
                    }
                }
            } else if constexpr (WType == GGML_NVFP4) {
                // 64 elems/block = 4 sub-blocks of 16; 16 lanes each handle 4 elems (sub=0..3, j=lane&7)
                int s0 = (lane >> 3);     // 0 or 1
                int j  = (lane & 7);
                for (int b = 0; b < n_blocks; ++b) {
                    int kbase = b * 64;
                    float xa0 = X[kbase + s0 * 16 + j],       xb0 = X[kbase + s0 * 16 + 8 + j];
                    float xa1 = X[kbase + (s0 + 2) * 16 + j], xb1 = X[kbase + (s0 + 2) * 16 + 8 + j];
                    size_t boff = static_cast<size_t>(b) * 36;
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint8_t* blk = wr[r] + boff;
                        float d0 = ue4m3_to_f32(blk[s0]);
                        float d1 = ue4m3_to_f32(blk[s0 + 2]);
                        uint8_t q0 = blk[4 + s0 * 8 + j];
                        uint8_t q1 = blk[4 + (s0 + 2) * 8 + j];
                        acc[r] = mac(acc[r], d0, nvfp4_val(q0 & 0x0F) * xa0 + nvfp4_val(q0 >> 4) * xb0);
                        acc[r] = mac(acc[r], d1, nvfp4_val(q1 & 0x0F) * xa1 + nvfp4_val(q1 >> 4) * xb1);
                    }
                }
            } else if constexpr (WType == GGML_MXFP4) {
                // Wave-22Y: 17-byte blocks (odd blocks unaligned), byte loads only. Lane l owns elements l and l + 16
                // (the Q4_0 lane map); launch_gemm_typed<MXFP4, 8> and dot_row_sg use the same per-row arithmetic.
                for (int b = 0; b < n_blocks; ++b) {
                    int k0 = b * 32 + lane;
                    float x0 = X[k0], x1 = X[k0 + 16];
                    size_t boff = static_cast<size_t>(b) * 17;
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint8_t* blk = wr[r] + boff;
                        const float d = ggml_elem::e8m0_half(blk[0]);
                        const uint32_t v = blk[1 + lane];
                        acc[r] = mac(acc[r], d, ggml_elem::mxfp4_code(v & 15u) * x0 + ggml_elem::mxfp4_code(v >> 4) * x1);
                    }
                }
            } else if constexpr (WType == GGML_F16) {
                for (int k = lane; k < K; k += B70_SG) {
                    float xv = X[k];
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint16_t* wp = reinterpret_cast<const uint16_t*>(wr[r]);
                        acc[r] = mac(acc[r], f16_bits_to_f32(wp[k]), xv);
                    }
                }
            } else if constexpr (WType == GGML_BF16) {
                for (int k = lane; k < K; k += B70_SG) {
                    float xv = X[k];
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint16_t* wp = reinterpret_cast<const uint16_t*>(wr[r]);
                        acc[r] = mac(acc[r], bf16_bits_to_f32(wp[k]), xv);
                    }
                }
            } else if constexpr (WType == GGML_F32) {
                for (int k = lane; k < K; k += B70_SG) {
                    float xv = X[k];
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const float* wp = reinterpret_cast<const float*>(wr[r]);
                        acc[r] = mac(acc[r], wp[k], xv);
                    }
                }
            }

            #pragma unroll
            for (int r = 0; r < R; ++r) {
                float tot = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
                if (lane == 0 && r < n_act) {
                    int row = row0 + r;
                    float bv = bias ? bias[row] : 0.0f;
                    if (add_to_y) Y[row] += tot + bv;
                    else          Y[row]  = tot + bv;
                }
            }
        }
    ));
}

// -----------------------------------------------------------------------------
// 2. M=1 SLM-Tiled GemvR2 (R=2 rows/SG, 16 SGs = 32 rows/WG) for 256-elem superblocks
// -----------------------------------------------------------------------------
template <uint32_t WType>
inline void launch_gemv_m1_slm_r2(
    sycl::queue& q,
    const uint8_t* W,
    const float* X,
    float* Y,
    int N, int K,
    const float* bias = nullptr,
    bool add_to_y = false
) {
    constexpr int R = 2;
    constexpr int WG_SG = 16;
    constexpr int WG_ROWS = WG_SG * R;
    constexpr int WG_SIZE = WG_SG * B70_SG;
    const size_t row_bytes = ggml_row_bytes(WType, K);
    const int n_blocks = K / static_cast<int>(ggml_block_elems(WType));
    const int num_wgs = (N + WG_ROWS - 1) / WG_ROWS;

    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sx(256, h);
        h.parallel_for(
            sycl::nd_range<1>(num_wgs * WG_SIZE, WG_SIZE),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(B70_SG)]] {
                auto sg = it.get_sub_group();
                int tid   = static_cast<int>(it.get_local_id(0));
                int sg_id = static_cast<int>(sg.get_group_linear_id());
                int lane  = static_cast<int>(sg.get_local_linear_id());
                int row0  = static_cast<int>(it.get_group(0)) * WG_ROWS + sg_id * R;

                bool act0 = (row0 < N);
                bool act1 = (row0 + 1 < N);
                const uint8_t* wr0 = act0 ? (W + static_cast<size_t>(row0) * row_bytes) : W;
                const uint8_t* wr1 = act1 ? (W + static_cast<size_t>(row0 + 1) * row_bytes) : wr0;
                float acc0 = 0.0f, acc1 = 0.0f;

                if constexpr (WType == GGML_Q4_K) {
                    int grp2 = lane >> 3, l4 = (lane & 7) * 4, sh = grp2 * 16;
                    auto eval_q4k = [&](const uint8_t* wrow, int b) -> float {
                        const uint32_t* hdr = reinterpret_cast<const uint32_t*>(wrow + static_cast<size_t>(b) * 144);
                        uint32_t h0 = hdr[0], s0 = hdr[1], s1 = hdr[2], s2 = hdr[3];
                        float d    = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
                        float dmin = f16_bits_to_f32(static_cast<uint16_t>(h0 >> 16));
                        const uint32_t* q32 = hdr + 4;
                        float res = 0.0f;
                        {
                            float d1  = d    * static_cast<float>((s0 >> (sh + 0)) & 63u);
                            float dm1 = dmin * static_cast<float>((s1 >> (sh + 0)) & 63u);
                            float d2  = d    * static_cast<float>((s0 >> (sh + 8)) & 63u);
                            float dm2 = dmin * static_cast<float>((s1 >> (sh + 8)) & 63u);
                            uint32_t qv = q32[lane];
                            int off = grp2 * 64 + l4;
                            float sl = 0.0f, xl_s = 0.0f, sh_a = 0.0f, xh_s = 0.0f;
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                uint32_t by = (qv >> (i * 8)) & 0xFFu;
                                float xl = sx[off + i], xh = sx[off + 32 + i];
                                sl += static_cast<float>(by & 0xFu) * xl; xl_s += xl;
                                sh_a += static_cast<float>(by >> 4) * xh; xh_s += xh;
                            }
                            res += d1 * sl - dm1 * xl_s + d2 * sh_a - dm2 * xh_s;
                        }
                        {
                            uint32_t b_lo0 = (s2 >> (sh + 0)) & 0xFFu, b_lo1 = (s2 >> (sh + 8)) & 0xFFu;
                            float d1  = d    * static_cast<float>((b_lo0 & 0xFu) | (((s0 >> (sh + 0)) & 0xC0u) >> 2));
                            float dm1 = dmin * static_cast<float>((b_lo0 >> 4)   | (((s1 >> (sh + 0)) & 0xC0u) >> 2));
                            float d2  = d    * static_cast<float>((b_lo1 & 0xFu) | (((s0 >> (sh + 8)) & 0xC0u) >> 2));
                            float dm2 = dmin * static_cast<float>((b_lo1 >> 4)   | (((s1 >> (sh + 8)) & 0xC0u) >> 2));
                            uint32_t qv = q32[16 + lane];
                            int off = (2 + grp2) * 64 + l4;
                            float sl = 0.0f, xl_s = 0.0f, sh_a = 0.0f, xh_s = 0.0f;
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                uint32_t by = (qv >> (i * 8)) & 0xFFu;
                                float xl = sx[off + i], xh = sx[off + 32 + i];
                                sl += static_cast<float>(by & 0xFu) * xl; xl_s += xl;
                                sh_a += static_cast<float>(by >> 4) * xh; xh_s += xh;
                            }
                            res += d1 * sl - dm1 * xl_s + d2 * sh_a - dm2 * xh_s;
                        }
                        return res;
                    };
                    for (int b = 0; b < n_blocks; ++b) {
                        sx[tid] = X[b * 256 + tid];
                        it.barrier(sycl::access::fence_space::local_space);
                        if (act0) acc0 += eval_q4k(wr0, b);
                        if (act1) acc1 += eval_q4k(wr1, b);
                        it.barrier(sycl::access::fence_space::local_space);
                    }
                } else if constexpr (WType == GGML_Q5_K) {
                    int grp2 = lane >> 3, l4 = (lane & 7) * 4, sh = grp2 * 16;
                    auto eval_q5k = [&](const uint8_t* wrow, int b) -> float {
                        const uint32_t* hdr = reinterpret_cast<const uint32_t*>(wrow + static_cast<size_t>(b) * 176);
                        uint32_t h0 = hdr[0], s0 = hdr[1], s1 = hdr[2], s2 = hdr[3];
                        float d    = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
                        float dmin = f16_bits_to_f32(static_cast<uint16_t>(h0 >> 16));
                        uint32_t hv = hdr[4 + (lane & 7)];
                        const uint32_t* ql32 = hdr + 12;
                        float res = 0.0f;
                        {
                            float d1  = d    * static_cast<float>((s0 >> (sh + 0)) & 63u);
                            float dm1 = dmin * static_cast<float>((s1 >> (sh + 0)) & 63u);
                            float d2  = d    * static_cast<float>((s0 >> (sh + 8)) & 63u);
                            float dm2 = dmin * static_cast<float>((s1 >> (sh + 8)) & 63u);
                            uint32_t u1 = 1u << (grp2 * 2), u2 = 2u << (grp2 * 2);
                            uint32_t qv = ql32[lane];
                            int off = grp2 * 64 + l4;
                            float sl = 0.0f, xl_s = 0.0f, sh_a = 0.0f, xh_s = 0.0f;
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                uint32_t by = (qv >> (i * 8)) & 0xFFu, hb = (hv >> (i * 8)) & 0xFFu;
                                float xl = sx[off + i], xh = sx[off + 32 + i];
                                sl += static_cast<float>((by & 0xFu) + ((hb & u1) ? 16u : 0u)) * xl; xl_s += xl;
                                sh_a += static_cast<float>((by >> 4) + ((hb & u2) ? 16u : 0u)) * xh; xh_s += xh;
                            }
                            res += d1 * sl - dm1 * xl_s + d2 * sh_a - dm2 * xh_s;
                        }
                        {
                            uint32_t b_lo0 = (s2 >> (sh + 0)) & 0xFFu, b_lo1 = (s2 >> (sh + 8)) & 0xFFu;
                            float d1  = d    * static_cast<float>((b_lo0 & 0xFu) | (((s0 >> (sh + 0)) & 0xC0u) >> 2));
                            float dm1 = dmin * static_cast<float>((b_lo0 >> 4)   | (((s1 >> (sh + 0)) & 0xC0u) >> 2));
                            float d2  = d    * static_cast<float>((b_lo1 & 0xFu) | (((s0 >> (sh + 8)) & 0xC0u) >> 2));
                            float dm2 = dmin * static_cast<float>((b_lo1 >> 4)   | (((s1 >> (sh + 8)) & 0xC0u) >> 2));
                            uint32_t u1 = 1u << ((2 + grp2) * 2), u2 = 2u << ((2 + grp2) * 2);
                            uint32_t qv = ql32[16 + lane];
                            int off = (2 + grp2) * 64 + l4;
                            float sl = 0.0f, xl_s = 0.0f, sh_a = 0.0f, xh_s = 0.0f;
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                uint32_t by = (qv >> (i * 8)) & 0xFFu, hb = (hv >> (i * 8)) & 0xFFu;
                                float xl = sx[off + i], xh = sx[off + 32 + i];
                                sl += static_cast<float>((by & 0xFu) + ((hb & u1) ? 16u : 0u)) * xl; xl_s += xl;
                                sh_a += static_cast<float>((by >> 4) + ((hb & u2) ? 16u : 0u)) * xh; xh_s += xh;
                            }
                            res += d1 * sl - dm1 * xl_s + d2 * sh_a - dm2 * xh_s;
                        }
                        return res;
                    };
                    for (int b = 0; b < n_blocks; ++b) {
                        sx[tid] = X[b * 256 + tid];
                        it.barrier(sycl::access::fence_space::local_space);
                        if (act0) acc0 += eval_q5k(wr0, b);
                        if (act1) acc1 += eval_q5k(wr1, b);
                        it.barrier(sycl::access::fence_space::local_space);
                    }
                } else if constexpr (WType == GGML_IQ4_XS) {
                    int sub4 = lane >> 2, l4 = (lane & 3) * 4;
                    auto eval_iq4xs = [&](const uint8_t* wrow, int b) -> float {
                        const uint32_t* hdr = reinterpret_cast<const uint32_t*>(wrow + static_cast<size_t>(b) * 136);
                        uint32_t h0 = hdr[0], scales_l = hdr[1];
                        float d = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
                        uint32_t scales_h = h0 >> 16;
                        const uint32_t* qs32 = hdr + 2;
                        float res = 0.0f;
                        #pragma unroll
                        for (int pass = 0; pass < 2; ++pass) {
                            int ib = pass * 4 + sub4;
                            int ls = static_cast<int>(((scales_l >> (4 * ib)) & 0xFu) | (((scales_h >> (2 * ib)) & 3u) << 4));
                            float dl = d * static_cast<float>(ls - 32);
                            uint32_t qv = qs32[pass * 16 + lane];
                            int off = ib * 32 + l4;
                            float s_acc = 0.0f;
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                uint32_t by = (qv >> (i * 8)) & 0xFFu;
                                s_acc += iq4nl_val(by & 0xFu) * sx[off + i] + iq4nl_val(by >> 4) * sx[off + 16 + i];
                            }
                            res += dl * s_acc;
                        }
                        return res;
                    };
                    for (int b = 0; b < n_blocks; ++b) {
                        sx[tid] = X[b * 256 + tid];
                        it.barrier(sycl::access::fence_space::local_space);
                        if (act0) acc0 += eval_iq4xs(wr0, b);
                        if (act1) acc1 += eval_iq4xs(wr1, b);
                        it.barrier(sycl::access::fence_space::local_space);
                    }
                } else if constexpr (WType == GGML_Q6_K) {
                    auto eval_q6k = [&](const uint8_t* wrow, int b) -> float {
                        const uint8_t* blk = wrow + static_cast<size_t>(b) * 210;
                        const uint8_t* ql = blk, *qh = blk + 128;
                        const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192);
                        float d = f16_bits_to_f32(rd_u16(blk + 208));
                        float res = 0.0f;
                        #pragma unroll
                        for (int half_i = 0; half_i < 2; ++half_i) {
                            const uint8_t* ql_h = ql + half_i * 64, *qh_h = qh + half_i * 32;
                            const int8_t*  sc_h = sc + half_i * 8;
                            #pragma unroll
                            for (int p = 0; p < 2; ++p) {
                                int l = p * 16 + lane;
                                uint8_t ql0 = ql_h[l], ql1 = ql_h[l + 32], qhv = qh_h[l];
                                int off = half_i * 128 + l;
                                res += d * (
                                    static_cast<float>(sc_h[p + 0]) * static_cast<float>(static_cast<int>((ql0 & 0xF) | (((qhv >> 0) & 3) << 4)) - 32) * sx[off + 0] +
                                    static_cast<float>(sc_h[p + 2]) * static_cast<float>(static_cast<int>((ql1 & 0xF) | (((qhv >> 2) & 3) << 4)) - 32) * sx[off + 32] +
                                    static_cast<float>(sc_h[p + 4]) * static_cast<float>(static_cast<int>((ql0 >>  4) | (((qhv >> 4) & 3) << 4)) - 32) * sx[off + 64] +
                                    static_cast<float>(sc_h[p + 6]) * static_cast<float>(static_cast<int>((ql1 >>  4) | (((qhv >> 6) & 3) << 4)) - 32) * sx[off + 96]
                                );
                            }
                        }
                        return res;
                    };
                    for (int b = 0; b < n_blocks; ++b) {
                        sx[tid] = X[b * 256 + tid];
                        it.barrier(sycl::access::fence_space::local_space);
                        if (act0) acc0 += eval_q6k(wr0, b);
                        if (act1) acc1 += eval_q6k(wr1, b);
                        it.barrier(sycl::access::fence_space::local_space);
                    }
                }

                if (act0) {
                    float tot = sycl::reduce_over_group(sg, acc0, sycl::plus<float>());
                    if (lane == 0) {
                        float bv = bias ? bias[row0] : 0.0f;
                        if (add_to_y) Y[row0] += tot + bv; else Y[row0] = tot + bv;
                    }
                }
                if (act1) {
                    float tot = sycl::reduce_over_group(sg, acc1, sycl::plus<float>());
                    if (lane == 0) {
                        float bv = bias ? bias[row0 + 1] : 0.0f;
                        if (add_to_y) Y[row0 + 1] += tot + bv; else Y[row0 + 1] = tot + bv;
                    }
                }
            }
        );
    }));
}

// Wave-8Y (B70_IQ4XS_DEC_FAST, default on): dense IQ4_XS one-token decode and verify GEMV. Each sub-group keeps
// launch_gemv_m1_slm_r2<IQ4_XS>'s per-row arithmetic exactly (lane -> weight map, pass / i order, s_acc, res = 0 +
// dl*s0 + dl*s1, acc += res per block, one reduce_over_group per row, then + bias), so row m of an MR-row launch has
// the bits of the M = 1 kernel on that row. What changes: the activations are read straight from global memory as
// float4 (no per-block SLM copy and its two barriers), the 16 IQ4_NL code values come from a 16-float SLM table
// written once per work-group, and the weights are read once for MR <= 8 rows instead of once per row (verify mode
// used to launch the M = 1 kernel per row). Needs a 16-byte aligned X, a 4-byte aligned W and K % 256 == 0.
inline bool iq4xs_dec_fast() {
    static const bool on = env_flag("B70_IQ4XS_DEC_FAST", true);
    return on;
}

template <int MR>
struct GemvIq4xsMrKernel {
    static constexpr int kR = 2;     // rows per sub-group, as in launch_gemv_m1_slm_r2
    static constexpr int kWgSg = 16; // sub-groups per work-group
    static_assert(MR >= 1 && MR <= 8);
    const uint8_t* W;
    const float* X;
    float* Y;
    const float* bias;
    int N, K, n_blocks;
    size_t row_bytes;
    bool add_to_y;
    sycl::local_accessor<float, 1> tab;

    [[sycl::reqd_sub_group_size(B70_SG)]] void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int tid = static_cast<int>(it.get_local_id(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int row0 = static_cast<int>(it.get_group(0)) * (kWgSg * kR) + sg_id * kR;
        const int sub4 = lane >> 2, l4 = (lane & 3) * 4;
        if (tid < 16) tab[tid] = iq4nl_val(tid);
        it.barrier(sycl::access::fence_space::local_space);
        float acc[kR][MR];
        #pragma unroll
        for (int r = 0; r < kR; ++r)
            #pragma unroll
            for (int m = 0; m < MR; ++m) acc[r][m] = 0.0f;
        for (int b = 0; b < n_blocks; ++b) {
            #pragma unroll
            for (int r = 0; r < kR; ++r) {
                if (row0 + r >= N) continue;
                const uint32_t* hdr = reinterpret_cast<const uint32_t*>(
                    W + static_cast<size_t>(row0 + r) * row_bytes + static_cast<size_t>(b) * 136);
                const uint32_t h0 = hdr[0], scales_l = hdr[1];
                const float d = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
                const uint32_t scales_h = h0 >> 16;
                float res[MR];
                #pragma unroll
                for (int m = 0; m < MR; ++m) res[m] = 0.0f;
                #pragma unroll
                for (int pass = 0; pass < 2; ++pass) {
                    const int ib = pass * 4 + sub4;
                    const int ls = static_cast<int>(((scales_l >> (4 * ib)) & 0xFu) | (((scales_h >> (2 * ib)) & 3u) << 4));
                    const float dl = d * static_cast<float>(ls - 32);
                    const uint32_t qv = hdr[2 + pass * 16 + lane];
                    const int off = ib * 32 + l4;
                    float vlo[4], vhi[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t by = (qv >> (i * 8)) & 0xFFu;
                        vlo[i] = tab[by & 0xFu];
                        vhi[i] = tab[by >> 4];
                    }
                    #pragma unroll
                    for (int m = 0; m < MR; ++m) {
                        const float* xp = X + static_cast<size_t>(m) * static_cast<size_t>(K) + static_cast<size_t>(b) * 256 + off;
                        const sycl::float4 xa = *reinterpret_cast<const sycl::float4*>(xp);
                        const sycl::float4 xb = *reinterpret_cast<const sycl::float4*>(xp + 16);
                        const float xl[4] = {xa.x(), xa.y(), xa.z(), xa.w()};
                        const float xh[4] = {xb.x(), xb.y(), xb.z(), xb.w()};
                        float s_acc = 0.0f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) s_acc += vlo[i] * xl[i] + vhi[i] * xh[i];
                        res[m] += dl * s_acc;
                    }
                }
                #pragma unroll
                for (int m = 0; m < MR; ++m) acc[r][m] += res[m];
            }
        }
        #pragma unroll
        for (int r = 0; r < kR; ++r) {
            const int row = row0 + r;
            if (row >= N) continue;
            #pragma unroll
            for (int m = 0; m < MR; ++m) {
                const float tot = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>());
                if (lane == 0) {
                    const float bv = bias ? bias[row] : 0.0f;
                    float* yp = Y + static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(row);
                    if (add_to_y) *yp += tot + bv; else *yp = tot + bv;
                }
            }
        }
    }
};

template <int MR>
inline void launch_gemv_iq4xs_mr(
    sycl::queue& q, const uint8_t* W, const float* X, float* Y, int N, int K,
    const float* bias = nullptr, bool add_to_y = false
) {
    using Kn = GemvIq4xsMrKernel<MR>;
    constexpr size_t rows_wg = static_cast<size_t>(Kn::kWgSg) * Kn::kR;
    const size_t num_wgs = (static_cast<size_t>(N) + rows_wg - 1) / rows_wg;   // size_t: N + 31 cannot wrap
    const size_t row_bytes = ggml_row_bytes(GGML_IQ4_XS, K);
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> tab(16, h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(num_wgs) * Kn::kWgSg * B70_SG, Kn::kWgSg * B70_SG),
                       Kn{W, X, Y, bias, N, K, K / 256, row_bytes, add_to_y, tab});
    }));
}

// -----------------------------------------------------------------------------
// 3. Xe2 XMX DPAS Exact-Split Prefill & Wide-Batch GEMM
//    Supports Q8_0 / BF16 / F16 (K % 32 == 0), NVFP4 (K % 64 == 0), AND Q4_K / Q5_K / Q6_K (K % 256 == 0).
//    Matches inkling2/src/xmx_dense.hpp exact 3-part FP32->BF16 split (a + b + c == x).
//    Architecture:
//      - 1-pass launch_xmx_split_x() splits X[M, K] into L2-resident P[3][Mpad][K] (bf16,
//        pitch=K >= 64B so Xe2 HW 2D block loads fire!) + transposed SX_T[K/32][Mpad] for
//        affine Q4_K/Q5_K dmin subtraction.
//      - Zero SLM and zero barriers in the K-loop: MatB is unpacked directly in registers
//        via vectorized 16B loads (4B-aligned pair loads for Q8_0, a2-aligned u4 for Q6_K).
//      - Batched 2D-block-loads of MatA[0..MT-1] followed by interleaved part-outer DPAS
//        across M_TILE = MT * 8 tokens (MT = 1/2/4 -> 8/16/32 tokens/WG), 0 spills at grf_size<256>.
// -----------------------------------------------------------------------------
struct XmxScratchPool {
    struct Entry {
        sycl::device dev;
        sycl::context ctx;
        sycl::queue q;
        sycl::ext::oneapi::bfloat16* p_buf = nullptr;
        size_t p_cap = 0;
        float* sx_buf = nullptr;
        size_t sx_cap = 0;
        float* ks_buf = nullptr;
        size_t ks_cap = 0;
    };
    std::mutex mu;
    std::vector<Entry> entries;

    ~XmxScratchPool() {
        for (auto& e : entries) {
            try { e.q.wait(); } catch (...) {}
            if (e.p_buf)  { try { sycl::free(e.p_buf,  e.ctx); } catch (...) {} }
            if (e.sx_buf) { try { sycl::free(e.sx_buf, e.ctx); } catch (...) {} }
            if (e.ks_buf) { try { sycl::free(e.ks_buf, e.ctx); } catch (...) {} }
        }
    }

    void acquire(sycl::queue& q, size_t need_p_elems, size_t need_sx_elems,
                 sycl::ext::oneapi::bfloat16*& out_p, float*& out_sx,
                 size_t need_ks_elems = 0, float** out_ks = nullptr) {
        std::lock_guard<std::mutex> lk(mu);
        sycl::device dev = q.get_device();
        sycl::context ctx = q.get_context();
        Entry* found = nullptr;
        for (auto& e : entries) {
            if (e.dev == dev) { found = &e; break; }
        }
        if (!found) {
            entries.push_back(Entry{dev, ctx, q, nullptr, 0, nullptr, 0, nullptr, 0});
            found = &entries.back();
        } else if (found->ctx != ctx) {
            // New SYCL context on same device: release old context's scratch cleanly
            try { found->q.wait(); } catch (...) {}
            if (found->p_buf)  sycl::free(found->p_buf,  found->ctx);
            if (found->sx_buf) sycl::free(found->sx_buf, found->ctx);
            if (found->ks_buf) sycl::free(found->ks_buf, found->ctx);
            found->ctx = ctx;
            found->q = q;
            found->p_buf = nullptr;  found->p_cap = 0;
            found->sx_buf = nullptr; found->sx_cap = 0;
            found->ks_buf = nullptr; found->ks_cap = 0;
        }
        if (need_p_elems > found->p_cap) {
            if (found->p_buf) { q.wait(); sycl::free(found->p_buf, ctx); found->p_buf = nullptr; found->p_cap = 0; }
            size_t cap = need_p_elems;
            found->p_buf = sycl::malloc_device<sycl::ext::oneapi::bfloat16>(cap, dev, ctx);
            if (!found->p_buf) throw std::runtime_error("XmxScratchPool: failed to allocate P scratch");
            found->p_cap = cap;
        }
        if (need_sx_elems > found->sx_cap) {
            if (found->sx_buf) { q.wait(); sycl::free(found->sx_buf, ctx); found->sx_buf = nullptr; found->sx_cap = 0; }
            size_t cap = need_sx_elems;
            found->sx_buf = sycl::malloc_device<float>(cap, dev, ctx);
            if (!found->sx_buf) throw std::runtime_error("XmxScratchPool: failed to allocate SX scratch");
            found->sx_cap = cap;
        }
        if (need_ks_elems > found->ks_cap) {
            if (found->ks_buf) { q.wait(); sycl::free(found->ks_buf, ctx); found->ks_buf = nullptr; found->ks_cap = 0; }
            size_t cap = need_ks_elems;
            found->ks_buf = sycl::malloc_device<float>(cap, dev, ctx);
            if (!found->ks_buf) throw std::runtime_error("XmxScratchPool: failed to allocate KS scratch");
            found->ks_cap = cap;
        }
        out_p  = found->p_buf;
        out_sx = found->sx_buf;
        if (out_ks) *out_ks = found->ks_buf;
    }
};

inline XmxScratchPool& xmx_scratch_pool() {
    static XmxScratchPool pool;
    return pool;
}

constexpr bool xmx_wtype_uses_fp16(uint32_t wt) {
    return wt == GGML_Q8_0_P || wt == GGML_Q8_0 || wt == GGML_Q4_K || wt == GGML_Q5_K || wt == GGML_Q6_K ||
           wt == GGML_Q4_K_P || wt == GGML_Q5_K_P || wt == GGML_Q6_K_P ||
           wt == GGML_IQ1_S || wt == GGML_IQ1_M || wt == GGML_IQ2_XXS || wt == GGML_IQ2_XS ||
           wt == GGML_IQ2_S || wt == GGML_IQ3_XXS || wt == GGML_IQ3_S;
}

template <int PARTS = 2>
inline void launch_xmx_split_x(
    sycl::queue& q,
    const float* X,
    sycl::ext::oneapi::bfloat16* P,
    float* SX_T,
    int M, int Mpad, int K
) {
    const size_t n_blk32 = static_cast<size_t>(K / 32);
    const size_t plane = static_cast<size_t>(Mpad) * static_cast<size_t>(K);
    const size_t total_sg = static_cast<size_t>(Mpad) * n_blk32;
    constexpr size_t WG_SG = 16;
    const size_t num_wgs = (total_sg + WG_SG - 1) / WG_SG;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(num_wgs * WG_SG * B70_SG, WG_SG * B70_SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(B70_SG)]] {
            auto sg = it.get_sub_group();
            size_t sg_id = it.get_group(0) * WG_SG + static_cast<size_t>(sg.get_group_linear_id());
            if (sg_id >= total_sg) return;
            int lane = static_cast<int>(sg.get_local_linear_id());
            size_t m = sg_id / n_blk32;
            size_t b = sg_id % n_blk32;
            size_t k0 = b * 32;
            float v0 = 0.0f, v1 = 0.0f;
            if (m < static_cast<size_t>(M)) {
                const float* xm = X + m * static_cast<size_t>(K) + k0;
                v0 = xm[lane];
                v1 = xm[16 + lane];
            }
            size_t off = m * static_cast<size_t>(K) + k0 + static_cast<size_t>(lane);
            using bf = sycl::ext::oneapi::bfloat16;
            if constexpr (PARTS == 1) {
                sycl::half* Ph = reinterpret_cast<sycl::half*>(P);
                Ph[off]      = static_cast<sycl::half>(sycl::clamp(v0, -65504.0f, 65504.0f));
                Ph[off + 16] = static_cast<sycl::half>(sycl::clamp(v1, -65504.0f, 65504.0f));
            } else if constexpr (PARTS == 3) {
                uint16_t a0, a1, a2, b0, b1, b2;
                bf16_split3(v0, a0, a1, a2);
                bf16_split3(v1, b0, b1, b2);
                P[0 * plane + off]      = sycl::bit_cast<bf>(a0);
                P[1 * plane + off]      = sycl::bit_cast<bf>(a1);
                P[2 * plane + off]      = sycl::bit_cast<bf>(a2);
                P[0 * plane + off + 16] = sycl::bit_cast<bf>(b0);
                P[1 * plane + off + 16] = sycl::bit_cast<bf>(b1);
                P[2 * plane + off + 16] = sycl::bit_cast<bf>(b2);
            } else {
                uint16_t a0, a1, b0, b1;
                bf16_split2(v0, a0, a1);
                bf16_split2(v1, b0, b1);
                P[0 * plane + off]      = sycl::bit_cast<bf>(a0);
                P[1 * plane + off]      = sycl::bit_cast<bf>(a1);
                P[0 * plane + off + 16] = sycl::bit_cast<bf>(b0);
                P[1 * plane + off + 16] = sycl::bit_cast<bf>(b1);
            }
            if (SX_T) {
                float sx = sycl::reduce_over_group(sg, v0 + v1, sycl::plus<float>());
                if (lane == 0) SX_T[static_cast<size_t>(b) * Mpad + m] = sx;
            }
        }
    ));
}

template <uint32_t WType, int MT, int NSG = 8, bool USE_KSPLIT = false, bool FORCE_FP16 = false, bool UNIFORM_Q4K = false>
struct XmxExactGemmKernel {
    static_assert(!UNIFORM_Q4K || (WType == GGML_Q4_K && !USE_KSPLIT && !FORCE_FP16));
    static constexpr int SG = 16;
    static constexpr int M_TILE = MT * 8;  // 8, 16, or 32 tokens per WG
    static constexpr bool HAS_DMIN = (WType == GGML_Q4_K || WType == GGML_Q5_K || WType == GGML_Q4_K_P || WType == GGML_Q5_K_P);
    static constexpr bool USE_FP16 = FORCE_FP16 && xmx_wtype_uses_fp16(WType);
    static constexpr int A_PARTS = (WType == GGML_F32 || (!USE_FP16 && WType == GGML_NVFP4)) ? 3 : (USE_FP16 ? 1 : 2);
    static constexpr size_t SLM_PER_SG = 128u;

    const uint8_t* W;
    const sycl::ext::oneapi::bfloat16* P;
    const float* SX_T;
    float* Y;
    const float* bias;
    size_t row_bytes;
    size_t plane;
    int N, K, M, Mpad;
    bool add_to_y;
    sycl::local_accessor<float, 1> c_slm;     // NSG * 128 f32 (4 KB/WG, epilogue fallback only)
    int gn_tiles = 1;
    int k_splits = 1;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        if constexpr (MT == 1 || (USE_FP16 && (WType == GGML_Q8_0 || WType == GGML_Q8_0_P))) {
            return sycl::ext::oneapi::experimental::properties{
                sycl::ext::intel::experimental::grf_size<128>,
                sycl::ext::oneapi::experimental::sub_group_size<16>
            };
        } else {
            return sycl::ext::oneapi::experimental::properties{
                sycl::ext::intel::experimental::grf_size<256>,
                sycl::ext::oneapi::experimental::sub_group_size<16>
            };
        }
    }

    static inline uint16_t int_to_bf16(int v) {
        return static_cast<uint16_t>(sycl::bit_cast<uint32_t>(static_cast<float>(v)) >> 16);
    }

    template <int I, int Lim, typename Fn>
    static inline void for_const(Fn&& fn) {
        if constexpr (I < Lim) {
            fn(std::integral_constant<int, I>{});
            for_const<I + 1, Lim>(fn);
        }
    }

    // 4-byte-aligned 16-byte load for 2-byte-aligned addresses where +18 bytes are valid (Q6_K ql/qh)
    static inline sycl::uint4 load16_a2(const uint8_t* ptr) {
        uintptr_t a = reinterpret_cast<uintptr_t>(ptr);
        const uint32_t* p4 = reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3));
        if ((a & 2u) == 0u) {
            return sycl::uint4(p4[0], p4[1], p4[2], p4[3]);
        } else {
            uint32_t w0 = p4[0], w1 = p4[1], w2 = p4[2], w3 = p4[3], w4 = p4[4];
            return sycl::uint4((w0 >> 16) | (w1 << 16), (w1 >> 16) | (w2 << 16),
                               (w2 >> 16) | (w3 << 16), (w3 >> 16) | (w4 << 16));
        }
    }

    void operator()(sycl::nd_item<2> it) const {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        using bf = sycl::ext::oneapi::bfloat16;
        using ElemT = std::conditional_t<USE_FP16, sycl::half, bf>;
        using MatA = jm::joint_matrix<sycl::sub_group, ElemT, jm::use::a, 8, 16, jm::layout::row_major>;
        using MatB = jm::joint_matrix<sycl::sub_group, ElemT, jm::use::b, 16, 16, jm::layout::ext_intel_packed>;
        using MatC = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;

        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        // L2-friendly dispatch: group(0) = gn_i (or gn_i * k_splits + ks), group(1) = gm_i (innermost!)
        // All M-tiles sharing the same weight block run concurrently -> ~8x L2 hit rate on W!
        const int g0    = static_cast<int>(it.get_group(0));
        const int gn_i  = USE_KSPLIT ? (g0 / k_splits) : g0;
        const int ks    = USE_KSPLIT ? (g0 % k_splits) : 0;
        const int gm_i  = static_cast<int>(it.get_group(1));
        const int m0    = gm_i * M_TILE;
        const int n0    = (gn_i * NSG + sg_id) * 16;
        if (n0 >= N || m0 >= M) return;

        const int k_chunk = USE_KSPLIT ? (K / k_splits) : K;
        const int k_begin = USE_KSPLIT ? (ks * k_chunk) : 0;
        const int k_end   = USE_KSPLIT ? (k_begin + k_chunk) : K;
        float* Y_out      = USE_KSPLIT ? (Y + static_cast<size_t>(ks) * static_cast<size_t>(M) * static_cast<size_t>(N)) : Y;

        const bool col_valid = (n0 + lane < N);
        const int row_n = col_valid ? (n0 + lane) : (N - 1);
        const uint8_t* wrow = W + static_cast<size_t>(row_n) * row_bytes;
        auto gp = [](const ElemT* p) {
            return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p);
        };
        const ElemT* Pm = reinterpret_cast<const ElemT*>(P) + static_cast<size_t>(m0) * K;
        auto int_to_elem = [](int v) -> ElemT {
            if constexpr (USE_FP16) return static_cast<sycl::half>(v);
            else                    return sycl::bit_cast<bf>(int_to_bf16(v));
        };

        // Named scalar joint_matrix accumulators (SPIR-V forbids arrays/GEPs on CooperativeMatrixKHR)
        MatC tot0, tot1, tot2, tot3;
        auto get_tot = [&](auto idx) -> MatC& {
            constexpr int I = decltype(idx)::value;
            if constexpr (I == 0) return tot0;
            else if constexpr (I == 1) return tot1;
            else if constexpr (I == 2) return tot2;
            else return tot3;
        };
        for_const<0, MT>([&](auto mt_c) { jm::joint_matrix_fill(sg, get_tot(mt_c), 0.0f); });

        // Build MatB 100% in registers (zero b_slm barriers across WG!)
        MatB mb;
        jm::joint_matrix_fill(sg, mb, sycl::bit_cast<ElemT>(uint16_t(0)));

        // Batched 2D-block-load of a0..a{MT-1} per part, then interleaved DPAS (zero RAW stalls!)
        auto dpas_step = [&](int k_off, auto& get_c, const MatC& cz, bool is_first) {
            MatA a0, a1, a2, a3;
            auto get_a = [&](auto idx) -> MatA& {
                constexpr int I = decltype(idx)::value;
                if constexpr (I == 0) return a0;
                else if constexpr (I == 1) return a1;
                else if constexpr (I == 2) return a2;
                else return a3;
            };
            // Part 0
            for_const<0, MT>([&](auto m_c) {
                jm::joint_matrix_load(sg, get_a(m_c), gp(Pm + static_cast<size_t>(decltype(m_c)::value * 8) * K + k_off), K);
            });
            for_const<0, MT>([&](auto m_c) {
                MatC& cm = get_c(m_c);
                if (is_first) jm::joint_matrix_mad(sg, cm, get_a(m_c), mb, cz);
                else          jm::joint_matrix_mad(sg, cm, get_a(m_c), mb, cm);
            });
            // Part 1 (BF16/F16/F32 only; quantized types use native 1-part FP16 A_PARTS==1!)
            if constexpr (A_PARTS >= 2) {
                for_const<0, MT>([&](auto m_c) {
                    jm::joint_matrix_load(sg, get_a(m_c), gp(Pm + plane + static_cast<size_t>(decltype(m_c)::value * 8) * K + k_off), K);
                });
                for_const<0, MT>([&](auto m_c) {
                    MatC& cm = get_c(m_c);
                    jm::joint_matrix_mad(sg, cm, get_a(m_c), mb, cm);
                });
            }
            // Part 2 (F32 only)
            if constexpr (A_PARTS == 3) {
                for_const<0, MT>([&](auto m_c) {
                    jm::joint_matrix_load(sg, get_a(m_c), gp(Pm + 2 * plane + static_cast<size_t>(decltype(m_c)::value * 8) * K + k_off), K);
                });
                for_const<0, MT>([&](auto m_c) {
                    MatC& cm = get_c(m_c);
                    jm::joint_matrix_mad(sg, cm, get_a(m_c), mb, cm);
                });
            }
        };

        if constexpr (WType == GGML_Q8_0_P) {
            const int n_blocks = K / 32;
            const int b_begin = USE_KSPLIT ? (k_begin / 32) : 0;
            const int b_end   = USE_KSPLIT ? (k_end   / 32) : n_blocks;
            const uint16_t* d_row = reinterpret_cast<const uint16_t*>(W + static_cast<size_t>(N) * static_cast<size_t>(K))
                                  + static_cast<size_t>(row_n) * static_cast<size_t>(n_blocks);
            const sycl::uint4* q4_row = reinterpret_cast<const sycl::uint4*>(W + static_cast<size_t>(row_n) * static_cast<size_t>(K));
            if constexpr (USE_FP16) {
                // Pre-scaled FP16 MatB (dh * int8 -> half): scalar unpack avoids IGC vec.convert split, direct accumulate into tot0..tot3!
                auto run_prescaled = [&](sycl::uint4 qv, sycl::half dh, int k_off) {
                    const uint32_t u[4] = {qv.x(), qv.y(), qv.z(), qv.w()};
                    sycl::half bv[16];
                    #pragma unroll
                    for (int e = 0; e < 16; ++e)
                        bv[e] = static_cast<sycl::half>(static_cast<int>(static_cast<int8_t>((u[e >> 2] >> ((e & 3) * 8)) & 0xFFu))) * dh;
                    int ei = 0;
                    jm::joint_matrix_apply(sg, mb, [&](ElemT& x) { x = bv[ei++]; });
                    MatA a0, a1, a2, a3;
                    auto get_a = [&](auto idx) -> MatA& {
                        constexpr int I = decltype(idx)::value;
                        if constexpr (I == 0) return a0; else if constexpr (I == 1) return a1;
                        else if constexpr (I == 2) return a2; else return a3;
                    };
                    for_const<0, MT>([&](auto m_c) {
                        jm::joint_matrix_load(sg, get_a(m_c), gp(Pm + static_cast<size_t>(decltype(m_c)::value * 8) * K + k_off), K);
                    });
                    for_const<0, MT>([&](auto m_c) {
                        MatC& cm = get_tot(m_c);
                        jm::joint_matrix_mad(sg, cm, get_a(m_c), mb, cm);
                    });
                };
                for (int b = b_begin; b < b_end; b += 2) {
                    const uint32_t d_pair = reinterpret_cast<const uint32_t*>(d_row)[b >> 1];
                    const sycl::half dh0 = sycl::bit_cast<sycl::half>(static_cast<uint16_t>(d_pair & 0xFFFFu));
                    const sycl::half dh1 = sycl::bit_cast<sycl::half>(static_cast<uint16_t>(d_pair >> 16));
                    const sycl::uint4 q0 = q4_row[b * 2 + 0];
                    const sycl::uint4 q1 = q4_row[b * 2 + 1];
                    const sycl::uint4 q2 = q4_row[b * 2 + 2];
                    const sycl::uint4 q3 = q4_row[b * 2 + 3];
                    run_prescaled(q0, dh0, b * 32 + 0);
                    run_prescaled(q1, dh0, b * 32 + 16);
                    run_prescaled(q2, dh1, (b + 1) * 32 + 0);
                    run_prescaled(q3, dh1, (b + 1) * 32 + 16);
                }
            } else {
                MatC c0, c1, c2, c3, cz;
                jm::joint_matrix_fill(sg, cz, 0.0f);
                auto get_c = [&](auto idx) -> MatC& {
                    constexpr int I = decltype(idx)::value;
                    if constexpr (I == 0) return c0; else if constexpr (I == 1) return c1;
                    else if constexpr (I == 2) return c2; else return c3;
                };
                for (int b = b_begin; b < b_end; b += 2) {
                    const uint32_t d_pair = reinterpret_cast<const uint32_t*>(d_row)[b >> 1];
                    const float d0 = f16_bits_to_f32(static_cast<uint16_t>(d_pair & 0xFFFFu));
                    const float d1 = f16_bits_to_f32(static_cast<uint16_t>(d_pair >> 16));
                    const sycl::uint4 q0 = q4_row[b * 2 + 0];
                    const sycl::uint4 q1 = q4_row[b * 2 + 1];
                    const sycl::uint4 q2 = q4_row[b * 2 + 2];
                    const sycl::uint4 q3 = q4_row[b * 2 + 3];
                    {
                        const uint32_t u0[4] = {q0.x(), q0.y(), q0.z(), q0.w()};
                        const uint32_t u1[4] = {q1.x(), q1.y(), q1.z(), q1.w()};
                        ElemT bv[16];
                        #pragma unroll
                        for (int e = 0; e < 16; ++e)
                            bv[e] = int_to_elem(static_cast<int>(static_cast<int8_t>((u0[e >> 2] >> ((e & 3) * 8)) & 0xFFu)));
                        int ei = 0;
                        jm::joint_matrix_apply(sg, mb, [&](ElemT& x) { x = bv[ei++]; });
                        dpas_step(b * 32 + 0, get_c, cz, true);

                        #pragma unroll
                        for (int e = 0; e < 16; ++e)
                            bv[e] = int_to_elem(static_cast<int>(static_cast<int8_t>((u1[e >> 2] >> ((e & 3) * 8)) & 0xFFu)));
                        ei = 0;
                        jm::joint_matrix_apply(sg, mb, [&](ElemT& x) { x = bv[ei++]; });
                        dpas_step(b * 32 + 16, get_c, cz, false);

                        for_const<0, MT>([&](auto m_c) {
                            jm::joint_matrix_apply(sg, get_tot(m_c), get_c(m_c), [=](float& x, float& y) { x = __builtin_fmaf(d0, y, x); });
                        });
                    }
                    {
                        const uint32_t v0[4] = {q2.x(), q2.y(), q2.z(), q2.w()};
                        const uint32_t v1[4] = {q3.x(), q3.y(), q3.z(), q3.w()};
                        ElemT bv[16];
                        #pragma unroll
                        for (int e = 0; e < 16; ++e)
                            bv[e] = int_to_elem(static_cast<int>(static_cast<int8_t>((v0[e >> 2] >> ((e & 3) * 8)) & 0xFFu)));
                        int ei = 0;
                        jm::joint_matrix_apply(sg, mb, [&](ElemT& x) { x = bv[ei++]; });
                        dpas_step((b + 1) * 32 + 0, get_c, cz, true);

                        #pragma unroll
                        for (int e = 0; e < 16; ++e)
                            bv[e] = int_to_elem(static_cast<int>(static_cast<int8_t>((v1[e >> 2] >> ((e & 3) * 8)) & 0xFFu)));
                        ei = 0;
                        jm::joint_matrix_apply(sg, mb, [&](ElemT& x) { x = bv[ei++]; });
                        dpas_step((b + 1) * 32 + 16, get_c, cz, false);

                        for_const<0, MT>([&](auto m_c) {
                            jm::joint_matrix_apply(sg, get_tot(m_c), get_c(m_c), [=](float& x, float& y) { x = __builtin_fmaf(d1, y, x); });
                        });
                    }
                }
            }
        } else if constexpr (WType == GGML_Q8_0) {
            const int n_blocks = K / 32;
            const int b_begin = USE_KSPLIT ? (k_begin / 32) : 0;
            const int b_end   = USE_KSPLIT ? (k_end   / 32) : n_blocks;
            const bool fast_pair = ((row_bytes & 3u) == 0u) && (((b_end - b_begin) & 1) == 0)
                                && ((b_begin & 1) == 0) && ((reinterpret_cast<uintptr_t>(W) & 3u) == 0u);
            if constexpr (USE_FP16) {
                auto run_prescaled_u = [&](const uint32_t u[4], sycl::half dh, int k_off) {
                    sycl::half bv[16];
                    #pragma unroll
                    for (int e = 0; e < 16; ++e)
                        bv[e] = static_cast<sycl::half>(static_cast<int>(static_cast<int8_t>((u[e >> 2] >> ((e & 3) * 8)) & 0xFFu))) * dh;
                    int ei = 0;
                    jm::joint_matrix_apply(sg, mb, [&](ElemT& x) { x = bv[ei++]; });
                    MatA a0, a1, a2, a3;
                    auto get_a = [&](auto idx) -> MatA& {
                        constexpr int I = decltype(idx)::value;
                        if constexpr (I == 0) return a0; else if constexpr (I == 1) return a1;
                        else if constexpr (I == 2) return a2; else return a3;
                    };
                    for_const<0, MT>([&](auto m_c) {
                        jm::joint_matrix_load(sg, get_a(m_c), gp(Pm + static_cast<size_t>(decltype(m_c)::value * 8) * K + k_off), K);
                    });
                    for_const<0, MT>([&](auto m_c) {
                        MatC& cm = get_tot(m_c);
                        jm::joint_matrix_mad(sg, cm, get_a(m_c), mb, cm);
                    });
                };
                if (fast_pair) {
                    for (int b = b_begin; b < b_end; b += 2) {
                        const uint32_t* p = reinterpret_cast<const uint32_t*>(wrow + static_cast<size_t>(b / 2) * 68);
                        const uint32_t w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
                        const uint32_t w5 = p[5], w6 = p[6], w7 = p[7], w8 = p[8];
                        const sycl::half dh0 = sycl::bit_cast<sycl::half>(static_cast<uint16_t>(w0 & 0xFFFFu));
                        const sycl::half dh1 = sycl::bit_cast<sycl::half>(static_cast<uint16_t>(w8 >> 16));
                        const uint32_t u0[4] = {(w0 >> 16) | (w1 << 16), (w1 >> 16) | (w2 << 16),
                                                (w2 >> 16) | (w3 << 16), (w3 >> 16) | (w4 << 16)};
                        const uint32_t u1[4] = {(w4 >> 16) | (w5 << 16), (w5 >> 16) | (w6 << 16),
                                                (w6 >> 16) | (w7 << 16), (w7 >> 16) | (w8 << 16)};
                        const uint32_t v0[4] = {p[9],  p[10], p[11], p[12]};
                        const uint32_t v1[4] = {p[13], p[14], p[15], p[16]};
                        run_prescaled_u(u0, dh0, b * 32 + 0);
                        run_prescaled_u(u1, dh0, b * 32 + 16);
                        run_prescaled_u(v0, dh1, (b + 1) * 32 + 0);
                        run_prescaled_u(v1, dh1, (b + 1) * 32 + 16);
                    }
                } else {
                    for (int b = b_begin; b < b_end; ++b) {
                        const uint8_t* blk = wrow + static_cast<size_t>(b) * 34;
                        const sycl::half dh = sycl::bit_cast<sycl::half>(rd_u16(blk));
                        #pragma unroll
                        for (int step = 0; step < 2; ++step) {
                            const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk + 2 + step * 16);
                            sycl::half bv[16];
                            #pragma unroll
                            for (int p_i = 0; p_i < 8; ++p_i) {
                                uint16_t pair = q16[p_i];
                                bv[2 * p_i + 0] = static_cast<sycl::half>(static_cast<int>(static_cast<int8_t>(pair & 0xFFu))) * dh;
                                bv[2 * p_i + 1] = static_cast<sycl::half>(static_cast<int>(static_cast<int8_t>(pair >> 8))) * dh;
                            }
                            int ei = 0;
                            jm::joint_matrix_apply(sg, mb, [&](ElemT& x) { x = bv[ei++]; });
                            const int k_off = b * 32 + step * 16;
                            MatA a0, a1, a2, a3;
                            auto get_a = [&](auto idx) -> MatA& {
                                constexpr int I = decltype(idx)::value;
                                if constexpr (I == 0) return a0; else if constexpr (I == 1) return a1;
                                else if constexpr (I == 2) return a2; else return a3;
                            };
                            for_const<0, MT>([&](auto m_c) {
                                jm::joint_matrix_load(sg, get_a(m_c), gp(Pm + static_cast<size_t>(decltype(m_c)::value * 8) * K + k_off), K);
                            });
                            for_const<0, MT>([&](auto m_c) {
                                MatC& cm = get_tot(m_c);
                                jm::joint_matrix_mad(sg, cm, get_a(m_c), mb, cm);
                            });
                        }
                    }
                }
            } else {
                MatC c0, c1, c2, c3, cz;
                jm::joint_matrix_fill(sg, cz, 0.0f);
                auto get_c = [&](auto idx) -> MatC& {
                    constexpr int I = decltype(idx)::value;
                    if constexpr (I == 0) return c0; else if constexpr (I == 1) return c1;
                    else if constexpr (I == 2) return c2; else return c3;
                };
                if (fast_pair) {
                    for (int b = b_begin; b < b_end; b += 2) {
                        const uint32_t* p = reinterpret_cast<const uint32_t*>(wrow + static_cast<size_t>(b / 2) * 68);
                        const uint32_t w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
                        const uint32_t w5 = p[5], w6 = p[6], w7 = p[7], w8 = p[8];
                        const float d0 = f16_bits_to_f32(static_cast<uint16_t>(w0 & 0xFFFFu));
                        const uint32_t u0[4] = {(w0 >> 16) | (w1 << 16), (w1 >> 16) | (w2 << 16),
                                                (w2 >> 16) | (w3 << 16), (w3 >> 16) | (w4 << 16)};
                        const uint32_t u1[4] = {(w4 >> 16) | (w5 << 16), (w5 >> 16) | (w6 << 16),
                                                (w6 >> 16) | (w7 << 16), (w7 >> 16) | (w8 << 16)};
                        ElemT bv[16];
                        #pragma unroll
                        for (int e = 0; e < 16; ++e)
                            bv[e] = int_to_elem(static_cast<int>(static_cast<int8_t>((u0[e >> 2] >> ((e & 3) * 8)) & 0xFFu)));
                        int ei = 0;
                        jm::joint_matrix_apply(sg, mb, [&](ElemT& x) { x = bv[ei++]; });
                        dpas_step(b * 32 + 0, get_c, cz, true);

                        #pragma unroll
                        for (int e = 0; e < 16; ++e)
                            bv[e] = int_to_elem(static_cast<int>(static_cast<int8_t>((u1[e >> 2] >> ((e & 3) * 8)) & 0xFFu)));
                        ei = 0;
                        jm::joint_matrix_apply(sg, mb, [&](ElemT& x) { x = bv[ei++]; });
                        dpas_step(b * 32 + 16, get_c, cz, false);

                        for_const<0, MT>([&](auto m_c) {
                            jm::joint_matrix_apply(sg, get_tot(m_c), get_c(m_c), [=](float& x, float& y) { x = __builtin_fmaf(d0, y, x); });
                        });

                        const float d1 = f16_bits_to_f32(static_cast<uint16_t>(w8 >> 16));
                        const uint32_t v0[4] = {p[9],  p[10], p[11], p[12]};
                        const uint32_t v1[4] = {p[13], p[14], p[15], p[16]};
                        #pragma unroll
                        for (int e = 0; e < 16; ++e)
                            bv[e] = int_to_elem(static_cast<int>(static_cast<int8_t>((v0[e >> 2] >> ((e & 3) * 8)) & 0xFFu)));
                        ei = 0;
                        jm::joint_matrix_apply(sg, mb, [&](ElemT& x) { x = bv[ei++]; });
                        dpas_step((b + 1) * 32 + 0, get_c, cz, true);

                        #pragma unroll
                        for (int e = 0; e < 16; ++e)
                            bv[e] = int_to_elem(static_cast<int>(static_cast<int8_t>((v1[e >> 2] >> ((e & 3) * 8)) & 0xFFu)));
                        ei = 0;
                        jm::joint_matrix_apply(sg, mb, [&](ElemT& x) { x = bv[ei++]; });
                        dpas_step((b + 1) * 32 + 16, get_c, cz, false);

                        for_const<0, MT>([&](auto m_c) {
                            jm::joint_matrix_apply(sg, get_tot(m_c), get_c(m_c), [=](float& x, float& y) { x = __builtin_fmaf(d1, y, x); });
                        });
                    }
                } else {
                    for (int b = b_begin; b < b_end; ++b) {
                        const uint8_t* blk = wrow + static_cast<size_t>(b) * 34;
                        const float d_lane = f16_bits_to_f32(rd_u16(blk));
                        #pragma unroll
                        for (int step = 0; step < 2; ++step) {
                            const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk + 2 + step * 16);
                            ElemT bv[16];
                            #pragma unroll
                            for (int p_i = 0; p_i < 8; ++p_i) {
                                uint16_t pair = q16[p_i];
                                bv[2 * p_i + 0] = int_to_elem(static_cast<int>(static_cast<int8_t>(pair & 0xFFu)));
                                bv[2 * p_i + 1] = int_to_elem(static_cast<int>(static_cast<int8_t>(pair >> 8)));
                            }
                            int ei = 0;
                            jm::joint_matrix_apply(sg, mb, [&](ElemT& x) { x = bv[ei++]; });
                            dpas_step(b * 32 + step * 16, get_c, cz, step == 0);
                        }
                        for_const<0, MT>([&](auto m_c) {
                            jm::joint_matrix_apply(sg, get_tot(m_c), get_c(m_c), [=](float& x, float& y) { x = __builtin_fmaf(d_lane, y, x); });
                        });
                    }
                }
            }
        } else if constexpr (WType == GGML_Q4_K || WType == GGML_Q5_K || WType == GGML_Q4_K_P || WType == GGML_Q5_K_P) {
            MatC c0, c1, c2, c3, cz;
            jm::joint_matrix_fill(sg, cz, 0.0f);
            auto get_c = [&](auto idx) -> MatC& {
                constexpr int I = decltype(idx)::value;
                if constexpr (I == 0) return c0; else if constexpr (I == 1) return c1;
                else if constexpr (I == 2) return c2; else return c3;
            };
            constexpr bool IS_PLANAR = (WType == GGML_Q4_K_P || WType == GGML_Q5_K_P);
            constexpr bool IS_Q5     = (WType == GGML_Q5_K   || WType == GGML_Q5_K_P);
            constexpr size_t BLK_BYTES = IS_Q5 ? 176 : 144;
            constexpr size_t QOFF      = IS_Q5 ? 48  : 16;
            const int n_blocks = K / 256;
            const int b_begin = USE_KSPLIT ? (k_begin / 256) : 0;
            const int b_end   = USE_KSPLIT ? (k_end   / 256) : n_blocks;
            const size_t b_tot = static_cast<size_t>(N) * static_cast<size_t>(n_blocks);
            const size_t row_b0 = static_cast<size_t>(row_n) * static_cast<size_t>(n_blocks);
            const uint8_t* qs_plane  = W;
            const uint8_t* qh_plane  = W + b_tot * 128u;
            const sycl::uint4* hdr_plane = reinterpret_cast<const sycl::uint4*>(W + b_tot * (IS_Q5 ? 160u : 128u));

            for (int b = b_begin; b < b_end; ++b) {
                const uint8_t* blk = wrow + static_cast<size_t>(b) * BLK_BYTES;
                const size_t bid = row_b0 + static_cast<size_t>(b);
                sycl::uint4 hv = IS_PLANAR ? hdr_plane[bid] : *reinterpret_cast<const sycl::uint4*>(blk);
                const float d    = f16_bits_to_f32(static_cast<uint16_t>(hv.x() & 0xFFFFu));
                const float dmin = f16_bits_to_f32(static_cast<uint16_t>(hv.x() >> 16));
                const uint32_t s0 = hv.y(), s1 = hv.z(), s2 = hv.w();

                sycl::uint4 qha, qhb;
                if constexpr (IS_Q5) {
                    const sycl::uint4* qhp = IS_PLANAR
                        ? reinterpret_cast<const sycl::uint4*>(qh_plane + bid * 32u)
                        : reinterpret_cast<const sycl::uint4*>(blk + 16);
                    qha = qhp[0]; qhb = qhp[1];
                }

                // Compact non-unrolled grp/sub loops -> fits cleanly in Xe2 I-cache, 0 spills!
                for (int grp = 0; grp < 4; ++grp) {
                    uint32_t sc0, mn0, sc1, mn1;
                    if constexpr (UNIFORM_Q4K) {
                        // The load-time scan proved the scale is one in every subblock and
                        // all minimum codes are identical. Keep the two BF16 activation
                        // parts and both ordered FP32 updates for each 32 values.
                        sc0 = sc1 = 1u;
                        mn0 = mn1 = s1 & 63u;
                    } else if (grp < 2) {
                        int sh = grp * 16;
                        sc0 = (s0 >> (sh + 0)) & 63u; mn0 = (s1 >> (sh + 0)) & 63u;
                        sc1 = (s0 >> (sh + 8)) & 63u; mn1 = (s1 >> (sh + 8)) & 63u;
                    } else {
                        int sh = (grp - 2) * 16;
                        uint32_t b0s = (s2 >> (sh + 0)) & 0xFFu, b1s = (s2 >> (sh + 8)) & 0xFFu;
                        sc0 = (b0s & 0xFu) | (((s0 >> (sh + 0)) & 0xC0u) >> 2);
                        mn0 = (b0s >> 4)   | (((s1 >> (sh + 0)) & 0xC0u) >> 2);
                        sc1 = (b1s & 0xFu) | (((s0 >> (sh + 8)) & 0xC0u) >> 2);
                        mn1 = (b1s >> 4)   | (((s1 >> (sh + 8)) & 0xC0u) >> 2);
                    }
                    const float d1 = d * static_cast<float>(sc0), dm1 = dmin * static_cast<float>(mn0);
                    const float d2 = d * static_cast<float>(sc1), dm2 = dmin * static_cast<float>(mn1);
                    const sycl::uint4* qp = IS_PLANAR
                        ? reinterpret_cast<const sycl::uint4*>(qs_plane + bid * 128u + grp * 32)
                        : reinterpret_cast<const sycl::uint4*>(blk + QOFF + grp * 32);
                    const sycl::uint4 qa = qp[0], qb = qp[1];

                    auto part = [&](int sub) {
                        const int sh = sub * 4;
                        const int sb = grp * 2 + sub;
                        const int blk32 = b * 8 + sb;
                        const float d_sub  = (sub == 0) ? d1  : d2;
                        const float dm_sub = (sub == 0) ? dm1 : dm2;

                        #pragma unroll
                        for (int step = 0; step < 2; ++step) {
                            sycl::uint4 qv = (step == 0) ? qa : qb;
                            const uint32_t u[4] = {qv.x(), qv.y(), qv.z(), qv.w()};
                            uint32_t h[4] = {0, 0, 0, 0};
                            if constexpr (IS_Q5) {
                                sycl::uint4 hqv = (step == 0) ? qha : qhb;
                                h[0] = hqv.x(); h[1] = hqv.y(); h[2] = hqv.z(); h[3] = hqv.w();
                            }
                            ElemT bv[16];
                            #pragma unroll
                            for (int e = 0; e < 16; ++e) {
                                uint32_t q = (u[e >> 2] >> ((e & 3) * 8 + sh)) & 0xFu;
                                if constexpr (IS_Q5) q |= ((h[e >> 2] >> ((e & 3) * 8 + sb)) & 1u) << 4;
                                bv[e] = int_to_elem(static_cast<int>(q));
                            }
                            int ei = 0;
                            jm::joint_matrix_apply(sg, mb, [&](ElemT& x) { x = bv[ei++]; });

                            dpas_step(blk32 * 32 + step * 16, get_c, cz, step == 0);
                        }

                        const float* sx_p = SX_T + static_cast<size_t>(blk32) * Mpad + m0;
                        for_const<0, MT>([&](auto m_c) {
                            constexpr int mt = decltype(m_c)::value;
                            const float* sp = sx_p + mt * 8;
                            int e = 0;
                            jm::joint_matrix_apply(sg, get_tot(m_c), get_c(m_c), [&](float& x, float& y) {
                                x = __builtin_fmaf(d_sub, y, __builtin_fmaf(-dm_sub, sp[e++], x));
                            });
                        });
                    };
                    if constexpr (UNIFORM_Q4K) {
                        part(0);
                        part(1);
                    } else {
                        for (int sub = 0; sub < 2; ++sub) part(sub);
                    }
                }
            }
        } else if constexpr (WType == GGML_Q6_K || WType == GGML_Q6_K_P) {
            MatC c0, c1, c2, c3, cz;
            jm::joint_matrix_fill(sg, cz, 0.0f);
            auto get_c = [&](auto idx) -> MatC& {
                constexpr int I = decltype(idx)::value;
                if constexpr (I == 0) return c0; else if constexpr (I == 1) return c1;
                else if constexpr (I == 2) return c2; else return c3;
            };
            constexpr bool IS_PLANAR = (WType == GGML_Q6_K_P);
            const int n_blocks = K / 256;
            const size_t b_tot = static_cast<size_t>(N) * static_cast<size_t>(n_blocks);
            const size_t row_b0 = static_cast<size_t>(row_n) * static_cast<size_t>(n_blocks);
            const uint8_t* ql_plane = W;
            const uint8_t* qh_plane = W + b_tot * 128u;
            const int8_t*  sc_plane = reinterpret_cast<const int8_t*>(W + b_tot * 192u);
            const uint16_t* d_plane = reinterpret_cast<const uint16_t*>(W + b_tot * 208u);

            for (int b = 0; b < n_blocks; ++b) {
                const size_t bid = row_b0 + static_cast<size_t>(b);
                const uint8_t* blk = wrow + static_cast<size_t>(b) * 210;
                const uint8_t* ql = IS_PLANAR ? (ql_plane + bid * 128u) : blk;
                const uint8_t* qh = IS_PLANAR ? (qh_plane + bid * 64u)  : (blk + 128);
                const int8_t*  sc = IS_PLANAR ? (sc_plane + bid * 16u)  : reinterpret_cast<const int8_t*>(blk + 192);
                const float d = f16_bits_to_f32(IS_PLANAR ? d_plane[bid] : rd_u16(blk + 208));

                for (int half_i = 0; half_i < 2; ++half_i) {
                    #pragma unroll
                    for (int is = 0; is < 2; ++is) {
                        const sycl::uint4 hv4 = IS_PLANAR
                            ? *reinterpret_cast<const sycl::uint4*>(qh + half_i * 32 + is * 16)
                            : load16_a2(qh + half_i * 32 + is * 16);
                        const uint32_t hv[4] = {hv4.x(), hv4.y(), hv4.z(), hv4.w()};
                        auto run_pair = [&](int q_lo_idx, const uint8_t* ql_ptr) {
                            const sycl::uint4 lv4 = IS_PLANAR
                                ? *reinterpret_cast<const sycl::uint4*>(ql_ptr)
                                : load16_a2(ql_ptr);
                            const uint32_t lv[4] = {lv4.x(), lv4.y(), lv4.z(), lv4.w()};
                            #pragma unroll
                            for (int hi_nib = 0; hi_nib < 2; ++hi_nib) {
                                const int qpart = q_lo_idx + hi_nib * 2;
                                const int ql_shift = hi_nib * 4;
                                const int qh_shift = qpart * 2;
                                const float d_step = d * static_cast<float>(sc[half_i * 8 + qpart * 2 + is]);
                                ElemT bv[16];
                                #pragma unroll
                                for (int e = 0; e < 16; ++e) {
                                    int sh = (e & 3) * 8;
                                    int q = static_cast<int>(((lv[e >> 2] >> (sh + ql_shift)) & 0xFu)
                                                           | (((hv[e >> 2] >> (sh + qh_shift)) & 3u) << 4)) - 32;
                                    bv[e] = int_to_elem(q);
                                }
                                int ei = 0;
                                jm::joint_matrix_apply(sg, mb, [&](ElemT& x) { x = bv[ei++]; });
                                dpas_step(b * 256 + half_i * 128 + qpart * 32 + is * 16, get_c, cz, true);
                                for_const<0, MT>([&](auto m_c) {
                                    jm::joint_matrix_apply(sg, get_tot(m_c), get_c(m_c), [=](float& x, float& y) { x = __builtin_fmaf(d_step, y, x); });
                                });
                            }
                        };
                        run_pair(0, ql + half_i * 64 +  0 + is * 16);
                        run_pair(1, ql + half_i * 64 + 32 + is * 16);
                    }
                }
            }
        } else if constexpr (WType == GGML_F32) {
            // Exact 3-part FP32 weight split in-flight (w = B0 + B1 + B2) x 3-part X (P0 + P1 + P2)
            // 6-term triangular DPAS: B0*(P0+P1+P2) + B1*(P0+P1) + B2*P0 (omits only <= 2^-24 terms)
            const int n_steps = K / 16;
            const int st_begin = USE_KSPLIT ? (k_begin / 16) : 0;
            const int st_end   = USE_KSPLIT ? (k_end   / 16) : n_steps;
            const sycl::float4* w4 = reinterpret_cast<const sycl::float4*>(wrow);
            auto dpas_f32 = [&](int k_off, int max_p) {
                MatA a0, a1, a2, a3;
                auto get_a = [&](auto idx) -> MatA& {
                    constexpr int I = decltype(idx)::value;
                    if constexpr (I == 0) return a0;
                    else if constexpr (I == 1) return a1;
                    else if constexpr (I == 2) return a2;
                    else return a3;
                };
                for_const<0, MT>([&](auto m_c) {
                    jm::joint_matrix_load(sg, get_a(m_c), gp(Pm + static_cast<size_t>(decltype(m_c)::value * 8) * K + k_off), K);
                });
                for_const<0, MT>([&](auto m_c) {
                    MatC& cm = get_tot(m_c);
                    jm::joint_matrix_mad(sg, cm, get_a(m_c), mb, cm);
                });
                if (max_p >= 1) {
                    for_const<0, MT>([&](auto m_c) {
                        jm::joint_matrix_load(sg, get_a(m_c), gp(Pm + plane + static_cast<size_t>(decltype(m_c)::value * 8) * K + k_off), K);
                    });
                    for_const<0, MT>([&](auto m_c) {
                        MatC& cm = get_tot(m_c);
                        jm::joint_matrix_mad(sg, cm, get_a(m_c), mb, cm);
                    });
                }
                if (max_p >= 2) {
                    for_const<0, MT>([&](auto m_c) {
                        jm::joint_matrix_load(sg, get_a(m_c), gp(Pm + 2 * plane + static_cast<size_t>(decltype(m_c)::value * 8) * K + k_off), K);
                    });
                    for_const<0, MT>([&](auto m_c) {
                        MatC& cm = get_tot(m_c);
                        jm::joint_matrix_mad(sg, cm, get_a(m_c), mb, cm);
                    });
                }
            };
            for (int st = st_begin; st < st_end; ++st) {
                sycl::float4 f0 = w4[st * 4 + 0], f1 = w4[st * 4 + 1];
                sycl::float4 f2 = w4[st * 4 + 2], f3 = w4[st * 4 + 3];
                const float wf[16] = {
                    f0.x(), f0.y(), f0.z(), f0.w(),
                    f1.x(), f1.y(), f1.z(), f1.w(),
                    f2.x(), f2.y(), f2.z(), f2.w(),
                    f3.x(), f3.y(), f3.z(), f3.w()
                };
                uint16_t b0[16], b1[16], b2[16];
                #pragma unroll
                for (int e = 0; e < 16; ++e) bf16_split3(wf[e], b0[e], b1[e], b2[e]);
                int ei = 0;
                jm::joint_matrix_apply(sg, mb, [&](bf& x) { x = sycl::bit_cast<bf>(b0[ei++]); });
                dpas_f32(st * 16, 2);
                ei = 0;
                jm::joint_matrix_apply(sg, mb, [&](bf& x) { x = sycl::bit_cast<bf>(b1[ei++]); });
                dpas_f32(st * 16, 1);
                ei = 0;
                jm::joint_matrix_apply(sg, mb, [&](bf& x) { x = sycl::bit_cast<bf>(b2[ei++]); });
                dpas_f32(st * 16, 0);
            }
        } else if constexpr (WType == GGML_NVFP4) {
            // 64 elems/block (36 B): 4 UE4M3 scales + 4x8 code bytes; weight = E2M1 * UE4M3 <= 6 sig bits -> exact BF16!
            // Paired with 3-part exact FP32->BF16 X split (A_PARTS == 3) for lossless FP32 precision.
            const int n_blocks = K / 64;
            const int b_begin = USE_KSPLIT ? (k_begin / 64) : 0;
            const int b_end   = USE_KSPLIT ? (k_end   / 64) : n_blocks;
            MatC dummy;
            auto ue4m3_fast_x2p15 = [](uint32_t x) -> float {
                if (x == 0x7Fu) return 0.0f;
                const uint32_t e = (x >> 3) & 0xFu;
                const uint32_t m = x & 0x7u;
                if (e == 0u) return static_cast<float>(m) * 32.0f;
                return sycl::bit_cast<float>(((e + 134u) << 23) | (m << 20));
            };
            auto h_to_elem = [](uint32_t h16, float d15) -> ElemT {
                const float w = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(h16))) * d15;
                if constexpr (USE_FP16) return static_cast<ElemT>(w);
                else                    return sycl::bit_cast<bf>(static_cast<uint16_t>(sycl::bit_cast<uint32_t>(w) >> 16));
            };
            auto unpack_q32 = [&](uint32_t q, float d15, int lo_off, ElemT (&bv)[16]) {
                const uint32_t p_lo02 = ((q << 9) & 0x0E000E00u) | ((q << 12) & 0x80008000u);
                const uint32_t p_lo13 = ((q << 1) & 0x0E000E00u) | ((q << 4)  & 0x80008000u);
                const uint32_t p_hi02 = ((q << 5) & 0x0E000E00u) | ((q << 8)  & 0x80008000u);
                const uint32_t p_hi13 = ((q >> 3) & 0x0E000E00u) | ( q        & 0x80008000u);
                bv[lo_off + 0]  = h_to_elem(p_lo02 & 0xFFFFu, d15);
                bv[lo_off + 1]  = h_to_elem(p_lo13 & 0xFFFFu, d15);
                bv[lo_off + 2]  = h_to_elem(p_lo02 >> 16,     d15);
                bv[lo_off + 3]  = h_to_elem(p_lo13 >> 16,     d15);
                bv[lo_off + 8]  = h_to_elem(p_hi02 & 0xFFFFu, d15);
                bv[lo_off + 9]  = h_to_elem(p_hi13 & 0xFFFFu, d15);
                bv[lo_off + 10] = h_to_elem(p_hi02 >> 16,     d15);
                bv[lo_off + 11] = h_to_elem(p_hi13 >> 16,     d15);
            };
            for (int b = b_begin; b < b_end; ++b) {
                // 36 B/block is 4B-aligned when W is 4B-aligned, never 16B-aligned: use uint32_t loads only.
                const uint32_t* bp = reinterpret_cast<const uint32_t*>(wrow + static_cast<size_t>(b) * 36u);
                const uint32_t sc_word = bp[0];
                for (int sub = 0; sub < 4; ++sub) {
                    const float d15 = ue4m3_fast_x2p15((sc_word >> (sub * 8)) & 0xFFu);
                    const uint32_t q_lo = bp[1 + sub * 2];
                    const uint32_t q_hi = bp[2 + sub * 2];
                    ElemT bv[16];
                    unpack_q32(q_lo, d15, 0, bv);
                    unpack_q32(q_hi, d15, 4, bv);
                    int ei = 0;
                    jm::joint_matrix_apply(sg, mb, [&](ElemT& x) { x = bv[ei++]; });
                    dpas_step(b * 64 + sub * 16, get_tot, dummy, false);
                }
            }
        } else {
            // BF16 or F16: 16-elem K steps, vectorized 16B loads
            const int n_steps = K / 16;
            const int st_begin = USE_KSPLIT ? (k_begin / 16) : 0;
            const int st_end   = USE_KSPLIT ? (k_end   / 16) : n_steps;
            const sycl::uint4* w4 = reinterpret_cast<const sycl::uint4*>(wrow);
            MatC dummy;
            for (int st = st_begin; st < st_end; ++st) {
                sycl::uint4 v0 = w4[st * 2 + 0], v1 = w4[st * 2 + 1];
                const uint32_t raw[8] = {v0.x(), v0.y(), v0.z(), v0.w(), v1.x(), v1.y(), v1.z(), v1.w()};
                uint16_t bv[16];
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    if constexpr (WType == GGML_BF16) {
                        bv[2 * p + 0] = static_cast<uint16_t>(raw[p] & 0xFFFFu);
                        bv[2 * p + 1] = static_cast<uint16_t>(raw[p] >> 16);
                    } else {
                        bv[2 * p + 0] = bf_rn(f16_bits_to_f32(static_cast<uint16_t>(raw[p] & 0xFFFFu)));
                        bv[2 * p + 1] = bf_rn(f16_bits_to_f32(static_cast<uint16_t>(raw[p] >> 16)));
                    }
                }
                int ei = 0;
                jm::joint_matrix_apply(sg, mb, [&](bf& x) { x = sycl::bit_cast<bf>(bv[ei++]); });
                dpas_step(st * 16, get_tot, dummy, false);
            }
        }

        // Fast direct 2D global store when full 8x16 tile & 16B-aligned pitch & no bias/add, else SLM epilogue
        const bool fast_store = (!bias && !add_to_y && (n0 + 16 <= N) && ((N & 3) == 0));
        auto c_ptr = c_slm.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sg_id) * SLM_PER_SG;
        float* c_base = &c_slm[0] + static_cast<size_t>(sg_id) * SLM_PER_SG;
        const float bv_col = (bias && col_valid) ? bias[n0 + lane] : 0.0f;
        for_const<0, MT>([&](auto mt_c) {
            constexpr int mt = decltype(mt_c)::value;
            const int m_base = m0 + mt * 8;
            if (fast_store && (m_base + 8 <= M)) {
                jm::joint_matrix_store(
                    sg, get_tot(mt_c),
                    sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        Y_out + static_cast<size_t>(m_base) * N + n0),
                    N, jm::layout::row_major);
            } else {
                jm::joint_matrix_store(sg, get_tot(mt_c), c_ptr, 16, jm::layout::row_major);
                sycl::group_barrier(sg);
                if (col_valid) {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        if (m_base + e < M) {
                            size_t idx = static_cast<size_t>(m_base + e) * N + (n0 + lane);
                            float val = c_base[e * 16 + lane] + bv_col;
                            if (add_to_y) Y_out[idx] += val;
                            else          Y_out[idx]  = val;
                        }
                    }
                }
                sycl::group_barrier(sg);
            }
        });
    }
};

// Dense I-quant XMX: one-part FP16 activations, exact integer FP16 weight grids,
// and FP32 per-32-element scale accumulation. Kept separate from XmxExactGemmKernel
// so existing quant/BF16/F16 kernel identities and codegen remain unchanged.
template <uint32_t WType, int MT, int NSG = 8>
struct IQuantXmxGemmKernel {
    static_assert(WType == GGML_IQ1_S || WType == GGML_IQ3_S || WType == GGML_IQ4_XS);
    static_assert(MT == 1 || MT == 2);
    static_assert(NSG > 0);
    static constexpr int SG = 16;
    static constexpr int M_TILE = MT * 8;
    static constexpr size_t SLM_PER_SG = 128u;

    const uint8_t* W;
    const sycl::ext::oneapi::bfloat16* P;
    float* Y;
    const float* bias;
    const iquant_detail::DeviceLut* lut;
    size_t row_bytes;
    size_t plane;
    int N, K, M;
    bool add_to_y;
    sycl::local_accessor<float, 1> c_slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    template <int I, int Lim, typename Fn>
    static inline void for_const(Fn&& fn) {
        if constexpr (I < Lim) {
            fn(std::integral_constant<int, I>{});
            for_const<I + 1, Lim>(fn);
        }
    }

    void operator()(sycl::nd_item<2> it) const {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        using ElemT = sycl::half;
        using MatA = jm::joint_matrix<sycl::sub_group, ElemT, jm::use::a, 8, 16, jm::layout::row_major>;
        using MatB = jm::joint_matrix<sycl::sub_group, ElemT, jm::use::b, 16, 16, jm::layout::ext_intel_packed>;
        using MatC = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;

        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int gn_i = static_cast<int>(it.get_group(0));
        const int gm_i = static_cast<int>(it.get_group(1));
        const int m0 = gm_i * M_TILE;
        const int n0 = (gn_i * NSG + sg_id) * 16;
        if (n0 >= N || m0 >= M) return;

        const bool col_valid = n0 + lane < N;
        const int row_n = col_valid ? (n0 + lane) : (N - 1);
        const uint8_t* wrow = W + static_cast<size_t>(row_n) * row_bytes;
        auto gp = [](const ElemT* p) {
            return sycl::address_space_cast<sycl::access::address_space::global_space,
                                            sycl::access::decorated::no>(p);
        };
        const ElemT* Pm = reinterpret_cast<const ElemT*>(P) + static_cast<size_t>(m0) * K;

        MatC tot0, tot1;
        auto get_tot = [&](auto idx) -> MatC& {
            if constexpr (decltype(idx)::value == 0) return tot0;
            else return tot1;
        };
        for_const<0, MT>([&](auto mt) { jm::joint_matrix_fill(sg, get_tot(mt), 0.0f); });
        MatC c0, c1, cz;
        auto get_c = [&](auto idx) -> MatC& {
            if constexpr (decltype(idx)::value == 0) return c0;
            else return c1;
        };
        jm::joint_matrix_fill(sg, cz, 0.0f);
        MatB mb;
        jm::joint_matrix_fill(sg, mb, sycl::bit_cast<ElemT>(uint16_t(0)));

        auto dpas_step = [&](int k_off, bool first) {
            MatA a0, a1;
            auto get_a = [&](auto idx) -> MatA& {
                if constexpr (decltype(idx)::value == 0) return a0;
                else return a1;
            };
            for_const<0, MT>([&](auto mt) {
                jm::joint_matrix_load(sg, get_a(mt),
                    gp(Pm + static_cast<size_t>(decltype(mt)::value * 8) * K + k_off), K);
            });
            for_const<0, MT>([&](auto mt) {
                MatC& cm = get_c(mt);
                if (first) jm::joint_matrix_mad(sg, cm, get_a(mt), mb, cz);
                else       jm::joint_matrix_mad(sg, cm, get_a(mt), mb, cm);
            });
        };

        const int n_blocks = K / 256;
        for (int b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * iquant_detail::block_bytes(WType);
            const float d = (WType == GGML_IQ1_S) ? 0.0f : f16_bits_to_f32(iquant_detail::load_u16(blk));
            for (int ib = 0; ib < 8; ++ib) {
                float db;
                if constexpr (WType == GGML_IQ3_S) {
                    const uint8_t sc = blk[106 + ib / 2];
                    const int sn = (ib & 1) ? (sc >> 4) : (sc & 15);
                    db = d * static_cast<float>(1 + 2 * sn);
                } else if constexpr (WType == GGML_IQ4_XS) {
                    const uint16_t sh = iquant_detail::load_u16(blk + 2);
                    const uint8_t sl = blk[4 + ib / 2];
                    const int ls = ((sl >> (4 * (ib & 1))) & 15) |
                                   (((sh >> (2 * ib)) & 3) << 4);
                    db = d * static_cast<float>(ls - 32);
                }
                #pragma unroll
                for (int step = 0; step < 2; ++step) {
                    ElemT bv[16];
                    if constexpr (WType == GGML_IQ1_S) {
                        db = iquant_detail::load_iquant_xmx_tile<WType>(blk, lut, ib, step, bv);
                    } else if constexpr (WType == GGML_IQ3_S) {
                        const uint32_t qh = blk[66 + ib];
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const int l = step * 2 + (q >> 1);
                            const int second = q & 1;
                            const uint32_t packed = blk[2 + ib * 8 + q + step * 4];
                            const uint32_t ix = packed | ((qh << (8 - q - step * 4)) & 256u);
                            const uint32_t grid = lut->iq3s[ix];
                            const uint32_t signs = blk[74 + ib * 4 + l];
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                int v = static_cast<int>((grid >> (8 * j)) & 255u);
                                if (signs & (1u << (second * 4 + j))) v = -v;
                                bv[q * 4 + j] = static_cast<ElemT>(v);
                            }
                        }
                    } else {
                        #pragma unroll
                        for (int e = 0; e < 16; ++e) {
                            const uint8_t q = blk[8 + ib * 16 + e];
                            const int v = lut->iq4nl[(q >> (step * 4)) & 15];
                            bv[e] = static_cast<ElemT>(v);
                        }
                    }
                    const bool finite_db = sycl::isfinite(db);
                    if (!finite_db) {
                        #pragma unroll
                        for (int e = 0; e < 16; ++e)
                            bv[e] = static_cast<ElemT>(db * static_cast<float>(bv[e]));
                    }
                    int ei = 0;
                    jm::joint_matrix_apply(sg, mb, [&](ElemT& x) { x = bv[ei++]; });
                    dpas_step(b * 256 + ib * 32 + step * 16, step == 0);
                }
                // Convergent subgroup-uniform scale accumulation: finite lanes apply db;
                // nonfinite lanes already propagated db into bv[e] and add y via scale_eff = 1.0f.
                const float scale_eff = sycl::isfinite(db) ? db : 1.0f;
                for_const<0, MT>([&](auto mt) {
                    jm::joint_matrix_apply(sg, get_tot(mt), get_c(mt),
                        [=](float& x, float& y) { x = __builtin_fmaf(scale_eff, y, x); });
                });
            }
        }

        const bool fast_store = !bias && !add_to_y && (n0 + 16 <= N) && ((N & 3) == 0) &&
                                ((reinterpret_cast<uintptr_t>(Y) & 15u) == 0u);
        auto c_ptr = c_slm.template get_multi_ptr<sycl::access::decorated::no>() +
                     static_cast<size_t>(sg_id) * SLM_PER_SG;
        float* c_base = &c_slm[0] + static_cast<size_t>(sg_id) * SLM_PER_SG;
        const float bv_col = (bias && col_valid) ? bias[n0 + lane] : 0.0f;
        for_const<0, MT>([&](auto mt_c) {
            constexpr int mt = decltype(mt_c)::value;
            const int m_base = m0 + mt * 8;
            if (fast_store && m_base + 8 <= M) {
                jm::joint_matrix_store(sg, get_tot(mt_c),
                    sycl::address_space_cast<sycl::access::address_space::global_space,
                                             sycl::access::decorated::no>(
                        Y + static_cast<size_t>(m_base) * N + n0),
                    N, jm::layout::row_major);
            } else {
                jm::joint_matrix_store(sg, get_tot(mt_c), c_ptr, 16, jm::layout::row_major);
                sycl::group_barrier(sg);
                if (col_valid) {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        if (m_base + e < M) {
                            const size_t idx = static_cast<size_t>(m_base + e) * N + (n0 + lane);
                            const float val = c_base[e * 16 + lane] + bv_col;
                            if (add_to_y) Y[idx] += val;
                            else          Y[idx]  = val;
                        }
                    }
                }
                sycl::group_barrier(sg);
            }
        });
    }
};

// Wave-8Y (B70_IQ_DENSE_FAST, default on; 0 = IQuantXmxGemmKernel above): dense IQ3_S / IQ4_XS prefill GEMM
// with the restructure of MoeGroupedIq3sXmxFastKernel. Per output element the arithmetic is unchanged: the same
// B operand bits (IQ3_S from a half SLM grid with the sign applied as a sign-bit XOR, IQ4_XS from a half copy of
// kvalues_iq4nl in SLM; the non-finite-scale pre-scale is kept), the same two DPAS per 32-value block (the first
// with a +0.0 accumulator) and the same tot = fma(scale_eff, c, tot). Both 16-value halves are decoded first and
// each 8-row block uses one scratch accumulator, so an M tile holds MT = 6 row blocks (48 rows) at 128 GRF.
// Row blocks entirely past M are skipped (they were computed and never stored).
inline bool iquant_dense_fast() {
    static const bool on = env_flag("B70_IQ_DENSE_FAST", true);
    return on;
}
inline constexpr int kIquantDenseFastMt = 6;

template <uint32_t WType, int MT, int NSG = 8>
struct IQuantXmxGemmFastKernel {
    static_assert(WType == GGML_IQ3_S || WType == GGML_IQ4_XS);
    static_assert(MT >= 1 && MT <= 6);
    static constexpr int SG = 16;
    static constexpr int M_TILE = MT * 8;
    static constexpr size_t SLM_PER_SG = 128u;
    static constexpr int TBL_WORDS = (WType == GGML_IQ3_S) ? 1024 : 8;  // u32 words of the half table

    const uint8_t* W;
    const sycl::ext::oneapi::bfloat16* P;
    float* Y;
    const float* bias;
    const iquant_detail::DeviceLut* lut;
    size_t row_bytes;
    size_t plane;
    int N, K, M;
    bool add_to_y;
    sycl::local_accessor<float, 1> c_slm;
    sycl::local_accessor<uint32_t, 1> t_slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    template <int I, int Lim, typename Fn>
    static inline void for_const(Fn&& fn) {
        if constexpr (I < Lim) {
            fn(std::integral_constant<int, I>{});
            for_const<I + 1, Lim>(fn);
        }
    }

    static inline uint32_t half_bits(float v) {
        return sycl::bit_cast<uint16_t>(static_cast<sycl::half>(v));
    }

    void operator()(sycl::nd_item<2> it) const {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        using ElemT = sycl::half;
        using MatA = jm::joint_matrix<sycl::sub_group, ElemT, jm::use::a, 8, 16, jm::layout::row_major>;
        using MatB = jm::joint_matrix<sycl::sub_group, ElemT, jm::use::b, 16, 16, jm::layout::ext_intel_packed>;
        using MatC = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;

        const int gn_i = static_cast<int>(it.get_group(0));
        const int gm_i = static_cast<int>(it.get_group(1));
        const int m0 = gm_i * M_TILE;
        if (m0 >= M) return;  // uniform across the work-group
        {
            const int lid = static_cast<int>(it.get_local_linear_id());
            if constexpr (WType == GGML_IQ3_S) {
                for (int i = lid; i < 512; i += NSG * SG) {
                    const uint32_t g = lut->iq3s[i];
                    t_slm[2 * i] = half_bits(static_cast<float>(g & 255u)) |
                                   (half_bits(static_cast<float>((g >> 8) & 255u)) << 16);
                    t_slm[2 * i + 1] = half_bits(static_cast<float>((g >> 16) & 255u)) |
                                       (half_bits(static_cast<float>(g >> 24)) << 16);
                }
            } else {
                if (lid < 8)
                    t_slm[lid] = half_bits(static_cast<float>(lut->iq4nl[2 * lid])) |
                                 (half_bits(static_cast<float>(lut->iq4nl[2 * lid + 1])) << 16);
            }
            sycl::group_barrier(it.get_group());
        }

        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int n0 = (gn_i * NSG + sg_id) * 16;
        if (n0 >= N) return;
        const int active_mt = std::min(MT, (M - m0 + 7) >> 3);  // uniform: 1..MT

        const bool col_valid = n0 + lane < N;
        const int row_n = col_valid ? (n0 + lane) : (N - 1);
        const uint8_t* wrow = W + static_cast<size_t>(row_n) * row_bytes;
        auto gp = [](const ElemT* p) {
            return sycl::address_space_cast<sycl::access::address_space::global_space,
                                            sycl::access::decorated::no>(p);
        };
        const ElemT* Pm = reinterpret_cast<const ElemT*>(P) + static_cast<size_t>(m0) * K;

        MatC tot0, tot1, tot2, tot3, tot4, tot5;
        auto get_tot = [&](auto idx) -> MatC& {
            constexpr int I = decltype(idx)::value;
            if constexpr (I == 0) return tot0;
            else if constexpr (I == 1) return tot1;
            else if constexpr (I == 2) return tot2;
            else if constexpr (I == 3) return tot3;
            else if constexpr (I == 4) return tot4;
            else return tot5;
        };
        for_const<0, MT>([&](auto mt) { jm::joint_matrix_fill(sg, get_tot(mt), 0.0f); });
        MatB mb0, mb1;

        // bw: 8 packed FP16 pairs (K order) of one 16-value half; non-finite db is folded into the values exactly as
        // the reference kernel does (static_cast<half>(db * float(v))).
        auto to_b = [&](uint32_t (&bw)[8], float db, int step) {
            ElemT bv[16];
            #pragma unroll
            for (int e = 0; e < 16; ++e)
                bv[e] = sycl::bit_cast<ElemT>(static_cast<uint16_t>(bw[e >> 1] >> (16 * (e & 1))));
            if (!sycl::isfinite(db)) {
                #pragma unroll
                for (int e = 0; e < 16; ++e) bv[e] = static_cast<ElemT>(db * static_cast<float>(bv[e]));
            }
            int ei = 0;
            auto fill_b = [&](ElemT& x) { x = bv[ei++]; };
            if (step == 0) jm::joint_matrix_apply(sg, mb0, fill_b);
            else           jm::joint_matrix_apply(sg, mb1, fill_b);
        };

        const int n_blocks = K / 256;
        for (int b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * iquant_detail::block_bytes(WType);
            const float d = (WType == GGML_IQ1_S) ? 0.0f : f16_bits_to_f32(iquant_detail::load_u16(blk));
            for (int ib = 0; ib < 8; ++ib) {
                float db;
                if constexpr (WType == GGML_IQ3_S) {
                    const uint16_t* b16 = reinterpret_cast<const uint16_t*>(blk);  // 110-byte blocks: 2-byte aligned
                    const uint32_t sc = blk[106 + ib / 2];
                    const int sn = static_cast<int>((ib & 1) ? (sc >> 4) : (sc & 15u));
                    db = d * static_cast<float>(1 + 2 * sn);
                    const uint32_t qh = blk[66 + ib];
                    const uint32_t q01 = b16[1 + ib * 4] | (static_cast<uint32_t>(b16[2 + ib * 4]) << 16);
                    const uint32_t q23 = b16[3 + ib * 4] | (static_cast<uint32_t>(b16[4 + ib * 4]) << 16);
                    const uint32_t sgn = b16[37 + ib * 2] | (static_cast<uint32_t>(b16[38 + ib * 2]) << 16);
                    #pragma unroll
                    for (int step = 0; step < 2; ++step) {
                        const uint32_t qw = step ? q23 : q01;
                        uint32_t bw[8];
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const uint32_t ix = ((qw >> (8 * q)) & 255u) | ((qh << (8 - q - step * 4)) & 256u);
                            const uint32_t nib = (sgn >> (16 * step + 4 * q)) & 15u;
                            bw[2 * q] = t_slm[2 * ix] ^ (((nib & 1u) << 15) | ((nib & 2u) << 30));
                            bw[2 * q + 1] = t_slm[2 * ix + 1] ^ (((nib & 4u) << 13) | ((nib & 8u) << 28));
                        }
                        to_b(bw, db, step);
                    }
                } else {
                    const uint16_t sh = iquant_detail::load_u16(blk + 2);
                    const uint8_t sl = blk[4 + ib / 2];
                    const int ls = ((sl >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
                    db = d * static_cast<float>(ls - 32);
                    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(blk + 8 + ib * 16);  // 4-byte aligned
                    uint32_t qv[4];
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) qv[w] = q32[w];
                    auto tbl = [&](uint32_t nib) -> uint32_t {
                        return (t_slm[nib >> 1] >> (16 * (nib & 1u))) & 0xFFFFu;
                    };
                    #pragma unroll
                    for (int step = 0; step < 2; ++step) {
                        uint32_t bw[8];
                        #pragma unroll
                        for (int p = 0; p < 8; ++p) {
                            const uint32_t w = qv[p >> 1];
                            const uint32_t b0 = (w >> (16 * (p & 1))) & 255u;
                            const uint32_t b1 = (w >> (16 * (p & 1) + 8)) & 255u;
                            bw[p] = tbl((b0 >> (step * 4)) & 15u) | (tbl((b1 >> (step * 4)) & 15u) << 16);
                        }
                        to_b(bw, db, step);
                    }
                }
                const float scale_eff = sycl::isfinite(db) ? db : 1.0f;
                const int k0 = b * 256 + ib * 32;
                for_const<0, MT>([&](auto mt) {
                    constexpr int I = decltype(mt)::value;
                    if (I < active_mt) {
                        MatA a;
                        MatC c;
                        jm::joint_matrix_load(sg, a, gp(Pm + static_cast<size_t>(I * 8) * K + k0), K);
                        jm::joint_matrix_fill(sg, c, 0.0f);
                        jm::joint_matrix_mad(sg, c, a, mb0, c);
                        jm::joint_matrix_load(sg, a, gp(Pm + static_cast<size_t>(I * 8) * K + k0 + 16), K);
                        jm::joint_matrix_mad(sg, c, a, mb1, c);
                        jm::joint_matrix_apply(sg, get_tot(mt), c,
                            [=](float& x, float& y) { x = __builtin_fmaf(scale_eff, y, x); });
                    }
                });
            }
        }

        const bool fast_store = !bias && !add_to_y && (n0 + 16 <= N) && ((N & 3) == 0) &&
                                ((reinterpret_cast<uintptr_t>(Y) & 15u) == 0u);
        auto c_ptr = c_slm.template get_multi_ptr<sycl::access::decorated::no>() +
                     static_cast<size_t>(sg_id) * SLM_PER_SG;
        float* c_base = &c_slm[0] + static_cast<size_t>(sg_id) * SLM_PER_SG;
        const float bv_col = (bias && col_valid) ? bias[n0 + lane] : 0.0f;
        for_const<0, MT>([&](auto mt_c) {
            constexpr int mt = decltype(mt_c)::value;
            if (mt < active_mt) {
                const int m_base = m0 + mt * 8;
                if (fast_store && m_base + 8 <= M) {
                    jm::joint_matrix_store(sg, get_tot(mt_c),
                        sycl::address_space_cast<sycl::access::address_space::global_space,
                                                 sycl::access::decorated::no>(
                            Y + static_cast<size_t>(m_base) * N + n0),
                        N, jm::layout::row_major);
                } else {
                    jm::joint_matrix_store(sg, get_tot(mt_c), c_ptr, 16, jm::layout::row_major);
                    sycl::group_barrier(sg);
                    if (col_valid) {
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            if (m_base + e < M) {
                                const size_t idx = static_cast<size_t>(m_base + e) * N + (n0 + lane);
                                const float val = c_base[e * 16 + lane] + bv_col;
                                if (add_to_y) Y[idx] += val;
                                else          Y[idx]  = val;
                            }
                        }
                    }
                    sycl::group_barrier(sg);
                }
            }
        });
    }
};

template <uint32_t WType, int NSG = 8>
inline bool launch_iquant_xmx_dense_fast(
    sycl::queue& q, const uint8_t* W, const float* X, float* Y,
    int N, int K, int M, const float* bias, bool add_to_y
) {
    using KType = IQuantXmxGemmFastKernel<WType, kIquantDenseFastMt, NSG>;
    constexpr int M_TILE = KType::M_TILE;
    // IQ3_S reads its blocks as u16 (110-byte blocks), IQ4_XS reads its nibbles as u32 (136-byte blocks).
    constexpr size_t kWAlign = (WType == GGML_IQ3_S) ? 2u : 4u;
    constexpr int IMAX = std::numeric_limits<int>::max();
    if (!W || !X || !Y || M <= 0 || N < 16 || K <= 0 || (K % 256) != 0 ||
        (reinterpret_cast<uintptr_t>(W) % kWAlign) != 0u || (ggml_row_bytes(WType, K) % kWAlign) != 0 ||
        !iquant_detail::aligned4(X) || !iquant_detail::aligned4(Y) ||
        (bias && !iquant_detail::aligned4(bias)) ||
        N > IMAX - NSG * 16) return false;
    const size_t Mpad_sz = ((static_cast<size_t>(M) + static_cast<size_t>(M_TILE - 1)) /
                            static_cast<size_t>(M_TILE)) * static_cast<size_t>(M_TILE);
    if (Mpad_sz > static_cast<size_t>(IMAX)) return false;
    const int Mpad = static_cast<int>(Mpad_sz);
    const size_t total_sg = Mpad_sz * static_cast<size_t>(K / 32);
    if (total_sg > static_cast<size_t>(IMAX - 15)) return false;
    const size_t plane = static_cast<size_t>(Mpad) * static_cast<size_t>(K);
    const iquant_detail::DeviceLut* lut = iquant_detail::device_lut(q);
    if (!lut) return false;

    // Two kernels (split-X producer, XMX consumer) share pooled scratch with no producer event: in-order only.
    if (!q.is_in_order()) return false;
    sycl::ext::oneapi::bfloat16* dP = nullptr;
    float* dSX = nullptr;
    xmx_scratch_pool().acquire(q, plane, 0, dP, dSX);
    launch_xmx_split_x<1>(q, X, dP, nullptr, M, Mpad, K);

    const int gm = Mpad / M_TILE;
    const size_t gn = (static_cast<size_t>(N) + static_cast<size_t>(NSG * 16 - 1)) /
                      static_cast<size_t>(NSG * 16);
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> c_slm(NSG * KType::SLM_PER_SG, h);
        sycl::local_accessor<uint32_t, 1> t_slm(KType::TBL_WORDS, h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(gn, static_cast<size_t>(gm) * NSG * KType::SG),
                              sycl::range<2>(1, NSG * KType::SG)),
            KType{W, dP, Y, bias, lut, ggml_row_bytes(WType, K), plane,
                  N, K, M, add_to_y, c_slm, t_slm}
        );
    }));
    return true;
}

template <uint32_t WType, int MT, int NSG = 8>
inline bool launch_iquant_xmx_dpas(
    sycl::queue& q, const uint8_t* W, const float* X, float* Y,
    int N, int K, int M, const float* bias, bool add_to_y
) {
    using KType = IQuantXmxGemmKernel<WType, MT, NSG>;
    constexpr int M_TILE = KType::M_TILE;
    constexpr int IMAX = std::numeric_limits<int>::max();
    // B70_IQ_DENSE_FAST: same output bits, 48-row tiles (the scratch pads M to a multiple of 48 instead of 16).
    // Falls through to the kernel above when the fast launcher declines (alignment / size checks).
    if constexpr (WType != GGML_IQ1_S) {
        if (iquant_dense_fast() &&
            launch_iquant_xmx_dense_fast<WType, NSG>(q, W, X, Y, N, K, M, bias, add_to_y)) return true;
    }
    if (!W || !X || !Y || M <= 0 || N < 16 || K <= 0 || (K % 256) != 0 ||
        !iquant_detail::aligned4(X) || !iquant_detail::aligned4(Y) ||
        (bias && !iquant_detail::aligned4(bias)) ||
        N > IMAX - NSG * 16) return false;
    const size_t Mpad_sz = ((static_cast<size_t>(M) + static_cast<size_t>(M_TILE - 1)) /
                            static_cast<size_t>(M_TILE)) * static_cast<size_t>(M_TILE);
    if (Mpad_sz > static_cast<size_t>(IMAX)) return false;
    const int Mpad = static_cast<int>(Mpad_sz);
    const size_t total_sg = Mpad_sz * static_cast<size_t>(K / 32);
    if (total_sg > static_cast<size_t>(IMAX - 15)) return false;
    const size_t plane = static_cast<size_t>(Mpad) * static_cast<size_t>(K);
    const iquant_detail::DeviceLut* lut = iquant_detail::device_lut(q);
    if (!lut) return false;

    // Two kernels (split-X producer, XMX consumer) share pooled scratch with no producer event: in-order only.
    if (!q.is_in_order()) return false;
    sycl::ext::oneapi::bfloat16* dP = nullptr;
    float* dSX = nullptr;
    xmx_scratch_pool().acquire(q, plane, 0, dP, dSX);
    launch_xmx_split_x<1>(q, X, dP, nullptr, M, Mpad, K);

    const int gm = Mpad / M_TILE;
    const size_t gn = (static_cast<size_t>(N) + static_cast<size_t>(NSG * 16 - 1)) /
                      static_cast<size_t>(NSG * 16);
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> c_slm(NSG * KType::SLM_PER_SG, h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(gn, static_cast<size_t>(gm) * NSG * KType::SG),
                              sycl::range<2>(1, NSG * KType::SG)),
            KType{W, dP, Y, bias, lut, ggml_row_bytes(WType, K), plane,
                  N, K, M, add_to_y, c_slm}
        );
    }));
    return true;
}

inline bool try_launch_iquant_xmx_gemm(
    sycl::queue& q, uint32_t wtype, const uint8_t* W, const float* X, float* Y,
    int N, int K, int M, const float* bias, bool add_to_y
) {
    if (wtype != GGML_IQ1_S && wtype != GGML_IQ3_S && wtype != GGML_IQ4_XS) return false;
    static const bool use_xmx = env_flag("B70_XMX_PREFILL", true);
    if (!use_xmx || ::b70::dispatch_m(M) < 64) return false;
    if (wtype == GGML_IQ1_S)
        return launch_iquant_xmx_dpas<GGML_IQ1_S, 2, 8>(q, W, X, Y, N, K, M, bias, add_to_y);
    if (wtype == GGML_IQ3_S)
        return launch_iquant_xmx_dpas<GGML_IQ3_S, 2, 8>(q, W, X, Y, N, K, M, bias, add_to_y);
    return launch_iquant_xmx_dpas<GGML_IQ4_XS, 2, 8>(q, W, X, Y, N, K, M, bias, add_to_y);
}

// Native Xe2 ESIMD xmx::dpas + hardware 2D LSC transpose Q8_0_P FP16 GEMM (grf_size<128>, 0 B spill!)
// 0-ULP bit-exact to XmxExactGemmKernel<GGML_Q8_0_P, MT, NSG, USE_KSPLIT, true> and 1.26x-1.64x faster
// across gdn_qkv_gate (76.9 TFLOP/s), gdn_out (78.5 TFLOP/s), qsa_qkv, hc_down_inject, hc_up, shexp_gu!
template <int MT, int WG_N, bool USE_KSPLIT>
struct EsimdXmxQ8PFp16Kernel {
    static constexpr int M_TILE = MT * 8;
    const uint8_t* W;
    const sycl::half* P;
    float* Y;
    const float* bias;
    int N, K, M, k_splits;
    bool add_to_y;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace es  = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        using hf = sycl::half;

        const int g0   = static_cast<int>(it.get_group(0));
        const int gn_i = USE_KSPLIT ? (g0 / k_splits) : g0;
        const int ks   = USE_KSPLIT ? (g0 % k_splits) : 0;
        const int gm_i = static_cast<int>(it.get_group(1));
        const int ln   = static_cast<int>(it.get_local_id(0));
        const int n0   = (gn_i * WG_N + ln) * 16;
        const int m0   = gm_i * M_TILE;
        if (n0 >= N || m0 >= M) return;

        const int n_blocks = K / 32;
        const int b_chunk  = USE_KSPLIT ? (n_blocks / k_splits) : n_blocks;
        const int b_begin  = USE_KSPLIT ? (ks * b_chunk) : 0;
        const int b_end    = USE_KSPLIT ? (b_begin + b_chunk) : n_blocks;
        float* Y_out = USE_KSPLIT
            ? (Y + static_cast<size_t>(ks) * static_cast<size_t>(M) * static_cast<size_t>(N))
            : Y;

        const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W);
        const uint32_t* D32 = reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(N) * static_cast<size_t>(K));
        const unsigned w_surf_w = static_cast<unsigned>(K) - 1u;
        const unsigned w_surf_h = static_cast<unsigned>(N) - 1u;
        const unsigned d_surf_w = static_cast<unsigned>(n_blocks * 2) - 1u;
        const unsigned p_surf_w = static_cast<unsigned>(K * 2) - 1u;
        const unsigned p_surf_h = static_cast<unsigned>(M) - 1u;

        es::simd<float, 128> acc[MT];
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi) acc[mi] = 0.0f;

        auto unpack_and_dpas = [&](es::simd<uint32_t, 64> w4, const es::simd<hf, 16>& dh, int k_off) SYCL_ESIMD_FUNCTION {
            es::simd<hf, 256> b_vnni;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const es::simd<uint32_t, 16> u = w4.template select<16, 1>(w * 16);
                const es::simd<int8_t, 16> c0 = (u & 0xFFu);
                const es::simd<int8_t, 16> c1 = ((u >> 8) & 0xFFu);
                const es::simd<int8_t, 16> c2 = ((u >> 16) & 0xFFu);
                const es::simd<int8_t, 16> c3 = (u >> 24);
                b_vnni.template select<16, 2>(w * 64 +  0) = es::simd<hf, 16>(c0) * dh;
                b_vnni.template select<16, 2>(w * 64 +  1) = es::simd<hf, 16>(c1) * dh;
                b_vnni.template select<16, 2>(w * 64 + 32) = es::simd<hf, 16>(c2) * dh;
                b_vnni.template select<16, 2>(w * 64 + 33) = es::simd<hf, 16>(c3) * dh;
            }
            es::simd<hf, 128> a_tiles[MT];
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                a_tiles[mi] = esx::lsc_load_2d<hf, 16, 8, 1, false, false>(
                    P, p_surf_w, p_surf_h, p_surf_w, k_off, m0 + mi * 8);
            }
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                acc[mi] = xmx::dpas<8, 8, float>(acc[mi], b_vnni, a_tiles[mi]);
            }
        };

        for (int b0 = b_begin; b0 < b_end; b0 += 8) {
            es::simd<uint32_t, 64> d_tr = esx::lsc_load_2d<uint32_t, 4, 16, 1, true, false>(
                D32, d_surf_w, w_surf_h, d_surf_w, b0 >> 1, n0);
            for (int bj = 0; bj < 8; ++bj) {
                const int b = b0 + bj;
                es::simd<uint32_t, 128> w_tr = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                    W32, w_surf_w, w_surf_h, w_surf_w, b * 8, n0);
                const es::simd<uint32_t, 16> dp = d_tr.template select<16, 1>((bj >> 1) * 16);
                es::simd<uint16_t, 16> d16 = ((bj & 1) == 0) ? (dp & 0xFFFFu) : (dp >> 16);
                const es::simd<hf, 16> dh = d16.template bit_cast_view<hf>();
                unpack_and_dpas(w_tr.template select<64, 1>(0),  dh, b * 32 +  0);
                unpack_and_dpas(w_tr.template select<64, 1>(64), dh, b * 32 + 16);
            }
        }

        const bool fast_2d = !bias && !add_to_y && ((N & 15) == 0) &&
                             ((reinterpret_cast<uintptr_t>(Y_out) & 63u) == 0u) &&
                             (n0 + 16 <= N) && (m0 + M_TILE <= M);
        if (fast_2d) {
            const unsigned y_surf_w = static_cast<unsigned>(N * 4) - 1u;
            const unsigned y_surf_h = static_cast<unsigned>(M) - 1u;
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                esx::lsc_store_2d<float, 16, 8>(
                    Y_out, y_surf_w, y_surf_h, y_surf_w, n0, m0 + mi * 8, acc[mi]);
            }
        } else {
            const int n_rem = (N - n0 < 16) ? (N - n0) : 16;
            es::simd<float, 16> bv = 0.0f;
            if (bias) {
                if (n_rem == 16) bv = es::block_load<float, 16>(bias + n0);
                else { for (int c = 0; c < n_rem; ++c) bv[c] = bias[n0 + c]; }
            }
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int mr = m0 + mi * 8 + r;
                    if (mr < M) {
                        float* yrow = Y_out + static_cast<size_t>(mr) * static_cast<size_t>(N) + n0;
                        es::simd<float, 16> rv = acc[mi].template select<16, 1>(r * 16);
                        if (bias) rv += bv;
                        if (n_rem == 16) {
                            if (add_to_y) rv += es::block_load<float, 16>(yrow);
                            es::block_store<float, 16>(yrow, rv);
                        } else {
                            for (int c = 0; c < n_rem; ++c) {
                                if (add_to_y) yrow[c] += float(rv[c]);
                                else          yrow[c]  = float(rv[c]);
                            }
                        }
                    }
                }
            }
        }
    }
};

template <uint32_t WType, int MT, int NSG, bool USE_KSPLIT, bool FORCE_FP16>
inline bool try_launch_esimd_xmx_q8p_fp16(
    sycl::queue& q,
    const uint8_t* W, const sycl::ext::oneapi::bfloat16* dP, float* Y,
    const float* bias, int N, int K, int M, int Mpad, bool add_to_y, int k_splits
) {
    if constexpr (WType == GGML_Q8_0_P && FORCE_FP16) {
        static const bool use_esimd_xmx = env_flag("B70_ESIMD_XMX", true);
        if (!use_esimd_xmx) return false;
        const int k_req = USE_KSPLIT ? (k_splits * 256) : 256;
        if (N < 16 || K < k_req || (K % k_req) != 0) return false;
        const uintptr_t wa = reinterpret_cast<uintptr_t>(W);
        const uintptr_t da = reinterpret_cast<uintptr_t>(W + static_cast<size_t>(N) * static_cast<size_t>(K));
        const uintptr_t pa = reinterpret_cast<uintptr_t>(dP);
        if ((wa & 63u) != 0u || (da & 63u) != 0u || (pa & 63u) != 0u) return false;

        constexpr int M_TILE = MT * 8;
        const int gm = Mpad / M_TILE;
        const int gn = (N + NSG * 16 - 1) / (NSG * 16);
        const size_t g0_groups = USE_KSPLIT ? (static_cast<size_t>(gn) * static_cast<size_t>(k_splits))
                                            : static_cast<size_t>(gn);
        prof_emit(q.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(g0_groups * static_cast<size_t>(NSG), static_cast<size_t>(gm)),
                              sycl::range<2>(static_cast<size_t>(NSG), 1u)),
            EsimdXmxQ8PFp16Kernel<MT, NSG, USE_KSPLIT>{
                W, reinterpret_cast<const sycl::half*>(dP), Y, bias, N, K, M, k_splits, add_to_y
            }
        ));
        return true;
    } else {
        (void)q; (void)W; (void)dP; (void)Y; (void)bias;
        (void)N; (void)K; (void)M; (void)Mpad; (void)add_to_y; (void)k_splits;
        return false;
    }
}

// Native Xe2 ESIMD xmx::dpas + hardware 2D LSC transpose Lossless 2-Part BF16 GEMM (grf_size<128>, 0 B spill!)
// 0-ULP bit-exact to XmxExactGemmKernel<GGML_BF16, MT, NSG, USE_KSPLIT, false>!
// Native BF16 weights [N, K] viewed as uint32_t [N, K/2] are ALREADY in VNNI-pair order, so ONE hardware
// lsc_load_2d<uint32_t, 8, 16, 1, /*transpose=*/true, false> loads+packs the full 16x16 B-tile with ZERO ALU!
template <int MT, int WG_N, bool USE_KSPLIT>
struct EsimdXmxBf16Kernel {
    static constexpr int M_TILE = MT * 8;
    const uint16_t* W;
    const sycl::ext::oneapi::bfloat16* P;
    float* Y;
    const float* bias;
    size_t plane;
    int N, K, M, k_splits;
    bool add_to_y;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace es  = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        using bf = sycl::ext::oneapi::bfloat16;

        const int g0   = static_cast<int>(it.get_group(0));
        const int gn_i = USE_KSPLIT ? (g0 / k_splits) : g0;
        const int ks   = USE_KSPLIT ? (g0 % k_splits) : 0;
        const int gm_i = static_cast<int>(it.get_group(1));
        const int ln   = static_cast<int>(it.get_local_id(0));
        const int n0   = (gn_i * WG_N + ln) * 16;
        const int m0   = gm_i * M_TILE;
        if (n0 >= N || m0 >= M) return;

        const int k_chunk = USE_KSPLIT ? (K / k_splits) : K;
        const int k_begin = USE_KSPLIT ? (ks * k_chunk) : 0;
        const int k_end   = USE_KSPLIT ? (k_begin + k_chunk) : K;
        float* Y_out = USE_KSPLIT
            ? (Y + static_cast<size_t>(ks) * static_cast<size_t>(M) * static_cast<size_t>(N))
            : Y;

        const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W);
        const bf* P0 = P;
        const bf* P1 = P + plane;
        const unsigned w_surf_w = static_cast<unsigned>(K * 2) - 1u;
        const unsigned w_surf_h = static_cast<unsigned>(N) - 1u;
        const unsigned p_surf_w = static_cast<unsigned>(K * 2) - 1u;
        const unsigned p_surf_h = static_cast<unsigned>(M) - 1u;

        es::simd<float, 128> acc[MT];
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi) acc[mi] = 0.0f;

        for (int k_off = k_begin; k_off < k_end; k_off += 16) {
            es::simd<uint32_t, 128> b_u32 = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                W32, w_surf_w, w_surf_h, w_surf_w, k_off >> 1, n0);
            const es::simd<bf, 256> b_vnni = b_u32.template bit_cast_view<bf>();

            es::simd<bf, 128> a_tiles[MT];
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                a_tiles[mi] = esx::lsc_load_2d<bf, 16, 8, 1, false, false>(
                    P0, p_surf_w, p_surf_h, p_surf_w, k_off, m0 + mi * 8);
            }
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                acc[mi] = xmx::dpas<8, 8, float>(acc[mi], b_vnni, a_tiles[mi]);
            }
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                a_tiles[mi] = esx::lsc_load_2d<bf, 16, 8, 1, false, false>(
                    P1, p_surf_w, p_surf_h, p_surf_w, k_off, m0 + mi * 8);
            }
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                acc[mi] = xmx::dpas<8, 8, float>(acc[mi], b_vnni, a_tiles[mi]);
            }
        }

        const bool fast_2d = !bias && !add_to_y && ((N & 15) == 0) &&
                             ((reinterpret_cast<uintptr_t>(Y_out) & 63u) == 0u) &&
                             (n0 + 16 <= N) && (m0 + M_TILE <= M);
        if (fast_2d) {
            const unsigned y_surf_w = static_cast<unsigned>(N * 4) - 1u;
            const unsigned y_surf_h = static_cast<unsigned>(M) - 1u;
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                esx::lsc_store_2d<float, 16, 8>(
                    Y_out, y_surf_w, y_surf_h, y_surf_w, n0, m0 + mi * 8, acc[mi]);
            }
        } else {
            const int n_rem = (N - n0 < 16) ? (N - n0) : 16;
            const bool aligned16 = ((N & 3) == 0) && ((reinterpret_cast<uintptr_t>(Y_out) & 15u) == 0u);
            es::simd<float, 16> bv = 0.0f;
            if (bias) {
                if (n_rem == 16) bv = es::block_load<float, 16>(bias + n0);
                else { for (int c = 0; c < n_rem; ++c) bv[c] = bias[n0 + c]; }
            }
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int mr = m0 + mi * 8 + r;
                    if (mr < M) {
                        float* yrow = Y_out + static_cast<size_t>(mr) * static_cast<size_t>(N) + n0;
                        es::simd<float, 16> rv = acc[mi].template select<16, 1>(r * 16);
                        if (bias) rv += bv;
                        if (n_rem == 16 && aligned16) {
                            if (add_to_y) rv += es::block_load<float, 16>(yrow);
                            es::block_store<float, 16>(yrow, rv);
                        } else if (n_rem == 4 && aligned16) {
                            es::simd<float, 4> r4 = rv.template select<4, 1>(0);
                            if (add_to_y) r4 += es::block_load<float, 4>(yrow);
                            es::block_store<float, 4>(yrow, r4);
                        } else {
                            for (int c = 0; c < n_rem; ++c) {
                                if (add_to_y) yrow[c] += float(rv[c]);
                                else          yrow[c]  = float(rv[c]);
                            }
                        }
                    }
                }
            }
        }
    }
};

// 2x-N (32 N-cols/thread) + 2D Workgroup (WG_N x WG_M) + ks-outer L2-resident Xe2 ESIMD XMX Lossless 2-Part BF16 GEMM
// Hits 71.3 TFLOP/s (142.6 TF/s effective DPAS) on gdn_qkv_gate & 37.3 TF/s on hc_down_inject, grf_size<128>, 0 B spill!
// 0-BIT IDENTICAL K-accumulation order to EsimdXmxBf16Kernel and XmxExactGemmKernel<GGML_BF16>!
template <int MT, int WG_N, int WG_M, bool USE_KSPLIT>
struct EsimdXmxBf16N2Kernel {
    static constexpr int M_TILE = MT * 8;
    const uint16_t* W;
    const sycl::ext::oneapi::bfloat16* P;
    float* Y;
    const float* bias;
    size_t plane;
    int N, K, M, k_splits, gm_tiles;
    bool add_to_y;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace es  = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        using bf = sycl::ext::oneapi::bfloat16;

        const int gn_i = static_cast<int>(it.get_group(0));
        const int g1   = static_cast<int>(it.get_group(1));
        const int ks   = USE_KSPLIT ? (g1 / gm_tiles) : 0;
        const int gm_i = USE_KSPLIT ? (g1 % gm_tiles) : g1;
        const int ln   = static_cast<int>(it.get_local_id(0));
        const int lm   = static_cast<int>(it.get_local_id(1));
        const int n0   = (gn_i * WG_N + ln) * 32;
        const int m0   = (gm_i * WG_M + lm) * M_TILE;
        if (n0 >= N || m0 >= M) return;

        const int k_chunk = USE_KSPLIT ? (K / k_splits) : K;
        const int k_begin = USE_KSPLIT ? (ks * k_chunk) : 0;
        const int k_end   = USE_KSPLIT ? (k_begin + k_chunk) : K;
        float* Y_out = USE_KSPLIT
            ? (Y + static_cast<size_t>(ks) * static_cast<size_t>(M) * static_cast<size_t>(N))
            : Y;

        const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W);
        const bf* P0 = P;
        const bf* P1 = P + plane;
        const unsigned w_surf_w = static_cast<unsigned>(K * 2) - 1u;
        const unsigned w_surf_h = static_cast<unsigned>(N) - 1u;
        const unsigned p_surf_w = static_cast<unsigned>(K * 2) - 1u;
        const unsigned p_surf_h = static_cast<unsigned>(M) - 1u;

        es::simd<float, 128> acc0[MT], acc1[MT];
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            acc0[mi] = 0.0f;
            acc1[mi] = 0.0f;
        }

        for (int k_off = k_begin; k_off < k_end; k_off += 16) {
            es::simd<uint32_t, 128> b0_u32 = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                W32, w_surf_w, w_surf_h, w_surf_w, k_off >> 1, n0);
            es::simd<uint32_t, 128> b1_u32 = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                W32, w_surf_w, w_surf_h, w_surf_w, k_off >> 1, n0 + 16);
            const es::simd<bf, 256> b0_vnni = b0_u32.template bit_cast_view<bf>();
            const es::simd<bf, 256> b1_vnni = b1_u32.template bit_cast_view<bf>();

            es::simd<bf, 128> a_tiles[MT];
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                a_tiles[mi] = esx::lsc_load_2d<bf, 16, 8, 1, false, false>(
                    P0, p_surf_w, p_surf_h, p_surf_w, k_off, m0 + mi * 8);
            }
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                acc0[mi] = xmx::dpas<8, 8, float>(acc0[mi], b0_vnni, a_tiles[mi]);
                acc1[mi] = xmx::dpas<8, 8, float>(acc1[mi], b1_vnni, a_tiles[mi]);
            }
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                a_tiles[mi] = esx::lsc_load_2d<bf, 16, 8, 1, false, false>(
                    P1, p_surf_w, p_surf_h, p_surf_w, k_off, m0 + mi * 8);
            }
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                acc0[mi] = xmx::dpas<8, 8, float>(acc0[mi], b0_vnni, a_tiles[mi]);
                acc1[mi] = xmx::dpas<8, 8, float>(acc1[mi], b1_vnni, a_tiles[mi]);
            }
        }

        const bool fast_2d = !bias && !add_to_y && ((N & 15) == 0) &&
                             ((reinterpret_cast<uintptr_t>(Y_out) & 63u) == 0u) &&
                             (n0 + 32 <= N) && (m0 + M_TILE <= M);
        if (fast_2d) {
            const unsigned y_surf_w = static_cast<unsigned>(N * 4) - 1u;
            const unsigned y_surf_h = static_cast<unsigned>(M) - 1u;
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                esx::lsc_store_2d<float, 16, 8>(
                    Y_out, y_surf_w, y_surf_h, y_surf_w, n0,      m0 + mi * 8, acc0[mi]);
                esx::lsc_store_2d<float, 16, 8>(
                    Y_out, y_surf_w, y_surf_h, y_surf_w, n0 + 16, m0 + mi * 8, acc1[mi]);
            }
        } else {
            auto store16 = [&](int nn, es::simd<float, 128>* ac) SYCL_ESIMD_FUNCTION {
                if (nn >= N) return;
                const int n_rem = (N - nn < 16) ? (N - nn) : 16;
                const bool aligned16 = ((N & 3) == 0) && ((reinterpret_cast<uintptr_t>(Y_out) & 15u) == 0u);
                es::simd<float, 16> bv = 0.0f;
                if (bias) {
                    if (n_rem == 16) bv = es::block_load<float, 16>(bias + nn);
                    else { for (int c = 0; c < n_rem; ++c) bv[c] = bias[nn + c]; }
                }
                #pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int mr = m0 + mi * 8 + r;
                        if (mr < M) {
                            float* yrow = Y_out + static_cast<size_t>(mr) * static_cast<size_t>(N) + nn;
                            es::simd<float, 16> rv = ac[mi].template select<16, 1>(r * 16);
                            if (bias) rv += bv;
                            if (n_rem == 16 && aligned16) {
                                if (add_to_y) rv += es::block_load<float, 16>(yrow);
                                es::block_store<float, 16>(yrow, rv);
                            } else if (n_rem == 4 && aligned16) {
                                es::simd<float, 4> r4 = rv.template select<4, 1>(0);
                                if (add_to_y) r4 += es::block_load<float, 4>(yrow);
                                es::block_store<float, 4>(yrow, r4);
                            } else {
                                for (int c = 0; c < n_rem; ++c) {
                                    if (add_to_y) yrow[c] += float(rv[c]);
                                    else          yrow[c]  = float(rv[c]);
                                }
                            }
                        }
                    }
                }
            };
            store16(n0, acc0);
            store16(n0 + 16, acc1);
        }
    }
};

template <uint32_t WType, int MT, int NSG, bool USE_KSPLIT>
inline bool try_launch_esimd_xmx_bf16(
    sycl::queue& q,
    const uint8_t* W, const sycl::ext::oneapi::bfloat16* dP, float* Y,
    const float* bias, size_t plane, int N, int K, int M, int Mpad, bool add_to_y, int k_splits
) {
    if constexpr (WType == GGML_BF16) {
        static const bool use_esimd_xmx = env_flag("B70_ESIMD_XMX", true);
        if (!use_esimd_xmx) return false;
        const int k_req = USE_KSPLIT ? (k_splits * 32) : 32;
        if (N < 16 || K < k_req || (K % k_req) != 0) return false;
        const uintptr_t wa = reinterpret_cast<uintptr_t>(W);
        const uintptr_t pa = reinterpret_cast<uintptr_t>(dP);
        if ((wa & 63u) != 0u || (pa & 63u) != 0u) return false;
        if (((plane * 2u) & 63u) != 0u) return false;

        constexpr int M_TILE = MT * 8;
        const int gm = Mpad / M_TILE;
        if (N >= 64 && gm >= 2) {
            constexpr int WG_N2 = (NSG >= 8) ? 4 : 2;
            constexpr int WG_M2 = 2;
            const int gm_tiles = (gm + WG_M2 - 1) / WG_M2;
            const int gn2 = (N + WG_N2 * 32 - 1) / (WG_N2 * 32);
            const size_t g1_groups = USE_KSPLIT
                ? (static_cast<size_t>(k_splits) * static_cast<size_t>(gm_tiles))
                : static_cast<size_t>(gm_tiles);
            prof_emit(q.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(gn2) * WG_N2, g1_groups * WG_M2),
                                  sycl::range<2>(WG_N2, WG_M2)),
                EsimdXmxBf16N2Kernel<MT, WG_N2, WG_M2, USE_KSPLIT>{
                    reinterpret_cast<const uint16_t*>(W), dP, Y, bias, plane, N, K, M, k_splits, gm_tiles, add_to_y
                }
            ));
            return true;
        }
        const int gn = (N + NSG * 16 - 1) / (NSG * 16);
        const size_t g0_groups = USE_KSPLIT ? (static_cast<size_t>(gn) * static_cast<size_t>(k_splits))
                                            : static_cast<size_t>(gn);
        prof_emit(q.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(g0_groups * static_cast<size_t>(NSG), static_cast<size_t>(gm)),
                              sycl::range<2>(static_cast<size_t>(NSG), 1u)),
            EsimdXmxBf16Kernel<MT, NSG, USE_KSPLIT>{
                reinterpret_cast<const uint16_t*>(W), dP, Y, bias, plane, N, K, M, k_splits, add_to_y
            }
        ));
        return true;
    } else {
        (void)q; (void)W; (void)dP; (void)Y; (void)bias; (void)plane;
        (void)N; (void)K; (void)M; (void)Mpad; (void)add_to_y; (void)k_splits;
        return false;
    }
}

// Fused Xe2 ESIMD XMX HC-Up (Q8_0_P, K=256) + Sigmoid + Xn*Gate + Mean/4 + optional cur_p16 (grf_size<128>, 0 B spill!)
// Eliminates 100% of d_hc_gate [M, 4*E] write+read DRAM traffic (1.34 GB on P256!) and 80 kernel launches!
template <int MT, int WG_N>
struct EsimdXmxHcUpPreMeanKernel {
    static constexpr int M_TILE = MT * 8;
    const uint8_t* W;
    const sycl::half* P_lo;
    const float* Xn;
    float* CurOut;
    sycl::half* CurP16;
    int E, K, M;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace es  = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        using hf = sycl::half;

        const int gn_i = static_cast<int>(it.get_group(0));
        const int gm_i = static_cast<int>(it.get_group(1));
        const int ln   = static_cast<int>(it.get_local_id(0));
        const int e0   = (gn_i * WG_N + ln) * 16;
        const int m0   = gm_i * M_TILE;
        if (e0 >= E || m0 >= M) return;

        const int N = 4 * E;
        const int n_blocks = K / 32;
        const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W);
        const uint32_t* D32 = reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(N) * static_cast<size_t>(K));
        const unsigned w_surf_w  = static_cast<unsigned>(K) - 1u;
        const unsigned w_surf_h  = static_cast<unsigned>(N) - 1u;
        const unsigned d_surf_w  = static_cast<unsigned>(n_blocks * 2) - 1u;
        const unsigned p_surf_w  = static_cast<unsigned>(K * 2) - 1u;
        const unsigned p_surf_h  = static_cast<unsigned>(M) - 1u;
        const unsigned xn_surf_w = static_cast<unsigned>(N * 4) - 1u;
        const unsigned xn_surf_h = static_cast<unsigned>(M) - 1u;

        es::simd<float, 128> sum_acc[MT];
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi) sum_acc[mi] = 0.0f;

        for (int s = 0; s < 4; ++s) {
            const int n0 = s * E + e0;
            es::simd<float, 128> g_acc[MT];
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) g_acc[mi] = 0.0f;

            for (int b0 = 0; b0 < n_blocks; b0 += 8) {
                es::simd<uint32_t, 64> d_tr = esx::lsc_load_2d<uint32_t, 4, 16, 1, true, false>(
                    D32, d_surf_w, w_surf_h, d_surf_w, b0 >> 1, n0);
                for (int bj = 0; bj < 8; ++bj) {
                    const int b = b0 + bj;
                    es::simd<uint32_t, 128> w_tr = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                        W32, w_surf_w, w_surf_h, w_surf_w, b * 8, n0);
                    const es::simd<uint32_t, 16> dp = d_tr.template select<16, 1>((bj >> 1) * 16);
                    es::simd<uint16_t, 16> d16 = ((bj & 1) == 0) ? (dp & 0xFFFFu) : (dp >> 16);
                    const es::simd<hf, 16> dh = d16.template bit_cast_view<hf>();

                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        es::simd<uint32_t, 64> w4 = w_tr.template select<64, 1>(h * 64);
                        es::simd<hf, 256> b_vnni;
                        #pragma unroll
                        for (int w = 0; w < 4; ++w) {
                            const es::simd<uint32_t, 16> u = w4.template select<16, 1>(w * 16);
                            b_vnni.template select<16, 2>(w * 64 +  0) = es::simd<hf, 16>(es::simd<int8_t, 16>(u & 0xFFu)) * dh;
                            b_vnni.template select<16, 2>(w * 64 +  1) = es::simd<hf, 16>(es::simd<int8_t, 16>((u >> 8) & 0xFFu)) * dh;
                            b_vnni.template select<16, 2>(w * 64 + 32) = es::simd<hf, 16>(es::simd<int8_t, 16>((u >> 16) & 0xFFu)) * dh;
                            b_vnni.template select<16, 2>(w * 64 + 33) = es::simd<hf, 16>(es::simd<int8_t, 16>(u >> 24)) * dh;
                        }
                        const int k_off = b * 32 + h * 16;
                        es::simd<hf, 128> a_tiles[MT];
                        #pragma unroll
                        for (int mi = 0; mi < MT; ++mi) {
                            a_tiles[mi] = esx::lsc_load_2d<hf, 16, 8, 1, false, false>(
                                P_lo, p_surf_w, p_surf_h, p_surf_w, k_off, m0 + mi * 8);
                        }
                        #pragma unroll
                        for (int mi = 0; mi < MT; ++mi) {
                            g_acc[mi] = xmx::dpas<8, 8, float>(g_acc[mi], b_vnni, a_tiles[mi]);
                        }
                    }
                }
            }
            auto exact_sigmoid64 = [](es::simd<float, 64> x) SYCL_ESIMD_FUNCTION -> es::simd<float, 64> {
                es::simd<float, 64> nx = es::min<float>(es::max<float>(-x, -88.0f), 88.0f);
                es::simd<float, 64> kf = es::rnde<float>(nx * 1.4426950408889634f);
                es::simd<int32_t, 64> ki(kf);
                es::simd<float, 64> r = (nx - kf * 0.693145751953125f) - kf * 1.4286068203094172e-6f;
                es::simd<float, 64> p = 1.0f + r * (1.0f + r * (0.5f + r * (0.1666666716337204f
                    + r * (0.0416666679084301f + r * (0.008333333767950535f
                    + r * (0.0013888889225199819f + r * 0.00019841270113829523f))))));
                es::simd<uint32_t, 64> sc = es::simd<uint32_t, 64>((ki + 127) << 23);
                es::simd<float, 64> ex = p * sc.bit_cast_view<float>();
                ex.merge(0.0f, -x < -88.0f);
                es::simd<float, 64> one = 1.0f;
                es::simd<float, 64> denom = one + ex;
                es::simd<float, 64> y = es::inv(denom);
                y = y + y * (one - denom * y);
                y.merge(0.0f, -x > 88.0f);
                return y;
            };
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                es::simd<float, 128> xnv = esx::lsc_load_2d<float, 16, 8, 1, false, false>(
                    Xn, xn_surf_w, xn_surf_h, xn_surf_w, n0, m0 + mi * 8);
                es::simd<float, 128> sig;
                sig.template select<64, 1>(0)  = exact_sigmoid64(g_acc[mi].template select<64, 1>(0));
                sig.template select<64, 1>(64) = exact_sigmoid64(g_acc[mi].template select<64, 1>(64));
                sum_acc[mi] += xnv * sig;
            }
        }

        const unsigned y_surf_w  = static_cast<unsigned>(E * 4) - 1u;
        const unsigned y_surf_h  = static_cast<unsigned>(M) - 1u;
        const unsigned hp_surf_w = static_cast<unsigned>(E * 2) - 1u;
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            es::simd<float, 128> cv = sum_acc[mi] * 0.25f;
            if (m0 + mi * 8 + 8 <= M) {
                esx::lsc_store_2d<float, 16, 8>(CurOut, y_surf_w, y_surf_h, y_surf_w, e0, m0 + mi * 8, cv);
                if (CurP16) {
                    es::simd<float, 128> cl = es::min<float>(es::max<float>(cv, -65504.0f), 65504.0f);
                    es::simd<hf, 128> hv(cl);
                    esx::lsc_store_2d<hf, 16, 8>(CurP16, hp_surf_w, y_surf_h, hp_surf_w, e0, m0 + mi * 8, hv);
                }
            } else {
                for (int r = 0; r < 8; ++r) {
                    const int mr = m0 + mi * 8 + r;
                    if (mr < M) {
                        es::simd<float, 16> rv = cv.template select<16, 1>(r * 16);
                        es::block_store<float, 16>(CurOut + static_cast<size_t>(mr) * E + e0, rv);
                        if (CurP16) {
                            es::simd<hf, 16> hr(es::min<float>(es::max<float>(rv, -65504.0f), 65504.0f));
                            es::block_store<hf, 16>(CurP16 + static_cast<size_t>(mr) * E + e0, hr);
                        }
                    }
                }
            }
        }
    }
};

inline bool try_launch_esimd_xmx_hc_up_pre_mean(
    sycl::queue& q,
    uint32_t wtype, const uint8_t* W, const float* Xn,
    float* CurOut, int E, int hc_lr, int M,
    bool emit_cur_fp16, bool* cur_p16_out
) {
    if (cur_p16_out) *cur_p16_out = false;
    // Wave-8E: B70_ESIMD_HC_UP is a runtime toggle (env default off; --mode balanced|speed or
    // `O esimd_hc_up 1` switch it on). B70_ESIMD_XMX=0 still disables it for the whole process.
    static const bool esimd_xmx_on = env_flag("B70_ESIMD_XMX", true);
    const bool use_esimd_xmx = esimd_xmx_on && ::b70::esimd_hc_up_enabled();
    if (!use_esimd_xmx || wtype != GGML_Q8_0_P || M < 33 || (E % 16) != 0 || (hc_lr % 256) != 0 || hc_lr < 256) {
        return false;
    }
    const size_t N = static_cast<size_t>(4) * static_cast<size_t>(E);
    const uintptr_t wa = reinterpret_cast<uintptr_t>(W);
    const uintptr_t da = reinterpret_cast<uintptr_t>(W + N * static_cast<size_t>(hc_lr));
    const uintptr_t xa = reinterpret_cast<uintptr_t>(Xn);
    const uintptr_t ca = reinterpret_cast<uintptr_t>(CurOut);
    if ((wa & 63u) != 0u || (da & 63u) != 0u || (xa & 63u) != 0u || (ca & 63u) != 0u) return false;

    const int mpad32 = ((M + 31) / 32) * 32;
    const size_t lo_plane  = static_cast<size_t>(mpad32) * static_cast<size_t>(hc_lr);
    const size_t cur_plane = static_cast<size_t>(mpad32) * static_cast<size_t>(E);
    // P_lo is ALREADY in dP[0 .. lo_plane-1] from hc_down_inject (emit_up_p1)!
    // Place optional CurP16 at dP if !emit_cur_fp16? No — CurP16 must NOT alias P_lo during kernel execution!
    // Acquire dP (which already holds P_lo at offset 0) and check if CurP16 can be written into dKS (Wait: subsequent
    // reuse_p expects dP at offset 0!). So if emit_cur_fp16, we write CurP16 to a separate scratch region?
    // Wait: subsequent launch_gemm_normed_xmx(..., reuse_p=true) reads dP at offset 0!
    // Writing CurP16 to dKS (offset 0) or copying? NO! Look at size: lo_plane is ONLY M*256*2B = 128 KB!
    // We can put P_lo in dP, and ONLY emit CurP16 if we have a safe non-aliasing pointer OR copy? Wait:
    // If CurOut and Xn don't alias dP, let's check: in run_hc_mix_rank, dP is ONLY used for P_lo (size Mpad32 * 256),
    // while rk.d_hc_gate (size M * 8192 floats = 32 MB!) is completely free — wait, reuse_p reads xmx_scratch_pool().dP!
    // If we pass CurP16 = nullptr when !emit_cur_fp16, and when emit_cur_fp16 we can still skip CurP16 OR write to dP
    // ONLY if we copy P_lo (128 KB, 0.2 us!) to dP + cur_plane first! 128 KB copy takes 0.2 us vs saving 2.5 ms!!
    sycl::ext::oneapi::bfloat16* dP_raw = nullptr;
    float* dSX = nullptr;
    const size_t need_p = emit_cur_fp16 ? (cur_plane + lo_plane) : lo_plane;
    xmx_scratch_pool().acquire(q, need_p, 0, dP_raw, dSX);
    sycl::half* dP_h = reinterpret_cast<sycl::half*>(dP_raw);
    if ((reinterpret_cast<uintptr_t>(dP_h) & 63u) != 0u) return false;

    const sycl::half* P_lo_ptr = dP_h;
    sycl::half* CurP16_ptr = nullptr;
    if (emit_cur_fp16) {
        // Relocate P_lo (only M*256*2B = 128 KB!) to dP_h + cur_plane (64B aligned since cur_plane % 32 == 0)
        // so EsimdXmxHcUpPreMeanKernel can write CurP16 directly into dP_h[0..cur_plane-1] for reuse_p!
        sycl::half* p_lo_tmp = dP_h + cur_plane;
        if ((reinterpret_cast<uintptr_t>(p_lo_tmp) & 63u) != 0u) return false;
        prof_emit(q.memcpy(p_lo_tmp, dP_h, static_cast<size_t>(M) * static_cast<size_t>(hc_lr) * sizeof(sycl::half)));
        P_lo_ptr   = p_lo_tmp;
        CurP16_ptr = dP_h;
        if (cur_p16_out) *cur_p16_out = true;
    }

    constexpr int MT = 4;
    constexpr int WG_N = 8;
    const int gm = mpad32 / (MT * 8);
    const int gn = (E + WG_N * 16 - 1) / (WG_N * 16);
    prof_emit(q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(gn) * WG_N, static_cast<size_t>(gm)),
                          sycl::range<2>(WG_N, 1u)),
        EsimdXmxHcUpPreMeanKernel<MT, WG_N>{W, P_lo_ptr, Xn, CurOut, CurP16_ptr, E, hc_lr, M}
    ));
    return true;
}

// Wave-8F: XeBit4 prefill twin of try_launch_esimd_xmx_hc_up_pre_mean. Runs EsimdXmxHcUpPreMeanFwhtKernel
// (xe2_xebit4.hpp) on P_lo where hc_down_inject (emit_up_p1) left it, at dP offset 0: no relocation memcpy, and
// P_rot goes to the separate XeBit4 rotation scratch, so nothing aliases. Kept in this header because
// xmx_scratch_pool() and GGML_Q8_0_P are declared after xe2_xebit4.hpp is included.
inline bool try_launch_esimd_xmx_hc_up_pre_mean_fwht(
    sycl::queue& q,
    uint32_t wtype, const uint8_t* W, const float* Xn,
    float* CurOut, int E, int hc_lr, int M, int had_seed
) {
    if (wtype != GGML_Q8_0_P || !xebit4_hc_up_fwht_prefill_enabled(kernel_plan::xebit4_plan()) ||
        !xebit4_hc_up_fwht_prefill_shape_ok(E, hc_lr, M)) {
        return false;
    }
    // lo_plane never exceeds the up_plane hc_down_inject acquired, so this acquire cannot reallocate P_lo away.
    const size_t mpad32 = static_cast<size_t>(((M + 31) / 32) * 32);
    const size_t lo_plane = mpad32 * static_cast<size_t>(hc_lr);
    sycl::ext::oneapi::bfloat16* dP_raw = nullptr;
    float* dSX = nullptr;
    xmx_scratch_pool().acquire(q, lo_plane, 0, dP_raw, dSX);
    return launch_xebit4_esimd_xmx_hc_up_pre_mean_fwht(
        q, xebit4_scratch_pool(), W, reinterpret_cast<const sycl::half*>(dP_raw), Xn, CurOut, E, hc_lr, M, had_seed);
}

// Fused Xe2 ESIMD XMX HC-Up (Lossless BF16, K=256) + Sigmoid + Xn*Gate + Mean/4 + optional 2-part BF16 CurP (grf_size<128>, 0 B spill!)
// Eliminates 100% of d_hc_gate [M, 4*E] write+read DRAM traffic (5.12 GB on P1024!), 160 hc_pre_mean launches, AND 160 downstream split_x<2>!
template <int MT, int WG_N, int WG_M = 1>
struct EsimdXmxHcUpPreMeanBf16Kernel {
    static constexpr int M_TILE = MT * 8;
    const uint16_t* W;
    const sycl::ext::oneapi::bfloat16* P_lo0;
    const sycl::ext::oneapi::bfloat16* P_lo1;
    const float* Xn;
    float* CurOut;
    sycl::ext::oneapi::bfloat16* CurP0;
    sycl::ext::oneapi::bfloat16* CurP1;
    int E, K, M;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace es  = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        using bf = sycl::ext::oneapi::bfloat16;

        const int gn_i = static_cast<int>(it.get_group(0));
        const int gm_i = static_cast<int>(it.get_group(1));
        const int ln   = static_cast<int>(it.get_local_id(0));
        const int lm   = static_cast<int>(it.get_local_id(1));
        const int e0   = (gn_i * WG_N + ln) * 16;
        const int m0   = (gm_i * WG_M + lm) * M_TILE;
        if (e0 >= E || m0 >= M) return;

        const int N = 4 * E;
        const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W);
        const unsigned w_surf_w  = static_cast<unsigned>(K * 2) - 1u;
        const unsigned w_surf_h  = static_cast<unsigned>(N) - 1u;
        const unsigned p_surf_w  = static_cast<unsigned>(K * 2) - 1u;
        const unsigned p_surf_h  = static_cast<unsigned>(M) - 1u;
        const unsigned xn_surf_w = static_cast<unsigned>(N * 4) - 1u;
        const unsigned xn_surf_h = static_cast<unsigned>(M) - 1u;

        es::simd<float, 128> sum_acc[MT];
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi) sum_acc[mi] = 0.0f;

        auto exact_sigmoid64 = [](es::simd<float, 64> x) SYCL_ESIMD_FUNCTION -> es::simd<float, 64> {
            es::simd<float, 64> nx = es::min<float>(es::max<float>(-x, -88.0f), 88.0f);
            es::simd<float, 64> kf = es::rnde<float>(nx * 1.4426950408889634f);
            es::simd<int32_t, 64> ki(kf);
            es::simd<float, 64> r = (nx - kf * 0.693145751953125f) - kf * 1.4286068203094172e-6f;
            es::simd<float, 64> p = 1.0f + r * (1.0f + r * (0.5f + r * (0.1666666716337204f
                + r * (0.0416666679084301f + r * (0.008333333767950535f
                + r * (0.0013888889225199819f + r * 0.00019841270113829523f))))));
            es::simd<uint32_t, 64> sc = es::simd<uint32_t, 64>((ki + 127) << 23);
            es::simd<float, 64> ex = p * sc.bit_cast_view<float>();
            ex.merge(0.0f, -x < -88.0f);
            es::simd<float, 64> one = 1.0f;
            es::simd<float, 64> denom = one + ex;
            es::simd<float, 64> y = es::inv(denom);
            y = y + y * (one - denom * y);
            y.merge(0.0f, -x > 88.0f);
            return y;
        };

        for (int s = 0; s < 4; ++s) {
            const int n0 = s * E + e0;
            es::simd<float, 128> g_acc[MT];
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) g_acc[mi] = 0.0f;

            for (int k_off = 0; k_off < K; k_off += 16) {
                es::simd<uint32_t, 128> b_u32 = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                    W32, w_surf_w, w_surf_h, w_surf_w, k_off >> 1, n0);
                const es::simd<bf, 256> b_vnni = b_u32.template bit_cast_view<bf>();

                es::simd<bf, 128> a_tiles[MT];
                #pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    a_tiles[mi] = esx::lsc_load_2d<bf, 16, 8, 1, false, false>(
                        P_lo0, p_surf_w, p_surf_h, p_surf_w, k_off, m0 + mi * 8);
                }
                #pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    g_acc[mi] = xmx::dpas<8, 8, float>(g_acc[mi], b_vnni, a_tiles[mi]);
                }
                #pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    a_tiles[mi] = esx::lsc_load_2d<bf, 16, 8, 1, false, false>(
                        P_lo1, p_surf_w, p_surf_h, p_surf_w, k_off, m0 + mi * 8);
                }
                #pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    g_acc[mi] = xmx::dpas<8, 8, float>(g_acc[mi], b_vnni, a_tiles[mi]);
                }
            }

            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                es::simd<float, 128> xnv = esx::lsc_load_2d<float, 16, 8, 1, false, false>(
                    Xn, xn_surf_w, xn_surf_h, xn_surf_w, n0, m0 + mi * 8);
                es::simd<float, 128> sig;
                sig.template select<64, 1>(0)  = exact_sigmoid64(g_acc[mi].template select<64, 1>(0));
                sig.template select<64, 1>(64) = exact_sigmoid64(g_acc[mi].template select<64, 1>(64));
                sum_acc[mi] += xnv * sig;
            }
        }

        const unsigned y_surf_w  = static_cast<unsigned>(E * 4) - 1u;
        const unsigned y_surf_h  = static_cast<unsigned>(M) - 1u;
        const unsigned bp_surf_w = static_cast<unsigned>(E * 2) - 1u;
        uint32_t* CurP0_32 = reinterpret_cast<uint32_t*>(CurP0);
        uint32_t* CurP1_32 = reinterpret_cast<uint32_t*>(CurP1);
        auto bf_rn_128 = [](es::simd<float, 128> f) SYCL_ESIMD_FUNCTION -> es::simd<uint16_t, 128> {
            es::simd<uint32_t, 128> u = f.bit_cast_view<uint32_t>();
            return es::simd<uint16_t, 128>((u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u);
        };
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            es::simd<float, 128> cv = sum_acc[mi] * 0.25f;
            if (m0 + mi * 8 + 8 <= M) {
                esx::lsc_store_2d<float, 16, 8>(CurOut, y_surf_w, y_surf_h, y_surf_w, e0, m0 + mi * 8, cv);
                if (CurP0) {
                    es::simd<uint16_t, 128> p0_u = bf_rn_128(cv);
                    es::simd<uint32_t, 128> p0_f = es::simd<uint32_t, 128>(p0_u) << 16u;
                    es::simd<float, 128> rem = cv - p0_f.bit_cast_view<float>();
                    es::simd<uint16_t, 128> p1_u = bf_rn_128(rem);
                    es::simd<uint32_t, 64> p0_32 = p0_u.bit_cast_view<uint32_t>();
                    es::simd<uint32_t, 64> p1_32 = p1_u.bit_cast_view<uint32_t>();
                    esx::lsc_store_2d<uint32_t, 8, 8>(CurP0_32, bp_surf_w, y_surf_h, bp_surf_w, e0 >> 1, m0 + mi * 8, p0_32);
                    esx::lsc_store_2d<uint32_t, 8, 8>(CurP1_32, bp_surf_w, y_surf_h, bp_surf_w, e0 >> 1, m0 + mi * 8, p1_32);
                }
            } else {
                for (int r = 0; r < 8; ++r) {
                    const int mr = m0 + mi * 8 + r;
                    if (mr < M) {
                        es::simd<float, 16> rv = cv.template select<16, 1>(r * 16);
                        es::block_store<float, 16>(CurOut + static_cast<size_t>(mr) * E + e0, rv);
                        if (CurP0) {
                            es::simd<uint32_t, 16> u0 = rv.bit_cast_view<uint32_t>();
                            es::simd<uint16_t, 16> b0((u0 + 0x7fffu + ((u0 >> 16u) & 1u)) >> 16u);
                            es::simd<uint32_t, 16> f0 = es::simd<uint32_t, 16>(b0) << 16u;
                            es::simd<float, 16> rm = rv - f0.bit_cast_view<float>();
                            es::simd<uint32_t, 16> u1 = rm.bit_cast_view<uint32_t>();
                            es::simd<uint16_t, 16> b1((u1 + 0x7fffu + ((u1 >> 16u) & 1u)) >> 16u);
                            es::simd<uint32_t, 8> b0_32 = b0.bit_cast_view<uint32_t>();
                            es::simd<uint32_t, 8> b1_32 = b1.bit_cast_view<uint32_t>();
                            const size_t u32_off = (static_cast<size_t>(mr) * E + e0) >> 1;
                            es::block_store<uint32_t, 8>(CurP0_32 + u32_off, b0_32);
                            es::block_store<uint32_t, 8>(CurP1_32 + u32_off, b1_32);
                        }
                    }
                }
            }
        }
    }
};

inline bool try_launch_esimd_xmx_hc_up_pre_mean_bf16(
    sycl::queue& q,
    uint32_t wtype, const uint8_t* W, const float* Xn,
    float* CurOut, int E, int hc_lr, int M,
    bool emit_cur_bf16, bool* cur_p_out
) {
    if (cur_p_out) *cur_p_out = false;
    static const bool use_esimd_hc_up_bf16 = env_flag("B70_ESIMD_XMX", true) && env_flag("B70_ESIMD_HC_UP_BF16", true);
    if (!use_esimd_hc_up_bf16 || wtype != GGML_BF16 || M < 33 || (E % 32) != 0 || (hc_lr % 32) != 0 || hc_lr < 32) {
        return false;
    }
    const uintptr_t wa = reinterpret_cast<uintptr_t>(W);
    const uintptr_t xa = reinterpret_cast<uintptr_t>(Xn);
    const uintptr_t ca = reinterpret_cast<uintptr_t>(CurOut);
    if ((wa & 63u) != 0u || (xa & 63u) != 0u || (ca & 63u) != 0u) return false;

    const int mpad32 = ((M + 31) / 32) * 32;
    const size_t lo_plane  = static_cast<size_t>(mpad32) * static_cast<size_t>(hc_lr);
    const size_t cur_plane = static_cast<size_t>(mpad32) * static_cast<size_t>(E);
    const size_t lo_off    = 2u * cur_plane;
    const size_t need_p    = lo_off + 2u * lo_plane;
    sycl::ext::oneapi::bfloat16* dP = nullptr;
    float* dSX = nullptr;
    xmx_scratch_pool().acquire(q, need_p, 0, dP, dSX);
    if ((reinterpret_cast<uintptr_t>(dP) & 63u) != 0u) return false;

    const bool do_cur_p = emit_cur_bf16 && ((M % 32) == 0);
    sycl::ext::oneapi::bfloat16* CurP0 = do_cur_p ? dP : nullptr;
    sycl::ext::oneapi::bfloat16* CurP1 = do_cur_p ? (dP + cur_plane) : nullptr;
    if (cur_p_out) *cur_p_out = do_cur_p;

    constexpr int WG_N = 8;
    const int gn = (E + WG_N * 16 - 1) / (WG_N * 16);
    if (M >= 64) {
        constexpr int MT = 4;
        constexpr int WG_M = 2;
        const int gm = mpad32 / (MT * 8);
        const int gm_tiles = (gm + WG_M - 1) / WG_M;
        prof_emit(q.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(gn) * WG_N, static_cast<size_t>(gm_tiles) * WG_M),
                              sycl::range<2>(WG_N, WG_M)),
            EsimdXmxHcUpPreMeanBf16Kernel<MT, WG_N, WG_M>{
                reinterpret_cast<const uint16_t*>(W),
                dP + lo_off, dP + lo_off + lo_plane,
                Xn, CurOut, CurP0, CurP1, E, hc_lr, M
            }
        ));
    } else {
        constexpr int MT = 2;
        const int gm = mpad32 / (MT * 8);
        prof_emit(q.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(gn) * WG_N, static_cast<size_t>(gm)),
                              sycl::range<2>(WG_N, 1u)),
            EsimdXmxHcUpPreMeanBf16Kernel<MT, WG_N, 1>{
                reinterpret_cast<const uint16_t*>(W),
                dP + lo_off, dP + lo_off + lo_plane,
                Xn, CurOut, CurP0, CurP1, E, hc_lr, M
            }
        ));
    }
    return true;
}

// 0-BIT EXACT 2-part BF16 ESIMD XMX GEMM for narrow-N GDN beta_alpha (MT=1 -> 32 M-tiles, ZERO K-split, 0 B spill!)
template <int MT, int WG_N>
struct EsimdXmxQ8PBf162PartKernel {
    static constexpr int M_TILE = MT * 8;
    const uint8_t* W;
    const sycl::ext::oneapi::bfloat16* P;
    float* Y;
    size_t plane;
    int N, K, M;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace es  = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        using bf = sycl::ext::oneapi::bfloat16;
        using hf = sycl::half;

        const int gn_i = static_cast<int>(it.get_group(0));
        const int gm_i = static_cast<int>(it.get_group(1));
        const int ln   = static_cast<int>(it.get_local_id(0));
        const int n0   = (gn_i * WG_N + ln) * 16;
        const int m0   = gm_i * M_TILE;
        if (n0 >= N || m0 >= M) return;

        const int n_blocks = K / 32;
        const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W);
        const uint32_t* D32 = reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(N) * static_cast<size_t>(K));
        const bf* P0 = P;
        const bf* P1 = P + plane;
        const unsigned w_surf_w = static_cast<unsigned>(K) - 1u;
        const unsigned w_surf_h = static_cast<unsigned>(N) - 1u;
        const unsigned d_surf_w = static_cast<unsigned>(n_blocks * 2) - 1u;
        const unsigned p_surf_w = static_cast<unsigned>(K * 2) - 1u;
        const unsigned p_surf_h = static_cast<unsigned>(M) - 1u;

        es::simd<float, 128> tot[MT];
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi) tot[mi] = 0.0f;

        for (int b0 = 0; b0 < n_blocks; b0 += 8) {
            es::simd<uint32_t, 64> d_tr = esx::lsc_load_2d<uint32_t, 4, 16, 1, true, false>(
                D32, d_surf_w, w_surf_h, d_surf_w, b0 >> 1, n0);
            for (int bj = 0; bj < 8; ++bj) {
                const int b = b0 + bj;
                es::simd<uint32_t, 128> w_tr = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                    W32, w_surf_w, w_surf_h, w_surf_w, b * 8, n0);
                const es::simd<uint32_t, 16> dp = d_tr.template select<16, 1>((bj >> 1) * 16);
                es::simd<uint16_t, 16> d16 = ((bj & 1) == 0) ? (dp & 0xFFFFu) : (dp >> 16);
                const es::simd<float, 16> df = es::simd<float, 16>(d16.template bit_cast_view<hf>());

                es::simd<float, 128> blk_c[MT];
                #pragma unroll
                for (int mi = 0; mi < MT; ++mi) blk_c[mi] = 0.0f;

                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    es::simd<uint32_t, 64> w4 = w_tr.template select<64, 1>(h * 64);
                    es::simd<bf, 256> b_vnni;
                    #pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        const es::simd<uint32_t, 16> u = w4.template select<16, 1>(w * 16);
                        b_vnni.template select<16, 2>(w * 64 +  0) = es::simd<bf, 16>(es::simd<float, 16>(es::simd<int8_t, 16>(u & 0xFFu)));
                        b_vnni.template select<16, 2>(w * 64 +  1) = es::simd<bf, 16>(es::simd<float, 16>(es::simd<int8_t, 16>((u >> 8) & 0xFFu)));
                        b_vnni.template select<16, 2>(w * 64 + 32) = es::simd<bf, 16>(es::simd<float, 16>(es::simd<int8_t, 16>((u >> 16) & 0xFFu)));
                        b_vnni.template select<16, 2>(w * 64 + 33) = es::simd<bf, 16>(es::simd<float, 16>(es::simd<int8_t, 16>(u >> 24)));
                    }
                    const int k_off = b * 32 + h * 16;
                    #pragma unroll
                    for (int mi = 0; mi < MT; ++mi) {
                        es::simd<bf, 128> a0 = esx::lsc_load_2d<bf, 16, 8, 1, false, false>(P0, p_surf_w, p_surf_h, p_surf_w, k_off, m0 + mi * 8);
                        es::simd<bf, 128> a1 = esx::lsc_load_2d<bf, 16, 8, 1, false, false>(P1, p_surf_w, p_surf_h, p_surf_w, k_off, m0 + mi * 8);
                        blk_c[mi] = xmx::dpas<8, 8, float>(blk_c[mi], b_vnni, a0);
                        blk_c[mi] = xmx::dpas<8, 8, float>(blk_c[mi], b_vnni, a1);
                    }
                }
                #pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        tot[mi].template select<16, 1>(r * 16) += blk_c[mi].template select<16, 1>(r * 16) * df;
                    }
                }
            }
        }
        const unsigned y_surf_w = static_cast<unsigned>(N * 4) - 1u;
        const unsigned y_surf_h = static_cast<unsigned>(M) - 1u;
        #pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            if (m0 + mi * 8 + 8 <= M) {
                esx::lsc_store_2d<float, 16, 8>(Y, y_surf_w, y_surf_h, y_surf_w, n0, m0 + mi * 8, tot[mi]);
            } else {
                for (int r = 0; r < 8; ++r) {
                    const int mr = m0 + mi * 8 + r;
                    if (mr < M) es::block_store<float, 16>(Y + static_cast<size_t>(mr) * N + n0, tot[mi].template select<16, 1>(r * 16));
                }
            }
        }
    }
};

inline bool try_launch_gdn_beta_alpha_xmx_esimd(
    sycl::queue& q,
    uint32_t wtype, const uint8_t* W_ba, const float* X, float* ba_raw,
    int N, int K, int M
) {
    static const bool use_gdn_ba = env_flag("B70_ESIMD_GDN_BA", true);
    if (!use_gdn_ba || wtype != GGML_Q8_0_P || M < 33 || N < 16 || (N % 16) != 0 || (K % 256) != 0) {
        return false;
    }
    const uintptr_t wa = reinterpret_cast<uintptr_t>(W_ba);
    const uintptr_t da = reinterpret_cast<uintptr_t>(W_ba + static_cast<size_t>(N) * static_cast<size_t>(K));
    const uintptr_t ya = reinterpret_cast<uintptr_t>(ba_raw);
    if ((wa & 63u) != 0u || (da & 63u) != 0u || (ya & 63u) != 0u) return false;
    constexpr int MT = 1;
    constexpr int WG_N = 4;
    const int Mpad = ((M + 7) / 8) * 8;
    const size_t plane = static_cast<size_t>(Mpad) * static_cast<size_t>(K);
    sycl::ext::oneapi::bfloat16* dP = nullptr;
    float* dSX = nullptr;
    xmx_scratch_pool().acquire(q, 2u * plane, 0, dP, dSX);
    if ((reinterpret_cast<uintptr_t>(dP) & 63u) != 0u) return false;
    launch_xmx_split_x<2>(q, X, dP, nullptr, M, Mpad, K);
    const int gm = Mpad / 8;
    const int gn = (N + WG_N * 16 - 1) / (WG_N * 16);
    prof_emit(q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(gn) * WG_N, static_cast<size_t>(gm)),
                          sycl::range<2>(WG_N, 1u)),
        EsimdXmxQ8PBf162PartKernel<MT, WG_N>{W_ba, dP, ba_raw, plane, N, K, M}
    ));
    return true;
}

template <uint32_t WType, int MT, int NSG = 8, bool FORCE_FP16 = false, bool UNIFORM_Q4K = false>
inline void launch_gemm_xmx_dpas(
    sycl::queue& q,
    const uint8_t* W, const float* X, float* Y,
    int N, int K, int M,
    const float* bias = nullptr,
    bool add_to_y = false,
    bool reuse_p = false
) {
    using KType = XmxExactGemmKernel<WType, MT, NSG, false, FORCE_FP16, UNIFORM_Q4K>;
    constexpr int SG          = KType::SG;
    constexpr int M_TILE      = KType::M_TILE;
    constexpr bool HAS_DMIN   = KType::HAS_DMIN;
    constexpr int A_PARTS     = KType::A_PARTS;
    const int Mpad = ((M + M_TILE - 1) / M_TILE) * M_TILE;
    const size_t plane = static_cast<size_t>(Mpad) * K;
    const size_t need_p  = static_cast<size_t>(A_PARTS) * plane;
    const size_t need_sx = HAS_DMIN ? (static_cast<size_t>(Mpad) * (K / 32)) : 0;

    sycl::ext::oneapi::bfloat16* dP = nullptr;
    float* dSX = nullptr;
    xmx_scratch_pool().acquire(q, need_p, need_sx, dP, dSX);

    if (!reuse_p) {
        launch_xmx_split_x<A_PARTS>(q, X, dP, HAS_DMIN ? dSX : nullptr, M, Mpad, K);
    }

    if (try_launch_esimd_xmx_q8p_fp16<WType, MT, NSG, false, FORCE_FP16>(q, W, dP, Y, bias, N, K, M, Mpad, add_to_y, 1)) {
        return;
    }
    if (try_launch_esimd_xmx_bf16<WType, MT, NSG, false>(q, W, dP, Y, bias, plane, N, K, M, Mpad, add_to_y, 1)) {
        return;
    }

    const size_t row_bytes = ggml_row_bytes(WType, K);
    const int gm = Mpad / M_TILE;
    const int gn = (N + NSG * 16 - 1) / (NSG * 16);

    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> c_slm(NSG * KType::SLM_PER_SG, h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(gn), static_cast<size_t>(gm) * NSG * SG),
                              sycl::range<2>(1, NSG * SG)),
            KType{W, dP, dSX, Y, bias, row_bytes, plane, N, K, M, Mpad, add_to_y, c_slm, gn, 1}
        );
    }));
}

// Deterministic ascending-ks K-Split reduction for XmxExactGemmKernel<..., true> (0 B spill!)
inline void launch_xmx_ksplit_reduce(
    sycl::queue& q,
    const float* ks_partials, float* Y,
    int M, int N, int k_splits,
    const float* bias = nullptr,
    bool add_to_y = false
) {
    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
    constexpr size_t WG = 256;
    const size_t glob = ((total + WG - 1) / WG) * WG;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, WG), [=](sycl::nd_item<1> it) {
        const size_t idx = it.get_global_id(0);
        if (idx >= total) return;
        float acc = ks_partials[idx];
        for (int ks = 1; ks < k_splits; ++ks) {
            acc += ks_partials[static_cast<size_t>(ks) * total + idx];
        }
        if (bias) acc += bias[idx % static_cast<size_t>(N)];
        if (add_to_y) Y[idx] += acc;
        else          Y[idx]  = acc;
    }));
}

// K-Split Exact-Split Xe2 XMX DPAS GEMM for small-N long-K prefill (e.g. hc_down_inject N=260 K=8192, router N=256 K=2048!)
template <uint32_t WType, int MT, int NSG = 4, bool FORCE_FP16 = false>
inline void launch_gemm_xmx_dpas_ksplit(
    sycl::queue& q,
    const uint8_t* W, const float* X, float* Y,
    int N, int K, int M, int k_splits,
    const float* bias = nullptr,
    bool add_to_y = false,
    bool reuse_p = false
) {
    using KType = XmxExactGemmKernel<WType, MT, NSG, true, FORCE_FP16>;
    constexpr int SG          = KType::SG;
    constexpr int M_TILE      = KType::M_TILE;
    constexpr bool HAS_DMIN   = KType::HAS_DMIN;
    constexpr int A_PARTS     = KType::A_PARTS;
    const int Mpad = ((M + M_TILE - 1) / M_TILE) * M_TILE;
    const size_t plane = static_cast<size_t>(Mpad) * K;
    const size_t need_p  = static_cast<size_t>(A_PARTS) * plane;
    const size_t need_sx = HAS_DMIN ? (static_cast<size_t>(Mpad) * (K / 32)) : 0;
    const size_t need_ks = static_cast<size_t>(k_splits) * static_cast<size_t>(M) * static_cast<size_t>(N);

    sycl::ext::oneapi::bfloat16* dP = nullptr;
    float* dSX = nullptr;
    float* dKS = nullptr;
    xmx_scratch_pool().acquire(q, need_p, need_sx, dP, dSX, need_ks, &dKS);

    if (!reuse_p || HAS_DMIN) {
        launch_xmx_split_x<A_PARTS>(q, X, dP, HAS_DMIN ? dSX : nullptr, M, Mpad, K);
    }

    if (!try_launch_esimd_xmx_q8p_fp16<WType, MT, NSG, true, FORCE_FP16>(q, W, dP, dKS, nullptr, N, K, M, Mpad, false, k_splits) &&
        !try_launch_esimd_xmx_bf16<WType, MT, NSG, true>(q, W, dP, dKS, nullptr, plane, N, K, M, Mpad, false, k_splits)) {
        const size_t row_bytes = ggml_row_bytes(WType, K);
        const int gm = Mpad / M_TILE;
        const int gn = (N + NSG * 16 - 1) / (NSG * 16);

        prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> c_slm(NSG * KType::SLM_PER_SG, h);
            h.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(gn) * static_cast<size_t>(k_splits),
                                                 static_cast<size_t>(gm) * NSG * SG),
                                  sycl::range<2>(1, NSG * SG)),
                KType{
                    W, dP, dSX, dKS, nullptr, row_bytes, plane, N, K, M, Mpad, false, c_slm, gn, k_splits
                }
            );
        }));
    }
    launch_xmx_ksplit_reduce(q, dKS, Y, M, N, k_splits, bias, add_to_y);
}

// Fused XMX K-Split helpers for Wide-Batch / Prefill (M >= 8, NSG >= 2 for full Xe2 WG occupancy!):
// 1. Fused HC down(+inject) + 1/hc scale + SiLU + split (eliminates hc_silu_scale_split launch!)
// 2. Fused Shared-Expert Gate+Up+SwiGLU (1 split_x + 2 XMX sharing dP + 1 fused reduce+SwiGLU!)
// 3. Fused Q/K/V sharing 1 split_x (eliminates 2 redundant split_x + 1 ksplit_reduce!)
// 4. Fused GDN beta_alpha + sigmoid(beta) + softplus(alpha+dt)*ssm_a (for M > 32 prefill)
template <uint32_t WType, int MT, int NSG = 2, bool FORCE_FP16 = false>
inline void launch_hc_down_inject_silu_xmx_typed(
    sycl::queue& q,
    const uint8_t* W, const float* X,
    float* lo_out, float* inject_out,
    int hc_lr, int hc, int K, int M, int k_splits,
    bool reuse_p = false,
    bool emit_up_p1 = false
) {
    using KType = XmxExactGemmKernel<WType, MT, NSG, true, FORCE_FP16>;
    constexpr int SG        = KType::SG;
    constexpr int M_TILE    = KType::M_TILE;
    constexpr bool HAS_DMIN = KType::HAS_DMIN;
    constexpr int A_PARTS   = KType::A_PARTS;
    const int N = (inject_out != nullptr) ? (hc_lr + hc) : hc_lr;
    const int Mpad = ((M + M_TILE - 1) / M_TILE) * M_TILE;
    const int Mpad32 = ((M + 31) / 32) * 32;
    const size_t plane = static_cast<size_t>(Mpad) * K;
    const size_t need_p_dn = static_cast<size_t>(A_PARTS) * plane;
    const size_t up_plane  = static_cast<size_t>(Mpad32) * static_cast<size_t>(hc_lr);
    const size_t bf_cur_plane = static_cast<size_t>(Mpad32) * static_cast<size_t>(K / (hc > 0 ? hc : 4));
    const size_t bf_up_off    = 2u * bf_cur_plane;
    const size_t bf_up_need   = bf_up_off + 2u * up_plane;
    const size_t need_p    = emit_up_p1
        ? std::max(need_p_dn, (WType == GGML_BF16 ? bf_up_need : up_plane))
        : need_p_dn;
    const size_t need_sx = HAS_DMIN ? (static_cast<size_t>(Mpad) * (K / 32)) : 0;
    const size_t need_ks = static_cast<size_t>(k_splits) * static_cast<size_t>(M) * static_cast<size_t>(N);

    sycl::ext::oneapi::bfloat16* dP = nullptr;
    float* dSX = nullptr;
    float* dKS = nullptr;
    xmx_scratch_pool().acquire(q, need_p, need_sx, dP, dSX, need_ks, &dKS);
    if (!reuse_p || HAS_DMIN || (A_PARTS != 1 && WType != GGML_BF16)) {
        launch_xmx_split_x<A_PARTS>(q, X, dP, HAS_DMIN ? dSX : nullptr, M, Mpad, K);
    }

    if (!try_launch_esimd_xmx_q8p_fp16<WType, MT, NSG, true, FORCE_FP16>(q, W, dP, dKS, nullptr, N, K, M, Mpad, false, k_splits) &&
        !try_launch_esimd_xmx_bf16<WType, MT, NSG, true>(q, W, dP, dKS, nullptr, plane, N, K, M, Mpad, false, k_splits)) {
        const size_t row_bytes = ggml_row_bytes(WType, K);
        const int gm = Mpad / M_TILE;
        const int gn = (N + NSG * 16 - 1) / (NSG * 16);
        prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> c_slm(NSG * KType::SLM_PER_SG, h);
            h.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(gn) * static_cast<size_t>(k_splits),
                                                 static_cast<size_t>(gm) * NSG * SG),
                                  sycl::range<2>(1, NSG * SG)),
                KType{
                    W, dP, dSX, dKS, nullptr, row_bytes, plane, N, K, M, Mpad, false, c_slm, gn, k_splits
                }
            );
        }));
    }

    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
    const float inv_hc = 1.0f / static_cast<float>(hc);
    constexpr size_t WG = 256;
    const size_t glob = ((total + WG - 1) / WG) * WG;
    sycl::half* dP_up_h = (emit_up_p1 && WType != GGML_BF16) ? reinterpret_cast<sycl::half*>(dP) : nullptr;
    sycl::ext::oneapi::bfloat16* dP_up_b0 = (emit_up_p1 && WType == GGML_BF16) ? (dP + bf_up_off) : nullptr;
    sycl::ext::oneapi::bfloat16* dP_up_b1 = (emit_up_p1 && WType == GGML_BF16) ? (dP + bf_up_off + up_plane) : nullptr;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, WG), [=](sycl::nd_item<1> it) {
        const size_t idx = it.get_global_id(0);
        if (idx >= total) return;
        float acc = dKS[idx];
        for (int ks = 1; ks < k_splits; ++ks) {
            acc += dKS[static_cast<size_t>(ks) * total + idx];
        }
        const float sv = acc * inv_hc;
        const size_t m = idx / static_cast<size_t>(N);
        const int col = static_cast<int>(idx % static_cast<size_t>(N));
        if (col < hc_lr) {
            const float lo_v = sv / (1.0f + sycl::exp(-sv));
            const size_t lo_i = m * static_cast<size_t>(hc_lr) + static_cast<size_t>(col);
            lo_out[lo_i] = lo_v;
            if (dP_up_h) {
                dP_up_h[lo_i] = static_cast<sycl::half>(sycl::clamp(lo_v, -65504.0f, 65504.0f));
            } else if (dP_up_b0) {
                uint16_t a0, a1;
                bf16_split2(lo_v, a0, a1);
                dP_up_b0[lo_i] = sycl::bit_cast<sycl::ext::oneapi::bfloat16>(a0);
                dP_up_b1[lo_i] = sycl::bit_cast<sycl::ext::oneapi::bfloat16>(a1);
            }
        } else if (inject_out != nullptr) {
            inject_out[m * static_cast<size_t>(hc) + static_cast<size_t>(col - hc_lr)] = sv;
        }
    }));
}

inline void launch_hc_down_inject_silu_xmx(
    sycl::queue& q, uint32_t wtype,
    const uint8_t* W, const float* X,
    float* lo_out, float* inject_out,
    int hc_lr, int hc, int K, int M,
    bool reuse_p = false,
    bool emit_up_p1 = false,
    bool allow_fp16 = true
) {
    auto run = [&](auto tag) {
        constexpr uint32_t T = decltype(tag)::value;
        if (allow_fp16 && M >= 128) {
            // RMSNormed HC input at M >= 128: native 1-part FP16 (Q8) or 2-part ESIMD BF16 XMX + fused SiLU/scale/split
            // Wave-8F: N = hc_lr + hc (260) is only a few WG columns wide, so ks=1 at M=512 left 40 WGs on 40 Xe-cores
            // (Card-4: M=512 K=8192 ks=1 480.75 us/call vs ks=4 43.90 us/call, 11.0x). Only M >= 1024 drops the K-split.
            const int ks = (T == GGML_BF16)
                ? ((K >= 8192) ? 8 : 4)
                : ((M >= 1024) ? ((K >= 8192) ? 2 : 1)
                               : ((M >= 256) ? ((K >= 8192) ? 4 : 2) : ((K >= 8192) ? 8 : 4)));
            launch_hc_down_inject_silu_xmx_typed<T, 4, 4, true>(q, W, X, lo_out, inject_out, hc_lr, hc, K, M, ks, reuse_p, emit_up_p1);
        } else if (allow_fp16 && M >= 33) {
            // Short/medium prefill M=33..127: MT=2 doubles gm WG occupancy + reuse_p!
            const int ks = (K >= 8192) ? 8 : 4;
            launch_hc_down_inject_silu_xmx_typed<T, 2, 4, true>(q, W, X, lo_out, inject_out, hc_lr, hc, K, M, ks, reuse_p, emit_up_p1);
        } else {
            const int ks = (K >= 4096) ? 8 : 4;
            launch_hc_down_inject_silu_xmx_typed<T, 1, 2, false>(q, W, X, lo_out, inject_out, hc_lr, hc, K, M, ks, false, false);
        }
    };
    if (wtype == GGML_Q8_0_P)      run(std::integral_constant<uint32_t, GGML_Q8_0_P>{});
    else if (wtype == GGML_Q8_0)   run(std::integral_constant<uint32_t, GGML_Q8_0>{});
    else if (wtype == GGML_BF16)   run(std::integral_constant<uint32_t, GGML_BF16>{});
    else                           run(std::integral_constant<uint32_t, GGML_Q5_K>{});
}

template <uint32_t WType, int MT, int NSG = 2, bool FORCE_FP16 = false>
inline void launch_shexp_gate_up_swiglu_xmx_typed(
    sycl::queue& q,
    const uint8_t* W_gate, const uint8_t* W_up,
    const float* X, float* act_out,
    int N, int K, int M, int k_splits,
    bool reuse_p = false
) {
    using KType = XmxExactGemmKernel<WType, MT, NSG, true, FORCE_FP16>;
    constexpr int SG        = KType::SG;
    constexpr int M_TILE    = KType::M_TILE;
    constexpr bool HAS_DMIN = KType::HAS_DMIN;
    constexpr int A_PARTS   = KType::A_PARTS;
    const int Mpad = ((M + M_TILE - 1) / M_TILE) * M_TILE;
    const size_t plane = static_cast<size_t>(Mpad) * K;
    const size_t need_p  = static_cast<size_t>(A_PARTS) * plane;
    const size_t need_sx = HAS_DMIN ? (static_cast<size_t>(Mpad) * (K / 32)) : 0;
    const size_t ks_one  = static_cast<size_t>(k_splits) * static_cast<size_t>(M) * static_cast<size_t>(N);
    const size_t need_ks = 2u * ks_one;

    sycl::ext::oneapi::bfloat16* dP = nullptr;
    float* dSX = nullptr;
    float* dKS = nullptr;
    xmx_scratch_pool().acquire(q, need_p, need_sx, dP, dSX, need_ks, &dKS);
    if (!reuse_p || HAS_DMIN || (A_PARTS != 1 && WType != GGML_BF16)) {
        launch_xmx_split_x<A_PARTS>(q, X, dP, HAS_DMIN ? dSX : nullptr, M, Mpad, K);
    }

    const size_t row_bytes = ggml_row_bytes(WType, K);
    const int gm = Mpad / M_TILE;

    if (W_up == nullptr) {
        // Single fused [2*N, K] tensor (W_gate followed by W_up): 1 XMX launch (2x WGs!) + 1 fused reduce+SwiGLU!
        const int N2 = 2 * N;
        if (!try_launch_esimd_xmx_q8p_fp16<WType, MT, NSG, true, FORCE_FP16>(q, W_gate, dP, dKS, nullptr, N2, K, M, Mpad, false, k_splits) &&
            !try_launch_esimd_xmx_bf16<WType, MT, NSG, true>(q, W_gate, dP, dKS, nullptr, plane, N2, K, M, Mpad, false, k_splits)) {
            const int gn2 = (N2 + NSG * 16 - 1) / (NSG * 16);
            prof_emit(q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> c_slm(NSG * KType::SLM_PER_SG, h);
                h.parallel_for(
                    sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(gn2) * static_cast<size_t>(k_splits),
                                                     static_cast<size_t>(gm) * NSG * SG),
                                      sycl::range<2>(1, NSG * SG)),
                    KType{
                        W_gate, dP, dSX, dKS, nullptr, row_bytes, plane, N2, K, M, Mpad, false, c_slm, gn2, k_splits
                    }
                );
            }));
        }
        const size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
        const size_t stride_ks = static_cast<size_t>(M) * static_cast<size_t>(N2);
        constexpr size_t WG = 256;
        const size_t glob = ((total + WG - 1) / WG) * WG;
        prof_emit(q.parallel_for(sycl::nd_range<1>(glob, WG), [=](sycl::nd_item<1> it) {
            const size_t idx = it.get_global_id(0);
            if (idx >= total) return;
            const size_t m = idx / static_cast<size_t>(N);
            const size_t col = idx % static_cast<size_t>(N);
            const size_t base = m * static_cast<size_t>(N2) + col;
            float gv = dKS[base];
            float uv = dKS[base + static_cast<size_t>(N)];
            for (int ks = 1; ks < k_splits; ++ks) {
                const size_t off = static_cast<size_t>(ks) * stride_ks + base;
                gv += dKS[off];
                uv += dKS[off + static_cast<size_t>(N)];
            }
            act_out[idx] = (gv / (1.0f + sycl::exp(-gv))) * uv;
        }));
        return;
    }

    const int gn = (N + NSG * 16 - 1) / (NSG * 16);
    float* dKS_g = dKS;
    float* dKS_u = dKS + ks_one;
    auto submit_one = [&](const uint8_t* W, float* out_ks) {
        if (try_launch_esimd_xmx_q8p_fp16<WType, MT, NSG, true, FORCE_FP16>(q, W, dP, out_ks, nullptr, N, K, M, Mpad, false, k_splits)) return;
        if (try_launch_esimd_xmx_bf16<WType, MT, NSG, true>(q, W, dP, out_ks, nullptr, plane, N, K, M, Mpad, false, k_splits)) return;
        prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> c_slm(NSG * KType::SLM_PER_SG, h);
            h.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(gn) * static_cast<size_t>(k_splits),
                                                 static_cast<size_t>(gm) * NSG * SG),
                                  sycl::range<2>(1, NSG * SG)),
                KType{
                    W, dP, dSX, out_ks, nullptr, row_bytes, plane, N, K, M, Mpad, false, c_slm, gn, k_splits
                }
            );
        }));
    };
    submit_one(W_gate, dKS_g);
    submit_one(W_up,   dKS_u);

    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
    constexpr size_t WG = 256;
    const size_t glob = ((total + WG - 1) / WG) * WG;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, WG), [=](sycl::nd_item<1> it) {
        const size_t idx = it.get_global_id(0);
        if (idx >= total) return;
        float gv = dKS_g[idx];
        float uv = dKS_u[idx];
        for (int ks = 1; ks < k_splits; ++ks) {
            gv += dKS_g[static_cast<size_t>(ks) * total + idx];
            uv += dKS_u[static_cast<size_t>(ks) * total + idx];
        }
        act_out[idx] = (gv / (1.0f + sycl::exp(-gv))) * uv;
    }));
}

inline void launch_shexp_gate_up_swiglu_xmx(
    sycl::queue& q, uint32_t wtype,
    const uint8_t* W_gate, const uint8_t* W_up,
    const float* X, float* act_out,
    int N, int K, int M,
    bool reuse_p = false,
    bool allow_fp16 = true
) {
    auto run = [&](auto tag) {
        constexpr uint32_t T = decltype(tag)::value;
        const int ks = (M < 64 && K >= 2048 && (K % (8 * ((T == GGML_Q5_K) ? 256 : 64)) == 0)) ? 8
                     : ((K >= 2048) ? 4 : 2);
        if (allow_fp16 && M >= 33) launch_shexp_gate_up_swiglu_xmx_typed<T, 2, 4, true>(q, W_gate, W_up, X, act_out, N, K, M, ks, reuse_p);
        else if (M >= 32)          launch_shexp_gate_up_swiglu_xmx_typed<T, 4, 2, false>(q, W_gate, W_up, X, act_out, N, K, M, ks);
        else if (M >= 16)          launch_shexp_gate_up_swiglu_xmx_typed<T, 2, 2, false>(q, W_gate, W_up, X, act_out, N, K, M, ks);
        else                       launch_shexp_gate_up_swiglu_xmx_typed<T, 1, 2, false>(q, W_gate, W_up, X, act_out, N, K, M, ks);
    };
    if (wtype == GGML_Q8_0_P)    run(std::integral_constant<uint32_t, GGML_Q8_0_P>{});
    else if (wtype == GGML_Q8_0) run(std::integral_constant<uint32_t, GGML_Q8_0>{});
    else if (wtype == GGML_BF16) run(std::integral_constant<uint32_t, GGML_BF16>{});
    else                         run(std::integral_constant<uint32_t, GGML_Q5_K>{});
}

// Fused Q/K/V XMX sharing 1 split_x + 1 fused KV ksplit_reduce (eliminates 2 split_x + 1 reduce launches!)
template <uint32_t WType, int MT, int NSG_Q, int NSG_KV, bool FORCE_FP16 = false>
inline void launch_qkv_xmx_shared_typed(
    sycl::queue& q,
    const uint8_t* Wq, const uint8_t* Wk, const uint8_t* Wv,
    const float* X, float* Yq, float* Yk, float* Yv,
    int Nq, int Nkv, int K, int M, int ks_kv,
    bool reuse_p = false
) {
    using KTypeQ = XmxExactGemmKernel<WType, MT, NSG_Q, false, FORCE_FP16>;
    constexpr int SG        = KTypeQ::SG;
    constexpr int M_TILE    = KTypeQ::M_TILE;
    constexpr bool HAS_DMIN = KTypeQ::HAS_DMIN;
    constexpr int A_PARTS   = KTypeQ::A_PARTS;
    const int Mpad = ((M + M_TILE - 1) / M_TILE) * M_TILE;
    const size_t plane = static_cast<size_t>(Mpad) * K;
    const size_t need_p  = static_cast<size_t>(A_PARTS) * plane;
    const size_t need_sx = HAS_DMIN ? (static_cast<size_t>(Mpad) * (K / 32)) : 0;
    const size_t ks_one  = (ks_kv > 1) ? (static_cast<size_t>(ks_kv) * static_cast<size_t>(M) * static_cast<size_t>(Nkv)) : 0u;
    const size_t need_ks = 2u * ks_one;

    sycl::ext::oneapi::bfloat16* dP = nullptr;
    float* dSX = nullptr;
    float* dKS = nullptr;
    xmx_scratch_pool().acquire(q, need_p, need_sx, dP, dSX, need_ks, &dKS);
    if (!reuse_p || HAS_DMIN || (A_PARTS != 1 && WType != GGML_BF16)) {
        launch_xmx_split_x<A_PARTS>(q, X, dP, HAS_DMIN ? dSX : nullptr, M, Mpad, K);
    }

    const size_t row_bytes = ggml_row_bytes(WType, K);
    const int gm = Mpad / M_TILE;
    // Q projection
    if (!try_launch_esimd_xmx_q8p_fp16<WType, MT, NSG_Q, false, FORCE_FP16>(q, Wq, dP, Yq, nullptr, Nq, K, M, Mpad, false, 1) &&
        !try_launch_esimd_xmx_bf16<WType, MT, NSG_Q, false>(q, Wq, dP, Yq, nullptr, plane, Nq, K, M, Mpad, false, 1)) {
        const int gn_q = (Nq + NSG_Q * 16 - 1) / (NSG_Q * 16);
        prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> c_slm(NSG_Q * KTypeQ::SLM_PER_SG, h);
            h.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(gn_q), static_cast<size_t>(gm) * NSG_Q * SG),
                                  sycl::range<2>(1, NSG_Q * SG)),
                KTypeQ{
                    Wq, dP, dSX, Yq, nullptr, row_bytes, plane, Nq, K, M, Mpad, false, c_slm, gn_q, 1
                }
            );
        }));
    }
    // K & V projections
    const int gn_kv = (Nkv + NSG_KV * 16 - 1) / (NSG_KV * 16);
    if (ks_kv > 1) {
        using KTypeKV = XmxExactGemmKernel<WType, MT, NSG_KV, true, FORCE_FP16>;
        float* dKS_k = dKS;
        float* dKS_v = dKS + ks_one;
        auto submit_kv = [&](const uint8_t* W, float* out_ks) {
            if (try_launch_esimd_xmx_q8p_fp16<WType, MT, NSG_KV, true, FORCE_FP16>(q, W, dP, out_ks, nullptr, Nkv, K, M, Mpad, false, ks_kv)) return;
            if (try_launch_esimd_xmx_bf16<WType, MT, NSG_KV, true>(q, W, dP, out_ks, nullptr, plane, Nkv, K, M, Mpad, false, ks_kv)) return;
            prof_emit(q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> c_slm(NSG_KV * KTypeKV::SLM_PER_SG, h);
                h.parallel_for(
                    sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(gn_kv) * static_cast<size_t>(ks_kv),
                                                     static_cast<size_t>(gm) * NSG_KV * SG),
                                      sycl::range<2>(1, NSG_KV * SG)),
                    KTypeKV{
                        W, dP, dSX, out_ks, nullptr, row_bytes, plane, Nkv, K, M, Mpad, false, c_slm, gn_kv, ks_kv
                    }
                );
            }));
        };
        submit_kv(Wk, dKS_k);
        submit_kv(Wv, dKS_v);
        const size_t total = static_cast<size_t>(M) * static_cast<size_t>(Nkv);
        constexpr size_t WG = 256;
        const size_t glob = ((total + WG - 1) / WG) * WG;
        prof_emit(q.parallel_for(sycl::nd_range<1>(glob, WG), [=](sycl::nd_item<1> it) {
            const size_t idx = it.get_global_id(0);
            if (idx >= total) return;
            float ak = dKS_k[idx];
            float av = dKS_v[idx];
            for (int ks = 1; ks < ks_kv; ++ks) {
                ak += dKS_k[static_cast<size_t>(ks) * total + idx];
                av += dKS_v[static_cast<size_t>(ks) * total + idx];
            }
            Yk[idx] = ak;
            Yv[idx] = av;
        }));
    } else {
        using KTypeKV = XmxExactGemmKernel<WType, MT, NSG_KV, false, FORCE_FP16>;
        auto submit_kv = [&](const uint8_t* W, float* Y_out) {
            if (try_launch_esimd_xmx_q8p_fp16<WType, MT, NSG_KV, false, FORCE_FP16>(q, W, dP, Y_out, nullptr, Nkv, K, M, Mpad, false, 1)) return;
            if (try_launch_esimd_xmx_bf16<WType, MT, NSG_KV, false>(q, W, dP, Y_out, nullptr, plane, Nkv, K, M, Mpad, false, 1)) return;
            prof_emit(q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> c_slm(NSG_KV * KTypeKV::SLM_PER_SG, h);
                h.parallel_for(
                    sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(gn_kv), static_cast<size_t>(gm) * NSG_KV * SG),
                                      sycl::range<2>(1, NSG_KV * SG)),
                    KTypeKV{
                        W, dP, dSX, Y_out, nullptr, row_bytes, plane, Nkv, K, M, Mpad, false, c_slm, gn_kv, 1
                    }
                );
            }));
        };
        submit_kv(Wk, Yk);
        submit_kv(Wv, Yv);
    }
}

inline void launch_qkv_xmx_shared(
    sycl::queue& q, uint32_t wtype,
    const uint8_t* Wq, const uint8_t* Wk, const uint8_t* Wv,
    const float* X, float* Yq, float* Yk, float* Yv,
    int Nq, int Nkv, int K, int M,
    bool reuse_p = false,
    bool allow_fp16 = true
) {
    auto run = [&](auto tag) {
        constexpr uint32_t T = decltype(tag)::value;
        const int blk_min = (T == GGML_Q5_K) ? 256 : 64;
        const int ks_kv = (M < 64 && Nkv <= 512 && K >= 2048 && (K % (8 * blk_min) == 0)) ? 8
                        : ((M < 64 && Nkv <= 512 && K >= 1024 && (K % (4 * blk_min) == 0)) ? 4 : 1);
        if (allow_fp16 && M >= 64)      launch_qkv_xmx_shared_typed<T, 4, 8, 4, true>(q, Wq, Wk, Wv, X, Yq, Yk, Yv, Nq, Nkv, K, M, 1, reuse_p);
        else if (allow_fp16 && M >= 33) launch_qkv_xmx_shared_typed<T, 4, 8, 4, true>(q, Wq, Wk, Wv, X, Yq, Yk, Yv, Nq, Nkv, K, M, ks_kv, reuse_p);
        else if (M >= 32)               launch_qkv_xmx_shared_typed<T, 4, 4, 2, false>(q, Wq, Wk, Wv, X, Yq, Yk, Yv, Nq, Nkv, K, M, ks_kv);
        else if (M >= 16)               launch_qkv_xmx_shared_typed<T, 2, 4, 2, false>(q, Wq, Wk, Wv, X, Yq, Yk, Yv, Nq, Nkv, K, M, ks_kv);
        else                            launch_qkv_xmx_shared_typed<T, 1, 4, 2, false>(q, Wq, Wk, Wv, X, Yq, Yk, Yv, Nq, Nkv, K, M, ks_kv);
    };
    if (wtype == GGML_Q8_0_P)    run(std::integral_constant<uint32_t, GGML_Q8_0_P>{});
    else if (wtype == GGML_Q8_0) run(std::integral_constant<uint32_t, GGML_Q8_0>{});
    else if (wtype == GGML_BF16) run(std::integral_constant<uint32_t, GGML_BF16>{});
    else                         run(std::integral_constant<uint32_t, GGML_Q5_K>{});
}

template <uint32_t WType, int MT, int NSG = 2, bool FORCE_FP16 = false>
inline void launch_gdn_beta_alpha_xmx_typed(
    sycl::queue& q,
    const uint8_t* W_ba, const float* X,
    const float* dt_bias, const float* ssm_a,
    float* beta_out, float* g_out,
    int hv_local, int K, int M, int k_splits,
    bool reuse_p = false
) {
    using KType = XmxExactGemmKernel<WType, MT, NSG, true, FORCE_FP16>;
    constexpr int SG        = KType::SG;
    constexpr int M_TILE    = KType::M_TILE;
    constexpr int A_PARTS   = KType::A_PARTS;
    const int N = 2 * hv_local;
    const int Mpad = ((M + M_TILE - 1) / M_TILE) * M_TILE;
    const size_t plane = static_cast<size_t>(Mpad) * K;
    const size_t need_p  = static_cast<size_t>(A_PARTS) * plane;
    const size_t need_ks = static_cast<size_t>(k_splits) * static_cast<size_t>(M) * static_cast<size_t>(N);

    sycl::ext::oneapi::bfloat16* dP = nullptr;
    float* dSX = nullptr;
    float* dKS = nullptr;
    xmx_scratch_pool().acquire(q, need_p, 0, dP, dSX, need_ks, &dKS);
    if (!reuse_p || (A_PARTS != 1 && WType != GGML_BF16)) {
        launch_xmx_split_x<A_PARTS>(q, X, dP, nullptr, M, Mpad, K);
    }

    if (!try_launch_esimd_xmx_q8p_fp16<WType, MT, NSG, true, FORCE_FP16>(q, W_ba, dP, dKS, nullptr, N, K, M, Mpad, false, k_splits) &&
        !try_launch_esimd_xmx_bf16<WType, MT, NSG, true>(q, W_ba, dP, dKS, nullptr, plane, N, K, M, Mpad, false, k_splits)) {
        const size_t row_bytes = ggml_row_bytes(WType, K);
        const int gm = Mpad / M_TILE;
        const int gn = (N + NSG * 16 - 1) / (NSG * 16);
        prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> c_slm(NSG * KType::SLM_PER_SG, h);
            h.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(gn) * static_cast<size_t>(k_splits),
                                                 static_cast<size_t>(gm) * NSG * SG),
                                  sycl::range<2>(1, NSG * SG)),
                KType{
                    W_ba, dP, dSX, dKS, nullptr, row_bytes, plane, N, K, M, Mpad, false, c_slm, gn, k_splits
                }
            );
        }));
    }

    const size_t total = static_cast<size_t>(M) * static_cast<size_t>(N);
    constexpr size_t WG = 256;
    const size_t glob = ((total + WG - 1) / WG) * WG;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, WG), [=](sycl::nd_item<1> it) {
        const size_t idx = it.get_global_id(0);
        if (idx >= total) return;
        float tot = dKS[idx];
        for (int ks = 1; ks < k_splits; ++ks) {
            tot += dKS[static_cast<size_t>(ks) * total + idx];
        }
        const size_t m = idx / static_cast<size_t>(N);
        const int col = static_cast<int>(idx % static_cast<size_t>(N));
        if (col < hv_local) {
            beta_out[m * static_cast<size_t>(hv_local) + static_cast<size_t>(col)] = 1.0f / (1.0f + sycl::exp(-tot));
        } else {
            const int h_idx = col - hv_local;
            const float a = tot + dt_bias[h_idx];
            const float sp = (a > 20.0f) ? a : sycl::log1p(sycl::exp(a));
            g_out[m * static_cast<size_t>(hv_local) + static_cast<size_t>(h_idx)] = sp * ssm_a[h_idx];
        }
    }));
}

inline void launch_gdn_beta_alpha_xmx(
    sycl::queue& q, uint32_t wtype,
    const uint8_t* W_ba, const float* X,
    const float* dt_bias, const float* ssm_a,
    float* beta_out, float* g_out,
    int hv_local, int K, int M,
    bool reuse_p = false
) {
    auto run = [&](auto tag) {
        constexpr uint32_t T = decltype(tag)::value;
        const int ks = (K >= 2048) ? 8 : 4;
        if (M >= 33)      launch_gdn_beta_alpha_xmx_typed<T, 2, 2, false>(q, W_ba, X, dt_bias, ssm_a, beta_out, g_out, hv_local, K, M, ks, reuse_p);
        else if (M >= 32) launch_gdn_beta_alpha_xmx_typed<T, 4, 2, false>(q, W_ba, X, dt_bias, ssm_a, beta_out, g_out, hv_local, K, M, ks);
        else if (M >= 16) launch_gdn_beta_alpha_xmx_typed<T, 2, 2, false>(q, W_ba, X, dt_bias, ssm_a, beta_out, g_out, hv_local, K, M, ks);
        else              launch_gdn_beta_alpha_xmx_typed<T, 1, 2, false>(q, W_ba, X, dt_bias, ssm_a, beta_out, g_out, hv_local, K, M, ks);
    };
    if (wtype == GGML_Q8_0_P)    run(std::integral_constant<uint32_t, GGML_Q8_0_P>{});
    else if (wtype == GGML_BF16) run(std::integral_constant<uint32_t, GGML_BF16>{});
    else                         run(std::integral_constant<uint32_t, GGML_Q8_0>{});
}

// -----------------------------------------------------------------------------
// 4. Batched SIMD16 Weight-Reusing GEMM (M > 1 fallback & K-quants)
// -----------------------------------------------------------------------------
// Keep the FP32 reduction order identical for decode and prefill. In particular
// Q2_K applies its own minimum to each 16 weights before the dot product.
template <uint32_t WType, int MAX_M>
    requires (WType == GGML_Q2_K || WType == GGML_Q3_K)
inline void launch_gemm_typed(
    sycl::queue& q, const uint8_t* W, const float* X, float* Y,
    int N, int K, int M, const float* bias = nullptr, bool add_to_y = false
) {
    static_assert(MAX_M >= 1 && MAX_M <= 8);
    if constexpr (MAX_M == 1) {
        launch_gemv_mr<WType, 1, 1>(q, W, X, Y, N, K, bias, add_to_y);
    } else {
        with_rows_1to8(M, [&](auto rows) {
            launch_gemv_mr<WType, decltype(rows)::value, 1>(q, W, X, Y, N, K, bias, add_to_y);
        });
    }
}

#ifdef B70_XE_LPG
// Full SIMD tiles can share a submission. A constant loop bound keeps the
// eight accumulators register-indexable even with Windows driver JIT.
template <uint32_t WType, int MAX_M, bool FullTiles = false>
    requires (WType != GGML_Q2_K && WType != GGML_Q3_K)
#else
template <uint32_t WType, int MAX_M>
#endif
inline void launch_gemm_typed(
    sycl::queue& q,
    const uint8_t* W, const float* X, float* Y,
    int N, int K, int M,
    const float* bias = nullptr,
    bool add_to_y = false
) {
    if constexpr (MAX_M == 1) {
        if constexpr (WType == GGML_Q4_K || WType == GGML_Q5_K || WType == GGML_IQ4_XS || WType == GGML_Q6_K) {
            launch_gemv_m1_slm_r2<WType>(q, W, X, Y, N, K, bias, add_to_y);
        } else {
            launch_gemv_m1_r4<WType>(q, W, X, Y, N, K, bias, add_to_y);
        }
        return;
    }

    const size_t row_bytes = ggml_row_bytes(WType, K);
    const int n_blocks = K / static_cast<int>(ggml_block_elems(WType));
    const int num_wgs = (N + B70_WG_ROWS - 1) / B70_WG_ROWS;

#ifdef B70_XE_LPG
    const int rows = M;
    const float* input = X;
    float* output = Y;
    const int tiles = FullTiles ? rows / MAX_M : 1;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(size_t(tiles) * num_wgs * B70_WG_ROWS * B70_SG, B70_WG_ROWS * B70_SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(B70_SG)]] {
            const int group = int(it.get_group(0));
            const int tile = FullTiles ? group / num_wgs : 0;
            const int M = FullTiles ? MAX_M : rows;
            const float* X = input + size_t(tile) * MAX_M * K;
            float* Y = output + size_t(tile) * MAX_M * N;
            auto sg = it.get_sub_group();
            int lane = int(sg.get_local_linear_id());
            int row = (group - tile * num_wgs) * B70_WG_ROWS + int(sg.get_group_linear_id());
#else
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(num_wgs * B70_WG_ROWS * B70_SG, B70_WG_ROWS * B70_SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(B70_SG)]] {
            auto sg = it.get_sub_group();
            int sg_id = static_cast<int>(sg.get_group_linear_id());
            int lane  = static_cast<int>(sg.get_local_linear_id());
            int row   = static_cast<int>(it.get_group(0)) * B70_WG_ROWS + sg_id;
#endif
            if (row >= N) return;

            const uint8_t* wrow = W + static_cast<size_t>(row) * row_bytes;
            float acc[MAX_M];
            #pragma unroll
            for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

            if constexpr (WType == GGML_Q8_0) {
                for (int b = 0; b < n_blocks; ++b) {
                    const uint8_t* blk = wrow + static_cast<size_t>(b) * 34;
                    float d = f16_bits_to_f32(rd_u16(blk));
                    const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                    float w0 = static_cast<float>(qs[lane]), w1 = static_cast<float>(qs[lane + 16]);
                    int k0 = b * 32 + lane;
                    for (int m = 0; m < M; ++m) {
                        const float* xm = X + static_cast<size_t>(m) * K + k0;
                        acc[m] = mac(acc[m], d, w0 * xm[0] + w1 * xm[16]);
                    }
                }
            } else if constexpr (WType == GGML_Q4_0) {
                for (int b = 0; b < n_blocks; ++b) {
                    const uint8_t* blk = wrow + static_cast<size_t>(b) * 18;
                    float d = f16_bits_to_f32(rd_u16(blk));
                    uint8_t v = blk[2 + lane];
                    float w0 = static_cast<float>(static_cast<int>(v & 0x0F) - 8);
                    float w1 = static_cast<float>(static_cast<int>(v >> 4)   - 8);
                    int k0 = b * 32 + lane;
                    for (int m = 0; m < M; ++m) {
                        const float* xm = X + static_cast<size_t>(m) * K + k0;
                        acc[m] = mac(acc[m], d, w0 * xm[0] + w1 * xm[16]);
                    }
                }
            } else if constexpr (WType == GGML_Q5_0) {
                for (int b = 0; b < n_blocks; ++b) {
                    const uint8_t* blk = wrow + static_cast<size_t>(b) * 22;
                    float d = f16_bits_to_f32(rd_u16(blk));
                    uint32_t qh = static_cast<uint32_t>(blk[2]) | (static_cast<uint32_t>(blk[3]) << 8)
                                | (static_cast<uint32_t>(blk[4]) << 16) | (static_cast<uint32_t>(blk[5]) << 24);
                    uint8_t v = blk[6 + lane];
                    float w0 = static_cast<float>(((v & 0x0F) | static_cast<int>(((qh >> lane) << 4) & 0x10u)) - 16);
                    float w1 = static_cast<float>(((v >> 4)   | static_cast<int>((qh >> (lane + 12)) & 0x10u)) - 16);
                    int k0 = b * 32 + lane;
                    for (int m = 0; m < M; ++m) {
                        const float* xm = X + static_cast<size_t>(m) * K + k0;
                        acc[m] = mac(acc[m], d, w0 * xm[0] + w1 * xm[16]);
                    }
                }
            } else if constexpr (WType == GGML_IQ4_NL) {
                for (int b = 0; b < n_blocks; ++b) {
                    const uint8_t* blk = wrow + static_cast<size_t>(b) * 18;
                    float d = f16_bits_to_f32(rd_u16(blk));
                    uint8_t v = blk[2 + lane];
                    float w0 = iq4nl_val(v & 0x0F), w1 = iq4nl_val(v >> 4);
                    int k0 = b * 32 + lane;
                    for (int m = 0; m < M; ++m) {
                        const float* xm = X + static_cast<size_t>(m) * K + k0;
                        acc[m] = mac(acc[m], d, w0 * xm[0] + w1 * xm[16]);
                    }
                }
            } else if constexpr (WType == GGML_NVFP4) {
                int s0 = (lane >> 3), j = (lane & 7);
                for (int b = 0; b < n_blocks; ++b) {
                    const uint8_t* blk = wrow + static_cast<size_t>(b) * 36;
                    float d0 = ue4m3_to_f32(blk[s0]), d1 = ue4m3_to_f32(blk[s0 + 2]);
                    uint8_t q0 = blk[4 + s0 * 8 + j], q1 = blk[4 + (s0 + 2) * 8 + j];
                    float wa0 = nvfp4_val(q0 & 0x0F), wb0 = nvfp4_val(q0 >> 4);
                    float wa1 = nvfp4_val(q1 & 0x0F), wb1 = nvfp4_val(q1 >> 4);
                    int kb = b * 64;
                    for (int m = 0; m < M; ++m) {
                        const float* xm = X + static_cast<size_t>(m) * K + kb;
                        acc[m] = mac(acc[m], d0, wa0 * xm[s0 * 16 + j] + wb0 * xm[s0 * 16 + 8 + j]);
                        acc[m] = mac(acc[m], d1, wa1 * xm[(s0 + 2) * 16 + j] + wb1 * xm[(s0 + 2) * 16 + 8 + j]);
                    }
                }
            } else if constexpr (WType == GGML_MXFP4) {
                // Wave-22Y: launch_gemv_m1_r4<MXFP4>'s lane map and per-row FP32 order (one mac per block, then the
                // sub-group reduce), so a row's bits do not depend on the M of this chunk.
                for (int b = 0; b < n_blocks; ++b) {
                    const uint8_t* blk = wrow + static_cast<size_t>(b) * 17;
                    const float d = ggml_elem::e8m0_half(blk[0]);
                    const uint32_t v = blk[1 + lane];
                    const float w0 = ggml_elem::mxfp4_code(v & 15u), w1 = ggml_elem::mxfp4_code(v >> 4);
                    int k0 = b * 32 + lane;
                    for (int m = 0; m < M; ++m) {
                        const float* xm = X + static_cast<size_t>(m) * K + k0;
                        acc[m] = mac(acc[m], d, w0 * xm[0] + w1 * xm[16]);
                    }
                }
            } else if constexpr (WType == GGML_Q4_K) {
                for (int b = 0; b < n_blocks; ++b) {
                    const uint32_t* hdr = reinterpret_cast<const uint32_t*>(wrow + static_cast<size_t>(b) * 144);
                    uint32_t h0 = hdr[0], s0 = hdr[1], s1 = hdr[2], s2 = hdr[3];
                    float d = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
                    float dmin = f16_bits_to_f32(static_cast<uint16_t>(h0 >> 16));
                    const uint8_t* q = reinterpret_cast<const uint8_t*>(hdr + 4);
                    int k_base = b * 256;
                    #pragma unroll
                    for (int grp = 0; grp < 4; ++grp) {
                        uint32_t sc0, m0, sc1, m1;
                        if (grp < 2) {
                            int sh = grp * 16;
                            sc0 = (s0 >> (sh + 0)) & 63u; m0 = (s1 >> (sh + 0)) & 63u;
                            sc1 = (s0 >> (sh + 8)) & 63u; m1 = (s1 >> (sh + 8)) & 63u;
                        } else {
                            int sh = (grp - 2) * 16;
                            uint32_t b0s = (s2 >> (sh + 0)) & 0xFFu, b1s = (s2 >> (sh + 8)) & 0xFFu;
                            sc0 = (b0s & 0xFu) | (((s0 >> (sh + 0)) & 0xC0u) >> 2);
                            m0  = (b0s >> 4)   | (((s1 >> (sh + 0)) & 0xC0u) >> 2);
                            sc1 = (b1s & 0xFu) | (((s0 >> (sh + 8)) & 0xC0u) >> 2);
                            m1  = (b1s >> 4)   | (((s1 >> (sh + 8)) & 0xC0u) >> 2);
                        }
                        float d1 = d * static_cast<float>(sc0), dm1 = dmin * static_cast<float>(m0);
                        float d2 = d * static_cast<float>(sc1), dm2 = dmin * static_cast<float>(m1);
                        uint8_t b0 = q[grp * 32 + lane], b1 = q[grp * 32 + lane + 16];
                        float w0l = static_cast<float>(b0 & 0x0F), w1l = static_cast<float>(b1 & 0x0F);
                        float w0h = static_cast<float>(b0 >> 4),   w1h = static_cast<float>(b1 >> 4);
                        int k0 = k_base + grp * 64 + lane;
                        for (int m = 0; m < M; ++m) {
                            const float* xm = X + static_cast<size_t>(m) * K + k0;
                            float x0 = xm[0], x1 = xm[16], x2 = xm[32], x3 = xm[48];
                            acc[m] += d1 * (w0l * x0 + w1l * x1) - dm1 * (x0 + x1)
                                    + d2 * (w0h * x2 + w1h * x3) - dm2 * (x2 + x3);
                        }
                    }
                }
            } else if constexpr (WType == GGML_Q5_K) {
                for (int b = 0; b < n_blocks; ++b) {
                    const uint32_t* hdr = reinterpret_cast<const uint32_t*>(wrow + static_cast<size_t>(b) * 176);
                    uint32_t h0 = hdr[0], s0 = hdr[1], s1 = hdr[2], s2 = hdr[3];
                    float d = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
                    float dmin = f16_bits_to_f32(static_cast<uint16_t>(h0 >> 16));
                    const uint8_t* qh = reinterpret_cast<const uint8_t*>(hdr + 4), *ql = qh + 32;
                    uint8_t h0b = qh[lane], h1b = qh[lane + 16];
                    int k_base = b * 256;
                    #pragma unroll
                    for (int grp = 0; grp < 4; ++grp) {
                        uint32_t sc0, m0, sc1, m1;
                        if (grp < 2) {
                            int sh = grp * 16;
                            sc0 = (s0 >> (sh + 0)) & 63u; m0 = (s1 >> (sh + 0)) & 63u;
                            sc1 = (s0 >> (sh + 8)) & 63u; m1 = (s1 >> (sh + 8)) & 63u;
                        } else {
                            int sh = (grp - 2) * 16;
                            uint32_t b0s = (s2 >> (sh + 0)) & 0xFFu, b1s = (s2 >> (sh + 8)) & 0xFFu;
                            sc0 = (b0s & 0xFu) | (((s0 >> (sh + 0)) & 0xC0u) >> 2);
                            m0  = (b0s >> 4)   | (((s1 >> (sh + 0)) & 0xC0u) >> 2);
                            sc1 = (b1s & 0xFu) | (((s0 >> (sh + 8)) & 0xC0u) >> 2);
                            m1  = (b1s >> 4)   | (((s1 >> (sh + 8)) & 0xC0u) >> 2);
                        }
                        float d1 = d * static_cast<float>(sc0), dm1 = dmin * static_cast<float>(m0);
                        float d2 = d * static_cast<float>(sc1), dm2 = dmin * static_cast<float>(m1);
                        uint8_t u1 = static_cast<uint8_t>(1u << (grp * 2)), u2 = static_cast<uint8_t>(2u << (grp * 2));
                        uint8_t b0 = ql[grp * 32 + lane], b1 = ql[grp * 32 + lane + 16];
                        float w0l = static_cast<float>((b0 & 0x0F) + ((h0b & u1) ? 16 : 0));
                        float w1l = static_cast<float>((b1 & 0x0F) + ((h1b & u1) ? 16 : 0));
                        float w0h = static_cast<float>((b0 >> 4)   + ((h0b & u2) ? 16 : 0));
                        float w1h = static_cast<float>((b1 >> 4)   + ((h1b & u2) ? 16 : 0));
                        int k0 = k_base + grp * 64 + lane;
                        for (int m = 0; m < M; ++m) {
                            const float* xm = X + static_cast<size_t>(m) * K + k0;
                            float x0 = xm[0], x1 = xm[16], x2 = xm[32], x3 = xm[48];
                            acc[m] += d1 * (w0l * x0 + w1l * x1) - dm1 * (x0 + x1)
                                    + d2 * (w0h * x2 + w1h * x3) - dm2 * (x2 + x3);
                        }
                    }
                }
            } else if constexpr (WType == GGML_IQ4_XS) {
                for (int b = 0; b < n_blocks; ++b) {
                    const uint32_t* hdr = reinterpret_cast<const uint32_t*>(wrow + static_cast<size_t>(b) * 136);
                    uint32_t h0 = hdr[0], scales_l = hdr[1];
                    float d = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
                    uint32_t scales_h = h0 >> 16;
                    const uint8_t* qs = reinterpret_cast<const uint8_t*>(hdr + 2);
                    int k_base = b * 256;
                    #pragma unroll
                    for (int ib = 0; ib < 8; ++ib) {
                        int ls = static_cast<int>(((scales_l >> (4 * ib)) & 0xFu) | (((scales_h >> (2 * ib)) & 3u) << 4));
                        float dl = d * static_cast<float>(ls - 32);
                        uint8_t v = qs[ib * 16 + lane];
                        float w0 = iq4nl_val(v & 0x0F), w1 = iq4nl_val(v >> 4);
                        int k0 = k_base + ib * 32 + lane;
                        for (int m = 0; m < M; ++m) {
                            const float* xm = X + static_cast<size_t>(m) * K + k0;
                            acc[m] = mac(acc[m], dl, w0 * xm[0] + w1 * xm[16]);
                        }
                    }
                }
            } else if constexpr (WType == GGML_Q6_K) {
                for (int b = 0; b < n_blocks; ++b) {
                    const uint8_t* blk = wrow + static_cast<size_t>(b) * 210;
                    const uint8_t* ql = blk, *qh = blk + 128;
                    const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192);
                    float d = f16_bits_to_f32(rd_u16(blk + 208));
                    int k_base = b * 256;
                    #pragma unroll
                    for (int half_i = 0; half_i < 2; ++half_i) {
                        const uint8_t* ql_h = ql + half_i * 64, *qh_h = qh + half_i * 32;
                        const int8_t*  sc_h = sc + half_i * 8;
                        #pragma unroll
                        for (int p = 0; p < 2; ++p) {
                            int l = p * 16 + lane;
                            uint8_t ql0 = ql_h[l], ql1 = ql_h[l + 32], qhv = qh_h[l];
                            float w1 = d * static_cast<float>(sc_h[p + 0]) * static_cast<float>(static_cast<int>((ql0 & 0xF) | (((qhv >> 0) & 3) << 4)) - 32);
                            float w2 = d * static_cast<float>(sc_h[p + 2]) * static_cast<float>(static_cast<int>((ql1 & 0xF) | (((qhv >> 2) & 3) << 4)) - 32);
                            float w3 = d * static_cast<float>(sc_h[p + 4]) * static_cast<float>(static_cast<int>((ql0 >>  4) | (((qhv >> 4) & 3) << 4)) - 32);
                            float w4 = d * static_cast<float>(sc_h[p + 6]) * static_cast<float>(static_cast<int>((ql1 >>  4) | (((qhv >> 6) & 3) << 4)) - 32);
                            int k0 = k_base + half_i * 128 + l;
                            for (int m = 0; m < M; ++m) {
                                const float* xm = X + static_cast<size_t>(m) * K + k0;
                                acc[m] += w1 * xm[0] + w2 * xm[32] + w3 * xm[64] + w4 * xm[96];
                            }
                        }
                    }
                }
            } else if constexpr (WType == GGML_F16) {
                const uint16_t* wr = reinterpret_cast<const uint16_t*>(wrow);
                for (int k = lane; k < K; k += B70_SG) {
                    float wv = f16_bits_to_f32(wr[k]);
                    for (int m = 0; m < M; ++m) acc[m] = mac(acc[m], wv, X[static_cast<size_t>(m) * K + k]);
                }
            } else if constexpr (WType == GGML_BF16) {
                const uint16_t* wr = reinterpret_cast<const uint16_t*>(wrow);
                for (int k = lane; k < K; k += B70_SG) {
                    float wv = bf16_bits_to_f32(wr[k]);
                    for (int m = 0; m < M; ++m) acc[m] = mac(acc[m], wv, X[static_cast<size_t>(m) * K + k]);
                }
            } else if constexpr (WType == GGML_F32) {
                const float* wr = reinterpret_cast<const float*>(wrow);
                for (int k = lane; k < K; k += B70_SG) {
                    float wv = wr[k];
                    for (int m = 0; m < M; ++m) acc[m] = mac(acc[m], wv, X[static_cast<size_t>(m) * K + k]);
                }
            }

            float bv = bias ? bias[row] : 0.0f;
            for (int m = 0; m < M; ++m) {
                float tot = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                if (lane == 0) {
                    size_t idx = static_cast<size_t>(m) * N + row;
                    if (add_to_y) Y[idx] += tot + bv;
                    else          Y[idx]  = tot + bv;
                }
            }
        }
    ));
}

// -----------------------------------------------------------------------------
// 4b. High-Occupancy K-Parallel Small-N GEMV (1 WG/row x WG_SG SGs, 1 SLM barrier,
//     0 B spill / 0 B private, weight-once across M_CONST in {1..4}) + Qwen4 Fusions
// -----------------------------------------------------------------------------
template <uint32_t WType, int M_CONST>
inline void gemv_kpar_accum_row_q8_0(
    const uint8_t* wrow, const float* X, int K, int n_blocks,
    int sg_id, int lane, int wg_sg, float (&acc)[M_CONST]
) {
    for (int b = sg_id; b < n_blocks; b += wg_sg) {
        const uint8_t* blk = wrow + static_cast<size_t>(b) * 34;
        float d = f16_bits_to_f32(rd_u16(blk));
        const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
        float w0 = static_cast<float>(qs[lane]);
        float w1 = static_cast<float>(qs[lane + 16]);
        int k0 = b * 32 + lane;
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const float* xm = X + static_cast<size_t>(m) * K + k0;
            acc[m] = mac(acc[m], d, w0 * xm[0] + w1 * xm[16]);
        }
    }
}

template <int M_CONST>
inline void gemv_kpar_accum_row_q5_k(
    const uint8_t* wrow, const float* X, int K, int n_blocks,
    int sg_id, int lane, int wg_sg, float (&acc)[M_CONST]
) {
    for (int b = sg_id; b < n_blocks; b += wg_sg) {
        const uint32_t* hdr = reinterpret_cast<const uint32_t*>(wrow + static_cast<size_t>(b) * 176);
        uint32_t h0 = hdr[0], s0 = hdr[1], s1 = hdr[2], s2 = hdr[3];
        float d    = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
        float dmin = f16_bits_to_f32(static_cast<uint16_t>(h0 >> 16));
        const uint8_t* qh = reinterpret_cast<const uint8_t*>(hdr + 4);
        const uint8_t* ql = qh + 32;
        uint8_t h0b = qh[lane], h1b = qh[lane + 16];
        int k_base = b * 256;
        #pragma unroll
        for (int grp = 0; grp < 4; ++grp) {
            uint32_t sc0, m0, sc1, m1;
            if (grp < 2) {
                int sh = grp * 16;
                sc0 = (s0 >> (sh + 0)) & 63u; m0 = (s1 >> (sh + 0)) & 63u;
                sc1 = (s0 >> (sh + 8)) & 63u; m1 = (s1 >> (sh + 8)) & 63u;
            } else {
                int sh = (grp - 2) * 16;
                uint32_t b0s = (s2 >> (sh + 0)) & 0xFFu, b1s = (s2 >> (sh + 8)) & 0xFFu;
                sc0 = (b0s & 0xFu) | (((s0 >> (sh + 0)) & 0xC0u) >> 2);
                m0  = (b0s >> 4)   | (((s1 >> (sh + 0)) & 0xC0u) >> 2);
                sc1 = (b1s & 0xFu) | (((s0 >> (sh + 8)) & 0xC0u) >> 2);
                m1  = (b1s >> 4)   | (((s1 >> (sh + 8)) & 0xC0u) >> 2);
            }
            float d1 = d * static_cast<float>(sc0), dm1 = dmin * static_cast<float>(m0);
            float d2 = d * static_cast<float>(sc1), dm2 = dmin * static_cast<float>(m1);
            uint8_t u1 = static_cast<uint8_t>(1u << (grp * 2)), u2 = static_cast<uint8_t>(2u << (grp * 2));
            uint8_t b0 = ql[grp * 32 + lane], b1 = ql[grp * 32 + lane + 16];
            float w0l = static_cast<float>((b0 & 0x0F) + ((h0b & u1) ? 16 : 0));
            float w1l = static_cast<float>((b1 & 0x0F) + ((h1b & u1) ? 16 : 0));
            float w0h = static_cast<float>((b0 >> 4)   + ((h0b & u2) ? 16 : 0));
            float w1h = static_cast<float>((b1 >> 4)   + ((h1b & u2) ? 16 : 0));
            int k0 = k_base + grp * 64 + lane;
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                const float* xm = X + static_cast<size_t>(m) * K + k0;
                float x0 = xm[0], x1 = xm[16], x2 = xm[32], x3 = xm[48];
                acc[m] += d1 * (w0l * x0 + w1l * x1) - dm1 * (x0 + x1)
                        + d2 * (w0h * x2 + w1h * x3) - dm2 * (x2 + x3);
            }
        }
    }
}

// High-occupancy K-parallel planar Q8_0_P GEMV (grf_size<128>, 64B coalesced uint32_t loads, 0 B spill!)
template <int WG_SG, int M_CONST>
struct GemvKParQ8PKernel {
    const uint8_t* W;
    const float* X;
    float* Y;
    const float* bias;
    int N, K, n_blocks;
    bool add_to_y;
    sycl::local_accessor<float, 1> s_acc;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int row   = static_cast<int>(it.get_group(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int blk_half = lane >> 3;

        const uint8_t* qr = W + static_cast<size_t>(row) * static_cast<size_t>(K);
        const uint16_t* dr = reinterpret_cast<const uint16_t*>(W + static_cast<size_t>(N) * static_cast<size_t>(K))
                           + static_cast<size_t>(row) * static_cast<size_t>(n_blocks);

        float acc[M_CONST];
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

        // Assign contiguous pairs of blocks (64 elems = 2 blocks) per SG for 16-block scale sharing
        const int total_pairs = n_blocks >> 1;
        const int p_per_sg = (total_pairs + WG_SG - 1) / WG_SG;
        const int b_start = (sg_id * p_per_sg) * 2;
        int b_end = b_start + p_per_sg * 2;
        if (b_end > n_blocks) b_end = n_blocks;

        for (int b0 = b_start; b0 < b_end; b0 += 16) {
            const int rem_b = b_end - b0;
            const int lim_b = (rem_b < 16) ? rem_b : 16;
            const float d_vec = (lane < lim_b) ? f16_bits_to_f32(dr[b0 + lane]) : 0.0f;
            for (int bi = 0; bi < lim_b; bi += 2) {
                const int k_off = (b0 + bi) * 32 + lane * 4;
                const uint32_t q4 = *reinterpret_cast<const uint32_t*>(qr + k_off);
                const float d = sycl::select_from_group(sg, d_vec, static_cast<uint32_t>(bi + blk_half));
                const float w0 = static_cast<float>(static_cast<int8_t>( q4        & 0xFFu));
                const float w1 = static_cast<float>(static_cast<int8_t>((q4 >>  8) & 0xFFu));
                const float w2 = static_cast<float>(static_cast<int8_t>((q4 >> 16) & 0xFFu));
                const float w3 = static_cast<float>(static_cast<int8_t>((q4 >> 24) & 0xFFu));
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    const sycl::float4 xv = *reinterpret_cast<const sycl::float4*>(X + static_cast<size_t>(m) * K + k_off);
                    const float dot4 = mac(mac(mac(w0 * xv.x(), w1, xv.y()), w2, xv.z()), w3, xv.w());
                    acc[m] = mac(acc[m], d, dot4);
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const float sg_sum = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
            if (lane == 0) s_acc[m * WG_SG + sg_id] = sg_sum;
        }
        it.barrier(sycl::access::fence_space::local_space);

        if (sg_id == 0) {
            const float bv = bias ? bias[row] : 0.0f;
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                const float v = (lane < WG_SG) ? s_acc[m * WG_SG + lane] : 0.0f;
                const float tot = sycl::reduce_over_group(sg, v, sycl::plus<float>());
                if (lane == 0) {
                    const size_t idx = static_cast<size_t>(m) * N + row;
                    if (add_to_y) Y[idx] += tot + bv;
                    else          Y[idx]  = tot + bv;
                }
            }
        }
    }
};

template <uint32_t WType, int WG_SG, int M_CONST>
inline void launch_gemv_kpar_typed(
    sycl::queue& q,
    const uint8_t* W, const float* X, float* Y,
    int N, int K,
    const float* bias = nullptr,
    bool add_to_y = false
) {
    static_assert(WG_SG <= B70_SG, "WG_SG must be <= 16 for 1-SG final reduction");
    if constexpr (WType == GGML_Q8_0_P) {
        const int n_blocks = K / 32;
        prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> s_acc(M_CONST * WG_SG, h);
            h.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(N) * WG_SG * B70_SG, WG_SG * B70_SG),
                GemvKParQ8PKernel<WG_SG, M_CONST>{W, X, Y, bias, N, K, n_blocks, add_to_y, s_acc}
            );
        }));
        return;
    }
    const size_t row_bytes = ggml_row_bytes(WType, K);
    const int n_blocks = K / static_cast<int>(ggml_block_elems(WType));
    const bool f32_vec4 = (WType == GGML_F32) && ((K & 3) == 0) &&
                          ((reinterpret_cast<uintptr_t>(W) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u);
    const bool bf_vec8  = (WType == GGML_BF16) && ((K & 7) == 0) &&
                          ((reinterpret_cast<uintptr_t>(W) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u);
    const bool bf_vec2  = (WType == GGML_BF16 || WType == GGML_F16) && ((K & 1) == 0) &&
                          ((reinterpret_cast<uintptr_t>(W) & 3u) == 0u);

    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_acc(M_CONST * WG_SG, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(N) * WG_SG * B70_SG, WG_SG * B70_SG),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(B70_SG)]] {
                auto sg = it.get_sub_group();
                const int row   = static_cast<int>(it.get_group(0));
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane  = static_cast<int>(sg.get_local_linear_id());
                const int tid   = sg_id * B70_SG + lane;
                const uint8_t* wrow = W + static_cast<size_t>(row) * row_bytes;

                float acc[M_CONST];
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

                if constexpr (WType == GGML_Q8_0) {
                    gemv_kpar_accum_row_q8_0<GGML_Q8_0, M_CONST>(wrow, X, K, n_blocks, sg_id, lane, WG_SG, acc);
                } else if constexpr (WType == GGML_Q5_K) {
                    gemv_kpar_accum_row_q5_k<M_CONST>(wrow, X, K, n_blocks, sg_id, lane, WG_SG, acc);
                } else if constexpr (WType == GGML_F32) {
                    if (f32_vec4) {
                        const int k4 = K >> 2;
                        const sycl::float4* w4 = reinterpret_cast<const sycl::float4*>(wrow);
                        for (int i = tid; i < k4; i += WG_SG * B70_SG) {
                            sycl::float4 wv = w4[i];
                            #pragma unroll
                            for (int m = 0; m < M_CONST; ++m) {
                                const sycl::float4* xm4 = reinterpret_cast<const sycl::float4*>(X + static_cast<size_t>(m) * K);
                                sycl::float4 xv = xm4[i];
                                acc[m] += wv.x() * xv.x() + wv.y() * xv.y() + wv.z() * xv.z() + wv.w() * xv.w();
                            }
                        }
                    } else {
                        const float* wp = reinterpret_cast<const float*>(wrow);
                        for (int k = tid; k < K; k += WG_SG * B70_SG) {
                            float wv = wp[k];
                            #pragma unroll
                            for (int m = 0; m < M_CONST; ++m) {
                                acc[m] = mac(acc[m], wv, X[static_cast<size_t>(m) * K + k]);
                            }
                        }
                    }
                } else if constexpr (WType == GGML_BF16 || WType == GGML_F16) {
                    if (bf_vec8) {
                        const int k8 = K >> 3;
                        const sycl::uint4* w8 = reinterpret_cast<const sycl::uint4*>(wrow);
                        for (int p = tid; p < k8; p += WG_SG * B70_SG) {
                            const sycl::uint4 raw = w8[p];
                            const float w0 = bf16_bits_to_f32(static_cast<uint16_t>(raw.x() & 0xFFFFu));
                            const float w1 = bf16_bits_to_f32(static_cast<uint16_t>(raw.x() >> 16));
                            const float w2 = bf16_bits_to_f32(static_cast<uint16_t>(raw.y() & 0xFFFFu));
                            const float w3 = bf16_bits_to_f32(static_cast<uint16_t>(raw.y() >> 16));
                            const float w4 = bf16_bits_to_f32(static_cast<uint16_t>(raw.z() & 0xFFFFu));
                            const float w5 = bf16_bits_to_f32(static_cast<uint16_t>(raw.z() >> 16));
                            const float w6 = bf16_bits_to_f32(static_cast<uint16_t>(raw.w() & 0xFFFFu));
                            const float w7 = bf16_bits_to_f32(static_cast<uint16_t>(raw.w() >> 16));
                            const int k0 = p * 8;
                            #pragma unroll
                            for (int m = 0; m < M_CONST; ++m) {
                                const float* xm = X + static_cast<size_t>(m) * K + k0;
                                const sycl::float4 x0 = *reinterpret_cast<const sycl::float4*>(xm);
                                const sycl::float4 x1 = *reinterpret_cast<const sycl::float4*>(xm + 4);
                                float a = acc[m];
                                a = mac(a, w0, x0.x());
                                a = mac(a, w1, x0.y());
                                a = mac(a, w2, x0.z());
                                a = mac(a, w3, x0.w());
                                a = mac(a, w4, x1.x());
                                a = mac(a, w5, x1.y());
                                a = mac(a, w6, x1.z());
                                a = mac(a, w7, x1.w());
                                acc[m] = a;
                            }
                        }
                    } else if (bf_vec2) {
                        const int k2 = K >> 1;
                        const uint32_t* w2 = reinterpret_cast<const uint32_t*>(wrow);
                        for (int p = tid; p < k2; p += WG_SG * B70_SG) {
                            uint32_t pair = w2[p];
                            float w0, w1;
                            if constexpr (WType == GGML_BF16) {
                                w0 = bf16_bits_to_f32(static_cast<uint16_t>(pair & 0xFFFFu));
                                w1 = bf16_bits_to_f32(static_cast<uint16_t>(pair >> 16));
                            } else {
                                w0 = f16_bits_to_f32(static_cast<uint16_t>(pair & 0xFFFFu));
                                w1 = f16_bits_to_f32(static_cast<uint16_t>(pair >> 16));
                            }
                            int k0 = p * 2;
                            #pragma unroll
                            for (int m = 0; m < M_CONST; ++m) {
                                const float* xm = X + static_cast<size_t>(m) * K + k0;
                                acc[m] += w0 * xm[0] + w1 * xm[1];
                            }
                        }
                    } else {
                        const uint16_t* wp = reinterpret_cast<const uint16_t*>(wrow);
                        for (int k = tid; k < K; k += WG_SG * B70_SG) {
                            float wv = (WType == GGML_BF16) ? bf16_bits_to_f32(wp[k]) : f16_bits_to_f32(wp[k]);
                            #pragma unroll
                            for (int m = 0; m < M_CONST; ++m) {
                                acc[m] = mac(acc[m], wv, X[static_cast<size_t>(m) * K + k]);
                            }
                        }
                    }
                }

                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    float sg_sum = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                    if (lane == 0) s_acc[m * WG_SG + sg_id] = sg_sum;
                }
                it.barrier(sycl::access::fence_space::local_space);

                if (sg_id == 0) {
                    float bv = bias ? bias[row] : 0.0f;
                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) {
                        float v = (lane < WG_SG) ? s_acc[m * WG_SG + lane] : 0.0f;
                        float tot = sycl::reduce_over_group(sg, v, sycl::plus<float>());
                        if (lane == 0) {
                            size_t idx = static_cast<size_t>(m) * N + row;
                            if (add_to_y) Y[idx] += tot + bv;
                            else          Y[idx]  = tot + bv;
                        }
                    }
                }
            }
        );
    }));
}

template <uint32_t WType, int R, int WG_SG, int M_CONST>
inline void launch_gemv_kpar_f32_bf16_rx(
    sycl::queue& q,
    const uint8_t* W, const float* X, float* Y,
    int N, int K,
    const float* bias = nullptr,
    bool add_to_y = false
) {
    static_assert(WType == GGML_F32 || WType == GGML_BF16, "Expected GGML_F32 or GGML_BF16");
    static_assert(WG_SG <= B70_SG, "WG_SG must be <= 16");
    const size_t row_bytes = (WType == GGML_F32)
        ? (static_cast<size_t>(K) * sizeof(float))
        : (static_cast<size_t>(K) * sizeof(uint16_t));
    const int k4 = K >> 2;
    const int num_wgs = (N + R - 1) / R;

    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_acc(R * M_CONST * WG_SG, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(num_wgs) * WG_SG * B70_SG, WG_SG * B70_SG),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(B70_SG)]] {
                auto sg = it.get_sub_group();
                const int row0  = static_cast<int>(it.get_group(0)) * R;
                const int sg_id = static_cast<int>(sg.get_group_linear_id());
                const int lane  = static_cast<int>(sg.get_local_linear_id());
                const int tid   = sg_id * B70_SG + lane;

                int n_act = N - row0;
                if (n_act > R) n_act = R;
                const uint8_t* wrow[R];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int rr = (r < n_act) ? (row0 + r) : row0;
                    wrow[r] = W + static_cast<size_t>(rr) * row_bytes;
                }

                float acc[R][M_CONST];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) acc[r][m] = 0.0f;
                }

                for (int i = tid; i < k4; i += WG_SG * B70_SG) {
                    sycl::float4 xv[M_CONST];
                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) {
                        const sycl::float4* xm4 = reinterpret_cast<const sycl::float4*>(X + static_cast<size_t>(m) * K);
                        xv[m] = xm4[i];
                    }
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        if constexpr (WType == GGML_F32) {
                            const sycl::float4* w4 = reinterpret_cast<const sycl::float4*>(wrow[r]);
                            sycl::float4 wv = w4[i];
                            #pragma unroll
                            for (int m = 0; m < M_CONST; ++m) {
                                acc[r][m] += wv.x() * xv[m].x() + wv.y() * xv[m].y()
                                           + wv.z() * xv[m].z() + wv.w() * xv[m].w();
                            }
                        } else {
                            // 8B coalesced load = 4 BF16 weights -> exact 4-wide FP32 summation order (0-ULP vs F32!)
                            const sycl::uint2* w2 = reinterpret_cast<const sycl::uint2*>(wrow[r]);
                            sycl::uint2 p4 = w2[i];
                            const float w0 = bf16_bits_to_f32(static_cast<uint16_t>(p4.x() & 0xFFFFu));
                            const float w1 = bf16_bits_to_f32(static_cast<uint16_t>(p4.x() >> 16));
                            const float w2v = bf16_bits_to_f32(static_cast<uint16_t>(p4.y() & 0xFFFFu));
                            const float w3 = bf16_bits_to_f32(static_cast<uint16_t>(p4.y() >> 16));
                            #pragma unroll
                            for (int m = 0; m < M_CONST; ++m) {
                                acc[r][m] += w0 * xv[m].x() + w1 * xv[m].y()
                                           + w2v * xv[m].z() + w3 * xv[m].w();
                            }
                        }
                    }
                }

                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) {
                        float sg_sum = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>());
                        if (lane == 0) s_acc[(r * M_CONST + m) * WG_SG + sg_id] = sg_sum;
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);

                if (sg_id == 0) {
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        if (r < n_act) {
                            int row = row0 + r;
                            float bv = bias ? bias[row] : 0.0f;
                            #pragma unroll
                            for (int m = 0; m < M_CONST; ++m) {
                                float v = (lane < WG_SG) ? s_acc[(r * M_CONST + m) * WG_SG + lane] : 0.0f;
                                float tot = sycl::reduce_over_group(sg, v, sycl::plus<float>());
                                if (lane == 0) {
                                    size_t idx = static_cast<size_t>(m) * N + row;
                                    if (add_to_y) Y[idx] += tot + bv;
                                    else          Y[idx]  = tot + bv;
                                }
                            }
                        }
                    }
                }
            }
        );
    }));
}

// High-BW ESIMD K-Parallel Planar Q8_0_P Decode GEMV (grf_size<128>, 0 B spill, 128B LSC bursts!)
// The K-split depends on WG_TH only and each row's partials are summed in
// thread order, so the per-row bits do not depend on M_CONST. Wave-8C adds
// verify-only M_CONST = 5..8: PW = 8 partial lanes per thread (32 B SLM slot,
// byte offsets) and the wide GRF; M_CONST <= 4 keeps the 16 B slot.
template <int WG_TH, int M_CONST>
struct GemvKParQ8PEsimdKernel {
    static_assert(M_CONST >= 1 && M_CONST <= 8, "GemvKParQ8PEsimdKernel: M_CONST 1..8");
    static constexpr int PW = (M_CONST <= 4) ? 4 : 8;
    const uint8_t* W;
    const float* X;
    float* Y;
    const float* bias;
    int N, K, n_blocks;
    bool add_to_y;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<::b70::verify_wide_grf(M_CONST, 4)>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<16>};
        es::slm_init<WG_TH * PW * 4>();

        const int row = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_id(0));
        const int b_per_th = n_blocks / WG_TH;
        const int b_start  = tid * b_per_th;
        const int b_end    = b_start + b_per_th;

        const uint8_t* qr = W + static_cast<size_t>(row) * static_cast<size_t>(K);
        const uint16_t* dr = reinterpret_cast<const uint16_t*>(W + static_cast<size_t>(N) * static_cast<size_t>(K))
                           + static_cast<size_t>(row) * static_cast<size_t>(n_blocks);

        es::simd<float, 32> acc[M_CONST];
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

        for (int b0 = b_start; b0 < b_end; b0 += 8) {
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
                    for (int m = 0; m < M_CONST; ++m) {
                        const es::simd<float, 32> xf = es::block_load<float, 32>(X + static_cast<size_t>(m) * K + k_off, al);
                        acc[m] += wfd * xf;
                    }
                }
            }
        }

        es::simd<float, PW> part = 0.0f;
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) part[m] = es::reduce<float>(acc[m], std::plus<>{});
        es::slm_block_store<float, PW>(static_cast<uint32_t>(tid * PW * 4), part);
        es::barrier();

        if (tid == 0) {
            es::simd<float, PW> tot = es::slm_block_load<float, PW>(0u);
            #pragma unroll
            for (int t = 1; t < WG_TH; ++t) {
                tot += es::slm_block_load<float, PW>(static_cast<uint32_t>(t * PW * 4));
            }
            const float bv = bias ? bias[row] : 0.0f;
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(row);
                const float val = tot[m] + bv;
                if (add_to_y) Y[idx] += val;
                else          Y[idx]  = val;
            }
        }
    }
};

template <int WG_TH, int M_CONST>
inline void launch_gemv_kpar_q8p_esimd(
    sycl::queue& q, const uint8_t* W, const float* X, float* Y,
    int N, int K, const float* bias = nullptr, bool add_to_y = false
) {
    const int n_blocks = K / 32;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(N) * WG_TH, WG_TH),
        GemvKParQ8PEsimdKernel<WG_TH, M_CONST>{W, X, Y, bias, N, K, n_blocks, add_to_y}
    ));
}

// High-BW ESIMD K-Parallel F32 Decode GEMV (grf_size<128>, 0 B spill, R=1/2, 256B LSC bursts for MoE router!)
template <int WG_TH, int M_CONST, int R = 1>
struct GemvKParF32EsimdKernel {
    static_assert(M_CONST >= 1 && M_CONST <= 8, "GemvKParF32EsimdKernel: M_CONST 1..8");
    static constexpr int PW = (M_CONST <= 4) ? 4 : 8;  // partial lanes per (thread,row) SLM slot
    const float* W;
    const float* X;
    float* Y;
    const float* bias;
    int N, K;
    bool add_to_y;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<::b70::verify_wide_grf(M_CONST, 4)>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<16>};
        es::slm_init<WG_TH * R * PW * 4>();

        const int row0 = static_cast<int>(it.get_group(0)) * R;
        const int tid  = static_cast<int>(it.get_local_id(0));
        const int k_per_th = K / WG_TH;
        const int k_start  = tid * k_per_th;
        const int k_end    = k_start + k_per_th;
        const float* wr[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
            wr[r] = W + static_cast<size_t>(rr) * static_cast<size_t>(K);
        }

        es::simd<float, 64> acc[R][M_CONST];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) acc[r][m] = 0.0f;
        }

        for (int k = k_start; k < k_end; k += 64) {
            es::simd<float, 64> wv[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) wv[r] = es::block_load<float, 64>(wr[r] + k, al);
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                const es::simd<float, 64> xv = es::block_load<float, 64>(X + static_cast<size_t>(m) * K + k, al);
                #pragma unroll
                for (int r = 0; r < R; ++r) acc[r][m] += wv[r] * xv;
            }
        }

        #pragma unroll
        for (int r = 0; r < R; ++r) {
            es::simd<float, PW> part = 0.0f;
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) part[m] = es::reduce<float>(acc[r][m], std::plus<>{});
            es::slm_block_store<float, PW>(static_cast<uint32_t>((tid * R + r) * PW * 4), part);
        }
        es::barrier();

        if (tid < R) {
            const int row = row0 + tid;
            if (row < N) {
                es::simd<float, PW> tot = es::slm_block_load<float, PW>(static_cast<uint32_t>(tid * PW * 4));
                #pragma unroll
                for (int t = 1; t < WG_TH; ++t) {
                    tot += es::slm_block_load<float, PW>(static_cast<uint32_t>((t * R + tid) * PW * 4));
                }
                const float bv = bias ? bias[row] : 0.0f;
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(row);
                    const float val = tot[m] + bv;
                    if (add_to_y) Y[idx] += val;
                    else          Y[idx]  = val;
                }
            }
        }
    }
};

template <int WG_TH, int M_CONST, int R = 1>
inline void launch_gemv_kpar_f32_esimd(
    sycl::queue& q, const float* W, const float* X, float* Y,
    int N, int K, const float* bias = nullptr, bool add_to_y = false
) {
    const int num_wgs = (N + R - 1) / R;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(num_wgs) * WG_TH, WG_TH),
        GemvKParF32EsimdKernel<WG_TH, M_CONST, R>{W, X, Y, bias, N, K, add_to_y}
    ));
}

// High-BW ESIMD K-Parallel BF16 Decode GEMV (grf_size<128>, 0 B spill, 128B LSC bursts -> ~400 GB/s on MoE router!)
template <int WG_TH, int M_CONST>
struct GemvKParBf16EsimdKernel {
    static_assert(M_CONST >= 1 && M_CONST <= 8, "GemvKParBf16EsimdKernel: M_CONST 1..8");
    static constexpr int PW = (M_CONST <= 4) ? 4 : 8;  // partial lanes per thread SLM slot
    const uint16_t* W;
    const float* X;
    float* Y;
    const float* bias;
    int N, K;
    bool add_to_y;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<::b70::verify_wide_grf(M_CONST, 4)>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<16>};
        es::slm_init<WG_TH * PW * 4>();

        const int row = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_id(0));
        const int k_per_th = K / WG_TH;
        const int k_start  = tid * k_per_th;
        const int k_end    = k_start + k_per_th;
        const uint16_t* wr = W + static_cast<size_t>(row) * static_cast<size_t>(K);

        es::simd<float, 64> acc[M_CONST];
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

        for (int k = k_start; k < k_end; k += 64) {
            es::simd<uint16_t, 64> b16 = es::block_load<uint16_t, 64>(wr + k, al);
            es::simd<uint32_t, 64> wu  = es::simd<uint32_t, 64>(b16) << 16u;
            const es::simd<float, 64> wv = wu.bit_cast_view<float>();
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                const es::simd<float, 64> xv = es::block_load<float, 64>(X + static_cast<size_t>(m) * K + k, al);
                acc[m] += wv * xv;
            }
        }

        es::simd<float, PW> part = 0.0f;
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) part[m] = es::reduce<float>(acc[m], std::plus<>{});
        es::slm_block_store<float, PW>(static_cast<uint32_t>(tid * PW * 4), part);
        es::barrier();

        if (tid == 0) {
            es::simd<float, PW> tot = es::slm_block_load<float, PW>(0u);
            #pragma unroll
            for (int t = 1; t < WG_TH; ++t) {
                tot += es::slm_block_load<float, PW>(static_cast<uint32_t>(t * PW * 4));
            }
            const float bv = bias ? bias[row] : 0.0f;
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(row);
                const float val = tot[m] + bv;
                if (add_to_y) Y[idx] += val;
                else          Y[idx]  = val;
            }
        }
    }
};

template <int WG_TH, int M_CONST>
inline void launch_gemv_kpar_bf16_esimd(
    sycl::queue& q, const uint16_t* W, const float* X, float* Y,
    int N, int K, const float* bias = nullptr, bool add_to_y = false
) {
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(N) * WG_TH, WG_TH),
        GemvKParBf16EsimdKernel<WG_TH, M_CONST>{W, X, Y, bias, N, K, add_to_y}
    ));
}

// Single-Launch Fused BF16 MoE Router GEMV + Softmax + Top-K (256 experts, M=1..4, grf_size<128>, 0 B spill!)
// Eliminates 40 launches/step + 18 WG barriers/layer via GPU-scoped LSC fence + atomic last-WG reduction!
template <int WG_TH, int M_CONST, int R = 2>
struct FusedRouterTopkBf16EsimdKernel {
    const uint16_t* W;
    const float* X;
    float* logits;         // [M, 256]
    int32_t* d_counter;    // [1], zero-initialized once, self-reset to 0 by last WG!
    int32_t* out_ids;      // [M, top_k]
    float* out_wts;        // [M, top_k]
    int K, top_k, num_wgs;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<16>};
        es::slm_init<WG_TH * R * 16 + 16>();

        const int wg_id    = static_cast<int>(it.get_group(0));
        const int row0     = wg_id * R;
        const int tid      = static_cast<int>(it.get_local_id(0));
        const int k_per_th = K / WG_TH;
        const int k_start  = tid * k_per_th;
        const int k_end    = k_start + k_per_th;

        const uint16_t* wr[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) wr[r] = W + static_cast<size_t>(row0 + r) * static_cast<size_t>(K);

        es::simd<float, 64> acc[R][M_CONST];
        #pragma unroll
        for (int r = 0; r < R; ++r)
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) acc[r][m] = 0.0f;

        for (int k = k_start; k < k_end; k += 64) {
            es::simd<uint16_t, 64> b16[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) b16[r] = es::block_load<uint16_t, 64>(wr[r] + k, al);
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                const es::simd<float, 64> xv = es::block_load<float, 64>(X + static_cast<size_t>(m) * K + k, al);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    es::simd<uint32_t, 64> wu = es::simd<uint32_t, 64>(b16[r]) << 16u;
                    acc[r][m] += wu.bit_cast_view<float>() * xv;
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            es::simd<float, 4> part = 0.0f;
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) part[m] = es::reduce<float>(acc[r][m], std::plus<>{});
            es::slm_block_store<float, 4>(static_cast<uint32_t>((tid * R + r) * 16), part);
        }
        es::barrier();

        if (tid < R) {
            const int row = row0 + tid;
            es::simd<float, 4> tot = es::slm_block_load<float, 4>(static_cast<uint32_t>(tid * 16));
            #pragma unroll
            for (int t = 1; t < WG_TH; ++t) {
                tot += es::slm_block_load<float, 4>(static_cast<uint32_t>((t * R + tid) * 16));
            }
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                logits[static_cast<size_t>(m) * 256u + static_cast<size_t>(row)] = tot[m];
            }
            es::fence<es::memory_kind::global, es::fence_flush_op::evict, es::fence_scope::gpu>();
        }
        es::barrier();

        if (tid == 0) {
            es::simd<uint32_t, 1> off0 = 0;
            es::simd<uint32_t, 1> one = 1;
            es::simd<uint32_t, 1> prev = es::atomic_update<es::atomic_op::add>(
                reinterpret_cast<uint32_t*>(d_counter), off0, one);
            const int32_t is_last = (static_cast<int32_t>(prev[0]) == num_wgs - 1) ? 1 : 0;
            if (is_last) {
                es::simd<uint32_t, 1> zero = 0;
                (void)es::atomic_update<es::atomic_op::store>(reinterpret_cast<uint32_t*>(d_counter), off0, zero);
            }
            es::slm_scalar_store<int32_t>(static_cast<uint32_t>(WG_TH * R * 16), is_last);
        }
        es::barrier();

        if (es::slm_scalar_load<int32_t>(static_cast<uint32_t>(WG_TH * R * 16)) != 0 && tid < M_CONST) {
            es::fence<es::memory_kind::global, es::fence_flush_op::invalidate, es::fence_scope::gpu>();
            const int m = tid;
            const float* lm = logits + static_cast<size_t>(m) * 256u;
            es::simd<float, 64> v0 = es::block_load<float, 64>(lm +   0, al);
            es::simd<float, 64> v1 = es::block_load<float, 64>(lm +  64, al);
            es::simd<float, 64> v2 = es::block_load<float, 64>(lm + 128, al);
            es::simd<float, 64> v3 = es::block_load<float, 64>(lm + 192, al);
            const float gmax = es::hmax<float>(es::max<float>(es::max<float>(v0, v1), es::max<float>(v2, v3)));
            auto exp64_acc = [](es::simd<float, 64> x) SYCL_ESIMD_FUNCTION -> es::simd<float, 64> {
                x = es::max<float>(x, -88.0f);
                es::simd<float, 64> kf = es::rnde<float>(x * 1.4426950408889634f);
                es::simd<int32_t, 64> ki(kf);
                es::simd<float, 64> r = (x - kf * 0.693145751953125f) - kf * 1.4286068203094172e-6f;
                es::simd<float, 64> p = 1.0f + r * (1.0f + r * (0.5f + r * (0.1666666716337204f
                    + r * (0.0416666679084301f + r * (0.008333333767950535f + r * 0.0013888889225199819f)))));
                es::simd<uint32_t, 64> sc = es::simd<uint32_t, 64>((ki + 127) << 23);
                return p * sc.bit_cast_view<float>();
            };
            v0 = exp64_acc(v0 - gmax); v1 = exp64_acc(v1 - gmax);
            v2 = exp64_acc(v2 - gmax); v3 = exp64_acc(v3 - gmax);
            const float gsum = es::reduce<float>(v0 + v1 + v2 + v3, std::plus<>{});
            const float inv = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
            v0 *= inv; v1 *= inv; v2 *= inv; v3 *= inv;

            es::simd<int32_t, 64> idx0(0, 1), idx1(64, 1), idx2(128, 1), idx3(192, 1);
            int32_t pick_e[16];
            float   pick_w[16];
            float wsum = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                const float m0 = es::hmax<float>(v0), m1 = es::hmax<float>(v1);
                const float m2 = es::hmax<float>(v2), m3 = es::hmax<float>(v3);
                float gm = m0; if (m1 > gm) gm = m1; if (m2 > gm) gm = m2; if (m3 > gm) gm = m3;
                int32_t we = 256;
                if (m0 == gm) {
                    es::simd<int32_t, 64> c = 256; c.merge(idx0, v0 == gm); we = es::hmin<int32_t>(c); v0.merge(-1e38f, idx0 == we);
                } else if (m1 == gm) {
                    es::simd<int32_t, 64> c = 256; c.merge(idx1, v1 == gm); we = es::hmin<int32_t>(c); v1.merge(-1e38f, idx1 == we);
                } else if (m2 == gm) {
                    es::simd<int32_t, 64> c = 256; c.merge(idx2, v2 == gm); we = es::hmin<int32_t>(c); v2.merge(-1e38f, idx2 == we);
                } else {
                    es::simd<int32_t, 64> c = 256; c.merge(idx3, v3 == gm); we = es::hmin<int32_t>(c); v3.merge(-1e38f, idx3 == we);
                }
                pick_e[k] = we; pick_w[k] = gm; wsum += gm;
            }
            const float inv_w = 1.0f / (wsum + 1e-20f);
            int32_t* oid = out_ids + static_cast<size_t>(m) * static_cast<size_t>(top_k);
            float* owt   = out_wts + static_cast<size_t>(m) * static_cast<size_t>(top_k);
            for (int k = 0; k < top_k; ++k) { oid[k] = pick_e[k]; owt[k] = pick_w[k] * inv_w; }
        }
    }
};

inline void launch_fused_moe_router_topk_bf16_256(
    sycl::queue& q,
    const uint16_t* W_bf16, const float* X, float* d_logits, int32_t* d_counter,
    int32_t* out_ids, float* out_wts,
    int K, int M, int top_k
) {
    constexpr int WG_TH = 8;
    constexpr int R = 2;
    constexpr int NUM_WGS = 256 / R;
    auto run = [&](auto m_tag) {
        constexpr int MC = decltype(m_tag)::value;
        prof_emit(q.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(NUM_WGS) * WG_TH, WG_TH),
            FusedRouterTopkBf16EsimdKernel<WG_TH, MC, R>{W_bf16, X, d_logits, d_counter, out_ids, out_wts, K, top_k, NUM_WGS}
        ));
    };
    if (M == 1)      run(std::integral_constant<int, 1>{});
    else if (M == 2) run(std::integral_constant<int, 2>{});
    else if (M == 3) run(std::integral_constant<int, 3>{});
    else             run(std::integral_constant<int, 4>{});
}

template <uint32_t WType>
inline void launch_gemv_kpar(
    sycl::queue& q,
    const uint8_t* W, const float* X, float* Y,
    int N, int K, int M,
    const float* bias = nullptr,
    bool add_to_y = false
) {
    static const bool use_esimd = env_flag("B70_ESIMD_DECODE", true);
    const bool f32_vec4 = (WType == GGML_F32) && ((K & 3) == 0) &&
                          ((reinterpret_cast<uintptr_t>(W) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u);
    const bool bf16_vec4 = (WType == GGML_BF16) && ((K & 3) == 0) &&
                           ((reinterpret_cast<uintptr_t>(W) & 7u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u);
    // Wave-8C: the ESIMD K-parallel kernels take 5..8 rows in verify mode only
    // (non-verify chunks of 5..8 keep the typed kernels they always used).
    const bool vmode = ::b70::verify_mode_on();
    static const bool rx_verify_wide = env_flag("B70_RX_VERIFY_WIDE", true);
    auto esimd_rows_ok = [vmode](int chunk) { return chunk <= 4 || (vmode && chunk <= ::b70::kVerifyChunkMax); };
    auto run_chunk = [&](int off, int chunk) {
        const float* xc = X + static_cast<size_t>(off) * K;
        float* yc = Y + static_cast<size_t>(off) * N;
        if constexpr (WType == GGML_Q8_0_P) {
            if (use_esimd && esimd_rows_ok(chunk) &&
                ((reinterpret_cast<uintptr_t>(W) & 15u) == 0u) &&
                ((reinterpret_cast<uintptr_t>(xc) & 15u) == 0u)) {
                if (N > 256 && (K % 1024) == 0) {
                    with_rows_1to8(chunk, [&](auto mt) {
                        launch_gemv_kpar_q8p_esimd<4, decltype(mt)::value>(q, W, xc, yc, N, K, bias, add_to_y);
                    });
                    return;
                }
                if (N <= 256 && (K % 2048) == 0) {
                    with_rows_1to8(chunk, [&](auto mt) {
                        launch_gemv_kpar_q8p_esimd<8, decltype(mt)::value>(q, W, xc, yc, N, K, bias, add_to_y);
                    });
                    return;
                }
            }
        }
        if constexpr (WType == GGML_F32) {
            if (use_esimd && esimd_rows_ok(chunk) && f32_vec4 && N <= 256 && K >= 1024 && (K % 1024) == 0 &&
                ((reinterpret_cast<uintptr_t>(xc) & 15u) == 0u)) {
                const float* wf = reinterpret_cast<const float*>(W);
                with_rows_1to8(chunk, [&](auto mt) {
                    launch_gemv_kpar_f32_esimd<16, decltype(mt)::value, 2>(q, wf, xc, yc, N, K, bias, add_to_y);
                });
                return;
            }
        }
        if constexpr (WType == GGML_BF16) {
            if (use_esimd && esimd_rows_ok(chunk) && N <= 256 && K >= 1024 && (K % 512) == 0 &&
                ((reinterpret_cast<uintptr_t>(W) & 15u) == 0u) &&
                ((reinterpret_cast<uintptr_t>(xc) & 15u) == 0u)) {
                const uint16_t* wb = reinterpret_cast<const uint16_t*>(W);
                with_rows_1to8(chunk, [&](auto mt) {
                    launch_gemv_kpar_bf16_esimd<8, decltype(mt)::value>(q, wb, xc, yc, N, K, bias, add_to_y);
                });
                return;
            }
        }
        if constexpr (WType == GGML_F32 || WType == GGML_BF16) {
            // Wave-8Y: verify mode may hand the rx kernels 5..8 rows (rx_verify_wide below); outside verify mode
            // chunks of 5..8 keep the typed kernels they always used.
            const bool rx_ok = (chunk <= 4 || (vmode && rx_verify_wide)) && (WType == GGML_F32 ? f32_vec4 : bf16_vec4) &&
                               (N >= 128) && ((reinterpret_cast<uintptr_t>(xc) & 15u) == 0u);
            if (rx_ok) {
                if constexpr (WType == GGML_F32) {
                    if (N <= 256 && K >= 1024) {
                        // 256 WGs x 8 SGs -> eliminates 40-core tail wave on MoE router (N=256, K=2048)!
                        if (chunk == 1)      launch_gemv_kpar_f32_bf16_rx<WType, 1, 8, 1>(q, W, xc, yc, N, K, bias, add_to_y);
                        else if (chunk == 2) launch_gemv_kpar_f32_bf16_rx<WType, 1, 8, 2>(q, W, xc, yc, N, K, bias, add_to_y);
                        else if (chunk == 3) launch_gemv_kpar_f32_bf16_rx<WType, 1, 8, 3>(q, W, xc, yc, N, K, bias, add_to_y);
                        else if (chunk == 4) launch_gemv_kpar_f32_bf16_rx<WType, 1, 8, 4>(q, W, xc, yc, N, K, bias, add_to_y);
                        else with_rows_1to8(chunk, [&](auto mt) {
                            launch_gemv_kpar_f32_bf16_rx<WType, 1, 8, decltype(mt)::value>(q, W, xc, yc, N, K, bias, add_to_y);
                        });
                        return;
                    }
                }
                if (chunk == 1)      launch_gemv_kpar_f32_bf16_rx<WType, 4, 16, 1>(q, W, xc, yc, N, K, bias, add_to_y);
                else if (chunk == 2) launch_gemv_kpar_f32_bf16_rx<WType, 4, 16, 2>(q, W, xc, yc, N, K, bias, add_to_y);
                else if (chunk == 3) launch_gemv_kpar_f32_bf16_rx<WType, 2, 16, 3>(q, W, xc, yc, N, K, bias, add_to_y);
                else if (chunk == 4) launch_gemv_kpar_f32_bf16_rx<WType, 2, 16, 4>(q, W, xc, yc, N, K, bias, add_to_y);
                else with_rows_1to8(chunk, [&](auto mt) {
                    launch_gemv_kpar_f32_bf16_rx<WType, 2, 16, decltype(mt)::value>(q, W, xc, yc, N, K, bias, add_to_y);
                });
                return;
            }
        }
        if (N <= 128) {
            if (chunk == 32)      launch_gemv_kpar_typed<WType, 16, 32>(q, W, xc, yc, N, K, bias, add_to_y);
            else if (chunk == 16) launch_gemv_kpar_typed<WType, 16, 16>(q, W, xc, yc, N, K, bias, add_to_y);
            else if (chunk == 8)  launch_gemv_kpar_typed<WType, 16, 8>(q, W, xc, yc, N, K, bias, add_to_y);
            else if (chunk == 7)  launch_gemv_kpar_typed<WType, 16, 7>(q, W, xc, yc, N, K, bias, add_to_y);
            else if (chunk == 6)  launch_gemv_kpar_typed<WType, 16, 6>(q, W, xc, yc, N, K, bias, add_to_y);
            else if (chunk == 5)  launch_gemv_kpar_typed<WType, 16, 5>(q, W, xc, yc, N, K, bias, add_to_y);
            else if (chunk == 1)  launch_gemv_kpar_typed<WType, 16, 1>(q, W, xc, yc, N, K, bias, add_to_y);
            else if (chunk == 2)  launch_gemv_kpar_typed<WType, 16, 2>(q, W, xc, yc, N, K, bias, add_to_y);
            else if (chunk == 3)  launch_gemv_kpar_typed<WType, 16, 3>(q, W, xc, yc, N, K, bias, add_to_y);
            else                  launch_gemv_kpar_typed<WType, 16, 4>(q, W, xc, yc, N, K, bias, add_to_y);
        } else {
            if (chunk == 32)      launch_gemv_kpar_typed<WType, 8, 32>(q, W, xc, yc, N, K, bias, add_to_y);
            else if (chunk == 16) launch_gemv_kpar_typed<WType, 8, 16>(q, W, xc, yc, N, K, bias, add_to_y);
            else if (chunk == 8)  launch_gemv_kpar_typed<WType, 8, 8>(q, W, xc, yc, N, K, bias, add_to_y);
            else if (chunk == 7)  launch_gemv_kpar_typed<WType, 8, 7>(q, W, xc, yc, N, K, bias, add_to_y);
            else if (chunk == 6)  launch_gemv_kpar_typed<WType, 8, 6>(q, W, xc, yc, N, K, bias, add_to_y);
            else if (chunk == 5)  launch_gemv_kpar_typed<WType, 8, 5>(q, W, xc, yc, N, K, bias, add_to_y);
            else if (chunk == 1)  launch_gemv_kpar_typed<WType, 8, 1>(q, W, xc, yc, N, K, bias, add_to_y);
            else if (chunk == 2)  launch_gemv_kpar_typed<WType, 8, 2>(q, W, xc, yc, N, K, bias, add_to_y);
            else if (chunk == 3)  launch_gemv_kpar_typed<WType, 8, 3>(q, W, xc, yc, N, K, bias, add_to_y);
            else                  launch_gemv_kpar_typed<WType, 8, 4>(q, W, xc, yc, N, K, bias, add_to_y);
        }
    };
    // Wave-8C verify width: the family M=1 runs for this shape decides vmax.
    //   ESIMD K-parallel (Q8_0_P / F32 / BF16): per-row bits independent of M_CONST -> 8.
    //   Typed K-parallel Q8_0_P / Q8_0 / Q5_K: per-row accumulation independent of M_CONST -> 8.
    //   rx kernels: per-row bits depend only on WG_SG (each lane's strided float4 sum, the sub-group reduce, then
    //   the WG_SG partials in lane order), not on R or M_CONST, and every chunk of a shape uses the WG_SG that M=1
    //   uses -> 8 with B70_RX_VERIFY_WIDE (Wave-8Y, default on; 0 = the per-row launches below).
    //   The other typed paths: not shown -> 1.
    int vmax = 1;
    if (vmode) {
        const bool w16 = (reinterpret_cast<uintptr_t>(W) & 15u) == 0u;
        const bool x16 = (reinterpret_cast<uintptr_t>(X) & 15u) == 0u;
        if constexpr (WType == GGML_Q8_0_P || WType == GGML_Q8_0 || WType == GGML_Q5_K) {
            vmax = ::b70::kVerifyChunkMax;
        } else if constexpr (WType == GGML_F32) {
            if (use_esimd && f32_vec4 && N <= 256 && K >= 1024 && (K % 1024) == 0) vmax = ::b70::kVerifyChunkMax;
            else if (rx_verify_wide && f32_vec4 && N >= 128 && x16) vmax = ::b70::kVerifyChunkMax;
        } else if constexpr (WType == GGML_BF16) {
            if (use_esimd && N <= 256 && K >= 1024 && (K % 512) == 0 && w16 && x16) vmax = ::b70::kVerifyChunkMax;
            else if (rx_verify_wide && bf16_vec4 && N >= 128 && x16) vmax = ::b70::kVerifyChunkMax;
        }
        (void)w16;
        (void)x16;
    }
    (void)esimd_rows_ok;
    int off = 0;
    while (off < M) {
        const int rem = M - off;
        const int chunk = ::b70::verify_chunk_cap((rem >= 32) ? 32 : ((rem >= 16) ? 16 : ((rem >= 8) ? 8 : rem)), vmax);
        run_chunk(off, chunk);
        off += chunk;
    }
}

// Fused Qwen4 HC down(+inject) K-parallel GEMV + 1/hc scale + SiLU + split (grf_size<128>, 0 B spill!)
// Planar Q8_0_P uses 64B coalesced uint32_t loads + 16-block scale broadcast + float4 X loads!
template <uint32_t WType, int R, int WG_SG, int M_CONST>
struct HcDownInjectSiluKernel {
    static_assert(WG_SG <= B70_SG, "WG_SG must be <= 16");
    const uint8_t* W;
    const float* X;
    float* lo_out;
    float* inject_out;
    size_t row_bytes;
    int N, hc_lr, hc, K, n_blocks;
    float inv_hc;
    sycl::local_accessor<float, 1> s_acc;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int row0  = static_cast<int>(it.get_group(0)) * R;
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());

        int n_act = N - row0;
        if (n_act > R) n_act = R;

        float acc[R][M_CONST];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) acc[r][m] = 0.0f;
        }

        if constexpr (WType == GGML_Q8_0_P) {
            const uint8_t* qs_base = W;
            const uint16_t* ds_base = reinterpret_cast<const uint16_t*>(W + static_cast<size_t>(N) * static_cast<size_t>(K));
            const int blk_half = lane >> 3;
            const uint8_t* qr[R];
            const uint16_t* dr[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const int rr = (r < n_act) ? (row0 + r) : row0;
                qr[r] = qs_base + static_cast<size_t>(rr) * static_cast<size_t>(K);
                dr[r] = ds_base + static_cast<size_t>(rr) * static_cast<size_t>(n_blocks);
            }
            const int total_pairs = n_blocks >> 1;
            const int p_per_sg = (total_pairs + WG_SG - 1) / WG_SG;
            const int b_start = (sg_id * p_per_sg) * 2;
            int b_end = b_start + p_per_sg * 2;
            if (b_end > n_blocks) b_end = n_blocks;

            for (int b0 = b_start; b0 < b_end; b0 += 16) {
                const int rem_b = b_end - b0;
                const int lim_b = (rem_b < 16) ? rem_b : 16;
                float d_vec[R];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    d_vec[r] = (lane < lim_b) ? f16_bits_to_f32(dr[r][b0 + lane]) : 0.0f;
                }
                for (int bi = 0; bi < lim_b; bi += 2) {
                    const int k_off = (b0 + bi) * 32 + lane * 4;
                    const uint32_t d_lane = static_cast<uint32_t>(bi + blk_half);
                    if constexpr (R == 1 && M_CONST >= 8) {
                        const uint32_t q4 = *reinterpret_cast<const uint32_t*>(qr[0] + k_off);
                        const float d = sycl::select_from_group(sg, d_vec[0], d_lane);
                        const float w0 = static_cast<float>(static_cast<int8_t>( q4        & 0xFFu));
                        const float w1 = static_cast<float>(static_cast<int8_t>((q4 >>  8) & 0xFFu));
                        const float w2 = static_cast<float>(static_cast<int8_t>((q4 >> 16) & 0xFFu));
                        const float w3 = static_cast<float>(static_cast<int8_t>((q4 >> 24) & 0xFFu));
                        #pragma unroll
                        for (int m = 0; m < M_CONST; ++m) {
                            const sycl::float4 xv = *reinterpret_cast<const sycl::float4*>(X + static_cast<size_t>(m) * K + k_off);
                            const float dot4 = mac(mac(mac(w0 * xv.x(), w1, xv.y()), w2, xv.z()), w3, xv.w());
                            acc[0][m] = mac(acc[0][m], d, dot4);
                        }
                    } else {
                        sycl::float4 xv[M_CONST];
                        #pragma unroll
                        for (int m = 0; m < M_CONST; ++m) {
                            xv[m] = *reinterpret_cast<const sycl::float4*>(X + static_cast<size_t>(m) * K + k_off);
                        }
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            const uint32_t q4 = *reinterpret_cast<const uint32_t*>(qr[r] + k_off);
                            const float d = sycl::select_from_group(sg, d_vec[r], d_lane);
                            const float w0 = static_cast<float>(static_cast<int8_t>( q4        & 0xFFu));
                            const float w1 = static_cast<float>(static_cast<int8_t>((q4 >>  8) & 0xFFu));
                            const float w2 = static_cast<float>(static_cast<int8_t>((q4 >> 16) & 0xFFu));
                            const float w3 = static_cast<float>(static_cast<int8_t>((q4 >> 24) & 0xFFu));
                            #pragma unroll
                            for (int m = 0; m < M_CONST; ++m) {
                                const float dot4 = mac(mac(mac(w0 * xv[m].x(), w1, xv[m].y()), w2, xv[m].z()), w3, xv[m].w());
                                acc[r][m] = mac(acc[r][m], d, dot4);
                            }
                        }
                    }
                }
            }
        } else if constexpr (WType == GGML_Q8_0) {
            const uint8_t* wr[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const int rr = (r < n_act) ? (row0 + r) : row0;
                wr[r] = W + static_cast<size_t>(rr) * row_bytes;
            }
            const int b_per_sg = (n_blocks + WG_SG - 1) / WG_SG;
            const int b_start = sg_id * b_per_sg;
            int b_end = b_start + b_per_sg;
            if (b_end > n_blocks) b_end = n_blocks;
            for (int b = b_start; b < b_end; ++b) {
                const size_t boff = static_cast<size_t>(b) * 34;
                const int k0 = b * 32 + lane * 2;
                if constexpr (R == 1 && M_CONST >= 8) {
                    const uint8_t* blk = wr[0] + boff;
                    const float d = f16_bits_to_f32(rd_u16_a2(blk));
                    const uint16_t qpair = reinterpret_cast<const uint16_t*>(blk + 2)[lane];
                    const float w0 = static_cast<float>(static_cast<int8_t>(qpair & 0xFFu));
                    const float w1 = static_cast<float>(static_cast<int8_t>(qpair >> 8));
                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) {
                        const sycl::float2 xv = *reinterpret_cast<const sycl::float2*>(X + static_cast<size_t>(m) * K + k0);
                        acc[0][m] = mac(acc[0][m], d, w0 * xv.x() + w1 * xv.y());
                    }
                } else {
                    sycl::float2 xv[M_CONST];
                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) {
                        xv[m] = *reinterpret_cast<const sycl::float2*>(X + static_cast<size_t>(m) * K + k0);
                    }
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint8_t* blk = wr[r] + boff;
                        const float d = f16_bits_to_f32(rd_u16_a2(blk));
                        const uint16_t qpair = reinterpret_cast<const uint16_t*>(blk + 2)[lane];
                        const float w0 = static_cast<float>(static_cast<int8_t>(qpair & 0xFFu));
                        const float w1 = static_cast<float>(static_cast<int8_t>(qpair >> 8));
                        #pragma unroll
                        for (int m = 0; m < M_CONST; ++m) {
                            acc[r][m] = mac(acc[r][m], d, w0 * xv[m].x() + w1 * xv[m].y());
                        }
                    }
                }
            }
        } else {
            const uint8_t* wr[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const int rr = (r < n_act) ? (row0 + r) : row0;
                wr[r] = W + static_cast<size_t>(rr) * row_bytes;
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                gemv_kpar_accum_row_q5_k<M_CONST>(wr[r], X, K, n_blocks, sg_id, lane, WG_SG, acc[r]);
            }
        }

        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                const float sg_sum = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>());
                if (lane == 0) s_acc[(r * M_CONST + m) * WG_SG + sg_id] = sg_sum;
            }
        }
        it.barrier(sycl::access::fence_space::local_space);

        if (sg_id == 0) {
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                if (r < n_act) {
                    const int row = row0 + r;
                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) {
                        const float v = (lane < WG_SG) ? s_acc[(r * M_CONST + m) * WG_SG + lane] : 0.0f;
                        const float tot = sycl::reduce_over_group(sg, v, sycl::plus<float>());
                        if (lane == 0) {
                            const float sv = tot * inv_hc;
                            if (row < hc_lr) {
                                lo_out[static_cast<size_t>(m) * hc_lr + row] = sv / (1.0f + sycl::exp(-sv));
                            } else if (inject_out != nullptr) {
                                inject_out[static_cast<size_t>(m) * hc + (row - hc_lr)] = sv;
                            }
                        }
                    }
                }
            }
        }
    }
};

template <uint32_t WType, int R, int WG_SG, int M_CONST>
inline void launch_hc_down_inject_silu_rx(
    sycl::queue& q,
    const uint8_t* W, const float* X,
    float* lo_out, float* inject_out,
    int hc_lr, int hc, int K
) {
    static_assert(WG_SG <= B70_SG, "WG_SG must be <= 16");
    const int N = (inject_out != nullptr) ? (hc_lr + hc) : hc_lr;
    const size_t row_bytes = ggml_row_bytes(WType, K);
    const int n_blocks = K / static_cast<int>(ggml_block_elems(WType));
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const int num_wgs = (N + R - 1) / R;

    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_acc(R * M_CONST * WG_SG, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(num_wgs) * WG_SG * B70_SG, WG_SG * B70_SG),
            HcDownInjectSiluKernel<WType, R, WG_SG, M_CONST>{
                W, X, lo_out, inject_out, row_bytes, N, hc_lr, hc, K, n_blocks, inv_hc, s_acc
            }
        );
    }));
}

// High-BW 128-bit uint4 1-pass Q8_0_P HC down(+inject) + 1/hc scale + SiLU + split (grf_size<128>, 0 B spill!)
// Each SG processes 8 Q8 blocks (256B = 16 lanes x 16B uint4) per iter with direct blk_q=lane>>1 scale load (ZERO shuffle!).
template <int R, int WG_SG, int M_CONST>
struct HcDownInjectQ8PU4Kernel {
    static_assert(WG_SG <= B70_SG, "WG_SG must be <= 16");
    const uint8_t* W;
    const float* X;
    float* lo_out;
    float* inject_out;
    int N, hc_lr, hc, K, n_blocks;
    float inv_hc;
    sycl::local_accessor<float, 1> s_acc;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    static inline float dot4_u32(uint32_t q4, const sycl::float4& xv) {
        const float w0 = static_cast<float>(static_cast<int8_t>( q4        & 0xFFu));
        const float w1 = static_cast<float>(static_cast<int8_t>((q4 >>  8) & 0xFFu));
        const float w2 = static_cast<float>(static_cast<int8_t>((q4 >> 16) & 0xFFu));
        const float w3 = static_cast<float>(static_cast<int8_t>((q4 >> 24) & 0xFFu));
        return mac(mac(mac(w0 * xv.x(), w1, xv.y()), w2, xv.z()), w3, xv.w());
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int row0  = static_cast<int>(it.get_group(0)) * R;
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int blk_q = lane >> 1;
        const int l16   = lane * 16;

        int n_act = N - row0;
        if (n_act > R) n_act = R;

        const uint8_t* qs_base = W;
        const uint16_t* ds_base = reinterpret_cast<const uint16_t*>(W + static_cast<size_t>(N) * static_cast<size_t>(K));
        const uint8_t* qr[R];
        const uint16_t* dr[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int rr = (r < n_act) ? (row0 + r) : row0;
            qr[r] = qs_base + static_cast<size_t>(rr) * static_cast<size_t>(K);
            dr[r] = ds_base + static_cast<size_t>(rr) * static_cast<size_t>(n_blocks);
        }

        float acc[R][M_CONST];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) acc[r][m] = 0.0f;
        }

        const int total_g8 = n_blocks >> 3; // groups of 8 blocks (256 elems)
        const int g_per_sg = (total_g8 + WG_SG - 1) / WG_SG;
        const int g_start  = sg_id * g_per_sg;
        int g_end = g_start + g_per_sg;
        if (g_end > total_g8) g_end = total_g8;

        for (int g = g_start; g < g_end; ++g) {
            const int b0 = g * 8;
            const int k0 = b0 * 32 + l16;
            sycl::uint4 qv[R];
            float dv[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                qv[r] = *reinterpret_cast<const sycl::uint4*>(qr[r] + k0);
                dv[r] = f16_bits_to_f32(dr[r][b0 + blk_q]);
            }
            if constexpr (M_CONST == 1) {
                const float* xm = X + k0;
                const sycl::float4 x0 = *reinterpret_cast<const sycl::float4*>(xm +  0);
                const sycl::float4 x1 = *reinterpret_cast<const sycl::float4*>(xm +  4);
                const sycl::float4 x2 = *reinterpret_cast<const sycl::float4*>(xm +  8);
                const sycl::float4 x3 = *reinterpret_cast<const sycl::float4*>(xm + 12);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float s16 = (dot4_u32(qv[r].x(), x0) + dot4_u32(qv[r].y(), x1))
                                    + (dot4_u32(qv[r].z(), x2) + dot4_u32(qv[r].w(), x3));
                    acc[r][0] = mac(acc[r][0], dv[r], s16);
                }
            } else {
                // Weight-once int8 decode across all M_CONST tokens (cuts int8->f32 ALU by M_CONST x!)
                float s16[R][M_CONST];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) s16[r][m] = 0.0f;
                }
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    sycl::float4 xv[M_CONST];
                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) {
                        xv[m] = *reinterpret_cast<const sycl::float4*>(X + static_cast<size_t>(m) * K + k0 + c * 4);
                    }
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint32_t q4 = (c == 0) ? qv[r].x() : ((c == 1) ? qv[r].y() : ((c == 2) ? qv[r].z() : qv[r].w()));
                        const float w0 = static_cast<float>(static_cast<int8_t>( q4        & 0xFFu));
                        const float w1 = static_cast<float>(static_cast<int8_t>((q4 >>  8) & 0xFFu));
                        const float w2 = static_cast<float>(static_cast<int8_t>((q4 >> 16) & 0xFFu));
                        const float w3 = static_cast<float>(static_cast<int8_t>((q4 >> 24) & 0xFFu));
                        #pragma unroll
                        for (int m = 0; m < M_CONST; ++m) {
                            s16[r][m] += mac(mac(mac(w0 * xv[m].x(), w1, xv[m].y()), w2, xv[m].z()), w3, xv[m].w());
                        }
                    }
                }
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) acc[r][m] = mac(acc[r][m], dv[r], s16[r][m]);
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                const float sg_sum = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>());
                if (lane == 0) s_acc[(r * M_CONST + m) * WG_SG + sg_id] = sg_sum;
            }
        }
        it.barrier(sycl::access::fence_space::local_space);

        if (sg_id == 0) {
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                if (r < n_act) {
                    const int row = row0 + r;
                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) {
                        const float v = (lane < WG_SG) ? s_acc[(r * M_CONST + m) * WG_SG + lane] : 0.0f;
                        const float tot = sycl::reduce_over_group(sg, v, sycl::plus<float>());
                        if (lane == 0) {
                            const float sv = tot * inv_hc;
                            if (row < hc_lr) {
                                lo_out[static_cast<size_t>(m) * hc_lr + row] = sv / (1.0f + sycl::exp(-sv));
                            } else if (inject_out != nullptr) {
                                inject_out[static_cast<size_t>(m) * hc + (row - hc_lr)] = sv;
                            }
                        }
                    }
                }
            }
        }
    }
};

template <int R, int WG_SG, int M_CONST>
inline void launch_hc_down_inject_q8p_u4(
    sycl::queue& q, const uint8_t* W, const float* X,
    float* lo_out, float* inject_out,
    int hc_lr, int hc, int K
) {
    const int N = (inject_out != nullptr) ? (hc_lr + hc) : hc_lr;
    const int n_blocks = K / 32;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const int num_wgs = (N + R - 1) / R;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_acc(R * M_CONST * WG_SG, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(num_wgs) * WG_SG * B70_SG, WG_SG * B70_SG),
            HcDownInjectQ8PU4Kernel<R, WG_SG, M_CONST>{W, X, lo_out, inject_out, N, hc_lr, hc, K, n_blocks, inv_hc, s_acc}
        );
    }));
}

// High-BW ESIMD Q8_0_P HC down(+inject) + 1/hc scale + SiLU + split (grf_size<128>, 0 B spill!)
// M=1..2: R=2, WG_TH=8 with 256B LSC bursts; M=3..4: R=4, WG_TH=16 (1040 threads, 2x less X loads, 4x weight MLP!)
// Wave-8C: verify-only M_CONST = 5..8 use PW = 8 partial lanes per row
// (64 B per-thread SLM slot: p0 at +0, p1 at +32, byte offsets). The
// K-split and thread-order sum are unchanged, so each row's bits match the
// M=1 instantiation. M_CONST <= 4 keeps the 32 B slot.
// Wave-9W: R=2 stays at 128 GRF for every M (0 B spill), preserving one weight pass.
template <int WG_TH, int M_CONST, int R = 2>
struct HcDownInjectQ8PEsimdKernel {
    static_assert(M_CONST >= 1 && M_CONST <= 8, "HcDownInjectQ8PEsimdKernel: M_CONST 1..8");
    static constexpr int PW = (M_CONST <= 4) ? 4 : 8;
    static constexpr int SLOT = 2 * PW * 4;  // bytes per thread: p0 then p1
    const uint8_t* W;
    const float* X;
    float* lo_out;
    float* inject_out;
    int N, hc_lr, hc, K, n_blocks;
    float inv_hc;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<16>};
        es::slm_init<WG_TH * SLOT>();

        const int row0 = static_cast<int>(it.get_group(0)) * 2;
        const int row1 = (row0 + 1 < N) ? (row0 + 1) : row0;
        const int tid  = static_cast<int>(it.get_local_id(0));
        const int b_per_th = n_blocks / WG_TH;
        const int b_start  = tid * b_per_th;
        const int b_end    = b_start + b_per_th;

        const uint8_t* qr0 = W + static_cast<size_t>(row0) * static_cast<size_t>(K);
        const uint8_t* qr1 = W + static_cast<size_t>(row1) * static_cast<size_t>(K);
        const uint16_t* ds_base = reinterpret_cast<const uint16_t*>(W + static_cast<size_t>(N) * static_cast<size_t>(K));
        const uint16_t* dr0 = ds_base + static_cast<size_t>(row0) * static_cast<size_t>(n_blocks);
        const uint16_t* dr1 = ds_base + static_cast<size_t>(row1) * static_cast<size_t>(n_blocks);

        es::simd<float, 32> acc0[M_CONST], acc1[M_CONST];
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

        for (int b0 = b_start; b0 < b_end; b0 += 8) {
            es::simd<uint16_t, 8> d0_u = es::block_load<uint16_t, 8>(dr0 + b0, al);
            es::simd<uint16_t, 8> d1_u = es::block_load<uint16_t, 8>(dr1 + b0, al);
            const es::simd<float, 8> df0 = es::simd<sycl::half, 8>(d0_u.bit_cast_view<sycl::half>());
            const es::simd<float, 8> df1 = es::simd<sycl::half, 8>(d1_u.bit_cast_view<sycl::half>());
            #pragma unroll
            for (int s4 = 0; s4 < 2; ++s4) {
                const int b_base = b0 + s4 * 4;
                es::simd<uint32_t, 32> qw0 = es::block_load<uint32_t, 32>(
                    reinterpret_cast<const uint32_t*>(qr0 + static_cast<size_t>(b_base) * 32u), al);
                es::simd<uint32_t, 32> qw1 = es::block_load<uint32_t, 32>(
                    reinterpret_cast<const uint32_t*>(qr1 + static_cast<size_t>(b_base) * 32u), al);
                auto cb0 = qw0.bit_cast_view<int8_t>();
                auto cb1 = qw1.bit_cast_view<int8_t>();
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const es::simd<float, 32> w0 = es::simd<float, 32>(cb0.template select<32, 1>(j * 32)) * float(df0[s4 * 4 + j]);
                    const es::simd<float, 32> w1 = es::simd<float, 32>(cb1.template select<32, 1>(j * 32)) * float(df1[s4 * 4 + j]);
                    const int k_off = (b_base + j) * 32;
                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) {
                        const es::simd<float, 32> xf = es::block_load<float, 32>(X + static_cast<size_t>(m) * K + k_off, al);
                        acc0[m] += w0 * xf;
                        acc1[m] += w1 * xf;
                    }
                }
            }
        }

        es::simd<float, PW> p0 = 0.0f, p1 = 0.0f;
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            p0[m] = es::reduce<float>(acc0[m], std::plus<>{});
            p1[m] = es::reduce<float>(acc1[m], std::plus<>{});
        }
        es::slm_block_store<float, PW>(static_cast<uint32_t>(tid * SLOT),          p0);
        es::slm_block_store<float, PW>(static_cast<uint32_t>(tid * SLOT + PW * 4), p1);
        es::barrier();

        if (tid < 2) {
            const int row = row0 + tid;
            if (row < N) {
                es::simd<float, PW> tv = es::slm_block_load<float, PW>(static_cast<uint32_t>(tid * PW * 4));
                #pragma unroll
                for (int t = 1; t < WG_TH; ++t) {
                    tv += es::slm_block_load<float, PW>(static_cast<uint32_t>(t * SLOT + tid * PW * 4));
                }
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    const float sv = tv[m] * inv_hc;
                    if (row < hc_lr) {
                        lo_out[static_cast<size_t>(m) * hc_lr + row] = sv / (1.0f + es::exp(-sv));
                    } else if (inject_out != nullptr) {
                        inject_out[static_cast<size_t>(m) * hc + (row - hc_lr)] = sv;
                    }
                }
            }
        }
    }
};

// Each of the eight threads owns 32 Q8 blocks and loads their scales once.
// Paired activation loads preserve the original accumulation and reduction order.
template <int M_CONST>
struct HcDownInjectQ8PFastKernel {
    static_assert(M_CONST >= 1 && M_CONST <= 8, "HcDownInjectQ8PFastKernel: M_CONST 1..8");
    static constexpr int WG_TH = 8;
    static constexpr int PW    = (M_CONST <= 4) ? 4 : 8;
    static constexpr int SLOT  = 2 * PW * 4;

    const uint8_t* W;
    const float* X;
    float* lo_out;
    float* inject_out;
    int N;
    int hc_lr;
    int hc;
    int K;
    int n_blocks;
    float inv_hc;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<16>};
        es::slm_init<WG_TH * SLOT>();

        const int row0 = static_cast<int>(it.get_group(0)) * 2;
        const int row1 = (row0 + 1 < N) ? (row0 + 1) : row0;
        const int tid  = static_cast<int>(it.get_local_id(0));
        const int b_start = tid * 32;

        const uint8_t* qr0 = W + static_cast<size_t>(row0) * static_cast<size_t>(K);
        const uint8_t* qr1 = W + static_cast<size_t>(row1) * static_cast<size_t>(K);
        const uint16_t* ds_base = reinterpret_cast<const uint16_t*>(
            W + static_cast<size_t>(N) * static_cast<size_t>(K));
        es::simd<uint16_t, 32> du0 = es::block_load<uint16_t, 32>(
            ds_base + static_cast<size_t>(row0) * static_cast<size_t>(n_blocks) + b_start, al);
        es::simd<uint16_t, 32> du1 = es::block_load<uint16_t, 32>(
            ds_base + static_cast<size_t>(row1) * static_cast<size_t>(n_blocks) + b_start, al);
        const es::simd<float, 32> df0 = es::simd<sycl::half, 32>(du0.bit_cast_view<sycl::half>());
        const es::simd<float, 32> df1 = es::simd<sycl::half, 32>(du1.bit_cast_view<sycl::half>());

        es::simd<float, 32> acc0[M_CONST], acc1[M_CONST];
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            acc0[m] = 0.0f;
            acc1[m] = 0.0f;
        }

        for (int c = 0; c < 8; ++c) {
            const int b_base = b_start + c * 4;
            es::simd<uint32_t, 32> qw0 = es::block_load<uint32_t, 32>(
                reinterpret_cast<const uint32_t*>(qr0 + static_cast<size_t>(b_base) * 32u), al);
            es::simd<uint32_t, 32> qw1 = es::block_load<uint32_t, 32>(
                reinterpret_cast<const uint32_t*>(qr1 + static_cast<size_t>(b_base) * 32u), al);
            auto cb0 = qw0.bit_cast_view<int8_t>();
            auto cb1 = qw1.bit_cast_view<int8_t>();

            #pragma unroll
            for (int j2 = 0; j2 < 2; ++j2) {
                const int j0 = j2 * 2;
                const int k_off = (b_base + j0) * 32;
                es::simd<float, 64> xf[M_CONST];
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    xf[m] = es::block_load<float, 64>(X + static_cast<size_t>(m) * static_cast<size_t>(K) + k_off, al);
                }
                const es::simd<float, 32> w0a = es::simd<float, 32>(cb0.template select<32, 1>((j0 + 0) * 32)) * float(df0[c * 4 + j0 + 0]);
                const es::simd<float, 32> w1a = es::simd<float, 32>(cb1.template select<32, 1>((j0 + 0) * 32)) * float(df1[c * 4 + j0 + 0]);
                const es::simd<float, 32> w0b = es::simd<float, 32>(cb0.template select<32, 1>((j0 + 1) * 32)) * float(df0[c * 4 + j0 + 1]);
                const es::simd<float, 32> w1b = es::simd<float, 32>(cb1.template select<32, 1>((j0 + 1) * 32)) * float(df1[c * 4 + j0 + 1]);
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    acc0[m] += w0a * xf[m].template select<32, 1>(0);
                    acc1[m] += w1a * xf[m].template select<32, 1>(0);
                    acc0[m] += w0b * xf[m].template select<32, 1>(32);
                    acc1[m] += w1b * xf[m].template select<32, 1>(32);
                }
            }
        }

        es::simd<float, PW> p0 = 0.0f, p1 = 0.0f;
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            p0[m] = es::reduce<float>(acc0[m], std::plus<>{});
            p1[m] = es::reduce<float>(acc1[m], std::plus<>{});
        }
        es::slm_block_store<float, PW>(static_cast<uint32_t>(tid * SLOT),          p0);
        es::slm_block_store<float, PW>(static_cast<uint32_t>(tid * SLOT + PW * 4), p1);
        es::barrier();

        if (tid < 2) {
            const int row = row0 + tid;
            if (row < N) {
                es::simd<float, PW> tv = es::slm_block_load<float, PW>(static_cast<uint32_t>(tid * PW * 4));
                #pragma unroll
                for (int t = 1; t < WG_TH; ++t) {
                    tv += es::slm_block_load<float, PW>(static_cast<uint32_t>(t * SLOT + tid * PW * 4));
                }
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    const float sv = tv[m] * inv_hc;
                    if (row < hc_lr) {
                        lo_out[static_cast<size_t>(m) * static_cast<size_t>(hc_lr) + row] = sv / (1.0f + es::exp(-sv));
                    } else if (inject_out != nullptr) {
                        inject_out[static_cast<size_t>(m) * static_cast<size_t>(hc) + (row - hc_lr)] = sv;
                    }
                }
            }
        }
    }
};

template <int WG_TH, int M_CONST>
inline void launch_hc_down_inject_q8p_esimd(
    sycl::queue& q, const uint8_t* W, const float* X,
    float* lo_out, float* inject_out,
    int hc_lr, int hc, int K
) {
    const int N = (inject_out != nullptr) ? (hc_lr + hc) : hc_lr;
    const int n_blocks = K / 32;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const int num_wgs = (N + 1) / 2;
    if constexpr (WG_TH == 8 && M_CONST >= 4) {
        static const bool use_fast = env_flag("B70_HC_DOWN_Q8P_FAST", true);
        if (use_fast && K == 8192 && n_blocks == 256 && q.is_in_order() &&
            ((reinterpret_cast<uintptr_t>(W) | reinterpret_cast<uintptr_t>(X)) & 15u) == 0u) {
            prof_emit(q.parallel_for(
                sycl::nd_range<1>(static_cast<size_t>(num_wgs) * WG_TH, WG_TH),
                HcDownInjectQ8PFastKernel<M_CONST>{W, X, lo_out, inject_out, N, hc_lr, hc, K, n_blocks, inv_hc}
            ));
            return;
        }
    }
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(num_wgs) * WG_TH, WG_TH),
        HcDownInjectQ8PEsimdKernel<WG_TH, M_CONST>{W, X, lo_out, inject_out, N, hc_lr, hc, K, n_blocks, inv_hc}
    ));
}

// High-BW ESIMD Lossless BF16 HC down(+inject) + 1/hc scale + SiLU + split (grf_size<128>, 0 B spill!)
// R=2 rows/WG, WG_TH=8 -> 130 WGs x 8 = 1040 threads (1 single wave on 32-core BMG), 128B LSC weight bursts!
// Wave-8C: same PW / SLOT layout as HcDownInjectQ8PEsimdKernel for M_CONST 5..8.
template <int WG_TH, int M_CONST>
struct HcDownInjectBf16EsimdKernel {
    static_assert(M_CONST >= 1 && M_CONST <= 8, "HcDownInjectBf16EsimdKernel: M_CONST 1..8");
    static constexpr int PW = (M_CONST <= 4) ? 4 : 8;
    static constexpr int SLOT = 2 * PW * 4;  // bytes per thread: p0 then p1
    const uint16_t* W;
    const float* X;
    float* lo_out;
    float* inject_out;
    int N, hc_lr, hc, K;
    float inv_hc;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<16>};
        es::slm_init<WG_TH * SLOT>();

        const int row0 = static_cast<int>(it.get_group(0)) * 2;
        const int row1 = (row0 + 1 < N) ? (row0 + 1) : row0;
        const int tid  = static_cast<int>(it.get_local_id(0));
        const int k_per_th = K / WG_TH;
        const int k_start  = tid * k_per_th;
        const int k_end    = k_start + k_per_th;

        const uint16_t* wr0 = W + static_cast<size_t>(row0) * static_cast<size_t>(K);
        const uint16_t* wr1 = W + static_cast<size_t>(row1) * static_cast<size_t>(K);

        es::simd<float, 64> acc0[M_CONST], acc1[M_CONST];
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

        for (int k = k_start; k < k_end; k += 64) {
            es::simd<uint16_t, 64> b0 = es::block_load<uint16_t, 64>(wr0 + k, al);
            es::simd<uint16_t, 64> b1 = es::block_load<uint16_t, 64>(wr1 + k, al);
            es::simd<uint32_t, 64> u0 = es::simd<uint32_t, 64>(b0) << 16u;
            es::simd<uint32_t, 64> u1 = es::simd<uint32_t, 64>(b1) << 16u;
            const es::simd<float, 64> w0 = u0.bit_cast_view<float>();
            const es::simd<float, 64> w1 = u1.bit_cast_view<float>();
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                const es::simd<float, 64> xf = es::block_load<float, 64>(X + static_cast<size_t>(m) * K + k, al);
                acc0[m] += w0 * xf;
                acc1[m] += w1 * xf;
            }
        }

        es::simd<float, PW> p0 = 0.0f, p1 = 0.0f;
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            p0[m] = es::reduce<float>(acc0[m], std::plus<>{});
            p1[m] = es::reduce<float>(acc1[m], std::plus<>{});
        }
        es::slm_block_store<float, PW>(static_cast<uint32_t>(tid * SLOT),          p0);
        es::slm_block_store<float, PW>(static_cast<uint32_t>(tid * SLOT + PW * 4), p1);
        es::barrier();

        if (tid < 2) {
            const int row = row0 + tid;
            if (row < N) {
                es::simd<float, PW> tv = es::slm_block_load<float, PW>(static_cast<uint32_t>(tid * PW * 4));
                #pragma unroll
                for (int t = 1; t < WG_TH; ++t) {
                    tv += es::slm_block_load<float, PW>(static_cast<uint32_t>(t * SLOT + tid * PW * 4));
                }
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    const float sv = tv[m] * inv_hc;
                    if (row < hc_lr) {
                        lo_out[static_cast<size_t>(m) * hc_lr + row] = sv / (1.0f + es::exp(-sv));
                    } else if (inject_out != nullptr) {
                        inject_out[static_cast<size_t>(m) * hc + (row - hc_lr)] = sv;
                    }
                }
            }
        }
    }
};

template <int WG_TH, int M_CONST>
inline void launch_hc_down_inject_bf16_esimd(
    sycl::queue& q, const uint16_t* W, const float* X,
    float* lo_out, float* inject_out,
    int hc_lr, int hc, int K
) {
    const int N = (inject_out != nullptr) ? (hc_lr + hc) : hc_lr;
    const float inv_hc = 1.0f / static_cast<float>(hc);
    const int num_wgs = (N + 1) / 2;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(num_wgs) * WG_TH, WG_TH),
        HcDownInjectBf16EsimdKernel<WG_TH, M_CONST>{W, X, lo_out, inject_out, N, hc_lr, hc, K, inv_hc}
    ));
}

inline void launch_hc_down_inject_silu(
    sycl::queue& q, uint32_t wtype,
    const uint8_t* W, const float* X,
    float* lo_out, float* inject_out,
    int hc_lr, int hc, int K, int M
) {
    static const bool use_esimd = env_flag("B70_ESIMD_DECODE", true);
    const bool vmode = ::b70::verify_mode_on();
    const bool q8p_esimd_shape = use_esimd && (K % 2048 == 0) &&
                                 ((reinterpret_cast<uintptr_t>(W) & 15u) == 0u) &&
                                 ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u);
    // 1-pass 128-bit uint4 R=2, WG_SG=8: 130 WGs x 8 SGs (0 B spill, weight-once across M=1..4)
    auto run_chunk = [&](int off, int chunk) {
        const float* xc = X + static_cast<size_t>(off) * K;
        float* loc = lo_out + static_cast<size_t>(off) * hc_lr;
        float* injc = inject_out ? (inject_out + static_cast<size_t>(off) * hc) : nullptr;
        if (wtype == GGML_BF16) {
            const uint16_t* wb = reinterpret_cast<const uint16_t*>(W);
            with_rows_1to8(chunk, [&](auto mt) {
                launch_hc_down_inject_bf16_esimd<8, decltype(mt)::value>(q, wb, xc, loc, injc, hc_lr, hc, K);
            });
            return;
        }
        if (wtype == GGML_Q8_0_P) {
            if (use_esimd && (chunk <= 4 || (vmode && chunk <= ::b70::kVerifyChunkMax)) && (K % 2048 == 0) &&
                ((reinterpret_cast<uintptr_t>(W) & 15u) == 0u) &&
                ((reinterpret_cast<uintptr_t>(xc) & 15u) == 0u)) {
                // WG_TH=8, R=2 -> 130 WGs x 8 = 1040 threads (1 single wave, zero 2080->2-wave overflow -> 564-673 GB/s!)
                with_rows_1to8(chunk, [&](auto mt) {
                    launch_hc_down_inject_q8p_esimd<8, decltype(mt)::value>(q, W, xc, loc, injc, hc_lr, hc, K);
                });
                return;
            }
            if (chunk <= 4 && (K % 256 == 0)) {
                if (chunk == 1)      launch_hc_down_inject_q8p_u4<2, 8, 1>(q, W, xc, loc, injc, hc_lr, hc, K);
                else if (chunk == 2) launch_hc_down_inject_q8p_u4<2, 8, 2>(q, W, xc, loc, injc, hc_lr, hc, K);
                else if (chunk == 3) launch_hc_down_inject_q8p_u4<2, 8, 3>(q, W, xc, loc, injc, hc_lr, hc, K);
                else                 launch_hc_down_inject_q8p_u4<2, 8, 4>(q, W, xc, loc, injc, hc_lr, hc, K);
                return;
            }
            if (chunk == 32)      launch_hc_down_inject_silu_rx<GGML_Q8_0_P, 1, 8, 32>(q, W, xc, loc, injc, hc_lr, hc, K);
            else if (chunk == 16) launch_hc_down_inject_silu_rx<GGML_Q8_0_P, 1, 8, 16>(q, W, xc, loc, injc, hc_lr, hc, K);
            else if (chunk == 8)  launch_hc_down_inject_silu_rx<GGML_Q8_0_P, 1, 8, 8>(q, W, xc, loc, injc, hc_lr, hc, K);
            else if (chunk == 7)  launch_hc_down_inject_silu_rx<GGML_Q8_0_P, 1, 8, 7>(q, W, xc, loc, injc, hc_lr, hc, K);
            else if (chunk == 6)  launch_hc_down_inject_silu_rx<GGML_Q8_0_P, 1, 8, 6>(q, W, xc, loc, injc, hc_lr, hc, K);
            else if (chunk == 5)  launch_hc_down_inject_silu_rx<GGML_Q8_0_P, 1, 8, 5>(q, W, xc, loc, injc, hc_lr, hc, K);
            else if (chunk == 1)  launch_hc_down_inject_silu_rx<GGML_Q8_0_P, 2, 16, 1>(q, W, xc, loc, injc, hc_lr, hc, K);
            else if (chunk == 2)  launch_hc_down_inject_silu_rx<GGML_Q8_0_P, 2, 8, 2>(q, W, xc, loc, injc, hc_lr, hc, K);
            else if (chunk == 3)  launch_hc_down_inject_silu_rx<GGML_Q8_0_P, 2, 8, 3>(q, W, xc, loc, injc, hc_lr, hc, K);
            else                  launch_hc_down_inject_silu_rx<GGML_Q8_0_P, 2, 8, 4>(q, W, xc, loc, injc, hc_lr, hc, K);
        } else if (wtype == GGML_Q8_0) {
            if (chunk == 32)      launch_hc_down_inject_silu_rx<GGML_Q8_0, 1, 8, 32>(q, W, xc, loc, injc, hc_lr, hc, K);
            else if (chunk == 16) launch_hc_down_inject_silu_rx<GGML_Q8_0, 1, 8, 16>(q, W, xc, loc, injc, hc_lr, hc, K);
            else if (chunk == 8)  launch_hc_down_inject_silu_rx<GGML_Q8_0, 1, 8, 8>(q, W, xc, loc, injc, hc_lr, hc, K);
            else if (chunk == 7)  launch_hc_down_inject_silu_rx<GGML_Q8_0, 1, 8, 7>(q, W, xc, loc, injc, hc_lr, hc, K);
            else if (chunk == 6)  launch_hc_down_inject_silu_rx<GGML_Q8_0, 1, 8, 6>(q, W, xc, loc, injc, hc_lr, hc, K);
            else if (chunk == 5)  launch_hc_down_inject_silu_rx<GGML_Q8_0, 1, 8, 5>(q, W, xc, loc, injc, hc_lr, hc, K);
            else if (chunk == 1)  launch_hc_down_inject_silu_rx<GGML_Q8_0, 2, 16, 1>(q, W, xc, loc, injc, hc_lr, hc, K);
            else if (chunk == 2)  launch_hc_down_inject_silu_rx<GGML_Q8_0, 2, 16, 2>(q, W, xc, loc, injc, hc_lr, hc, K);
            else if (chunk == 3)  launch_hc_down_inject_silu_rx<GGML_Q8_0, 2, 16, 3>(q, W, xc, loc, injc, hc_lr, hc, K);
            else                  launch_hc_down_inject_silu_rx<GGML_Q8_0, 2, 16, 4>(q, W, xc, loc, injc, hc_lr, hc, K);
        } else {
            if (chunk == 16)      launch_hc_down_inject_silu_rx<GGML_Q5_K, 1, 8, 16>(q, W, xc, loc, injc, hc_lr, hc, K);
            else if (chunk == 8)  launch_hc_down_inject_silu_rx<GGML_Q5_K, 1, 8, 8>(q, W, xc, loc, injc, hc_lr, hc, K);
            else if (chunk == 7)  launch_hc_down_inject_silu_rx<GGML_Q5_K, 1, 8, 7>(q, W, xc, loc, injc, hc_lr, hc, K);
            else if (chunk == 6)  launch_hc_down_inject_silu_rx<GGML_Q5_K, 1, 8, 6>(q, W, xc, loc, injc, hc_lr, hc, K);
            else if (chunk == 5)  launch_hc_down_inject_silu_rx<GGML_Q5_K, 1, 8, 5>(q, W, xc, loc, injc, hc_lr, hc, K);
            else if (chunk == 1)  launch_hc_down_inject_silu_rx<GGML_Q5_K, 2, 8, 1>(q, W, xc, loc, injc, hc_lr, hc, K);
            else if (chunk == 2)  launch_hc_down_inject_silu_rx<GGML_Q5_K, 2, 8, 2>(q, W, xc, loc, injc, hc_lr, hc, K);
            else if (chunk == 3)  launch_hc_down_inject_silu_rx<GGML_Q5_K, 1, 8, 3>(q, W, xc, loc, injc, hc_lr, hc, K);
            else                  launch_hc_down_inject_silu_rx<GGML_Q5_K, 1, 8, 4>(q, W, xc, loc, injc, hc_lr, hc, K);
        }
    };
    // Wave-8C verify width: the BF16 ESIMD kernel (always M=1's path) and the
    // Q8_0_P ESIMD kernel (when M=1 takes it for this shape) have per-row bits
    // independent of M_CONST -> up to 8 rows; u4 / rx paths stay one row.
    // Outside verify mode BF16 keeps its 4-row chunks.
    const int vmax = (wtype == GGML_BF16 || (wtype == GGML_Q8_0_P && q8p_esimd_shape)) ? ::b70::kVerifyChunkMax : 1;
    const int base_ch = (wtype == GGML_BF16) ? (vmode ? ::b70::kVerifyChunkMax : 4) : ((wtype == GGML_Q5_K) ? 16 : 32);
    const int max_ch = ::b70::verify_chunk_cap(base_ch, vmax);
    int off = 0;
    while (off < M) {
        const int rem = M - off;
        const int chunk = (rem >= 32 && max_ch >= 32) ? 32 :
                          ((rem >= 16 && max_ch >= 16) ? 16 :
                          ((rem >= 8  && max_ch >= 8)  ? 8  :
                          ((rem > max_ch) ? max_ch : rem)));
        run_chunk(off, chunk);
        off += chunk;
    }
}

// Fused Qwen4 HC up GEMV + pre-gated mean for hc=4 (grf_size<128>, 0 B spill!)
// Planar Q8_0_P: M=1 uses ZERO SLM & ZERO barrier (WG_SG=8, 256 WGs -> 370+ GB/s);
// M=2..4 stages lo[M][256] in zero-bank-conflict transposed SLM [(m*16+k)*17+lane] + weight-once decode!
template <uint32_t WType, int M_CONST>
struct HcUpPreMeanKernel {
    static constexpr int WG_SG = (WType == GGML_Q8_0_P && M_CONST > 1) ? 16 : 8;
    const uint8_t* W_up;
    const float* lo;
    const float* xn;
    float* cur_out;
    size_t row_bytes;
    int E, hc_lr, n_blocks;
    sycl::local_accessor<float, 1> s_lo; // M=1: dummy(1); M=2..4: M_CONST * 16 * 17 floats (0-bank-conflict!)

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int e     = static_cast<int>(it.get_group(0)) * WG_SG + sg_id;

        if constexpr (WType == GGML_Q8_0_P) {
            if (hc_lr == 256) {
                const size_t total_n = static_cast<size_t>(4) * static_cast<size_t>(E);
                const uint8_t* qs_base = W_up;
                const uint16_t* ds_base = reinterpret_cast<const uint16_t*>(W_up + total_n * 256u);
                const int blk_q = lane >> 1;
                const int l16 = lane * 16;

                if constexpr (M_CONST == 1) {
                    // M=1: ZERO SLM, ZERO barrier, WG_SG=8 (256 WGs on E=2048 -> 0 tail wave!)
                    if (e >= E) return;
                    const sycl::uint4 q0 = *reinterpret_cast<const sycl::uint4*>(qs_base + static_cast<size_t>(0 * E + e) * 256u + l16);
                    const sycl::uint4 q1 = *reinterpret_cast<const sycl::uint4*>(qs_base + static_cast<size_t>(1 * E + e) * 256u + l16);
                    const sycl::uint4 q2 = *reinterpret_cast<const sycl::uint4*>(qs_base + static_cast<size_t>(2 * E + e) * 256u + l16);
                    const sycl::uint4 q3 = *reinterpret_cast<const sycl::uint4*>(qs_base + static_cast<size_t>(3 * E + e) * 256u + l16);
                    const float d0 = f16_bits_to_f32(ds_base[static_cast<size_t>(0 * E + e) * 8u + blk_q]);
                    const float d1 = f16_bits_to_f32(ds_base[static_cast<size_t>(1 * E + e) * 8u + blk_q]);
                    const float d2 = f16_bits_to_f32(ds_base[static_cast<size_t>(2 * E + e) * 8u + blk_q]);
                    const float d3 = f16_bits_to_f32(ds_base[static_cast<size_t>(3 * E + e) * 8u + blk_q]);
                    const sycl::float4 x0 = *reinterpret_cast<const sycl::float4*>(lo + l16 +  0);
                    const sycl::float4 x1 = *reinterpret_cast<const sycl::float4*>(lo + l16 +  4);
                    const sycl::float4 x2 = *reinterpret_cast<const sycl::float4*>(lo + l16 +  8);
                    const sycl::float4 x3 = *reinterpret_cast<const sycl::float4*>(lo + l16 + 12);
                    auto dot4_v = [](uint32_t q4, const sycl::float4& xv) -> float {
                        const float w0 = static_cast<float>(static_cast<int8_t>( q4        & 0xFFu));
                        const float w1 = static_cast<float>(static_cast<int8_t>((q4 >>  8) & 0xFFu));
                        const float w2 = static_cast<float>(static_cast<int8_t>((q4 >> 16) & 0xFFu));
                        const float w3 = static_cast<float>(static_cast<int8_t>((q4 >> 24) & 0xFFu));
                        return mac(mac(mac(w0 * xv.x(), w1, xv.y()), w2, xv.z()), w3, xv.w());
                    };
                    auto dot16 = [&](const sycl::uint4& qv, float dv) -> float {
                        return dv * ((dot4_v(qv.x(), x0) + dot4_v(qv.y(), x1)) + (dot4_v(qv.z(), x2) + dot4_v(qv.w(), x3)));
                    };
                    const float g0 = sycl::reduce_over_group(sg, dot16(q0, d0), sycl::plus<float>());
                    const float g1 = sycl::reduce_over_group(sg, dot16(q1, d1), sycl::plus<float>());
                    const float g2 = sycl::reduce_over_group(sg, dot16(q2, d2), sycl::plus<float>());
                    const float g3 = sycl::reduce_over_group(sg, dot16(q3, d3), sycl::plus<float>());
                    if (lane == 0) {
                        const float* xnm = xn + e;
                        const float sum = xnm[0 * E] * (1.0f / (1.0f + sycl::exp(-g0)))
                                        + xnm[1 * E] * (1.0f / (1.0f + sycl::exp(-g1)))
                                        + xnm[2 * E] * (1.0f / (1.0f + sycl::exp(-g2)))
                                        + xnm[3 * E] * (1.0f / (1.0f + sycl::exp(-g3)));
                        cur_out[e] = sum * 0.25f;
                    }
                    return;
                } else {
                    // M=2..4: Peak-BW bank-conflict-free float4 SLM s_lo[(m*4 + c)*64 + lane*4 + j]
                    // (16 lanes x float4 = 256B across all 32 banks uniformly in 2 cycles, 4x fewer SLM ops!)
                    // + weight-once int8 decode across M_CONST tokens!
                    const int tid = sg_id * B70_SG + lane; // 0..255 = l*16 + k (l=sg_id, c=lane>>2, j=lane&3)
                    const int c_w = lane >> 2;
                    const int j_w = lane & 3;
                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) {
                        s_lo[(m * 4 + c_w) * 64 + sg_id * 4 + j_w] = lo[static_cast<size_t>(m) * 256u + tid];
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    if (e >= E) return;

                    const sycl::uint4 q0 = *reinterpret_cast<const sycl::uint4*>(qs_base + static_cast<size_t>(0 * E + e) * 256u + l16);
                    const sycl::uint4 q1 = *reinterpret_cast<const sycl::uint4*>(qs_base + static_cast<size_t>(1 * E + e) * 256u + l16);
                    const sycl::uint4 q2 = *reinterpret_cast<const sycl::uint4*>(qs_base + static_cast<size_t>(2 * E + e) * 256u + l16);
                    const sycl::uint4 q3 = *reinterpret_cast<const sycl::uint4*>(qs_base + static_cast<size_t>(3 * E + e) * 256u + l16);
                    const float d0 = f16_bits_to_f32(ds_base[static_cast<size_t>(0 * E + e) * 8u + blk_q]);
                    const float d1 = f16_bits_to_f32(ds_base[static_cast<size_t>(1 * E + e) * 8u + blk_q]);
                    const float d2 = f16_bits_to_f32(ds_base[static_cast<size_t>(2 * E + e) * 8u + blk_q]);
                    const float d3 = f16_bits_to_f32(ds_base[static_cast<size_t>(3 * E + e) * 8u + blk_q]);

                    const uint32_t qw0[4] = {q0.x(), q0.y(), q0.z(), q0.w()};
                    const uint32_t qw1[4] = {q1.x(), q1.y(), q1.z(), q1.w()};
                    const uint32_t qw2[4] = {q2.x(), q2.y(), q2.z(), q2.w()};
                    const uint32_t qw3[4] = {q3.x(), q3.y(), q3.z(), q3.w()};
                    float a0[M_CONST], a1[M_CONST], a2[M_CONST], a3[M_CONST];
                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; a2[m] = 0.0f; a3[m] = 0.0f; }

                    auto accum_q4 = [](uint32_t q4, const sycl::float4 (&xv)[M_CONST], float (&dst)[M_CONST]) {
                        const float w0 = static_cast<float>(static_cast<int8_t>( q4        & 0xFFu));
                        const float w1 = static_cast<float>(static_cast<int8_t>((q4 >>  8) & 0xFFu));
                        const float w2 = static_cast<float>(static_cast<int8_t>((q4 >> 16) & 0xFFu));
                        const float w3 = static_cast<float>(static_cast<int8_t>((q4 >> 24) & 0xFFu));
                        #pragma unroll
                        for (int m = 0; m < M_CONST; ++m) {
                            dst[m] += mac(mac(mac(w0 * xv[m].x(), w1, xv[m].y()), w2, xv[m].z()), w3, xv[m].w());
                        }
                    };
                    const float* s_ptr = &s_lo[0] + lane * 4;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        sycl::float4 xv[M_CONST];
                        #pragma unroll
                        for (int m = 0; m < M_CONST; ++m) {
                            xv[m] = *reinterpret_cast<const sycl::float4*>(s_ptr + (m * 4 + c) * 64);
                        }
                        accum_q4(qw0[c], xv, a0);
                        accum_q4(qw1[c], xv, a1);
                        accum_q4(qw2[c], xv, a2);
                        accum_q4(qw3[c], xv, a3);
                    }

                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) {
                        const float g0 = sycl::reduce_over_group(sg, a0[m] * d0, sycl::plus<float>());
                        const float g1 = sycl::reduce_over_group(sg, a1[m] * d1, sycl::plus<float>());
                        const float g2 = sycl::reduce_over_group(sg, a2[m] * d2, sycl::plus<float>());
                        const float g3 = sycl::reduce_over_group(sg, a3[m] * d3, sycl::plus<float>());
                        if (lane == 0) {
                            const float* xnm = xn + static_cast<size_t>(m) * (4 * E) + e;
                            const float sum = xnm[0 * E] * (1.0f / (1.0f + sycl::exp(-g0)))
                                            + xnm[1 * E] * (1.0f / (1.0f + sycl::exp(-g1)))
                                            + xnm[2 * E] * (1.0f / (1.0f + sycl::exp(-g2)))
                                            + xnm[3 * E] * (1.0f / (1.0f + sycl::exp(-g3)));
                            cur_out[static_cast<size_t>(m) * E + e] = sum * 0.25f;
                        }
                    }
                    return;
                }
            }
        }
        if (e >= E) return;

        float a0[M_CONST], a1[M_CONST], a2[M_CONST], a3[M_CONST];
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; a2[m] = 0.0f; a3[m] = 0.0f; }

        if constexpr (WType == GGML_Q8_0_P) {
            const size_t total_n = static_cast<size_t>(4) * static_cast<size_t>(E);
            const uint8_t* qs_base = W_up;
            const uint16_t* ds_base = reinterpret_cast<const uint16_t*>(W_up + total_n * static_cast<size_t>(hc_lr));
            const int blk_half = lane >> 3;

            const uint8_t* q_s[4] = {
                qs_base + static_cast<size_t>(0 * E + e) * static_cast<size_t>(hc_lr),
                qs_base + static_cast<size_t>(1 * E + e) * static_cast<size_t>(hc_lr),
                qs_base + static_cast<size_t>(2 * E + e) * static_cast<size_t>(hc_lr),
                qs_base + static_cast<size_t>(3 * E + e) * static_cast<size_t>(hc_lr)
            };
            const uint16_t* d_s[4] = {
                ds_base + static_cast<size_t>(0 * E + e) * static_cast<size_t>(n_blocks),
                ds_base + static_cast<size_t>(1 * E + e) * static_cast<size_t>(n_blocks),
                ds_base + static_cast<size_t>(2 * E + e) * static_cast<size_t>(n_blocks),
                ds_base + static_cast<size_t>(3 * E + e) * static_cast<size_t>(n_blocks)
            };
            for (int b0 = 0; b0 < n_blocks; b0 += 16) {
                const int rem_b = n_blocks - b0;
                const int lim_b = (rem_b < 16) ? rem_b : 16;
                float dv0 = (lane < lim_b) ? f16_bits_to_f32(d_s[0][b0 + lane]) : 0.0f;
                float dv1 = (lane < lim_b) ? f16_bits_to_f32(d_s[1][b0 + lane]) : 0.0f;
                float dv2 = (lane < lim_b) ? f16_bits_to_f32(d_s[2][b0 + lane]) : 0.0f;
                float dv3 = (lane < lim_b) ? f16_bits_to_f32(d_s[3][b0 + lane]) : 0.0f;
                for (int bi = 0; bi < lim_b; bi += 2) {
                    const int k_off = (b0 + bi) * 32 + lane * 4;
                    sycl::float4 xv[M_CONST];
                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) {
                        xv[m] = *reinterpret_cast<const sycl::float4*>(lo + static_cast<size_t>(m) * hc_lr + k_off);
                    }
                    const uint32_t d_lane = static_cast<uint32_t>(bi + blk_half);
                    auto accum_q = [&](const uint8_t* qr, float dv, float (&acc)[M_CONST]) {
                        const uint32_t q4 = *reinterpret_cast<const uint32_t*>(qr + k_off);
                        const float d = sycl::select_from_group(sg, dv, d_lane);
                        const float w0 = static_cast<float>(static_cast<int8_t>( q4        & 0xFFu));
                        const float w1 = static_cast<float>(static_cast<int8_t>((q4 >>  8) & 0xFFu));
                        const float w2 = static_cast<float>(static_cast<int8_t>((q4 >> 16) & 0xFFu));
                        const float w3 = static_cast<float>(static_cast<int8_t>((q4 >> 24) & 0xFFu));
                        #pragma unroll
                        for (int m = 0; m < M_CONST; ++m) {
                            acc[m] = mac(acc[m], d, mac(mac(mac(w0 * xv[m].x(), w1, xv[m].y()), w2, xv[m].z()), w3, xv[m].w()));
                        }
                    };
                    accum_q(q_s[0], dv0, a0);
                    accum_q(q_s[1], dv1, a1);
                    accum_q(q_s[2], dv2, a2);
                    accum_q(q_s[3], dv3, a3);
                }
            }
        } else if constexpr (WType == GGML_Q8_0) {
            const uint8_t* wr0 = W_up + static_cast<size_t>(0 * E + e) * row_bytes;
            const uint8_t* wr1 = W_up + static_cast<size_t>(1 * E + e) * row_bytes;
            const uint8_t* wr2 = W_up + static_cast<size_t>(2 * E + e) * row_bytes;
            const uint8_t* wr3 = W_up + static_cast<size_t>(3 * E + e) * row_bytes;
            for (int b = 0; b < n_blocks; ++b) {
                const size_t boff = static_cast<size_t>(b) * 34;
                const int k0 = b * 32 + lane * 2;
                sycl::float2 xv[M_CONST];
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    xv[m] = *reinterpret_cast<const sycl::float2*>(lo + static_cast<size_t>(m) * hc_lr + k0);
                }
                auto accum_s = [&](const uint8_t* wr, float (&acc)[M_CONST]) {
                    const uint8_t* blk = wr + boff;
                    const float d = f16_bits_to_f32(rd_u16_a2(blk));
                    const uint16_t qp = reinterpret_cast<const uint16_t*>(blk + 2)[lane];
                    const float w0 = static_cast<float>(static_cast<int8_t>(qp & 0xFFu));
                    const float w1 = static_cast<float>(static_cast<int8_t>(qp >> 8));
                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) {
                        acc[m] = mac(acc[m], d, w0 * xv[m].x() + w1 * xv[m].y());
                    }
                };
                accum_s(wr0, a0);
                accum_s(wr1, a1);
                accum_s(wr2, a2);
                accum_s(wr3, a3);
            }
        } else {
            const uint8_t* wr0 = W_up + static_cast<size_t>(0 * E + e) * row_bytes;
            const uint8_t* wr1 = W_up + static_cast<size_t>(1 * E + e) * row_bytes;
            const uint8_t* wr2 = W_up + static_cast<size_t>(2 * E + e) * row_bytes;
            const uint8_t* wr3 = W_up + static_cast<size_t>(3 * E + e) * row_bytes;
            gemv_kpar_accum_row_q5_k<M_CONST>(wr0, lo, hc_lr, n_blocks, 0, lane, 1, a0);
            gemv_kpar_accum_row_q5_k<M_CONST>(wr1, lo, hc_lr, n_blocks, 0, lane, 1, a1);
            gemv_kpar_accum_row_q5_k<M_CONST>(wr2, lo, hc_lr, n_blocks, 0, lane, 1, a2);
            gemv_kpar_accum_row_q5_k<M_CONST>(wr3, lo, hc_lr, n_blocks, 0, lane, 1, a3);
        }

        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const float g0 = sycl::reduce_over_group(sg, a0[m], sycl::plus<float>());
            const float g1 = sycl::reduce_over_group(sg, a1[m], sycl::plus<float>());
            const float g2 = sycl::reduce_over_group(sg, a2[m], sycl::plus<float>());
            const float g3 = sycl::reduce_over_group(sg, a3[m], sycl::plus<float>());
            if (lane == 0) {
                const float* xnm = xn + static_cast<size_t>(m) * (4 * E) + e;
                const float sum = xnm[0 * E] * (1.0f / (1.0f + sycl::exp(-g0)))
                                + xnm[1 * E] * (1.0f / (1.0f + sycl::exp(-g1)))
                                + xnm[2 * E] * (1.0f / (1.0f + sycl::exp(-g2)))
                                + xnm[3 * E] * (1.0f / (1.0f + sycl::exp(-g3)));
                cur_out[static_cast<size_t>(m) * E + e] = sum * 0.25f;
            }
        }
    }
};

template <uint32_t WType, int M_CONST>
inline void launch_hc_up_pre_mean_typed(
    sycl::queue& q,
    const uint8_t* W_up,   // [4 * E, hc_lr]
    const float* lo,       // [M_CONST, hc_lr]
    const float* xn,       // [M_CONST, 4 * E]
    float* cur_out,        // [M_CONST, E]
    int E, int hc_lr
) {
    constexpr int WG_SG = HcUpPreMeanKernel<WType, M_CONST>::WG_SG;
    const size_t row_bytes = ggml_row_bytes(WType, hc_lr);
    const int n_blocks = hc_lr / static_cast<int>(ggml_block_elems(WType));
    const int num_wgs = (E + WG_SG - 1) / WG_SG;

    prof_emit(q.submit([&](sycl::handler& h) {
        const size_t slm_n = (WType == GGML_Q8_0_P && M_CONST > 1) ? static_cast<size_t>(M_CONST) * 256u : 1u;
        sycl::local_accessor<float, 1> s_lo(slm_n, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(num_wgs) * WG_SG * B70_SG, WG_SG * B70_SG),
            HcUpPreMeanKernel<WType, M_CONST>{W_up, lo, xn, cur_out, row_bytes, E, hc_lr, n_blocks, s_lo}
        );
    }));
}

// Wide-Batch Fused Qwen4 HC up + pre-gated mean for M in {8, 16, 32} (grf_size<128>, 0 B spill!)
// Processes 1 stream (s=0..3) at a time with ONLY acc[M_CONST] registers + 1 KB SLM s_sum -> reads W_up ONCE in 1 launch!
template <int M_CONST>
struct HcUpPreMeanWideQ8PKernel {
    static constexpr int WG_SG = 8;
    const uint8_t* W_up;
    const float* lo;
    const float* xn;
    float* cur_out;
    int E, hc_lr, n_blocks;
    sycl::local_accessor<float, 1> s_sum; // WG_SG * M_CONST floats (1 KB for M=32)

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int e     = static_cast<int>(it.get_group(0)) * WG_SG + sg_id;
        if (e >= E) return;

        const size_t total_n = static_cast<size_t>(4) * static_cast<size_t>(E);
        const uint8_t* qs_base = W_up;
        const uint16_t* ds_base = reinterpret_cast<const uint16_t*>(W_up + total_n * static_cast<size_t>(hc_lr));
        const int blk_half = lane >> 3;
        float* my_sum = &s_sum[0] + sg_id * M_CONST;

        for (int s = 0; s < 4; ++s) {
            const uint8_t* qr = qs_base + static_cast<size_t>(s * E + e) * static_cast<size_t>(hc_lr);
            const uint16_t* dr = ds_base + static_cast<size_t>(s * E + e) * static_cast<size_t>(n_blocks);
            float acc[M_CONST];
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

            for (int b0 = 0; b0 < n_blocks; b0 += 16) {
                const int rem_b = n_blocks - b0;
                const int lim_b = (rem_b < 16) ? rem_b : 16;
                const float d_vec = (lane < lim_b) ? f16_bits_to_f32(dr[b0 + lane]) : 0.0f;
                for (int bi = 0; bi < lim_b; bi += 2) {
                    const int k_off = (b0 + bi) * 32 + lane * 4;
                    const uint32_t q4 = *reinterpret_cast<const uint32_t*>(qr + k_off);
                    const float d = sycl::select_from_group(sg, d_vec, static_cast<uint32_t>(bi + blk_half));
                    const float w0 = static_cast<float>(static_cast<int8_t>( q4        & 0xFFu));
                    const float w1 = static_cast<float>(static_cast<int8_t>((q4 >>  8) & 0xFFu));
                    const float w2 = static_cast<float>(static_cast<int8_t>((q4 >> 16) & 0xFFu));
                    const float w3 = static_cast<float>(static_cast<int8_t>((q4 >> 24) & 0xFFu));
                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) {
                        const sycl::float4 xv = *reinterpret_cast<const sycl::float4*>(lo + static_cast<size_t>(m) * hc_lr + k_off);
                        acc[m] = mac(acc[m], d, mac(mac(mac(w0 * xv.x(), w1, xv.y()), w2, xv.z()), w3, xv.w()));
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                const float g = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                if (lane == 0) {
                    const float xnv = xn[static_cast<size_t>(m) * (4 * E) + static_cast<size_t>(s) * E + e];
                    const float term = xnv * (1.0f / (1.0f + sycl::exp(-g)));
                    if (s == 0)      my_sum[m] = term;
                    else if (s < 3)  my_sum[m] += term;
                    else             cur_out[static_cast<size_t>(m) * E + e] = (my_sum[m] + term) * 0.25f;
                }
            }
        }
    }
};

template <int M_CONST>
inline void launch_hc_up_pre_mean_wide_q8p(
    sycl::queue& q,
    const uint8_t* W_up, const float* lo, const float* xn, float* cur_out,
    int E, int hc_lr
) {
    constexpr int WG_SG = HcUpPreMeanWideQ8PKernel<M_CONST>::WG_SG;
    const int n_blocks = hc_lr / 32;
    const int num_wgs = (E + WG_SG - 1) / WG_SG;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_sum(WG_SG * M_CONST, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(num_wgs) * WG_SG * B70_SG, WG_SG * B70_SG),
            HcUpPreMeanWideQ8PKernel<M_CONST>{W_up, lo, xn, cur_out, E, hc_lr, n_blocks, s_sum}
        );
    }));
}

// High-BW ESIMD Q8_0_P HC Up + Pre-Gated Mean (hc=4, hc_lr=256, M=1..4, ZERO SLM, ZERO barriers, grf_size<128>!)
// 1 HW thread per e (2048 threads = 100% 32-core BMG fill!), 8 x 128B LSC weight bursts + 4 x 16B scale loads!
// Wave-8C: the M_CONST > 1 branch reproduces the M=1 dot128 order per row, so
// verify mode runs M = 2..8 here too; M_CONST > 4 compiles in the wide GRF.
template <int M_CONST>
struct HcUpPreMeanQ8PEsimdKernel {
    static_assert(M_CONST >= 1 && M_CONST <= 8, "HcUpPreMeanQ8PEsimdKernel: M_CONST 1..8");
    const uint8_t* W_up;
    const float* lo;
    const float* xn;
    float* cur_out;
    int E;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<::b70::verify_wide_grf(M_CONST, 4)>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<16>};
        if constexpr (M_CONST >= 6) {
            constexpr int WG = 8;
            es::slm_init(static_cast<uint32_t>(WG * M_CONST * sizeof(float)));
        }
        const int e = static_cast<int>(it.get_global_id(0));
        if (e >= E) return;

        const size_t total_n = static_cast<size_t>(4) * static_cast<size_t>(E);
        const uint8_t* qs_base = W_up;
        const uint16_t* ds_base = reinterpret_cast<const uint16_t*>(W_up + total_n * 256u);

        if constexpr (M_CONST == 1) {
            // Keep all 256 floats of lo resident in 16 GRFs + issue 4x 128B weight loads back-to-back per half (4x MLP!)
            es::simd<float, 64> lo0 = es::block_load<float, 64>(lo +   0, al);
            es::simd<float, 64> lo1 = es::block_load<float, 64>(lo +  64, al);
            es::simd<float, 64> lo2 = es::block_load<float, 64>(lo + 128, al);
            es::simd<float, 64> lo3 = es::block_load<float, 64>(lo + 192, al);
            const size_t r0 = static_cast<size_t>(0 * E + e);
            const size_t r1 = static_cast<size_t>(1 * E + e);
            const size_t r2 = static_cast<size_t>(2 * E + e);
            const size_t r3 = static_cast<size_t>(3 * E + e);
            es::simd<uint16_t, 8> du0 = es::block_load<uint16_t, 8>(ds_base + r0 * 8u, al);
            es::simd<uint16_t, 8> du1 = es::block_load<uint16_t, 8>(ds_base + r1 * 8u, al);
            es::simd<uint16_t, 8> du2 = es::block_load<uint16_t, 8>(ds_base + r2 * 8u, al);
            es::simd<uint16_t, 8> du3 = es::block_load<uint16_t, 8>(ds_base + r3 * 8u, al);
            es::simd<uint32_t, 32> q00 = es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t*>(qs_base + r0 * 256u), al);
            es::simd<uint32_t, 32> q10 = es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t*>(qs_base + r1 * 256u), al);
            es::simd<uint32_t, 32> q20 = es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t*>(qs_base + r2 * 256u), al);
            es::simd<uint32_t, 32> q30 = es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t*>(qs_base + r3 * 256u), al);

            const es::simd<float, 8> df0 = es::simd<sycl::half, 8>(du0.bit_cast_view<sycl::half>());
            const es::simd<float, 8> df1 = es::simd<sycl::half, 8>(du1.bit_cast_view<sycl::half>());
            const es::simd<float, 8> df2 = es::simd<sycl::half, 8>(du2.bit_cast_view<sycl::half>());
            const es::simd<float, 8> df3 = es::simd<sycl::half, 8>(du3.bit_cast_view<sycl::half>());

            auto dot128 = [&](es::simd<uint32_t, 32>& qw, const es::simd<float, 8>& df, int off_d,
                              es::simd<float, 64>& la, es::simd<float, 64>& lb) SYCL_ESIMD_FUNCTION -> es::simd<float, 32> {
                auto cb = qw.bit_cast_view<int8_t>();
                es::simd<float, 32> a = (es::simd<float, 32>(cb.template select<32, 1>( 0)) * float(df[off_d + 0])) * la.template select<32, 1>( 0);
                a += (es::simd<float, 32>(cb.template select<32, 1>(32)) * float(df[off_d + 1])) * la.template select<32, 1>(32);
                a += (es::simd<float, 32>(cb.template select<32, 1>(64)) * float(df[off_d + 2])) * lb.template select<32, 1>( 0);
                a += (es::simd<float, 32>(cb.template select<32, 1>(96)) * float(df[off_d + 3])) * lb.template select<32, 1>(32);
                return a;
            };

            es::simd<uint32_t, 32> q01 = es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t*>(qs_base + r0 * 256u + 128u), al);
            es::simd<uint32_t, 32> q11 = es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t*>(qs_base + r1 * 256u + 128u), al);
            es::simd<uint32_t, 32> q21 = es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t*>(qs_base + r2 * 256u + 128u), al);
            es::simd<uint32_t, 32> q31 = es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t*>(qs_base + r3 * 256u + 128u), al);

            const es::simd<float, 32> a0 = dot128(q00, df0, 0, lo0, lo1) + dot128(q01, df0, 4, lo2, lo3);
            const es::simd<float, 32> a1 = dot128(q10, df1, 0, lo0, lo1) + dot128(q11, df1, 4, lo2, lo3);
            const es::simd<float, 32> a2 = dot128(q20, df2, 0, lo0, lo1) + dot128(q21, df2, 4, lo2, lo3);
            const es::simd<float, 32> a3 = dot128(q30, df3, 0, lo0, lo1) + dot128(q31, df3, 4, lo2, lo3);

            const float g0 = es::reduce<float>(a0, std::plus<>{});
            const float g1 = es::reduce<float>(a1, std::plus<>{});
            const float g2 = es::reduce<float>(a2, std::plus<>{});
            const float g3 = es::reduce<float>(a3, std::plus<>{});
            const float s0 = xn[r0] * (1.0f / (1.0f + es::exp(-g0)));
            const float s1 = __builtin_fmaf(xn[r1], 1.0f / (1.0f + es::exp(-g1)), s0);
            const float s2 = __builtin_fmaf(xn[r2], 1.0f / (1.0f + es::exp(-g2)), s1);
            const float sum = __builtin_fmaf(xn[r3], 1.0f / (1.0f + es::exp(-g3)), s2);
            cur_out[e] = sum * 0.25f;
        } else if constexpr (M_CONST >= 6) {
            // M=6..8: ESIMD stays at 128 GRFs. Keep the packed weight row (q0,q1,df = 5 GRFs) live
            // for 1x DRAM weight read, iterate m with #pragma nounroll using 256 B WG-local SLM for
            // per-thread sum[m] -> PROVEN 0 B spill, 0 B private, 0-ULP identical to M=1!
            const int lid = static_cast<int>(it.get_local_id(0));
            const uint32_t sum_base = static_cast<uint32_t>(lid * M_CONST * sizeof(float));

            #pragma nounroll
            for (int s = 0; s < 4; ++s) {
                const size_t row = static_cast<size_t>(s * E + e);
                es::simd<uint16_t, 8> d_u16 = es::block_load<uint16_t, 8>(ds_base + row * 8u, al);
                const es::simd<float, 8> df = es::simd<sycl::half, 8>(d_u16.bit_cast_view<sycl::half>());
                es::simd<uint32_t, 32> q0 = es::block_load<uint32_t, 32>(
                    reinterpret_cast<const uint32_t*>(qs_base + row * 256u), al);
                es::simd<uint32_t, 32> q1 = es::block_load<uint32_t, 32>(
                    reinterpret_cast<const uint32_t*>(qs_base + row * 256u + 128u), al);
                auto cb0 = q0.bit_cast_view<int8_t>();
                auto cb1 = q1.bit_cast_view<int8_t>();
                #pragma nounroll
                for (int m = 0; m < M_CONST; ++m) {
                    const float* lom = lo + static_cast<size_t>(m) * 256u;
                    es::simd<float, 32> a0 = es::simd<float, 32>(cb0.template select<32, 1>(0)) * float(df[0]) * es::block_load<float, 32>(lom + 0, al);
                    a0 += es::simd<float, 32>(cb0.template select<32, 1>(32)) * float(df[1]) * es::block_load<float, 32>(lom + 32, al);
                    a0 += es::simd<float, 32>(cb0.template select<32, 1>(64)) * float(df[2]) * es::block_load<float, 32>(lom + 64, al);
                    a0 += es::simd<float, 32>(cb0.template select<32, 1>(96)) * float(df[3]) * es::block_load<float, 32>(lom + 96, al);
                    es::simd<float, 32> a1 = es::simd<float, 32>(cb1.template select<32, 1>(0)) * float(df[4]) * es::block_load<float, 32>(lom + 128, al);
                    a1 += es::simd<float, 32>(cb1.template select<32, 1>(32)) * float(df[5]) * es::block_load<float, 32>(lom + 160, al);
                    a1 += es::simd<float, 32>(cb1.template select<32, 1>(64)) * float(df[6]) * es::block_load<float, 32>(lom + 192, al);
                    a1 += es::simd<float, 32>(cb1.template select<32, 1>(96)) * float(df[7]) * es::block_load<float, 32>(lom + 224, al);
                    const float gv = es::reduce<float>(a0 + a1, std::plus<>{});
                    const float xv = xn[static_cast<size_t>(m) * total_n + row];
                    const float sg = 1.0f / (1.0f + es::exp(-gv));
                    const uint32_t soff = sum_base + static_cast<uint32_t>(m * sizeof(float));
                    float acc_s;
                    if (s == 0) acc_s = xv * sg;
                    else        acc_s = __builtin_fmaf(xv, sg, es::slm_scalar_load<float>(soff));
                    if (s == 3) cur_out[static_cast<size_t>(m) * static_cast<size_t>(E) + static_cast<size_t>(e)] = acc_s * 0.25f;
                    else        es::slm_scalar_store<float>(soff, acc_s);
                }
            }
        } else {
            // M=2..5: fuse all 4 streams into ONE K-loop -> 4x less lo L1 traffic + 4x weight MLP, ZERO SLM/barriers!
            float sum[M_CONST];
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) sum[m] = 0.0f;

            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const size_t row = static_cast<size_t>(s * E + e);
                es::simd<uint16_t, 8> d_u16 = es::block_load<uint16_t, 8>(ds_base + row * 8u, al);
                const es::simd<float, 8> df = es::simd<sycl::half, 8>(d_u16.bit_cast_view<sycl::half>());
                es::simd<uint32_t, 32> q0 = es::block_load<uint32_t, 32>(
                    reinterpret_cast<const uint32_t*>(qs_base + row * 256u), al);
                es::simd<uint32_t, 32> q1 = es::block_load<uint32_t, 32>(
                    reinterpret_cast<const uint32_t*>(qs_base + row * 256u + 128u), al);
                // Match M_CONST==1 dot128(q00) + dot128(q01) reduction order for 0-ULP M=1..5 parity!
                es::simd<float, 32> a0[M_CONST];
                es::simd<float, 32> a1[M_CONST];
                {
                    auto cb0 = q0.bit_cast_view<int8_t>();
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const es::simd<float, 32> wfd = es::simd<float, 32>(cb0.template select<32, 1>(j * 32)) * float(df[j]);
                        const int k_off = j * 32;
                        #pragma unroll
                        for (int m = 0; m < M_CONST; ++m) {
                            const es::simd<float, 32> lv = es::block_load<float, 32>(lo + static_cast<size_t>(m) * 256u + k_off, al);
                            if (j == 0) a0[m] = wfd * lv;
                            else        a0[m] += wfd * lv;
                        }
                    }
                }
                {
                    auto cb1 = q1.bit_cast_view<int8_t>();
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const es::simd<float, 32> wfd = es::simd<float, 32>(cb1.template select<32, 1>(j * 32)) * float(df[4 + j]);
                        const int k_off = (4 + j) * 32;
                        #pragma unroll
                        for (int m = 0; m < M_CONST; ++m) {
                            const es::simd<float, 32> lv = es::block_load<float, 32>(lo + static_cast<size_t>(m) * 256u + k_off, al);
                            if (j == 0) a1[m] = wfd * lv;
                            else        a1[m] += wfd * lv;
                        }
                    }
                }
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    const float gv = es::reduce<float>(a0[m] + a1[m], std::plus<>{});
                    const float xv = xn[static_cast<size_t>(m) * total_n + row];
                    const float sg = 1.0f / (1.0f + es::exp(-gv));
                    if (s == 0) sum[m] = xv * sg;
                    else        sum[m] = __builtin_fmaf(xv, sg, sum[m]);
                }
            }
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                cur_out[static_cast<size_t>(m) * static_cast<size_t>(E) + static_cast<size_t>(e)] = sum[m] * 0.25f;
            }
        }
    }
};

template <int M_CONST>
inline void launch_hc_up_pre_mean_q8p_esimd(
    sycl::queue& q, const uint8_t* W_up, const float* lo, const float* xn, float* cur_out, int E
) {
    // Wave-8F: M = 6..8 at E = 2048 -> paired-row kernel (xe2_xebit4.hpp, 0-ULP vs M=1, 1.18-1.28x cold).
    if constexpr (M_CONST >= 6) {
        if (E == hcup_w8f::E) {
            prof_emit(q.parallel_for(
                sycl::nd_range<1>(2 * hcup_w8f::E, hcup_w8f::WG),
                HcUpPreMeanQ8PPairedEsimdKernel<M_CONST>{W_up, lo, xn, cur_out}));
            return;
        }
    }
    // WG=8 (256 WGs = 2048 HW threads, 0 SLM, 0 barriers): identical 1x BW, half NEO IOH rwlock skew on TP=2/4!
    constexpr int WG = 8;
    const size_t glob = static_cast<size_t>((E + WG - 1) / WG) * WG;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(glob, WG),
        HcUpPreMeanQ8PEsimdKernel<M_CONST>{W_up, lo, xn, cur_out, E}
    ));
}

// High-BW ESIMD Lossless BF16 HC Up + Pre-Gated Mean (hc=4, hc_lr=256, M=1..4, ZERO SLM, ZERO barriers, grf_size<128>!)
// 1 HW thread per e (2048 threads = 100% 32-core BMG fill!), 4x 128B LSC weight bursts back-to-back per 64-elem chunk!
// Wave-8C: per-row order (k = 0, 64, 128, 192, then streams 0..3) matches M=1,
// so verify mode runs M = 2..8 here; M_CONST > 4 compiles in the wide GRF.
template <int M_CONST>
struct HcUpPreMeanBf16EsimdKernel {
    static_assert(M_CONST >= 1 && M_CONST <= 8, "HcUpPreMeanBf16EsimdKernel: M_CONST 1..8");
    const uint16_t* W_up;
    const float* lo;
    const float* xn;
    float* cur_out;
    int E;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<::b70::verify_wide_grf(M_CONST, 4)>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<16>};
        if constexpr (M_CONST >= 6) {
            constexpr int WG = 8;
            es::slm_init(static_cast<uint32_t>(WG * M_CONST * sizeof(float)));
        }
        const int e = static_cast<int>(it.get_global_id(0));
        if (e >= E) return;

        const size_t total_n = static_cast<size_t>(4) * static_cast<size_t>(E);
        if constexpr (M_CONST == 1) {
            es::simd<float, 64> lo0 = es::block_load<float, 64>(lo +   0, al);
            es::simd<float, 64> lo1 = es::block_load<float, 64>(lo +  64, al);
            es::simd<float, 64> lo2 = es::block_load<float, 64>(lo + 128, al);
            es::simd<float, 64> lo3 = es::block_load<float, 64>(lo + 192, al);

            const size_t r0 = static_cast<size_t>(0 * E + e);
            const size_t r1 = static_cast<size_t>(1 * E + e);
            const size_t r2 = static_cast<size_t>(2 * E + e);
            const size_t r3 = static_cast<size_t>(3 * E + e);
            const uint16_t* w0 = W_up + r0 * 256u;
            const uint16_t* w1 = W_up + r1 * 256u;
            const uint16_t* w2 = W_up + r2 * 256u;
            const uint16_t* w3 = W_up + r3 * 256u;

            es::simd<float, 64> a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            auto step64 = [&](int k, const es::simd<float, 64>& lv) SYCL_ESIMD_FUNCTION {
                es::simd<uint16_t, 64> b0 = es::block_load<uint16_t, 64>(w0 + k, al);
                es::simd<uint16_t, 64> b1 = es::block_load<uint16_t, 64>(w1 + k, al);
                es::simd<uint16_t, 64> b2 = es::block_load<uint16_t, 64>(w2 + k, al);
                es::simd<uint16_t, 64> b3 = es::block_load<uint16_t, 64>(w3 + k, al);
                es::simd<uint32_t, 64> u0 = es::simd<uint32_t, 64>(b0) << 16u;
                a0 += u0.bit_cast_view<float>() * lv;
                es::simd<uint32_t, 64> u1 = es::simd<uint32_t, 64>(b1) << 16u;
                a1 += u1.bit_cast_view<float>() * lv;
                es::simd<uint32_t, 64> u2 = es::simd<uint32_t, 64>(b2) << 16u;
                a2 += u2.bit_cast_view<float>() * lv;
                es::simd<uint32_t, 64> u3 = es::simd<uint32_t, 64>(b3) << 16u;
                a3 += u3.bit_cast_view<float>() * lv;
            };
            step64(  0, lo0);
            step64( 64, lo1);
            step64(128, lo2);
            step64(192, lo3);

            const float g0 = es::reduce<float>(a0, std::plus<>{});
            const float g1 = es::reduce<float>(a1, std::plus<>{});
            const float g2 = es::reduce<float>(a2, std::plus<>{});
            const float g3 = es::reduce<float>(a3, std::plus<>{});
            const float s0 = xn[r0] * (1.0f / (1.0f + es::exp(-g0)));
            const float s1 = __builtin_fmaf(xn[r1], 1.0f / (1.0f + es::exp(-g1)), s0);
            const float s2 = __builtin_fmaf(xn[r2], 1.0f / (1.0f + es::exp(-g2)), s1);
            const float sum = __builtin_fmaf(xn[r3], 1.0f / (1.0f + es::exp(-g3)), s2);
            cur_out[e] = sum * 0.25f;
        } else if constexpr (M_CONST >= 6) {
            // M=6..8: keep the 256-BF16 weight row in 8 GRFs (1x DRAM read!) and iterate m with
            // #pragma nounroll using 256 B WG-local SLM for per-thread sum[m] -> PROVEN 0 B spill at 128-GRF!
            const int lid = static_cast<int>(it.get_local_id(0));
            const uint32_t sum_base = static_cast<uint32_t>(lid * M_CONST * sizeof(float));

            #pragma nounroll
            for (int s = 0; s < 4; ++s) {
                const size_t row = static_cast<size_t>(s * E + e);
                const uint16_t* wr = W_up + row * 256u;
                es::simd<uint16_t, 64> b0 = es::block_load<uint16_t, 64>(wr +   0, al);
                es::simd<uint16_t, 64> b1 = es::block_load<uint16_t, 64>(wr +  64, al);
                es::simd<uint16_t, 64> b2 = es::block_load<uint16_t, 64>(wr + 128, al);
                es::simd<uint16_t, 64> b3 = es::block_load<uint16_t, 64>(wr + 192, al);
                #pragma nounroll
                for (int m = 0; m < M_CONST; ++m) {
                    const float* lom = lo + static_cast<size_t>(m) * 256u;
                    es::simd<float, 64> acc = 0.0f;
                    {
                        es::simd<uint32_t, 64> u = es::simd<uint32_t, 64>(b0) << 16u;
                        acc += u.bit_cast_view<float>() * es::block_load<float, 64>(lom +   0, al);
                    }
                    {
                        es::simd<uint32_t, 64> u = es::simd<uint32_t, 64>(b1) << 16u;
                        acc += u.bit_cast_view<float>() * es::block_load<float, 64>(lom +  64, al);
                    }
                    {
                        es::simd<uint32_t, 64> u = es::simd<uint32_t, 64>(b2) << 16u;
                        acc += u.bit_cast_view<float>() * es::block_load<float, 64>(lom + 128, al);
                    }
                    {
                        es::simd<uint32_t, 64> u = es::simd<uint32_t, 64>(b3) << 16u;
                        acc += u.bit_cast_view<float>() * es::block_load<float, 64>(lom + 192, al);
                    }
                    const float gv = es::reduce<float>(acc, std::plus<>{});
                    const float xv = xn[static_cast<size_t>(m) * total_n + row];
                    const float sg = 1.0f / (1.0f + es::exp(-gv));
                    const uint32_t soff = sum_base + static_cast<uint32_t>(m * sizeof(float));
                    float acc_s;
                    if (s == 0) acc_s = xv * sg;
                    else        acc_s = __builtin_fmaf(xv, sg, es::slm_scalar_load<float>(soff));
                    if (s == 3) cur_out[static_cast<size_t>(m) * static_cast<size_t>(E) + static_cast<size_t>(e)] = acc_s * 0.25f;
                    else        es::slm_scalar_store<float>(soff, acc_s);
                }
            }
        } else {
            float sum[M_CONST];
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) sum[m] = 0.0f;

            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const size_t row = static_cast<size_t>(s * E + e);
                const uint16_t* wr = W_up + row * 256u;
                es::simd<float, 64> acc[M_CONST];
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;
                #pragma unroll
                for (int k = 0; k < 256; k += 64) {
                    es::simd<uint16_t, 64> b = es::block_load<uint16_t, 64>(wr + k, al);
                    es::simd<uint32_t, 64> u = es::simd<uint32_t, 64>(b) << 16u;
                    const es::simd<float, 64> wv = u.bit_cast_view<float>();
                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) {
                        acc[m] += wv * es::block_load<float, 64>(lo + static_cast<size_t>(m) * 256u + k, al);
                    }
                }
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    const float gv = es::reduce<float>(acc[m], std::plus<>{});
                    const float xv = xn[static_cast<size_t>(m) * total_n + row];
                    const float sg = 1.0f / (1.0f + es::exp(-gv));
                    if (s == 0) sum[m] = xv * sg;
                    else        sum[m] = __builtin_fmaf(xv, sg, sum[m]);
                }
            }
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                cur_out[static_cast<size_t>(m) * static_cast<size_t>(E) + static_cast<size_t>(e)] = sum[m] * 0.25f;
            }
        }
    }
};

template <int M_CONST>
inline void launch_hc_up_pre_mean_bf16_esimd(
    sycl::queue& q, const uint16_t* W_up, const float* lo, const float* xn, float* cur_out, int E
) {
    // WG=8 (256 WGs = 2048 HW threads, 0 SLM, 0 barriers): identical 1x BW, half NEO IOH rwlock skew on TP=2/4!
    constexpr int WG = 8;
    const size_t glob = static_cast<size_t>((E + WG - 1) / WG) * WG;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(glob, WG),
        HcUpPreMeanBf16EsimdKernel<M_CONST>{W_up, lo, xn, cur_out, E}
    ));
}

inline void launch_hc_up_pre_mean(
    sycl::queue& q, uint32_t wtype,
    const uint8_t* W_up, const float* lo, const float* xn, float* cur_out,
    int E, int hc_lr, int M
) {
    static const bool use_esimd = env_flag("B70_ESIMD_DECODE", true);
    const bool vmode = ::b70::verify_mode_on();
    const bool q8p_esimd_shape = use_esimd && hc_lr == 256 &&
                                 ((reinterpret_cast<uintptr_t>(W_up) & 15u) == 0u) &&
                                 ((reinterpret_cast<uintptr_t>(lo) & 15u) == 0u);
    auto dispatch_t = [&](auto tag, const float* loc, const float* xnc, float* outc, int chunk) {
        constexpr uint32_t T = decltype(tag)::value;
        if constexpr (T == GGML_BF16) {
            const uint16_t* wb = reinterpret_cast<const uint16_t*>(W_up);
            with_rows_1to8(chunk, [&](auto mt) {
                launch_hc_up_pre_mean_bf16_esimd<decltype(mt)::value>(q, wb, loc, xnc, outc, E);
            });
        } else {
            if constexpr (T == GGML_Q8_0_P) {
                if (use_esimd && (chunk <= 4 || (vmode && chunk <= ::b70::kVerifyChunkMax)) && hc_lr == 256 &&
                    ((reinterpret_cast<uintptr_t>(W_up) & 15u) == 0u) &&
                    ((reinterpret_cast<uintptr_t>(loc) & 15u) == 0u)) {
                    with_rows_1to8(chunk, [&](auto mt) {
                        launch_hc_up_pre_mean_q8p_esimd<decltype(mt)::value>(q, W_up, loc, xnc, outc, E);
                    });
                    return;
                }
                if (chunk == 32)      { launch_hc_up_pre_mean_wide_q8p<32>(q, W_up, loc, xnc, outc, E, hc_lr); return; }
                else if (chunk == 16) { launch_hc_up_pre_mean_wide_q8p<16>(q, W_up, loc, xnc, outc, E, hc_lr); return; }
                else if (chunk == 8)  { launch_hc_up_pre_mean_wide_q8p<8>(q, W_up, loc, xnc, outc, E, hc_lr); return; }
                else if (chunk == 7)  { launch_hc_up_pre_mean_wide_q8p<7>(q, W_up, loc, xnc, outc, E, hc_lr); return; }
                else if (chunk == 6)  { launch_hc_up_pre_mean_wide_q8p<6>(q, W_up, loc, xnc, outc, E, hc_lr); return; }
                else if (chunk == 5)  { launch_hc_up_pre_mean_wide_q8p<5>(q, W_up, loc, xnc, outc, E, hc_lr); return; }
            }
            if (chunk == 1)      launch_hc_up_pre_mean_typed<T, 1>(q, W_up, loc, xnc, outc, E, hc_lr);
            else if (chunk == 2) launch_hc_up_pre_mean_typed<T, 2>(q, W_up, loc, xnc, outc, E, hc_lr);
            else if (chunk == 3) launch_hc_up_pre_mean_typed<T, 3>(q, W_up, loc, xnc, outc, E, hc_lr);
            else                 launch_hc_up_pre_mean_typed<T, 4>(q, W_up, loc, xnc, outc, E, hc_lr);
        }
    };
    // Wave-8C verify width: BF16 ESIMD and (on its shape) Q8_0_P ESIMD keep the
    // M=1 per-row order -> 8 rows; Q8_0 / Q5_K typed -> 4 (their chunk cap);
    // Q8_0_P typed / wide kernels change WG_SG with M -> 1 row.
    const int vmax = (wtype == GGML_BF16 || (wtype == GGML_Q8_0_P && q8p_esimd_shape)) ? ::b70::kVerifyChunkMax
                   : ((wtype == GGML_Q8_0_P) ? 1 : 4);
    const int base_ch = (wtype == GGML_Q8_0_P) ? 32 : ((wtype == GGML_BF16 && vmode) ? ::b70::kVerifyChunkMax : 4);
    const int max_ch = ::b70::verify_chunk_cap(base_ch, vmax);
    int off = 0;
    while (off < M) {
        const int rem = M - off;
        const int chunk = (rem >= 32 && max_ch >= 32) ? 32 :
                          ((rem >= 16 && max_ch >= 16) ? 16 :
                          ((rem >= 8  && max_ch >= 8)  ? 8  :
                          ((rem > max_ch) ? max_ch : rem)));
        const float* loc  = lo + static_cast<size_t>(off) * hc_lr;
        const float* xnc  = xn + static_cast<size_t>(off) * (4 * E);
        float* outc       = cur_out + static_cast<size_t>(off) * E;
        if (wtype == GGML_Q8_0_P)      dispatch_t(std::integral_constant<uint32_t, GGML_Q8_0_P>{}, loc, xnc, outc, chunk);
        else if (wtype == GGML_Q8_0)   dispatch_t(std::integral_constant<uint32_t, GGML_Q8_0>{},   loc, xnc, outc, chunk);
        else if (wtype == GGML_BF16)   dispatch_t(std::integral_constant<uint32_t, GGML_BF16>{},   loc, xnc, outc, chunk);
        else                           dispatch_t(std::integral_constant<uint32_t, GGML_Q5_K>{},   loc, xnc, outc, chunk);
        off += chunk;
    }
}

// Fused Shared-Expert Gate + Up + SwiGLU K-parallel GEMV (grf_size<128>, 0 B spill!)
template <uint32_t WType, int WG_SG, int M_CONST>
struct ShexpGateUpSwigluKernel {
    static_assert(WG_SG <= B70_SG, "WG_SG must be <= 16 for 1-SG final reduction");
    const uint8_t* W_gate;
    const uint8_t* W_up;
    const float* X;
    float* act_out;
    size_t row_bytes;
    int N, K, n_blocks;
    sycl::local_accessor<float, 1> s_g;
    sycl::local_accessor<float, 1> s_u;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int row   = static_cast<int>(it.get_group(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());

        float ag[M_CONST], au[M_CONST];
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }

        if constexpr (WType == GGML_Q8_0_P) {
            const int blk_half = lane >> 3;
            const size_t d_off = static_cast<size_t>(W_up ? N : (2 * N)) * static_cast<size_t>(K);
            const uint8_t* qg = W_gate + static_cast<size_t>(row) * static_cast<size_t>(K);
            const uint8_t* qu = W_up ? (W_up + static_cast<size_t>(row) * static_cast<size_t>(K))
                                     : (W_gate + static_cast<size_t>(row + N) * static_cast<size_t>(K));
            const uint16_t* dg = reinterpret_cast<const uint16_t*>(W_gate + d_off) + static_cast<size_t>(row) * static_cast<size_t>(n_blocks);
            const uint16_t* du = W_up ? (reinterpret_cast<const uint16_t*>(W_up + d_off) + static_cast<size_t>(row) * static_cast<size_t>(n_blocks))
                                      : (reinterpret_cast<const uint16_t*>(W_gate + d_off) + static_cast<size_t>(row + N) * static_cast<size_t>(n_blocks));
            const int total_pairs = n_blocks >> 1;
            const int p_per_sg = (total_pairs + WG_SG - 1) / WG_SG;
            const int b_start = (sg_id * p_per_sg) * 2;
            int b_end = b_start + p_per_sg * 2;
            if (b_end > n_blocks) b_end = n_blocks;
            for (int b0 = b_start; b0 < b_end; b0 += 16) {
                const int rem_b = b_end - b0;
                const int lim_b = (rem_b < 16) ? rem_b : 16;
                const float dg_v = (lane < lim_b) ? f16_bits_to_f32(dg[b0 + lane]) : 0.0f;
                const float du_v = (lane < lim_b) ? f16_bits_to_f32(du[b0 + lane]) : 0.0f;
                for (int bi = 0; bi < lim_b; bi += 2) {
                    const int k_off = (b0 + bi) * 32 + lane * 4;
                    const uint32_t d_lane = static_cast<uint32_t>(bi + blk_half);
                    const float dgs = sycl::select_from_group(sg, dg_v, d_lane);
                    const float dus = sycl::select_from_group(sg, du_v, d_lane);
                    const uint32_t gq = *reinterpret_cast<const uint32_t*>(qg + k_off);
                    const uint32_t uq = *reinterpret_cast<const uint32_t*>(qu + k_off);
                    const float gw0 = static_cast<float>(static_cast<int8_t>( gq        & 0xFFu));
                    const float gw1 = static_cast<float>(static_cast<int8_t>((gq >>  8) & 0xFFu));
                    const float gw2 = static_cast<float>(static_cast<int8_t>((gq >> 16) & 0xFFu));
                    const float gw3 = static_cast<float>(static_cast<int8_t>((gq >> 24) & 0xFFu));
                    const float uw0 = static_cast<float>(static_cast<int8_t>( uq        & 0xFFu));
                    const float uw1 = static_cast<float>(static_cast<int8_t>((uq >>  8) & 0xFFu));
                    const float uw2 = static_cast<float>(static_cast<int8_t>((uq >> 16) & 0xFFu));
                    const float uw3 = static_cast<float>(static_cast<int8_t>((uq >> 24) & 0xFFu));
                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) {
                        const sycl::float4 xv = *reinterpret_cast<const sycl::float4*>(X + static_cast<size_t>(m) * K + k_off);
                        ag[m] = mac(ag[m], dgs, mac(mac(mac(gw0 * xv.x(), gw1, xv.y()), gw2, xv.z()), gw3, xv.w()));
                        au[m] = mac(au[m], dus, mac(mac(mac(uw0 * xv.x(), uw1, xv.y()), uw2, xv.z()), uw3, xv.w()));
                    }
                }
            }
        } else if constexpr (WType == GGML_Q8_0) {
            const uint8_t* wg_row = W_gate + static_cast<size_t>(row) * row_bytes;
            const uint8_t* wu_row = W_up ? (W_up + static_cast<size_t>(row) * row_bytes)
                                         : (W_gate + static_cast<size_t>(row + N) * row_bytes);
            for (int b = sg_id; b < n_blocks; b += WG_SG) {
                const size_t boff = static_cast<size_t>(b) * 34;
                const uint8_t* bg = wg_row + boff;
                const uint8_t* bu = wu_row + boff;
                const float dg = f16_bits_to_f32(rd_u16_a2(bg));
                const float du = f16_bits_to_f32(rd_u16_a2(bu));
                const uint16_t pg = reinterpret_cast<const uint16_t*>(bg + 2)[lane];
                const uint16_t pu = reinterpret_cast<const uint16_t*>(bu + 2)[lane];
                const float wg0 = static_cast<float>(static_cast<int8_t>(pg & 0xFFu));
                const float wg1 = static_cast<float>(static_cast<int8_t>(pg >> 8));
                const float wu0 = static_cast<float>(static_cast<int8_t>(pu & 0xFFu));
                const float wu1 = static_cast<float>(static_cast<int8_t>(pu >> 8));
                const int k0 = b * 32 + lane * 2;
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    const sycl::float2 xv = *reinterpret_cast<const sycl::float2*>(X + static_cast<size_t>(m) * K + k0);
                    ag[m] = mac(ag[m], dg, wg0 * xv.x() + wg1 * xv.y());
                    au[m] = mac(au[m], du, wu0 * xv.x() + wu1 * xv.y());
                }
            }
        } else {
            const uint8_t* wg_row = W_gate + static_cast<size_t>(row) * row_bytes;
            const uint8_t* wu_row = W_up ? (W_up + static_cast<size_t>(row) * row_bytes)
                                         : (W_gate + static_cast<size_t>(row + N) * row_bytes);
            gemv_kpar_accum_row_q5_k<M_CONST>(wg_row, X, K, n_blocks, sg_id, lane, WG_SG, ag);
            gemv_kpar_accum_row_q5_k<M_CONST>(wu_row, X, K, n_blocks, sg_id, lane, WG_SG, au);
        }

        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const float sg_g = sycl::reduce_over_group(sg, ag[m], sycl::plus<float>());
            const float sg_u = sycl::reduce_over_group(sg, au[m], sycl::plus<float>());
            if (lane == 0) {
                s_g[m * WG_SG + sg_id] = sg_g;
                s_u[m * WG_SG + sg_id] = sg_u;
            }
        }
        it.barrier(sycl::access::fence_space::local_space);

        if (sg_id == 0) {
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                const float vg = (lane < WG_SG) ? s_g[m * WG_SG + lane] : 0.0f;
                const float vu = (lane < WG_SG) ? s_u[m * WG_SG + lane] : 0.0f;
                const float gv = sycl::reduce_over_group(sg, vg, sycl::plus<float>());
                const float uv = sycl::reduce_over_group(sg, vu, sycl::plus<float>());
                if (lane == 0) {
                    act_out[static_cast<size_t>(m) * N + row] = (gv / (1.0f + sycl::exp(-gv))) * uv;
                }
            }
        }
    }
};

template <uint32_t WType, int WG_SG, int M_CONST>
inline void launch_shexp_gate_up_swiglu_typed(
    sycl::queue& q,
    const uint8_t* W_gate, const uint8_t* W_up,
    const float* X, float* act_out,
    int N, int K
) {
    static_assert(WG_SG <= B70_SG, "WG_SG must be <= 16 for 1-SG final reduction");
    const size_t row_bytes = ggml_row_bytes(WType, K);
    const int n_blocks = K / static_cast<int>(ggml_block_elems(WType));

    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_g(M_CONST * WG_SG, h);
        sycl::local_accessor<float, 1> s_u(M_CONST * WG_SG, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(N) * WG_SG * B70_SG, WG_SG * B70_SG),
            ShexpGateUpSwigluKernel<WType, WG_SG, M_CONST>{
                W_gate, W_up, X, act_out, row_bytes, N, K, n_blocks, s_g, s_u
            }
        );
    }));
}

// High-BW ESIMD Fused Shared-Expert Gate+Up+SwiGLU K-parallel Q8_0_P GEMV (grf_size<128>, R=1/2, 0 B spill!)
// Per-row bits depend on WG_TH (the K-split) only, not on R or M_CONST. Wave-8C
// verify-only M_CONST = 5..8 (launched with R = 1): PW = 8 partial lanes, 64 B
// per-(thread,row) SLM slot (pg at +0, pu at +32, byte offsets), wide GRF.
template <int WG_TH, int M_CONST, int R = 1>
struct ShexpGateUpQ8PEsimdKernel {
    static_assert(M_CONST >= 1 && M_CONST <= 8, "ShexpGateUpQ8PEsimdKernel: M_CONST 1..8");
    static constexpr int PW = (M_CONST <= 4) ? 4 : 8;
    static constexpr int SLOT = 2 * PW * 4;  // bytes per (thread,row): pg then pu
    const uint8_t* W_gate;
    const uint8_t* W_up;
    const float* X;
    float* act_out;
    int N, K, n_blocks;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<::b70::verify_wide_grf(M_CONST, 4)>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<16>};
        es::slm_init<WG_TH * R * SLOT>();

        const int row0 = static_cast<int>(it.get_group(0)) * R;
        const int tid  = static_cast<int>(it.get_local_id(0));
        const int b_per_th = n_blocks / WG_TH;
        const int b_start  = tid * b_per_th;
        const int b_end    = b_start + b_per_th;

        const size_t d_off = static_cast<size_t>(W_up ? N : (2 * N)) * static_cast<size_t>(K);
        const uint8_t* qg[R];
        const uint8_t* qu[R];
        const uint16_t* dg[R];
        const uint16_t* du[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
            qg[r] = W_gate + static_cast<size_t>(rr) * static_cast<size_t>(K);
            qu[r] = W_up ? (W_up + static_cast<size_t>(rr) * static_cast<size_t>(K))
                         : (W_gate + static_cast<size_t>(rr + N) * static_cast<size_t>(K));
            dg[r] = reinterpret_cast<const uint16_t*>(W_gate + d_off) + static_cast<size_t>(rr) * static_cast<size_t>(n_blocks);
            du[r] = W_up ? (reinterpret_cast<const uint16_t*>(W_up + d_off) + static_cast<size_t>(rr) * static_cast<size_t>(n_blocks))
                         : (reinterpret_cast<const uint16_t*>(W_gate + d_off) + static_cast<size_t>(rr + N) * static_cast<size_t>(n_blocks));
        }

        es::simd<float, 32> ag[R][M_CONST], au[R][M_CONST];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) { ag[r][m] = 0.0f; au[r][m] = 0.0f; }
        }

        for (int b0 = b_start; b0 < b_end; b0 += 8) {
            es::simd<float, 8> dfg[R], dfu[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                es::simd<uint16_t, 8> dg_u = es::block_load<uint16_t, 8>(dg[r] + b0, al);
                es::simd<uint16_t, 8> du_u = es::block_load<uint16_t, 8>(du[r] + b0, al);
                dfg[r] = es::simd<sycl::half, 8>(dg_u.bit_cast_view<sycl::half>());
                dfu[r] = es::simd<sycl::half, 8>(du_u.bit_cast_view<sycl::half>());
            }
            #pragma unroll
            for (int s4 = 0; s4 < 2; ++s4) {
                const int b_base = b0 + s4 * 4;
                es::simd<uint32_t, 32> gq[R], uq[R];
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    gq[r] = es::block_load<uint32_t, 32>(
                        reinterpret_cast<const uint32_t*>(qg[r] + static_cast<size_t>(b_base) * 32u), al);
                    uq[r] = es::block_load<uint32_t, 32>(
                        reinterpret_cast<const uint32_t*>(qu[r] + static_cast<size_t>(b_base) * 32u), al);
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int k_off = (b_base + j) * 32;
                    es::simd<float, 32> xf[M_CONST];
                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) {
                        xf[m] = es::block_load<float, 32>(X + static_cast<size_t>(m) * K + k_off, al);
                    }
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        auto cg = gq[r].template bit_cast_view<int8_t>();
                        auto cu = uq[r].template bit_cast_view<int8_t>();
                        const es::simd<float, 32> wgd = es::simd<float, 32>(cg.template select<32, 1>(j * 32)) * float(dfg[r][s4 * 4 + j]);
                        const es::simd<float, 32> wud = es::simd<float, 32>(cu.template select<32, 1>(j * 32)) * float(dfu[r][s4 * 4 + j]);
                        #pragma unroll
                        for (int m = 0; m < M_CONST; ++m) {
                            ag[r][m] += wgd * xf[m];
                            au[r][m] += wud * xf[m];
                        }
                    }
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < R; ++r) {
            es::simd<float, PW> pg = 0.0f, pu = 0.0f;
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                pg[m] = es::reduce<float>(ag[r][m], std::plus<>{});
                pu[m] = es::reduce<float>(au[r][m], std::plus<>{});
            }
            es::slm_block_store<float, PW>(static_cast<uint32_t>((tid * R + r) * SLOT + 0), pg);
            es::slm_block_store<float, PW>(static_cast<uint32_t>((tid * R + r) * SLOT + PW * 4), pu);
        }
        es::barrier();

        if (tid < R) {
            const int row = row0 + tid;
            if (row < N) {
                es::simd<float, PW> tg = es::slm_block_load<float, PW>(static_cast<uint32_t>(tid * SLOT + 0));
                es::simd<float, PW> tu = es::slm_block_load<float, PW>(static_cast<uint32_t>(tid * SLOT + PW * 4));
                #pragma unroll
                for (int t = 1; t < WG_TH; ++t) {
                    tg += es::slm_block_load<float, PW>(static_cast<uint32_t>((t * R + tid) * SLOT + 0));
                    tu += es::slm_block_load<float, PW>(static_cast<uint32_t>((t * R + tid) * SLOT + PW * 4));
                }
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    const float gv = tg[m];
                    const float uv = tu[m];
                    act_out[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(row)] =
                        (gv / (1.0f + es::exp(-gv))) * uv;
                }
            }
        }
    }
};

template <int WG_TH, int M_CONST, int R = 1>
inline void launch_shexp_gate_up_q8p_esimd(
    sycl::queue& q, const uint8_t* W_gate, const uint8_t* W_up,
    const float* X, float* act_out, int N, int K
) {
    const int n_blocks = K / 32;
    const int num_wgs = (N + R - 1) / R;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(num_wgs) * WG_TH, WG_TH),
        ShexpGateUpQ8PEsimdKernel<WG_TH, M_CONST, R>{W_gate, W_up, X, act_out, N, K, n_blocks}
    ));
}

// High-BW ESIMD Fused Shared-Expert Gate+Up+SwiGLU K-parallel Lossless BF16 GEMV (grf_size<128>, 0 B spill!)
// Wave-8C: same PW / SLOT layout as ShexpGateUpQ8PEsimdKernel for M_CONST 5..8 (R = 1).
template <int WG_TH, int M_CONST, int R = 1>
struct ShexpGateUpBf16EsimdKernel {
    static_assert(M_CONST >= 1 && M_CONST <= 8, "ShexpGateUpBf16EsimdKernel: M_CONST 1..8");
    static constexpr int PW = (M_CONST <= 4) ? 4 : 8;
    static constexpr int SLOT = 2 * PW * 4;  // bytes per (split,row): pg then pu
    const uint16_t* W_gate;
    const uint16_t* W_up;
    const float* X;
    float* act_out;
    int N, K;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<::b70::verify_wide_grf(M_CONST, 4)>
        };
    }

    void write_partial(int row0, int split) const SYCL_ESIMD_FUNCTION {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<16>};
        const int k_per_th = K / WG_TH;
        const int k_start  = split * k_per_th;
        const int k_end    = k_start + k_per_th;

        const uint16_t* wg[R];
        const uint16_t* wu[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
            wg[r] = W_gate + static_cast<size_t>(rr) * static_cast<size_t>(K);
            wu[r] = W_up ? (W_up + static_cast<size_t>(rr) * static_cast<size_t>(K))
                         : (W_gate + static_cast<size_t>(rr + N) * static_cast<size_t>(K));
        }

        es::simd<float, 64> ag[R][M_CONST], au[R][M_CONST];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) { ag[r][m] = 0.0f; au[r][m] = 0.0f; }
        }

        for (int k = k_start; k < k_end; k += 64) {
            es::simd<float, 64> xf[M_CONST];
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                xf[m] = es::block_load<float, 64>(X + static_cast<size_t>(m) * K + k, al);
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                es::simd<uint16_t, 64> bg = es::block_load<uint16_t, 64>(wg[r] + k, al);
                es::simd<uint16_t, 64> bu = es::block_load<uint16_t, 64>(wu[r] + k, al);
                es::simd<uint32_t, 64> ug = es::simd<uint32_t, 64>(bg) << 16u;
                es::simd<uint32_t, 64> uu = es::simd<uint32_t, 64>(bu) << 16u;
                const es::simd<float, 64> wgf = ug.bit_cast_view<float>();
                const es::simd<float, 64> wuf = uu.bit_cast_view<float>();
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    ag[r][m] += wgf * xf[m];
                    au[r][m] += wuf * xf[m];
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < R; ++r) {
            es::simd<float, PW> pg = 0.0f, pu = 0.0f;
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                pg[m] = es::reduce<float>(ag[r][m], std::plus<>{});
                pu[m] = es::reduce<float>(au[r][m], std::plus<>{});
            }
            es::slm_block_store<float, PW>(static_cast<uint32_t>((split * R + r) * SLOT),          pg);
            es::slm_block_store<float, PW>(static_cast<uint32_t>((split * R + r) * SLOT + PW * 4), pu);
        }
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        es::slm_init<WG_TH * R * SLOT>();
        const int row0 = static_cast<int>(it.get_group(0)) * R;
        const int tid = static_cast<int>(it.get_local_id(0));
        write_partial(row0, tid);
        if constexpr (WG_TH == 16) {
            if (it.get_local_range(0) == 8) write_partial(row0, tid + 8);
        }
        es::barrier();

        if (tid < R) {
            const int row = row0 + tid;
            if (row < N) {
                es::simd<float, PW> tg = es::slm_block_load<float, PW>(static_cast<uint32_t>(tid * SLOT));
                es::simd<float, PW> tu = es::slm_block_load<float, PW>(static_cast<uint32_t>(tid * SLOT + PW * 4));
                #pragma unroll
                for (int t = 1; t < WG_TH; ++t) {
                    tg += es::slm_block_load<float, PW>(static_cast<uint32_t>((t * R + tid) * SLOT));
                    tu += es::slm_block_load<float, PW>(static_cast<uint32_t>((t * R + tid) * SLOT + PW * 4));
                }
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    const float gv = tg[m];
                    const float uv = tu[m];
                    act_out[static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(row)] =
                        (gv / (1.0f + es::exp(-gv))) * uv;
                }
            }
        }
    }
};

template <int WG_TH, int M_CONST, int R = 1>
inline void launch_shexp_gate_up_bf16_esimd(
    sycl::queue& q, const uint16_t* W_gate, const uint16_t* W_up,
    const float* X, float* act_out, int N, int K
) {
    const int num_wgs = (N + R - 1) / R;
    const int wg = bf16_decode_workgroup(WG_TH);
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(num_wgs) * wg, wg),
        ShexpGateUpBf16EsimdKernel<WG_TH, M_CONST, R>{W_gate, W_up, X, act_out, N, K}
    ));
}

inline void launch_shexp_gate_up_swiglu(
    sycl::queue& q, uint32_t wtype,
    const uint8_t* W_gate, const uint8_t* W_up,
    const float* X, float* act_out,
    int N, int K, int M
) {
    static const bool use_esimd = env_flag("B70_ESIMD_DECODE", true);
    const bool vmode = ::b70::verify_mode_on();
    // Wave-8C: verify chunks of 5..8 rows run the ESIMD kernels with R = 1 and
    // the same WG_TH (= the K-split) M=1 uses, so per-row bits match M=1.
    auto dispatch_sg = [&](auto tag, auto sg_tag, const float* xc, float* outc, int chunk) {
        constexpr uint32_t T = decltype(tag)::value;
        constexpr int WG_SG  = decltype(sg_tag)::value;
        if constexpr (T == GGML_BF16) {
            const uint16_t* wgb = reinterpret_cast<const uint16_t*>(W_gate);
            const uint16_t* wub = reinterpret_cast<const uint16_t*>(W_up);
            if (N >= 512 && (K % 512) == 0) {
                with_rows_1to8(chunk, [&](auto mt) {
                    constexpr int MC = decltype(mt)::value;
                    launch_shexp_gate_up_bf16_esimd<8, MC, (MC <= 4 ? 2 : 1)>(q, wgb, wub, xc, outc, N, K);
                });
            } else {
                with_rows_1to8(chunk, [&](auto mt) {
                    launch_shexp_gate_up_bf16_esimd<WG_SG, decltype(mt)::value, 1>(q, wgb, wub, xc, outc, N, K);
                });
            }
            return;
        } else {
        if constexpr (T == GGML_Q8_0_P) {
            if (use_esimd && (chunk <= 4 || (vmode && chunk <= ::b70::kVerifyChunkMax)) &&
                ((reinterpret_cast<uintptr_t>(W_gate) & 15u) == 0u) &&
                (!W_up || ((reinterpret_cast<uintptr_t>(W_up) & 15u) == 0u)) &&
                ((reinterpret_cast<uintptr_t>(xc) & 15u) == 0u)) {
                if (N >= 512 && (K % 2048) == 0) {
                    with_rows_1to8(chunk, [&](auto mt) {
                        constexpr int MC = decltype(mt)::value;
                        launch_shexp_gate_up_q8p_esimd<8, MC, (MC <= 4 ? 2 : 1)>(q, W_gate, W_up, xc, outc, N, K);
                    });
                    return;
                }
                if (K % (WG_SG * 256) == 0) {
                    with_rows_1to8(chunk, [&](auto mt) {
                        launch_shexp_gate_up_q8p_esimd<WG_SG, decltype(mt)::value, 1>(q, W_gate, W_up, xc, outc, N, K);
                    });
                    return;
                }
            }
            if (chunk == 32)      { launch_shexp_gate_up_swiglu_typed<T, WG_SG, 32>(q, W_gate, W_up, xc, outc, N, K); return; }
            else if (chunk == 16) { launch_shexp_gate_up_swiglu_typed<T, WG_SG, 16>(q, W_gate, W_up, xc, outc, N, K); return; }
            else if (chunk == 8)  { launch_shexp_gate_up_swiglu_typed<T, WG_SG, 8>(q, W_gate, W_up, xc, outc, N, K); return; }
            else if (chunk == 7)  { launch_shexp_gate_up_swiglu_typed<T, WG_SG, 7>(q, W_gate, W_up, xc, outc, N, K); return; }
            else if (chunk == 6)  { launch_shexp_gate_up_swiglu_typed<T, WG_SG, 6>(q, W_gate, W_up, xc, outc, N, K); return; }
            else if (chunk == 5)  { launch_shexp_gate_up_swiglu_typed<T, WG_SG, 5>(q, W_gate, W_up, xc, outc, N, K); return; }
        } else {
            if (chunk == 16)      { launch_shexp_gate_up_swiglu_typed<T, WG_SG, 16>(q, W_gate, W_up, xc, outc, N, K); return; }
            else if (chunk == 8)  { launch_shexp_gate_up_swiglu_typed<T, WG_SG, 8>(q, W_gate, W_up, xc, outc, N, K); return; }
            else if (chunk == 7)  { launch_shexp_gate_up_swiglu_typed<T, WG_SG, 7>(q, W_gate, W_up, xc, outc, N, K); return; }
            else if (chunk == 6)  { launch_shexp_gate_up_swiglu_typed<T, WG_SG, 6>(q, W_gate, W_up, xc, outc, N, K); return; }
            else if (chunk == 5)  { launch_shexp_gate_up_swiglu_typed<T, WG_SG, 5>(q, W_gate, W_up, xc, outc, N, K); return; }
        }
        if (chunk == 1)      launch_shexp_gate_up_swiglu_typed<T, WG_SG, 1>(q, W_gate, W_up, xc, outc, N, K);
        else if (chunk == 2) launch_shexp_gate_up_swiglu_typed<T, WG_SG, 2>(q, W_gate, W_up, xc, outc, N, K);
        else if (chunk == 3) launch_shexp_gate_up_swiglu_typed<T, WG_SG, 3>(q, W_gate, W_up, xc, outc, N, K);
        else                 launch_shexp_gate_up_swiglu_typed<T, WG_SG, 4>(q, W_gate, W_up, xc, outc, N, K);
        }
    };
    // Wave-8C verify width: BF16 always takes the ESIMD kernels (M=1's family)
    // -> 8 rows; Q8_0_P -> 8 rows when M=1 takes an ESIMD kernel on this shape,
    // else 1; the typed kernels (other types) stay one row.
    int vmax = 1;
    if (wtype == GGML_BF16) {
        vmax = ::b70::kVerifyChunkMax;
    } else if (wtype == GGML_Q8_0_P) {
        const int q8p_sg = (N <= 128) ? 16 : ((N <= 256) ? 8 : 4);
        const bool aligned = ((reinterpret_cast<uintptr_t>(W_gate) & 15u) == 0u) &&
                             (!W_up || ((reinterpret_cast<uintptr_t>(W_up) & 15u) == 0u)) &&
                             ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u);
        if (use_esimd && aligned && ((N >= 512 && (K % 2048) == 0) || (K % (q8p_sg * 256)) == 0))
            vmax = ::b70::kVerifyChunkMax;
    }
    const int base_ch = (wtype == GGML_BF16) ? (vmode ? ::b70::kVerifyChunkMax : 4) : ((wtype == GGML_Q8_0_P) ? 32 : 16);
    const int max_ch = ::b70::verify_chunk_cap(base_ch, vmax);
    int off = 0;
    while (off < M) {
        const int rem = M - off;
        const int chunk = (rem >= 32 && max_ch >= 32) ? 32 :
                          ((rem >= 16 && max_ch >= 16) ? 16 :
                          ((rem >= 8  && max_ch >= 8)  ? 8  :
                          ((rem > max_ch) ? max_ch : rem)));
        const float* xc = X + static_cast<size_t>(off) * K;
        float* outc = act_out + static_cast<size_t>(off) * N;
        if (wtype == GGML_Q8_0_P) {
            if (N <= 128)      dispatch_sg(std::integral_constant<uint32_t, GGML_Q8_0_P>{}, std::integral_constant<int, 16>{}, xc, outc, chunk);
            else if (N <= 256) dispatch_sg(std::integral_constant<uint32_t, GGML_Q8_0_P>{}, std::integral_constant<int, 8>{},  xc, outc, chunk);
            else               dispatch_sg(std::integral_constant<uint32_t, GGML_Q8_0_P>{}, std::integral_constant<int, 4>{},  xc, outc, chunk);
        } else if (wtype == GGML_Q8_0) {
            if (N <= 128)      dispatch_sg(std::integral_constant<uint32_t, GGML_Q8_0>{}, std::integral_constant<int, 16>{}, xc, outc, chunk);
            else if (N <= 256) dispatch_sg(std::integral_constant<uint32_t, GGML_Q8_0>{}, std::integral_constant<int, 8>{},  xc, outc, chunk);
            else               dispatch_sg(std::integral_constant<uint32_t, GGML_Q8_0>{}, std::integral_constant<int, 4>{},  xc, outc, chunk);
        } else if (wtype == GGML_BF16) {
            if (N <= 128)      dispatch_sg(std::integral_constant<uint32_t, GGML_BF16>{}, std::integral_constant<int, 16>{}, xc, outc, chunk);
            else if (N <= 256) dispatch_sg(std::integral_constant<uint32_t, GGML_BF16>{}, std::integral_constant<int, 8>{},  xc, outc, chunk);
            else               dispatch_sg(std::integral_constant<uint32_t, GGML_BF16>{}, std::integral_constant<int, 4>{},  xc, outc, chunk);
        } else {
            if (N <= 256) dispatch_sg(std::integral_constant<uint32_t, GGML_Q5_K>{}, std::integral_constant<int, 8>{}, xc, outc, chunk);
            else          dispatch_sg(std::integral_constant<uint32_t, GGML_Q5_K>{}, std::integral_constant<int, 4>{}, xc, outc, chunk);
        }
        off += chunk;
    }
}

// Fused Qwen4 GDN beta_alpha K-parallel Q8_0 / Q8_0_P GEMV + sigmoid(beta) + softplus(alpha+dt)*ssm_a (grf_size<128>!)
template <uint32_t WType, int M_CONST>
struct GdnBetaAlphaFusedKernel {
    static constexpr int WG_SG = 16;
    const uint8_t* W_ba;
    const float* X;
    const float* dt_bias;
    const float* ssm_a;
    float* beta_out;
    float* g_out;
    size_t row_bytes;
    int hv_local, N, K, n_blocks;
    sycl::local_accessor<float, 1> s_acc;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int row   = static_cast<int>(it.get_group(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());

        float acc[M_CONST];
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

        if constexpr (WType == GGML_Q8_0_P) {
            const int blk_half = lane >> 3;
            const uint8_t* qr = W_ba + static_cast<size_t>(row) * static_cast<size_t>(K);
            const uint16_t* dr = reinterpret_cast<const uint16_t*>(W_ba + static_cast<size_t>(N) * static_cast<size_t>(K))
                               + static_cast<size_t>(row) * static_cast<size_t>(n_blocks);
            const int total_pairs = n_blocks >> 1;
            const int p_per_sg = (total_pairs + WG_SG - 1) / WG_SG;
            const int b_start = (sg_id * p_per_sg) * 2;
            int b_end = b_start + p_per_sg * 2;
            if (b_end > n_blocks) b_end = n_blocks;
            for (int b0 = b_start; b0 < b_end; b0 += 16) {
                const int rem_b = b_end - b0;
                const int lim_b = (rem_b < 16) ? rem_b : 16;
                const float d_vec = (lane < lim_b) ? f16_bits_to_f32(dr[b0 + lane]) : 0.0f;
                for (int bi = 0; bi < lim_b; bi += 2) {
                    const int k_off = (b0 + bi) * 32 + lane * 4;
                    const uint32_t q4 = *reinterpret_cast<const uint32_t*>(qr + k_off);
                    const float d = sycl::select_from_group(sg, d_vec, static_cast<uint32_t>(bi + blk_half));
                    const float w0 = static_cast<float>(static_cast<int8_t>( q4        & 0xFFu));
                    const float w1 = static_cast<float>(static_cast<int8_t>((q4 >>  8) & 0xFFu));
                    const float w2 = static_cast<float>(static_cast<int8_t>((q4 >> 16) & 0xFFu));
                    const float w3 = static_cast<float>(static_cast<int8_t>((q4 >> 24) & 0xFFu));
                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) {
                        const sycl::float4 xv = *reinterpret_cast<const sycl::float4*>(X + static_cast<size_t>(m) * K + k_off);
                        acc[m] = mac(acc[m], d, mac(mac(mac(w0 * xv.x(), w1, xv.y()), w2, xv.z()), w3, xv.w()));
                    }
                }
            }
        } else {
            const uint8_t* wrow = W_ba + static_cast<size_t>(row) * row_bytes;
            gemv_kpar_accum_row_q8_0<GGML_Q8_0, M_CONST>(wrow, X, K, n_blocks, sg_id, lane, WG_SG, acc);
        }

        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const float sg_sum = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
            if (lane == 0) s_acc[m * WG_SG + sg_id] = sg_sum;
        }
        it.barrier(sycl::access::fence_space::local_space);

        if (sg_id == 0) {
            const bool is_beta = (row < hv_local);
            const int h_idx = is_beta ? row : (row - hv_local);
            const float dt_v = is_beta ? 0.0f : dt_bias[h_idx];
            const float sa_v = is_beta ? 0.0f : ssm_a[h_idx];
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                const float tot = sycl::reduce_over_group(sg, s_acc[m * WG_SG + lane], sycl::plus<float>());
                if (lane == 0) {
                    const size_t out_i = static_cast<size_t>(m) * hv_local + h_idx;
                    if (is_beta) {
                        beta_out[out_i] = 1.0f / (1.0f + sycl::exp(-tot));
                    } else {
                        const float a = tot + dt_v;
                        const float sp = (a > 20.0f) ? a : sycl::log1p(sycl::exp(a));
                        g_out[out_i] = sp * sa_v;
                    }
                }
            }
        }
    }
};

template <uint32_t WType, int M_CONST>
inline void launch_gdn_beta_alpha_fused_typed(
    sycl::queue& q,
    const uint8_t* W_ba, const float* X,
    const float* dt_bias, const float* ssm_a,
    float* beta_out, float* g_out,
    int hv_local, int K
) {
    constexpr int WG_SG = GdnBetaAlphaFusedKernel<WType, M_CONST>::WG_SG;
    const int N = 2 * hv_local;
    const size_t row_bytes = ggml_row_bytes(WType, K);
    const int n_blocks = K / 32;

    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> s_acc(M_CONST * WG_SG, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(N) * WG_SG * B70_SG, WG_SG * B70_SG),
            GdnBetaAlphaFusedKernel<WType, M_CONST>{
                W_ba, X, dt_bias, ssm_a, beta_out, g_out, row_bytes, hv_local, N, K, n_blocks, s_acc
            }
        );
    }));
}

// High-BW ESIMD Fused GDN beta_alpha K-parallel Lossless BF16 GEMV + sigmoid(beta) + softplus(alpha+dt)*ssm_a (grf_size<128>, 0 B spill!)
// Wave-8C: verify-only M_CONST = 5..8 use PW = 8 partial lanes (32 B per-split
// SLM slot, byte offsets) and the wide GRF; the K-split depends on WG_TH only.
template <int WG_TH, int M_CONST>
struct GdnBetaAlphaBf16EsimdKernel {
    static_assert(M_CONST >= 1 && M_CONST <= 8, "GdnBetaAlphaBf16EsimdKernel: M_CONST 1..8");
    static constexpr int PW = (M_CONST <= 4) ? 4 : 8;
    const uint16_t* W_ba;
    const float* X;
    const float* dt_bias;
    const float* ssm_a;
    float* beta_out;
    float* g_out;
    int hv_local, K;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<::b70::verify_wide_grf(M_CONST, 4)>
        };
    }

    void write_partial(int row, int split) const SYCL_ESIMD_FUNCTION {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<16>};
        const int k_per_th = K / WG_TH;
        const int k_start  = split * k_per_th;
        const int k_end    = k_start + k_per_th;
        const uint16_t* wr = W_ba + static_cast<size_t>(row) * static_cast<size_t>(K);

        es::simd<float, 64> acc[M_CONST];
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

        for (int k = k_start; k < k_end; k += 64) {
            es::simd<uint16_t, 64> b = es::block_load<uint16_t, 64>(wr + k, al);
            es::simd<uint32_t, 64> u = es::simd<uint32_t, 64>(b) << 16u;
            const es::simd<float, 64> wv = u.bit_cast_view<float>();
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                acc[m] += wv * es::block_load<float, 64>(X + static_cast<size_t>(m) * K + k, al);
            }
        }

        es::simd<float, PW> part = 0.0f;
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) part[m] = es::reduce<float>(acc[m], std::plus<>{});
        es::slm_block_store<float, PW>(static_cast<uint32_t>(split * PW * 4), part);
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        es::slm_init<WG_TH * PW * 4>();
        const int row = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_id(0));
        write_partial(row, tid);
        if constexpr (WG_TH == 16) {
            if (it.get_local_range(0) == 8) write_partial(row, tid + 8);
        }
        es::barrier();

        if (tid == 0) {
            es::simd<float, PW> tot = es::slm_block_load<float, PW>(0u);
            #pragma unroll
            for (int t = 1; t < WG_TH; ++t) {
                tot += es::slm_block_load<float, PW>(static_cast<uint32_t>(t * PW * 4));
            }
            if (row < hv_local) {
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    beta_out[static_cast<size_t>(m) * hv_local + row] = 1.0f / (1.0f + es::exp(-tot[m]));
                }
            } else {
                const int h_idx = row - hv_local;
                const float dtb = dt_bias[h_idx];
                const float sa  = ssm_a[h_idx];
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    const float a = tot[m] + dtb;
                    float sp = a;
                    if (a <= 20.0f) {
                        const float ea = es::exp(a);
                        // Exact softplus log(1 + exp(a)) matching sycl::log1p(sycl::exp(a))
                        sp = (a < -15.0f) ? ea : es::log(1.0f + ea);
                    }
                    g_out[static_cast<size_t>(m) * hv_local + h_idx] = sp * sa;
                }
            }
        }
    }
};

template <int WG_TH, int M_CONST>
inline void launch_gdn_beta_alpha_bf16_esimd(
    sycl::queue& q, const uint16_t* W_ba, const float* X,
    const float* dt_bias, const float* ssm_a,
    float* beta_out, float* g_out, int hv_local, int K
) {
    const int N = 2 * hv_local;
    const int wg = bf16_decode_workgroup(WG_TH);
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(static_cast<size_t>(N) * wg, wg),
        GdnBetaAlphaBf16EsimdKernel<WG_TH, M_CONST>{W_ba, X, dt_bias, ssm_a, beta_out, g_out, hv_local, K}
    ));
}

inline void launch_gdn_beta_alpha_fused(
    sycl::queue& q,
    const uint8_t* W_ba, const float* X,
    const float* dt_bias, const float* ssm_a,
    float* beta_out, float* g_out,
    int hv_local, int K, int M,
    uint32_t wtype = GGML_Q8_0
) {
    if (wtype == GGML_BF16) {
        const uint16_t* wb = reinterpret_cast<const uint16_t*>(W_ba);
        // Outside verify mode: 4-row chunks (unchanged). Wave-8C verify mode:
        // up to 8 rows per launch; per-row bits are independent of M_CONST.
        const int base_ch = ::b70::verify_mode_on() ? ::b70::kVerifyChunkMax : 4;
        const int max_ch = ::b70::verify_chunk_cap(base_ch, ::b70::kVerifyChunkMax);
        int off = 0;
        while (off < M) {
            const int rem = M - off;
            const int chunk = (rem >= max_ch) ? max_ch : rem;
            const float* xc = X + static_cast<size_t>(off) * K;
            float* bc = beta_out + static_cast<size_t>(off) * hv_local;
            float* gc = g_out    + static_cast<size_t>(off) * hv_local;
            with_rows_1to8(chunk, [&](auto mt) {
                launch_gdn_beta_alpha_bf16_esimd<16, decltype(mt)::value>(q, wb, xc, dt_bias, ssm_a, bc, gc, hv_local, K);
            });
            off += chunk;
        }
        return;
    }
    auto dispatch_t = [&](auto tag, const float* xc, float* bc, float* gc, int chunk) {
        constexpr uint32_t T = decltype(tag)::value;
        if (chunk == 32)      launch_gdn_beta_alpha_fused_typed<T, 32>(q, W_ba, xc, dt_bias, ssm_a, bc, gc, hv_local, K);
        else if (chunk == 16) launch_gdn_beta_alpha_fused_typed<T, 16>(q, W_ba, xc, dt_bias, ssm_a, bc, gc, hv_local, K);
        else if (chunk == 8)  launch_gdn_beta_alpha_fused_typed<T, 8>(q, W_ba, xc, dt_bias, ssm_a, bc, gc, hv_local, K);
        else if (chunk == 7)  launch_gdn_beta_alpha_fused_typed<T, 7>(q, W_ba, xc, dt_bias, ssm_a, bc, gc, hv_local, K);
        else if (chunk == 6)  launch_gdn_beta_alpha_fused_typed<T, 6>(q, W_ba, xc, dt_bias, ssm_a, bc, gc, hv_local, K);
        else if (chunk == 5)  launch_gdn_beta_alpha_fused_typed<T, 5>(q, W_ba, xc, dt_bias, ssm_a, bc, gc, hv_local, K);
        else if (chunk == 1)  launch_gdn_beta_alpha_fused_typed<T, 1>(q, W_ba, xc, dt_bias, ssm_a, bc, gc, hv_local, K);
        else if (chunk == 2)  launch_gdn_beta_alpha_fused_typed<T, 2>(q, W_ba, xc, dt_bias, ssm_a, bc, gc, hv_local, K);
        else if (chunk == 3)  launch_gdn_beta_alpha_fused_typed<T, 3>(q, W_ba, xc, dt_bias, ssm_a, bc, gc, hv_local, K);
        else                  launch_gdn_beta_alpha_fused_typed<T, 4>(q, W_ba, xc, dt_bias, ssm_a, bc, gc, hv_local, K);
    };
    int off = 0;
    while (off < M) {
        const int rem = M - off;
        // Wave-8C: GdnBetaAlphaFusedKernel keeps WG_SG = 16 and an M-independent
        // per-row accumulation for every M_CONST -> vmax 8.
        const int chunk = ::b70::verify_chunk_cap((rem >= 32) ? 32 : ((rem >= 16) ? 16 : ((rem >= 8) ? 8 : rem)),
                                                  ::b70::kVerifyChunkMax);
        const float* xc = X + static_cast<size_t>(off) * K;
        float* bc = beta_out + static_cast<size_t>(off) * hv_local;
        float* gc = g_out    + static_cast<size_t>(off) * hv_local;
        if (wtype == GGML_Q8_0_P) dispatch_t(std::integral_constant<uint32_t, GGML_Q8_0_P>{}, xc, bc, gc, chunk);
        else                      dispatch_t(std::integral_constant<uint32_t, GGML_Q8_0>{},   xc, bc, gc, chunk);
        off += chunk;
    }
}

inline void launch_gemm(
    sycl::queue& q,
    uint32_t wtype,
    const uint8_t* W,
    const float* X,
    float* Y,
    int N, int K, int M,
    const float* bias = nullptr,
    bool add_to_y = false,
    bool reuse_p = false,
    bool wide_fp32 = false,
    std::optional<bool> fp16_policy = std::nullopt
) {
#ifdef B70_XE_LPG
    (void)reuse_p; (void)wide_fp32; (void)fp16_policy;
    // A SPIR-V module containing even unused DPAS kernels can fail JIT on Xe-LPG.
    // Four output rows share each pair of activations. The lane assignment (l, l+16),
    // block order, FP32 MAC and subgroup reduction match the tiled Q8_0 fallback.
    static const bool q8_r4 = env_flag("B70_XE_LPG_Q8_R4", true);
    if (wtype == GGML_Q8_0 && M == 1 && q8_r4)
        return launch_gemv_m1_r4<GGML_Q8_0>(q, W, X, Y, N, K, bias, add_to_y);
    // Reuse the SIMD16 FP32 fallback for every row, including the prefill tail.
    static const bool full_tiles = env_flag("B70_XE_LPG_FULL_TILES", true);
    auto run = [&]<uint32_t T>() {
        int off = 0;
        if constexpr (T == GGML_Q8_0 || T == GGML_Q4_K) {
            if (full_tiles && M >= 8) {
                off = M / 8 * 8;
                launch_gemm_typed<T, 8, true>(q, W, X, Y, N, K, off, bias, add_to_y);
            }
        }
        for (; off < M; off += 8)
            launch_gemm_typed<T, 8>(q, W, X + size_t(off) * K, Y + size_t(off) * N,
                                    N, K, std::min(8, M - off), bias, add_to_y);
    };
    switch (wtype) {
        case GGML_Q8_0: return run.template operator()<GGML_Q8_0>();
        case GGML_Q4_0: return run.template operator()<GGML_Q4_0>();
        case GGML_Q5_0: return run.template operator()<GGML_Q5_0>();
        case GGML_Q4_K: return run.template operator()<GGML_Q4_K>();
        case GGML_Q5_K: return run.template operator()<GGML_Q5_K>();
        case GGML_Q6_K: return run.template operator()<GGML_Q6_K>();
        // Wave-22Y: the SIMT K-quant / IQ4 / MXFP4 kernels (Q2_K / Q3_K run the M-invariant GemvMRKernel, GRF 128).
        case GGML_Q2_K:   return run.template operator()<GGML_Q2_K>();
        case GGML_Q3_K:   return run.template operator()<GGML_Q3_K>();
        case GGML_IQ4_NL: return run.template operator()<GGML_IQ4_NL>();
        case GGML_IQ4_XS: return run.template operator()<GGML_IQ4_XS>();
        case GGML_MXFP4:  return run.template operator()<GGML_MXFP4>();
        case GGML_F16:  return run.template operator()<GGML_F16>();
        case GGML_BF16: return run.template operator()<GGML_BF16>();
        case GGML_F32:  return run.template operator()<GGML_F32>();
        default: throw std::runtime_error("Unsupported Xe-LPG projection type: " + std::to_string(wtype));
    }
#else
    const bool allow_fp16 = fp16_policy.value_or(wtype != GGML_IQ1_S);
    if (wtype == GGML_XEBIT4) {
        launch_xebit4_gemm(q, xebit4_scratch_pool(), kernel_plan::xebit4_plan(), W, X, Y, N, K, M, bias, add_to_y, /*reuse_rot=*/false);
        return;
    }
    // Hybrid Wide-Batch (M=8..64) + Prefill (M>32) dispatch:
    // - For M <= eff_simd_max, tiny-N (N<=256, K<=2048: router, beta_alpha) and short-K (K<=512, N<=2048: shexp_down, ple_key_val)
    //   use pure SIMD16 grf_size<128> (1 launch, 100% FP32-exact, faster than XMX split_x + ksplit_reduce!).
    // - All larger projections at M >= 8 use Xe2 XMX DPAS with NSG >= 2 (NEVER NSG=1!) + K-split for small/mid N.
    static const bool use_xmx = env_flag("B70_XMX_PREFILL", true);
    static const bool use_esimd_dec = env_flag("B70_ESIMD_DECODE", true);
    static const bool df_esimd_m8 = env_flag("B70_DF2_ESIMD_M8", true);
    static const int simd_wide_max = env_int("B70_SIMD_WIDE_MAX", 32);
    // Wave-8B VerifyScope: family selection uses Md (1 in verify mode), kernels use the real M.
    const int Md = ::b70::dispatch_m(M);
    const bool df2_esimd_m8 = M <= 8 && df_esimd_m8 && ::b70::drafter_mode_on() &&
        (wtype == GGML_Q4_0_P || (use_esimd_dec && (wtype == GGML_Q8_0_P || wtype == GGML_BF16)));
    const int eff_simd_max = wide_fp32 ? ((simd_wide_max > 64) ? simd_wide_max : 64) : simd_wide_max;
    const bool prefer_simd_wide = (Md <= eff_simd_max) && (
        (N <= 256 && K <= 2048) ||
        (K <= 512 && N <= 2048)
    );
    if (use_xmx && !df2_esimd_m8 && !prefer_simd_wide && Md >= 8 && (N >= 16)) {
        if (allow_fp16 && (wtype == GGML_IQ1_S || wtype == GGML_IQ3_S || wtype == GGML_IQ4_XS) && Md >= 64) {
            if (try_launch_iquant_xmx_gemm(q, wtype, W, X, Y, N, K, M, bias, add_to_y)) return;
        }
        auto dispatch_xmx_wide = [&](auto tag) {
            constexpr uint32_t T = decltype(tag)::value;
            if (M <= 32) {
                // High-occupancy Wide-Batch M=8..32 dispatch: ALWAYS gm=1 (reads weights ONCE!), NSG >= 2!
                if constexpr (T == GGML_Q8_0_P || T == GGML_Q8_0 || T == GGML_Q5_K || T == GGML_F32 || T == GGML_BF16 || T == GGML_NVFP4) {
                    const int blk_min = (T == GGML_Q5_K) ? 256 : 64;
                    if (N < 4096 && K >= 2048 && (K % (4 * blk_min) == 0)) {
                        const int ks = 4;
                        if (M >= 32)      launch_gemm_xmx_dpas_ksplit<T, 4, 2>(q, W, X, Y, N, K, M, ks, bias, add_to_y);
                        else if (M >= 16) launch_gemm_xmx_dpas_ksplit<T, 2, 2>(q, W, X, Y, N, K, M, ks, bias, add_to_y);
                        else              launch_gemm_xmx_dpas_ksplit<T, 1, 2>(q, W, X, Y, N, K, M, ks, bias, add_to_y);
                        return;
                    }
                }
                if (N >= 16384) {
                    if (M >= 32)      launch_gemm_xmx_dpas<T, 4, 8>(q, W, X, Y, N, K, M, bias, add_to_y);
                    else if (M >= 16) launch_gemm_xmx_dpas<T, 2, 8>(q, W, X, Y, N, K, M, bias, add_to_y);
                    else              launch_gemm_xmx_dpas<T, 1, 8>(q, W, X, Y, N, K, M, bias, add_to_y);
                } else if (N >= 4096) {
                    if (M >= 32)      launch_gemm_xmx_dpas<T, 4, 4>(q, W, X, Y, N, K, M, bias, add_to_y);
                    else if (M >= 16) launch_gemm_xmx_dpas<T, 2, 4>(q, W, X, Y, N, K, M, bias, add_to_y);
                    else              launch_gemm_xmx_dpas<T, 1, 4>(q, W, X, Y, N, K, M, bias, add_to_y);
                } else {
                    if (M >= 32)      launch_gemm_xmx_dpas<T, 4, 2>(q, W, X, Y, N, K, M, bias, add_to_y);
                    else if (M >= 16) launch_gemm_xmx_dpas<T, 2, 2>(q, W, X, Y, N, K, M, bias, add_to_y);
                    else              launch_gemm_xmx_dpas<T, 1, 2>(q, W, X, Y, N, K, M, bias, add_to_y);
                }
                return;
            }
            if (M >= 32)      launch_gemm_xmx_dpas<T, 4, 8>(q, W, X, Y, N, K, M, bias, add_to_y, reuse_p);
            else if (M >= 16) launch_gemm_xmx_dpas<T, 2, 8>(q, W, X, Y, N, K, M, bias, add_to_y);
            else              launch_gemm_xmx_dpas<T, 1, 8>(q, W, X, Y, N, K, M, bias, add_to_y);
        };
        auto dispatch_xmx_small_n = [&](auto tag) {
            constexpr uint32_t T = decltype(tag)::value;
            // K-Split XMX for long-K small-N prefill & wide-batch (gm=1 for M<=32, NSG >= 2!)
            if constexpr (T == GGML_Q8_0_P || T == GGML_Q8_0 || T == GGML_Q5_K || T == GGML_F32 || T == GGML_BF16 || T == GGML_NVFP4) {
                if (M >= 33 && N <= 512 && K >= 4096 && (K % 2048 == 0)) {
                    const int ks = (K >= 8192) ? 8 : 4;
                    launch_gemm_xmx_dpas_ksplit<T, 2, 4>(q, W, X, Y, N, K, M, ks, bias, add_to_y);
                    return;
                }
                if (M <= 32 && N <= 512 && K >= 4096 && (K % 2048 == 0)) {
                    const int ks = (K >= 8192) ? 16 : 8;
                    if (M >= 32)      launch_gemm_xmx_dpas_ksplit<T, 4, 2>(q, W, X, Y, N, K, M, ks, bias, add_to_y);
                    else if (M >= 16) launch_gemm_xmx_dpas_ksplit<T, 2, 2>(q, W, X, Y, N, K, M, ks, bias, add_to_y);
                    else              launch_gemm_xmx_dpas_ksplit<T, 1, 2>(q, W, X, Y, N, K, M, ks, bias, add_to_y);
                    return;
                }
                if (M <= 32 && N <= 512 && K >= 2048 && (K % 1024 == 0)) {
                    const int blk_min = (T == GGML_Q5_K) ? 256 : 64;
                    int ks = (N <= 256) ? 16 : 8;
                    while (ks > 1 && (K % (ks * blk_min)) != 0) ks >>= 1;
                    if (ks > 1) {
                        if (M >= 32)      launch_gemm_xmx_dpas_ksplit<T, 4, 2>(q, W, X, Y, N, K, M, ks, bias, add_to_y);
                        else if (M >= 16) launch_gemm_xmx_dpas_ksplit<T, 2, 2>(q, W, X, Y, N, K, M, ks, bias, add_to_y);
                        else              launch_gemm_xmx_dpas_ksplit<T, 1, 2>(q, W, X, Y, N, K, M, ks, bias, add_to_y);
                        return;
                    }
                }
                if constexpr (T == GGML_F32 || T == GGML_BF16 || T == GGML_NVFP4) {
                    if (M >= 33 && N <= 512 && K >= 2048 && (K % 1024 == 0)) {
                        launch_gemm_xmx_dpas_ksplit<T, 2, 4>(q, W, X, Y, N, K, M, 4, bias, add_to_y);
                        return;
                    }
                }
            }
            if (M >= 33) {
                if (N >= 128) launch_gemm_xmx_dpas<T, 2, 4>(q, W, X, Y, N, K, M, bias, add_to_y);
                else          launch_gemm_xmx_dpas<T, 1, 4>(q, W, X, Y, N, K, M, bias, add_to_y);
            } else {
                if (M >= 32)      launch_gemm_xmx_dpas<T, 4, 2>(q, W, X, Y, N, K, M, bias, add_to_y);
                else if (M >= 16) launch_gemm_xmx_dpas<T, 2, 2>(q, W, X, Y, N, K, M, bias, add_to_y);
                else              launch_gemm_xmx_dpas<T, 1, 2>(q, W, X, Y, N, K, M, bias, add_to_y);
            }
        };
        if (K % 32 == 0) {
            if (wtype == GGML_Q8_0_P && (K % 64 == 0)) {
                if (N <= 512) dispatch_xmx_small_n(std::integral_constant<uint32_t, GGML_Q8_0_P>{});
                else          dispatch_xmx_wide(std::integral_constant<uint32_t, GGML_Q8_0_P>{});
                return;
            }
            if (wtype == GGML_Q8_0) {
                if (N <= 512) dispatch_xmx_small_n(std::integral_constant<uint32_t, GGML_Q8_0>{});
                else          dispatch_xmx_wide(std::integral_constant<uint32_t, GGML_Q8_0>{});
                return;
            }
            if (wtype == GGML_F32 && ((reinterpret_cast<uintptr_t>(W) & 15u) == 0u)) {
                if (N <= 512) dispatch_xmx_small_n(std::integral_constant<uint32_t, GGML_F32>{});
                else          dispatch_xmx_wide(std::integral_constant<uint32_t, GGML_F32>{});
                return;
            }
            if (wtype == GGML_BF16) {
                if (N <= 512) dispatch_xmx_small_n(std::integral_constant<uint32_t, GGML_BF16>{});
                else          dispatch_xmx_wide(std::integral_constant<uint32_t, GGML_BF16>{});
                return;
            }
            if (wtype == GGML_F16) {
                if (N <= 512) dispatch_xmx_small_n(std::integral_constant<uint32_t, GGML_F16>{});
                else          dispatch_xmx_wide(std::integral_constant<uint32_t, GGML_F16>{});
                return;
            }
        }
        if (K % 64 == 0) {
            if (wtype == GGML_NVFP4 && Md >= 17 && ((reinterpret_cast<uintptr_t>(W) & 3u) == 0u)) {
                if (N <= 512) dispatch_xmx_small_n(std::integral_constant<uint32_t, GGML_NVFP4>{});
                else          dispatch_xmx_wide(std::integral_constant<uint32_t, GGML_NVFP4>{});
                return;
            }
        }
        if (K % 256 == 0) {
            if (wtype == GGML_Q4_K)   { dispatch_xmx_wide(std::integral_constant<uint32_t, GGML_Q4_K>{});   return; }
            if (wtype == GGML_Q4_K_P) { dispatch_xmx_wide(std::integral_constant<uint32_t, GGML_Q4_K_P>{}); return; }
            if (wtype == GGML_Q5_K) {
                if (N <= 512) dispatch_xmx_small_n(std::integral_constant<uint32_t, GGML_Q5_K>{});
                else          dispatch_xmx_wide(std::integral_constant<uint32_t, GGML_Q5_K>{});
                return;
            }
            if (wtype == GGML_Q5_K_P) {
                if (N <= 512) dispatch_xmx_small_n(std::integral_constant<uint32_t, GGML_Q5_K_P>{});
                else          dispatch_xmx_wide(std::integral_constant<uint32_t, GGML_Q5_K_P>{});
                return;
            }
            if (wtype == GGML_Q6_K)   { dispatch_xmx_wide(std::integral_constant<uint32_t, GGML_Q6_K>{});   return; }
            if (wtype == GGML_Q6_K_P) { dispatch_xmx_wide(std::integral_constant<uint32_t, GGML_Q6_K_P>{}); return; }
        }
    }

    // Small-N K-parallel high-occupancy GEMV for decode / MTP verify / Wide-Batch (M <= max(7, eff_simd_max), N <= 512, K >= 512)
    const int kpar_m_max = (eff_simd_max > 7) ? eff_simd_max : 7;
    if (Md <= kpar_m_max && N <= 512 && K >= 512) {
        if (wtype == GGML_Q8_0_P && (K % 64 == 0)) { launch_gemv_kpar<GGML_Q8_0_P>(q, W, X, Y, N, K, M, bias, add_to_y); return; }
        if (wtype == GGML_Q8_0 && (K % 32 == 0))   { launch_gemv_kpar<GGML_Q8_0>(q, W, X, Y, N, K, M, bias, add_to_y); return; }
        if (wtype == GGML_F32)                     { launch_gemv_kpar<GGML_F32>(q, W, X, Y, N, K, M, bias, add_to_y); return; }
        if (wtype == GGML_BF16)                    { launch_gemv_kpar<GGML_BF16>(q, W, X, Y, N, K, M, bias, add_to_y); return; }
        if (wtype == GGML_F16)                     { launch_gemv_kpar<GGML_F16>(q, W, X, Y, N, K, M, bias, add_to_y); return; }
        if (wtype == GGML_Q5_K && (K % 256 == 0))  { launch_gemv_kpar<GGML_Q5_K>(q, W, X, Y, N, K, M, bias, add_to_y); return; }
    }

    auto dispatch_m = [&](auto tag) {
        constexpr uint32_t T = decltype(tag)::value;
        int off = 0;
        while (off < M) {
            int rem = M - off;
            if constexpr (gemv_mr_supported<T>()) {
                const bool w_ok = (T != GGML_Q6_K) || ((reinterpret_cast<uintptr_t>(W) & 3u) == 0u);
                const float* x_p = X + static_cast<size_t>(off) * K;
                const bool x_ok = ((reinterpret_cast<uintptr_t>(x_p) & 15u) == 0u);
                if (w_ok && x_ok) {
                    constexpr int max_mr = (T == GGML_NVFP4) ? 8 : (T == GGML_Q4_K || T == GGML_Q5_K) ? 16 : 32;
                    // Wave-8C: dispatch_gemv_mr keeps every row on M=1's family with
                    // M-independent per-row arithmetic for all gemv_mr types -> vmax 8.
                    const int chunk = ::b70::verify_chunk_cap((rem >= 32 && max_mr >= 32) ? 32 :
                                      ((rem >= 16 && max_mr >= 16) ? 16 :
                                      ((rem >= 8)  ? 8  : rem)), ::b70::kVerifyChunkMax);
                    float* y_p = Y + static_cast<size_t>(off) * N;
                    if constexpr (max_mr >= 32) {
                        if (chunk == 32) { dispatch_gemv_mr<T, 32>(q, W, x_p, y_p, N, K, bias, add_to_y); off += 32; continue; }
                    }
                    if constexpr (T != GGML_NVFP4) {
                        if (chunk == 16) { dispatch_gemv_mr<T, 16>(q, W, x_p, y_p, N, K, bias, add_to_y); off += 16; continue; }
                    }
                    if (chunk == 8)       dispatch_gemv_mr<T, 8>(q, W, x_p, y_p, N, K, bias, add_to_y);
                    else if (chunk == 7)  dispatch_gemv_mr<T, 7>(q, W, x_p, y_p, N, K, bias, add_to_y);
                    else if (chunk == 6)  dispatch_gemv_mr<T, 6>(q, W, x_p, y_p, N, K, bias, add_to_y);
                    else if (chunk == 5)  dispatch_gemv_mr<T, 5>(q, W, x_p, y_p, N, K, bias, add_to_y);
                    else if (chunk == 1)  dispatch_gemv_mr<T, 1>(q, W, x_p, y_p, N, K, bias, add_to_y);
                    else if (chunk == 2)  dispatch_gemv_mr<T, 2>(q, W, x_p, y_p, N, K, bias, add_to_y);
                    else if (chunk == 3)  dispatch_gemv_mr<T, 3>(q, W, x_p, y_p, N, K, bias, add_to_y);
                    else                  dispatch_gemv_mr<T, 4>(q, W, x_p, y_p, N, K, bias, add_to_y);
                    off += chunk;
                    continue;
                }
            }
            if constexpr (T == GGML_IQ4_XS) {
                // Wave-8Y: one weight pass for up to 8 verify rows, each row bit-identical to the M = 1 kernel.
                const float* x_p = X + static_cast<size_t>(off) * K;
                // The kernel reads X as float4 and W block headers / codes as uint32_t (136-byte blocks keep 4-byte
                // alignment from an aligned base): require both bases aligned, else the legacy kernel below.
                if (iq4xs_dec_fast() && (rem == 1 || ::b70::verify_mode_on()) && (K % 256) == 0 &&
                    ((reinterpret_cast<uintptr_t>(x_p) & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(W) & 3u) == 0u)) {
                    const int chunk = (rem == 1) ? 1 : ::b70::verify_chunk_cap(rem > 8 ? 8 : rem, ::b70::kVerifyChunkMax);
                    float* y_p = Y + static_cast<size_t>(off) * N;
                    with_rows_1to8(chunk, [&](auto mt) {
                        launch_gemv_iq4xs_mr<decltype(mt)::value>(q, W, x_p, y_p, N, K, bias, add_to_y);
                    });
                    off += chunk;
                    continue;
                }
            }
            if (rem == 1) {
                launch_gemm_typed<T, 1>(q, W, X + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N, N, K, 1, bias, add_to_y);
                off += 1;
            } else if (::b70::verify_mode_on()) {
                // Verify mode: same M=1 typed kernel per row as serial decode.
                launch_gemm_typed<T, 1>(q, W, X + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N, N, K, 1, bias, add_to_y);
                off += 1;
            } else {
                int chunk = rem > 8 ? 8 : rem;
                launch_gemm_typed<T, 8>(q, W, X + static_cast<size_t>(off) * K, Y + static_cast<size_t>(off) * N, N, K, chunk, bias, add_to_y);
                off += chunk;
            }
        }
    };
    switch (wtype) {
        case GGML_Q4_0_P: {
            if (N < 32 || (N % 32) != 0 || K < 256 || (K % 256) != 0 ||
                (reinterpret_cast<uintptr_t>(W) & 15u) != 0u ||
                (reinterpret_cast<uintptr_t>(X) & 15u) != 0u ||
                (reinterpret_cast<uintptr_t>(Y) & 15u) != 0u ||
                (bias != nullptr && (reinterpret_cast<uintptr_t>(bias) & 15u) != 0u)) {
                throw std::runtime_error("launch_gemm Q4_0_P requires N%32=0, K%256=0 and 16B-aligned W/X/Y/bias");
            }
            int off = 0;
            while (off < M) {
                const int rem = M - off;
                const int chunk = ::b70::verify_chunk_cap((rem >= 8) ? 8 : rem, ::b70::kVerifyChunkMax);
                const float* x_p = X + static_cast<size_t>(off) * K;
                float* y_p = Y + static_cast<size_t>(off) * N;
                switch (chunk) {
                    case 1: launch_gemv_q40p_esimd<1>(q, W, x_p, y_p, N, K, bias, add_to_y); break;
                    case 2: launch_gemv_q40p_esimd<2>(q, W, x_p, y_p, N, K, bias, add_to_y); break;
                    case 3: launch_gemv_q40p_esimd<3>(q, W, x_p, y_p, N, K, bias, add_to_y); break;
                    case 4: launch_gemv_q40p_esimd<4>(q, W, x_p, y_p, N, K, bias, add_to_y); break;
                    case 5: launch_gemv_q40p_esimd<5>(q, W, x_p, y_p, N, K, bias, add_to_y); break;
                    case 6: launch_gemv_q40p_esimd<6>(q, W, x_p, y_p, N, K, bias, add_to_y); break;
                    case 7: launch_gemv_q40p_esimd<7>(q, W, x_p, y_p, N, K, bias, add_to_y); break;
                    default: launch_gemv_q40p_esimd<8>(q, W, x_p, y_p, N, K, bias, add_to_y); break;
                }
                off += chunk;
            }
            break;
        }
        case GGML_Q8_0_P:
        case GGML_Q6_K_P:
        case GGML_Q5_K_P:
        case GGML_Q4_K_P: {
            auto run_planar = [&](auto tag) {
                constexpr uint32_t T = decltype(tag)::value;
                const int max_mr = (T == GGML_Q4_K_P || T == GGML_Q5_K_P) ? 16 : 32;
                int off = 0;
                while (off < M) {
                    const int rem = M - off;
                    // Wave-8C: planar types are gemv_mr types too -> vmax 8 (see dispatch_gemv_mr).
                    const int chunk = ::b70::verify_chunk_cap((rem >= 32 && max_mr >= 32) ? 32 : ((rem >= 16) ? 16 : ((rem >= 8) ? 8 : rem)),
                                                              ::b70::kVerifyChunkMax);
                    const float* x_p = X + static_cast<size_t>(off) * K;
                    float* y_p = Y + static_cast<size_t>(off) * N;
                    if constexpr (T != GGML_Q4_K_P && T != GGML_Q5_K_P) {
                        if (chunk == 32) { dispatch_gemv_mr<T, 32>(q, W, x_p, y_p, N, K, bias, add_to_y); off += 32; continue; }
                    }
                    if (chunk == 16)      dispatch_gemv_mr<T, 16>(q, W, x_p, y_p, N, K, bias, add_to_y);
                    else if (chunk == 8)  dispatch_gemv_mr<T, 8>(q, W, x_p, y_p, N, K, bias, add_to_y);
                    else if (chunk == 7)  dispatch_gemv_mr<T, 7>(q, W, x_p, y_p, N, K, bias, add_to_y);
                    else if (chunk == 6)  dispatch_gemv_mr<T, 6>(q, W, x_p, y_p, N, K, bias, add_to_y);
                    else if (chunk == 5)  dispatch_gemv_mr<T, 5>(q, W, x_p, y_p, N, K, bias, add_to_y);
                    else if (chunk == 1)  dispatch_gemv_mr<T, 1>(q, W, x_p, y_p, N, K, bias, add_to_y);
                    else if (chunk == 2)  dispatch_gemv_mr<T, 2>(q, W, x_p, y_p, N, K, bias, add_to_y);
                    else if (chunk == 3)  dispatch_gemv_mr<T, 3>(q, W, x_p, y_p, N, K, bias, add_to_y);
                    else                  dispatch_gemv_mr<T, 4>(q, W, x_p, y_p, N, K, bias, add_to_y);
                    off += chunk;
                }
            };
            if (wtype == GGML_Q8_0_P)      run_planar(std::integral_constant<uint32_t, GGML_Q8_0_P>{});
            else if (wtype == GGML_Q6_K_P) run_planar(std::integral_constant<uint32_t, GGML_Q6_K_P>{});
            else if (wtype == GGML_Q5_K_P) run_planar(std::integral_constant<uint32_t, GGML_Q5_K_P>{});
            else                           run_planar(std::integral_constant<uint32_t, GGML_Q4_K_P>{});
            break;
        }
        case GGML_Q8_0:   dispatch_m(std::integral_constant<uint32_t, GGML_Q8_0>{});   break;
        case GGML_Q4_0:   dispatch_m(std::integral_constant<uint32_t, GGML_Q4_0>{});   break;
        case GGML_Q5_0:   dispatch_m(std::integral_constant<uint32_t, GGML_Q5_0>{});   break;
        case GGML_Q2_K:   dispatch_m(std::integral_constant<uint32_t, GGML_Q2_K>{});   break;
        case GGML_Q3_K:   dispatch_m(std::integral_constant<uint32_t, GGML_Q3_K>{});   break;
        case GGML_Q4_K:   dispatch_m(std::integral_constant<uint32_t, GGML_Q4_K>{});   break;
        case GGML_Q5_K:   dispatch_m(std::integral_constant<uint32_t, GGML_Q5_K>{});   break;
        case GGML_Q6_K: {
            if (M >= 1 && M <= 8 && ::b70::dispatch_m(M) <= 8) {
                const int max_ch = ::b70::verify_chunk_cap(M, ::b70::kVerifyChunkMax);
                if (max_ch == M) {
                    if (try_launch_q6k_esimd_small_m(q, W, X, Y, N, K, M, bias, add_to_y, nullptr, kernel_plan::gguf_fast_esimd_enabled(), ::b70::prof_emit)) break;
                } else {
                    int off = 0;
                    bool ok = true;
                    while (off < M) {
                        const int ch = std::min(M - off, max_ch);
                        const float* x_p = X + static_cast<size_t>(off) * static_cast<size_t>(K);
                        float* y_p = Y + static_cast<size_t>(off) * static_cast<size_t>(N);
                        if (!try_launch_q6k_esimd_small_m(q, W, x_p, y_p, N, K, ch, bias, add_to_y, nullptr, kernel_plan::gguf_fast_esimd_enabled(), ::b70::prof_emit)) {
                            ok = false;
                            break;
                        }
                        off += ch;
                    }
                    if (ok) break;
                }
            }
            dispatch_m(std::integral_constant<uint32_t, GGML_Q6_K>{});
            break;
        }
        case GGML_IQ1_S:
        case GGML_IQ1_M:
        case GGML_IQ2_XXS:
        case GGML_IQ2_XS:
        case GGML_IQ2_S:
        case GGML_IQ3_XXS:
        case GGML_IQ3_S:
            if (!try_launch_iquant_gemm(q, iquant_detail::device_lut(q), wtype, W, X, Y, N, K, M, bias, add_to_y)) {
                throw std::runtime_error("launch_gemm failed for I-quant type: " + std::to_string(wtype));
            }
            break;
        case GGML_IQ4_NL: dispatch_m(std::integral_constant<uint32_t, GGML_IQ4_NL>{}); break;
        case GGML_IQ4_XS: dispatch_m(std::integral_constant<uint32_t, GGML_IQ4_XS>{}); break;
        case GGML_NVFP4:  dispatch_m(std::integral_constant<uint32_t, GGML_NVFP4>{});  break;
        // Wave-22Y: gemv_mr_supported<MXFP4> is false, so dispatch_m runs launch_gemm_typed<MXFP4, 1> per row in
        // verify mode and chunks of <= 8 rows otherwise, both on the M = 1 lane map and FP32 order.
        case GGML_MXFP4:  dispatch_m(std::integral_constant<uint32_t, GGML_MXFP4>{});  break;
        case GGML_F16:    dispatch_m(std::integral_constant<uint32_t, GGML_F16>{});    break;
        case GGML_BF16:   dispatch_m(std::integral_constant<uint32_t, GGML_BF16>{});   break;
        case GGML_F32:    dispatch_m(std::integral_constant<uint32_t, GGML_F32>{});    break;
        default: throw std::runtime_error("launch_gemm unsupported type: " + std::to_string(wtype));
    }
#endif
}

// Fast 1-part native FP16 XMX GEMM for RMSNormed Q8_0 / Q8_0_P prefill inputs (M >= 64, O(1) dynamic range).
// Supports reuse_p=true when consecutive projections share the exact same X (e.g., wq/wk/wv, shexp gate/up),
// eliminating redundant launch_xmx_split_x passes when M % 32 == 0 (Mpad == M across all MT!).
inline void launch_gemm_normed_xmx(
    sycl::queue& q,
    uint32_t wtype,
    const uint8_t* W,
    const float* X,
    float* Y,
    int N, int K, int M,
    bool reuse_p = false,
    const float* bias = nullptr,
    bool add_to_y = false,
    std::optional<bool> fp16_policy = std::nullopt
) {
    const bool allow_fp16 = fp16_policy.value_or(wtype != GGML_IQ1_S);
    if (wtype == GGML_XEBIT4) {
        launch_xebit4_gemm(q, xebit4_scratch_pool(), kernel_plan::xebit4_plan(), W, X, Y, N, K, M, bias, add_to_y, reuse_p);
        return;
    }
    static const bool use_xmx = env_flag("B70_XMX_PREFILL", true);
    if (use_xmx && allow_fp16 && M >= 33 && N >= 128) {
        auto dispatch_fp16 = [&](auto tag) {
            constexpr uint32_t T = decltype(tag)::value;
            const bool can_reuse = reuse_p;
            if (N <= 512 && K >= 4096 && (K % 2048 == 0)) {
                const int ks = (K >= 8192) ? 8 : 4;
                launch_gemm_xmx_dpas_ksplit<T, 2, 4, true>(q, W, X, Y, N, K, M, ks, bias, add_to_y);
            } else if (N >= 1024) {
                launch_gemm_xmx_dpas<T, 4, 8, true>(q, W, X, Y, N, K, M, bias, add_to_y, can_reuse);
            } else {
                launch_gemm_xmx_dpas<T, 2, 4, true>(q, W, X, Y, N, K, M, bias, add_to_y, can_reuse);
            }
        };
        if (wtype == GGML_Q8_0_P && (K % 64 == 0)) { dispatch_fp16(std::integral_constant<uint32_t, GGML_Q8_0_P>{}); return; }
        if (wtype == GGML_Q8_0   && (K % 32 == 0)) { dispatch_fp16(std::integral_constant<uint32_t, GGML_Q8_0>{});   return; }
        if (wtype == GGML_BF16   && (K % 32 == 0)) {
            const bool can_reuse = reuse_p && ((M % 32) == 0);
            if (N <= 512 && K >= 4096 && (K % 2048 == 0)) {
                const int ks = (K >= 8192) ? 8 : 4;
                launch_gemm_xmx_dpas_ksplit<GGML_BF16, 2, 4, false>(q, W, X, Y, N, K, M, ks, bias, add_to_y, can_reuse);
            } else if (N <= 512 && K >= 2048 && (K % 1024 == 0)) {
                launch_gemm_xmx_dpas_ksplit<GGML_BF16, 2, 4, false>(q, W, X, Y, N, K, M, 4, bias, add_to_y, can_reuse);
            } else if (N >= 1024) {
                launch_gemm_xmx_dpas<GGML_BF16, 4, 8, false>(q, W, X, Y, N, K, M, bias, add_to_y, can_reuse);
            } else {
                launch_gemm_xmx_dpas<GGML_BF16, 2, 4, false>(q, W, X, Y, N, K, M, bias, add_to_y, can_reuse);
            }
            return;
        }
    }
    launch_gemm(q, wtype, W, X, Y, N, K, M, bias, add_to_y, false, false, allow_fp16);
}

// -----------------------------------------------------------------------------
// 5. Fused 3D MoE Expert GEMV / GEMM (Device-Side Routed, Zero Host Sync!)
//    Supports Gemma-4-26B-A4B (GeGLU, fused gate_up_exps) & Qwen3.5/3.6/3 MoE (SwiGLU, fused or split).
// -----------------------------------------------------------------------------
// Weight-once multi-vector dot product for CNT in {1, 2, 3, 4} vectors (pure scalar SSA, 0 B spill!)
// Uses wide 64B coalesced uint32_t loads for Q4_K/Q5_K and 32B coalesced uint16_t loads for Q8_0.
template <uint32_t WType, int CNT>
inline void dot_row_sg_multi(
    sycl::sub_group sg, int lane,
    const uint8_t* wrow,
    const float* x0, const float* x1, const float* x2, const float* x3,
    int K,
    float& o0, float& o1, float& o2, float& o3
) {
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    if constexpr (WType == GGML_Q2_K || WType == GGML_Q3_K) {
        visit_k23_lane<WType>(wrow, K / 256, lane, [&](int k, float weight) {
            a0 = mac(a0, weight, x0[k]);
            if constexpr (CNT > 1) a1 = mac(a1, weight, x1[k]);
            if constexpr (CNT > 2) a2 = mac(a2, weight, x2[k]);
            if constexpr (CNT > 3) a3 = mac(a3, weight, x3[k]);
        });
    } else if constexpr (WType == GGML_Q8_0) {
        const int nb = K / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * 34;
            const float d = f16_bits_to_f32(rd_u16_a2(blk));
            const uint16_t qpair = reinterpret_cast<const uint16_t*>(blk + 2)[lane];
            const float w0 = static_cast<float>(static_cast<int8_t>(qpair & 0xFFu));
            const float w1 = static_cast<float>(static_cast<int8_t>(qpair >> 8));
            const int k0 = b * 32 + lane * 2;
            {
                const sycl::float2 v = *reinterpret_cast<const sycl::float2*>(x0 + k0);
                a0 = mac(a0, d, w0 * v.x() + w1 * v.y());
            }
            if constexpr (CNT > 1) {
                const sycl::float2 v = *reinterpret_cast<const sycl::float2*>(x1 + k0);
                a1 = mac(a1, d, w0 * v.x() + w1 * v.y());
            }
            if constexpr (CNT > 2) {
                const sycl::float2 v = *reinterpret_cast<const sycl::float2*>(x2 + k0);
                a2 = mac(a2, d, w0 * v.x() + w1 * v.y());
            }
            if constexpr (CNT > 3) {
                const sycl::float2 v = *reinterpret_cast<const sycl::float2*>(x3 + k0);
                a3 = mac(a3, d, w0 * v.x() + w1 * v.y());
            }
        }
    } else if constexpr (WType == GGML_Q4_K || WType == GGML_Q5_K) {
        const int nb = K / 256;
        const int grp2 = lane >> 3;
        const int l4   = (lane & 7) * 4;
        const int sh   = grp2 * 16;
        constexpr size_t BLK_BYTES = (WType == GGML_Q4_K) ? 144 : 176;
        constexpr size_t QOFF      = (WType == GGML_Q4_K) ? 16  : 48;

        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * BLK_BYTES;
            const sycl::uint4 hdr = *reinterpret_cast<const sycl::uint4*>(blk);
            const uint32_t h0 = hdr.x(), s0 = hdr.y(), s1 = hdr.z(), s2 = hdr.w();
            const float d    = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
            const float dmin = f16_bits_to_f32(static_cast<uint16_t>(h0 >> 16));
            const uint32_t* q32 = reinterpret_cast<const uint32_t*>(blk + QOFF);
            uint32_t hv = 0;
            if constexpr (WType == GGML_Q5_K) hv = reinterpret_cast<const uint32_t*>(blk + 16)[lane & 7];
            const int k_base = b * 256;

            {
                const float d1  = d    * static_cast<float>((s0 >> (sh + 0)) & 63u);
                const float dm1 = dmin * static_cast<float>((s1 >> (sh + 0)) & 63u);
                const float d2  = d    * static_cast<float>((s0 >> (sh + 8)) & 63u);
                const float dm2 = dmin * static_cast<float>((s1 >> (sh + 8)) & 63u);
                const uint32_t qv = q32[lane];
                const uint32_t u1 = 1u << (grp2 * 2), u2 = 2u << (grp2 * 2);
                auto ql_f = [&](int i) -> float {
                    uint32_t by = (qv >> (i * 8)) & 0xFu;
                    if constexpr (WType == GGML_Q5_K) by += (((hv >> (i * 8)) & u1) ? 16u : 0u);
                    return static_cast<float>(by);
                };
                auto qh_f = [&](int i) -> float {
                    uint32_t by = (qv >> (i * 8 + 4)) & 0xFu;
                    if constexpr (WType == GGML_Q5_K) by += (((hv >> (i * 8)) & u2) ? 16u : 0u);
                    return static_cast<float>(by);
                };
                const float wl0 = ql_f(0), wl1 = ql_f(1), wl2 = ql_f(2), wl3 = ql_f(3);
                const float wh0 = qh_f(0), wh1 = qh_f(1), wh2 = qh_f(2), wh3 = qh_f(3);
                const int off0 = k_base + grp2 * 64 + l4;
                auto accum = [&](float& dst, const float* xp) {
                    const sycl::float4 xl = *reinterpret_cast<const sycl::float4*>(xp + off0);
                    const sycl::float4 xh = *reinterpret_cast<const sycl::float4*>(xp + off0 + 32);
                    const float sl   = mac(mac(mac(wl0 * xl.x(), wl1, xl.y()), wl2, xl.z()), wl3, xl.w());
                    const float xl_s = xl.x() + xl.y() + xl.z() + xl.w();
                    const float sh_a = mac(mac(mac(wh0 * xh.x(), wh1, xh.y()), wh2, xh.z()), wh3, xh.w());
                    const float xh_s = xh.x() + xh.y() + xh.z() + xh.w();
                    dst = mac(mac(mac(mac(dst, d1, sl), -dm1, xl_s), d2, sh_a), -dm2, xh_s);
                };
                accum(a0, x0);
                if constexpr (CNT > 1) accum(a1, x1);
                if constexpr (CNT > 2) accum(a2, x2);
                if constexpr (CNT > 3) accum(a3, x3);
            }
            {
                const uint32_t b_lo0 = (s2 >> (sh + 0)) & 0xFFu, b_lo1 = (s2 >> (sh + 8)) & 0xFFu;
                const float d1  = d    * static_cast<float>((b_lo0 & 0xFu) | (((s0 >> (sh + 0)) & 0xC0u) >> 2));
                const float dm1 = dmin * static_cast<float>((b_lo0 >> 4)   | (((s1 >> (sh + 0)) & 0xC0u) >> 2));
                const float d2  = d    * static_cast<float>((b_lo1 & 0xFu) | (((s0 >> (sh + 8)) & 0xC0u) >> 2));
                const float dm2 = dmin * static_cast<float>((b_lo1 >> 4)   | (((s1 >> (sh + 8)) & 0xC0u) >> 2));
                const uint32_t qv = q32[16 + lane];
                const uint32_t u1 = 1u << ((2 + grp2) * 2), u2 = 2u << ((2 + grp2) * 2);
                auto ql_f = [&](int i) -> float {
                    uint32_t by = (qv >> (i * 8)) & 0xFu;
                    if constexpr (WType == GGML_Q5_K) by += (((hv >> (i * 8)) & u1) ? 16u : 0u);
                    return static_cast<float>(by);
                };
                auto qh_f = [&](int i) -> float {
                    uint32_t by = (qv >> (i * 8 + 4)) & 0xFu;
                    if constexpr (WType == GGML_Q5_K) by += (((hv >> (i * 8)) & u2) ? 16u : 0u);
                    return static_cast<float>(by);
                };
                const float wl0 = ql_f(0), wl1 = ql_f(1), wl2 = ql_f(2), wl3 = ql_f(3);
                const float wh0 = qh_f(0), wh1 = qh_f(1), wh2 = qh_f(2), wh3 = qh_f(3);
                const int off1 = k_base + (2 + grp2) * 64 + l4;
                auto accum = [&](float& dst, const float* xp) {
                    const sycl::float4 xl = *reinterpret_cast<const sycl::float4*>(xp + off1);
                    const sycl::float4 xh = *reinterpret_cast<const sycl::float4*>(xp + off1 + 32);
                    const float sl   = mac(mac(mac(wl0 * xl.x(), wl1, xl.y()), wl2, xl.z()), wl3, xl.w());
                    const float xl_s = xl.x() + xl.y() + xl.z() + xl.w();
                    const float sh_a = mac(mac(mac(wh0 * xh.x(), wh1, xh.y()), wh2, xh.z()), wh3, xh.w());
                    const float xh_s = xh.x() + xh.y() + xh.z() + xh.w();
                    dst = mac(mac(mac(mac(dst, d1, sl), -dm1, xl_s), d2, sh_a), -dm2, xh_s);
                };
                accum(a0, x0);
                if constexpr (CNT > 1) accum(a1, x1);
                if constexpr (CNT > 2) accum(a2, x2);
                if constexpr (CNT > 3) accum(a3, x3);
            }
        }
    } else if constexpr (WType == GGML_MXFP4) {
        // Wave-22Y: byte loads only (17-byte blocks leave odd blocks unaligned); the launch_gemv_m1_r4<MXFP4> lane map
        // (lane l owns elements l and l + 16) and per-row order, so an expert row matches the dense GEMV bit for bit.
        const int nb = K / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * 17;
            const float d = ggml_elem::e8m0_half(blk[0]);
            const uint32_t v = blk[1 + lane];
            const float w0 = ggml_elem::mxfp4_code(v & 15u), w1 = ggml_elem::mxfp4_code(v >> 4);
            const int k0 = b * 32 + lane;
            a0 = mac(a0, d, w0 * x0[k0] + w1 * x0[k0 + 16]);
            if constexpr (CNT > 1) a1 = mac(a1, d, w0 * x1[k0] + w1 * x1[k0 + 16]);
            if constexpr (CNT > 2) a2 = mac(a2, d, w0 * x2[k0] + w1 * x2[k0 + 16]);
            if constexpr (CNT > 3) a3 = mac(a3, d, w0 * x3[k0] + w1 * x3[k0 + 16]);
        }
    } else if constexpr (WType == GGML_Q6_K) {
        const int nb = K / 256;
        const int q_sel     = lane >> 3;
        const int l4        = (lane & 7) * 4;
        const int is        = (lane >> 2) & 1;
        const int qh_sh_lo  = q_sel * 2;
        const int qh_sh_hi  = 4 + q_sel * 2;
        const int sc_idx_lo = q_sel * 2 + is;
        const int sc_idx_hi = 4 + q_sel * 2 + is;

        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * 210;
            const float d = f16_bits_to_f32(rd_u16_a2(blk + 208));
            const int k_base = b * 256;
            #pragma unroll
            for (int half_i = 0; half_i < 2; ++half_i) {
                const int8_t* sc_h = reinterpret_cast<const int8_t*>(blk + 192 + half_i * 8);
                const float sc_lo = d * static_cast<float>(sc_h[sc_idx_lo]);
                const float sc_hi = d * static_cast<float>(sc_h[sc_idx_hi]);
                const uint32_t qlv = rd_u32_a2(blk + half_i * 64 + lane * 4);
                const uint32_t qhv = rd_u32_a2(blk + 128 + half_i * 32 + l4);
                const float wl0 = static_cast<float>(static_cast<int>(((qlv >>  0) & 0xFu) | (((qhv >> ( 0 + qh_sh_lo)) & 3u) << 4)) - 32);
                const float wh0 = static_cast<float>(static_cast<int>(((qlv >>  4) & 0xFu) | (((qhv >> ( 0 + qh_sh_hi)) & 3u) << 4)) - 32);
                const float wl1 = static_cast<float>(static_cast<int>(((qlv >>  8) & 0xFu) | (((qhv >> ( 8 + qh_sh_lo)) & 3u) << 4)) - 32);
                const float wh1 = static_cast<float>(static_cast<int>(((qlv >> 12) & 0xFu) | (((qhv >> ( 8 + qh_sh_hi)) & 3u) << 4)) - 32);
                const float wl2 = static_cast<float>(static_cast<int>(((qlv >> 16) & 0xFu) | (((qhv >> (16 + qh_sh_lo)) & 3u) << 4)) - 32);
                const float wh2 = static_cast<float>(static_cast<int>(((qlv >> 20) & 0xFu) | (((qhv >> (16 + qh_sh_hi)) & 3u) << 4)) - 32);
                const float wl3 = static_cast<float>(static_cast<int>(((qlv >> 24) & 0xFu) | (((qhv >> (24 + qh_sh_lo)) & 3u) << 4)) - 32);
                const float wh3 = static_cast<float>(static_cast<int>(((qlv >> 28) & 0xFu) | (((qhv >> (24 + qh_sh_hi)) & 3u) << 4)) - 32);
                const int x_off = k_base + half_i * 128 + q_sel * 32 + l4;
                auto accum = [&](float& dst, const float* xp) {
                    const sycl::float4 xl = *reinterpret_cast<const sycl::float4*>(xp + x_off);
                    const sycl::float4 xh = *reinterpret_cast<const sycl::float4*>(xp + x_off + 64);
                    const float dl = mac(mac(mac(wl0 * xl.x(), wl1, xl.y()), wl2, xl.z()), wl3, xl.w());
                    const float dh = mac(mac(mac(wh0 * xh.x(), wh1, xh.y()), wh2, xh.z()), wh3, xh.w());
                    dst = mac(mac(dst, sc_lo, dl), sc_hi, dh);
                };
                accum(a0, x0);
                if constexpr (CNT > 1) accum(a1, x1);
                if constexpr (CNT > 2) accum(a2, x2);
                if constexpr (CNT > 3) accum(a3, x3);
            }
        }
    } else if constexpr (WType == GGML_BF16) {
        const bool vec8 = ((K & 127) == 0)
                       && ((reinterpret_cast<uintptr_t>(wrow) & 15u) == 0u)
                       && ((reinterpret_cast<uintptr_t>(x0) & 15u) == 0u)
                       && ((CNT < 2) || ((reinterpret_cast<uintptr_t>(x1) & 15u) == 0u))
                       && ((CNT < 3) || ((reinterpret_cast<uintptr_t>(x2) & 15u) == 0u))
                       && ((CNT < 4) || ((reinterpret_cast<uintptr_t>(x3) & 15u) == 0u));
        if (vec8) {
            for (int k = lane * 8; k < K; k += B70_SG * 8) {
                const sycl::uint4 raw = *reinterpret_cast<const sycl::uint4*>(wrow + static_cast<size_t>(k) * 2);
                const float w0 = bf16_bits_to_f32(static_cast<uint16_t>(raw.x() & 0xFFFFu));
                const float w1 = bf16_bits_to_f32(static_cast<uint16_t>(raw.x() >> 16));
                const float w2 = bf16_bits_to_f32(static_cast<uint16_t>(raw.y() & 0xFFFFu));
                const float w3 = bf16_bits_to_f32(static_cast<uint16_t>(raw.y() >> 16));
                const float w4 = bf16_bits_to_f32(static_cast<uint16_t>(raw.z() & 0xFFFFu));
                const float w5 = bf16_bits_to_f32(static_cast<uint16_t>(raw.z() >> 16));
                const float w6 = bf16_bits_to_f32(static_cast<uint16_t>(raw.w() & 0xFFFFu));
                const float w7 = bf16_bits_to_f32(static_cast<uint16_t>(raw.w() >> 16));
                auto accum = [&](float& dst, const float* xp) {
                    const sycl::float4 xv0 = *reinterpret_cast<const sycl::float4*>(xp + k);
                    const sycl::float4 xv1 = *reinterpret_cast<const sycl::float4*>(xp + k + 4);
                    float a = dst;
                    a = mac(a, w0, xv0.x()); a = mac(a, w1, xv0.y());
                    a = mac(a, w2, xv0.z()); a = mac(a, w3, xv0.w());
                    a = mac(a, w4, xv1.x()); a = mac(a, w5, xv1.y());
                    a = mac(a, w6, xv1.z()); a = mac(a, w7, xv1.w());
                    dst = a;
                };
                accum(a0, x0);
                if constexpr (CNT > 1) accum(a1, x1);
                if constexpr (CNT > 2) accum(a2, x2);
                if constexpr (CNT > 3) accum(a3, x3);
            }
        } else {
            const uint16_t* wp = reinterpret_cast<const uint16_t*>(wrow);
            for (int k = lane; k < K; k += B70_SG) {
                const float wv = bf16_bits_to_f32(wp[k]);
                a0 = mac(a0, wv, x0[k]);
                if constexpr (CNT > 1) a1 = mac(a1, wv, x1[k]);
                if constexpr (CNT > 2) a2 = mac(a2, wv, x2[k]);
                if constexpr (CNT > 3) a3 = mac(a3, wv, x3[k]);
            }
        }
    }
    o0 = sycl::reduce_over_group(sg, a0, sycl::plus<float>());
    if constexpr (CNT > 1) o1 = sycl::reduce_over_group(sg, a1, sycl::plus<float>());
    if constexpr (CNT > 2) o2 = sycl::reduce_over_group(sg, a2, sycl::plus<float>());
    if constexpr (CNT > 3) o3 = sycl::reduce_over_group(sg, a3, sycl::plus<float>());
}

template <uint32_t WType>
inline float dot_row_sg(sycl::sub_group sg, int lane, const uint8_t* wrow, const float* x, int K) {
    if constexpr (WType == GGML_Q2_K || WType == GGML_Q3_K || WType == GGML_Q8_0 || WType == GGML_Q4_K || WType == GGML_Q5_K || WType == GGML_Q6_K || WType == GGML_BF16 ||
                  WType == GGML_MXFP4) {
        float o0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        dot_row_sg_multi<WType, 1>(sg, lane, wrow, x, x, x, x, K, o0, d1, d2, d3);
        return o0;
    }
    float acc = 0.0f;
    if constexpr (WType == GGML_Q4_0) {
        const int nb = K / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * 18;
            float d = f16_bits_to_f32(rd_u16(blk));
            uint8_t v = blk[2 + lane];
            int k0 = b * 32 + lane;
            acc = mac(acc, d, static_cast<float>(static_cast<int>(v & 0x0F) - 8) * x[k0]
                            + static_cast<float>(static_cast<int>(v >> 4)   - 8) * x[k0 + 16]);
        }
    } else if constexpr (WType == GGML_Q5_0) {
        // Wave-22Y: launch_gemm_typed<Q5_0>'s per-row arithmetic; qh assembled bytewise (22-byte blocks).
        const int nb = K / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * 22;
            const float d = f16_bits_to_f32(rd_u16(blk));
            const uint32_t qh = static_cast<uint32_t>(blk[2]) | (static_cast<uint32_t>(blk[3]) << 8)
                              | (static_cast<uint32_t>(blk[4]) << 16) | (static_cast<uint32_t>(blk[5]) << 24);
            const uint8_t v = blk[6 + lane];
            const float w0 = static_cast<float>(((v & 0x0F) | static_cast<int>(((qh >> lane) << 4) & 0x10u)) - 16);
            const float w1 = static_cast<float>(((v >> 4)   | static_cast<int>((qh >> (lane + 12)) & 0x10u)) - 16);
            const int k0 = b * 32 + lane;
            acc = mac(acc, d, w0 * x[k0] + w1 * x[k0 + 16]);
        }
    } else if constexpr (WType == GGML_IQ4_NL) {
        const int nb = K / 32;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * 18;
            float d = f16_bits_to_f32(rd_u16(blk));
            uint8_t v = blk[2 + lane];
            int k0 = b * 32 + lane;
            acc = mac(acc, d, iq4nl_val(v & 0x0F) * x[k0] + iq4nl_val(v >> 4) * x[k0 + 16]);
        }
    } else if constexpr (WType == GGML_IQ4_XS) {
        const int nb = K / 256;
        for (int b = 0; b < nb; ++b) {
            const uint32_t* hdr = reinterpret_cast<const uint32_t*>(wrow + static_cast<size_t>(b) * 136);
            uint32_t h0 = hdr[0], scales_l = hdr[1];
            float d = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
            uint32_t scales_h = h0 >> 16;
            const uint8_t* qs = reinterpret_cast<const uint8_t*>(hdr + 2);
            #pragma unroll
            for (int ib = 0; ib < 8; ++ib) {
                int ls = static_cast<int>(((scales_l >> (4 * ib)) & 0xFu) | (((scales_h >> (2 * ib)) & 3u) << 4));
                float dl = d * static_cast<float>(ls - 32);
                uint8_t v = qs[ib * 16 + lane];
                const float* xm = x + b * 256 + ib * 32 + lane;
                acc = mac(acc, dl, iq4nl_val(v & 0x0F) * xm[0] + iq4nl_val(v >> 4) * xm[16]);
            }
        }
    } else if constexpr (WType == GGML_Q6_K) {
        const int nb = K / 256;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * 210;
            const uint8_t* ql = blk, *qh = blk + 128;
            const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192);
            float d = f16_bits_to_f32(rd_u16(blk + 208));
            #pragma unroll
            for (int half_i = 0; half_i < 2; ++half_i) {
                const uint8_t* ql_h = ql + half_i * 64, *qh_h = qh + half_i * 32;
                const int8_t*  sc_h = sc + half_i * 8;
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    int l = p * 16 + lane;
                    uint8_t ql0 = ql_h[l], ql1 = ql_h[l + 32], qhv = qh_h[l];
                    const float* xm = x + b * 256 + half_i * 128 + l;
                    acc += d * (
                        static_cast<float>(sc_h[p + 0]) * static_cast<float>(static_cast<int>((ql0 & 0xF) | (((qhv >> 0) & 3) << 4)) - 32) * xm[0] +
                        static_cast<float>(sc_h[p + 2]) * static_cast<float>(static_cast<int>((ql1 & 0xF) | (((qhv >> 2) & 3) << 4)) - 32) * xm[32] +
                        static_cast<float>(sc_h[p + 4]) * static_cast<float>(static_cast<int>((ql0 >>  4) | (((qhv >> 4) & 3) << 4)) - 32) * xm[64] +
                        static_cast<float>(sc_h[p + 6]) * static_cast<float>(static_cast<int>((ql1 >>  4) | (((qhv >> 6) & 3) << 4)) - 32) * xm[96]
                    );
                }
            }
        }
    } else if constexpr (WType == GGML_BF16) {
        const uint16_t* wp = reinterpret_cast<const uint16_t*>(wrow);
        for (int k = lane; k < K; k += B70_SG) acc = mac(acc, bf16_bits_to_f32(wp[k]), x[k]);
    } else if constexpr (WType == GGML_F16) {
        const uint16_t* wp = reinterpret_cast<const uint16_t*>(wrow);
        for (int k = lane; k < K; k += B70_SG) acc = mac(acc, f16_bits_to_f32(wp[k]), x[k]);
    } else if constexpr (WType == GGML_F32) {
        const float* wp = reinterpret_cast<const float*>(wrow);
        for (int k = lane; k < K; k += B70_SG) acc = mac(acc, wp[k], x[k]);
    }
    return sycl::reduce_over_group(sg, acc, sycl::plus<float>());
}

// Fast branchless 2B-odd 32-bit load for Q6_K odd block (offset 2 mod 4 where +2B past ptr+3 is in-bounds)
inline uint32_t rd_u32_odd2(const uint8_t* ptr) {
    const uint32_t* p4 = reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(ptr) - 2u);
    return (p4[0] >> 16) | (p4[1] << 16);
}

// Fused Gate+Up+Act M=1 Kernel (grf_size<128>, 0 B spill!)
// For Q4_K/Q5_K/Q8_0, processes R=2 rows/SG and fuses gate & up into a single K-loop so X is loaded ONCE per 4 rows!
template <uint32_t WType, bool USE_GEGLU>
struct MoeGateUpActScalarKernel {
    static constexpr int WG_SG = (WType == GGML_Q4_K || WType == GGML_Q5_K) ? 4 : 8;
    static constexpr int R = (WType == GGML_Q4_K || WType == GGML_Q5_K || WType == GGML_Q4_K_P || WType == GGML_Q5_K_P || WType == GGML_Q8_0 || WType == GGML_BF16) ? 2 : 1;
    const uint8_t* W_gate;
    const uint8_t* W_up;
    const float* X;
    const int32_t* exp_ids;
    float* act_out;
    size_t rb, exp_bytes_gate, exp_bytes_up;
    int total_jobs, pairs_per_exp, top_k, FF_exp, K, exp_lo, exp_hi;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    static inline float act_mul(float gv, float uv) {
        float a;
        if constexpr (USE_GEGLU) {
            constexpr float kSqrt2OverPi = 0.7978845608028654f;
            a = 0.5f * gv * (1.0f + sycl::tanh(kSqrt2OverPi * (gv + 0.044715f * gv * gv * gv)));
        } else {
            a = gv / (1.0f + sycl::exp(-gv));
        }
        return a * uv;
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int job   = static_cast<int>(it.get_group(0)) * WG_SG + sg_id;
        if (job >= total_jobs) return;

        const int pair_i = job % pairs_per_exp;
        const int mk     = job / pairs_per_exp;
        const int row0   = pair_i * R;
        const int k_i    = mk % top_k;
        const int m      = mk / top_k;
        const int eid    = exp_ids[static_cast<size_t>(m) * top_k + k_i];
        const size_t out_base = static_cast<size_t>(mk) * FF_exp + row0;
        if (eid < exp_lo || eid >= exp_hi) {
            if (lane == 0) {
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    if (row0 + r < FF_exp) act_out[out_base + r] = 0.0f;
                }
            }
            return;
        }
        const int le = eid - exp_lo;
        const float* xm = X + static_cast<size_t>(m) * K;
        const uint8_t* g_exp = W_gate + static_cast<size_t>(le) * exp_bytes_gate;
        const uint8_t* u_exp = W_up
            ? (W_up   + static_cast<size_t>(le) * exp_bytes_up)
            : (W_gate + static_cast<size_t>(le) * exp_bytes_gate + static_cast<size_t>(FF_exp) * rb);

        if constexpr (WType == GGML_Q4_K_P || WType == GGML_Q5_K_P) {
            // Fused 4-row (g0, u0, g1, u1) single K-loop: loads X ONCE per block b + branchless 64B coalesced qs (2.0x faster!)
            constexpr bool IS_Q5 = (WType == GGML_Q5_K_P);
            const int nb = K / 256;
            const size_t n_g_exp = static_cast<size_t>(W_up ? FF_exp : (2 * FF_exp));
            const size_t b_per_exp = n_g_exp * static_cast<size_t>(nb);
            const uint8_t* u_base = W_up ? (W_up + static_cast<size_t>(le) * exp_bytes_up) : g_exp;
            const int u_row_off = W_up ? 0 : FF_exp;
            const size_t hdr_plane_off = b_per_exp * (IS_Q5 ? 160u : 128u);
            const uint8_t* g_qs = g_exp;
            const uint8_t* g_qh = IS_Q5 ? (g_exp + b_per_exp * 128u) : nullptr;
            const sycl::uint4* g_hdr = reinterpret_cast<const sycl::uint4*>(g_exp + hdr_plane_off);
            const uint8_t* u_qs = u_base;
            const uint8_t* u_qh = IS_Q5 ? (u_base + b_per_exp * 128u) : nullptr;
            const sycl::uint4* u_hdr = reinterpret_cast<const sycl::uint4*>(u_base + hdr_plane_off);

            const int row1 = (row0 + 1 < FF_exp) ? (row0 + 1) : row0;
            const size_t rbg0 = static_cast<size_t>(row0) * static_cast<size_t>(nb);
            const size_t rbg1 = static_cast<size_t>(row1) * static_cast<size_t>(nb);
            const size_t rbu0 = static_cast<size_t>(row0 + u_row_off) * static_cast<size_t>(nb);
            const size_t rbu1 = static_cast<size_t>(row1 + u_row_off) * static_cast<size_t>(nb);

            const int grp2 = lane >> 3;
            const int l4   = (lane & 7) * 4;
            const int sh   = grp2 * 16;
            float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;

            for (int b = 0; b < nb; ++b) {
                const int k_base = b * 256;
                const int off0 = k_base + grp2 * 64 + l4;
                const int off1 = k_base + (2 + grp2) * 64 + l4;
                const sycl::float4 xl0 = *reinterpret_cast<const sycl::float4*>(xm + off0);
                const sycl::float4 xh0 = *reinterpret_cast<const sycl::float4*>(xm + off0 + 32);
                const sycl::float4 xl1 = *reinterpret_cast<const sycl::float4*>(xm + off1);
                const sycl::float4 xh1 = *reinterpret_cast<const sycl::float4*>(xm + off1 + 32);
                const float xl0_s = xl0.x() + xl0.y() + xl0.z() + xl0.w();
                const float xh0_s = xh0.x() + xh0.y() + xh0.z() + xh0.w();
                const float xl1_s = xl1.x() + xl1.y() + xl1.z() + xl1.w();
                const float xh1_s = xh1.x() + xh1.y() + xh1.z() + xh1.w();

                auto eval_blk_p = [&](const uint8_t* qs_p, const uint8_t* qh_p, const sycl::uint4* hdr_p, size_t bid, float& acc) {
                    const sycl::uint4 hdr = hdr_p[bid];
                    const uint32_t h0 = hdr.x(), s0 = hdr.y(), s1 = hdr.z(), s2 = hdr.w();
                    const float d    = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
                    const float dmin = f16_bits_to_f32(static_cast<uint16_t>(h0 >> 16));
                    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(qs_p + bid * 128u);
                    uint32_t hv = 0;
                    if constexpr (IS_Q5) hv = reinterpret_cast<const uint32_t*>(qh_p + bid * 32u)[lane & 7];
                    {
                        const float d1  = d    * static_cast<float>((s0 >> (sh + 0)) & 63u);
                        const float dm1 = dmin * static_cast<float>((s1 >> (sh + 0)) & 63u);
                        const float d2  = d    * static_cast<float>((s0 >> (sh + 8)) & 63u);
                        const float dm2 = dmin * static_cast<float>((s1 >> (sh + 8)) & 63u);
                        const uint32_t qv = q32[lane];
                        const uint32_t u1 = 1u << (grp2 * 2), u2 = 2u << (grp2 * 2);
                        auto ql = [&](int i) -> float { uint32_t by = (qv >> (i * 8)) & 0xFu; if constexpr (IS_Q5) by += (((hv >> (i * 8)) & u1) ? 16u : 0u); return static_cast<float>(by); };
                        auto qh = [&](int i) -> float { uint32_t by = (qv >> (i * 8 + 4)) & 0xFu; if constexpr (IS_Q5) by += (((hv >> (i * 8)) & u2) ? 16u : 0u); return static_cast<float>(by); };
                        const float sl  = mac(mac(mac(ql(0) * xl0.x(), ql(1), xl0.y()), ql(2), xl0.z()), ql(3), xl0.w());
                        const float sha = mac(mac(mac(qh(0) * xh0.x(), qh(1), xh0.y()), qh(2), xh0.z()), qh(3), xh0.w());
                        acc = mac(mac(mac(mac(acc, d1, sl), -dm1, xl0_s), d2, sha), -dm2, xh0_s);
                    }
                    {
                        const uint32_t b_lo0 = (s2 >> (sh + 0)) & 0xFFu, b_lo1 = (s2 >> (sh + 8)) & 0xFFu;
                        const float d1  = d    * static_cast<float>((b_lo0 & 0xFu) | (((s0 >> (sh + 0)) & 0xC0u) >> 2));
                        const float dm1 = dmin * static_cast<float>((b_lo0 >> 4)   | (((s1 >> (sh + 0)) & 0xC0u) >> 2));
                        const float d2  = d    * static_cast<float>((b_lo1 & 0xFu) | (((s0 >> (sh + 8)) & 0xC0u) >> 2));
                        const float dm2 = dmin * static_cast<float>((b_lo1 >> 4)   | (((s1 >> (sh + 8)) & 0xC0u) >> 2));
                        const uint32_t qv = q32[16 + lane];
                        const uint32_t u1 = 1u << ((2 + grp2) * 2), u2 = 2u << ((2 + grp2) * 2);
                        auto ql = [&](int i) -> float { uint32_t by = (qv >> (i * 8)) & 0xFu; if constexpr (IS_Q5) by += (((hv >> (i * 8)) & u1) ? 16u : 0u); return static_cast<float>(by); };
                        auto qh = [&](int i) -> float { uint32_t by = (qv >> (i * 8 + 4)) & 0xFu; if constexpr (IS_Q5) by += (((hv >> (i * 8)) & u2) ? 16u : 0u); return static_cast<float>(by); };
                        const float sl  = mac(mac(mac(ql(0) * xl1.x(), ql(1), xl1.y()), ql(2), xl1.z()), ql(3), xl1.w());
                        const float sha = mac(mac(mac(qh(0) * xh1.x(), qh(1), xh1.y()), qh(2), xh1.z()), qh(3), xh1.w());
                        acc = mac(mac(mac(mac(acc, d1, sl), -dm1, xl1_s), d2, sha), -dm2, xh1_s);
                    }
                };
                const size_t sb = static_cast<size_t>(b);
                eval_blk_p(g_qs, g_qh, g_hdr, rbg0 + sb, ag0);
                eval_blk_p(u_qs, u_qh, u_hdr, rbu0 + sb, au0);
                eval_blk_p(g_qs, g_qh, g_hdr, rbg1 + sb, ag1);
                eval_blk_p(u_qs, u_qh, u_hdr, rbu1 + sb, au1);
            }
            const float gv0 = sycl::reduce_over_group(sg, ag0, sycl::plus<float>());
            const float uv0 = sycl::reduce_over_group(sg, au0, sycl::plus<float>());
            const float gv1 = sycl::reduce_over_group(sg, ag1, sycl::plus<float>());
            const float uv1 = sycl::reduce_over_group(sg, au1, sycl::plus<float>());
            if (lane == 0) {
                act_out[out_base + 0] = act_mul(gv0, uv0);
                if (row0 + 1 < FF_exp) act_out[out_base + 1] = act_mul(gv1, uv1);
            }
        } else if constexpr (WType == GGML_Q6_K_P) {
            const int nb = K / 256;
            const size_t n_g_exp = static_cast<size_t>(W_up ? FF_exp : (2 * FF_exp));
            const size_t b_per_exp = n_g_exp * static_cast<size_t>(nb);
            const uint8_t* u_base = W_up ? (W_up + static_cast<size_t>(le) * exp_bytes_up) : g_exp;
            const int u_row_off = W_up ? 0 : FF_exp;
            const float* xp[1] = {xm};
            auto eval_row_q6kp = [&](const uint8_t* base, int r_idx) -> float {
                const size_t rb0 = static_cast<size_t>(r_idx) * static_cast<size_t>(nb);
                const uint8_t* ql_r = base + rb0 * 128u;
                const uint8_t* qh_r = base + b_per_exp * 128u + rb0 * 64u;
                const int8_t*  sc_r = reinterpret_cast<const int8_t*>(base + b_per_exp * 192u + rb0 * 16u);
                const uint16_t* d_r = reinterpret_cast<const uint16_t*>(base + b_per_exp * 208u) + rb0;
                float a[1] = {0.0f};
                dot_q6kp_row_multi<1>(lane, ql_r, qh_r, sc_r, d_r, nb, xp, a);
                return sycl::reduce_over_group(sg, a[0], sycl::plus<float>());
            };
            const float gv = eval_row_q6kp(g_exp,  row0);
            const float uv = eval_row_q6kp(u_base, row0 + u_row_off);
            if (lane == 0) act_out[out_base] = act_mul(gv, uv);
        } else if constexpr (WType == GGML_Q4_K || WType == GGML_Q5_K) {
            const int row1 = (row0 + 1 < FF_exp) ? (row0 + 1) : row0;
            const uint8_t* g0_row = g_exp + static_cast<size_t>(row0) * rb;
            const uint8_t* u0_row = u_exp + static_cast<size_t>(row0) * rb;
            const uint8_t* g1_row = g_exp + static_cast<size_t>(row1) * rb;
            const uint8_t* u1_row = u_exp + static_cast<size_t>(row1) * rb;

            const int nb = K / 256;
            const int grp2 = lane >> 3;
            const int l4   = (lane & 7) * 4;
            const int sh   = grp2 * 16;
            constexpr size_t BLK_BYTES = (WType == GGML_Q4_K) ? 144 : 176;
            constexpr size_t QOFF      = (WType == GGML_Q4_K) ? 16  : 48;
            float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;

            for (int b = 0; b < nb; ++b) {
                const int k_base = b * 256;
                const int off0 = k_base + grp2 * 64 + l4;
                const int off1 = k_base + (2 + grp2) * 64 + l4;
                const sycl::float4 xl0 = *reinterpret_cast<const sycl::float4*>(xm + off0);
                const sycl::float4 xh0 = *reinterpret_cast<const sycl::float4*>(xm + off0 + 32);
                const sycl::float4 xl1 = *reinterpret_cast<const sycl::float4*>(xm + off1);
                const sycl::float4 xh1 = *reinterpret_cast<const sycl::float4*>(xm + off1 + 32);
                const float xl0_s = xl0.x() + xl0.y() + xl0.z() + xl0.w();
                const float xh0_s = xh0.x() + xh0.y() + xh0.z() + xh0.w();
                const float xl1_s = xl1.x() + xl1.y() + xl1.z() + xl1.w();
                const float xh1_s = xh1.x() + xh1.y() + xh1.z() + xh1.w();
                const size_t boff = static_cast<size_t>(b) * BLK_BYTES;

                auto eval_blk = [&](const uint8_t* blk) -> float {
                    const sycl::uint4 hdr = *reinterpret_cast<const sycl::uint4*>(blk);
                    const uint32_t h0 = hdr.x(), s0 = hdr.y(), s1 = hdr.z(), s2 = hdr.w();
                    const float d    = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
                    const float dmin = f16_bits_to_f32(static_cast<uint16_t>(h0 >> 16));
                    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(blk + QOFF);
                    uint32_t hv = 0;
                    if constexpr (WType == GGML_Q5_K) hv = reinterpret_cast<const uint32_t*>(blk + 16)[lane & 7];
                    float res = 0.0f;
                    {
                        const float d1  = d    * static_cast<float>((s0 >> (sh + 0)) & 63u);
                        const float dm1 = dmin * static_cast<float>((s1 >> (sh + 0)) & 63u);
                        const float d2  = d    * static_cast<float>((s0 >> (sh + 8)) & 63u);
                        const float dm2 = dmin * static_cast<float>((s1 >> (sh + 8)) & 63u);
                        const uint32_t qv = q32[lane];
                        const uint32_t u1 = 1u << (grp2 * 2), u2 = 2u << (grp2 * 2);
                        auto ql = [&](int i) -> float {
                            uint32_t by = (qv >> (i * 8)) & 0xFu;
                            if constexpr (WType == GGML_Q5_K) by += (((hv >> (i * 8)) & u1) ? 16u : 0u);
                            return static_cast<float>(by);
                        };
                        auto qh = [&](int i) -> float {
                            uint32_t by = (qv >> (i * 8 + 4)) & 0xFu;
                            if constexpr (WType == GGML_Q5_K) by += (((hv >> (i * 8)) & u2) ? 16u : 0u);
                            return static_cast<float>(by);
                        };
                        const float sl   = mac(mac(mac(ql(0) * xl0.x(), ql(1), xl0.y()), ql(2), xl0.z()), ql(3), xl0.w());
                        const float sh_a = mac(mac(mac(qh(0) * xh0.x(), qh(1), xh0.y()), qh(2), xh0.z()), qh(3), xh0.w());
                        res = mac(mac(mac(mac(res, d1, sl), -dm1, xl0_s), d2, sh_a), -dm2, xh0_s);
                    }
                    {
                        const uint32_t b_lo0 = (s2 >> (sh + 0)) & 0xFFu, b_lo1 = (s2 >> (sh + 8)) & 0xFFu;
                        const float d1  = d    * static_cast<float>((b_lo0 & 0xFu) | (((s0 >> (sh + 0)) & 0xC0u) >> 2));
                        const float dm1 = dmin * static_cast<float>((b_lo0 >> 4)   | (((s1 >> (sh + 0)) & 0xC0u) >> 2));
                        const float d2  = d    * static_cast<float>((b_lo1 & 0xFu) | (((s0 >> (sh + 8)) & 0xC0u) >> 2));
                        const float dm2 = dmin * static_cast<float>((b_lo1 >> 4)   | (((s1 >> (sh + 8)) & 0xC0u) >> 2));
                        const uint32_t qv = q32[16 + lane];
                        const uint32_t u1 = 1u << ((2 + grp2) * 2), u2 = 2u << ((2 + grp2) * 2);
                        auto ql = [&](int i) -> float {
                            uint32_t by = (qv >> (i * 8)) & 0xFu;
                            if constexpr (WType == GGML_Q5_K) by += (((hv >> (i * 8)) & u1) ? 16u : 0u);
                            return static_cast<float>(by);
                        };
                        auto qh = [&](int i) -> float {
                            uint32_t by = (qv >> (i * 8 + 4)) & 0xFu;
                            if constexpr (WType == GGML_Q5_K) by += (((hv >> (i * 8)) & u2) ? 16u : 0u);
                            return static_cast<float>(by);
                        };
                        const float sl   = mac(mac(mac(ql(0) * xl1.x(), ql(1), xl1.y()), ql(2), xl1.z()), ql(3), xl1.w());
                        const float sh_a = mac(mac(mac(qh(0) * xh1.x(), qh(1), xh1.y()), qh(2), xh1.z()), qh(3), xh1.w());
                        res = mac(mac(mac(mac(res, d1, sl), -dm1, xl1_s), d2, sh_a), -dm2, xh1_s);
                    }
                    return res;
                };
                ag0 += eval_blk(g0_row + boff);
                au0 += eval_blk(u0_row + boff);
                ag1 += eval_blk(g1_row + boff);
                au1 += eval_blk(u1_row + boff);
            }
            const float gv0 = sycl::reduce_over_group(sg, ag0, sycl::plus<float>());
            const float uv0 = sycl::reduce_over_group(sg, au0, sycl::plus<float>());
            const float gv1 = sycl::reduce_over_group(sg, ag1, sycl::plus<float>());
            const float uv1 = sycl::reduce_over_group(sg, au1, sycl::plus<float>());
            if (lane == 0) {
                act_out[out_base + 0] = act_mul(gv0, uv0);
                if (row0 + 1 < FF_exp) act_out[out_base + 1] = act_mul(gv1, uv1);
            }
        } else if constexpr (WType == GGML_Q8_0) {
            const int row1 = (row0 + 1 < FF_exp) ? (row0 + 1) : row0;
            const uint8_t* g0_row = g_exp + static_cast<size_t>(row0) * rb;
            const uint8_t* u0_row = u_exp + static_cast<size_t>(row0) * rb;
            const uint8_t* g1_row = g_exp + static_cast<size_t>(row1) * rb;
            const uint8_t* u1_row = u_exp + static_cast<size_t>(row1) * rb;
            const int nb = K / 32;
            float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const sycl::float2 xv = *reinterpret_cast<const sycl::float2*>(xm + b * 32 + lane * 2);
                const size_t boff = static_cast<size_t>(b) * 34;
                auto eval_q8 = [&](const uint8_t* blk, float& acc) {
                    const float d = f16_bits_to_f32(rd_u16_a2(blk));
                    const uint16_t qp = reinterpret_cast<const uint16_t*>(blk + 2)[lane];
                    acc = mac(acc, d, static_cast<float>(static_cast<int8_t>(qp & 0xFFu)) * xv.x()
                                    + static_cast<float>(static_cast<int8_t>(qp >> 8))    * xv.y());
                };
                eval_q8(g0_row + boff, ag0);
                eval_q8(u0_row + boff, au0);
                eval_q8(g1_row + boff, ag1);
                eval_q8(u1_row + boff, au1);
            }
            const float gv0 = sycl::reduce_over_group(sg, ag0, sycl::plus<float>());
            const float uv0 = sycl::reduce_over_group(sg, au0, sycl::plus<float>());
            const float gv1 = sycl::reduce_over_group(sg, ag1, sycl::plus<float>());
            const float uv1 = sycl::reduce_over_group(sg, au1, sycl::plus<float>());
            if (lane == 0) {
                act_out[out_base + 0] = act_mul(gv0, uv0);
                if (row0 + 1 < FF_exp) act_out[out_base + 1] = act_mul(gv1, uv1);
            }
        } else if constexpr (WType == GGML_BF16) {
            const int row1 = (row0 + 1 < FF_exp) ? (row0 + 1) : row0;
            const uint8_t* g0_row = g_exp + static_cast<size_t>(row0) * rb;
            const uint8_t* u0_row = u_exp + static_cast<size_t>(row0) * rb;
            const uint8_t* g1_row = g_exp + static_cast<size_t>(row1) * rb;
            const uint8_t* u1_row = u_exp + static_cast<size_t>(row1) * rb;
            float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
            if (((K & 127) == 0) && ((reinterpret_cast<uintptr_t>(g0_row) & 15u) == 0u) &&
                ((reinterpret_cast<uintptr_t>(xm) & 15u) == 0u)) {
                for (int k = lane * 8; k < K; k += B70_SG * 8) {
                    const sycl::float4 xv0 = *reinterpret_cast<const sycl::float4*>(xm + k);
                    const sycl::float4 xv1 = *reinterpret_cast<const sycl::float4*>(xm + k + 4);
                    const size_t koff = static_cast<size_t>(k) * 2u;
                    auto eval_bf = [&](const uint8_t* rptr, float& acc) {
                        const sycl::uint4 raw = *reinterpret_cast<const sycl::uint4*>(rptr + koff);
                        float a = acc;
                        a = mac(a, bf16_bits_to_f32(static_cast<uint16_t>(raw.x() & 0xFFFFu)), xv0.x());
                        a = mac(a, bf16_bits_to_f32(static_cast<uint16_t>(raw.x() >> 16)),     xv0.y());
                        a = mac(a, bf16_bits_to_f32(static_cast<uint16_t>(raw.y() & 0xFFFFu)), xv0.z());
                        a = mac(a, bf16_bits_to_f32(static_cast<uint16_t>(raw.y() >> 16)),     xv0.w());
                        a = mac(a, bf16_bits_to_f32(static_cast<uint16_t>(raw.z() & 0xFFFFu)), xv1.x());
                        a = mac(a, bf16_bits_to_f32(static_cast<uint16_t>(raw.z() >> 16)),     xv1.y());
                        a = mac(a, bf16_bits_to_f32(static_cast<uint16_t>(raw.w() & 0xFFFFu)), xv1.z());
                        a = mac(a, bf16_bits_to_f32(static_cast<uint16_t>(raw.w() >> 16)),     xv1.w());
                        acc = a;
                    };
                    eval_bf(g0_row, ag0);
                    eval_bf(u0_row, au0);
                    eval_bf(g1_row, ag1);
                    eval_bf(u1_row, au1);
                }
            } else {
                const uint16_t* g0p = reinterpret_cast<const uint16_t*>(g0_row);
                const uint16_t* u0p = reinterpret_cast<const uint16_t*>(u0_row);
                const uint16_t* g1p = reinterpret_cast<const uint16_t*>(g1_row);
                const uint16_t* u1p = reinterpret_cast<const uint16_t*>(u1_row);
                for (int k = lane; k < K; k += B70_SG) {
                    const float xv = xm[k];
                    ag0 = mac(ag0, bf16_bits_to_f32(g0p[k]), xv);
                    au0 = mac(au0, bf16_bits_to_f32(u0p[k]), xv);
                    ag1 = mac(ag1, bf16_bits_to_f32(g1p[k]), xv);
                    au1 = mac(au1, bf16_bits_to_f32(u1p[k]), xv);
                }
            }
            const float gv0 = sycl::reduce_over_group(sg, ag0, sycl::plus<float>());
            const float uv0 = sycl::reduce_over_group(sg, au0, sycl::plus<float>());
            const float gv1 = sycl::reduce_over_group(sg, ag1, sycl::plus<float>());
            const float uv1 = sycl::reduce_over_group(sg, au1, sycl::plus<float>());
            if (lane == 0) {
                act_out[out_base + 0] = act_mul(gv0, uv0);
                if (row0 + 1 < FF_exp) act_out[out_base + 1] = act_mul(gv1, uv1);
            }
        } else {
            const uint8_t* g_row = g_exp + static_cast<size_t>(row0) * rb;
            const uint8_t* u_row = u_exp + static_cast<size_t>(row0) * rb;
            const float gv = dot_row_sg<WType>(sg, lane, g_row, xm, K);
            const float uv = dot_row_sg<WType>(sg, lane, u_row, xm, K);
            if (lane == 0) act_out[out_base] = act_mul(gv, uv);
        }
    }
};

// Fused Expert Gate + Up + Activation (GeGLU or SwiGLU) across M tokens x top_k routed experts!
// If W_up == nullptr, W_gate is fused [K, 2*FF_exp, n_exp] (gate rows 0..FF_exp-1, up rows FF_exp..2*FF_exp-1).
// Optional exp_lo/exp_hi supports expert-parallel TP (skip experts outside [exp_lo, exp_hi)).
template <uint32_t WType, bool USE_GEGLU>
inline void launch_moe_gate_up_act_typed(
    sycl::queue& q,
    const uint8_t* W_gate,
    const uint8_t* W_up,
    const float* X,            // [M, K]
    const int32_t* exp_ids,    // [M, top_k]
    float* act_out,            // [M, top_k, FF_exp]
    int M, int top_k, int FF_exp, int K,
    int exp_lo = 0, int exp_hi = 1 << 30
) {
    const size_t rb = ggml_row_bytes(WType, K);
    const size_t exp_bytes_gate = rb * static_cast<size_t>(W_up ? FF_exp : (2 * FF_exp));
    const size_t exp_bytes_up   = rb * static_cast<size_t>(FF_exp);
    constexpr int R = MoeGateUpActScalarKernel<WType, USE_GEGLU>::R;
    const int pairs_per_exp = (FF_exp + R - 1) / R;
    const int total_jobs = M * top_k * pairs_per_exp;
    constexpr int WG_SG = MoeGateUpActScalarKernel<WType, USE_GEGLU>::WG_SG;
    const int num_wgs = (total_jobs + WG_SG - 1) / WG_SG;

    prof_emit(q.parallel_for(
        sycl::nd_range<1>(num_wgs * WG_SG * B70_SG, WG_SG * B70_SG),
        MoeGateUpActScalarKernel<WType, USE_GEGLU>{
            W_gate, W_up, X, exp_ids, act_out,
            rb, exp_bytes_gate, exp_bytes_up,
            total_jobs, pairs_per_exp, top_k, FF_exp, K, exp_lo, exp_hi
        }
    ));
}

inline void launch_moe_gate_up_act_scalar(
    sycl::queue& q, uint32_t wtype, bool use_geglu,
    const uint8_t* W_gate, const uint8_t* W_up,
    const float* X, const int32_t* exp_ids, float* act_out,
    int M, int top_k, int FF_exp, int K,
    int exp_lo = 0, int exp_hi = 1 << 30
) {
    auto run = [&](auto tag) {
        constexpr uint32_t T = decltype(tag)::value;
        if (use_geglu) launch_moe_gate_up_act_typed<T, true>(q, W_gate, W_up, X, exp_ids, act_out, M, top_k, FF_exp, K, exp_lo, exp_hi);
        else           launch_moe_gate_up_act_typed<T, false>(q, W_gate, W_up, X, exp_ids, act_out, M, top_k, FF_exp, K, exp_lo, exp_hi);
    };
    switch (wtype) {
        case GGML_Q8_0:   run(std::integral_constant<uint32_t, GGML_Q8_0>{});   break;
        case GGML_Q4_0:   run(std::integral_constant<uint32_t, GGML_Q4_0>{});   break;
        case GGML_Q5_0:   run(std::integral_constant<uint32_t, GGML_Q5_0>{});   break;   // Wave-22Y
        case GGML_MXFP4:  run(std::integral_constant<uint32_t, GGML_MXFP4>{});  break;   // Wave-22Y
        case GGML_Q2_K:   run(std::integral_constant<uint32_t, GGML_Q2_K>{});   break;
        case GGML_Q3_K:   run(std::integral_constant<uint32_t, GGML_Q3_K>{});   break;
        case GGML_Q4_K:   run(std::integral_constant<uint32_t, GGML_Q4_K>{});   break;
        case GGML_Q5_K:   run(std::integral_constant<uint32_t, GGML_Q5_K>{});   break;
        case GGML_Q6_K:   run(std::integral_constant<uint32_t, GGML_Q6_K>{});   break;
        case GGML_Q4_K_P: run(std::integral_constant<uint32_t, GGML_Q4_K_P>{}); break;
        case GGML_Q5_K_P: run(std::integral_constant<uint32_t, GGML_Q5_K_P>{}); break;
        case GGML_Q6_K_P: run(std::integral_constant<uint32_t, GGML_Q6_K_P>{}); break;
        case GGML_IQ1_S:
        case GGML_IQ1_M:
        case GGML_IQ2_XXS:
        case GGML_IQ2_XS:
        case GGML_IQ2_S:
        case GGML_IQ3_XXS:
        case GGML_IQ3_S:
            if (!try_launch_iquant_moe_gate_up_act(q, iquant_detail::device_lut(q), kernel_plan::iquant_moe_plan(),
                                                   wtype, use_geglu, W_gate, W_up, X,
                                                   exp_ids, act_out, M, top_k, FF_exp, K,
                                                   exp_lo, exp_hi, iq3s_gu_stats_sink())) {
                throw std::runtime_error("launch_moe_gate_up_act failed for I-quant type: " + std::to_string(wtype));
            }
            break;
        case GGML_IQ4_NL: run(std::integral_constant<uint32_t, GGML_IQ4_NL>{}); break;
        case GGML_IQ4_XS: run(std::integral_constant<uint32_t, GGML_IQ4_XS>{}); break;
        case GGML_BF16:   run(std::integral_constant<uint32_t, GGML_BF16>{});   break;
        case GGML_F16:    run(std::integral_constant<uint32_t, GGML_F16>{});    break;
        case GGML_F32:    run(std::integral_constant<uint32_t, GGML_F32>{});    break;
        default: throw std::runtime_error("launch_moe_gate_up_act unsupported type: " + std::to_string(wtype));
    }
}

// Deterministic Weighted Down-Projection + Reduction across top_k experts (ZERO atomics!, grf_size<128>, 0 B spill!)
// Fast 128-bit uint4/uint32_t Q6_K_P / Q5_K / Q4_K paths + single subgroup reduce across all top_k experts!
template <uint32_t WType>
struct MoeDownReduceScalarKernel {
    static constexpr int WG_SG = 8;
    const uint8_t* W_down;
    const float* act_in;
    const int32_t* exp_ids;
    const float* exp_wts;
    float* out;
    size_t rb, exp_bytes;
    int total_rows, top_k, E, FF_exp, exp_lo, exp_hi;
    bool add_to_out;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int idx   = static_cast<int>(it.get_group(0)) * WG_SG + sg_id;
        if (idx >= total_rows) return;

        const int row = idx % E;
        const int m   = idx / E;
        constexpr bool FUSED_LANE_REDUCE = (WType == GGML_Q6_K_P || WType == GGML_Q5_K || WType == GGML_Q4_K ||
                                            WType == GGML_Q5_K_P || WType == GGML_Q4_K_P || WType == GGML_BF16);
        if constexpr (FUSED_LANE_REDUCE) {
            if constexpr (WType == GGML_BF16) {
                const bool vec8 = ((FF_exp & 127) == 0) && ((reinterpret_cast<uintptr_t>(W_down) & 15u) == 0u) &&
                                  ((reinterpret_cast<uintptr_t>(act_in) & 15u) == 0u);
                float lane_sum = 0.0f;
                for (int k_i = 0; k_i < top_k; ++k_i) {
                    const int eid = exp_ids[static_cast<size_t>(m) * top_k + k_i];
                    if (eid < exp_lo || eid >= exp_hi) continue;
                    const int le = eid - exp_lo;
                    const float wt = exp_wts[static_cast<size_t>(m) * top_k + k_i];
                    const float* am = act_in + (static_cast<size_t>(m) * top_k + k_i) * FF_exp;
                    const uint8_t* wrow = W_down + static_cast<size_t>(le) * exp_bytes + static_cast<size_t>(row) * rb;
                    float a_val = 0.0f;
                    if (vec8) {
                        for (int k = lane * 8; k < FF_exp; k += B70_SG * 8) {
                            const sycl::uint4 raw = *reinterpret_cast<const sycl::uint4*>(wrow + static_cast<size_t>(k) * 2);
                            const sycl::float4 x0 = *reinterpret_cast<const sycl::float4*>(am + k);
                            const sycl::float4 x1 = *reinterpret_cast<const sycl::float4*>(am + k + 4);
                            a_val = mac(a_val, bf16_bits_to_f32(static_cast<uint16_t>(raw.x() & 0xFFFFu)), x0.x());
                            a_val = mac(a_val, bf16_bits_to_f32(static_cast<uint16_t>(raw.x() >> 16)),     x0.y());
                            a_val = mac(a_val, bf16_bits_to_f32(static_cast<uint16_t>(raw.y() & 0xFFFFu)), x0.z());
                            a_val = mac(a_val, bf16_bits_to_f32(static_cast<uint16_t>(raw.y() >> 16)),     x0.w());
                            a_val = mac(a_val, bf16_bits_to_f32(static_cast<uint16_t>(raw.z() & 0xFFFFu)), x1.x());
                            a_val = mac(a_val, bf16_bits_to_f32(static_cast<uint16_t>(raw.z() >> 16)),     x1.y());
                            a_val = mac(a_val, bf16_bits_to_f32(static_cast<uint16_t>(raw.w() & 0xFFFFu)), x1.z());
                            a_val = mac(a_val, bf16_bits_to_f32(static_cast<uint16_t>(raw.w() >> 16)),     x1.w());
                        }
                    } else {
                        const uint16_t* wp = reinterpret_cast<const uint16_t*>(wrow);
                        for (int k = lane; k < FF_exp; k += B70_SG) {
                            a_val = mac(a_val, bf16_bits_to_f32(wp[k]), am[k]);
                        }
                    }
                    lane_sum = mac(lane_sum, wt, a_val);
                }
                const float sum = sycl::reduce_over_group(sg, lane_sum, sycl::plus<float>());
                if (lane == 0) {
                    if (add_to_out) out[idx] += sum;
                    else            out[idx]  = sum;
                }
                return;
            }
            const int nb = FF_exp / 256;
            const size_t b_exp = static_cast<size_t>(E) * static_cast<size_t>(nb);
            const size_t rb0   = static_cast<size_t>(row) * static_cast<size_t>(nb);
            float lane_sum = 0.0f;
            for (int k_i = 0; k_i < top_k; ++k_i) {
                const int eid = exp_ids[static_cast<size_t>(m) * top_k + k_i];
                if (eid < exp_lo || eid >= exp_hi) continue;
                const int le = eid - exp_lo;
                const float wt = exp_wts[static_cast<size_t>(m) * top_k + k_i];
                const float* am = act_in + (static_cast<size_t>(m) * top_k + k_i) * FF_exp;
                float a_val = 0.0f;
                if constexpr (WType == GGML_Q6_K_P) {
                    const uint8_t* wexp = W_down + static_cast<size_t>(le) * exp_bytes;
                    const uint8_t* ql_r = wexp + rb0 * 128u;
                    const uint8_t* qh_r = wexp + b_exp * 128u + rb0 * 64u;
                    const int8_t*  sc_r = reinterpret_cast<const int8_t*>(wexp + b_exp * 192u + rb0 * 16u);
                    const uint16_t* d_r = reinterpret_cast<const uint16_t*>(wexp + b_exp * 208u) + rb0;
                    const float* xp[1] = {am};
                    float a[1] = {0.0f};
                    dot_q6kp_row_multi<1>(lane, ql_r, qh_r, sc_r, d_r, nb, xp, a);
                    a_val = a[0];
                } else if constexpr (WType == GGML_Q4_K_P || WType == GGML_Q5_K_P) {
                    constexpr bool IS_Q5 = (WType == GGML_Q5_K_P);
                    const uint8_t* wexp = W_down + static_cast<size_t>(le) * exp_bytes;
                    const uint8_t* qs_r = wexp + rb0 * 128u;
                    const uint8_t* qh_r = IS_Q5 ? (wexp + b_exp * 128u + rb0 * 32u) : nullptr;
                    const sycl::uint4* hdr_r = reinterpret_cast<const sycl::uint4*>(wexp + b_exp * (IS_Q5 ? 160u : 128u)) + rb0;
                    const float* xp[1] = {am};
                    float a[1] = {0.0f};
                    dot_k45p_row_multi<IS_Q5, 1>(lane, qs_r, qh_r, hdr_r, nb, xp, a);
                    a_val = a[0];
                } else {
                    // Vectorized 128-bit uint4 + uint32_t Q4_K / Q5_K path (16/40 Qwen4 layers!)
                    constexpr bool IS_Q5 = (WType == GGML_Q5_K);
                    constexpr size_t BLK_BYTES = IS_Q5 ? 176u : 144u;
                    constexpr size_t QOFF      = IS_Q5 ? 48u  : 16u;
                    const uint8_t* wrow = W_down + static_cast<size_t>(le) * exp_bytes + static_cast<size_t>(row) * rb;
                    const int grp2 = lane >> 3;
                    const int l4   = (lane & 7) * 4;
                    const int sh   = grp2 * 16;
                    for (int b = 0; b < nb; ++b) {
                        const uint8_t* blk = wrow + static_cast<size_t>(b) * BLK_BYTES;
                        const sycl::uint4 hdr = *reinterpret_cast<const sycl::uint4*>(blk);
                        const uint32_t h0 = hdr.x(), s0_ = hdr.y(), s1_ = hdr.z(), s2_ = hdr.w();
                        const float d    = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
                        const float dmin = f16_bits_to_f32(static_cast<uint16_t>(h0 >> 16));
                        const uint32_t* q32 = reinterpret_cast<const uint32_t*>(blk + QOFF);
                        uint32_t hv = 0;
                        if constexpr (IS_Q5) hv = reinterpret_cast<const uint32_t*>(blk + 16)[lane & 7];
                        const int k_base = b * 256;
                        {
                            const int off0 = k_base + grp2 * 64 + l4;
                            const sycl::float4 xl0 = *reinterpret_cast<const sycl::float4*>(am + off0);
                            const sycl::float4 xh0 = *reinterpret_cast<const sycl::float4*>(am + off0 + 32);
                            const float xl0_s = xl0.x() + xl0.y() + xl0.z() + xl0.w();
                            const float xh0_s = xh0.x() + xh0.y() + xh0.z() + xh0.w();
                            const float d1  = d    * static_cast<float>((s0_ >> (sh + 0)) & 63u);
                            const float dm1 = dmin * static_cast<float>((s1_ >> (sh + 0)) & 63u);
                            const float d2  = d    * static_cast<float>((s0_ >> (sh + 8)) & 63u);
                            const float dm2 = dmin * static_cast<float>((s1_ >> (sh + 8)) & 63u);
                            const uint32_t qv = q32[lane];
                            const uint32_t u1 = 1u << (grp2 * 2), u2 = 2u << (grp2 * 2);
                            auto ql = [&](int i) -> float { uint32_t by = (qv >> (i * 8)) & 0xFu; if constexpr (IS_Q5) by += (((hv >> (i * 8)) & u1) ? 16u : 0u); return static_cast<float>(by); };
                            auto qh = [&](int i) -> float { uint32_t by = (qv >> (i * 8 + 4)) & 0xFu; if constexpr (IS_Q5) by += (((hv >> (i * 8)) & u2) ? 16u : 0u); return static_cast<float>(by); };
                            const float sl  = mac(mac(mac(ql(0) * xl0.x(), ql(1), xl0.y()), ql(2), xl0.z()), ql(3), xl0.w());
                            const float sha = mac(mac(mac(qh(0) * xh0.x(), qh(1), xh0.y()), qh(2), xh0.z()), qh(3), xh0.w());
                            a_val = mac(mac(mac(mac(a_val, d1, sl), -dm1, xl0_s), d2, sha), -dm2, xh0_s);
                        }
                        {
                            const int off1 = k_base + (2 + grp2) * 64 + l4;
                            const sycl::float4 xl1 = *reinterpret_cast<const sycl::float4*>(am + off1);
                            const sycl::float4 xh1 = *reinterpret_cast<const sycl::float4*>(am + off1 + 32);
                            const float xl1_s = xl1.x() + xl1.y() + xl1.z() + xl1.w();
                            const float xh1_s = xh1.x() + xh1.y() + xh1.z() + xh1.w();
                            const uint32_t b_lo0 = (s2_ >> (sh + 0)) & 0xFFu, b_lo1 = (s2_ >> (sh + 8)) & 0xFFu;
                            const float d1  = d    * static_cast<float>((b_lo0 & 0xFu) | (((s0_ >> (sh + 0)) & 0xC0u) >> 2));
                            const float dm1 = dmin * static_cast<float>((b_lo0 >> 4)   | (((s1_ >> (sh + 0)) & 0xC0u) >> 2));
                            const float d2  = d    * static_cast<float>((b_lo1 & 0xFu) | (((s0_ >> (sh + 8)) & 0xC0u) >> 2));
                            const float dm2 = dmin * static_cast<float>((b_lo1 >> 4)   | (((s1_ >> (sh + 8)) & 0xC0u) >> 2));
                            const uint32_t qv = q32[16 + lane];
                            const uint32_t u1 = 1u << ((2 + grp2) * 2), u2 = 2u << ((2 + grp2) * 2);
                            auto ql = [&](int i) -> float { uint32_t by = (qv >> (i * 8)) & 0xFu; if constexpr (IS_Q5) by += (((hv >> (i * 8)) & u1) ? 16u : 0u); return static_cast<float>(by); };
                            auto qh = [&](int i) -> float { uint32_t by = (qv >> (i * 8 + 4)) & 0xFu; if constexpr (IS_Q5) by += (((hv >> (i * 8)) & u2) ? 16u : 0u); return static_cast<float>(by); };
                            const float sl  = mac(mac(mac(ql(0) * xl1.x(), ql(1), xl1.y()), ql(2), xl1.z()), ql(3), xl1.w());
                            const float sha = mac(mac(mac(qh(0) * xh1.x(), qh(1), xh1.y()), qh(2), xh1.z()), qh(3), xh1.w());
                            a_val = mac(mac(mac(mac(a_val, d1, sl), -dm1, xl1_s), d2, sha), -dm2, xh1_s);
                        }
                    }
                }
                lane_sum = mac(lane_sum, wt, a_val);
            }
            const float sum = sycl::reduce_over_group(sg, lane_sum, sycl::plus<float>());
            if (lane == 0) {
                if (add_to_out) out[idx] += sum;
                else            out[idx]  = sum;
            }
            return;
        }
        float sum = 0.0f;
        for (int k_i = 0; k_i < top_k; ++k_i) {
            const int eid = exp_ids[static_cast<size_t>(m) * top_k + k_i];
            if (eid < exp_lo || eid >= exp_hi) continue;
            const int le = eid - exp_lo;
            const float wt = exp_wts[static_cast<size_t>(m) * top_k + k_i];
            const float* am = act_in + (static_cast<size_t>(m) * top_k + k_i) * FF_exp;
            const uint8_t* wrow = W_down + static_cast<size_t>(le) * exp_bytes + static_cast<size_t>(row) * rb;
            const float val = dot_row_sg<WType>(sg, lane, wrow, am, FF_exp);
            if (lane == 0) sum = mac(sum, wt, val);
        }
        if (lane == 0) {
            if (add_to_out) out[idx] += sum;
            else            out[idx]  = sum;
        }
    }
};

// High-BW ESIMD M=1 MoE Down+Reduce for Q6_K_P (grf_size<128>, 0 B spill, 1.44x faster than SYCL!)
// Coalesced 128B ql + 64B qh + 16B sc bursts + zero subgroup shuffle overhead, deterministic k_i=0..top_k-1 order!
struct MoeDownM1Q6KPEsimdKernel {
    const uint8_t* W_down;
    const float* act_in;
    const int32_t* exp_ids;
    const float* exp_wts;
    float* out;
    size_t exp_bytes;
    int top_k, E, FF_exp, exp_lo, exp_hi;
    bool add_to_out;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<16>};
        const int row = static_cast<int>(it.get_global_id(0));
        if (row >= E) return;

        const int nb = FF_exp / 256;
        const size_t b_exp = static_cast<size_t>(E) * static_cast<size_t>(nb);
        float sum = 0.0f;

        for (int k_i = 0; k_i < top_k; ++k_i) {
            const int eid = exp_ids[k_i];
            if (eid < exp_lo || eid >= exp_hi) continue;
            const int le = eid - exp_lo;
            const float wt = exp_wts[k_i];
            const float* am = act_in + static_cast<size_t>(k_i) * static_cast<size_t>(FF_exp);
            const uint8_t* wexp = W_down + static_cast<size_t>(le) * exp_bytes;

            es::simd<float, 32> acc = 0.0f;
            for (int b = 0; b < nb; ++b) {
                const float* xb = am + b * 256;
                const size_t bid = static_cast<size_t>(row) * static_cast<size_t>(nb) + static_cast<size_t>(b);
                es::simd<uint32_t, 32> qlv = es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t*>(wexp + bid * 128u), al);
                es::simd<uint32_t, 16> qhv = es::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(wexp + b_exp * 128u + bid * 64u), al);
                es::simd<int8_t, 16>   scv = es::block_load<int8_t, 16>(reinterpret_cast<const int8_t*>(wexp + b_exp * 192u + bid * 16u), al);
                const uint16_t du = reinterpret_cast<const uint16_t*>(wexp + b_exp * 208u)[bid];
                const float d = static_cast<float>(sycl::bit_cast<sycl::half>(du));
                const es::simd<float, 16> scf = es::simd<float, 16>(scv) * d;
                auto qlb = qlv.bit_cast_view<uint8_t>();
                auto qhb = qhv.bit_cast_view<uint8_t>();

                #pragma unroll
                for (int h_i = 0; h_i < 2; ++h_i) {
                    const float* xh = xb + h_i * 128;
                    es::simd<uint8_t, 32> l0 = qlb.template select<32, 1>(h_i * 64 +  0);
                    es::simd<uint8_t, 32> l1 = qlb.template select<32, 1>(h_i * 64 + 32);
                    es::simd<uint8_t, 32> h0 = qhb.template select<32, 1>(h_i * 32);
                    const int sb = h_i * 8;
                    es::simd<float, 32> f0 = es::simd<float, 32>(es::simd<int32_t, 32>((l0 & uint8_t(0xFu)) | ((h0 & uint8_t(0x03u)) << uint8_t(4))) - 32);
                    f0.template select<16, 1>( 0) *= float(scf[sb + 0]); f0.template select<16, 1>(16) *= float(scf[sb + 1]);
                    es::simd<float, 32> f1 = es::simd<float, 32>(es::simd<int32_t, 32>((l1 & uint8_t(0xFu)) | (((h0 >> uint8_t(2)) & uint8_t(0x03u)) << uint8_t(4))) - 32);
                    f1.template select<16, 1>( 0) *= float(scf[sb + 2]); f1.template select<16, 1>(16) *= float(scf[sb + 3]);
                    es::simd<float, 32> f2 = es::simd<float, 32>(es::simd<int32_t, 32>((l0 >> uint8_t(4))   | (((h0 >> uint8_t(4)) & uint8_t(0x03u)) << uint8_t(4))) - 32);
                    f2.template select<16, 1>( 0) *= float(scf[sb + 4]); f2.template select<16, 1>(16) *= float(scf[sb + 5]);
                    es::simd<float, 32> f3 = es::simd<float, 32>(es::simd<int32_t, 32>((l1 >> uint8_t(4))   | (((h0 >> uint8_t(6)) & uint8_t(0x03u)) << uint8_t(4))) - 32);
                    f3.template select<16, 1>( 0) *= float(scf[sb + 6]); f3.template select<16, 1>(16) *= float(scf[sb + 7]);
                    acc += f0 * es::block_load<float, 32>(xh +  0, al)
                         + f1 * es::block_load<float, 32>(xh + 32, al)
                         + f2 * es::block_load<float, 32>(xh + 64, al)
                         + f3 * es::block_load<float, 32>(xh + 96, al);
                }
            }
            sum += wt * es::reduce<float>(acc, std::plus<>{});
        }
        if (add_to_out) out[row] += sum;
        else            out[row]  = sum;
    }
};

template <uint32_t WType>
inline void launch_moe_down_reduce_typed(
    sycl::queue& q,
    const uint8_t* W_down,     // [FF_exp, E, n_local_exp]
    const float* act_in,       // [M, top_k, FF_exp]
    const int32_t* exp_ids,    // [M, top_k]
    const float* exp_wts,      // [M, top_k]
    float* out,                // [M, E]
    int M, int top_k, int E, int FF_exp,
    bool add_to_out = false,
    int exp_lo = 0, int exp_hi = 1 << 30
) {
    const size_t rb = ggml_row_bytes(WType, FF_exp);
    const size_t exp_bytes = rb * static_cast<size_t>(E);
    if constexpr (WType == GGML_Q6_K_P) {
        static const bool use_esimd = env_flag("B70_ESIMD_DECODE", true) && env_flag("B70_ESIMD_MOE_DOWN", true);
        // Wave-8B VerifyScope: in verify mode every row runs the M=1 ESIMD kernel serial decode runs.
        if (use_esimd && (M == 1 || ::b70::verify_mode_on()) && (FF_exp % 256 == 0) &&
            ((reinterpret_cast<uintptr_t>(W_down) & 15u) == 0u) &&
            ((reinterpret_cast<uintptr_t>(act_in) & 15u) == 0u)) {
            constexpr int WG = 16;
            const size_t glob = static_cast<size_t>((E + WG - 1) / WG) * WG;
            for (int m = 0; m < M; ++m) {
                const size_t tk = static_cast<size_t>(m) * static_cast<size_t>(top_k);
                prof_emit(q.parallel_for(
                    sycl::nd_range<1>(glob, WG),
                    MoeDownM1Q6KPEsimdKernel{W_down, act_in + tk * static_cast<size_t>(FF_exp), exp_ids + tk, exp_wts + tk,
                                             out + static_cast<size_t>(m) * static_cast<size_t>(E),
                                             exp_bytes, top_k, E, FF_exp, exp_lo, exp_hi, add_to_out}
                ));
            }
            return;
        }
    }
    const int total_rows = M * E;
    constexpr int WG_SG = MoeDownReduceScalarKernel<WType>::WG_SG;
    const int num_wgs = (total_rows + WG_SG - 1) / WG_SG;

    prof_emit(q.parallel_for(
        sycl::nd_range<1>(num_wgs * WG_SG * B70_SG, WG_SG * B70_SG),
        MoeDownReduceScalarKernel<WType>{
            W_down, act_in, exp_ids, exp_wts, out,
            rb, exp_bytes, total_rows, top_k, E, FF_exp, exp_lo, exp_hi, add_to_out
        }
    ));
}

inline void launch_moe_down_reduce_scalar(
    sycl::queue& q, uint32_t wtype,
    const uint8_t* W_down, const float* act_in,
    const int32_t* exp_ids, const float* exp_wts, float* out,
    int M, int top_k, int E, int FF_exp,
    bool add_to_out = false,
    int exp_lo = 0, int exp_hi = 1 << 30
) {
    auto run = [&](auto tag) {
        constexpr uint32_t T = decltype(tag)::value;
        launch_moe_down_reduce_typed<T>(q, W_down, act_in, exp_ids, exp_wts, out, M, top_k, E, FF_exp, add_to_out, exp_lo, exp_hi);
    };
    switch (wtype) {
        case GGML_Q8_0:   run(std::integral_constant<uint32_t, GGML_Q8_0>{});   break;
        case GGML_Q4_0:   run(std::integral_constant<uint32_t, GGML_Q4_0>{});   break;
        case GGML_Q5_0:   run(std::integral_constant<uint32_t, GGML_Q5_0>{});   break;   // Wave-22Y
        case GGML_MXFP4:  run(std::integral_constant<uint32_t, GGML_MXFP4>{});  break;   // Wave-22Y
        case GGML_Q2_K:   run(std::integral_constant<uint32_t, GGML_Q2_K>{});   break;
        case GGML_Q3_K:   run(std::integral_constant<uint32_t, GGML_Q3_K>{});   break;
        case GGML_Q4_K:   run(std::integral_constant<uint32_t, GGML_Q4_K>{});   break;
        case GGML_Q5_K:   run(std::integral_constant<uint32_t, GGML_Q5_K>{});   break;
        case GGML_Q6_K:   run(std::integral_constant<uint32_t, GGML_Q6_K>{});   break;
        case GGML_Q4_K_P: run(std::integral_constant<uint32_t, GGML_Q4_K_P>{}); break;
        case GGML_Q5_K_P: run(std::integral_constant<uint32_t, GGML_Q5_K_P>{}); break;
        case GGML_Q6_K_P: run(std::integral_constant<uint32_t, GGML_Q6_K_P>{}); break;
        case GGML_IQ1_S:
        case GGML_IQ1_M:
        case GGML_IQ2_XXS:
        case GGML_IQ2_XS:
        case GGML_IQ2_S:
        case GGML_IQ3_XXS:
        case GGML_IQ3_S:
            if (!try_launch_iquant_moe_down_reduce(q, iquant_detail::device_lut(q), kernel_plan::iquant_moe_plan(),
                                                   wtype, W_down, act_in, exp_ids, exp_wts, out,
                                                   M, top_k, E, FF_exp, add_to_out, exp_lo, exp_hi)) {
                throw std::runtime_error("launch_moe_down_reduce failed for I-quant type: " + std::to_string(wtype));
            }
            break;
        case GGML_IQ4_NL: run(std::integral_constant<uint32_t, GGML_IQ4_NL>{}); break;
        case GGML_IQ4_XS: run(std::integral_constant<uint32_t, GGML_IQ4_XS>{}); break;
        case GGML_BF16:   run(std::integral_constant<uint32_t, GGML_BF16>{});   break;
        case GGML_F16:    run(std::integral_constant<uint32_t, GGML_F16>{});    break;
        case GGML_F32:    run(std::integral_constant<uint32_t, GGML_F32>{});    break;
        default: throw std::runtime_error("launch_moe_down_reduce unsupported type: " + std::to_string(wtype));
    }
}

// -----------------------------------------------------------------------------
// 5b. Grouped MoE Xe2 XMX DPAS Exact-Split Prefill (ZERO Host Sync, 0 B Spill!)
//     - 1-WG GPU token-to-expert grouping (count -> prefix sum -> tile list -> scatter)
//     - 1-pass gather + exact bf16_split3 into contiguous grouped P[3][Mpad][K]
//     - Unified MoeGroupedXmxGemmKernel<WType, MT> (Q8_0/Q4_K/Q5_K/Q6_K/BF16/F16)
//       with grf_size<256>, uniform active_mt skip, zero K-loop SLM/barriers, HW 2D stores
//     - Fused GeGLU/SwiGLU + bf16_split3 between Gate+Up and Down (zero d_moe_act roundtrip!)
//     - Deterministic zero-atomic weighted reduce in strict ascending k=0..top_k-1 order!
// -----------------------------------------------------------------------------
constexpr int B70_MOE_MAX_EXP = 512;

struct MoeGroupPlan {
    int32_t* d_num_tiles   = nullptr; // [2]: [0]=num_tiles, [1]=active_pairs
    int32_t* d_tile_exp    = nullptr; // [max_tiles]: local expert index (eid - exp_lo)
    int32_t* d_tile_start  = nullptr; // [max_tiles]: start row in [0..active_pairs)
    int32_t* d_tile_len    = nullptr; // [max_tiles]: tile token count in [1..m_tile]
    int32_t* d_sorted_tok  = nullptr; // [total_pairs]: token index m in [0..M)
    int32_t* d_sorted_slot = nullptr; // [total_pairs]: slot index m*top_k+k_i
    int32_t* d_slot_to_pos = nullptr; // [total_pairs]: slot -> pos (-1 if outside [exp_lo, exp_hi))
    int max_tiles   = 0;
    int total_pairs = 0;
    int m_tile      = 16;
};

struct MoeScratchPool {
    struct Entry {
        sycl::device dev;
        sycl::context ctx;
        sycl::queue q;
        int32_t* d_meta = nullptr; // [2 + 3*tile_cap + 3*pair_cap]
        size_t meta_cap = 0;
        float* d_work = nullptr;   // shared grouped output buffer for Gate+Up / Down
        size_t work_cap = 0;
    };
    std::mutex mu;
    std::vector<Entry> entries;

    ~MoeScratchPool() {
        for (auto& e : entries) {
            try { e.q.wait(); } catch (...) {}
            if (e.d_meta) { try { sycl::free(e.d_meta, e.ctx); } catch (...) {} }
            if (e.d_work) { try { sycl::free(e.d_work, e.ctx); } catch (...) {} }
        }
    }

    void acquire(sycl::queue& q, int max_tiles, int total_pairs, size_t need_work_floats,
                 MoeGroupPlan& plan, float*& out_work) {
        std::lock_guard<std::mutex> lk(mu);
        sycl::device dev = q.get_device();
        sycl::context ctx = q.get_context();
        Entry* found = nullptr;
        for (auto& e : entries) {
            if (e.dev == dev) { found = &e; break; }
        }
        if (!found) {
            entries.push_back(Entry{dev, ctx, q, nullptr, 0, nullptr, 0});
            found = &entries.back();
        } else if (found->ctx != ctx) {
            try { found->q.wait(); } catch (...) {}
            if (found->d_meta) sycl::free(found->d_meta, found->ctx);
            if (found->d_work) sycl::free(found->d_work, found->ctx);
            found->ctx = ctx;
            found->q = q;
            found->d_meta = nullptr; found->meta_cap = 0;
            found->d_work = nullptr; found->work_cap = 0;
        }
        const size_t t_stride = (static_cast<size_t>(max_tiles) + 15u) & ~size_t(15u);
        const size_t p_stride = (static_cast<size_t>(total_pairs) + 15u) & ~size_t(15u);
        const size_t need_meta = 16u + 3u * t_stride + 3u * p_stride;
        if (need_meta > found->meta_cap) {
            if (found->d_meta) { q.wait(); sycl::free(found->d_meta, ctx); found->d_meta = nullptr; found->meta_cap = 0; }
            found->d_meta = sycl::malloc_device<int32_t>(need_meta, dev, ctx);
            if (!found->d_meta) throw std::runtime_error("MoeScratchPool: failed to allocate meta scratch");
            found->meta_cap = need_meta;
        }
        if (need_work_floats > found->work_cap) {
            if (found->d_work) { q.wait(); sycl::free(found->d_work, ctx); found->d_work = nullptr; found->work_cap = 0; }
            found->d_work = sycl::malloc_device<float>(need_work_floats, dev, ctx);
            if (!found->d_work) throw std::runtime_error("MoeScratchPool: failed to allocate work scratch");
            found->work_cap = need_work_floats;
        }
        int32_t* base = found->d_meta;
        plan.d_num_tiles   = base;
        plan.d_tile_exp    = base + 16u;
        plan.d_tile_start  = plan.d_tile_exp    + t_stride;
        plan.d_tile_len    = plan.d_tile_start  + t_stride;
        plan.d_sorted_tok  = plan.d_tile_len    + t_stride;
        plan.d_sorted_slot = plan.d_sorted_tok  + p_stride;
        plan.d_slot_to_pos = plan.d_sorted_slot + p_stride;
        plan.max_tiles     = max_tiles;
        plan.total_pairs   = total_pairs;
        out_work = found->d_work;
    }
};

inline MoeScratchPool& moe_scratch_pool() {
    static MoeScratchPool pool;
    return pool;
}

inline constexpr bool moe_iquant_xmx_type_supported(uint32_t wtype) {
    return wtype == GGML_IQ1_S || wtype == GGML_IQ1_M || wtype == GGML_IQ2_XXS || wtype == GGML_IQ2_XS ||
           wtype == GGML_IQ2_S || wtype == GGML_IQ3_XXS || wtype == GGML_IQ3_S;
}

inline bool moe_xmx_type_supported(uint32_t wtype, int K, int N) {
    if (K <= 0 || N < 16) return false;
    if (K % 32 == 0) {
        if (wtype == GGML_Q8_0 || wtype == GGML_BF16 || wtype == GGML_F16) return true;
    }
    if (K % 256 == 0) {
        if (wtype == GGML_Q4_K || wtype == GGML_Q5_K || wtype == GGML_Q6_K ||
            wtype == GGML_Q4_K_P || wtype == GGML_Q5_K_P || wtype == GGML_Q6_K_P ||
            moe_iquant_xmx_type_supported(wtype)) return true;
    }
    return false;
}

inline bool moe_xmx_exp_span_ok(int exp_lo, int exp_hi, int n_exp_total = 0) {
    if (exp_lo < 0 || exp_hi <= exp_lo) return false;
    // Default sentinel (exp_hi >= 1<<29) lets launch_moe_group_plan auto-detect active experts up to B70_MOE_MAX_EXP;
    // reject any explicit span OR known n_exp_total exceeding B70_MOE_MAX_EXP so no valid expert ID is dropped.
    if (exp_hi < (1 << 29)) {
        if ((static_cast<int64_t>(exp_hi) - static_cast<int64_t>(exp_lo)) > B70_MOE_MAX_EXP) return false;
    } else if (n_exp_total > 0) {
        if (n_exp_total <= exp_lo || (static_cast<int64_t>(n_exp_total) - static_cast<int64_t>(exp_lo)) > B70_MOE_MAX_EXP)
            return false;
    }
    return true;
}

// Widest grouped XMX m_tile any dispatch selects (XeBit4 MT 8 = 64 rows; I-quant fast MT 6 = 48 rows).
inline constexpr int kMoeXmxMaxMTile = 64;

// Validate every integer launch dimension before computing total_pairs, Mpad,
// grouped-work elements/bytes, or the two-plane activation scratch size.
// Wave-8Y: checks the selected tile (up to 64 rows) in 64-bit before total_pairs + m_tile is narrowed to int.
inline void moe_check_mpad_fits(int M, int top_k, int m_tile) {
    const int64_t mpad = static_cast<int64_t>(M) * static_cast<int64_t>(top_k) + static_cast<int64_t>(m_tile);
    if (M <= 0 || top_k <= 0 || m_tile <= 0 || m_tile > kMoeXmxMaxMTile ||
        mpad > static_cast<int64_t>(std::numeric_limits<int>::max()))
        throw std::invalid_argument("moe xmx: M * top_k + m_tile overflows int");
}

inline bool moe_xmx_launch_dims_ok(int M, int top_k, size_t max_k, size_t max_rows,
                                   int exp_lo, int exp_hi, int n_exp_total = 0) {
    constexpr int64_t IMAX = std::numeric_limits<int>::max();
    constexpr size_t SMAX = std::numeric_limits<size_t>::max();
    if (M <= 0 || top_k <= 0 || exp_lo < 0 || max_k == 0 || max_rows == 0 ||
        max_k > static_cast<size_t>(IMAX) || max_rows > static_cast<size_t>(IMAX) ||
        !moe_xmx_exp_span_ok(exp_lo, exp_hi, n_exp_total)) return false;
    // Wave-8Y: the I-quant fast tiles are 48 rows (kIquantXmxFastMt * 8), so reserve the widest selectable tile
    // before any launcher narrows total_pairs + m_tile to int.
    constexpr int64_t kMaxMTile = kMoeXmxMaxMTile;
    const int64_t pairs64 = static_cast<int64_t>(M) * static_cast<int64_t>(top_k);
    if (pairs64 <= 0 || pairs64 > IMAX - kMaxMTile) return false;
    const size_t pairs = static_cast<size_t>(pairs64);
    const size_t Mpad = pairs + static_cast<size_t>(kMaxMTile); // m_tile <= kMoeXmxMaxMTile for every grouped XMX dispatch
    if (Mpad > static_cast<size_t>(IMAX) ||
        max_k > SMAX / (2u * Mpad * sizeof(float)) ||
        max_rows > (SMAX - 16u * sizeof(float)) / (2u * pairs * sizeof(float))) return false;
    return true;
}

inline int moe_choose_mt(int M, int top_k, int exp_lo, int exp_hi, int n_exp_total = 0) {
    static const int forced_mt = env_int("B70_MOE_MT", 0);
    if (forced_mt == 1 || forced_mt == 2 || forced_mt == 4) return forced_mt;
    const int n_exp_local = (exp_hi > exp_lo && (exp_hi - exp_lo) <= B70_MOE_MAX_EXP) ? (exp_hi - exp_lo) : 128;
    // Under Expert Parallelism (n_exp_total > n_exp_local), only ~(n_exp_local/n_exp_total) of M*top_k
    // pairs land on this rank, so true tokens/expert is (M*top_k)/n_exp_total — NOT (M*top_k)/n_exp_local!
    // Keep avg in [4..31] (e.g. M=128..512 on 256x8 MoE, including FF_local=256 TP=2/4!) on MT=2 (m_tile=16):
    //   - Eliminates 1.7x-2.6x Poisson/skew weight re-reads vs MT=1 (m_tile=8) on TP=4 M=256!
    //   - Keeps M=512 (avg=16) on fused grf_size<128> MoeGroupedXmxGateUpActKernel instead of unfused MT=4 GRF256!
    const int n_exp_est = (n_exp_total > 0) ? n_exp_total : n_exp_local;
    const int avg = (M * top_k) / (n_exp_est > 0 ? n_exp_est : 1);
    if (n_exp_total > n_exp_local && n_exp_local <= 128) {
        if (avg >= 4) return 2; // TP=4 EP=2 P256/P512/P1024: fused MT=2 NSG=4 (grf_size<128>, 2x HW occupancy!)
        return 1;
    }
    if (avg >= 32) return 4; // M_TILE = 32 (SLM-staged fused Gate+Up+Act with uniform active_mt skip!)
    if (avg >= 4)  return 2; // M_TILE = 16 (fused grf_size<128> Gate+Up+Act + Q6_K/Q6_K_P GRF128 Down!)
    return 1;                // M_TILE = 8
}

inline int moe_max_tiles_bound(int total_pairs, int m_tile, int exp_lo, int exp_hi) {
    if (total_pairs <= 0 || m_tile <= 0 || exp_hi <= exp_lo) return 1;
    const int64_t exp_span = static_cast<int64_t>(exp_hi) - static_cast<int64_t>(exp_lo);
    const int n_exp_bound = (exp_span <= B70_MOE_MAX_EXP)
        ? static_cast<int>(exp_span)
        : std::min(total_pairs, B70_MOE_MAX_EXP);
    // For A nonempty experts, sum(ceil(n_i/m)) =
    // A + sum(floor((n_i - 1)/m)) <= A + floor((P-A)/m). This is tightest at
    // maximal A=min(P,n_exp_bound), without assuming unique expert IDs/token.
    const int active_exp_bound = std::min(total_pairs, n_exp_bound);
    return std::max(1, active_exp_bound + (total_pairs - active_exp_bound) / m_tile);
}

// 1-WG GPU Token-to-Expert Grouping Kernel (ZERO host-device sync, 0 B spill!)
inline void launch_moe_group_plan(
    sycl::queue& q,
    const int32_t* exp_ids,
    int M, int top_k,
    int exp_lo, int exp_hi,
    int m_tile,
    const MoeGroupPlan& plan
) {
    constexpr int WG = 256;
    constexpr int MAX_E = B70_MOE_MAX_EXP;
    const int total_pairs = M * top_k;
    const int known_ne = (exp_hi > exp_lo && (exp_hi - exp_lo) <= MAX_E) ? (exp_hi - exp_lo) : 0;

    int32_t* d_num_tiles   = plan.d_num_tiles;
    int32_t* d_tile_exp    = plan.d_tile_exp;
    int32_t* d_tile_start  = plan.d_tile_start;
    int32_t* d_tile_len    = plan.d_tile_len;
    int32_t* d_sorted_tok  = plan.d_sorted_tok;
    int32_t* d_sorted_slot = plan.d_sorted_slot;
    int32_t* d_slot_to_pos = plan.d_slot_to_pos;

    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int32_t, 1> counts(MAX_E, h);
        sycl::local_accessor<int32_t, 1> offsets(MAX_E, h);
        sycl::local_accessor<int32_t, 1> tile_offs(MAX_E, h);
        sycl::local_accessor<int32_t, 1> cursor(MAX_E, h);

        h.parallel_for(
            sycl::nd_range<1>(WG, WG),
            [=](sycl::nd_item<1> it) {
                const int tid = static_cast<int>(it.get_local_id(0));
                int n_e = known_ne;
                if (n_e == 0) {
                    int my_max = -1;
                    for (int s = tid; s < total_pairs; s += WG) {
                        int eid = exp_ids[s];
                        if (eid >= exp_lo && eid < exp_hi) {
                            int le = eid - exp_lo;
                            if (le > my_max) my_max = le;
                        }
                    }
                    counts[tid] = my_max;
                    it.barrier(sycl::access::fence_space::local_space);
                    for (int st = WG / 2; st > 0; st >>= 1) {
                        if (tid < st) {
                            int v = counts[tid + st];
                            if (v > counts[tid]) counts[tid] = v;
                        }
                        it.barrier(sycl::access::fence_space::local_space);
                    }
                    n_e = counts[0] + 1;
                    if (n_e < 0) n_e = 0;
                    if (n_e > MAX_E) n_e = MAX_E;
                    it.barrier(sycl::access::fence_space::local_space);
                }

                // 1. Zero expert counts
                for (int e = tid; e < n_e; e += WG) counts[e] = 0;
                it.barrier(sycl::access::fence_space::local_space);

                // 2. Parallel SLM atomic histogram over exp_ids[0..total_pairs)
                for (int s = tid; s < total_pairs; s += WG) {
                    int eid = exp_ids[s];
                    if (eid >= exp_lo && eid < exp_hi) {
                        int le = eid - exp_lo;
                        if (le >= 0 && le < n_e) {
                            sycl::atomic_ref<int32_t, sycl::memory_order::relaxed,
                                             sycl::memory_scope::work_group,
                                             sycl::access::address_space::local_space>(counts[le]).fetch_add(1);
                        }
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);

                // 3. Exact exclusive prefix sum of offsets & tile_offs (n_e <= 512 in SLM, <1 us)
                if (tid == 0) {
                    int pos_acc = 0;
                    int tile_acc = 0;
                    for (int e = 0; e < n_e; ++e) {
                        int c = counts[e];
                        offsets[e] = pos_acc;
                        cursor[e]  = pos_acc;
                        tile_offs[e] = tile_acc;
                        pos_acc += c;
                        if (c > 0) tile_acc += (c + m_tile - 1) / m_tile;
                    }
                    d_num_tiles[0] = tile_acc;
                    d_num_tiles[1] = pos_acc;
                }
                it.barrier(sycl::access::fence_space::local_space);

                // 4. Parallel tile list emission
                for (int e = tid; e < n_e; e += WG) {
                    int c = counts[e];
                    if (c > 0) {
                        int base_p = offsets[e];
                        int base_t = tile_offs[e];
                        int nt = (c + m_tile - 1) / m_tile;
                        for (int t = 0; t < nt; ++t) {
                            int st = base_p + t * m_tile;
                            int ln = c - t * m_tile;
                            if (ln > m_tile) ln = m_tile;
                            d_tile_exp[base_t + t]   = e;
                            d_tile_start[base_t + t] = st;
                            d_tile_len[base_t + t]   = ln;
                        }
                    }
                }

                // 5. Parallel scatter into expert-grouped order + inverse slot_to_pos map
                for (int s = tid; s < total_pairs; s += WG) {
                    int eid = exp_ids[s];
                    if (eid >= exp_lo && eid < exp_hi) {
                        int le = eid - exp_lo;
                        if (le >= 0 && le < n_e) {
                            int pos = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed,
                                                       sycl::memory_scope::work_group,
                                                       sycl::access::address_space::local_space>(cursor[le]).fetch_add(1);
                            d_sorted_tok[pos]  = s / top_k;
                            d_sorted_slot[pos] = s;
                            d_slot_to_pos[s]   = pos;
                            continue;
                        }
                    }
                    d_slot_to_pos[s] = -1;
                }
            }
        );
    }));
}

// 1-pass Gather + FP16 (PARTS=1) or 2-part BF16 (PARTS=2) Split + optional SX_T[K/32][Mpad]
template <int PARTS = 1>
inline void launch_xmx_split_x_gathered(
    sycl::queue& q,
    const float* X,
    const int32_t* d_row_idx,    // [active_pairs] -> source row index into X
    const int32_t* d_num_tiles,  // [1] = active_pairs
    sycl::ext::oneapi::bfloat16* P,
    float* SX_T,
    int Mpad, int K
) {
    const size_t n_blk32 = static_cast<size_t>(K / 32);
    const size_t plane = static_cast<size_t>(Mpad) * static_cast<size_t>(K);
    const size_t total_sg = static_cast<size_t>(Mpad) * n_blk32;
    constexpr size_t WG_SG = 16;
    const size_t num_wgs = (total_sg + WG_SG - 1) / WG_SG;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(num_wgs * WG_SG * B70_SG, WG_SG * B70_SG),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(B70_SG)]] {
            auto sg = it.get_sub_group();
            size_t sg_id = it.get_group(0) * WG_SG + static_cast<size_t>(sg.get_group_linear_id());
            if (sg_id >= total_sg) return;
            int lane = static_cast<int>(sg.get_local_linear_id());
            size_t pos  = sg_id / n_blk32;
            size_t b    = sg_id % n_blk32;
            size_t k0   = b * 32;
            size_t active_pairs = static_cast<size_t>(d_num_tiles[1]);
            if (pos >= active_pairs + 32) return;
            float v0 = 0.0f, v1 = 0.0f;
            if (pos < active_pairs) {
                int src_row = d_row_idx[pos];
                const float* xm = X + static_cast<size_t>(src_row) * static_cast<size_t>(K) + k0;
                v0 = xm[lane];
                v1 = xm[16 + lane];
            }
            size_t off = pos * static_cast<size_t>(K) + k0 + static_cast<size_t>(lane);
            if constexpr (PARTS == 1) {
                sycl::half* Ph = reinterpret_cast<sycl::half*>(P);
                Ph[off]      = static_cast<sycl::half>(sycl::clamp(v0, -65504.0f, 65504.0f));
                Ph[off + 16] = static_cast<sycl::half>(sycl::clamp(v1, -65504.0f, 65504.0f));
            } else {
                uint16_t a0, a1, b0, b1;
                bf16_split2(v0, a0, a1);
                bf16_split2(v1, b0, b1);
                using bf = sycl::ext::oneapi::bfloat16;
                P[0 * plane + off]      = sycl::bit_cast<bf>(a0);
                P[1 * plane + off]      = sycl::bit_cast<bf>(a1);
                P[0 * plane + off + 16] = sycl::bit_cast<bf>(b0);
                P[1 * plane + off + 16] = sycl::bit_cast<bf>(b1);
            }
            if (SX_T) {
                float sx = sycl::reduce_over_group(sg, v0 + v1, sycl::plus<float>());
                if (lane == 0) SX_T[static_cast<size_t>(b) * Mpad + pos] = sx;
            }
        }
    ));
}

// Unified Grouped MoE Xe2 XMX DPAS Kernel (1-part native FP16 for quants, 2-part BF16 for BF16/F16; 0 B spill!)
// Computes Y_grp[m0..m0+len-1, 0..N-1] = P[m0..m0+len-1, 0..K-1] @ W[le]^T for every active tile!
template <uint32_t WType, int MT, int NSG_ = 8>
struct MoeGroupedXmxGemmKernel {
    static constexpr int SG = 16;
    static constexpr int NSG = NSG_;       // 8 SGs (128 cols/WG) default; 4/2 SGs for small N<=256 (TP=2/4 MoE!)
    static constexpr int M_TILE = MT * 8;  // 8, 16, or 32 tokens per tile
    static constexpr bool HAS_DMIN  = (WType == GGML_Q4_K || WType == GGML_Q5_K || WType == GGML_Q4_K_P || WType == GGML_Q5_K_P);
    static constexpr bool USE_FP16  = xmx_wtype_uses_fp16(WType);
    static constexpr int A_PARTS    = USE_FP16 ? 1 : 2;

    const uint8_t* W;
    const sycl::ext::oneapi::bfloat16* P;
    const float* SX_T;
    float* Y;
    const int32_t* d_num_tiles;
    const int32_t* d_tile_exp;
    const int32_t* d_tile_start;
    const int32_t* d_tile_len;
    size_t row_bytes;
    size_t exp_bytes;
    size_t plane;
    int N, K, Mpad;
    sycl::local_accessor<float, 1> c_slm;     // NSG * 128 f32 (4 KB/WG, partial-tile epilogue)
    const iquant_detail::DeviceLut* lut;      // IQ3_S only; null for every existing XMX type

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        if constexpr (MT == 1 || WType == GGML_IQ3_S ||
                      (MT == 2 && (WType == GGML_Q6_K || WType == GGML_Q6_K_P ||
                                              WType == GGML_Q5_K || WType == GGML_Q5_K_P ||
                                              WType == GGML_Q4_K || WType == GGML_Q4_K_P))) {
            return sycl::ext::oneapi::experimental::properties{
                sycl::ext::intel::experimental::grf_size<128>,
                sycl::ext::oneapi::experimental::sub_group_size<16>
            };
        } else {
            return sycl::ext::oneapi::experimental::properties{
                sycl::ext::intel::experimental::grf_size<256>,
                sycl::ext::oneapi::experimental::sub_group_size<16>
            };
        }
    }

    static inline uint16_t int_to_bf16(int v) {
        return static_cast<uint16_t>(sycl::bit_cast<uint32_t>(static_cast<float>(v)) >> 16);
    }

    template <int I, int Lim, typename Fn>
    static inline void for_const(Fn&& fn) {
        if constexpr (I < Lim) {
            fn(std::integral_constant<int, I>{});
            for_const<I + 1, Lim>(fn);
        }
    }

    static inline sycl::uint4 load16_a2(const uint8_t* ptr) {
        uintptr_t a = reinterpret_cast<uintptr_t>(ptr);
        const uint32_t* p4 = reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3));
        if ((a & 2u) == 0u) {
            return sycl::uint4(p4[0], p4[1], p4[2], p4[3]);
        } else {
            uint32_t w0 = p4[0], w1 = p4[1], w2 = p4[2], w3 = p4[3], w4 = p4[4];
            return sycl::uint4((w0 >> 16) | (w1 << 16), (w1 >> 16) | (w2 << 16),
                               (w2 >> 16) | (w3 << 16), (w3 >> 16) | (w4 << 16));
        }
    }

    void operator()(sycl::nd_item<2> it) const {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        using bf = sycl::ext::oneapi::bfloat16;
        using ElemT = std::conditional_t<USE_FP16, sycl::half, bf>;
        using MatA = jm::joint_matrix<sycl::sub_group, ElemT, jm::use::a, 8, 16, jm::layout::row_major>;
        using MatB = jm::joint_matrix<sycl::sub_group, ElemT, jm::use::b, 16, 16, jm::layout::ext_intel_packed>;
        using MatC = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;

        const int tile_id = static_cast<int>(it.get_group(0));
        if (tile_id >= d_num_tiles[0]) return;

        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int n0    = (static_cast<int>(it.get_group(1)) * NSG + sg_id) * 16;
        if (n0 >= N) return;

        const int le        = d_tile_exp[tile_id];
        const int m0        = d_tile_start[tile_id];
        const int len       = d_tile_len[tile_id];
        const int active_mt = (len + 7) >> 3; // uniform across WG: 1..MT

        const bool col_valid = (n0 + lane < N);
        const int row_n = col_valid ? (n0 + lane) : (N - 1);
        const uint8_t* W_exp = W + static_cast<size_t>(le) * exp_bytes;
        const uint8_t* wrow  = W_exp + static_cast<size_t>(row_n) * row_bytes;
        auto gp = [](const ElemT* p) {
            return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p);
        };
        const ElemT* Pm = reinterpret_cast<const ElemT*>(P) + static_cast<size_t>(m0) * K;
        auto int_to_elem = [](int v) -> ElemT {
            if constexpr (USE_FP16) return static_cast<sycl::half>(v);
            else                    return sycl::bit_cast<bf>(int_to_bf16(v));
        };

        MatC tot0, tot1, tot2, tot3;
        auto get_tot = [&](auto idx) -> MatC& {
            constexpr int I = decltype(idx)::value;
            if constexpr (I == 0) return tot0;
            else if constexpr (I == 1) return tot1;
            else if constexpr (I == 2) return tot2;
            else return tot3;
        };
        for_const<0, MT>([&](auto mt_c) { jm::joint_matrix_fill(sg, get_tot(mt_c), 0.0f); });

        MatB mb;
        jm::joint_matrix_fill(sg, mb, sycl::bit_cast<ElemT>(uint16_t(0)));

        auto dpas_step = [&](int k_off, auto& get_c, const MatC& cz, bool is_first) {
            MatA a0, a1, a2, a3;
            auto get_a = [&](auto idx) -> MatA& {
                constexpr int I = decltype(idx)::value;
                if constexpr (I == 0) return a0;
                else if constexpr (I == 1) return a1;
                else if constexpr (I == 2) return a2;
                else return a3;
            };
            // Part 0
            for_const<0, MT>([&](auto m_c) {
                constexpr int I = decltype(m_c)::value;
                if (I < active_mt)
                    jm::joint_matrix_load(sg, get_a(m_c), gp(Pm + static_cast<size_t>(I * 8) * K + k_off), K);
            });
            for_const<0, MT>([&](auto m_c) {
                constexpr int I = decltype(m_c)::value;
                if (I < active_mt) {
                    MatC& cm = get_c(m_c);
                    if (is_first) jm::joint_matrix_mad(sg, cm, get_a(m_c), mb, cz);
                    else          jm::joint_matrix_mad(sg, cm, get_a(m_c), mb, cm);
                }
            });
            // Part 1 (BF16/F16 only; quantized types use native 1-part FP16 A_PARTS==1!)
            if constexpr (A_PARTS >= 2) {
                for_const<0, MT>([&](auto m_c) {
                    constexpr int I = decltype(m_c)::value;
                    if (I < active_mt)
                        jm::joint_matrix_load(sg, get_a(m_c), gp(Pm + plane + static_cast<size_t>(I * 8) * K + k_off), K);
                });
                for_const<0, MT>([&](auto m_c) {
                    constexpr int I = decltype(m_c)::value;
                    if (I < active_mt) {
                        MatC& cm = get_c(m_c);
                        jm::joint_matrix_mad(sg, cm, get_a(m_c), mb, cm);
                    }
                });
            }
        };

        if constexpr (WType == GGML_Q8_0) {
            MatC c0, c1, c2, c3, cz;
            jm::joint_matrix_fill(sg, cz, 0.0f);
            auto get_c = [&](auto idx) -> MatC& {
                constexpr int I = decltype(idx)::value;
                if constexpr (I == 0) return c0; else if constexpr (I == 1) return c1;
                else if constexpr (I == 2) return c2; else return c3;
            };
            const int n_blocks = K / 32;
            const bool fast_pair = ((row_bytes & 3u) == 0u) && ((exp_bytes & 3u) == 0u)
                                && ((n_blocks & 1) == 0) && ((reinterpret_cast<uintptr_t>(W) & 3u) == 0u);
            if (fast_pair) {
                for (int b = 0; b < n_blocks; b += 2) {
                    const uint32_t* p = reinterpret_cast<const uint32_t*>(wrow + static_cast<size_t>(b / 2) * 68);
                    const uint32_t w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3], w4 = p[4];
                    const uint32_t w5 = p[5], w6 = p[6], w7 = p[7], w8 = p[8];
                    const float d0 = f16_bits_to_f32(static_cast<uint16_t>(w0 & 0xFFFFu));
                    const uint32_t u0[4] = {(w0 >> 16) | (w1 << 16), (w1 >> 16) | (w2 << 16),
                                            (w2 >> 16) | (w3 << 16), (w3 >> 16) | (w4 << 16)};
                    const uint32_t u1[4] = {(w4 >> 16) | (w5 << 16), (w5 >> 16) | (w6 << 16),
                                            (w6 >> 16) | (w7 << 16), (w7 >> 16) | (w8 << 16)};
                    ElemT bv[16];
                    #pragma unroll
                    for (int e = 0; e < 16; ++e)
                        bv[e] = int_to_elem(static_cast<int>(static_cast<int8_t>((u0[e >> 2] >> ((e & 3) * 8)) & 0xFFu)));
                    int ei = 0;
                    jm::joint_matrix_apply(sg, mb, [&](ElemT& x) { x = bv[ei++]; });
                    dpas_step(b * 32 + 0, get_c, cz, true);

                    #pragma unroll
                    for (int e = 0; e < 16; ++e)
                        bv[e] = int_to_elem(static_cast<int>(static_cast<int8_t>((u1[e >> 2] >> ((e & 3) * 8)) & 0xFFu)));
                    ei = 0;
                    jm::joint_matrix_apply(sg, mb, [&](ElemT& x) { x = bv[ei++]; });
                    dpas_step(b * 32 + 16, get_c, cz, false);

                    for_const<0, MT>([&](auto m_c) {
                        constexpr int I = decltype(m_c)::value;
                        if (I < active_mt)
                            jm::joint_matrix_apply(sg, get_tot(m_c), get_c(m_c), [=](float& x, float& y) { x = __builtin_fmaf(d0, y, x); });
                    });

                    const float d1 = f16_bits_to_f32(static_cast<uint16_t>(w8 >> 16));
                    const uint32_t v0[4] = {p[9],  p[10], p[11], p[12]};
                    const uint32_t v1[4] = {p[13], p[14], p[15], p[16]};
                    #pragma unroll
                    for (int e = 0; e < 16; ++e)
                        bv[e] = int_to_elem(static_cast<int>(static_cast<int8_t>((v0[e >> 2] >> ((e & 3) * 8)) & 0xFFu)));
                    ei = 0;
                    jm::joint_matrix_apply(sg, mb, [&](ElemT& x) { x = bv[ei++]; });
                    dpas_step((b + 1) * 32 + 0, get_c, cz, true);

                    #pragma unroll
                    for (int e = 0; e < 16; ++e)
                        bv[e] = int_to_elem(static_cast<int>(static_cast<int8_t>((v1[e >> 2] >> ((e & 3) * 8)) & 0xFFu)));
                    ei = 0;
                    jm::joint_matrix_apply(sg, mb, [&](ElemT& x) { x = bv[ei++]; });
                    dpas_step((b + 1) * 32 + 16, get_c, cz, false);

                    for_const<0, MT>([&](auto m_c) {
                        constexpr int I = decltype(m_c)::value;
                        if (I < active_mt)
                            jm::joint_matrix_apply(sg, get_tot(m_c), get_c(m_c), [=](float& x, float& y) { x = __builtin_fmaf(d1, y, x); });
                    });
                }
            } else {
                for (int b = 0; b < n_blocks; ++b) {
                    const uint8_t* blk = wrow + static_cast<size_t>(b) * 34;
                    const float d_lane = f16_bits_to_f32(rd_u16(blk));
                    #pragma unroll
                    for (int step = 0; step < 2; ++step) {
                        const uint16_t* q16 = reinterpret_cast<const uint16_t*>(blk + 2 + step * 16);
                        ElemT bv[16];
                        #pragma unroll
                        for (int p = 0; p < 8; ++p) {
                            uint16_t pair = q16[p];
                            bv[2 * p + 0] = int_to_elem(static_cast<int>(static_cast<int8_t>(pair & 0xFFu)));
                            bv[2 * p + 1] = int_to_elem(static_cast<int>(static_cast<int8_t>(pair >> 8)));
                        }
                        int ei = 0;
                        jm::joint_matrix_apply(sg, mb, [&](ElemT& x) { x = bv[ei++]; });
                        dpas_step(b * 32 + step * 16, get_c, cz, step == 0);
                    }
                    for_const<0, MT>([&](auto m_c) {
                        constexpr int I = decltype(m_c)::value;
                        if (I < active_mt)
                            jm::joint_matrix_apply(sg, get_tot(m_c), get_c(m_c), [=](float& x, float& y) { x = __builtin_fmaf(d_lane, y, x); });
                    });
                }
            }
        } else if constexpr (WType == GGML_Q4_K || WType == GGML_Q5_K || WType == GGML_Q4_K_P || WType == GGML_Q5_K_P) {
            MatC c0, c1, c2, c3, cz;
            jm::joint_matrix_fill(sg, cz, 0.0f);
            auto get_c = [&](auto idx) -> MatC& {
                constexpr int I = decltype(idx)::value;
                if constexpr (I == 0) return c0; else if constexpr (I == 1) return c1;
                else if constexpr (I == 2) return c2; else return c3;
            };
            constexpr bool IS_PLANAR = (WType == GGML_Q4_K_P || WType == GGML_Q5_K_P);
            constexpr bool IS_Q5     = (WType == GGML_Q5_K   || WType == GGML_Q5_K_P);
            constexpr size_t BLK_BYTES = IS_Q5 ? 176 : 144;
            constexpr size_t QOFF      = IS_Q5 ? 48  : 16;
            const int n_blocks = K / 256;
            const size_t b_exp = static_cast<size_t>(N) * static_cast<size_t>(n_blocks);
            const size_t row_b0 = static_cast<size_t>(row_n) * static_cast<size_t>(n_blocks);
            const uint8_t* qs_plane = W_exp;
            const uint8_t* qh_plane = W_exp + b_exp * 128u;
            const sycl::uint4* hdr_plane = reinterpret_cast<const sycl::uint4*>(W_exp + b_exp * (IS_Q5 ? 160u : 128u));

            for (int b = 0; b < n_blocks; ++b) {
                const uint8_t* blk = wrow + static_cast<size_t>(b) * BLK_BYTES;
                const size_t bid = row_b0 + static_cast<size_t>(b);
                sycl::uint4 hv = IS_PLANAR ? hdr_plane[bid] : *reinterpret_cast<const sycl::uint4*>(blk);
                const float d    = f16_bits_to_f32(static_cast<uint16_t>(hv.x() & 0xFFFFu));
                const float dmin = f16_bits_to_f32(static_cast<uint16_t>(hv.x() >> 16));
                const uint32_t s0 = hv.y(), s1 = hv.z(), s2 = hv.w();

                sycl::uint4 qha, qhb;
                if constexpr (IS_Q5) {
                    const sycl::uint4* qhp = IS_PLANAR
                        ? reinterpret_cast<const sycl::uint4*>(qh_plane + bid * 32u)
                        : reinterpret_cast<const sycl::uint4*>(blk + 16);
                    qha = qhp[0]; qhb = qhp[1];
                }

                for (int grp = 0; grp < 4; ++grp) {
                    uint32_t sc0, mn0, sc1, mn1;
                    if (grp < 2) {
                        int sh = grp * 16;
                        sc0 = (s0 >> (sh + 0)) & 63u; mn0 = (s1 >> (sh + 0)) & 63u;
                        sc1 = (s0 >> (sh + 8)) & 63u; mn1 = (s1 >> (sh + 8)) & 63u;
                    } else {
                        int sh = (grp - 2) * 16;
                        uint32_t b0s = (s2 >> (sh + 0)) & 0xFFu, b1s = (s2 >> (sh + 8)) & 0xFFu;
                        sc0 = (b0s & 0xFu) | (((s0 >> (sh + 0)) & 0xC0u) >> 2);
                        mn0 = (b0s >> 4)   | (((s1 >> (sh + 0)) & 0xC0u) >> 2);
                        sc1 = (b1s & 0xFu) | (((s0 >> (sh + 8)) & 0xC0u) >> 2);
                        mn1 = (b1s >> 4)   | (((s1 >> (sh + 8)) & 0xC0u) >> 2);
                    }
                    const float d1 = d * static_cast<float>(sc0), dm1 = dmin * static_cast<float>(mn0);
                    const float d2 = d * static_cast<float>(sc1), dm2 = dmin * static_cast<float>(mn1);
                    const sycl::uint4* qp = IS_PLANAR
                        ? reinterpret_cast<const sycl::uint4*>(qs_plane + bid * 128u + grp * 32)
                        : reinterpret_cast<const sycl::uint4*>(blk + QOFF + grp * 32);
                    const sycl::uint4 qa = qp[0], qb = qp[1];

                    for (int sub = 0; sub < 2; ++sub) {
                        const int sh = sub * 4;
                        const int sb = grp * 2 + sub;
                        const int blk32 = b * 8 + sb;
                        const float d_sub  = (sub == 0) ? d1  : d2;
                        const float dm_sub = (sub == 0) ? dm1 : dm2;

                        #pragma unroll
                        for (int step = 0; step < 2; ++step) {
                            const sycl::uint4 qv = (step == 0) ? qa : qb;
                            const sycl::uint4 hqv = IS_Q5 ? ((step == 0) ? qha : qhb) : sycl::uint4(0u);
                            int ei = 0;
                            jm::joint_matrix_apply(sg, mb, [&](ElemT& x) {
                                const int e = ei++;
                                const uint32_t uw = (e < 4) ? qv.x() : ((e < 8) ? qv.y() : ((e < 12) ? qv.z() : qv.w()));
                                uint32_t q = (uw >> ((e & 3) * 8 + sh)) & 0xFu;
                                if constexpr (IS_Q5) {
                                    const uint32_t hw = (e < 4) ? hqv.x() : ((e < 8) ? hqv.y() : ((e < 12) ? hqv.z() : hqv.w()));
                                    q |= ((hw >> ((e & 3) * 8 + sb)) & 1u) << 4;
                                }
                                x = int_to_elem(static_cast<int>(q));
                            });
                            dpas_step(blk32 * 32 + step * 16, get_c, cz, step == 0);
                        }

                        const float* sx_p = SX_T + static_cast<size_t>(blk32) * Mpad + m0;
                        for_const<0, MT>([&](auto m_c) {
                            constexpr int mt = decltype(m_c)::value;
                            if (mt < active_mt) {
                                const float* sp = sx_p + mt * 8;
                                int e = 0;
                                jm::joint_matrix_apply(sg, get_tot(m_c), get_c(m_c), [&](float& x, float& y) {
                                    x = __builtin_fmaf(d_sub, y, __builtin_fmaf(-dm_sub, sp[e++], x));
                                });
                            }
                        });
                    }
                }
            }
        } else if constexpr (WType == GGML_Q6_K || WType == GGML_Q6_K_P) {
            MatC c0, c1, c2, c3, cz;
            jm::joint_matrix_fill(sg, cz, 0.0f);
            auto get_c = [&](auto idx) -> MatC& {
                constexpr int I = decltype(idx)::value;
                if constexpr (I == 0) return c0; else if constexpr (I == 1) return c1;
                else if constexpr (I == 2) return c2; else return c3;
            };
            constexpr bool IS_PLANAR = (WType == GGML_Q6_K_P);
            const int n_blocks = K / 256;
            const size_t b_exp = static_cast<size_t>(N) * static_cast<size_t>(n_blocks);
            const size_t row_b0 = static_cast<size_t>(row_n) * static_cast<size_t>(n_blocks);
            const uint8_t* ql_plane = W_exp;
            const uint8_t* qh_plane = W_exp + b_exp * 128u;
            const int8_t*  sc_plane = reinterpret_cast<const int8_t*>(W_exp + b_exp * 192u);
            const uint16_t* d_plane = reinterpret_cast<const uint16_t*>(W_exp + b_exp * 208u);

            for (int b = 0; b < n_blocks; ++b) {
                const size_t bid = row_b0 + static_cast<size_t>(b);
                const uint8_t* blk = wrow + static_cast<size_t>(b) * 210u;
                const uint8_t* ql = IS_PLANAR ? (ql_plane + bid * 128u) : blk;
                const uint8_t* qh = IS_PLANAR ? (qh_plane + bid * 64u)  : (blk + 128);
                const int8_t*  sc = IS_PLANAR ? (sc_plane + bid * 16u)  : reinterpret_cast<const int8_t*>(blk + 192);
                const float d = f16_bits_to_f32(IS_PLANAR ? d_plane[bid] : rd_u16_a2(blk + 208));
                const sycl::uint4 sc4 = IS_PLANAR ? *reinterpret_cast<const sycl::uint4*>(sc) : sycl::uint4(0u);

                for (int half_i = 0; half_i < 2; ++half_i) {
                    // Hoist qh (32B) ONCE per half_i and ql (32B) ONCE per qi pair (16B-aligned uint4 for Q6_K_P!)
                    const sycl::uint4 qh0 = IS_PLANAR ? *reinterpret_cast<const sycl::uint4*>(qh + half_i * 32 +  0) : load16_a2(qh + half_i * 32 +  0);
                    const sycl::uint4 qh1 = IS_PLANAR ? *reinterpret_cast<const sycl::uint4*>(qh + half_i * 32 + 16) : load16_a2(qh + half_i * 32 + 16);
                    for (int qi = 0; qi < 2; ++qi) {
                        const sycl::uint4 ql0 = IS_PLANAR ? *reinterpret_cast<const sycl::uint4*>(ql + half_i * 64 + qi * 32 +  0) : load16_a2(ql + half_i * 64 + qi * 32 +  0);
                        const sycl::uint4 ql1 = IS_PLANAR ? *reinterpret_cast<const sycl::uint4*>(ql + half_i * 64 + qi * 32 + 16) : load16_a2(ql + half_i * 64 + qi * 32 + 16);
                        #pragma unroll
                        for (int nib = 0; nib < 2; ++nib) {
                            const int qpart = nib * 2 + qi;
                            const int ql_shift = nib * 4;
                            const int qh_shift = qpart * 2;
                            #pragma unroll
                            for (int is = 0; is < 2; ++is) {
                                const sycl::uint4 lv4 = (is == 0) ? ql0 : ql1;
                                const sycl::uint4 hv4 = (is == 0) ? qh0 : qh1;
                                const int sc_idx = half_i * 8 + qpart * 2 + is;
                                int8_t sc_b;
                                if constexpr (IS_PLANAR) {
                                    const uint32_t scw = (half_i == 0) ? ((qpart < 2) ? sc4.x() : sc4.y())
                                                                       : ((qpart < 2) ? sc4.z() : sc4.w());
                                    sc_b = static_cast<int8_t>((scw >> ((sc_idx & 3) * 8)) & 0xFFu);
                                } else {
                                    sc_b = sc[sc_idx];
                                }
                                const float d_step = d * static_cast<float>(sc_b);
                                int ei = 0;
                                jm::joint_matrix_apply(sg, mb, [&](ElemT& x) {
                                    const int e = ei++;
                                    const uint32_t lw = (e < 4) ? lv4.x() : ((e < 8) ? lv4.y() : ((e < 12) ? lv4.z() : lv4.w()));
                                    const uint32_t hw = (e < 4) ? hv4.x() : ((e < 8) ? hv4.y() : ((e < 12) ? hv4.z() : hv4.w()));
                                    const int sh = (e & 3) * 8;
                                    const int q = static_cast<int>(((lw >> (sh + ql_shift)) & 0xFu)
                                                                 | (((hw >> (sh + qh_shift)) & 3u) << 4)) - 32;
                                    x = int_to_elem(q);
                                });
                                dpas_step(b * 256 + half_i * 128 + qpart * 32 + is * 16, get_c, cz, true);
                                for_const<0, MT>([&](auto m_c) {
                                    constexpr int I = decltype(m_c)::value;
                                    if (I < active_mt)
                                        jm::joint_matrix_apply(sg, get_tot(m_c), get_c(m_c), [=](float& x, float& y) { x = __builtin_fmaf(d_step, y, x); });
                                });
                            }
                        }
                    }
                }
            }
        } else if constexpr (WType == GGML_IQ3_S) {
            MatC c0, c1, c2, c3, cz;
            jm::joint_matrix_fill(sg, cz, 0.0f);
            auto get_c = [&](auto idx) -> MatC& {
                constexpr int I = decltype(idx)::value;
                if constexpr (I == 0) return c0; else if constexpr (I == 1) return c1;
                else if constexpr (I == 2) return c2; else return c3;
            };
            const int n_blocks = K / 256;
            for (int b = 0; b < n_blocks; ++b) {
                const uint8_t* blk = wrow + static_cast<size_t>(b) * 110u;
                const float d = (WType == GGML_IQ1_S) ? 0.0f : f16_bits_to_f32(iquant_detail::load_u16(blk));
                for (int ib = 0; ib < 8; ++ib) {
                    const uint8_t sc = blk[106 + ib / 2];
                    const int sn = (ib & 1) ? (sc >> 4) : (sc & 15);
                    const float db = d * static_cast<float>(1 + 2 * sn);
                    #pragma unroll
                    for (int step = 0; step < 2; ++step) {
                        ElemT bv[16];
                        const uint32_t qh = blk[66 + ib];
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            const int l = step * 2 + (q >> 1);
                            const int second = q & 1;
                            const uint32_t packed = blk[2 + ib * 8 + q + step * 4];
                            const uint32_t ix = packed | ((qh << (8 - q - step * 4)) & 256u);
                            const uint32_t grid = lut->iq3s[ix];
                            const uint32_t signs = blk[74 + ib * 4 + l];
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                int v = static_cast<int>((grid >> (8 * j)) & 255u);
                                if (signs & (1u << (second * 4 + j))) v = -v;
                                bv[q * 4 + j] = int_to_elem(v);
                            }
                        }
                        int ei = 0;
                        jm::joint_matrix_apply(sg, mb, [&](ElemT& x) { x = bv[ei++]; });
                        dpas_step(b * 256 + ib * 32 + step * 16, get_c, cz, step == 0);
                    }
                    for_const<0, MT>([&](auto m_c) {
                        constexpr int I = decltype(m_c)::value;
                        if (I < active_mt)
                            jm::joint_matrix_apply(sg, get_tot(m_c), get_c(m_c), [=](float& x, float& y) {
                                x = __builtin_fmaf(db, y, x);
                            });
                    });
                }
            }
        } else {
            const int n_steps = K / 16;
            const sycl::uint4* w4 = reinterpret_cast<const sycl::uint4*>(wrow);
            MatC dummy;
            for (int st = 0; st < n_steps; ++st) {
                sycl::uint4 v0 = w4[st * 2 + 0], v1 = w4[st * 2 + 1];
                const uint32_t raw[8] = {v0.x(), v0.y(), v0.z(), v0.w(), v1.x(), v1.y(), v1.z(), v1.w()};
                uint16_t bv[16];
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    if constexpr (WType == GGML_BF16) {
                        bv[2 * p + 0] = static_cast<uint16_t>(raw[p] & 0xFFFFu);
                        bv[2 * p + 1] = static_cast<uint16_t>(raw[p] >> 16);
                    } else {
                        bv[2 * p + 0] = bf_rn(f16_bits_to_f32(static_cast<uint16_t>(raw[p] & 0xFFFFu)));
                        bv[2 * p + 1] = bf_rn(f16_bits_to_f32(static_cast<uint16_t>(raw[p] >> 16)));
                    }
                }
                int ei = 0;
                jm::joint_matrix_apply(sg, mb, [&](bf& x) { x = sycl::bit_cast<bf>(bv[ei++]); });
                dpas_step(st * 16, get_tot, dummy, false);
            }
        }

        const bool fast_store = ((n0 + 16 <= N) && ((N & 15) == 0));
        auto c_ptr = c_slm.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sg_id) * 128;
        float* c_base = &c_slm[0] + static_cast<size_t>(sg_id) * 128;
        for_const<0, MT>([&](auto mt_c) {
            constexpr int mt = decltype(mt_c)::value;
            if (mt < active_mt) {
                const int m_base = m0 + mt * 8;
                if (fast_store && (mt * 8 + 8 <= len)) {
                    jm::joint_matrix_store(
                        sg, get_tot(mt_c),
                        sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                            Y + static_cast<size_t>(m_base) * N + n0),
                        N, jm::layout::row_major);
                } else {
                    jm::joint_matrix_store(sg, get_tot(mt_c), c_ptr, 16, jm::layout::row_major);
                    sycl::group_barrier(sg);
                    if (col_valid) {
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            if (mt * 8 + e < len) {
                                Y[static_cast<size_t>(m_base + e) * N + (n0 + lane)] = c_base[e * 16 + lane];
                            }
                        }
                    }
                    sycl::group_barrier(sg);
                }
            }
        });
    }
};

template <uint32_t WType, int MT, int NSG_ = 8>
inline void launch_moe_grouped_xmx_gemm(
    sycl::queue& q,
    const uint8_t* W,
    const sycl::ext::oneapi::bfloat16* dP,
    const float* dSX,
    float* Y_grp,
    const MoeGroupPlan& plan,
    int N, int K, int Mpad
) {
    using KType = MoeGroupedXmxGemmKernel<WType, MT, NSG_>;
    constexpr int NSG = KType::NSG;
    constexpr int SG  = KType::SG;
    const size_t row_bytes = ggml_row_bytes(WType, K);
    const size_t exp_bytes = row_bytes * static_cast<size_t>(N);
    const size_t plane = static_cast<size_t>(Mpad) * K;
    const int gm = plan.max_tiles;
    const int gn = (N + NSG * 16 - 1) / (NSG * 16);
    const iquant_detail::DeviceLut* lut = nullptr;
    if constexpr (WType == GGML_IQ3_S) {
        lut = iquant_detail::device_lut(q);
        if (!lut) throw std::runtime_error("IQ3_S XMX LUT allocation failed");
    }

    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> c_slm(NSG * 128, h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(gm, gn * NSG * SG), sycl::range<2>(1, NSG * SG)),
            KType{
                W, dP, dSX, Y_grp,
                plan.d_num_tiles, plan.d_tile_exp, plan.d_tile_start, plan.d_tile_len,
                row_bytes, exp_bytes, plane, N, K, Mpad, c_slm, lut
            }
        );
    }));
}

// Wave-8Y: faster grouped IQ3_S XMX GEMM for MoE prefill (B70_IQ_XMX_FAST, default on; 0 = the kernel above).
// Every output element gets the same arithmetic as the IQ3_S branch of MoeGroupedXmxGemmKernel: the same B operand
// bits (exact small integers as FP16), the same two DPAS per 32-value block (the first with a +0.0 accumulator),
// and the same tot = fma(db, c, tot) per block. What changes is how the work is organised:
//   - the grid is decoded from a half-precision SLM table and the sign is applied by XOR of the half sign bit
//     (bit-identical to static_cast<half>(+-v) for the grid's values 1..15);
//   - 16-bit block loads instead of byte loads;
//   - both 16-value halves of a block are decoded before the DPAS, so each 8-row block needs one scratch
//     accumulator instead of two, and a tile can hold MT = 6 row blocks (48 tokens) at 128 GRF with no spill
//     (MT = 8 spills 256 B). Larger tiles decode each expert's weights fewer times.
// Card-4 micro-bench (full IQ3_S MoE layer, E = 2048, FF = 512, 256 experts, top-8): 1.40x at M = 64,
// 1.76x at M = 512, 2.27x at M = 1024, 2.21x at M = 2048; 840/840 cases bit-identical to the kernel above.
// The other I-quants (IQ1_M, IQ2_XXS/XS/S, IQ3_XXS) get the same restructure in MoeGroupedIQuantXmxFastKernel
// below (same tile decoder, same scale order), so a layer whose gate/up and down are any mix of the six I-quants
// runs at MT = 6 too.
inline bool iquant_xmx_fast() {
    static const bool on = env_flag("B70_IQ_XMX_FAST", true);
    return on;
}
inline constexpr int kIquantXmxFastMt = 6;

// Tile size (in 8-row blocks) for grouped XMX MoE given the two weight types of the launch.
static_assert(kIquantXmxFastMt * 8 <= kMoeXmxMaxMTile && 8 * 8 <= kMoeXmxMaxMTile,
              "moe_xmx_launch_dims_ok must reserve the widest grouped m_tile");
inline int moe_iquant_xmx_mt(uint32_t wtype_a, uint32_t wtype_b, int chosen_mt) {
    const bool iq_a = moe_iquant_xmx_type_supported(wtype_a), iq_b = moe_iquant_xmx_type_supported(wtype_b);
    if (iq_a && iq_b && iquant_xmx_fast()) return kIquantXmxFastMt;
    if (iq_a || iq_b) return std::min(2, chosen_mt);
    return chosen_mt;
}

// B70_IQ3S_XMX_WIDE (default on; 0 = the narrow loads below): read the IQ3_S block fields through 16-byte aligned
// loads (about 3x fewer load messages per block, each lane still reading its own weight row). Same bytes, same
// decode and DPAS, so the same output bits. Used when the weight bank and the per-expert stride are 16-byte aligned,
// so every 16-byte chunk touched lies inside the expert's weights.
inline bool iq3s_xmx_wide() {
    static const bool on = env_flag("B70_IQ3S_XMX_WIDE", true);
    return on;
}
// B70_IQ_XMX_WIDE (default on; 0 = narrow loads): the same 16-byte aligned block-field loads for the other I-quant
// expert types (IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ1_M). Same bytes, same decode and DPAS, same output bits; same
// alignment condition, plus even row bytes.
inline bool iq_xmx_wide() {
    static const bool on = env_flag("B70_IQ_XMX_WIDE", true);
    return on;
}

namespace w8y_detail {
// NW little-endian 32-bit words starting at p (2-byte aligned), read through the 16-byte aligned chunks that
// overlap [p, p + 4 * NW) only; chunk/word/half-word selection is per lane.
template <int NW>
inline void load_words_a16(const uint8_t* p, uint32_t (&out)[NW]) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const sycl::uint4* q4 = reinterpret_cast<const sycl::uint4*>(addr & ~static_cast<uintptr_t>(15));
    const uint32_t off = static_cast<uint32_t>(addr & 15u);
    const uint32_t wo = off >> 2;
    const bool odd = (off & 2u) != 0u;
    constexpr int NQ = (4 * NW + 14 + 15) / 16;
    const uint32_t nq = (off + 4u * static_cast<uint32_t>(NW) + 15u) >> 4;
    uint32_t raw[NQ * 4];
#pragma unroll
    for (int c = 0; c < NQ; ++c) {
        sycl::uint4 v(0u, 0u, 0u, 0u);
        if (static_cast<uint32_t>(c) < nq) v = q4[c];
        raw[4 * c] = v.x(); raw[4 * c + 1] = v.y(); raw[4 * c + 2] = v.z(); raw[4 * c + 3] = v.w();
    }
    uint32_t sel[NW + 1];
#pragma unroll
    for (int w = 0; w <= NW; ++w)
        sel[w] = (wo == 0u) ? raw[w] : (wo == 1u) ? raw[w + 1] : (wo == 2u) ? raw[w + 2] : raw[w + 3];
#pragma unroll
    for (int w = 0; w < NW; ++w) out[w] = odd ? ((sel[w] >> 16) | (sel[w + 1] << 16)) : sel[w];
}
// Byte k (runtime) of a 2- or 4-word little-endian array.
inline uint32_t byte_of2(const uint32_t (&w)[2], int k) {
    return (((k >> 2) ? w[1] : w[0]) >> (8 * (k & 3))) & 255u;
}
inline uint32_t byte_of4(const uint32_t (&w)[4], int k) {
    const int i = k >> 2;
    const uint32_t v = (i == 0) ? w[0] : (i == 1) ? w[1] : (i == 2) ? w[2] : w[3];
    return (v >> (8 * (k & 3))) & 255u;
}
}  // namespace w8y_detail

template <int MT, int NSG_ = 8, bool WIDE = false>
struct MoeGroupedIq3sXmxFastKernel {
    static_assert(MT >= 1 && MT <= 6);
    static constexpr int SG = 16;
    static constexpr int NSG = NSG_;
    const uint8_t* W;
    const sycl::half* P;
    float* Y;
    const int32_t* d_num_tiles;
    const int32_t* d_tile_exp;
    const int32_t* d_tile_start;
    const int32_t* d_tile_len;
    size_t row_bytes, exp_bytes;
    int N, K;
    sycl::local_accessor<float, 1> c_slm;     // NSG * 128 f32 (partial-tile epilogue)
    sycl::local_accessor<uint32_t, 1> g_slm;  // 512 * 2: grid entry -> 4 FP16 values (2 packed pairs)
    const uint32_t* grid;                     // DeviceLut::iq3s

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    template <int I, int Lim, typename Fn>
    static inline void for_const(Fn&& fn) {
        if constexpr (I < Lim) {
            fn(std::integral_constant<int, I>{});
            for_const<I + 1, Lim>(fn);
        }
    }

    void operator()(sycl::nd_item<2> it) const {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        using ElemT = sycl::half;
        using MatA = jm::joint_matrix<sycl::sub_group, ElemT, jm::use::a, 8, 16, jm::layout::row_major>;
        using MatB = jm::joint_matrix<sycl::sub_group, ElemT, jm::use::b, 16, 16, jm::layout::ext_intel_packed>;
        using MatC = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;

        const int tile_id = static_cast<int>(it.get_group(0));
        if (tile_id >= d_num_tiles[0]) return;  // uniform across the work-group

        {
            const int lid = static_cast<int>(it.get_local_linear_id());
            for (int i = lid; i < 512; i += NSG * SG) {
                const uint32_t g = grid[i];
                uint32_t h[4];
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    h[j] = sycl::bit_cast<uint16_t>(static_cast<sycl::half>(static_cast<float>((g >> (8 * j)) & 255u)));
                g_slm[2 * i] = h[0] | (h[1] << 16);
                g_slm[2 * i + 1] = h[2] | (h[3] << 16);
            }
            sycl::group_barrier(it.get_group());
        }

        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int n0 = (static_cast<int>(it.get_group(1)) * NSG + sg_id) * 16;
        if (n0 >= N) return;

        const int le = d_tile_exp[tile_id];
        const int m0 = d_tile_start[tile_id];
        const int len = d_tile_len[tile_id];
        const int active_mt = (len + 7) >> 3;  // uniform across the work-group: 1..MT

        const bool col_valid = (n0 + lane < N);
        const int row_n = col_valid ? (n0 + lane) : (N - 1);
        const uint8_t* wrow = W + static_cast<size_t>(le) * exp_bytes + static_cast<size_t>(row_n) * row_bytes;
        auto gp = [](const ElemT* p) {
            return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p);
        };
        const ElemT* Pm = P + static_cast<size_t>(m0) * K;

        MatC tot0, tot1, tot2, tot3, tot4, tot5;
        auto get_tot = [&](auto idx) -> MatC& {
            constexpr int I = decltype(idx)::value;
            if constexpr (I == 0) return tot0;
            else if constexpr (I == 1) return tot1;
            else if constexpr (I == 2) return tot2;
            else if constexpr (I == 3) return tot3;
            else if constexpr (I == 4) return tot4;
            else return tot5;
        };
        for_const<0, MT>([&](auto mt_c) { jm::joint_matrix_fill(sg, get_tot(mt_c), 0.0f); });
        MatB mb0, mb1;

        const int n_blocks = K / 256;
        for (int b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * 110u;
            const uint16_t* b16 = reinterpret_cast<const uint16_t*>(blk);  // 110-byte blocks: 2-byte aligned
            const float d = f16_bits_to_f32(b16[0]);
            uint32_t sc2;                                                   // scales, bytes 106..109
            uint32_t qhw[2] = {0u, 0u};                                     // qh, bytes 66..73
            if constexpr (WIDE) {
                uint32_t t[1];
                w8y_detail::load_words_a16<1>(blk + 106, t);
                sc2 = t[0];
                w8y_detail::load_words_a16<2>(blk + 66, qhw);
            } else {
                sc2 = b16[53] | (static_cast<uint32_t>(b16[54]) << 16);
            }
            // One 32-value sub-block: decode both 16-value halves, then the row blocks' DPAS and scale fold.
            auto sub_block = [&](int ib, uint32_t qh, uint32_t q01, uint32_t q23, uint32_t sgn) {
                const int sn = static_cast<int>((sc2 >> (4 * ib)) & 15u);
                const float db = d * static_cast<float>(1 + 2 * sn);
#pragma unroll
                for (int step = 0; step < 2; ++step) {
                    const uint32_t qw = step ? q23 : q01;
                    uint32_t bw[8];
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint32_t ix = ((qw >> (8 * q)) & 255u) | ((qh << (8 - q - step * 4)) & 256u);
                        const uint32_t nib = (sgn >> (16 * step + 4 * q)) & 15u;
                        bw[2 * q] = g_slm[2 * ix] ^ (((nib & 1u) << 15) | ((nib & 2u) << 30));
                        bw[2 * q + 1] = g_slm[2 * ix + 1] ^ (((nib & 4u) << 13) | ((nib & 8u) << 28));
                    }
                    int ei = 0;
                    auto fill_b = [&](ElemT& x) {
                        x = sycl::bit_cast<ElemT>(static_cast<uint16_t>(bw[ei >> 1] >> (16 * (ei & 1))));
                        ++ei;
                    };
                    if (step == 0) jm::joint_matrix_apply(sg, mb0, fill_b);
                    else jm::joint_matrix_apply(sg, mb1, fill_b);
                }
                const int k0 = b * 256 + ib * 32;
                for_const<0, MT>([&](auto m_c) {
                    constexpr int I = decltype(m_c)::value;
                    if (I < active_mt) {
                        MatA a;
                        MatC c;
                        jm::joint_matrix_load(sg, a, gp(Pm + static_cast<size_t>(I * 8) * K + k0), K);
                        jm::joint_matrix_fill(sg, c, 0.0f);
                        jm::joint_matrix_mad(sg, c, a, mb0, c);
                        jm::joint_matrix_load(sg, a, gp(Pm + static_cast<size_t>(I * 8) * K + k0 + 16), K);
                        jm::joint_matrix_mad(sg, c, a, mb1, c);
                        jm::joint_matrix_apply(sg, get_tot(m_c), c,
                                               [=](float& x, float& y) { x = __builtin_fmaf(db, y, x); });
                    }
                });
            };
            if constexpr (WIDE) {
                for (int ip = 0; ip < 4; ++ip) {
                    uint32_t qsw[4], sgw[2];
                    w8y_detail::load_words_a16<4>(blk + 2 + 16 * ip, qsw);   // qs of sub-blocks 2ip, 2ip+1
                    w8y_detail::load_words_a16<2>(blk + 74 + 8 * ip, sgw);   // signs of sub-blocks 2ip, 2ip+1
                    const uint32_t qhp = (ip >> 1) ? qhw[1] : qhw[0];
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int ib = ip * 2 + j;
                        sub_block(ib, (qhp >> (8 * (ib & 3))) & 255u, qsw[2 * j], qsw[2 * j + 1], sgw[j]);
                    }
                }
            } else {
                for (int ib = 0; ib < 8; ++ib) {
                    const uint32_t qh = blk[66 + ib];
                    const uint32_t q01 = b16[1 + ib * 4] | (static_cast<uint32_t>(b16[2 + ib * 4]) << 16);
                    const uint32_t q23 = b16[3 + ib * 4] | (static_cast<uint32_t>(b16[4 + ib * 4]) << 16);
                    const uint32_t sgn = b16[37 + ib * 2] | (static_cast<uint32_t>(b16[38 + ib * 2]) << 16);
                    sub_block(ib, qh, q01, q23, sgn);
                }
            }
        }

        const bool fast_store = ((n0 + 16 <= N) && ((N & 15) == 0));
        auto c_ptr = c_slm.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sg_id) * 128;
        float* c_base = &c_slm[0] + static_cast<size_t>(sg_id) * 128;
        for_const<0, MT>([&](auto mt_c) {
            constexpr int mt = decltype(mt_c)::value;
            if (mt < active_mt) {
                const int m_base = m0 + mt * 8;
                if (fast_store && (mt * 8 + 8 <= len)) {
                    jm::joint_matrix_store(
                        sg, get_tot(mt_c),
                        sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                            Y + static_cast<size_t>(m_base) * N + n0),
                        N, jm::layout::row_major);
                } else {
                    jm::joint_matrix_store(sg, get_tot(mt_c), c_ptr, 16, jm::layout::row_major);
                    sycl::group_barrier(sg);
                    if (col_valid) {
#pragma unroll
                        for (int e = 0; e < 8; ++e)
                            if (mt * 8 + e < len) Y[static_cast<size_t>(m_base + e) * N + (n0 + lane)] = c_base[e * 16 + lane];
                    }
                    sycl::group_barrier(sg);
                }
            }
        });
    }
};

template <int MT, int NSG_ = 8>
inline void launch_moe_grouped_iq3s_xmx_fast(
    sycl::queue& q, const uint8_t* W, const sycl::ext::oneapi::bfloat16* dP,
    float* Y_grp, const MoeGroupPlan& plan, int N, int K
) {
    using KType = MoeGroupedIq3sXmxFastKernel<MT, NSG_>;
    using KTypeW = MoeGroupedIq3sXmxFastKernel<MT, NSG_, true>;
    constexpr int NSG = KType::NSG;
    constexpr int SG = KType::SG;
    if (K <= 0 || (K % 256) != 0 || N <= 0 || plan.max_tiles <= 0 || plan.m_tile != MT * 8)
        throw std::invalid_argument("grouped IQ3_S fast XMX: invalid geometry or tile size");
    const size_t row_bytes = ggml_row_bytes(GGML_IQ3_S, K);
    if (row_bytes > std::numeric_limits<size_t>::max() / static_cast<size_t>(N))
        throw std::invalid_argument("grouped IQ3_S fast XMX: weight geometry overflow");
    const size_t exp_bytes = row_bytes * static_cast<size_t>(N);
    if (exp_bytes > std::numeric_limits<size_t>::max() / static_cast<size_t>(B70_MOE_MAX_EXP))
        throw std::invalid_argument("grouped IQ3_S fast XMX: expert-bank byte offset overflow");
    if ((reinterpret_cast<uintptr_t>(W) & 1u) != 0u)
        throw std::invalid_argument("grouped IQ3_S fast XMX: weights must be 2-byte aligned");
    const iquant_detail::DeviceLut* lut = iquant_detail::device_lut(q);
    if (!lut) throw std::runtime_error("grouped IQ3_S fast XMX: LUT allocation failed");
    const size_t gm = static_cast<size_t>(plan.max_tiles);
    const size_t gn = (static_cast<size_t>(N) + static_cast<size_t>(NSG * 16 - 1)) / static_cast<size_t>(NSG * 16);
    // Wide loads only when every 16-byte chunk they touch is inside the expert's weights.
    const bool wide = iq3s_xmx_wide() && (reinterpret_cast<uintptr_t>(W) & 15u) == 0u && (exp_bytes & 15u) == 0u;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> c_slm(NSG * 128, h);
        sycl::local_accessor<uint32_t, 1> g_slm(1024, h);
        const sycl::nd_range<2> nr(sycl::range<2>(gm, gn * NSG * SG), sycl::range<2>(1, NSG * SG));
        if (wide)
            h.parallel_for(nr, KTypeW{W, reinterpret_cast<const sycl::half*>(dP), Y_grp, plan.d_num_tiles, plan.d_tile_exp,
                                      plan.d_tile_start, plan.d_tile_len, row_bytes, exp_bytes, N, K, c_slm, g_slm,
                                      lut->iq3s});
        else
            h.parallel_for(nr, KType{W, reinterpret_cast<const sycl::half*>(dP), Y_grp, plan.d_num_tiles, plan.d_tile_exp,
                                     plan.d_tile_start, plan.d_tile_len, row_bytes, exp_bytes, N, K, c_slm, g_slm,
                                     lut->iq3s});
    }));
}

// Grouped XMX for the remaining I-quants. Kept separate from the proven IQ3_S
// instantiation so existing kernels and all small-M/VerifyScope paths are unchanged.
template <uint32_t WType, int MT, int NSG_ = 8>
struct MoeGroupedIQuantXmxGemmKernel {
    static_assert(WType == GGML_IQ1_S || WType == GGML_IQ1_M || WType == GGML_IQ2_XXS ||
                  WType == GGML_IQ2_XS || WType == GGML_IQ2_S || WType == GGML_IQ3_XXS);
    static_assert(MT == 1 || MT == 2);
    static_assert(NSG_ > 0);
    static constexpr int SG = 16;
    static constexpr int NSG = NSG_;
    static constexpr int M_TILE = MT * 8;
    static constexpr bool SCALE_PER_STEP =
        WType == GGML_IQ1_M || WType == GGML_IQ2_XS || WType == GGML_IQ2_S;

    const uint8_t* W;
    const sycl::ext::oneapi::bfloat16* P;
    float* Y;
    const int32_t* d_num_tiles;
    const int32_t* d_tile_exp;
    const int32_t* d_tile_start;
    const int32_t* d_tile_len;
    size_t row_bytes;
    size_t exp_bytes;
    int N, K;
    sycl::local_accessor<float, 1> c_slm;
    const iquant_detail::DeviceLut* lut;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    template <int I, int Lim, typename Fn>
    static inline void for_const(Fn&& fn) {
        if constexpr (I < Lim) {
            fn(std::integral_constant<int, I>{});
            for_const<I + 1, Lim>(fn);
        }
    }

    void operator()(sycl::nd_item<2> it) const {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        using ElemT = sycl::half;
        using MatA = jm::joint_matrix<sycl::sub_group, ElemT, jm::use::a, 8, 16, jm::layout::row_major>;
        using MatB = jm::joint_matrix<sycl::sub_group, ElemT, jm::use::b, 16, 16, jm::layout::ext_intel_packed>;
        using MatC = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;

        const int tile_id = static_cast<int>(it.get_group(0));
        if (tile_id >= d_num_tiles[0]) return;
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int n0 = (static_cast<int>(it.get_group(1)) * NSG + sg_id) * 16;
        if (n0 >= N) return;

        const int le = d_tile_exp[tile_id];
        const int m0 = d_tile_start[tile_id];
        const int len = d_tile_len[tile_id];
        const int active_mt = (len + 7) >> 3;
        const bool col_valid = n0 + lane < N;
        const int row_n = col_valid ? (n0 + lane) : (N - 1);
        const uint8_t* wrow = W + static_cast<size_t>(le) * exp_bytes +
                              static_cast<size_t>(row_n) * row_bytes;
        auto gp = [](const ElemT* p) {
            return sycl::address_space_cast<sycl::access::address_space::global_space,
                                            sycl::access::decorated::no>(p);
        };
        const ElemT* Pm = reinterpret_cast<const ElemT*>(P) + static_cast<size_t>(m0) * K;

        MatC tot0, tot1;
        auto get_tot = [&](auto idx) -> MatC& {
            if constexpr (decltype(idx)::value == 0) return tot0;
            else return tot1;
        };
        for_const<0, MT>([&](auto mt) { jm::joint_matrix_fill(sg, get_tot(mt), 0.0f); });
        MatC c0, c1, cz;
        auto get_c = [&](auto idx) -> MatC& {
            if constexpr (decltype(idx)::value == 0) return c0;
            else return c1;
        };
        jm::joint_matrix_fill(sg, cz, 0.0f);
        MatB mb;
        jm::joint_matrix_fill(sg, mb, sycl::bit_cast<ElemT>(uint16_t(0)));

        auto dpas_step = [&](int k_off, bool first) {
            MatA a0, a1;
            auto get_a = [&](auto idx) -> MatA& {
                if constexpr (decltype(idx)::value == 0) return a0;
                else return a1;
            };
            for_const<0, MT>([&](auto mt) {
                constexpr int I = decltype(mt)::value;
                if (I < active_mt)
                    jm::joint_matrix_load(sg, get_a(mt),
                        gp(Pm + static_cast<size_t>(I * 8) * K + k_off), K);
            });
            for_const<0, MT>([&](auto mt) {
                constexpr int I = decltype(mt)::value;
                if (I < active_mt) {
                    MatC& cm = get_c(mt);
                    if (first) jm::joint_matrix_mad(sg, cm, get_a(mt), mb, cz);
                    else       jm::joint_matrix_mad(sg, cm, get_a(mt), mb, cm);
                }
            });
        };
        auto apply_scale = [&](float db) {
            // No matrix operation or subgroup collective is inside a nonfinite-only branch.
            const float scale_eff = sycl::isfinite(db) ? db : 1.0f;
            for_const<0, MT>([&](auto mt) {
                constexpr int I = decltype(mt)::value;
                if (I < active_mt)
                    jm::joint_matrix_apply(sg, get_tot(mt), get_c(mt),
                        [=](float& x, float& y) { x = __builtin_fmaf(scale_eff, y, x); });
            });
        };

        const int n_blocks = K / 256;
        for (int b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * iquant_detail::block_bytes(WType);
            for (int ib = 0; ib < 8; ++ib) {
                float db32 = 0.0f;
                #pragma unroll
                for (int step = 0; step < 2; ++step) {
                    ElemT bv[16];
                    const float db = iquant_detail::load_iquant_xmx_tile<WType>(blk, lut, ib, step, bv);
                    const float pre_scale = sycl::isfinite(db) ? 1.0f : db;
                    #pragma unroll
                    for (int e = 0; e < 16; ++e)
                        bv[e] = static_cast<ElemT>(pre_scale * static_cast<float>(bv[e]));
                    int ei = 0;
                    jm::joint_matrix_apply(sg, mb, [&](ElemT& x) { x = bv[ei++]; });
                    dpas_step(b * 256 + ib * 32 + step * 16, SCALE_PER_STEP || step == 0);
                    if constexpr (SCALE_PER_STEP) {
                        apply_scale(db);
                    } else if (step == 0) {
                        db32 = db;
                    }
                }
                if constexpr (!SCALE_PER_STEP) apply_scale(db32);
                (void)db32;
            }
        }

        const bool fast_store = (N - n0 >= 16) && ((N & 15) == 0) &&
                                ((reinterpret_cast<uintptr_t>(Y) & 15u) == 0u);
        auto c_ptr = c_slm.template get_multi_ptr<sycl::access::decorated::no>() +
                     static_cast<size_t>(sg_id) * 128u;
        float* c_base = &c_slm[0] + static_cast<size_t>(sg_id) * 128u;
        for_const<0, MT>([&](auto mt) {
            constexpr int I = decltype(mt)::value;
            if (I < active_mt) {
                const int m_base = m0 + I * 8;
                if (fast_store && I * 8 + 8 <= len) {
                    jm::joint_matrix_store(sg, get_tot(mt),
                        sycl::address_space_cast<sycl::access::address_space::global_space,
                                                 sycl::access::decorated::no>(
                            Y + static_cast<size_t>(m_base) * N + n0),
                        N, jm::layout::row_major);
                } else {
                    jm::joint_matrix_store(sg, get_tot(mt), c_ptr, 16, jm::layout::row_major);
                    sycl::group_barrier(sg);
                    if (col_valid) {
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            if (I * 8 + e < len)
                                Y[static_cast<size_t>(m_base + e) * N + (n0 + lane)] = c_base[e * 16 + lane];
                        }
                    }
                    sycl::group_barrier(sg);
                }
            }
        });
    }
};

template <uint32_t WType, int MT, int NSG_ = 8>
inline void launch_moe_grouped_iquant_xmx_gemm(
    sycl::queue& q, const uint8_t* W, const sycl::ext::oneapi::bfloat16* dP,
    float* Y_grp, const MoeGroupPlan& plan, int N, int K, int /*Mpad*/
) {
    using KType = MoeGroupedIQuantXmxGemmKernel<WType, MT, NSG_>;
    constexpr int NSG = KType::NSG;
    constexpr int SG = KType::SG;
    if (K <= 0 || (K % 256) != 0 || N <= 0 || plan.max_tiles <= 0 || plan.m_tile != MT * 8)
        throw std::invalid_argument("grouped I-quant XMX invalid geometry or tile size");
    const size_t row_bytes = iquant_detail::row_bytes(WType, K);
    if (row_bytes > std::numeric_limits<size_t>::max() / static_cast<size_t>(N))
        throw std::invalid_argument("grouped I-quant XMX weight geometry overflow");
    const size_t exp_bytes = row_bytes * static_cast<size_t>(N);
    if (exp_bytes > std::numeric_limits<size_t>::max() / static_cast<size_t>(B70_MOE_MAX_EXP))
        throw std::invalid_argument("grouped I-quant XMX expert-bank byte offset overflow");
    const size_t gm = static_cast<size_t>(plan.max_tiles);
    const size_t gn = (static_cast<size_t>(N) + static_cast<size_t>(NSG * 16 - 1)) /
                      static_cast<size_t>(NSG * 16);
    const iquant_detail::DeviceLut* lut = iquant_detail::device_lut(q);
    if (!lut) throw std::runtime_error("grouped I-quant XMX LUT allocation failed");
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> c_slm(NSG * 128, h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(gm, gn * NSG * SG), sycl::range<2>(1, NSG * SG)),
            KType{W, dP, Y_grp, plan.d_num_tiles, plan.d_tile_exp, plan.d_tile_start,
                  plan.d_tile_len, row_bytes, exp_bytes, N, K, c_slm, lut}
        );
    }));
}

// Wave-8Y (B70_IQ_XMX_FAST): MoeGroupedIQuantXmxGemmKernel restructured like MoeGroupedIq3sXmxFastKernel. Both
// 16-value B tiles of a 32-value block are decoded first (same load_iquant_xmx_tile, same non-finite pre-scale),
// then each 8-row block runs its DPAS into one scratch accumulator and folds it into its total with the same
// scale and order as the kernel above (per 16 values for IQ1_M / IQ2_XS / IQ2_S, per 32 otherwise). One scratch
// accumulator instead of MT lets a tile hold MT = 6 row blocks (48 tokens) at 128 GRF.
template <uint32_t WType, int MT, int NSG_ = 8, bool WIDE = false>
struct MoeGroupedIQuantXmxFastKernel {
    static_assert(WType == GGML_IQ1_S || WType == GGML_IQ1_M || WType == GGML_IQ2_XXS ||
                  WType == GGML_IQ2_XS || WType == GGML_IQ2_S || WType == GGML_IQ3_XXS);
    static_assert(MT >= 1 && MT <= 6);
    static_assert(NSG_ > 0);
    static constexpr int SG = 16;
    static constexpr int NSG = NSG_;
    static constexpr bool SCALE_PER_STEP =
        WType == GGML_IQ1_M || WType == GGML_IQ2_XS || WType == GGML_IQ2_S;

    const uint8_t* W;
    const sycl::ext::oneapi::bfloat16* P;
    float* Y;
    const int32_t* d_num_tiles;
    const int32_t* d_tile_exp;
    const int32_t* d_tile_start;
    const int32_t* d_tile_len;
    size_t row_bytes;
    size_t exp_bytes;
    int N, K;
    sycl::local_accessor<float, 1> c_slm;
    const iquant_detail::DeviceLut* lut;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    template <int I, int Lim, typename Fn>
    static inline void for_const(Fn&& fn) {
        if constexpr (I < Lim) {
            fn(std::integral_constant<int, I>{});
            for_const<I + 1, Lim>(fn);
        }
    }

    void operator()(sycl::nd_item<2> it) const {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        using ElemT = sycl::half;
        using MatA = jm::joint_matrix<sycl::sub_group, ElemT, jm::use::a, 8, 16, jm::layout::row_major>;
        using MatB = jm::joint_matrix<sycl::sub_group, ElemT, jm::use::b, 16, 16, jm::layout::ext_intel_packed>;
        using MatC = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;

        const int tile_id = static_cast<int>(it.get_group(0));
        if (tile_id >= d_num_tiles[0]) return;
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int n0 = (static_cast<int>(it.get_group(1)) * NSG + sg_id) * 16;
        if (n0 >= N) return;

        const int le = d_tile_exp[tile_id];
        const int m0 = d_tile_start[tile_id];
        const int len = d_tile_len[tile_id];
        const int active_mt = (len + 7) >> 3;
        const bool col_valid = n0 + lane < N;
        const int row_n = col_valid ? (n0 + lane) : (N - 1);
        const uint8_t* wrow = W + static_cast<size_t>(le) * exp_bytes +
                              static_cast<size_t>(row_n) * row_bytes;
        auto gp = [](const ElemT* p) {
            return sycl::address_space_cast<sycl::access::address_space::global_space,
                                            sycl::access::decorated::no>(p);
        };
        const ElemT* Pm = reinterpret_cast<const ElemT*>(P) + static_cast<size_t>(m0) * K;

        MatC tot0, tot1, tot2, tot3, tot4, tot5;
        auto get_tot = [&](auto idx) -> MatC& {
            constexpr int I = decltype(idx)::value;
            if constexpr (I == 0) return tot0;
            else if constexpr (I == 1) return tot1;
            else if constexpr (I == 2) return tot2;
            else if constexpr (I == 3) return tot3;
            else if constexpr (I == 4) return tot4;
            else return tot5;
        };
        for_const<0, MT>([&](auto mt) { jm::joint_matrix_fill(sg, get_tot(mt), 0.0f); });
        MatB mb0, mb1;

        auto load_b = [&](const uint8_t* blk, int ib, int step, MatB& mb) -> float {
            ElemT bv[16];
            const float db = iquant_detail::load_iquant_xmx_tile<WType>(blk, lut, ib, step, bv);
            const float pre_scale = sycl::isfinite(db) ? 1.0f : db;
            #pragma unroll
            for (int e = 0; e < 16; ++e)
                bv[e] = static_cast<ElemT>(pre_scale * static_cast<float>(bv[e]));
            int ei = 0;
            jm::joint_matrix_apply(sg, mb, [&](ElemT& x) { x = bv[ei++]; });
            return db;
        };

        const int n_blocks = K / 256;
        for (int b = 0; b < n_blocks; ++b) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * iquant_detail::block_bytes(WType);
            // B70_IQ3S_XMX_WIDE: block fields through 16-byte aligned loads (same bytes as load_iquant_xmx_tile).
            float d_blk = 0.0f;
            uint32_t bw2a[2] = {0u, 0u}, bw2b[2] = {0u, 0u}, bw4[4] = {0u, 0u, 0u, 0u};
            (void)d_blk; (void)bw2a; (void)bw2b; (void)bw4;
            if constexpr (WIDE && WType != GGML_IQ1_S) {
                if constexpr (WType != GGML_IQ1_M)
                    d_blk = iquant_detail::half_float(*reinterpret_cast<const uint16_t*>(blk));
                if constexpr (WType == GGML_IQ2_XS) w8y_detail::load_words_a16<2>(blk + 66, bw2a);        // scales
                if constexpr (WType == GGML_IQ2_S) {
                    w8y_detail::load_words_a16<2>(blk + 66, bw2a);                                         // qh
                    w8y_detail::load_words_a16<2>(blk + 74, bw2b);                                         // scales
                }
                if constexpr (WType == GGML_IQ1_M) {
                    w8y_detail::load_words_a16<4>(blk + 32, bw4);                                          // qh
                    w8y_detail::load_words_a16<2>(blk + 48, bw2a);                                         // scales
                }
            }
            for (int ib = 0; ib < 8; ++ib) {
                float db0, db1;
                if constexpr (WIDE && WType != GGML_IQ1_S) {
                    uint32_t w2[2] = {0u, 0u}, w1a[1] = {0u}, w1b[1] = {0u};
                    (void)w2; (void)w1a; (void)w1b;
                    if constexpr (WType == GGML_IQ2_XXS || WType == GGML_IQ2_XS || WType == GGML_IQ3_XXS)
                        w8y_detail::load_words_a16<2>(blk + 2 + 8 * ib, w2);
                    if constexpr (WType == GGML_IQ3_XXS) w8y_detail::load_words_a16<1>(blk + 66 + 4 * ib, w1a);
                    if constexpr (WType == GGML_IQ2_S) {
                        w8y_detail::load_words_a16<1>(blk + 2 + 4 * ib, w1a);
                        w8y_detail::load_words_a16<1>(blk + 34 + 4 * ib, w1b);
                    }
                    if constexpr (WType == GGML_IQ1_M) w8y_detail::load_words_a16<1>(blk + 4 * ib, w1a);
                    // Same arithmetic as iquant_detail::load_iquant_xmx_tile, from the words above.
                    auto tile_w = [&](int step, ElemT (&bv)[16]) -> float {
                        if constexpr (WType == GGML_IQ2_XXS) {
                            const uint32_t qv = w2[0], sv = w2[1];
                            #pragma unroll
                            for (int g = 0; g < 2; ++g) {
                                const int l = step * 2 + g;
                                const uint64_t grid = lut->iq2xxs[(qv >> (8 * l)) & 255u];
                                const uint8_t signs = lut->ksigns[(sv >> (7 * l)) & 127u];
                                #pragma unroll
                                for (int j = 0; j < 8; ++j) {
                                    int v = static_cast<int>((grid >> (8 * j)) & 255u);
                                    if (signs & (1u << j)) v = -v;
                                    bv[g * 8 + j] = static_cast<ElemT>(v);
                                }
                            }
                            return d_blk * (0.5f + static_cast<float>(sv >> 28)) * 0.25f;
                        } else if constexpr (WType == GGML_IQ2_XS) {
                            const uint32_t sc = w8y_detail::byte_of2(bw2a, ib);
                            const int sn = step ? static_cast<int>(sc >> 4) : static_cast<int>(sc & 15u);
                            #pragma unroll
                            for (int g = 0; g < 2; ++g) {
                                const int l = step * 2 + g;
                                const uint32_t qv = (w2[l >> 1] >> (16 * (l & 1))) & 0xFFFFu;
                                const uint64_t grid = lut->iq2xs[qv & 511u];
                                const uint8_t signs = lut->ksigns[qv >> 9];
                                #pragma unroll
                                for (int j = 0; j < 8; ++j) {
                                    int v = static_cast<int>((grid >> (8 * j)) & 255u);
                                    if (signs & (1u << j)) v = -v;
                                    bv[g * 8 + j] = static_cast<ElemT>(v);
                                }
                            }
                            return d_blk * (0.5f + static_cast<float>(sn)) * 0.25f;
                        } else if constexpr (WType == GGML_IQ2_S) {
                            const uint32_t sc = w8y_detail::byte_of2(bw2b, ib);
                            const uint32_t qh = w8y_detail::byte_of2(bw2a, ib);
                            const int sn = step ? static_cast<int>(sc >> 4) : static_cast<int>(sc & 15u);
                            #pragma unroll
                            for (int g = 0; g < 2; ++g) {
                                const int l = step * 2 + g;
                                const uint32_t idx = ((w1a[0] >> (8 * l)) & 255u) | ((qh << (8 - 2 * l)) & 0x300u);
                                const uint64_t grid = lut->iq2s[idx];
                                const uint32_t signs = (w1b[0] >> (8 * l)) & 255u;
                                #pragma unroll
                                for (int j = 0; j < 8; ++j) {
                                    int v = static_cast<int>((grid >> (8 * j)) & 255u);
                                    if (signs & (1u << j)) v = -v;
                                    bv[g * 8 + j] = static_cast<ElemT>(v);
                                }
                            }
                            return d_blk * (0.5f + static_cast<float>(sn)) * 0.25f;
                        } else if constexpr (WType == GGML_IQ3_XXS) {
                            const uint32_t sv = w1a[0];
                            #pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                const int l = step * 2 + (q >> 1);
                                const int second = q & 1;
                                const int bi = q + step * 4;
                                const uint32_t grid = lut->iq3xxs[(w2[bi >> 2] >> (8 * (bi & 3))) & 255u];
                                const uint8_t signs = lut->ksigns[(sv >> (7 * l)) & 127u];
                                #pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    int v = static_cast<int>((grid >> (8 * j)) & 255u);
                                    if (signs & (1u << (second * 4 + j))) v = -v;
                                    bv[q * 4 + j] = static_cast<ElemT>(v);
                                }
                            }
                            return d_blk * (0.5f + static_cast<float>(sv >> 28)) * 0.5f;
                        } else {
                            const uint16_t sc0 = static_cast<uint16_t>(bw2a[0] & 0xFFFFu);
                            const uint16_t sc1 = static_cast<uint16_t>(bw2a[0] >> 16);
                            const uint16_t sc2 = static_cast<uint16_t>(bw2a[1] & 0xFFFFu);
                            const uint16_t sc3 = static_cast<uint16_t>(bw2a[1] >> 16);
                            const uint16_t dbits = static_cast<uint16_t>((sc0 >> 12) |
                                ((sc1 >> 8) & 0x00f0u) | ((sc2 >> 4) & 0x0f00u) | (sc3 & 0xf000u));
                            const float diq1 = iquant_detail::half_float(dbits);
                            const uint16_t sc = (ib < 2) ? sc0 : ((ib < 4) ? sc1 : ((ib < 6) ? sc2 : sc3));
                            const int shift = 6 * (ib & 1) + 3 * step;
                            const float db = diq1 * static_cast<float>(2 * ((sc >> shift) & 7) + 1);
                            const uint32_t qh0 = w8y_detail::byte_of4(bw4, 2 * ib);
                            const uint32_t qh1 = w8y_detail::byte_of4(bw4, 2 * ib + 1);
                            #pragma unroll
                            for (int g = 0; g < 2; ++g) {
                                const int l = step * 2 + g;
                                const uint32_t qq = (w1a[0] >> (8 * l)) & 255u;
                                const uint32_t qh = step ? qh1 : qh0;
                                const uint32_t idx = qq |
                                    ((l & 1) ? ((qh << 4) & 0x700u) : ((qh << 8) & 0x700u));
                                const bool neg = (l & 1) ? ((qh & 0x80u) != 0) : ((qh & 0x08u) != 0);
                                const float delta = neg ? -0.125f : 0.125f;
                                const uint64_t grid = lut->iq1s[idx];
                                #pragma unroll
                                for (int j = 0; j < 8; ++j) {
                                    const int gv = static_cast<int>(static_cast<int8_t>((grid >> (8 * j)) & 255u));
                                    bv[g * 8 + j] = static_cast<ElemT>(static_cast<float>(gv) + delta);
                                }
                            }
                            return db;
                        }
                    };
                    auto load_b_w = [&](int step, MatB& mb) -> float {
                        ElemT bv[16];
                        const float db = tile_w(step, bv);
                        const float pre_scale = sycl::isfinite(db) ? 1.0f : db;
                        #pragma unroll
                        for (int e = 0; e < 16; ++e)
                            bv[e] = static_cast<ElemT>(pre_scale * static_cast<float>(bv[e]));
                        int ei = 0;
                        jm::joint_matrix_apply(sg, mb, [&](ElemT& x) { x = bv[ei++]; });
                        return db;
                    };
                    db0 = load_b_w(0, mb0);
                    db1 = load_b_w(1, mb1);
                } else {
                    db0 = load_b(blk, ib, 0, mb0);
                    db1 = load_b(blk, ib, 1, mb1);
                }
                // No matrix operation or subgroup collective is inside a nonfinite-only branch.
                const float s0 = sycl::isfinite(db0) ? db0 : 1.0f;
                const float s1 = sycl::isfinite(db1) ? db1 : 1.0f;
                const int k0 = b * 256 + ib * 32;
                for_const<0, MT>([&](auto mt) {
                    constexpr int I = decltype(mt)::value;
                    if (I < active_mt) {
                        MatA a;
                        MatC c;
                        jm::joint_matrix_load(sg, a, gp(Pm + static_cast<size_t>(I * 8) * K + k0), K);
                        jm::joint_matrix_fill(sg, c, 0.0f);
                        jm::joint_matrix_mad(sg, c, a, mb0, c);
                        if constexpr (SCALE_PER_STEP) {
                            jm::joint_matrix_apply(sg, get_tot(mt), c,
                                [=](float& x, float& y) { x = __builtin_fmaf(s0, y, x); });
                            jm::joint_matrix_fill(sg, c, 0.0f);
                        }
                        jm::joint_matrix_load(sg, a, gp(Pm + static_cast<size_t>(I * 8) * K + k0 + 16), K);
                        jm::joint_matrix_mad(sg, c, a, mb1, c);
                        const float s_last = SCALE_PER_STEP ? s1 : s0;
                        jm::joint_matrix_apply(sg, get_tot(mt), c,
                            [=](float& x, float& y) { x = __builtin_fmaf(s_last, y, x); });
                    }
                });
            }
        }

        const bool fast_store = (N - n0 >= 16) && ((N & 15) == 0) &&
                                ((reinterpret_cast<uintptr_t>(Y) & 15u) == 0u);
        auto c_ptr = c_slm.template get_multi_ptr<sycl::access::decorated::no>() +
                     static_cast<size_t>(sg_id) * 128u;
        float* c_base = &c_slm[0] + static_cast<size_t>(sg_id) * 128u;
        for_const<0, MT>([&](auto mt) {
            constexpr int I = decltype(mt)::value;
            if (I < active_mt) {
                const int m_base = m0 + I * 8;
                if (fast_store && I * 8 + 8 <= len) {
                    jm::joint_matrix_store(sg, get_tot(mt),
                        sycl::address_space_cast<sycl::access::address_space::global_space,
                                                 sycl::access::decorated::no>(
                            Y + static_cast<size_t>(m_base) * N + n0),
                        N, jm::layout::row_major);
                } else {
                    jm::joint_matrix_store(sg, get_tot(mt), c_ptr, 16, jm::layout::row_major);
                    sycl::group_barrier(sg);
                    if (col_valid) {
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            if (I * 8 + e < len)
                                Y[static_cast<size_t>(m_base + e) * N + (n0 + lane)] = c_base[e * 16 + lane];
                        }
                    }
                    sycl::group_barrier(sg);
                }
            }
        });
    }
};

template <uint32_t WType, int MT, int NSG_ = 8>
inline void launch_moe_grouped_iquant_xmx_fast(
    sycl::queue& q, const uint8_t* W, const sycl::ext::oneapi::bfloat16* dP,
    float* Y_grp, const MoeGroupPlan& plan, int N, int K
) {
    using KType = MoeGroupedIQuantXmxFastKernel<WType, MT, NSG_>;
    using KTypeW = MoeGroupedIQuantXmxFastKernel<WType, MT, NSG_, WType != GGML_IQ1_S>;
    constexpr int NSG = KType::NSG;
    constexpr int SG = KType::SG;
    if (K <= 0 || (K % 256) != 0 || N <= 0 || plan.max_tiles <= 0 || plan.m_tile != MT * 8)
        throw std::invalid_argument("grouped I-quant fast XMX invalid geometry or tile size");
    const size_t row_bytes = iquant_detail::row_bytes(WType, K);
    if (row_bytes > std::numeric_limits<size_t>::max() / static_cast<size_t>(N))
        throw std::invalid_argument("grouped I-quant fast XMX weight geometry overflow");
    const size_t exp_bytes = row_bytes * static_cast<size_t>(N);
    if (exp_bytes > std::numeric_limits<size_t>::max() / static_cast<size_t>(B70_MOE_MAX_EXP))
        throw std::invalid_argument("grouped I-quant fast XMX expert-bank byte offset overflow");
    const size_t gm = static_cast<size_t>(plan.max_tiles);
    const size_t gn = (static_cast<size_t>(N) + static_cast<size_t>(NSG * 16 - 1)) /
                      static_cast<size_t>(NSG * 16);
    const iquant_detail::DeviceLut* lut = iquant_detail::device_lut(q);
    if (!lut) throw std::runtime_error("grouped I-quant fast XMX LUT allocation failed");
    // Wide loads only when every 16-byte chunk they touch is inside the expert's weights (blocks are 2-byte aligned).
    const bool wide = iq_xmx_wide() && (reinterpret_cast<uintptr_t>(W) & 15u) == 0u && (exp_bytes & 15u) == 0u &&
                      (row_bytes & 1u) == 0u;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> c_slm(NSG * 128, h);
        const sycl::nd_range<2> nr(sycl::range<2>(gm, gn * NSG * SG), sycl::range<2>(1, NSG * SG));
        if (wide)
            h.parallel_for(nr, KTypeW{W, dP, Y_grp, plan.d_num_tiles, plan.d_tile_exp, plan.d_tile_start,
                                      plan.d_tile_len, row_bytes, exp_bytes, N, K, c_slm, lut});
        else
            h.parallel_for(nr, KType{W, dP, Y_grp, plan.d_num_tiles, plan.d_tile_exp, plan.d_tile_start,
                                     plan.d_tile_len, row_bytes, exp_bytes, N, K, c_slm, lut});
    }));
}

// Dispatch helper for MoeGroupedXmxGemmKernel across all 6 XMX types & MT in {1, 2, 4}
inline void dispatch_moe_grouped_xmx_gemm(
    sycl::queue& q, uint32_t wtype, int mt,
    const uint8_t* W, const sycl::ext::oneapi::bfloat16* dP, const float* dSX,
    float* Y_grp, const MoeGroupPlan& plan, int N, int K, int Mpad
) {
    static const int small_n_nsg = env_int("B70_MOE_SMALL_N_NSG", 4);
    auto run_mt = [&](auto tag) {
        constexpr uint32_t T = decltype(tag)::value;
        if constexpr (T == GGML_Q4_K || T == GGML_Q5_K || T == GGML_BF16) {
            if (N <= 256 && (N % 64) == 0 && small_n_nsg == 4) {
                if (mt == 4)      launch_moe_grouped_xmx_gemm<T, 4, 4>(q, W, dP, dSX, Y_grp, plan, N, K, Mpad);
                else if (mt == 2) launch_moe_grouped_xmx_gemm<T, 2, 4>(q, W, dP, dSX, Y_grp, plan, N, K, Mpad);
                else              launch_moe_grouped_xmx_gemm<T, 1, 4>(q, W, dP, dSX, Y_grp, plan, N, K, Mpad);
                return;
            }
            if (N <= 256 && (N % 32) == 0 && small_n_nsg == 2) {
                if (mt == 4)      launch_moe_grouped_xmx_gemm<T, 4, 2>(q, W, dP, dSX, Y_grp, plan, N, K, Mpad);
                else if (mt == 2) launch_moe_grouped_xmx_gemm<T, 2, 2>(q, W, dP, dSX, Y_grp, plan, N, K, Mpad);
                else              launch_moe_grouped_xmx_gemm<T, 1, 2>(q, W, dP, dSX, Y_grp, plan, N, K, Mpad);
                return;
            }
        }
        if constexpr (T == GGML_IQ3_S) {
            if (iquant_xmx_fast()) {
                if (mt == kIquantXmxFastMt && plan.m_tile == mt * 8) launch_moe_grouped_iq3s_xmx_fast<kIquantXmxFastMt, 8>(q, W, dP, Y_grp, plan, N, K);
                else if (mt == 2 && plan.m_tile == 16) launch_moe_grouped_iq3s_xmx_fast<2, 8>(q, W, dP, Y_grp, plan, N, K);
                else if (mt == 1 && plan.m_tile == 8) launch_moe_grouped_iq3s_xmx_fast<1, 8>(q, W, dP, Y_grp, plan, N, K);
                else throw std::invalid_argument("dispatch_moe_grouped_xmx_gemm: invalid IQ3_S fast mt/m_tile");
            } else if (mt == 2 && plan.m_tile == 16) launch_moe_grouped_xmx_gemm<T, 2, 8>(q, W, dP, dSX, Y_grp, plan, N, K, Mpad);
            else if (mt == 1 && plan.m_tile == 8) launch_moe_grouped_xmx_gemm<T, 1, 8>(q, W, dP, dSX, Y_grp, plan, N, K, Mpad);
            else throw std::invalid_argument("dispatch_moe_grouped_xmx_gemm: invalid IQ3_S mt/m_tile");
        } else if constexpr (moe_iquant_xmx_type_supported(T)) {
            if (iquant_xmx_fast()) {
                if (mt == kIquantXmxFastMt && plan.m_tile == mt * 8) launch_moe_grouped_iquant_xmx_fast<T, kIquantXmxFastMt, 8>(q, W, dP, Y_grp, plan, N, K);
                else if (mt == 2 && plan.m_tile == 16) launch_moe_grouped_iquant_xmx_fast<T, 2, 8>(q, W, dP, Y_grp, plan, N, K);
                else if (mt == 1 && plan.m_tile == 8) launch_moe_grouped_iquant_xmx_fast<T, 1, 8>(q, W, dP, Y_grp, plan, N, K);
                else throw std::invalid_argument("dispatch_moe_grouped_xmx_gemm: invalid I-quant fast mt/m_tile");
            } else if (mt == 2 && plan.m_tile == 16) launch_moe_grouped_iquant_xmx_gemm<T, 2, 8>(q, W, dP, Y_grp, plan, N, K, Mpad);
            else if (mt == 1 && plan.m_tile == 8) launch_moe_grouped_iquant_xmx_gemm<T, 1, 8>(q, W, dP, Y_grp, plan, N, K, Mpad);
            else throw std::invalid_argument("dispatch_moe_grouped_xmx_gemm: invalid I-quant mt/m_tile");
        } else {
            if (mt == 4)      launch_moe_grouped_xmx_gemm<T, 4, 8>(q, W, dP, dSX, Y_grp, plan, N, K, Mpad);
            else if (mt == 2) launch_moe_grouped_xmx_gemm<T, 2, 8>(q, W, dP, dSX, Y_grp, plan, N, K, Mpad);
            else              launch_moe_grouped_xmx_gemm<T, 1, 8>(q, W, dP, dSX, Y_grp, plan, N, K, Mpad);
        }
    };
    switch (wtype) {
        case GGML_Q8_0:   run_mt(std::integral_constant<uint32_t, GGML_Q8_0>{});   break;
        case GGML_Q4_K:   run_mt(std::integral_constant<uint32_t, GGML_Q4_K>{});   break;
        case GGML_Q5_K:   run_mt(std::integral_constant<uint32_t, GGML_Q5_K>{});   break;
        case GGML_Q6_K:   run_mt(std::integral_constant<uint32_t, GGML_Q6_K>{});   break;
        case GGML_Q4_K_P: run_mt(std::integral_constant<uint32_t, GGML_Q4_K_P>{}); break;
        case GGML_Q5_K_P: run_mt(std::integral_constant<uint32_t, GGML_Q5_K_P>{}); break;
        case GGML_Q6_K_P: run_mt(std::integral_constant<uint32_t, GGML_Q6_K_P>{}); break;
        case GGML_IQ3_S:  run_mt(std::integral_constant<uint32_t, GGML_IQ3_S>{});  break;
        case GGML_IQ1_S:   run_mt(std::integral_constant<uint32_t, GGML_IQ1_S>{});   break;
        case GGML_IQ1_M:   run_mt(std::integral_constant<uint32_t, GGML_IQ1_M>{});   break;
        case GGML_IQ2_XXS: run_mt(std::integral_constant<uint32_t, GGML_IQ2_XXS>{}); break;
        case GGML_IQ2_XS:  run_mt(std::integral_constant<uint32_t, GGML_IQ2_XS>{});  break;
        case GGML_IQ2_S:   run_mt(std::integral_constant<uint32_t, GGML_IQ2_S>{});   break;
        case GGML_IQ3_XXS: run_mt(std::integral_constant<uint32_t, GGML_IQ3_XXS>{}); break;
        case GGML_BF16:   run_mt(std::integral_constant<uint32_t, GGML_BF16>{});   break;
        case GGML_F16:    run_mt(std::integral_constant<uint32_t, GGML_F16>{});    break;
        default: throw std::runtime_error("dispatch_moe_grouped_xmx_gemm unsupported type: " + std::to_string(wtype));
    }
}

// Fused GeGLU/SwiGLU + 1-part FP16 (PARTS=1) or 2-part BF16 (PARTS=2) directly into P_down
template <bool USE_GEGLU, int PARTS = 1>
inline void launch_moe_act_and_split_x(
    sycl::queue& q,
    const float* gate_grp,
    const float* up_grp,
    size_t gu_row_stride,
    const int32_t* d_num_tiles,
    sycl::ext::oneapi::bfloat16* P_down,
    float* SX_T_down,
    int Mpad, int FF_exp
) {
    const size_t n_blk32 = static_cast<size_t>(FF_exp / 32);
    const size_t plane = static_cast<size_t>(Mpad) * static_cast<size_t>(FF_exp);
    const size_t total_sg = static_cast<size_t>(Mpad) * n_blk32;
    constexpr size_t WG_SG = 16;
    const size_t num_wgs = (total_sg + WG_SG - 1) / WG_SG;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(num_wgs * WG_SG * static_cast<size_t>(B70_SG), WG_SG * static_cast<size_t>(B70_SG)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(B70_SG)]] {
            auto sg = it.get_sub_group();
            size_t sg_id = static_cast<size_t>(it.get_group(0)) * WG_SG + static_cast<size_t>(sg.get_group_linear_id());
            if (sg_id >= total_sg) return;
            int lane = static_cast<int>(sg.get_local_linear_id());
            int pos  = static_cast<int>(sg_id / n_blk32);
            int b    = static_cast<int>(sg_id % n_blk32);
            int k0   = b * 32;
            int active_pairs = d_num_tiles[1];
            if (pos >= active_pairs + 32) return;
            float v0 = 0.0f, v1 = 0.0f;
            if (pos < active_pairs) {
                const float* gp = gate_grp + static_cast<size_t>(pos) * gu_row_stride + k0;
                const float* up = up_grp   + static_cast<size_t>(pos) * gu_row_stride + k0;
                float g0 = gp[lane],      u0 = up[lane];
                float g1 = gp[16 + lane], u1 = up[16 + lane];
                if constexpr (USE_GEGLU) {
                    constexpr float kSqrt2OverPi = 0.7978845608028654f;
                    v0 = 0.5f * g0 * (1.0f + sycl::tanh(kSqrt2OverPi * (g0 + 0.044715f * g0 * g0 * g0))) * u0;
                    v1 = 0.5f * g1 * (1.0f + sycl::tanh(kSqrt2OverPi * (g1 + 0.044715f * g1 * g1 * g1))) * u1;
                } else {
                    v0 = (g0 / (1.0f + sycl::exp(-g0))) * u0;
                    v1 = (g1 / (1.0f + sycl::exp(-g1))) * u1;
                }
            }
            size_t off = static_cast<size_t>(pos) * FF_exp + k0 + lane;
            if constexpr (PARTS == 1) {
                sycl::half* Ph = reinterpret_cast<sycl::half*>(P_down);
                Ph[off]      = static_cast<sycl::half>(sycl::clamp(v0, -65504.0f, 65504.0f));
                Ph[off + 16] = static_cast<sycl::half>(sycl::clamp(v1, -65504.0f, 65504.0f));
            } else {
                uint16_t a0, a1, b0, b1;
                bf16_split2(v0, a0, a1);
                bf16_split2(v1, b0, b1);
                using bf = sycl::ext::oneapi::bfloat16;
                P_down[0 * plane + off]      = sycl::bit_cast<bf>(a0);
                P_down[1 * plane + off]      = sycl::bit_cast<bf>(a1);
                P_down[0 * plane + off + 16] = sycl::bit_cast<bf>(b0);
                P_down[1 * plane + off + 16] = sycl::bit_cast<bf>(b1);
            }
            if (SX_T_down) {
                float sx = sycl::reduce_over_group(sg, v0 + v1, sycl::plus<float>());
                if (lane == 0) SX_T_down[static_cast<size_t>(b) * Mpad + pos] = sx;
            }
        }
    ));
}

// Activation + slot-ordered write for standalone launch_moe_gate_up_act calls
template <bool USE_GEGLU>
inline void launch_moe_act_scatter(
    sycl::queue& q,
    const float* gate_grp,
    const float* up_grp,
    size_t gu_row_stride,
    const int32_t* d_slot_to_pos,
    float* act_out,
    int total_pairs, int FF_exp
) {
    const size_t total = static_cast<size_t>(total_pairs) * static_cast<size_t>(FF_exp);
    constexpr size_t WG = 256;
    const size_t glob = ((total + WG - 1) / WG) * WG;
    const size_t ff_u = static_cast<size_t>(FF_exp);
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, WG), [=](sycl::nd_item<1> it) {
        size_t idx = it.get_global_id(0);
        if (idx >= total) return;
        size_t slot = idx / ff_u;
        size_t col  = idx % ff_u;
        int pos  = d_slot_to_pos[slot];
        if (pos < 0) {
            act_out[idx] = 0.0f;
            return;
        }
        float gv = gate_grp[static_cast<size_t>(pos) * gu_row_stride + col];
        float uv = up_grp[static_cast<size_t>(pos) * gu_row_stride + col];
        float a;
        if constexpr (USE_GEGLU) {
            constexpr float kSqrt2OverPi = 0.7978845608028654f;
            a = 0.5f * gv * (1.0f + sycl::tanh(kSqrt2OverPi * (gv + 0.044715f * gv * gv * gv)));
        } else {
            a = gv / (1.0f + sycl::exp(-gv));
        }
        act_out[idx] = a * uv;
    }));
}

// Deterministic Zero-Atomic Weighted Reduce across k_i = 0..top_k-1 in strict ascending order!
// Uses 16B vectorized sycl::float4 loads/stores when E % 4 == 0 (4x fewer index/weight loads).
inline void launch_moe_weighted_reduce(
    sycl::queue& q,
    const float* d_down_grp,      // [active_pairs, E]
    const int32_t* d_slot_to_pos, // [M * top_k]
    const float* exp_wts,         // [M * top_k]
    float* out,                   // [M, E]
    int M, int top_k, int E,
    bool add_to_out
) {
    constexpr size_t WG = 256;
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(d_down_grp) & 15u) == 0u) &&
                           ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);
    if ((E & 3) == 0 && aligned16) {
        const size_t E4 = static_cast<size_t>(E >> 2);
        const size_t total4 = static_cast<size_t>(M) * E4;
        const size_t glob = ((total4 + WG - 1) / WG) * WG;
        prof_emit(q.parallel_for(sycl::nd_range<1>(glob, WG), [=](sycl::nd_item<1> it) {
            size_t idx = it.get_global_id(0);
            if (idx >= total4) return;
            size_t m    = idx / E4;
            size_t col4 = idx % E4;
            const size_t base = m * static_cast<size_t>(top_k);
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            for (int k_i = 0; k_i < top_k; ++k_i) {
                int pos = d_slot_to_pos[base + k_i];
                if (pos >= 0) {
                    float wt = exp_wts[base + k_i];
                    sycl::float4 v;
                    v.load(0, sycl::address_space_cast<sycl::access::address_space::global_space,
                                                       sycl::access::decorated::no>(
                                  d_down_grp + (static_cast<size_t>(pos) * E4 + col4) * 4u));
                    s0 = mac(s0, wt, v.x());
                    s1 = mac(s1, wt, v.y());
                    s2 = mac(s2, wt, v.z());
                    s3 = mac(s3, wt, v.w());
                }
            }
            auto out_ptr = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                    sycl::access::decorated::no>(out + idx * 4u);
            sycl::float4 res(s0, s1, s2, s3);
            if (add_to_out) {
                sycl::float4 cur;
                cur.load(0, out_ptr);
                res = sycl::float4(cur.x() + s0, cur.y() + s1, cur.z() + s2, cur.w() + s3);
            }
            res.store(0, out_ptr);
        }));
        return;
    }
    const size_t E_u = static_cast<size_t>(E);
    const size_t total = static_cast<size_t>(M) * E_u;
    const size_t glob = ((total + WG - 1) / WG) * WG;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, WG), [=](sycl::nd_item<1> it) {
        size_t idx = it.get_global_id(0);
        if (idx >= total) return;
        size_t m   = idx / E_u;
        size_t col = idx % E_u;
        const size_t base = m * static_cast<size_t>(top_k);
        float sum = 0.0f;
        for (int k_i = 0; k_i < top_k; ++k_i) {
            int pos = d_slot_to_pos[base + k_i];
            if (pos >= 0) {
                float wt = exp_wts[base + k_i];
                sum = mac(sum, wt, d_down_grp[static_cast<size_t>(pos) * E_u + col]);
            }
        }
        if (add_to_out) out[idx] += sum;
        else            out[idx]  = sum;
    }));
}

// Standalone XMX Grouped Gate+Up+Act (writes slot-ordered act_out[M*top_k, FF_exp])
inline void launch_moe_gate_up_act_xmx(
    sycl::queue& q, uint32_t wtype, bool use_geglu,
    const uint8_t* W_gate, const uint8_t* W_up,
    const float* X, const int32_t* exp_ids, float* act_out,
    int M, int top_k, int FF_exp, int K,
    int exp_lo = 0, int exp_hi = 1 << 30
) {
    const size_t n_out = W_up ? static_cast<size_t>(FF_exp) : 2u * static_cast<size_t>(FF_exp);
    if (!moe_xmx_launch_dims_ok(M, top_k, static_cast<size_t>(K), n_out, exp_lo, exp_hi))
        throw std::invalid_argument("launch_moe_gate_up_act_xmx: unsafe or unsupported launch geometry");
    const int mt = moe_iquant_xmx_mt(wtype, wtype, moe_choose_mt(M, top_k, exp_lo, exp_hi));
    const int m_tile = mt * 8;
    moe_check_mpad_fits(M, top_k, m_tile);   // the selected tile's padding fits int before narrowing
    const int total_pairs = M * top_k;
    const int max_tiles = moe_max_tiles_bound(total_pairs, m_tile, exp_lo, exp_hi);
    const int Mpad = total_pairs + m_tile;
    const bool has_dmin = (wtype == GGML_Q4_K || wtype == GGML_Q5_K || wtype == GGML_Q4_K_P || wtype == GGML_Q5_K_P);

    const size_t up_off = (static_cast<size_t>(total_pairs) * FF_exp + 15u) & ~size_t(15u);
    const size_t need_work = W_up ? (up_off + static_cast<size_t>(total_pairs) * FF_exp)
                                  : (static_cast<size_t>(total_pairs) * (2 * FF_exp));

    MoeGroupPlan plan;
    plan.m_tile = m_tile;
    float* d_work = nullptr;
    moe_scratch_pool().acquire(q, max_tiles, total_pairs, need_work, plan, d_work);

    sycl::ext::oneapi::bfloat16* dP = nullptr;
    float* dSX = nullptr;
    const size_t xmx_planes = xmx_wtype_uses_fp16(wtype) ? 1u : 2u;
    const size_t need_p  = xmx_planes * static_cast<size_t>(Mpad) * static_cast<size_t>(K);
    const size_t need_sx = has_dmin ? (static_cast<size_t>(Mpad) * static_cast<size_t>(K / 32)) : 0u;
    xmx_scratch_pool().acquire(q, need_p, need_sx, dP, dSX);

    launch_moe_group_plan(q, exp_ids, M, top_k, exp_lo, exp_hi, m_tile, plan);
    if (xmx_wtype_uses_fp16(wtype))
        launch_xmx_split_x_gathered<1>(q, X, plan.d_sorted_tok, plan.d_num_tiles, dP, has_dmin ? dSX : nullptr, Mpad, K);
    else
        launch_xmx_split_x_gathered<2>(q, X, plan.d_sorted_tok, plan.d_num_tiles, dP, has_dmin ? dSX : nullptr, Mpad, K);

    const float* gate_grp = d_work;
    const float* up_grp   = nullptr;
    size_t gu_stride = 0;
    if (!W_up) {
        dispatch_moe_grouped_xmx_gemm(q, wtype, mt, W_gate, dP, dSX, d_work, plan, 2 * FF_exp, K, Mpad);
        up_grp = d_work + FF_exp;
        gu_stride = static_cast<size_t>(2 * FF_exp);
    } else {
        dispatch_moe_grouped_xmx_gemm(q, wtype, mt, W_gate, dP, dSX, d_work,          plan, FF_exp, K, Mpad);
        dispatch_moe_grouped_xmx_gemm(q, wtype, mt, W_up,   dP, dSX, d_work + up_off, plan, FF_exp, K, Mpad);
        up_grp = d_work + up_off;
        gu_stride = static_cast<size_t>(FF_exp);
    }

    if (use_geglu) launch_moe_act_scatter<true>(q, gate_grp, up_grp, gu_stride, plan.d_slot_to_pos, act_out, total_pairs, FF_exp);
    else           launch_moe_act_scatter<false>(q, gate_grp, up_grp, gu_stride, plan.d_slot_to_pos, act_out, total_pairs, FF_exp);
}

// Standalone XMX Grouped Down + Deterministic Reduce (reads slot-ordered act_in[M*top_k, FF_exp])
inline void launch_moe_down_reduce_xmx(
    sycl::queue& q, uint32_t wtype,
    const uint8_t* W_down, const float* act_in,
    const int32_t* exp_ids, const float* exp_wts, float* out,
    int M, int top_k, int E, int FF_exp,
    bool add_to_out = false,
    int exp_lo = 0, int exp_hi = 1 << 30,
    int n_exp_total = 0
) {
    if (!moe_xmx_launch_dims_ok(M, top_k, static_cast<size_t>(FF_exp),
                                static_cast<size_t>(E), exp_lo, exp_hi))
        throw std::invalid_argument("launch_moe_down_reduce_xmx: unsafe or unsupported launch geometry");
    const int mt = moe_iquant_xmx_mt(wtype, wtype, moe_choose_mt(M, top_k, exp_lo, exp_hi, n_exp_total));
    const int m_tile = mt * 8;
    moe_check_mpad_fits(M, top_k, m_tile);   // the selected tile's padding fits int before narrowing
    const int total_pairs = M * top_k;
    const int max_tiles = moe_max_tiles_bound(total_pairs, m_tile, exp_lo, exp_hi);
    const int Mpad = total_pairs + m_tile;
    const bool has_dmin = (wtype == GGML_Q4_K || wtype == GGML_Q5_K || wtype == GGML_Q4_K_P || wtype == GGML_Q5_K_P);

    MoeGroupPlan plan;
    plan.m_tile = m_tile;
    float* d_work = nullptr;
    moe_scratch_pool().acquire(q, max_tiles, total_pairs, static_cast<size_t>(total_pairs) * E, plan, d_work);

    sycl::ext::oneapi::bfloat16* dP = nullptr;
    float* dSX = nullptr;
    const size_t xmx_planes = xmx_wtype_uses_fp16(wtype) ? 1u : 2u;
    const size_t need_p  = xmx_planes * static_cast<size_t>(Mpad) * static_cast<size_t>(FF_exp);
    const size_t need_sx = has_dmin ? (static_cast<size_t>(Mpad) * static_cast<size_t>(FF_exp / 32)) : 0u;
    xmx_scratch_pool().acquire(q, need_p, need_sx, dP, dSX);

    launch_moe_group_plan(q, exp_ids, M, top_k, exp_lo, exp_hi, m_tile, plan);
    if (xmx_wtype_uses_fp16(wtype))
        launch_xmx_split_x_gathered<1>(q, act_in, plan.d_sorted_slot, plan.d_num_tiles, dP, has_dmin ? dSX : nullptr, Mpad, FF_exp);
    else
        launch_xmx_split_x_gathered<2>(q, act_in, plan.d_sorted_slot, plan.d_num_tiles, dP, has_dmin ? dSX : nullptr, Mpad, FF_exp);
    dispatch_moe_grouped_xmx_gemm(q, wtype, mt, W_down, dP, dSX, d_work, plan, E, FF_exp, Mpad);
    launch_moe_weighted_reduce(q, d_work, plan.d_slot_to_pos, exp_wts, out, M, top_k, E, add_to_out);
}

// Fused Grouped MoE XMX DPAS Gate + Up + Act + FP16/BF16 Split Kernel (grf_size<256>, 0 B spill!)
// For split W_gate & W_up (Q4_K / Q5_K) with MT <= 2 and FF_exp % 128 == 0:
//   - Native 1-part FP16 (sycl::half) XMX DPAS on P_in (halves MatA loads & DPAS vs 2-part BF16!)
//   - Fuses SwiGLU/GeGLU + 1-part FP16 (or 2-part BF16) directly into P_down + SX_T_down!
template <uint32_t WType, int MT, bool USE_GEGLU, int NSG_ = 8>
struct MoeGroupedXmxGateUpActKernel {
    static_assert(WType == GGML_Q4_K || WType == GGML_Q5_K || WType == GGML_Q4_K_P || WType == GGML_Q5_K_P,
                  "Fused MoE XMX GateUpAct supports Q4_K / Q5_K / Q4_K_P / Q5_K_P");
    static_assert(MT == 1 || MT == 2 || MT == 4, "MT must be 1, 2, or 4 (0 B spill)");
    static_assert((NSG_ & 1) == 0 && NSG_ >= 2 && NSG_ <= 8, "NSG_ must be even in [2..8]");
    static constexpr int SG = 16;
    static constexpr int NSG = NSG_; // 8 SGs (128 cols) default; 4 SGs (64 cols) for small FF_exp<=256 (TP=4!)
    static constexpr int M_TILE = MT * 8;
    static constexpr int G_SLM_STRIDE = (MT == 4) ? 512 : 128;

    const uint8_t* W_gate;
    const uint8_t* W_up;
    const sycl::ext::oneapi::bfloat16* P_in;
    const float* SX_T_in;
    sycl::ext::oneapi::bfloat16* P_down;
    float* SX_T_down; // nullable if down_has_dmin == false
    const int32_t* d_num_tiles;
    const int32_t* d_tile_exp;
    const int32_t* d_tile_start;
    const int32_t* d_tile_len;
    size_t row_bytes;
    size_t exp_bytes;
    size_t plane_in;
    size_t plane_down;
    int FF_exp, K, Mpad;
    bool down_fp16;
    sycl::local_accessor<float, 1> g_slm;     // NSG * G_SLM_STRIDE f32
    sycl::local_accessor<float, 1> u_slm;     // NSG * 128 f32

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        // MT<=2 fits grf_size<128> (2x HW occupancy, 0 B spill); MT==4 uses SLM-staged Gate + grf_size<256> (0 B spill!)
        if constexpr (MT <= 2) {
            return sycl::ext::oneapi::experimental::properties{
                sycl::ext::intel::experimental::grf_size<128>,
                sycl::ext::oneapi::experimental::sub_group_size<16>
            };
        } else {
            return sycl::ext::oneapi::experimental::properties{
                sycl::ext::intel::experimental::grf_size<256>,
                sycl::ext::oneapi::experimental::sub_group_size<16>
            };
        }
    }

    template <int I, int Lim, typename Fn>
    static inline void for_const(Fn&& fn) {
        if constexpr (I < Lim) {
            fn(std::integral_constant<int, I>{});
            for_const<I + 1, Lim>(fn);
        }
    }

    void operator()(sycl::nd_item<2> it) const {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        using bf = sycl::ext::oneapi::bfloat16;
        using hf = sycl::half;
        using MatA = jm::joint_matrix<sycl::sub_group, hf, jm::use::a, 8, 16, jm::layout::row_major>;
        using MatB = jm::joint_matrix<sycl::sub_group, hf, jm::use::b, 16, 16, jm::layout::ext_intel_packed>;
        using MatC = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;

        const int num_tiles = d_num_tiles[0];
        const int tile_id = static_cast<int>(it.get_group(0));
        if (tile_id >= num_tiles) return;

        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int n0    = (static_cast<int>(it.get_group(1)) * NSG + sg_id) * 16;

        const int le        = d_tile_exp[tile_id];
        const int m0        = d_tile_start[tile_id];
        const int len       = d_tile_len[tile_id];
        const int active_mt = (len + 7) >> 3;

        const int row_n = (n0 + lane < FF_exp) ? (n0 + lane) : (FF_exp - 1);
        const uint8_t* Wg_exp = W_gate + static_cast<size_t>(le) * exp_bytes;
        const uint8_t* Wu_exp = W_up   + static_cast<size_t>(le) * exp_bytes;
        auto gp = [](const hf* p) {
            return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p);
        };
        const hf* Pm = reinterpret_cast<const hf*>(P_in) + static_cast<size_t>(m0) * K;

        MatC tg0, tg1, tg2, tg3;
        auto get_tg = [&](auto idx) -> MatC& {
            constexpr int I = decltype(idx)::value;
            if constexpr (I == 0) return tg0;
            else if constexpr (I == 1) return tg1;
            else if constexpr (I == 2) return tg2;
            else return tg3;
        };
        MatC tu0, tu1;
        auto get_tu = [&](auto idx) -> MatC& {
            if constexpr (decltype(idx)::value == 0) return tu0; else return tu1;
        };

        MatC c0, c1, c2, c3, cz;
        jm::joint_matrix_fill(sg, cz, 0.0f);
        auto get_c = [&](auto idx) -> MatC& {
            constexpr int I = decltype(idx)::value;
            if constexpr (I == 0) return c0;
            else if constexpr (I == 1) return c1;
            else if constexpr (I == 2) return c2;
            else return c3;
        };
        MatB mb;
        jm::joint_matrix_fill(sg, mb, hf(0.0f));

        constexpr bool IS_PLANAR = (WType == GGML_Q4_K_P || WType == GGML_Q5_K_P);
        constexpr bool IS_Q5     = (WType == GGML_Q5_K   || WType == GGML_Q5_K_P);
        constexpr size_t BLK_BYTES = IS_Q5 ? 176 : 144;
        constexpr size_t QOFF      = IS_Q5 ? 48  : 16;
        const int n_blocks = K / 256;
        const size_t b_exp = static_cast<size_t>(FF_exp) * static_cast<size_t>(n_blocks);
        const size_t row_b0 = static_cast<size_t>(row_n) * static_cast<size_t>(n_blocks);

        auto eval_proj = [&](const uint8_t* W_exp, auto& get_tot) {
            for_const<0, MT>([&](auto mt_c) { jm::joint_matrix_fill(sg, get_tot(mt_c), 0.0f); });
            const uint8_t* wrow = W_exp + static_cast<size_t>(row_n) * row_bytes;
            const uint8_t* qs_p = W_exp;
            const uint8_t* qh_p = W_exp + b_exp * 128u;
            const sycl::uint4* hdr_p = reinterpret_cast<const sycl::uint4*>(W_exp + b_exp * (IS_Q5 ? 160u : 128u));

            for (int b = 0; b < n_blocks; ++b) {
                const size_t bid  = row_b0 + static_cast<size_t>(b);
                const uint8_t* blk = wrow + static_cast<size_t>(b) * BLK_BYTES;
                const sycl::uint4 hv = IS_PLANAR ? hdr_p[bid] : *reinterpret_cast<const sycl::uint4*>(blk);
                const float d    = f16_bits_to_f32(static_cast<uint16_t>(hv.x() & 0xFFFFu));
                const float dmin = f16_bits_to_f32(static_cast<uint16_t>(hv.x() >> 16));
                const uint32_t s0 = hv.y(), s1 = hv.z(), s2 = hv.w();

                sycl::uint4 qha, qhb;
                if constexpr (IS_Q5) {
                    const sycl::uint4* qhp = IS_PLANAR
                        ? reinterpret_cast<const sycl::uint4*>(qh_p + bid * 32u)
                        : reinterpret_cast<const sycl::uint4*>(blk + 16);
                    qha = qhp[0]; qhb = qhp[1];
                }

                for (int grp = 0; grp < 4; ++grp) {
                    uint32_t sc0, mn0, sc1, mn1;
                    if (grp < 2) {
                        int sh = grp * 16;
                        sc0 = (s0 >> (sh + 0)) & 63u; mn0 = (s1 >> (sh + 0)) & 63u;
                        sc1 = (s0 >> (sh + 8)) & 63u; mn1 = (s1 >> (sh + 8)) & 63u;
                    } else {
                        int sh = (grp - 2) * 16;
                        uint32_t b0s = (s2 >> (sh + 0)) & 0xFFu, b1s = (s2 >> (sh + 8)) & 0xFFu;
                        sc0 = (b0s & 0xFu) | (((s0 >> (sh + 0)) & 0xC0u) >> 2);
                        mn0 = (b0s >> 4)   | (((s1 >> (sh + 0)) & 0xC0u) >> 2);
                        sc1 = (b1s & 0xFu) | (((s0 >> (sh + 8)) & 0xC0u) >> 2);
                        mn1 = (b1s >> 4)   | (((s1 >> (sh + 8)) & 0xC0u) >> 2);
                    }
                    const float d1 = d * static_cast<float>(sc0), dm1 = dmin * static_cast<float>(mn0);
                    const float d2 = d * static_cast<float>(sc1), dm2 = dmin * static_cast<float>(mn1);
                    const sycl::uint4* qp = IS_PLANAR
                        ? reinterpret_cast<const sycl::uint4*>(qs_p + bid * 128u + grp * 32)
                        : reinterpret_cast<const sycl::uint4*>(blk + QOFF + grp * 32);
                    const sycl::uint4 qa = qp[0], qb = qp[1];

                    for (int sub = 0; sub < 2; ++sub) {
                        const int sh = sub * 4;
                        const int sb = grp * 2 + sub;
                        const int blk32 = b * 8 + sb;
                        const float d_sub  = (sub == 0) ? d1  : d2;
                        const float dm_sub = (sub == 0) ? dm1 : dm2;

                        #pragma unroll
                        for (int step = 0; step < 2; ++step) {
                            const sycl::uint4 qv = (step == 0) ? qa : qb;
                            const uint32_t u[4] = {qv.x(), qv.y(), qv.z(), qv.w()};
                            uint32_t h[4] = {0, 0, 0, 0};
                            if constexpr (IS_Q5) {
                                const sycl::uint4 hqv = (step == 0) ? qha : qhb;
                                h[0] = hqv.x(); h[1] = hqv.y(); h[2] = hqv.z(); h[3] = hqv.w();
                            }
                            hf bv[16];
                            #pragma unroll
                            for (int e = 0; e < 16; ++e) {
                                uint32_t q = (u[e >> 2] >> ((e & 3) * 8 + sh)) & 0xFu;
                                if constexpr (IS_Q5) q |= ((h[e >> 2] >> ((e & 3) * 8 + sb)) & 1u) << 4;
                                bv[e] = static_cast<hf>(static_cast<int>(q));
                            }
                            int ei = 0;
                            jm::joint_matrix_apply(sg, mb, [&](hf& x) { x = bv[ei++]; });

                            const int k_off = blk32 * 32 + step * 16;
                            MatA a0, a1, a2, a3;
                            auto get_a = [&](auto idx) -> MatA& {
                                constexpr int I = decltype(idx)::value;
                                if constexpr (I == 0) return a0;
                                else if constexpr (I == 1) return a1;
                                else if constexpr (I == 2) return a2;
                                else return a3;
                            };
                            for_const<0, MT>([&](auto m_c) {
                                constexpr int I = decltype(m_c)::value;
                                if (I < active_mt)
                                    jm::joint_matrix_load(sg, get_a(m_c), gp(Pm + static_cast<size_t>(I * 8) * K + k_off), K);
                            });
                            for_const<0, MT>([&](auto m_c) {
                                constexpr int I = decltype(m_c)::value;
                                if (I < active_mt) {
                                    MatC& cm = get_c(m_c);
                                    if (step == 0) jm::joint_matrix_mad(sg, cm, get_a(m_c), mb, cz);
                                    else           jm::joint_matrix_mad(sg, cm, get_a(m_c), mb, cm);
                                }
                            });
                        }

                        const float* sx_p = SX_T_in + static_cast<size_t>(blk32) * Mpad + m0;
                        for_const<0, MT>([&](auto m_c) {
                            constexpr int mt = decltype(m_c)::value;
                            if (mt < active_mt) {
                                const float* sp = sx_p + mt * 8;
                                int e = 0;
                                jm::joint_matrix_apply(sg, get_tot(m_c), get_c(m_c), [&](float& x, float& y) {
                                    x = __builtin_fmaf(d_sub, y, __builtin_fmaf(-dm_sub, sp[e++], x));
                                });
                            }
                        });
                    }
                }
            }
        };
        auto gp_slm_base = g_slm.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sg_id) * G_SLM_STRIDE;
        auto up_slm = u_slm.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sg_id) * 128;
        float* g_base_sg = &g_slm[0] + static_cast<size_t>(sg_id) * G_SLM_STRIDE;
        float* u_base = &u_slm[0] + static_cast<size_t>(sg_id) * 128;
        hf* P_down_h = reinterpret_cast<hf*>(P_down);

        if constexpr (MT == 4) {
            // SLM-staged Gate for MT=4 (32 rows/tile): store Gate tiles to g_slm, then reuse tg0..tg3 for Up (0 B spill!)
            eval_proj(Wg_exp, get_tg);
            for_const<0, MT>([&](auto mt_c) {
                constexpr int mt = decltype(mt_c)::value;
                if (mt < active_mt) {
                    jm::joint_matrix_store(sg, get_tg(mt_c), gp_slm_base + static_cast<size_t>(mt) * 128, 16, jm::layout::row_major);
                }
            });
            sycl::group_barrier(sg);
            eval_proj(Wu_exp, get_tg);
        } else {
            eval_proj(Wg_exp, get_tg);
            eval_proj(Wu_exp, get_tu);
        }

        // Epilogue: store gate & up tiles to SLM, compute act*up -> FP16 or bf16_split2 -> P_down, plus optional SX_T_down!
        for_const<0, MT>([&](auto mt_c) {
            constexpr int mt = decltype(mt_c)::value;
            if (mt < active_mt) {
                if constexpr (MT == 4) {
                    jm::joint_matrix_store(sg, get_tg(mt_c), up_slm, 16, jm::layout::row_major);
                } else {
                    jm::joint_matrix_store(sg, get_tg(mt_c), gp_slm_base, 16, jm::layout::row_major);
                    jm::joint_matrix_store(sg, get_tu(mt_c), up_slm, 16, jm::layout::row_major);
                }
                sycl::group_barrier(sg);

                const float* g_base = (MT == 4) ? (g_base_sg + static_cast<size_t>(mt) * 128) : g_base_sg;
                const int m_base = m0 + mt * 8;
                float row_sums[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    float v = 0.0f;
                    if (mt * 8 + e < len) {
                        const float gv = g_base[e * 16 + lane];
                        const float uv = u_base[e * 16 + lane];
                        if constexpr (USE_GEGLU) {
                            constexpr float kSqrt2OverPi = 0.7978845608028654f;
                            v = 0.5f * gv * (1.0f + sycl::tanh(kSqrt2OverPi * (gv + 0.044715f * gv * gv * gv))) * uv;
                        } else {
                            v = (gv / (1.0f + sycl::exp(-gv))) * uv;
                        }
                        const size_t off = static_cast<size_t>(m_base + e) * FF_exp + (n0 + lane);
                        if (down_fp16) {
                            P_down_h[off] = static_cast<hf>(sycl::clamp(v, -65504.0f, 65504.0f));
                        } else {
                            uint16_t a0, a1;
                            bf16_split2(v, a0, a1);
                            P_down[0 * plane_down + off] = sycl::bit_cast<bf>(a0);
                            P_down[1 * plane_down + off] = sycl::bit_cast<bf>(a1);
                        }
                    }
                    row_sums[e] = SX_T_down ? sycl::reduce_over_group(sg, v, sycl::plus<float>()) : 0.0f;
                }
                if (SX_T_down) {
                    // Reuse u_slm[sg_id * 16 + e] to combine even+odd SG pairs into 32-col SX_T_down (preserves g_slm for MT=4!)
                    it.barrier(sycl::access::fence_space::local_space);
                    if (lane < 8) {
                        u_slm[sg_id * 16 + lane] = row_sums[lane];
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    if ((sg_id & 1) == 0 && lane < 8) {
                        if (mt * 8 + lane < len) {
                            const int b32 = n0 >> 5;
                            const float s32 = u_slm[sg_id * 16 + lane] + u_slm[(sg_id + 1) * 16 + lane];
                            SX_T_down[static_cast<size_t>(b32) * Mpad + (m_base + lane)] = s32;
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                } else {
                    sycl::group_barrier(sg);
                }
            }
        });

        // Last tile zeroes padding rows [active_pairs .. active_pairs + M_TILE) so Down XMX loads never see NaN!
        if (tile_id == num_tiles - 1) {
            const int active_pairs = d_num_tiles[1];
            const int pad_end = (active_pairs + M_TILE < Mpad) ? (active_pairs + M_TILE) : Mpad;
            const bf zero_bf = sycl::bit_cast<bf>(uint16_t(0));
            for (int pos = active_pairs; pos < pad_end; ++pos) {
                const size_t off = static_cast<size_t>(pos) * FF_exp + (n0 + lane);
                if (down_fp16) {
                    P_down_h[off] = hf(0.0f);
                } else {
                    P_down[0 * plane_down + off] = zero_bf;
                    P_down[1 * plane_down + off] = zero_bf;
                }
                if (SX_T_down && (sg_id & 1) == 0 && lane == 0) {
                    const int b32 = n0 >> 5;
                    SX_T_down[static_cast<size_t>(b32) * Mpad + pos] = 0.0f;
                }
            }
        }
    }
};

template <uint32_t WType, int MT, bool USE_GEGLU, int NSG_ = 8>
inline void launch_moe_grouped_xmx_gate_up_act(
    sycl::queue& q,
    const uint8_t* W_gate, const uint8_t* W_up,
    const sycl::ext::oneapi::bfloat16* dP_in, const float* dSX_in,
    sycl::ext::oneapi::bfloat16* dP_down, float* dSX_down,
    const MoeGroupPlan& plan,
    int FF_exp, int K, int Mpad,
    bool down_fp16
) {
    using KType = MoeGroupedXmxGateUpActKernel<WType, MT, USE_GEGLU, NSG_>;
    constexpr int NSG = KType::NSG;
    constexpr int SG  = KType::SG;
    const size_t row_bytes  = ggml_row_bytes(WType, K);
    const size_t exp_bytes  = row_bytes * static_cast<size_t>(FF_exp);
    const size_t plane_in   = static_cast<size_t>(Mpad) * K;
    const size_t plane_down = static_cast<size_t>(Mpad) * FF_exp;
    const int gm = plan.max_tiles;
    const int gn = (FF_exp + NSG * 16 - 1) / (NSG * 16);

    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> g_slm(NSG * KType::G_SLM_STRIDE, h);
        sycl::local_accessor<float, 1> u_slm(NSG * 128, h);
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(gm, gn * NSG * SG), sycl::range<2>(1, NSG * SG)),
            KType{
                W_gate, W_up, dP_in, dSX_in, dP_down, dSX_down,
                plan.d_num_tiles, plan.d_tile_exp, plan.d_tile_start, plan.d_tile_len,
                row_bytes, exp_bytes, plane_in, plane_down, FF_exp, K, Mpad, down_fp16, g_slm, u_slm
            }
        );
    }));
}

// Fused Full MoE FFN XMX DPAS (1 Grouping Plan + Fused Gate+Up+Act+SplitX -> Down -> Deterministic Reduce!)
inline void launch_moe_ffn_xmx(
    sycl::queue& q,
    uint32_t w_gu_type, uint32_t w_down_type, bool use_geglu,
    const uint8_t* W_gate, const uint8_t* W_up, const uint8_t* W_down,
    const float* X, const int32_t* exp_ids, const float* exp_wts, float* out,
    int M, int top_k, int FF_exp, int E,
    bool add_to_out = false,
    int exp_lo = 0, int exp_hi = 1 << 30,
    int n_exp_total = 0
) {
    const size_t n_gu_sz = W_up ? static_cast<size_t>(FF_exp) : 2u * static_cast<size_t>(FF_exp);
    const size_t max_k = std::max(static_cast<size_t>(E), static_cast<size_t>(FF_exp));
    const size_t max_rows = std::max(n_gu_sz, static_cast<size_t>(E));
    if (!moe_xmx_launch_dims_ok(M, top_k, max_k, max_rows, exp_lo, exp_hi))
        throw std::invalid_argument("launch_moe_ffn_xmx: unsafe or unsupported launch geometry");
    const int chosen_mt = moe_choose_mt(M, top_k, exp_lo, exp_hi, n_exp_total);
    const int mt = moe_iquant_xmx_mt(w_gu_type, w_down_type, chosen_mt);
    const int m_tile = mt * 8;
    moe_check_mpad_fits(M, top_k, m_tile);   // the selected tile's padding fits int before narrowing
    const int total_pairs = M * top_k;
    const int max_tiles = moe_max_tiles_bound(total_pairs, m_tile, exp_lo, exp_hi);
    const int Mpad = total_pairs + m_tile;

    const bool gu_has_dmin   = (w_gu_type   == GGML_Q4_K || w_gu_type   == GGML_Q5_K || w_gu_type   == GGML_Q4_K_P || w_gu_type   == GGML_Q5_K_P);
    const bool down_has_dmin = (w_down_type == GGML_Q4_K || w_down_type == GGML_Q5_K || w_down_type == GGML_Q4_K_P || w_down_type == GGML_Q5_K_P);
    const bool gu_fp16       = xmx_wtype_uses_fp16(w_gu_type);
    const bool down_fp16     = xmx_wtype_uses_fp16(w_down_type);
    const bool can_fuse_gu_mt4 = (mt == 4) && !use_geglu &&
                                 (w_gu_type == GGML_Q4_K || w_gu_type == GGML_Q5_K) &&
                                 ((FF_exp % 128) == 0);
    const bool can_fuse_gu_xmx = (W_up != nullptr) &&
                                 (w_gu_type == GGML_Q4_K || w_gu_type == GGML_Q5_K || w_gu_type == GGML_Q4_K_P || w_gu_type == GGML_Q5_K_P) &&
                                 (((mt <= 2) && ((FF_exp % 128) == 0)) || can_fuse_gu_mt4);

    const size_t up_off = (static_cast<size_t>(total_pairs) * FF_exp + 15u) & ~size_t(15u);
    const size_t gu_work = W_up ? (up_off + static_cast<size_t>(total_pairs) * FF_exp)
                                : (static_cast<size_t>(total_pairs) * (2 * FF_exp));
    const size_t dn_work = static_cast<size_t>(total_pairs) * E;
    const size_t need_work = can_fuse_gu_xmx ? dn_work : std::max(gu_work, dn_work);

    MoeGroupPlan plan;
    plan.m_tile = m_tile;
    float* d_work = nullptr;
    moe_scratch_pool().acquire(q, max_tiles, total_pairs, need_work, plan, d_work);

    const size_t p_in_elems   = (gu_fp16   ? 1u : 2u) * static_cast<size_t>(Mpad) * static_cast<size_t>(E);
    const size_t p_down_elems = (down_fp16 ? 1u : 2u) * static_cast<size_t>(Mpad) * static_cast<size_t>(FF_exp);
    const size_t need_p = can_fuse_gu_xmx ? (p_in_elems + p_down_elems)
                                          : ((gu_fp16 && down_fp16 ? 1u : 2u) * static_cast<size_t>(Mpad) * max_k);
    const size_t sx_in_elems   = gu_has_dmin   ? (static_cast<size_t>(Mpad) * (static_cast<size_t>(E) / 32u))      : 0u;
    const size_t sx_down_elems = down_has_dmin ? (static_cast<size_t>(Mpad) * (static_cast<size_t>(FF_exp) / 32u)) : 0u;
    const size_t need_sx = can_fuse_gu_xmx ? (sx_in_elems + sx_down_elems)
                                           : ((gu_has_dmin || down_has_dmin) ? (static_cast<size_t>(Mpad) * (max_k / 32u)) : 0u);
    sycl::ext::oneapi::bfloat16* dP = nullptr;
    float* dSX = nullptr;
    xmx_scratch_pool().acquire(q, need_p, need_sx, dP, dSX);

    // 1. Build expert grouping plan ONCE on GPU
    const double active_exp_est = std::min<double>(
        static_cast<double>(exp_hi - exp_lo),
        static_cast<double>(M) * static_cast<double>(top_k)
    );
    const double gu_b = active_exp_est * static_cast<double>(ggml_row_bytes(w_gu_type, E)) * static_cast<double>(2 * FF_exp);
    const double dn_b = active_exp_est * static_cast<double>(ggml_row_bytes(w_down_type, FF_exp)) * static_cast<double>(E);
    prof_set_sub_phase("moe_gate_up", gu_b);
    launch_moe_group_plan(q, exp_ids, M, top_k, exp_lo, exp_hi, m_tile, plan);

    // 2. Gather + 1-part FP16 (or 2-part BF16) of X[M, E] -> P_in
    if (gu_fp16) launch_xmx_split_x_gathered<1>(q, X, plan.d_sorted_tok, plan.d_num_tiles, dP, gu_has_dmin ? dSX : nullptr, Mpad, E);
    else         launch_xmx_split_x_gathered<2>(q, X, plan.d_sorted_tok, plan.d_num_tiles, dP, gu_has_dmin ? dSX : nullptr, Mpad, E);

    sycl::ext::oneapi::bfloat16* dP_down = dP;
    float* dSX_down = down_has_dmin ? dSX : nullptr;

    if (can_fuse_gu_xmx) {
        // 3+4 FUSED: Single-pass Gate+Up+SwiGLU/GeGLU+FP16/BF16 directly into P_down + SX_T_down!
        dP_down  = dP + p_in_elems;
        dSX_down = down_has_dmin ? (dSX + sx_in_elems) : nullptr;
        static const int small_n_nsg = env_int("B70_MOE_SMALL_N_NSG", 4);
        const bool use_nsg4 = (FF_exp <= 256) && ((FF_exp % 64) == 0) && (small_n_nsg == 4);
        auto dispatch_fused = [&](auto tag) {
            constexpr uint32_t T = decltype(tag)::value;
            if (use_geglu) {
                if (mt == 2) launch_moe_grouped_xmx_gate_up_act<T, 2, true, 8>(q, W_gate, W_up, dP, dSX, dP_down, dSX_down, plan, FF_exp, E, Mpad, down_fp16);
                else         launch_moe_grouped_xmx_gate_up_act<T, 1, true, 8>(q, W_gate, W_up, dP, dSX, dP_down, dSX_down, plan, FF_exp, E, Mpad, down_fp16);
            } else {
                if constexpr (T == GGML_Q4_K || T == GGML_Q5_K) {
                    if (mt == 4) {
                        if (use_nsg4) launch_moe_grouped_xmx_gate_up_act<T, 4, false, 4>(q, W_gate, W_up, dP, dSX, dP_down, dSX_down, plan, FF_exp, E, Mpad, down_fp16);
                        else          launch_moe_grouped_xmx_gate_up_act<T, 4, false, 8>(q, W_gate, W_up, dP, dSX, dP_down, dSX_down, plan, FF_exp, E, Mpad, down_fp16);
                        return;
                    }
                    if (use_nsg4) {
                        if (mt == 2) launch_moe_grouped_xmx_gate_up_act<T, 2, false, 4>(q, W_gate, W_up, dP, dSX, dP_down, dSX_down, plan, FF_exp, E, Mpad, down_fp16);
                        else         launch_moe_grouped_xmx_gate_up_act<T, 1, false, 4>(q, W_gate, W_up, dP, dSX, dP_down, dSX_down, plan, FF_exp, E, Mpad, down_fp16);
                        return;
                    }
                }
                if (mt == 2) launch_moe_grouped_xmx_gate_up_act<T, 2, false, 8>(q, W_gate, W_up, dP, dSX, dP_down, dSX_down, plan, FF_exp, E, Mpad, down_fp16);
                else         launch_moe_grouped_xmx_gate_up_act<T, 1, false, 8>(q, W_gate, W_up, dP, dSX, dP_down, dSX_down, plan, FF_exp, E, Mpad, down_fp16);
            }
        };
        if (w_gu_type == GGML_Q4_K)        dispatch_fused(std::integral_constant<uint32_t, GGML_Q4_K>{});
        else if (w_gu_type == GGML_Q5_K)   dispatch_fused(std::integral_constant<uint32_t, GGML_Q5_K>{});
        else if (w_gu_type == GGML_Q4_K_P) dispatch_fused(std::integral_constant<uint32_t, GGML_Q4_K_P>{});
        else                               dispatch_fused(std::integral_constant<uint32_t, GGML_Q5_K_P>{});
    } else {
        // 3. Grouped XMX DPAS Gate + Up -> d_work
        const float* gate_grp = d_work;
        const float* up_grp   = nullptr;
        size_t gu_stride = 0;
        if (!W_up) {
            dispatch_moe_grouped_xmx_gemm(q, w_gu_type, mt, W_gate, dP, dSX, d_work, plan, 2 * FF_exp, E, Mpad);
            up_grp = d_work + FF_exp;
            gu_stride = static_cast<size_t>(2 * FF_exp);
        } else {
            dispatch_moe_grouped_xmx_gemm(q, w_gu_type, mt, W_gate, dP, dSX, d_work,          plan, FF_exp, E, Mpad);
            dispatch_moe_grouped_xmx_gemm(q, w_gu_type, mt, W_up,   dP, dSX, d_work + up_off, plan, FF_exp, E, Mpad);
            up_grp = d_work + up_off;
            gu_stride = static_cast<size_t>(FF_exp);
        }

        // 4. Fused GeGLU/SwiGLU + 1-part FP16 (or 2-part BF16) directly into P_down
        if (down_fp16) {
            if (use_geglu) launch_moe_act_and_split_x<true,  1>(q, gate_grp, up_grp, gu_stride, plan.d_num_tiles, dP, down_has_dmin ? dSX : nullptr, Mpad, FF_exp);
            else           launch_moe_act_and_split_x<false, 1>(q, gate_grp, up_grp, gu_stride, plan.d_num_tiles, dP, down_has_dmin ? dSX : nullptr, Mpad, FF_exp);
        } else {
            if (use_geglu) launch_moe_act_and_split_x<true,  2>(q, gate_grp, up_grp, gu_stride, plan.d_num_tiles, dP, down_has_dmin ? dSX : nullptr, Mpad, FF_exp);
            else           launch_moe_act_and_split_x<false, 2>(q, gate_grp, up_grp, gu_stride, plan.d_num_tiles, dP, down_has_dmin ? dSX : nullptr, Mpad, FF_exp);
        }
    }

    // 5. Grouped XMX DPAS Down -> d_work[active_pairs, E]
    prof_set_sub_phase("moe_down", dn_b);
    dispatch_moe_grouped_xmx_gemm(q, w_down_type, mt, W_down, dP_down, dSX_down, d_work, plan, E, FF_exp, Mpad);

    // 6. Deterministic zero-atomic weighted reduce in strict ascending k=0..top_k-1 order!
    launch_moe_weighted_reduce(q, d_work, plan.d_slot_to_pos, exp_wts, out, M, top_k, E, add_to_out);
}

// Grouped MoE XeBit4 XMX DPAS Prefill (M >= 8, 0 B spill at grf_size<128>!)
// 1 Grouping Plan + FWHT(X) -> Gather FP16 -> XMX GateUp -> Fused SwiGLU+FWHT+FP16 -> XMX Down -> Deterministic Reduce!
inline void launch_moe_ffn_xebit4_xmx(
    sycl::queue& q,
    const uint8_t* W_gu, const uint8_t* W_down,
    const float* X, const int32_t* exp_ids, const float* exp_wts, float* out,
    int M, int top_k, int FF_exp, int E,
    bool add_to_out = false,
    int exp_lo = 0, int exp_hi = 1 << 30,
    int n_exp_total = 0,
    bool reuse_rot_f16 = false
) {
    if (E <= 0 || FF_exp <= 0 || FF_exp > std::numeric_limits<int>::max() / 2)
        throw std::invalid_argument("launch_moe_ffn_xebit4_xmx: invalid E or FF_exp");
    const size_t max_k_check = static_cast<size_t>(std::max(E, FF_exp));
    const size_t max_rows_check = static_cast<size_t>(std::max(2 * FF_exp, E));
    if (!moe_xmx_launch_dims_ok(M, top_k, max_k_check, max_rows_check, exp_lo, exp_hi, n_exp_total))
        throw std::invalid_argument("launch_moe_ffn_xebit4_xmx: unsafe or unsupported launch geometry");
    const int n_exp_local = (exp_hi > exp_lo && (exp_hi - exp_lo) <= B70_MOE_MAX_EXP) ? (exp_hi - exp_lo) : 128;
    const int n_exp_est = (n_exp_total > 0) ? n_exp_total : n_exp_local;
    const int avg_tok_exp = static_cast<int>((static_cast<int64_t>(M) * static_cast<int64_t>(top_k)) / (n_exp_est > 0 ? n_exp_est : 1));
    static const int forced_xe_mt = env_int("B70_XEBIT4_MOE_MT", 0);
    static const int nt2_mode = env_int("B70_XEBIT4_XMX_NT2", 2); // 0=off, 1=MT4+NT2, 2=MT8+NT2(avg>=32)
    const int mt = (forced_xe_mt == 1 || forced_xe_mt == 2 || forced_xe_mt == 4 || forced_xe_mt == 8)
        ? forced_xe_mt
        : ((avg_tok_exp >= 32) ? 8
           : ((nt2_mode >= 1 && avg_tok_exp >= 16) ? 4 : moe_choose_mt(M, top_k, exp_lo, exp_hi, n_exp_total)));
    const int m_tile = mt * 8;
    moe_check_mpad_fits(M, top_k, m_tile);   // the selected tile's padding fits int before narrowing
    const int total_pairs = M * top_k;
    const int max_tiles = moe_max_tiles_bound(total_pairs, m_tile, exp_lo, exp_hi);
    const int Mpad = total_pairs + m_tile;

    const size_t gu_work = static_cast<size_t>(Mpad) * static_cast<size_t>(2 * FF_exp);
    const size_t dn_work = static_cast<size_t>(Mpad) * static_cast<size_t>(E);
    const size_t need_work = std::max(gu_work, dn_work);

    MoeGroupPlan plan;
    plan.m_tile = m_tile;
    float* d_work = nullptr;
    moe_scratch_pool().acquire(q, max_tiles, total_pairs, need_work, plan, d_work);

    const size_t max_k = static_cast<size_t>(std::max(E, FF_exp));
    const size_t need_p = static_cast<size_t>(Mpad) * max_k;
    sycl::ext::oneapi::bfloat16* dP = nullptr;
    float* dSX = nullptr;
    xmx_scratch_pool().acquire(q, need_p, 0, dP, dSX);
    sycl::half* dPh = reinterpret_cast<sycl::half*>(dP);

    const XeBit4PtrMeta meta_gu = XeBit4MetaRegistry::instance().get(W_gu, E);
    const XeBit4PtrMeta meta_dn = XeBit4MetaRegistry::instance().get(W_down, FF_exp);
    const double active_exp_est = std::min<double>(
        static_cast<double>(exp_hi - exp_lo),
        static_cast<double>(M) * static_cast<double>(top_k)
    );
    const double gu_b = active_exp_est * static_cast<double>(xebit4_expert_bytes(2 * FF_exp, E));
    const double dn_b = active_exp_est * static_cast<double>(xebit4_expert_bytes(E, FF_exp));

    prof_set_sub_phase("moe_gate_up", gu_b);
    launch_moe_group_plan(q, exp_ids, M, top_k, exp_lo, exp_hi, m_tile, plan);

    if (reuse_rot_f16 && (E % 64) == 0) {
        const int Mpad_rot = xebit4_xmx_mpad(M);
        const sycl::half* P_rot = xebit4_scratch_pool().acquire_rot_f16(q, static_cast<size_t>(Mpad_rot) * static_cast<size_t>(E));
        launch_xebit4_gather_f16(q, P_rot, plan.d_sorted_tok, plan.d_num_tiles, dPh, Mpad, E);
    } else {
        float* d_x_rot = xebit4_scratch_pool().acquire_rot_f32(q, static_cast<size_t>(M) * static_cast<size_t>(E));
        launch_xebit4_fwht_f32(q, xebit4_scratch_pool(), kernel_plan::xebit4_plan(), X, d_x_rot, M, E, meta_gu);
        launch_xmx_split_x_gathered<1>(q, d_x_rot, plan.d_sorted_tok, plan.d_num_tiles, dP, nullptr, Mpad, E);
    }

    auto run_grouped = [&](const uint8_t* W, int N_w, int K_w) {
        const size_t eb = xebit4_expert_bytes(N_w, K_w);
        const size_t uo = xebit4_u_offset(N_w, K_w);
        const size_t doff = xebit4_d_offset(N_w, K_w);
        if (nt2_mode >= 1 && mt == 4 && (N_w % 128) == 0) {
            constexpr int NSG = MoeGroupedXmxXeBit4Nt2Kernel::NSG;
            const int gn = N_w / (NSG * MoeGroupedXmxXeBit4Nt2Kernel::BN_SG);
            prof_emit(q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> c_slm(NSG * 128, h);
                h.parallel_for(
                    sycl::nd_range<2>({static_cast<size_t>(plan.max_tiles) * NSG, static_cast<size_t>(gn) * 16u}, {NSG, 16}),
                    MoeGroupedXmxXeBit4Nt2Kernel{W, dPh, d_work, plan.d_num_tiles, plan.d_tile_exp,
                                                 plan.d_tile_start, plan.d_tile_len, eb, uo, doff, N_w, K_w, c_slm});
            }));
            return;
        }
        constexpr int NSG = 8;
        const int gn = (N_w + NSG * 16 - 1) / (NSG * 16);
        auto launch_mt = [&](auto mt_tag) {
            constexpr int MT_C = decltype(mt_tag)::value;
            prof_emit(q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> c_slm(NSG * 128, h);
                h.parallel_for(
                    sycl::nd_range<2>({static_cast<size_t>(plan.max_tiles) * NSG, static_cast<size_t>(gn) * 16u}, {NSG, 16}),
                    MoeGroupedXmxXeBit4Kernel<MT_C>{W, dPh, d_work, plan.d_num_tiles, plan.d_tile_exp,
                                                    plan.d_tile_start, plan.d_tile_len, eb, uo, doff, N_w, K_w, c_slm});
            }));
        };
        if (mt == 8)      launch_mt(std::integral_constant<int, 8>{});
        else if (mt == 4) launch_mt(std::integral_constant<int, 4>{});
        else if (mt == 2) launch_mt(std::integral_constant<int, 2>{});
        else              launch_mt(std::integral_constant<int, 1>{});
    };

    run_grouped(W_gu, 2 * FF_exp, E);

    // Fused SwiGLU + Block-128/64 Signed FWHT + FP16 directly into dPh!
    {
        const int blk = (meta_dn.had_block == 64 || (FF_exp % 128 != 0)) ? 64 : 128;
        const int n_blks_k = FF_exp / blk;
        const int total = Mpad * n_blks_k;
        const int wg = 8; // Keep ESIMD WG<=8 to avoid Intel NEO IOH per-thread payload rwlock_wrlock cliff!
        const int glob = ((total + wg - 1) / wg) * wg;
        const int8_t* d_signs_dn = xebit4_scratch_pool().get_signs(
            q, meta_dn.had_seed, meta_dn.had_k_global > 0 ? meta_dn.had_k_global : FF_exp);
        if (blk == 128) {
            prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg),
                MoeSwigluFwhtF16EsimdKernel<128>{d_work, d_signs_dn, plan.d_num_tiles, dPh, Mpad, FF_exp, n_blks_k, meta_dn.had_k_off}));
        } else {
            prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg),
                MoeSwigluFwhtF16EsimdKernel<64>{d_work, d_signs_dn, plan.d_num_tiles, dPh, Mpad, FF_exp, n_blks_k, meta_dn.had_k_off}));
        }
    }

    prof_set_sub_phase("moe_down", dn_b);
    run_grouped(W_down, E, FF_exp);

    launch_moe_weighted_reduce(q, d_work, plan.d_slot_to_pos, exp_wts, out, M, top_k, E, add_to_out);
}

// -----------------------------------------------------------------------------
// 5c. Shared-Expert Deduplicated Grouped Small-M MoE GEMV (M in {2, 3, 4}, ZERO Host Sync!)
//     Reads every active expert's Q4_K / Q5_K / Q8_0 weights EXACTLY ONCE across all 1..M
//     tokens that routed to it in a single GPU pass (0 B spill / 0 B private at grf_size<128>).
// -----------------------------------------------------------------------------
inline bool moe_small_m_type_supported(uint32_t wtype, int K) {
    if (wtype == GGML_Q2_K || wtype == GGML_Q3_K || wtype == GGML_Q4_K || wtype == GGML_Q5_K || wtype == GGML_Q6_K ||
        wtype == GGML_Q4_K_P || wtype == GGML_Q5_K_P || wtype == GGML_Q6_K_P) return (K % 256) == 0;
    if (wtype == GGML_Q8_0) return (K % 32) == 0;
    if (wtype == GGML_BF16) return (K % 16) == 0;
    return false;
}

inline void launch_moe_dedup_small_m(
    sycl::queue& q,
    const int32_t* exp_ids,
    int M, int top_k,
    int exp_lo, int exp_hi,
    int32_t* d_n_unique,
    int32_t* d_u_exp,
    int32_t* d_u_cnt,
    int32_t* d_u_tok,
    int32_t* d_u_slot
) {
    const int total_pairs = M * top_k; // <= 64
    constexpr int MAX_P = 64;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int32_t, 1> u_exp(MAX_P, h);
        sycl::local_accessor<int32_t, 1> u_cnt(MAX_P, h);
        sycl::local_accessor<int32_t, 1> u_tok(MAX_P * 4, h);
        sycl::local_accessor<int32_t, 1> u_slot(MAX_P * 4, h);
        h.parallel_for(
            sycl::nd_range<1>(B70_SG, B70_SG),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(B70_SG)]] {
                auto sg = it.get_sub_group();
                const int lane = static_cast<int>(sg.get_local_linear_id());
                int U = 0;
                for (int s = 0; s < total_pairs; ++s) {
                    const int eid = exp_ids[s];
                    if (eid < exp_lo || eid >= exp_hi) continue;
                    const int le = eid - exp_lo;
                    int match = MAX_P;
                    for (int base = 0; base < U; base += B70_SG) {
                        const int u = base + lane;
                        if (u < U && u_exp[u] == le && u_cnt[u] < 4) match = u;
                    }
                    const int found = sycl::reduce_over_group(sg, match, sycl::minimum<int>());
                    if (found < MAX_P) {
                        if (lane == 0) {
                            const int c = u_cnt[found]++;
                            u_tok[found * 4 + c]  = s / top_k;
                            u_slot[found * 4 + c] = s;
                        }
                    } else {
                        if (lane == 0) {
                            u_exp[U] = le;
                            u_cnt[U] = 1;
                            u_tok[U * 4]  = s / top_k;
                            u_slot[U * 4] = s;
                        }
                        ++U;
                    }
                    sycl::group_barrier(sg);
                }
                if (lane == 0) d_n_unique[0] = U;
                for (int u = lane; u < U; u += B70_SG) {
                    d_u_exp[u] = u_exp[u];
                    const int c = u_cnt[u];
                    d_u_cnt[u] = c;
                    for (int i = 0; i < c; ++i) {
                        d_u_tok[u * 4 + i]  = u_tok[u * 4 + i];
                        d_u_slot[u * 4 + i] = u_slot[u * 4 + i];
                    }
                }
            }
        );
    }));
}

// Fused Weight-Once Grouped Small-M Gate+Up+Act Kernel (grf_size<128>, 0 B spill!)
// For Q4_K / Q5_K / Q8_0: processes R=2 rows/SG and fuses Gate & Up into ONE K-loop (4x less X traffic!).
template <uint32_t WType, bool USE_GEGLU>
struct MoeGroupedSmallMGateUpKernel {
    static constexpr int WG_SG = 8;
    // Fused Gate+Up already processes 2 rows (gate+up) per SG; R=1 for Q4_K/Q5_K keeps 0 B spill at grf_size<128>!
    static constexpr int R = (WType == GGML_Q8_0) ? 2 : 1;
    const uint8_t* W_gate;
    const uint8_t* W_up;
    const float* X;
    const int32_t* d_n_unique;
    const int32_t* d_u_exp;
    const int32_t* d_u_cnt;
    const int32_t* d_u_tok;
    const int32_t* d_u_slot;
    float* act_out;
    size_t rb, exp_bytes_gate, exp_bytes_up;
    int FF_exp, K;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    static inline float act_mul(float gv, float uv) {
        float a;
        if constexpr (USE_GEGLU) {
            constexpr float kSqrt2OverPi = 0.7978845608028654f;
            a = 0.5f * gv * (1.0f + sycl::tanh(kSqrt2OverPi * (gv + 0.044715f * gv * gv * gv)));
        } else {
            a = gv / (1.0f + sycl::exp(-gv));
        }
        return a * uv;
    }

    template <int CNT>
    inline void run_fused_k45(
        sycl::sub_group sg, int lane, int row0,
        const uint8_t* g0_r, const uint8_t* u0_r,
        const float* x0, const float* x1, const float* x2, const float* x3,
        int s0, int s1, int s2, int s3
    ) const {
        const int nb = K / 256;
        const int grp2 = lane >> 3;
        const int l4   = (lane & 7) * 4;
        const int sh   = grp2 * 16;
        constexpr size_t BLK_BYTES = (WType == GGML_Q4_K) ? 144 : 176;
        constexpr size_t QOFF      = (WType == GGML_Q4_K) ? 16  : 48;

        float ag0[CNT], au0[CNT];
        #pragma unroll
        for (int c = 0; c < CNT; ++c) { ag0[c] = 0.0f; au0[c] = 0.0f; }

        const float* xp_arr[4] = {x0, x1, x2, x3};
        const int s_arr[4] = {s0, s1, s2, s3};

        for (int b = 0; b < nb; ++b) {
            const int k_base = b * 256;
            const int off0 = k_base + grp2 * 64 + l4;
            const int off1 = k_base + (2 + grp2) * 64 + l4;
            const size_t boff = static_cast<size_t>(b) * BLK_BYTES;

            if constexpr (CNT == 1) {
                const sycl::float4 xl0 = *reinterpret_cast<const sycl::float4*>(x0 + off0);
                const sycl::float4 xh0 = *reinterpret_cast<const sycl::float4*>(x0 + off0 + 32);
                const sycl::float4 xl1 = *reinterpret_cast<const sycl::float4*>(x0 + off1);
                const sycl::float4 xh1 = *reinterpret_cast<const sycl::float4*>(x0 + off1 + 32);
                const float xl0_s = xl0.x() + xl0.y() + xl0.z() + xl0.w();
                const float xh0_s = xh0.x() + xh0.y() + xh0.z() + xh0.w();
                const float xl1_s = xl1.x() + xl1.y() + xl1.z() + xl1.w();
                const float xh1_s = xh1.x() + xh1.y() + xh1.z() + xh1.w();
                auto eval1 = [&](const uint8_t* blk, float& dst) {
                    const sycl::uint4 hdr = *reinterpret_cast<const sycl::uint4*>(blk);
                    const uint32_t h0 = hdr.x(), s0_ = hdr.y(), s1_ = hdr.z(), s2_ = hdr.w();
                    const float d    = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
                    const float dmin = f16_bits_to_f32(static_cast<uint16_t>(h0 >> 16));
                    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(blk + QOFF);
                    uint32_t hv = 0;
                    if constexpr (WType == GGML_Q5_K) hv = reinterpret_cast<const uint32_t*>(blk + 16)[lane & 7];
                    {
                        const float d1  = d    * static_cast<float>((s0_ >> (sh + 0)) & 63u);
                        const float dm1 = dmin * static_cast<float>((s1_ >> (sh + 0)) & 63u);
                        const float d2  = d    * static_cast<float>((s0_ >> (sh + 8)) & 63u);
                        const float dm2 = dmin * static_cast<float>((s1_ >> (sh + 8)) & 63u);
                        const uint32_t qv = q32[lane];
                        const uint32_t u1 = 1u << (grp2 * 2), u2 = 2u << (grp2 * 2);
                        auto ql = [&](int i) -> float { uint32_t by = (qv >> (i * 8)) & 0xFu; if constexpr (WType == GGML_Q5_K) by += (((hv >> (i * 8)) & u1) ? 16u : 0u); return static_cast<float>(by); };
                        auto qh = [&](int i) -> float { uint32_t by = (qv >> (i * 8 + 4)) & 0xFu; if constexpr (WType == GGML_Q5_K) by += (((hv >> (i * 8)) & u2) ? 16u : 0u); return static_cast<float>(by); };
                        const float sl = mac(mac(mac(ql(0) * xl0.x(), ql(1), xl0.y()), ql(2), xl0.z()), ql(3), xl0.w());
                        const float sha = mac(mac(mac(qh(0) * xh0.x(), qh(1), xh0.y()), qh(2), xh0.z()), qh(3), xh0.w());
                        dst = mac(mac(mac(mac(dst, d1, sl), -dm1, xl0_s), d2, sha), -dm2, xh0_s);
                    }
                    {
                        const uint32_t b_lo0 = (s2_ >> (sh + 0)) & 0xFFu, b_lo1 = (s2_ >> (sh + 8)) & 0xFFu;
                        const float d1  = d    * static_cast<float>((b_lo0 & 0xFu) | (((s0_ >> (sh + 0)) & 0xC0u) >> 2));
                        const float dm1 = dmin * static_cast<float>((b_lo0 >> 4)   | (((s1_ >> (sh + 0)) & 0xC0u) >> 2));
                        const float d2  = d    * static_cast<float>((b_lo1 & 0xFu) | (((s0_ >> (sh + 8)) & 0xC0u) >> 2));
                        const float dm2 = dmin * static_cast<float>((b_lo1 >> 4)   | (((s1_ >> (sh + 8)) & 0xC0u) >> 2));
                        const uint32_t qv = q32[16 + lane];
                        const uint32_t u1 = 1u << ((2 + grp2) * 2), u2 = 2u << ((2 + grp2) * 2);
                        auto ql = [&](int i) -> float { uint32_t by = (qv >> (i * 8)) & 0xFu; if constexpr (WType == GGML_Q5_K) by += (((hv >> (i * 8)) & u1) ? 16u : 0u); return static_cast<float>(by); };
                        auto qh = [&](int i) -> float { uint32_t by = (qv >> (i * 8 + 4)) & 0xFu; if constexpr (WType == GGML_Q5_K) by += (((hv >> (i * 8)) & u2) ? 16u : 0u); return static_cast<float>(by); };
                        const float sl = mac(mac(mac(ql(0) * xl1.x(), ql(1), xl1.y()), ql(2), xl1.z()), ql(3), xl1.w());
                        const float sha = mac(mac(mac(qh(0) * xh1.x(), qh(1), xh1.y()), qh(2), xh1.z()), qh(3), xh1.w());
                        dst = mac(mac(mac(mac(dst, d1, sl), -dm1, xl1_s), d2, sha), -dm2, xh1_s);
                    }
                };
                eval1(g0_r + boff, ag0[0]);
                eval1(u0_r + boff, au0[0]);
            } else {
                auto eval_multi = [&](const uint8_t* blk, float (&dst)[CNT]) {
                    const sycl::uint4 hdr = *reinterpret_cast<const sycl::uint4*>(blk);
                    const uint32_t h0 = hdr.x(), s0_ = hdr.y(), s1_ = hdr.z(), s2_ = hdr.w();
                    const float d    = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
                    const float dmin = f16_bits_to_f32(static_cast<uint16_t>(h0 >> 16));
                    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(blk + QOFF);
                    uint32_t hv = 0;
                    if constexpr (WType == GGML_Q5_K) hv = reinterpret_cast<const uint32_t*>(blk + 16)[lane & 7];
                    {
                        const uint32_t qv = q32[lane];
                        const uint32_t u1 = 1u << (grp2 * 2), u2 = 2u << (grp2 * 2);
                        auto ql = [&](int i) -> float { uint32_t by = (qv >> (i * 8)) & 0xFu; if constexpr (WType == GGML_Q5_K) by += (((hv >> (i * 8)) & u1) ? 16u : 0u); return static_cast<float>(by); };
                        auto qh = [&](int i) -> float { uint32_t by = (qv >> (i * 8 + 4)) & 0xFu; if constexpr (WType == GGML_Q5_K) by += (((hv >> (i * 8)) & u2) ? 16u : 0u); return static_cast<float>(by); };
                        {
                            const float d1  = d    * static_cast<float>((s0_ >> (sh + 0)) & 63u);
                            const float dm1 = dmin * static_cast<float>((s1_ >> (sh + 0)) & 63u);
                            const float wl0 = ql(0), wl1 = ql(1), wl2 = ql(2), wl3 = ql(3);
                            #pragma unroll
                            for (int c = 0; c < CNT; ++c) {
                                const sycl::float4 xl = *reinterpret_cast<const sycl::float4*>(xp_arr[c] + off0);
                                const float sl   = mac(mac(mac(wl0 * xl.x(), wl1, xl.y()), wl2, xl.z()), wl3, xl.w());
                                const float xl_s = xl.x() + xl.y() + xl.z() + xl.w();
                                dst[c] = mac(mac(dst[c], d1, sl), -dm1, xl_s);
                            }
                        }
                        {
                            const float d2  = d    * static_cast<float>((s0_ >> (sh + 8)) & 63u);
                            const float dm2 = dmin * static_cast<float>((s1_ >> (sh + 8)) & 63u);
                            const float wh0 = qh(0), wh1 = qh(1), wh2 = qh(2), wh3 = qh(3);
                            #pragma unroll
                            for (int c = 0; c < CNT; ++c) {
                                const sycl::float4 xh = *reinterpret_cast<const sycl::float4*>(xp_arr[c] + off0 + 32);
                                const float sha  = mac(mac(mac(wh0 * xh.x(), wh1, xh.y()), wh2, xh.z()), wh3, xh.w());
                                const float xh_s = xh.x() + xh.y() + xh.z() + xh.w();
                                dst[c] = mac(mac(dst[c], d2, sha), -dm2, xh_s);
                            }
                        }
                    }
                    {
                        const uint32_t qv = q32[16 + lane];
                        const uint32_t u1 = 1u << ((2 + grp2) * 2), u2 = 2u << ((2 + grp2) * 2);
                        auto ql = [&](int i) -> float { uint32_t by = (qv >> (i * 8)) & 0xFu; if constexpr (WType == GGML_Q5_K) by += (((hv >> (i * 8)) & u1) ? 16u : 0u); return static_cast<float>(by); };
                        auto qh = [&](int i) -> float { uint32_t by = (qv >> (i * 8 + 4)) & 0xFu; if constexpr (WType == GGML_Q5_K) by += (((hv >> (i * 8)) & u2) ? 16u : 0u); return static_cast<float>(by); };
                        {
                            const uint32_t b_lo0 = (s2_ >> (sh + 0)) & 0xFFu;
                            const float d1  = d    * static_cast<float>((b_lo0 & 0xFu) | (((s0_ >> (sh + 0)) & 0xC0u) >> 2));
                            const float dm1 = dmin * static_cast<float>((b_lo0 >> 4)   | (((s1_ >> (sh + 0)) & 0xC0u) >> 2));
                            const float wl0 = ql(0), wl1 = ql(1), wl2 = ql(2), wl3 = ql(3);
                            #pragma unroll
                            for (int c = 0; c < CNT; ++c) {
                                const sycl::float4 xl = *reinterpret_cast<const sycl::float4*>(xp_arr[c] + off1);
                                const float sl   = mac(mac(mac(wl0 * xl.x(), wl1, xl.y()), wl2, xl.z()), wl3, xl.w());
                                const float xl_s = xl.x() + xl.y() + xl.z() + xl.w();
                                dst[c] = mac(mac(dst[c], d1, sl), -dm1, xl_s);
                            }
                        }
                        {
                            const uint32_t b_lo1 = (s2_ >> (sh + 8)) & 0xFFu;
                            const float d2  = d    * static_cast<float>((b_lo1 & 0xFu) | (((s0_ >> (sh + 8)) & 0xC0u) >> 2));
                            const float dm2 = dmin * static_cast<float>((b_lo1 >> 4)   | (((s1_ >> (sh + 8)) & 0xC0u) >> 2));
                            const float wh0 = qh(0), wh1 = qh(1), wh2 = qh(2), wh3 = qh(3);
                            #pragma unroll
                            for (int c = 0; c < CNT; ++c) {
                                const sycl::float4 xh = *reinterpret_cast<const sycl::float4*>(xp_arr[c] + off1 + 32);
                                const float sha  = mac(mac(mac(wh0 * xh.x(), wh1, xh.y()), wh2, xh.z()), wh3, xh.w());
                                const float xh_s = xh.x() + xh.y() + xh.z() + xh.w();
                                dst[c] = mac(mac(dst[c], d2, sha), -dm2, xh_s);
                            }
                        }
                    }
                };
                eval_multi(g0_r + boff, ag0);
                eval_multi(u0_r + boff, au0);
            }
        }

        #pragma unroll
        for (int c = 0; c < CNT; ++c) {
            const float gv0 = sycl::reduce_over_group(sg, ag0[c], sycl::plus<float>());
            const float uv0 = sycl::reduce_over_group(sg, au0[c], sycl::plus<float>());
            if (lane == 0) {
                const size_t base = static_cast<size_t>(s_arr[c]) * FF_exp;
                act_out[base + row0] = act_mul(gv0, uv0);
            }
        }
    }

    void operator()(sycl::nd_item<2> it) const {
        const int u = static_cast<int>(it.get_group(0));
        if (u >= d_n_unique[0]) return;

        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int row0  = (static_cast<int>(it.get_group(1)) * WG_SG + sg_id) * R;
        if (row0 >= FF_exp) return;

        const int le  = d_u_exp[u];
        const int cnt = d_u_cnt[u]; // uniform 1..4 across WG!

        const int s0 = d_u_slot[u * 4 + 0];
        const int s1 = (cnt > 1) ? d_u_slot[u * 4 + 1] : s0;
        const int s2 = (cnt > 2) ? d_u_slot[u * 4 + 2] : s0;
        const int s3 = (cnt > 3) ? d_u_slot[u * 4 + 3] : s0;
        const float* x0 = X + static_cast<size_t>(d_u_tok[u * 4 + 0]) * K;
        const float* x1 = (cnt > 1) ? (X + static_cast<size_t>(d_u_tok[u * 4 + 1]) * K) : x0;
        const float* x2 = (cnt > 2) ? (X + static_cast<size_t>(d_u_tok[u * 4 + 2]) * K) : x0;
        const float* x3 = (cnt > 3) ? (X + static_cast<size_t>(d_u_tok[u * 4 + 3]) * K) : x0;

        const uint8_t* g_exp = W_gate + static_cast<size_t>(le) * exp_bytes_gate;
        const uint8_t* u_exp = W_up
            ? (W_up   + static_cast<size_t>(le) * exp_bytes_up)
            : (W_gate + static_cast<size_t>(le) * exp_bytes_gate + static_cast<size_t>(FF_exp) * rb);

        if constexpr (WType == GGML_Q4_K_P || WType == GGML_Q5_K_P || WType == GGML_Q6_K_P) {
            const int nb = K / 256;
            const size_t n_g_exp = static_cast<size_t>(W_up ? FF_exp : (2 * FF_exp));
            const size_t b_exp = n_g_exp * static_cast<size_t>(nb);
            const uint8_t* u_base = W_up ? (W_up + static_cast<size_t>(le) * exp_bytes_up) : g_exp;
            const int u_row = W_up ? row0 : (FF_exp + row0);
            const size_t rb_g = static_cast<size_t>(row0)  * static_cast<size_t>(nb);
            const size_t rb_u = static_cast<size_t>(u_row) * static_cast<size_t>(nb);
            const int sp_all[4] = {s0, s1, s2, s3};
            auto run_planar_cnt = [&](auto cnt_tag) {
                constexpr int CNT = decltype(cnt_tag)::value;
                const float* xp_all[4] = {x0, x1, x2, x3};
                const float* xp[CNT];
                #pragma unroll
                for (int c = 0; c < CNT; ++c) xp[c] = xp_all[c];
                float ag[CNT], au[CNT];
                #pragma unroll
                for (int c = 0; c < CNT; ++c) { ag[c] = 0.0f; au[c] = 0.0f; }
                if constexpr (WType == GGML_Q6_K_P) {
                    dot_q6kp_row_multi<CNT>(lane,
                        g_exp + rb_g * 128u, g_exp + b_exp * 128u + rb_g * 64u,
                        reinterpret_cast<const int8_t*>(g_exp + b_exp * 192u + rb_g * 16u),
                        reinterpret_cast<const uint16_t*>(g_exp + b_exp * 208u) + rb_g, nb, xp, ag);
                    dot_q6kp_row_multi<CNT>(lane,
                        u_base + rb_u * 128u, u_base + b_exp * 128u + rb_u * 64u,
                        reinterpret_cast<const int8_t*>(u_base + b_exp * 192u + rb_u * 16u),
                        reinterpret_cast<const uint16_t*>(u_base + b_exp * 208u) + rb_u, nb, xp, au);
                } else {
                    // Fused gate+up single K-loop for Q4_K_P / Q5_K_P: loads X[0..CNT-1] ONCE per block b + branchless 64B qs!
                    constexpr bool IS_Q5 = (WType == GGML_Q5_K_P);
                    const size_t hdr_off = b_exp * (IS_Q5 ? 160u : 128u);
                    const uint8_t* g_qs = g_exp;
                    const uint8_t* g_qh = IS_Q5 ? (g_exp + b_exp * 128u) : nullptr;
                    const sycl::uint4* g_hdr = reinterpret_cast<const sycl::uint4*>(g_exp + hdr_off);
                    const uint8_t* u_qs = u_base;
                    const uint8_t* u_qh = IS_Q5 ? (u_base + b_exp * 128u) : nullptr;
                    const sycl::uint4* u_hdr = reinterpret_cast<const sycl::uint4*>(u_base + hdr_off);
                    const int grp2 = lane >> 3;
                    const int l4   = (lane & 7) * 4;
                    const int sh   = grp2 * 16;

                    for (int b = 0; b < nb; ++b) {
                        const int k_base = b * 256;
                        const int off0 = k_base + grp2 * 64 + l4;
                        const int off1 = k_base + (2 + grp2) * 64 + l4;
                        const size_t bg = rb_g + static_cast<size_t>(b);
                        const size_t bu = rb_u + static_cast<size_t>(b);

                        if constexpr (CNT == 1) {
                            const sycl::float4 xl0 = *reinterpret_cast<const sycl::float4*>(xp[0] + off0);
                            const sycl::float4 xh0 = *reinterpret_cast<const sycl::float4*>(xp[0] + off0 + 32);
                            const sycl::float4 xl1 = *reinterpret_cast<const sycl::float4*>(xp[0] + off1);
                            const sycl::float4 xh1 = *reinterpret_cast<const sycl::float4*>(xp[0] + off1 + 32);
                            const float xl0_s = xl0.x() + xl0.y() + xl0.z() + xl0.w();
                            const float xh0_s = xh0.x() + xh0.y() + xh0.z() + xh0.w();
                            const float xl1_s = xl1.x() + xl1.y() + xl1.z() + xl1.w();
                            const float xh1_s = xh1.x() + xh1.y() + xh1.z() + xh1.w();
                            auto eval1p = [&](const uint8_t* qs_p, const uint8_t* qh_p, const sycl::uint4* hdr_p, size_t bid, float& dst) {
                                const sycl::uint4 hdr = hdr_p[bid];
                                const uint32_t h0 = hdr.x(), s0_ = hdr.y(), s1_ = hdr.z(), s2_ = hdr.w();
                                const float d    = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
                                const float dmin = f16_bits_to_f32(static_cast<uint16_t>(h0 >> 16));
                                const uint32_t* q32 = reinterpret_cast<const uint32_t*>(qs_p + bid * 128u);
                                uint32_t hv = 0;
                                if constexpr (IS_Q5) hv = reinterpret_cast<const uint32_t*>(qh_p + bid * 32u)[lane & 7];
                                {
                                    const float d1  = d    * static_cast<float>((s0_ >> (sh + 0)) & 63u);
                                    const float dm1 = dmin * static_cast<float>((s1_ >> (sh + 0)) & 63u);
                                    const float d2  = d    * static_cast<float>((s0_ >> (sh + 8)) & 63u);
                                    const float dm2 = dmin * static_cast<float>((s1_ >> (sh + 8)) & 63u);
                                    const uint32_t qv = q32[lane];
                                    const uint32_t u1 = 1u << (grp2 * 2), u2 = 2u << (grp2 * 2);
                                    auto ql = [&](int i) -> float { uint32_t by = (qv >> (i * 8)) & 0xFu; if constexpr (IS_Q5) by += (((hv >> (i * 8)) & u1) ? 16u : 0u); return static_cast<float>(by); };
                                    auto qh = [&](int i) -> float { uint32_t by = (qv >> (i * 8 + 4)) & 0xFu; if constexpr (IS_Q5) by += (((hv >> (i * 8)) & u2) ? 16u : 0u); return static_cast<float>(by); };
                                    const float sl  = mac(mac(mac(ql(0) * xl0.x(), ql(1), xl0.y()), ql(2), xl0.z()), ql(3), xl0.w());
                                    const float sha = mac(mac(mac(qh(0) * xh0.x(), qh(1), xh0.y()), qh(2), xh0.z()), qh(3), xh0.w());
                                    dst = mac(mac(mac(mac(dst, d1, sl), -dm1, xl0_s), d2, sha), -dm2, xh0_s);
                                }
                                {
                                    const uint32_t b_lo0 = (s2_ >> (sh + 0)) & 0xFFu, b_lo1 = (s2_ >> (sh + 8)) & 0xFFu;
                                    const float d1  = d    * static_cast<float>((b_lo0 & 0xFu) | (((s0_ >> (sh + 0)) & 0xC0u) >> 2));
                                    const float dm1 = dmin * static_cast<float>((b_lo0 >> 4)   | (((s1_ >> (sh + 0)) & 0xC0u) >> 2));
                                    const float d2  = d    * static_cast<float>((b_lo1 & 0xFu) | (((s0_ >> (sh + 8)) & 0xC0u) >> 2));
                                    const float dm2 = dmin * static_cast<float>((b_lo1 >> 4)   | (((s1_ >> (sh + 8)) & 0xC0u) >> 2));
                                    const uint32_t qv = q32[16 + lane];
                                    const uint32_t u1 = 1u << ((2 + grp2) * 2), u2 = 2u << ((2 + grp2) * 2);
                                    auto ql = [&](int i) -> float { uint32_t by = (qv >> (i * 8)) & 0xFu; if constexpr (IS_Q5) by += (((hv >> (i * 8)) & u1) ? 16u : 0u); return static_cast<float>(by); };
                                    auto qh = [&](int i) -> float { uint32_t by = (qv >> (i * 8 + 4)) & 0xFu; if constexpr (IS_Q5) by += (((hv >> (i * 8)) & u2) ? 16u : 0u); return static_cast<float>(by); };
                                    const float sl  = mac(mac(mac(ql(0) * xl1.x(), ql(1), xl1.y()), ql(2), xl1.z()), ql(3), xl1.w());
                                    const float sha = mac(mac(mac(qh(0) * xh1.x(), qh(1), xh1.y()), qh(2), xh1.z()), qh(3), xh1.w());
                                    dst = mac(mac(mac(mac(dst, d1, sl), -dm1, xl1_s), d2, sha), -dm2, xh1_s);
                                }
                            };
                            eval1p(g_qs, g_qh, g_hdr, bg, ag[0]);
                            eval1p(u_qs, u_qh, u_hdr, bu, au[0]);
                        } else {
                            auto eval_mp = [&](const uint8_t* qs_p, const uint8_t* qh_p, const sycl::uint4* hdr_p, size_t bid, float (&dst)[CNT]) {
                                const sycl::uint4 hdr = hdr_p[bid];
                                const uint32_t h0 = hdr.x(), s0_ = hdr.y(), s1_ = hdr.z(), s2_ = hdr.w();
                                const float d    = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
                                const float dmin = f16_bits_to_f32(static_cast<uint16_t>(h0 >> 16));
                                const uint32_t* q32 = reinterpret_cast<const uint32_t*>(qs_p + bid * 128u);
                                uint32_t hv = 0;
                                if constexpr (IS_Q5) hv = reinterpret_cast<const uint32_t*>(qh_p + bid * 32u)[lane & 7];
                                {
                                    const uint32_t qv = q32[lane];
                                    const uint32_t u1 = 1u << (grp2 * 2), u2 = 2u << (grp2 * 2);
                                    auto ql = [&](int i) -> float { uint32_t by = (qv >> (i * 8)) & 0xFu; if constexpr (IS_Q5) by += (((hv >> (i * 8)) & u1) ? 16u : 0u); return static_cast<float>(by); };
                                    auto qh = [&](int i) -> float { uint32_t by = (qv >> (i * 8 + 4)) & 0xFu; if constexpr (IS_Q5) by += (((hv >> (i * 8)) & u2) ? 16u : 0u); return static_cast<float>(by); };
                                    {
                                        const float d1  = d    * static_cast<float>((s0_ >> (sh + 0)) & 63u);
                                        const float dm1 = dmin * static_cast<float>((s1_ >> (sh + 0)) & 63u);
                                        const float wl0 = ql(0), wl1 = ql(1), wl2 = ql(2), wl3 = ql(3);
                                        #pragma unroll
                                        for (int c = 0; c < CNT; ++c) {
                                            const sycl::float4 xl = *reinterpret_cast<const sycl::float4*>(xp[c] + off0);
                                            const float sl   = mac(mac(mac(wl0 * xl.x(), wl1, xl.y()), wl2, xl.z()), wl3, xl.w());
                                            const float xl_s = xl.x() + xl.y() + xl.z() + xl.w();
                                            dst[c] = mac(mac(dst[c], d1, sl), -dm1, xl_s);
                                        }
                                    }
                                    {
                                        const float d2  = d    * static_cast<float>((s0_ >> (sh + 8)) & 63u);
                                        const float dm2 = dmin * static_cast<float>((s1_ >> (sh + 8)) & 63u);
                                        const float wh0 = qh(0), wh1 = qh(1), wh2 = qh(2), wh3 = qh(3);
                                        #pragma unroll
                                        for (int c = 0; c < CNT; ++c) {
                                            const sycl::float4 xh = *reinterpret_cast<const sycl::float4*>(xp[c] + off0 + 32);
                                            const float sha  = mac(mac(mac(wh0 * xh.x(), wh1, xh.y()), wh2, xh.z()), wh3, xh.w());
                                            const float xh_s = xh.x() + xh.y() + xh.z() + xh.w();
                                            dst[c] = mac(mac(dst[c], d2, sha), -dm2, xh_s);
                                        }
                                    }
                                }
                                {
                                    const uint32_t b_lo0 = (s2_ >> (sh + 0)) & 0xFFu, b_lo1 = (s2_ >> (sh + 8)) & 0xFFu;
                                    const uint32_t qv = q32[16 + lane];
                                    const uint32_t u1 = 1u << ((2 + grp2) * 2), u2 = 2u << ((2 + grp2) * 2);
                                    auto ql = [&](int i) -> float { uint32_t by = (qv >> (i * 8)) & 0xFu; if constexpr (IS_Q5) by += (((hv >> (i * 8)) & u1) ? 16u : 0u); return static_cast<float>(by); };
                                    auto qh = [&](int i) -> float { uint32_t by = (qv >> (i * 8 + 4)) & 0xFu; if constexpr (IS_Q5) by += (((hv >> (i * 8)) & u2) ? 16u : 0u); return static_cast<float>(by); };
                                    {
                                        const float d1  = d    * static_cast<float>((b_lo0 & 0xFu) | (((s0_ >> (sh + 0)) & 0xC0u) >> 2));
                                        const float dm1 = dmin * static_cast<float>((b_lo0 >> 4)   | (((s1_ >> (sh + 0)) & 0xC0u) >> 2));
                                        const float wl0 = ql(0), wl1 = ql(1), wl2 = ql(2), wl3 = ql(3);
                                        #pragma unroll
                                        for (int c = 0; c < CNT; ++c) {
                                            const sycl::float4 xl = *reinterpret_cast<const sycl::float4*>(xp[c] + off1);
                                            const float sl   = mac(mac(mac(wl0 * xl.x(), wl1, xl.y()), wl2, xl.z()), wl3, xl.w());
                                            const float xl_s = xl.x() + xl.y() + xl.z() + xl.w();
                                            dst[c] = mac(mac(dst[c], d1, sl), -dm1, xl_s);
                                        }
                                    }
                                    {
                                        const float d2  = d    * static_cast<float>((b_lo1 & 0xFu) | (((s0_ >> (sh + 8)) & 0xC0u) >> 2));
                                        const float dm2 = dmin * static_cast<float>((b_lo1 >> 4)   | (((s1_ >> (sh + 8)) & 0xC0u) >> 2));
                                        const float wh0 = qh(0), wh1 = qh(1), wh2 = qh(2), wh3 = qh(3);
                                        #pragma unroll
                                        for (int c = 0; c < CNT; ++c) {
                                            const sycl::float4 xh = *reinterpret_cast<const sycl::float4*>(xp[c] + off1 + 32);
                                            const float sha  = mac(mac(mac(wh0 * xh.x(), wh1, xh.y()), wh2, xh.z()), wh3, xh.w());
                                            const float xh_s = xh.x() + xh.y() + xh.z() + xh.w();
                                            dst[c] = mac(mac(dst[c], d2, sha), -dm2, xh_s);
                                        }
                                    }
                                }
                            };
                            eval_mp(g_qs, g_qh, g_hdr, bg, ag);
                            eval_mp(u_qs, u_qh, u_hdr, bu, au);
                        }
                    }
                }
                #pragma unroll
                for (int c = 0; c < CNT; ++c) {
                    const float gv = sycl::reduce_over_group(sg, ag[c], sycl::plus<float>());
                    const float uv = sycl::reduce_over_group(sg, au[c], sycl::plus<float>());
                    if (lane == 0) act_out[static_cast<size_t>(sp_all[c]) * FF_exp + row0] = act_mul(gv, uv);
                }
            };
            if (cnt == 1)      run_planar_cnt(std::integral_constant<int, 1>{});
            else if (cnt == 2) run_planar_cnt(std::integral_constant<int, 2>{});
            else if (cnt == 3) run_planar_cnt(std::integral_constant<int, 3>{});
            else               run_planar_cnt(std::integral_constant<int, 4>{});
            return;
        } else if constexpr (WType == GGML_Q4_K || WType == GGML_Q5_K) {
            const uint8_t* g0_r = g_exp + static_cast<size_t>(row0) * rb;
            const uint8_t* u0_r = u_exp + static_cast<size_t>(row0) * rb;
            if (cnt == 1)      run_fused_k45<1>(sg, lane, row0, g0_r, u0_r, x0, x0, x0, x0, s0, s0, s0, s0);
            else if (cnt == 2) run_fused_k45<2>(sg, lane, row0, g0_r, u0_r, x0, x1, x0, x0, s0, s1, s0, s0);
            else if (cnt == 3) run_fused_k45<3>(sg, lane, row0, g0_r, u0_r, x0, x1, x2, x0, s0, s1, s2, s0);
            else               run_fused_k45<4>(sg, lane, row0, g0_r, u0_r, x0, x1, x2, x3, s0, s1, s2, s3);
            return;
        }

        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            if (row >= FF_exp) break;
            const uint8_t* g_row = g_exp + static_cast<size_t>(row) * rb;
            const uint8_t* u_row = u_exp + static_cast<size_t>(row) * rb;
            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
            if (cnt == 1) {
                dot_row_sg_multi<WType, 1>(sg, lane, g_row, x0, x0, x0, x0, K, g0, g1, g2, g3);
                dot_row_sg_multi<WType, 1>(sg, lane, u_row, x0, x0, x0, x0, K, u0, u1, u2, u3);
                if (lane == 0) act_out[static_cast<size_t>(s0) * FF_exp + row] = act_mul(g0, u0);
            } else if (cnt == 2) {
                dot_row_sg_multi<WType, 2>(sg, lane, g_row, x0, x1, x0, x0, K, g0, g1, g2, g3);
                dot_row_sg_multi<WType, 2>(sg, lane, u_row, x0, x1, x0, x0, K, u0, u1, u2, u3);
                if (lane == 0) {
                    act_out[static_cast<size_t>(s0) * FF_exp + row] = act_mul(g0, u0);
                    act_out[static_cast<size_t>(s1) * FF_exp + row] = act_mul(g1, u1);
                }
            } else if (cnt == 3) {
                dot_row_sg_multi<WType, 3>(sg, lane, g_row, x0, x1, x2, x0, K, g0, g1, g2, g3);
                dot_row_sg_multi<WType, 3>(sg, lane, u_row, x0, x1, x2, x0, K, u0, u1, u2, u3);
                if (lane == 0) {
                    act_out[static_cast<size_t>(s0) * FF_exp + row] = act_mul(g0, u0);
                    act_out[static_cast<size_t>(s1) * FF_exp + row] = act_mul(g1, u1);
                    act_out[static_cast<size_t>(s2) * FF_exp + row] = act_mul(g2, u2);
                }
            } else {
                dot_row_sg_multi<WType, 4>(sg, lane, g_row, x0, x1, x2, x3, K, g0, g1, g2, g3);
                dot_row_sg_multi<WType, 4>(sg, lane, u_row, x0, x1, x2, x3, K, u0, u1, u2, u3);
                if (lane == 0) {
                    act_out[static_cast<size_t>(s0) * FF_exp + row] = act_mul(g0, u0);
                    act_out[static_cast<size_t>(s1) * FF_exp + row] = act_mul(g1, u1);
                    act_out[static_cast<size_t>(s2) * FF_exp + row] = act_mul(g2, u2);
                    act_out[static_cast<size_t>(s3) * FF_exp + row] = act_mul(g3, u3);
                }
            }
        }
    }
};

// High-Bandwidth Weight-Once Grouped Small-M Down Kernel (grf_size<128>, 0 B spill!)
// R=2 uses branchless Q6_K/Q4_K/Q5_K fast paths for FF=512; R=4 halves WG count for n_ff-split FF<=256!
template <uint32_t WType, int R_ROWS = 2, bool EXACT_K45P = false>
struct MoeGroupedSmallMDownKernel {
    static constexpr int WG_SG = 8;
    static constexpr int R = R_ROWS;
    const uint8_t* W_down;
    const float* act_in;
    const int32_t* d_n_unique;
    const int32_t* d_u_exp;
    const int32_t* d_u_cnt;
    const int32_t* d_u_slot;
    float* down_slot; // [M * top_k, E]
    size_t rb, exp_bytes;
    int E, FF_exp;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    template <int CNT>
    inline void run_down_q6k(
        sycl::sub_group sg, int lane, int row0, int n_act,
        const uint8_t* wexp,
        const float* a0, const float* a1, const float* a2, const float* a3,
        int s0, int s1, int s2, int s3
    ) const {
        const int q_sel     = lane >> 3;
        const int l4        = (lane & 7) * 4;
        const int is        = (lane >> 2) & 1;
        const int qh_sh_lo  = q_sel * 2;
        const int qh_sh_hi  = 4 + q_sel * 2;
        const int sc_idx_lo = q_sel * 2 + is;
        const int sc_idx_hi = 4 + q_sel * 2 + is;
        const int nb = FF_exp / 256;
        const bool aligned_row = ((reinterpret_cast<uintptr_t>(W_down) & 3u) == 0u) && ((rb & 3u) == 0u);

        const uint8_t* wr[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int rr = (r < n_act) ? (row0 + r) : row0;
            wr[r] = wexp + static_cast<size_t>(rr) * rb;
        }

        const float* ap[4] = {a0, a1, a2, a3};
        const int sp[4] = {s0, s1, s2, s3};
        float acc[R][CNT];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int c = 0; c < CNT; ++c) acc[r][c] = 0.0f;
        }

        auto eval_q6_step = [&](int b, bool is_a4) {
            const size_t boff = static_cast<size_t>(b) * 210;
            const int k_base = b * 256;
            float dr[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) dr[r] = f16_bits_to_f32(rd_u16_a2(wr[r] + boff + 208));
            #pragma unroll
            for (int half_i = 0; half_i < 2; ++half_i) {
                const int x_off = k_base + half_i * 128 + q_sel * 32 + l4;
                sycl::float4 xl[CNT], xh[CNT];
                #pragma unroll
                for (int c = 0; c < CNT; ++c) {
                    xl[c] = *reinterpret_cast<const sycl::float4*>(ap[c] + x_off);
                    xh[c] = *reinterpret_cast<const sycl::float4*>(ap[c] + x_off + 64);
                }
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint8_t* blk = wr[r] + boff;
                    const int8_t* sc_h = reinterpret_cast<const int8_t*>(blk + 192 + half_i * 8);
                    const float sc_lo = dr[r] * static_cast<float>(sc_h[sc_idx_lo]);
                    const float sc_hi = dr[r] * static_cast<float>(sc_h[sc_idx_hi]);
                    const uint8_t* ql_p = blk + half_i * 64 + lane * 4;
                    const uint8_t* qh_p = blk + 128 + half_i * 32 + l4;
                    const uint32_t qlv = is_a4 ? *reinterpret_cast<const uint32_t*>(ql_p) : rd_u32_odd2(ql_p);
                    const uint32_t qhv = is_a4 ? *reinterpret_cast<const uint32_t*>(qh_p) : rd_u32_odd2(qh_p);
                    const float wl0 = static_cast<float>(static_cast<int>(((qlv >>  0) & 0xFu) | (((qhv >> ( 0 + qh_sh_lo)) & 3u) << 4)) - 32);
                    const float wh0 = static_cast<float>(static_cast<int>(((qlv >>  4) & 0xFu) | (((qhv >> ( 0 + qh_sh_hi)) & 3u) << 4)) - 32);
                    const float wl1 = static_cast<float>(static_cast<int>(((qlv >>  8) & 0xFu) | (((qhv >> ( 8 + qh_sh_lo)) & 3u) << 4)) - 32);
                    const float wh1 = static_cast<float>(static_cast<int>(((qlv >> 12) & 0xFu) | (((qhv >> ( 8 + qh_sh_hi)) & 3u) << 4)) - 32);
                    const float wl2 = static_cast<float>(static_cast<int>(((qlv >> 16) & 0xFu) | (((qhv >> (16 + qh_sh_lo)) & 3u) << 4)) - 32);
                    const float wh2 = static_cast<float>(static_cast<int>(((qlv >> 20) & 0xFu) | (((qhv >> (16 + qh_sh_hi)) & 3u) << 4)) - 32);
                    const float wl3 = static_cast<float>(static_cast<int>(((qlv >> 24) & 0xFu) | (((qhv >> (24 + qh_sh_lo)) & 3u) << 4)) - 32);
                    const float wh3 = static_cast<float>(static_cast<int>(((qlv >> 28) & 0xFu) | (((qhv >> (24 + qh_sh_hi)) & 3u) << 4)) - 32);
                    #pragma unroll
                    for (int c = 0; c < CNT; ++c) {
                        const float dl = mac(mac(mac(wl0 * xl[c].x(), wl1, xl[c].y()), wl2, xl[c].z()), wl3, xl[c].w());
                        const float dh = mac(mac(mac(wh0 * xh[c].x(), wh1, xh[c].y()), wh2, xh[c].z()), wh3, xh[c].w());
                        acc[r][c] = mac(mac(acc[r][c], sc_lo, dl), sc_hi, dh);
                    }
                }
            }
        };

        if (aligned_row && nb == 2) {
            eval_q6_step(0, true);
            eval_q6_step(1, false);
        } else if (aligned_row) {
            for (int b = 0; b < nb; ++b) eval_q6_step(b, (b & 1) == 0);
        } else {
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                if (r < n_act) {
                    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
                    dot_row_sg_multi<GGML_Q6_K, CNT>(sg, lane, wr[r], a0, a1, a2, a3, FF_exp, v0, v1, v2, v3);
                    if (lane == 0) {
                        down_slot[static_cast<size_t>(s0) * E + row0 + r] = v0;
                        if constexpr (CNT > 1) down_slot[static_cast<size_t>(s1) * E + row0 + r] = v1;
                        if constexpr (CNT > 2) down_slot[static_cast<size_t>(s2) * E + row0 + r] = v2;
                        if constexpr (CNT > 3) down_slot[static_cast<size_t>(s3) * E + row0 + r] = v3;
                    }
                }
            }
            return;
        }

        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int c = 0; c < CNT; ++c) {
                const float tot = sycl::reduce_over_group(sg, acc[r][c], sycl::plus<float>());
                if (lane == 0 && r < n_act) {
                    down_slot[static_cast<size_t>(sp[c]) * E + (row0 + r)] = tot;
                }
            }
        }
    }

    template <int CNT>
    inline void run_down_k45(
        sycl::sub_group sg, int lane, int row0, int n_act,
        const uint8_t* wexp,
        const float* a0, const float* a1, const float* a2, const float* a3,
        int s0, int s1, int s2, int s3
    ) const {
        const int nb = FF_exp / 256;
        const int grp2 = lane >> 3;
        const int l4   = (lane & 7) * 4;
        const int sh   = grp2 * 16;
        constexpr size_t BLK_BYTES = (WType == GGML_Q4_K) ? 144 : 176;
        constexpr size_t QOFF      = (WType == GGML_Q4_K) ? 16  : 48;

        const uint8_t* wr[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int rr = (r < n_act) ? (row0 + r) : row0;
            wr[r] = wexp + static_cast<size_t>(rr) * rb;
        }
        const float* ap[4] = {a0, a1, a2, a3};
        const int sp[4] = {s0, s1, s2, s3};
        float acc[R][CNT];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int c = 0; c < CNT; ++c) acc[r][c] = 0.0f;
        }

        for (int b = 0; b < nb; ++b) {
            const size_t boff = static_cast<size_t>(b) * BLK_BYTES;
            const int k_base = b * 256;
            const int off0 = k_base + grp2 * 64 + l4;
            const int off1 = k_base + (2 + grp2) * 64 + l4;

            if constexpr (CNT == 1) {
                const sycl::float4 xl0 = *reinterpret_cast<const sycl::float4*>(a0 + off0);
                const sycl::float4 xh0 = *reinterpret_cast<const sycl::float4*>(a0 + off0 + 32);
                const sycl::float4 xl1 = *reinterpret_cast<const sycl::float4*>(a0 + off1);
                const sycl::float4 xh1 = *reinterpret_cast<const sycl::float4*>(a0 + off1 + 32);
                const float xl0_s = xl0.x() + xl0.y() + xl0.z() + xl0.w();
                const float xh0_s = xh0.x() + xh0.y() + xh0.z() + xh0.w();
                const float xl1_s = xl1.x() + xl1.y() + xl1.z() + xl1.w();
                const float xh1_s = xh1.x() + xh1.y() + xh1.z() + xh1.w();
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint8_t* blk = wr[r] + boff;
                    const sycl::uint4 hdr = *reinterpret_cast<const sycl::uint4*>(blk);
                    const uint32_t h0 = hdr.x(), s0_ = hdr.y(), s1_ = hdr.z(), s2_ = hdr.w();
                    const float d    = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
                    const float dmin = f16_bits_to_f32(static_cast<uint16_t>(h0 >> 16));
                    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(blk + QOFF);
                    uint32_t hv = 0;
                    if constexpr (WType == GGML_Q5_K) hv = reinterpret_cast<const uint32_t*>(blk + 16)[lane & 7];
                    {
                        const float d1  = d    * static_cast<float>((s0_ >> (sh + 0)) & 63u);
                        const float dm1 = dmin * static_cast<float>((s1_ >> (sh + 0)) & 63u);
                        const float d2  = d    * static_cast<float>((s0_ >> (sh + 8)) & 63u);
                        const float dm2 = dmin * static_cast<float>((s1_ >> (sh + 8)) & 63u);
                        const uint32_t qv = q32[lane];
                        const uint32_t u1 = 1u << (grp2 * 2), u2 = 2u << (grp2 * 2);
                        auto ql = [&](int i) -> float { uint32_t by = (qv >> (i * 8)) & 0xFu; if constexpr (WType == GGML_Q5_K) by += (((hv >> (i * 8)) & u1) ? 16u : 0u); return static_cast<float>(by); };
                        auto qh = [&](int i) -> float { uint32_t by = (qv >> (i * 8 + 4)) & 0xFu; if constexpr (WType == GGML_Q5_K) by += (((hv >> (i * 8)) & u2) ? 16u : 0u); return static_cast<float>(by); };
                        const float sl = mac(mac(mac(ql(0) * xl0.x(), ql(1), xl0.y()), ql(2), xl0.z()), ql(3), xl0.w());
                        const float sha = mac(mac(mac(qh(0) * xh0.x(), qh(1), xh0.y()), qh(2), xh0.z()), qh(3), xh0.w());
                        acc[r][0] = mac(mac(mac(mac(acc[r][0], d1, sl), -dm1, xl0_s), d2, sha), -dm2, xh0_s);
                    }
                    {
                        const uint32_t b_lo0 = (s2_ >> (sh + 0)) & 0xFFu, b_lo1 = (s2_ >> (sh + 8)) & 0xFFu;
                        const float d1  = d    * static_cast<float>((b_lo0 & 0xFu) | (((s0_ >> (sh + 0)) & 0xC0u) >> 2));
                        const float dm1 = dmin * static_cast<float>((b_lo0 >> 4)   | (((s1_ >> (sh + 0)) & 0xC0u) >> 2));
                        const float d2  = d    * static_cast<float>((b_lo1 & 0xFu) | (((s0_ >> (sh + 8)) & 0xC0u) >> 2));
                        const float dm2 = dmin * static_cast<float>((b_lo1 >> 4)   | (((s1_ >> (sh + 8)) & 0xC0u) >> 2));
                        const uint32_t qv = q32[16 + lane];
                        const uint32_t u1 = 1u << ((2 + grp2) * 2), u2 = 2u << ((2 + grp2) * 2);
                        auto ql = [&](int i) -> float { uint32_t by = (qv >> (i * 8)) & 0xFu; if constexpr (WType == GGML_Q5_K) by += (((hv >> (i * 8)) & u1) ? 16u : 0u); return static_cast<float>(by); };
                        auto qh = [&](int i) -> float { uint32_t by = (qv >> (i * 8 + 4)) & 0xFu; if constexpr (WType == GGML_Q5_K) by += (((hv >> (i * 8)) & u2) ? 16u : 0u); return static_cast<float>(by); };
                        const float sl = mac(mac(mac(ql(0) * xl1.x(), ql(1), xl1.y()), ql(2), xl1.z()), ql(3), xl1.w());
                        const float sha = mac(mac(mac(qh(0) * xh1.x(), qh(1), xh1.y()), qh(2), xh1.z()), qh(3), xh1.w());
                        acc[r][0] = mac(mac(mac(mac(acc[r][0], d1, sl), -dm1, xl1_s), d2, sha), -dm2, xh1_s);
                    }
                }
            } else {
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint8_t* blk = wr[r] + boff;
                    const sycl::uint4 hdr = *reinterpret_cast<const sycl::uint4*>(blk);
                    const uint32_t h0 = hdr.x(), s0_ = hdr.y(), s1_ = hdr.z(), s2_ = hdr.w();
                    const float d    = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
                    const float dmin = f16_bits_to_f32(static_cast<uint16_t>(h0 >> 16));
                    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(blk + QOFF);
                    uint32_t hv = 0;
                    if constexpr (WType == GGML_Q5_K) hv = reinterpret_cast<const uint32_t*>(blk + 16)[lane & 7];
                    {
                        const uint32_t qv = q32[lane];
                        const uint32_t u1 = 1u << (grp2 * 2), u2 = 2u << (grp2 * 2);
                        auto ql = [&](int i) -> float { uint32_t by = (qv >> (i * 8)) & 0xFu; if constexpr (WType == GGML_Q5_K) by += (((hv >> (i * 8)) & u1) ? 16u : 0u); return static_cast<float>(by); };
                        auto qh = [&](int i) -> float { uint32_t by = (qv >> (i * 8 + 4)) & 0xFu; if constexpr (WType == GGML_Q5_K) by += (((hv >> (i * 8)) & u2) ? 16u : 0u); return static_cast<float>(by); };
                        {
                            const float d1  = d    * static_cast<float>((s0_ >> (sh + 0)) & 63u);
                            const float dm1 = dmin * static_cast<float>((s1_ >> (sh + 0)) & 63u);
                            const float wl0 = ql(0), wl1 = ql(1), wl2 = ql(2), wl3 = ql(3);
                            #pragma unroll
                            for (int c = 0; c < CNT; ++c) {
                                const sycl::float4 xl = *reinterpret_cast<const sycl::float4*>(ap[c] + off0);
                                const float sl   = mac(mac(mac(wl0 * xl.x(), wl1, xl.y()), wl2, xl.z()), wl3, xl.w());
                                const float xl_s = xl.x() + xl.y() + xl.z() + xl.w();
                                acc[r][c] = mac(mac(acc[r][c], d1, sl), -dm1, xl_s);
                            }
                        }
                        {
                            const float d2  = d    * static_cast<float>((s0_ >> (sh + 8)) & 63u);
                            const float dm2 = dmin * static_cast<float>((s1_ >> (sh + 8)) & 63u);
                            const float wh0 = qh(0), wh1 = qh(1), wh2 = qh(2), wh3 = qh(3);
                            #pragma unroll
                            for (int c = 0; c < CNT; ++c) {
                                const sycl::float4 xh = *reinterpret_cast<const sycl::float4*>(ap[c] + off0 + 32);
                                const float sha  = mac(mac(mac(wh0 * xh.x(), wh1, xh.y()), wh2, xh.z()), wh3, xh.w());
                                const float xh_s = xh.x() + xh.y() + xh.z() + xh.w();
                                acc[r][c] = mac(mac(acc[r][c], d2, sha), -dm2, xh_s);
                            }
                        }
                    }
                    {
                        const uint32_t qv = q32[16 + lane];
                        const uint32_t u1 = 1u << ((2 + grp2) * 2), u2 = 2u << ((2 + grp2) * 2);
                        auto ql = [&](int i) -> float { uint32_t by = (qv >> (i * 8)) & 0xFu; if constexpr (WType == GGML_Q5_K) by += (((hv >> (i * 8)) & u1) ? 16u : 0u); return static_cast<float>(by); };
                        auto qh = [&](int i) -> float { uint32_t by = (qv >> (i * 8 + 4)) & 0xFu; if constexpr (WType == GGML_Q5_K) by += (((hv >> (i * 8)) & u2) ? 16u : 0u); return static_cast<float>(by); };
                        {
                            const uint32_t b_lo0 = (s2_ >> (sh + 0)) & 0xFFu;
                            const float d1  = d    * static_cast<float>((b_lo0 & 0xFu) | (((s0_ >> (sh + 0)) & 0xC0u) >> 2));
                            const float dm1 = dmin * static_cast<float>((b_lo0 >> 4)   | (((s1_ >> (sh + 0)) & 0xC0u) >> 2));
                            const float wl0 = ql(0), wl1 = ql(1), wl2 = ql(2), wl3 = ql(3);
                            #pragma unroll
                            for (int c = 0; c < CNT; ++c) {
                                const sycl::float4 xl = *reinterpret_cast<const sycl::float4*>(ap[c] + off1);
                                const float sl   = mac(mac(mac(wl0 * xl.x(), wl1, xl.y()), wl2, xl.z()), wl3, xl.w());
                                const float xl_s = xl.x() + xl.y() + xl.z() + xl.w();
                                acc[r][c] = mac(mac(acc[r][c], d1, sl), -dm1, xl_s);
                            }
                        }
                        {
                            const uint32_t b_lo1 = (s2_ >> (sh + 8)) & 0xFFu;
                            const float d2  = d    * static_cast<float>((b_lo1 & 0xFu) | (((s0_ >> (sh + 8)) & 0xC0u) >> 2));
                            const float dm2 = dmin * static_cast<float>((b_lo1 >> 4)   | (((s1_ >> (sh + 8)) & 0xC0u) >> 2));
                            const float wh0 = qh(0), wh1 = qh(1), wh2 = qh(2), wh3 = qh(3);
                            #pragma unroll
                            for (int c = 0; c < CNT; ++c) {
                                const sycl::float4 xh = *reinterpret_cast<const sycl::float4*>(ap[c] + off1 + 32);
                                const float sha  = mac(mac(mac(wh0 * xh.x(), wh1, xh.y()), wh2, xh.z()), wh3, xh.w());
                                const float xh_s = xh.x() + xh.y() + xh.z() + xh.w();
                                acc[r][c] = mac(mac(acc[r][c], d2, sha), -dm2, xh_s);
                            }
                        }
                    }
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int c = 0; c < CNT; ++c) {
                const float tot = sycl::reduce_over_group(sg, acc[r][c], sycl::plus<float>());
                if (lane == 0 && r < n_act) {
                    down_slot[static_cast<size_t>(sp[c]) * E + (row0 + r)] = tot;
                }
            }
        }
    }

    void operator()(sycl::nd_item<2> it) const {
        const int u = static_cast<int>(it.get_group(0));
        if (u >= d_n_unique[0]) return;

        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int row0  = (static_cast<int>(it.get_group(1)) * WG_SG + sg_id) * R;
        if (row0 >= E) return;

        int n_act = E - row0;
        if (n_act > R) n_act = R;

        const int le  = d_u_exp[u];
        const int cnt = d_u_cnt[u]; // uniform 1..4 across WG!

        const int s0 = d_u_slot[u * 4 + 0];
        const int s1 = (cnt > 1) ? d_u_slot[u * 4 + 1] : s0;
        const int s2 = (cnt > 2) ? d_u_slot[u * 4 + 2] : s0;
        const int s3 = (cnt > 3) ? d_u_slot[u * 4 + 3] : s0;
        const float* a0 = act_in + static_cast<size_t>(s0) * FF_exp;
        const float* a1 = (cnt > 1) ? (act_in + static_cast<size_t>(s1) * FF_exp) : a0;
        const float* a2 = (cnt > 2) ? (act_in + static_cast<size_t>(s2) * FF_exp) : a0;
        const float* a3 = (cnt > 3) ? (act_in + static_cast<size_t>(s3) * FF_exp) : a0;

        const uint8_t* wexp = W_down + static_cast<size_t>(le) * exp_bytes;
        if constexpr (WType == GGML_Q6_K_P || WType == GGML_Q5_K_P || WType == GGML_Q4_K_P) {
            const int nb = FF_exp / 256;
            const size_t b_exp = static_cast<size_t>(E) * static_cast<size_t>(nb);
            const int sp_all[4] = {s0, s1, s2, s3};
            auto run_down_planar = [&](auto cnt_tag) {
                constexpr int CNT = decltype(cnt_tag)::value;
                const float* ap_all[4] = {a0, a1, a2, a3};
                const float* ap[CNT];
                #pragma unroll
                for (int c = 0; c < CNT; ++c) ap[c] = ap_all[c];
                if constexpr (WType == GGML_Q6_K_P && R == 2) {
                    size_t blk0[2];
                    blk0[0] = static_cast<size_t>(row0) * static_cast<size_t>(nb);
                    blk0[1] = static_cast<size_t>((row0 + 1 < E) ? (row0 + 1) : row0) * static_cast<size_t>(nb);
                    float acc[2][CNT];
                    #pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        #pragma unroll
                        for (int c = 0; c < CNT; ++c) acc[r][c] = 0.0f;
                    }
                    dot_q6kp_rows_multi<2, CNT>(lane,
                        wexp, wexp + b_exp * 128u,
                        reinterpret_cast<const int8_t*>(wexp + b_exp * 192u),
                        reinterpret_cast<const uint16_t*>(wexp + b_exp * 208u),
                        blk0, nb, ap, acc);
                    #pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const int row = row0 + r;
                        #pragma unroll
                        for (int c = 0; c < CNT; ++c) {
                            const float tot = sycl::reduce_over_group(sg, acc[r][c], sycl::plus<float>());
                            if (lane == 0 && row < E) down_slot[static_cast<size_t>(sp_all[c]) * E + row] = tot;
                        }
                    }
                    return;
                }
                if constexpr (!EXACT_K45P && (WType == GGML_Q4_K_P || WType == GGML_Q5_K_P)) {
                    // Fused R-row single K-loop for Q4_K_P / Q5_K_P down projection (loads act once per block b!)
                    constexpr bool IS_Q5 = (WType == GGML_Q5_K_P);
                    const size_t hdr_off = b_exp * (IS_Q5 ? 160u : 128u);
                    const uint8_t* qs_p = wexp;
                    const uint8_t* qh_p = IS_Q5 ? (wexp + b_exp * 128u) : nullptr;
                    const sycl::uint4* hdr_p = reinterpret_cast<const sycl::uint4*>(wexp + hdr_off);
                    const int grp2 = lane >> 3;
                    const int l4   = (lane & 7) * 4;
                    const int sh   = grp2 * 16;
                    size_t rb_arr[R];
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const int rr = (r < n_act) ? (row0 + r) : row0;
                        rb_arr[r] = static_cast<size_t>(rr) * static_cast<size_t>(nb);
                    }
                    float acc[R][CNT];
                    #pragma unroll
                    for (int r = 0; r < R; ++r)
                        #pragma unroll
                        for (int c = 0; c < CNT; ++c) acc[r][c] = 0.0f;

                    for (int b = 0; b < nb; ++b) {
                        const int k_base = b * 256;
                        const int off0 = k_base + grp2 * 64 + l4;
                        const int off1 = k_base + (2 + grp2) * 64 + l4;
                        if constexpr (CNT == 1) {
                            const sycl::float4 xl0 = *reinterpret_cast<const sycl::float4*>(ap[0] + off0);
                            const sycl::float4 xh0 = *reinterpret_cast<const sycl::float4*>(ap[0] + off0 + 32);
                            const sycl::float4 xl1 = *reinterpret_cast<const sycl::float4*>(ap[0] + off1);
                            const sycl::float4 xh1 = *reinterpret_cast<const sycl::float4*>(ap[0] + off1 + 32);
                            const float xl0_s = xl0.x() + xl0.y() + xl0.z() + xl0.w();
                            const float xh0_s = xh0.x() + xh0.y() + xh0.z() + xh0.w();
                            const float xl1_s = xl1.x() + xl1.y() + xl1.z() + xl1.w();
                            const float xh1_s = xh1.x() + xh1.y() + xh1.z() + xh1.w();
                            #pragma unroll
                            for (int r = 0; r < R; ++r) {
                                const size_t bid = rb_arr[r] + static_cast<size_t>(b);
                                const sycl::uint4 hdr = hdr_p[bid];
                                const uint32_t h0 = hdr.x(), s0_ = hdr.y(), s1_ = hdr.z(), s2_ = hdr.w();
                                const float d    = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
                                const float dmin = f16_bits_to_f32(static_cast<uint16_t>(h0 >> 16));
                                const uint32_t* q32 = reinterpret_cast<const uint32_t*>(qs_p + bid * 128u);
                                uint32_t hv = 0;
                                if constexpr (IS_Q5) hv = reinterpret_cast<const uint32_t*>(qh_p + bid * 32u)[lane & 7];
                                {
                                    const float d1  = d    * static_cast<float>((s0_ >> (sh + 0)) & 63u);
                                    const float dm1 = dmin * static_cast<float>((s1_ >> (sh + 0)) & 63u);
                                    const float d2  = d    * static_cast<float>((s0_ >> (sh + 8)) & 63u);
                                    const float dm2 = dmin * static_cast<float>((s1_ >> (sh + 8)) & 63u);
                                    const uint32_t qv = q32[lane];
                                    const uint32_t u1 = 1u << (grp2 * 2), u2 = 2u << (grp2 * 2);
                                    auto ql = [&](int i) -> float { uint32_t by = (qv >> (i * 8)) & 0xFu; if constexpr (IS_Q5) by += (((hv >> (i * 8)) & u1) ? 16u : 0u); return static_cast<float>(by); };
                                    auto qh = [&](int i) -> float { uint32_t by = (qv >> (i * 8 + 4)) & 0xFu; if constexpr (IS_Q5) by += (((hv >> (i * 8)) & u2) ? 16u : 0u); return static_cast<float>(by); };
                                    const float sl  = mac(mac(mac(ql(0) * xl0.x(), ql(1), xl0.y()), ql(2), xl0.z()), ql(3), xl0.w());
                                    const float sha = mac(mac(mac(qh(0) * xh0.x(), qh(1), xh0.y()), qh(2), xh0.z()), qh(3), xh0.w());
                                    acc[r][0] = mac(mac(mac(mac(acc[r][0], d1, sl), -dm1, xl0_s), d2, sha), -dm2, xh0_s);
                                }
                                {
                                    const uint32_t b_lo0 = (s2_ >> (sh + 0)) & 0xFFu, b_lo1 = (s2_ >> (sh + 8)) & 0xFFu;
                                    const float d1  = d    * static_cast<float>((b_lo0 & 0xFu) | (((s0_ >> (sh + 0)) & 0xC0u) >> 2));
                                    const float dm1 = dmin * static_cast<float>((b_lo0 >> 4)   | (((s1_ >> (sh + 0)) & 0xC0u) >> 2));
                                    const float d2  = d    * static_cast<float>((b_lo1 & 0xFu) | (((s0_ >> (sh + 8)) & 0xC0u) >> 2));
                                    const float dm2 = dmin * static_cast<float>((b_lo1 >> 4)   | (((s1_ >> (sh + 8)) & 0xC0u) >> 2));
                                    const uint32_t qv = q32[16 + lane];
                                    const uint32_t u1 = 1u << ((2 + grp2) * 2), u2 = 2u << ((2 + grp2) * 2);
                                    auto ql = [&](int i) -> float { uint32_t by = (qv >> (i * 8)) & 0xFu; if constexpr (IS_Q5) by += (((hv >> (i * 8)) & u1) ? 16u : 0u); return static_cast<float>(by); };
                                    auto qh = [&](int i) -> float { uint32_t by = (qv >> (i * 8 + 4)) & 0xFu; if constexpr (IS_Q5) by += (((hv >> (i * 8)) & u2) ? 16u : 0u); return static_cast<float>(by); };
                                    const float sl  = mac(mac(mac(ql(0) * xl1.x(), ql(1), xl1.y()), ql(2), xl1.z()), ql(3), xl1.w());
                                    const float sha = mac(mac(mac(qh(0) * xh1.x(), qh(1), xh1.y()), qh(2), xh1.z()), qh(3), xh1.w());
                                    acc[r][0] = mac(mac(mac(mac(acc[r][0], d1, sl), -dm1, xl1_s), d2, sha), -dm2, xh1_s);
                                }
                            }
                        } else {
                            #pragma unroll
                            for (int r = 0; r < R; ++r) {
                                const size_t bid = rb_arr[r] + static_cast<size_t>(b);
                                const sycl::uint4 hdr = hdr_p[bid];
                                const uint32_t h0 = hdr.x(), s0_ = hdr.y(), s1_ = hdr.z(), s2_ = hdr.w();
                                const float d    = f16_bits_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
                                const float dmin = f16_bits_to_f32(static_cast<uint16_t>(h0 >> 16));
                                const uint32_t* q32 = reinterpret_cast<const uint32_t*>(qs_p + bid * 128u);
                                uint32_t hv = 0;
                                if constexpr (IS_Q5) hv = reinterpret_cast<const uint32_t*>(qh_p + bid * 32u)[lane & 7];
                                {
                                    const uint32_t qv = q32[lane];
                                    const uint32_t u1 = 1u << (grp2 * 2), u2 = 2u << (grp2 * 2);
                                    auto ql = [&](int i) -> float { uint32_t by = (qv >> (i * 8)) & 0xFu; if constexpr (IS_Q5) by += (((hv >> (i * 8)) & u1) ? 16u : 0u); return static_cast<float>(by); };
                                    auto qh = [&](int i) -> float { uint32_t by = (qv >> (i * 8 + 4)) & 0xFu; if constexpr (IS_Q5) by += (((hv >> (i * 8)) & u2) ? 16u : 0u); return static_cast<float>(by); };
                                    {
                                        const float d1  = d    * static_cast<float>((s0_ >> (sh + 0)) & 63u);
                                        const float dm1 = dmin * static_cast<float>((s1_ >> (sh + 0)) & 63u);
                                        const float wl0 = ql(0), wl1 = ql(1), wl2 = ql(2), wl3 = ql(3);
                                        #pragma unroll
                                        for (int c = 0; c < CNT; ++c) {
                                            const sycl::float4 xl = *reinterpret_cast<const sycl::float4*>(ap[c] + off0);
                                            const float sl   = mac(mac(mac(wl0 * xl.x(), wl1, xl.y()), wl2, xl.z()), wl3, xl.w());
                                            const float xl_s = xl.x() + xl.y() + xl.z() + xl.w();
                                            acc[r][c] = mac(mac(acc[r][c], d1, sl), -dm1, xl_s);
                                        }
                                    }
                                    {
                                        const float d2  = d    * static_cast<float>((s0_ >> (sh + 8)) & 63u);
                                        const float dm2 = dmin * static_cast<float>((s1_ >> (sh + 8)) & 63u);
                                        const float wh0 = qh(0), wh1 = qh(1), wh2 = qh(2), wh3 = qh(3);
                                        #pragma unroll
                                        for (int c = 0; c < CNT; ++c) {
                                            const sycl::float4 xh = *reinterpret_cast<const sycl::float4*>(ap[c] + off0 + 32);
                                            const float sha  = mac(mac(mac(wh0 * xh.x(), wh1, xh.y()), wh2, xh.z()), wh3, xh.w());
                                            const float xh_s = xh.x() + xh.y() + xh.z() + xh.w();
                                            acc[r][c] = mac(mac(acc[r][c], d2, sha), -dm2, xh_s);
                                        }
                                    }
                                }
                                {
                                    const uint32_t b_lo0 = (s2_ >> (sh + 0)) & 0xFFu, b_lo1 = (s2_ >> (sh + 8)) & 0xFFu;
                                    const uint32_t qv = q32[16 + lane];
                                    const uint32_t u1 = 1u << ((2 + grp2) * 2), u2 = 2u << ((2 + grp2) * 2);
                                    auto ql = [&](int i) -> float { uint32_t by = (qv >> (i * 8)) & 0xFu; if constexpr (IS_Q5) by += (((hv >> (i * 8)) & u1) ? 16u : 0u); return static_cast<float>(by); };
                                    auto qh = [&](int i) -> float { uint32_t by = (qv >> (i * 8 + 4)) & 0xFu; if constexpr (IS_Q5) by += (((hv >> (i * 8)) & u2) ? 16u : 0u); return static_cast<float>(by); };
                                    {
                                        const float d1  = d    * static_cast<float>((b_lo0 & 0xFu) | (((s0_ >> (sh + 0)) & 0xC0u) >> 2));
                                        const float dm1 = dmin * static_cast<float>((b_lo0 >> 4)   | (((s1_ >> (sh + 0)) & 0xC0u) >> 2));
                                        const float wl0 = ql(0), wl1 = ql(1), wl2 = ql(2), wl3 = ql(3);
                                        #pragma unroll
                                        for (int c = 0; c < CNT; ++c) {
                                            const sycl::float4 xl = *reinterpret_cast<const sycl::float4*>(ap[c] + off1);
                                            const float sl   = mac(mac(mac(wl0 * xl.x(), wl1, xl.y()), wl2, xl.z()), wl3, xl.w());
                                            const float xl_s = xl.x() + xl.y() + xl.z() + xl.w();
                                            acc[r][c] = mac(mac(acc[r][c], d1, sl), -dm1, xl_s);
                                        }
                                    }
                                    {
                                        const float d2  = d    * static_cast<float>((b_lo1 & 0xFu) | (((s0_ >> (sh + 8)) & 0xC0u) >> 2));
                                        const float dm2 = dmin * static_cast<float>((b_lo1 >> 4)   | (((s1_ >> (sh + 8)) & 0xC0u) >> 2));
                                        const float wh0 = qh(0), wh1 = qh(1), wh2 = qh(2), wh3 = qh(3);
                                        #pragma unroll
                                        for (int c = 0; c < CNT; ++c) {
                                            const sycl::float4 xh = *reinterpret_cast<const sycl::float4*>(ap[c] + off1 + 32);
                                            const float sha  = mac(mac(mac(wh0 * xh.x(), wh1, xh.y()), wh2, xh.z()), wh3, xh.w());
                                            const float xh_s = xh.x() + xh.y() + xh.z() + xh.w();
                                            acc[r][c] = mac(mac(acc[r][c], d2, sha), -dm2, xh_s);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const int row = row0 + r;
                        #pragma unroll
                        for (int c = 0; c < CNT; ++c) {
                            const float tot = sycl::reduce_over_group(sg, acc[r][c], sycl::plus<float>());
                            if (lane == 0 && row < E) down_slot[static_cast<size_t>(sp_all[c]) * E + row] = tot;
                        }
                    }
                    return;
                }
                #pragma unroll 1
                for (int r = 0; r < R; ++r) {
                    const int row = row0 + r;
                    if (row >= E) break;
                    const size_t rb0 = static_cast<size_t>(row) * static_cast<size_t>(nb);
                    float acc[CNT];
                    #pragma unroll
                    for (int c = 0; c < CNT; ++c) acc[c] = 0.0f;
                    if constexpr (WType == GGML_Q6_K_P) {
                        dot_q6kp_row_multi<CNT>(lane,
                            wexp + rb0 * 128u, wexp + b_exp * 128u + rb0 * 64u,
                            reinterpret_cast<const int8_t*>(wexp + b_exp * 192u + rb0 * 16u),
                            reinterpret_cast<const uint16_t*>(wexp + b_exp * 208u) + rb0, nb, ap, acc);
                    } else {
                        constexpr bool IS_Q5 = (WType == GGML_Q5_K_P);
                        dot_k45p_row_multi<IS_Q5, CNT>(lane,
                            wexp + rb0 * 128u, IS_Q5 ? (wexp + b_exp * 128u + rb0 * 32u) : nullptr,
                            reinterpret_cast<const sycl::uint4*>(wexp + b_exp * (IS_Q5 ? 160u : 128u)) + rb0, nb, ap, acc);
                    }
                    #pragma unroll
                    for (int c = 0; c < CNT; ++c) {
                        const float tot = sycl::reduce_over_group(sg, acc[c], sycl::plus<float>());
                        if (lane == 0) down_slot[static_cast<size_t>(sp_all[c]) * E + row] = tot;
                    }
                }
            };
            if (cnt == 1)      run_down_planar(std::integral_constant<int, 1>{});
            else if (cnt == 2) run_down_planar(std::integral_constant<int, 2>{});
            else if (cnt == 3) run_down_planar(std::integral_constant<int, 3>{});
            else               run_down_planar(std::integral_constant<int, 4>{});
            return;
        } else if constexpr (R == 2 && WType == GGML_Q6_K) {
            if (cnt == 1)      run_down_q6k<1>(sg, lane, row0, n_act, wexp, a0, a0, a0, a0, s0, s0, s0, s0);
            else if (cnt == 2) run_down_q6k<2>(sg, lane, row0, n_act, wexp, a0, a1, a0, a0, s0, s1, s0, s0);
            else if (cnt == 3) run_down_q6k<3>(sg, lane, row0, n_act, wexp, a0, a1, a2, a0, s0, s1, s2, s0);
            else               run_down_q6k<4>(sg, lane, row0, n_act, wexp, a0, a1, a2, a3, s0, s1, s2, s3);
            return;
        } else if constexpr (R == 2 && (WType == GGML_Q4_K || WType == GGML_Q5_K)) {
            if (cnt == 1)      run_down_k45<1>(sg, lane, row0, n_act, wexp, a0, a0, a0, a0, s0, s0, s0, s0);
            else if (cnt == 2) run_down_k45<2>(sg, lane, row0, n_act, wexp, a0, a1, a0, a0, s0, s1, s0, s0);
            else if (cnt == 3) run_down_k45<3>(sg, lane, row0, n_act, wexp, a0, a1, a2, a0, s0, s1, s2, s0);
            else               run_down_k45<4>(sg, lane, row0, n_act, wexp, a0, a1, a2, a3, s0, s1, s2, s3);
            return;
        }

        // Q8_0 fallback and R=4 n_ff-split (FF<=256) path (0 B spill at grf_size<128>)
        #pragma unroll 1
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            if (row >= E) break;
            const uint8_t* wrow = wexp + static_cast<size_t>(row) * rb;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            if (cnt == 1) {
                dot_row_sg_multi<WType, 1>(sg, lane, wrow, a0, a0, a0, a0, FF_exp, v0, v1, v2, v3);
                if (lane == 0) down_slot[static_cast<size_t>(s0) * E + row] = v0;
            } else if (cnt == 2) {
                dot_row_sg_multi<WType, 2>(sg, lane, wrow, a0, a1, a0, a0, FF_exp, v0, v1, v2, v3);
                if (lane == 0) {
                    down_slot[static_cast<size_t>(s0) * E + row] = v0;
                    down_slot[static_cast<size_t>(s1) * E + row] = v1;
                }
            } else if (cnt == 3) {
                dot_row_sg_multi<WType, 3>(sg, lane, wrow, a0, a1, a2, a0, FF_exp, v0, v1, v2, v3);
                if (lane == 0) {
                    down_slot[static_cast<size_t>(s0) * E + row] = v0;
                    down_slot[static_cast<size_t>(s1) * E + row] = v1;
                    down_slot[static_cast<size_t>(s2) * E + row] = v2;
                }
            } else {
                dot_row_sg_multi<WType, 4>(sg, lane, wrow, a0, a1, a2, a3, FF_exp, v0, v1, v2, v3);
                if (lane == 0) {
                    down_slot[static_cast<size_t>(s0) * E + row] = v0;
                    down_slot[static_cast<size_t>(s1) * E + row] = v1;
                    down_slot[static_cast<size_t>(s2) * E + row] = v2;
                    down_slot[static_cast<size_t>(s3) * E + row] = v3;
                }
            }
        }
    }
};

inline void launch_moe_slot_weighted_reduce(
    sycl::queue& q,
    const float* down_slot,   // [M * top_k, E]
    const int32_t* exp_ids,   // [M * top_k]
    const float* exp_wts,     // [M * top_k]
    float* out,               // [M, E]
    int M, int top_k, int E,
    bool add_to_out,
    int exp_lo, int exp_hi
) {
    const bool vec4 = ((E & 3) == 0) &&
                      ((reinterpret_cast<uintptr_t>(down_slot) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u);
    if (vec4) {
        const int E4 = E >> 2;
        const int total4 = M * E4;
        constexpr int WG = 256;
        const int glob = ((total4 + WG - 1) / WG) * WG;
        const sycl::float4* ds4 = reinterpret_cast<const sycl::float4*>(down_slot);
        sycl::float4* out4 = reinterpret_cast<sycl::float4*>(out);
        prof_emit(q.parallel_for(sycl::nd_range<1>(glob, WG), [=](sycl::nd_item<1> it) {
            const int idx = static_cast<int>(it.get_global_id(0));
            if (idx >= total4) return;
            const int m    = idx / E4;
            const int col4 = idx % E4;
            const size_t base = static_cast<size_t>(m) * top_k;
            sycl::float4 sum(0.0f, 0.0f, 0.0f, 0.0f);
            for (int k_i = 0; k_i < top_k; ++k_i) {
                const int eid = exp_ids[base + k_i];
                if (eid >= exp_lo && eid < exp_hi) {
                    const float wt = exp_wts[base + k_i];
                    const sycl::float4 v = ds4[(base + k_i) * E4 + col4];
                    sum = sycl::float4(mac(sum.x(), wt, v.x()), mac(sum.y(), wt, v.y()),
                                       mac(sum.z(), wt, v.z()), mac(sum.w(), wt, v.w()));
                }
            }
            if (add_to_out) out4[idx] += sum;
            else            out4[idx]  = sum;
        }));
        return;
    }
    const int total = M * E;
    constexpr int WG = 256;
    const int glob = ((total + WG - 1) / WG) * WG;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, WG), [=](sycl::nd_item<1> it) {
        const int idx = static_cast<int>(it.get_global_id(0));
        if (idx >= total) return;
        const int m   = idx / E;
        const int col = idx % E;
        const size_t base = static_cast<size_t>(m) * top_k;
        float sum = 0.0f;
        for (int k_i = 0; k_i < top_k; ++k_i) {
            const int eid = exp_ids[base + k_i];
            if (eid >= exp_lo && eid < exp_hi) {
                sum = mac(sum, exp_wts[base + k_i], down_slot[(base + k_i) * E + col]);
            }
        }
        if (add_to_out) out[idx] += sum;
        else            out[idx]  = sum;
    }));
}

// Fast 1-WG 256-thread SLM bucketizer for Wide-Batch Small-M MoE (total_pairs <= 512, n_local_exp <= 512, 0 B spill!)
// Groups pairs by local expert and packs into chunks of cnt in {1..4} in ~1.5 us with ZERO host sync!
inline void launch_moe_dedup_wide_m(
    sycl::queue& q,
    const int32_t* exp_ids,
    int M, int top_k,
    int exp_lo, int exp_hi,
    int32_t* d_n_unique,
    int32_t* d_u_exp,
    int32_t* d_u_cnt,
    int32_t* d_u_tok,
    int32_t* d_u_slot
) {
    constexpr int WG = 256;
    constexpr int MAX_E = B70_MOE_MAX_EXP;
    const int total_pairs = M * top_k; // <= 512
    const int ne = exp_hi - exp_lo;    // <= 512
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int32_t, 1> cnt(MAX_E, h);
        sycl::local_accessor<int32_t, 1> off(MAX_E, h);
        sycl::local_accessor<int32_t, 1> u_off(MAX_E, h);
        sycl::local_accessor<int32_t, 1> cur(MAX_E, h);
        sycl::local_accessor<int32_t, 1> s_tok(512, h);
        sycl::local_accessor<int32_t, 1> s_slot(512, h);
        h.parallel_for(
            sycl::nd_range<1>(WG, WG),
            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(B70_SG)]] {
                const int tid = static_cast<int>(it.get_local_id(0));
                for (int e = tid; e < ne; e += WG) {
                    cnt[e] = 0;
                    cur[e] = 0;
                }
                it.barrier(sycl::access::fence_space::local_space);

                for (int idx = tid; idx < total_pairs; idx += WG) {
                    const int eid = exp_ids[idx];
                    if (eid >= exp_lo && eid < exp_hi) {
                        const int le = eid - exp_lo;
                        sycl::atomic_ref<int32_t, sycl::memory_order::relaxed,
                                         sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space> ref(cnt[le]);
                        ref.fetch_add(1);
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);

                if (tid == 0) {
                    int p_sum = 0;
                    int u_sum = 0;
                    for (int e = 0; e < ne; ++e) {
                        const int c = cnt[e];
                        off[e] = p_sum;
                        u_off[e] = u_sum;
                        p_sum += c;
                        u_sum += (c + 3) >> 2;
                    }
                    d_n_unique[0] = u_sum;
                }
                it.barrier(sycl::access::fence_space::local_space);

                for (int idx = tid; idx < total_pairs; idx += WG) {
                    const int eid = exp_ids[idx];
                    if (eid >= exp_lo && eid < exp_hi) {
                        const int le = eid - exp_lo;
                        sycl::atomic_ref<int32_t, sycl::memory_order::relaxed,
                                         sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space> ref(cur[le]);
                        const int pos = off[le] + ref.fetch_add(1);
                        s_tok[pos]  = idx / top_k;
                        s_slot[pos] = idx;
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);

                for (int e = tid; e < ne; e += WG) {
                    const int c_tot = cnt[e];
                    if (c_tot <= 0) continue;
                    const int p0 = off[e];
                    const int u0 = u_off[e];
                    for (int c0 = 0; c0 < c_tot; c0 += 4) {
                        const int u = u0 + (c0 >> 2);
                        const int c = (c_tot - c0 < 4) ? (c_tot - c0) : 4;
                        d_u_exp[u] = e;
                        d_u_cnt[u] = c;
                        for (int i = 0; i < c; ++i) {
                            d_u_tok[u * 4 + i]  = s_tok[p0 + c0 + i];
                            d_u_slot[u * 4 + i] = s_slot[p0 + c0 + i];
                        }
                    }
                }
            }
        );
    }));
}

inline void launch_moe_ffn_grouped_small_m(
    sycl::queue& q,
    uint32_t w_gu_type, uint32_t w_down_type, bool use_geglu,
    const uint8_t* W_gate, const uint8_t* W_up, const uint8_t* W_down,
    const float* X, const int32_t* exp_ids, const float* exp_wts,
    float* d_moe_act_scratch, float* out,
    int M, int top_k, int FF_exp, int E,
    bool add_to_out = false,
    int exp_lo = 0, int exp_hi = 1 << 30,
    bool exact_fp32 = false
) {
    const int total_pairs = M * top_k; // <= 256
    const int max_u = total_pairs;
    MoeGroupPlan plan;
    float* d_down_slot = nullptr;
    // Acquire >= 4 * max_u ints in each plan array + total_pairs * E floats for down_slot
    moe_scratch_pool().acquire(q, max_u * 4, max_u * 4, static_cast<size_t>(total_pairs) * E, plan, d_down_slot);

    int32_t* d_n_unique = plan.d_num_tiles;
    int32_t* d_u_exp    = plan.d_tile_exp;
    int32_t* d_u_cnt    = plan.d_tile_start;
    int32_t* d_u_tok    = plan.d_tile_len;
    int32_t* d_u_slot   = plan.d_sorted_tok;

    const double active_exp_est = std::min<double>(
        static_cast<double>(exp_hi - exp_lo),
        static_cast<double>(total_pairs)
    );
    const double gu_b = active_exp_est * static_cast<double>(ggml_row_bytes(w_gu_type, E)) * static_cast<double>(2 * FF_exp);
    const double dn_b = active_exp_est * static_cast<double>(ggml_row_bytes(w_down_type, FF_exp)) * static_cast<double>(E);

    // 1. Tiny 1-WG GPU dedup (<1.5 us, 0 B spill, 0 host sync!)
    prof_set_sub_phase("moe_gate_up", gu_b);
    if (total_pairs <= 64) {
        launch_moe_dedup_small_m(q, exp_ids, M, top_k, exp_lo, exp_hi, d_n_unique, d_u_exp, d_u_cnt, d_u_tok, d_u_slot);
    } else {
        launch_moe_dedup_wide_m(q, exp_ids, M, top_k, exp_lo, exp_hi, d_n_unique, d_u_exp, d_u_cnt, d_u_tok, d_u_slot);
    }

    // 2. Weight-once Grouped Gate+Up+Act -> d_moe_act_scratch[slot, FF_exp]
    auto run_gu = [&](auto tag) {
        constexpr uint32_t T = decltype(tag)::value;
        const size_t rb = ggml_row_bytes(T, E);
        const size_t exp_bytes_gate = rb * static_cast<size_t>(W_up ? FF_exp : (2 * FF_exp));
        const size_t exp_bytes_up   = rb * static_cast<size_t>(FF_exp);
        constexpr int WG_SG = MoeGroupedSmallMGateUpKernel<T, false>::WG_SG;
        constexpr int WG_ROWS = WG_SG * MoeGroupedSmallMGateUpKernel<T, false>::R;
        const int gn = (FF_exp + WG_ROWS - 1) / WG_ROWS;
        if (use_geglu) {
            prof_emit(q.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(max_u, gn * WG_SG * B70_SG), sycl::range<2>(1, WG_SG * B70_SG)),
                MoeGroupedSmallMGateUpKernel<T, true>{
                    W_gate, W_up, X, d_n_unique, d_u_exp, d_u_cnt, d_u_tok, d_u_slot,
                    d_moe_act_scratch, rb, exp_bytes_gate, exp_bytes_up, FF_exp, E
                }
            ));
        } else {
            prof_emit(q.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(max_u, gn * WG_SG * B70_SG), sycl::range<2>(1, WG_SG * B70_SG)),
                MoeGroupedSmallMGateUpKernel<T, false>{
                    W_gate, W_up, X, d_n_unique, d_u_exp, d_u_cnt, d_u_tok, d_u_slot,
                    d_moe_act_scratch, rb, exp_bytes_gate, exp_bytes_up, FF_exp, E
                }
            ));
        }
    };
    switch (w_gu_type) {
        case GGML_Q2_K:   run_gu(std::integral_constant<uint32_t, GGML_Q2_K>{});   break;
        case GGML_Q3_K:   run_gu(std::integral_constant<uint32_t, GGML_Q3_K>{});   break;
        case GGML_Q4_K:   run_gu(std::integral_constant<uint32_t, GGML_Q4_K>{});   break;
        case GGML_Q5_K:   run_gu(std::integral_constant<uint32_t, GGML_Q5_K>{});   break;
        case GGML_Q6_K:   run_gu(std::integral_constant<uint32_t, GGML_Q6_K>{});   break;
        case GGML_Q4_K_P: run_gu(std::integral_constant<uint32_t, GGML_Q4_K_P>{}); break;
        case GGML_Q5_K_P: run_gu(std::integral_constant<uint32_t, GGML_Q5_K_P>{}); break;
        case GGML_Q6_K_P: run_gu(std::integral_constant<uint32_t, GGML_Q6_K_P>{}); break;
        case GGML_Q8_0:   run_gu(std::integral_constant<uint32_t, GGML_Q8_0>{});   break;
        case GGML_BF16:   run_gu(std::integral_constant<uint32_t, GGML_BF16>{});   break;
        default: throw std::runtime_error("launch_moe_ffn_grouped_small_m unsupported gu type");
    }

    // 3. Weight-once Grouped Down -> d_down_slot[slot, E]
    prof_set_sub_phase("moe_down", dn_b);
    auto run_dn = [&](auto tag) {
        constexpr uint32_t T = decltype(tag)::value;
        const size_t rb = ggml_row_bytes(T, FF_exp);
        const size_t exp_bytes = rb * static_cast<size_t>(E);
        if constexpr (T == GGML_Q4_K_P || T == GGML_Q5_K_P) {
            if (exact_fp32) {
                if (FF_exp <= 256) {
                    constexpr int WG_SG = MoeGroupedSmallMDownKernel<T, 4, true>::WG_SG;
                    constexpr int WG_ROWS = WG_SG * MoeGroupedSmallMDownKernel<T, 4, true>::R;
                    const int gn = (E + WG_ROWS - 1) / WG_ROWS;
                    prof_emit(q.parallel_for(
                        sycl::nd_range<2>(sycl::range<2>(max_u, gn * WG_SG * B70_SG), sycl::range<2>(1, WG_SG * B70_SG)),
                        MoeGroupedSmallMDownKernel<T, 4, true>{
                            W_down, d_moe_act_scratch, d_n_unique, d_u_exp, d_u_cnt, d_u_slot,
                            d_down_slot, rb, exp_bytes, E, FF_exp
                        }
                    ));
                } else {
                    constexpr int WG_SG = MoeGroupedSmallMDownKernel<T, 2, true>::WG_SG;
                    constexpr int WG_ROWS = WG_SG * MoeGroupedSmallMDownKernel<T, 2, true>::R;
                    const int gn = (E + WG_ROWS - 1) / WG_ROWS;
                    prof_emit(q.parallel_for(
                        sycl::nd_range<2>(sycl::range<2>(max_u, gn * WG_SG * B70_SG), sycl::range<2>(1, WG_SG * B70_SG)),
                        MoeGroupedSmallMDownKernel<T, 2, true>{
                            W_down, d_moe_act_scratch, d_n_unique, d_u_exp, d_u_cnt, d_u_slot,
                            d_down_slot, rb, exp_bytes, E, FF_exp
                        }
                    ));
                }
                return;
            }
        }
        if (FF_exp <= 256) {
            constexpr int WG_SG = MoeGroupedSmallMDownKernel<T, 4>::WG_SG;
            constexpr int WG_ROWS = WG_SG * MoeGroupedSmallMDownKernel<T, 4>::R;
            const int gn = (E + WG_ROWS - 1) / WG_ROWS;
            prof_emit(q.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(max_u, gn * WG_SG * B70_SG), sycl::range<2>(1, WG_SG * B70_SG)),
                MoeGroupedSmallMDownKernel<T, 4>{
                    W_down, d_moe_act_scratch, d_n_unique, d_u_exp, d_u_cnt, d_u_slot,
                    d_down_slot, rb, exp_bytes, E, FF_exp
                }
            ));
        } else {
            constexpr int WG_SG = MoeGroupedSmallMDownKernel<T, 2>::WG_SG;
            constexpr int WG_ROWS = WG_SG * MoeGroupedSmallMDownKernel<T, 2>::R;
            const int gn = (E + WG_ROWS - 1) / WG_ROWS;
            prof_emit(q.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(max_u, gn * WG_SG * B70_SG), sycl::range<2>(1, WG_SG * B70_SG)),
                MoeGroupedSmallMDownKernel<T, 2>{
                    W_down, d_moe_act_scratch, d_n_unique, d_u_exp, d_u_cnt, d_u_slot,
                    d_down_slot, rb, exp_bytes, E, FF_exp
                }
            ));
        }
    };
    switch (w_down_type) {
        case GGML_Q2_K:   run_dn(std::integral_constant<uint32_t, GGML_Q2_K>{});   break;
        case GGML_Q3_K:   run_dn(std::integral_constant<uint32_t, GGML_Q3_K>{});   break;
        case GGML_Q4_K:   run_dn(std::integral_constant<uint32_t, GGML_Q4_K>{});   break;
        case GGML_Q5_K:   run_dn(std::integral_constant<uint32_t, GGML_Q5_K>{});   break;
        case GGML_Q6_K:   run_dn(std::integral_constant<uint32_t, GGML_Q6_K>{});   break;
        case GGML_Q4_K_P: run_dn(std::integral_constant<uint32_t, GGML_Q4_K_P>{}); break;
        case GGML_Q5_K_P: run_dn(std::integral_constant<uint32_t, GGML_Q5_K_P>{}); break;
        case GGML_Q6_K_P: run_dn(std::integral_constant<uint32_t, GGML_Q6_K_P>{}); break;
        case GGML_Q8_0:   run_dn(std::integral_constant<uint32_t, GGML_Q8_0>{});   break;
        case GGML_BF16:   run_dn(std::integral_constant<uint32_t, GGML_BF16>{});   break;
        default: throw std::runtime_error("launch_moe_ffn_grouped_small_m unsupported down type");
    }

    // 4. Deterministic ascending-k weighted reduce (zero atomics!)
    launch_moe_slot_weighted_reduce(q, d_down_slot, exp_ids, exp_wts, out, M, top_k, E, add_to_out, exp_lo, exp_hi);
}

inline void launch_moe_gate_up_act(
    sycl::queue& q, uint32_t wtype, bool use_geglu,
    const uint8_t* W_gate, const uint8_t* W_up,
    const float* X, const int32_t* exp_ids, float* act_out,
    int M, int top_k, int FF_exp, int K,
    int exp_lo = 0, int exp_hi = 1 << 30, bool allow_iq1s_fp16 = false
) {
    if (wtype == GGML_XEBIT4 && !use_geglu && W_up == nullptr) {
        launch_xebit4_moe_gate_up_act_esimd(q, xebit4_scratch_pool(), kernel_plan::xebit4_plan(), W_gate, X, exp_ids, act_out, M, top_k, FF_exp, K, exp_lo, exp_hi);
        return;
    }
    static const bool use_xmx     = env_flag("B70_XMX_PREFILL", true);
    static const bool use_moe_xmx = env_flag("B70_MOE_XMX", true);
    const size_t n_out = W_up ? static_cast<size_t>(FF_exp) : 2u * static_cast<size_t>(FF_exp);
    if (use_xmx && use_moe_xmx && q.is_in_order() && M > 0 && top_k > 0 && FF_exp > 0 && K > 0 &&
        W_gate && X && exp_ids && act_out &&
        moe_xmx_launch_dims_ok(M, top_k, static_cast<size_t>(K), n_out, exp_lo, exp_hi) &&
        ::b70::dispatch_m(M) >= 4 &&
        (wtype != GGML_IQ1_S || allow_iq1s_fp16) &&
        (!moe_iquant_xmx_type_supported(wtype) || ::b70::dispatch_m(M) >= 64) &&
        moe_xmx_type_supported(wtype, K, static_cast<int>(n_out))) {
        launch_moe_gate_up_act_xmx(q, wtype, use_geglu, W_gate, W_up, X, exp_ids, act_out, M, top_k, FF_exp, K, exp_lo, exp_hi);
        return;
    }
    launch_moe_gate_up_act_scalar(q, wtype, use_geglu, W_gate, W_up, X, exp_ids, act_out, M, top_k, FF_exp, K, exp_lo, exp_hi);
}

inline void launch_moe_down_reduce(
    sycl::queue& q, uint32_t wtype,
    const uint8_t* W_down, const float* act_in,
    const int32_t* exp_ids, const float* exp_wts, float* out,
    int M, int top_k, int E, int FF_exp,
    bool add_to_out = false,
    int exp_lo = 0, int exp_hi = 1 << 30, bool allow_iq1s_fp16 = false
) {
    if (wtype == GGML_XEBIT4) {
        launch_xebit4_moe_down_reduce_esimd(q, xebit4_scratch_pool(), kernel_plan::xebit4_plan(), W_down, act_in, exp_ids, exp_wts, out, M, top_k, E, FF_exp, add_to_out, exp_lo, exp_hi);
        return;
    }
    if ((wtype == GGML_Q5_K || wtype == GGML_Q6_K) && M >= 1 && M <= 8 && ::b70::dispatch_m(M) <= 8 &&
        try_launch_gguf_moe_down_esimd(q, wtype, W_down, act_in, exp_ids, exp_wts, out, M, top_k, E, FF_exp, add_to_out, exp_lo, exp_hi,
                                       nullptr, kernel_plan::gguf_fast_esimd_enabled(), ::b70::prof_emit)) {
        return;
    }
    static const bool use_xmx     = env_flag("B70_XMX_PREFILL", true);
    static const bool use_moe_xmx = env_flag("B70_MOE_XMX", true);
    if (use_xmx && use_moe_xmx && q.is_in_order() && M > 0 && top_k > 0 && E > 0 && FF_exp > 0 &&
        W_down && act_in && exp_ids && exp_wts && out &&
        moe_xmx_launch_dims_ok(M, top_k, static_cast<size_t>(FF_exp),
                               static_cast<size_t>(E), exp_lo, exp_hi) &&
        ::b70::dispatch_m(M) >= 4 &&
        (wtype != GGML_IQ1_S || allow_iq1s_fp16) &&
        (!moe_iquant_xmx_type_supported(wtype) || ::b70::dispatch_m(M) >= 64) &&
        moe_xmx_type_supported(wtype, FF_exp, E)) {
        launch_moe_down_reduce_xmx(q, wtype, W_down, act_in, exp_ids, exp_wts, out, M, top_k, E, FF_exp, add_to_out, exp_lo, exp_hi);
        return;
    }
    launch_moe_down_reduce_scalar(q, wtype, W_down, act_in, exp_ids, exp_wts, out, M, top_k, E, FF_exp, add_to_out, exp_lo, exp_hi);
}

inline void launch_moe_ffn(
    sycl::queue& q,
    uint32_t w_gu_type, uint32_t w_down_type, bool use_geglu,
    const uint8_t* W_gate, const uint8_t* W_up, const uint8_t* W_down,
    const float* X, const int32_t* exp_ids, const float* exp_wts,
    float* d_moe_act_scratch, float* out,
    int M, int top_k, int FF_exp, int E,
    bool add_to_out = false,
    int exp_lo = 0, int exp_hi = 1 << 30,
    int n_exp_total = 0,
    std::optional<bool> exact_fp32_policy = std::nullopt,
    bool reuse_rot_f16 = false
) {
    // Raw IQ1_S DPAS packs FP32 activations to half. Require an explicit
    // fast-mode request, including when just one of the experts uses IQ1_S.
    const bool exact_fp32 = exact_fp32_policy.value_or(w_gu_type == GGML_IQ1_S || w_down_type == GGML_IQ1_S);
    static const bool use_xmx       = env_flag("B70_XMX_PREFILL", true);
    static const bool use_moe_xmx   = env_flag("B70_MOE_XMX", true);
    if (w_gu_type == GGML_XEBIT4 && w_down_type == GGML_XEBIT4 && !use_geglu && W_up == nullptr) {
        if (use_xmx && use_moe_xmx && q.is_in_order() && !exact_fp32 && ::b70::dispatch_m(M) >= 8 && (FF_exp % 64 == 0) && (E % 64 == 0)) {
            launch_moe_ffn_xebit4_xmx(q, W_gate, W_down, X, exp_ids, exp_wts, out, M, top_k, FF_exp, E, add_to_out, exp_lo, exp_hi, n_exp_total, reuse_rot_f16);
            return;
        }
        launch_xebit4_moe_gate_up_act_esimd(q, xebit4_scratch_pool(), kernel_plan::xebit4_plan(), W_gate, X, exp_ids, d_moe_act_scratch, M, top_k, FF_exp, E, exp_lo, exp_hi);
        launch_xebit4_moe_down_reduce_esimd(q, xebit4_scratch_pool(), kernel_plan::xebit4_plan(), W_down, d_moe_act_scratch, exp_ids, exp_wts, out, M, top_k, E, FF_exp, add_to_out, exp_lo, exp_hi);
        return;
    }
    static const int small_m_max    = env_int("B70_MOE_SMALL_M_MAX", 32);
    const int eff_small_m_max = exact_fp32 ? std::max(small_m_max, 64) : small_m_max;
    const int64_t pairs64 = (M > 0 && top_k > 0) ? (static_cast<int64_t>(M) * static_cast<int64_t>(top_k)) : -1;
    const bool small_m_pairs_ok = (pairs64 > 0) && ((pairs64 <= 64) ||
        ((pairs64 <= 512) && (exp_hi > exp_lo) && ((static_cast<int64_t>(exp_hi) - static_cast<int64_t>(exp_lo)) <= B70_MOE_MAX_EXP)));
    if (::b70::dispatch_m(M) >= 2 && M <= eff_small_m_max && small_m_pairs_ok &&
        moe_small_m_type_supported(w_gu_type, E) &&
        moe_small_m_type_supported(w_down_type, FF_exp)) {
        launch_moe_ffn_grouped_small_m(q, w_gu_type, w_down_type, use_geglu,
                                       W_gate, W_up, W_down, X, exp_ids, exp_wts,
                                       d_moe_act_scratch, out, M, top_k, FF_exp, E,
                                       add_to_out, exp_lo, exp_hi, exact_fp32);
        return;
    }
    const size_t n_gu = W_up ? static_cast<size_t>(FF_exp) : 2u * static_cast<size_t>(FF_exp);
    const bool iquant_gu = moe_iquant_xmx_type_supported(w_gu_type);
    const bool iquant_dn = moe_iquant_xmx_type_supported(w_down_type);
    const bool iquant_xmx = iquant_gu || iquant_dn;
    const size_t max_k = std::max(static_cast<size_t>(E), static_cast<size_t>(FF_exp));
    const size_t max_rows = std::max(n_gu, static_cast<size_t>(E));
    if (use_xmx && use_moe_xmx && q.is_in_order() && M > 0 && top_k > 0 && FF_exp > 0 && E > 0 &&
        W_gate && W_down && X && exp_ids && exp_wts && out &&
        moe_xmx_launch_dims_ok(M, top_k, max_k, max_rows, exp_lo, exp_hi, n_exp_total) &&
        ::b70::dispatch_m(M) >= 4 && (FF_exp % 32 == 0) &&
        (!iquant_xmx || (!exact_fp32 && ::b70::dispatch_m(M) >= 64)) &&
        moe_xmx_type_supported(w_gu_type, E, static_cast<int>(n_gu)) &&
        moe_xmx_type_supported(w_down_type, FF_exp, E)) {
        launch_moe_ffn_xmx(q, w_gu_type, w_down_type, use_geglu, W_gate, W_up, W_down,
                           X, exp_ids, exp_wts, out, M, top_k, FF_exp, E, add_to_out, exp_lo, exp_hi, n_exp_total);
        return;
    }
    if (exact_fp32 && iquant_gu) {
        launch_moe_gate_up_act_scalar(q, w_gu_type, use_geglu, W_gate, W_up, X, exp_ids, d_moe_act_scratch,
                                      M, top_k, FF_exp, E, exp_lo, exp_hi);
    } else {
        launch_moe_gate_up_act(q, w_gu_type, use_geglu, W_gate, W_up, X, exp_ids, d_moe_act_scratch,
                               M, top_k, FF_exp, E, exp_lo, exp_hi, !exact_fp32);
    }
    if (exact_fp32 && iquant_dn) {
        launch_moe_down_reduce_scalar(q, w_down_type, W_down, d_moe_act_scratch, exp_ids, exp_wts, out,
                                      M, top_k, E, FF_exp, add_to_out, exp_lo, exp_hi);
    } else {
        launch_moe_down_reduce(q, w_down_type, W_down, d_moe_act_scratch, exp_ids, exp_wts, out,
                               M, top_k, E, FF_exp, add_to_out, exp_lo, exp_hi, !exact_fp32);
    }
}

// -----------------------------------------------------------------------------
// 6. GPU Embedding Lookup (with optional scale) & Deterministic Argmax (single or batched!)
// -----------------------------------------------------------------------------
struct InlineTokens8 {
    int32_t ids[8] = {0, 0, 0, 0, 0, 0, 0, 0};
};
using InlineTokens4 = InlineTokens8;

// Wave-8E relaxed speculative acceptance: target logit of each drafted token on this vocab shard.
// Row j (0 <= j < n_draft <= 8) of logits[local_vocab] holds the scores of verify row j; the draft
// checked against row j is toks.ids[j]. Writes out_vals[j] = logits[j][toks.ids[j] - vocab_offset]
// when the token lives on this shard, else -1e38f, so a max over TP ranks is the exact logit.
// One 16-lane work-group, no SLM, constant-index token select (0 B private): it runs on the same
// in-order queue right after the argmax, so the argmax's packed D2H copy carries its output.
inline void launch_gather_draft_logits(
    sycl::queue& q, const float* logits, int local_vocab, int vocab_offset,
    InlineTokens8 toks, int n_draft, float* out_vals
) {
    if (n_draft <= 0) return;
    if (n_draft > 8) throw std::invalid_argument("launch_gather_draft_logits: n_draft must be <= 8");
    prof_emit(q.parallel_for(sycl::nd_range<1>(16, 16), [=](sycl::nd_item<1> it) {
        const int j = static_cast<int>(it.get_global_id(0));
        if (j >= n_draft) return;
        const int32_t tok = (j == 0 ? toks.ids[0]
                           : j == 1 ? toks.ids[1]
                           : j == 2 ? toks.ids[2]
                           : j == 3 ? toks.ids[3]
                           : j == 4 ? toks.ids[4]
                           : j == 5 ? toks.ids[5]
                           : j == 6 ? toks.ids[6]
                                    : toks.ids[7]);
        const int64_t li = static_cast<int64_t>(tok) - static_cast<int64_t>(vocab_offset);
        out_vals[j] = (li >= 0 && li < static_cast<int64_t>(local_vocab))
            ? logits[static_cast<size_t>(j) * static_cast<size_t>(local_vocab) + static_cast<size_t>(li)]
            : -1e38f;
    }));
}

#endif // B70_SHARED_HOST_ONLY

// Shared scalar decode for host checks and the device lookup. A 22-byte stride
// leaves alternate qh words unaligned, so ggml_elem::q5_0 assembles them bytewise.
inline float dequant_q5_0_elem_cpu(const uint8_t* row, int k) {
    return ggml_elem::q5_0(row + static_cast<size_t>(k / 32) * 22, k & 31);
}

// Wave-22Y: every GGML block format the engine reads, so a GGUF's token_embd type is never the reason it fails to
// load. The I-quants decode with the iquant_detail DeviceLut (launch_embed_lookup passes it); each element equals
// gguf.hpp dequant_row's bit for bit.
inline constexpr bool is_embed_lookup_supported(uint32_t wtype) noexcept {
    switch (wtype) {
        case GGML_Q4_0: case GGML_Q5_0: case GGML_Q8_0:
        case GGML_Q2_K: case GGML_Q3_K: case GGML_Q4_K: case GGML_Q5_K: case GGML_Q6_K:
        case GGML_IQ1_S: case GGML_IQ1_M: case GGML_IQ2_XXS: case GGML_IQ2_XS: case GGML_IQ2_S:
        case GGML_IQ3_XXS: case GGML_IQ3_S: case GGML_IQ4_NL: case GGML_IQ4_XS:
        case GGML_MXFP4: case GGML_F16: case GGML_BF16: case GGML_F32:
            return true;
        default:
            return false;
    }
}

inline constexpr bool embed_lookup_needs_lut(uint32_t wtype) noexcept {
    return wtype == GGML_IQ1_S || wtype == GGML_IQ1_M || wtype == GGML_IQ2_XXS || wtype == GGML_IQ2_XS ||
           wtype == GGML_IQ2_S || wtype == GGML_IQ3_XXS || wtype == GGML_IQ3_S;
}

inline void require_embed_lookup_supported(std::string_view tensor_name, uint32_t wtype) {
    if (!is_embed_lookup_supported(wtype)) {
        throw std::runtime_error(
            "Unsupported embedding tensor type for " + std::string(tensor_name) + ": " +
            std::string(ggml_type_name(wtype)) + " (" + std::to_string(wtype) + ")");
    }
}

#ifndef B70_SHARED_HOST_ONLY
// One work-item per output element, GRF 128 (0 B spill / private on bmg-g31, audited by test_w22y_quant_compat.py).
// wtype is uniform across the launch, so the type chain never diverges.
struct EmbedLookupKernel {
    const uint8_t* W;
    const int32_t* token_ids;
    float* out;
    const iquant_detail::DeviceLut* lut;
    size_t row_bytes;
    uint32_t wtype;
    int M, embd;
    float scale;
    InlineTokens8 inline_toks;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<2> it) const {
        int m = static_cast<int>(it.get_global_id(0));
        int k = static_cast<int>(it.get_global_id(1));
        if (m >= M || k >= embd) return;
        int tok = token_ids ? token_ids[m]
                            : (m == 0 ? inline_toks.ids[0]
                             : m == 1 ? inline_toks.ids[1]
                             : m == 2 ? inline_toks.ids[2]
                             : m == 3 ? inline_toks.ids[3]
                             : m == 4 ? inline_toks.ids[4]
                             : m == 5 ? inline_toks.ids[5]
                             : m == 6 ? inline_toks.ids[6]
                                      : inline_toks.ids[7]);
        if (tok < 0) {
            out[static_cast<size_t>(m) * embd + k] = 0.0f;
            return;
        }
        const uint8_t* row = W + static_cast<size_t>(tok) * row_bytes;
        float val = 0.0f;
        if (wtype == GGML_Q8_0) {
            int b = k / 32, i = k & 31;
            const uint8_t* blk = row + static_cast<size_t>(b) * 34;
            val = f16_bits_to_f32(rd_u16(blk)) * static_cast<float>(reinterpret_cast<const int8_t*>(blk + 2)[i]);
        } else if (wtype == GGML_Q4_0) {
            int b = k / 32, i = k & 31;
            const uint8_t* blk = row + static_cast<size_t>(b) * 18;
            uint8_t byte = blk[2 + (i & 15)];
            int qv = (i < 16) ? (byte & 0x0F) - 8 : (byte >> 4) - 8;
            val = f16_bits_to_f32(rd_u16(blk)) * static_cast<float>(qv);
        } else if (wtype == GGML_Q5_0) {
            val = dequant_q5_0_elem_cpu(row, k);
        } else if (wtype == GGML_Q2_K) {
            val = dequant_k23_value<GGML_Q2_K>(row + static_cast<size_t>(k / 256) * 84, k & 255);
        } else if (wtype == GGML_Q3_K) {
            val = dequant_k23_value<GGML_Q3_K>(row + static_cast<size_t>(k / 256) * 110, k & 255);
        } else if (wtype == GGML_IQ1_S) {
            val = iquant_detail::iq1s_weight(row + static_cast<size_t>(k / 256) * 50, lut, k & 255);
        } else if (wtype == GGML_IQ1_M) {
            val = iquant_detail::iq1m_weight(row + static_cast<size_t>(k / 256) * 56, lut, k & 255);
        } else if (wtype == GGML_IQ2_XXS) {
            val = iquant_detail::iq2xxs_weight(row + static_cast<size_t>(k / 256) * 66, lut, k & 255);
        } else if (wtype == GGML_IQ2_XS) {
            val = iquant_detail::iq2xs_weight(row + static_cast<size_t>(k / 256) * 74, lut, k & 255);
        } else if (wtype == GGML_IQ2_S) {
            val = iquant_detail::iq2s_weight(row + static_cast<size_t>(k / 256) * 82, lut, k & 255);
        } else if (wtype == GGML_IQ3_XXS) {
            val = iquant_detail::iq3xxs_weight(row + static_cast<size_t>(k / 256) * 98, lut, k & 255);
        } else if (wtype == GGML_IQ3_S) {
            val = iquant_detail::iq3s_weight(row + static_cast<size_t>(k / 256) * 110, lut, k & 255);
        } else if (wtype == GGML_MXFP4) {
            val = iquant_detail::mxfp4_weight(row + static_cast<size_t>(k / 32) * 17, k & 31);
        } else if (wtype == GGML_Q4_K) {
            int b = k / 256, r = k & 255;
            const uint8_t* blk = row + static_cast<size_t>(b) * 144;
            float d = f16_bits_to_f32(rd_u16(blk)), dmin = f16_bits_to_f32(rd_u16(blk + 2));
            int grp = r / 64, sub = (r % 64) / 32, l = r & 31;
            uint8_t sc, mn; get_scale_min_k4(grp * 2 + sub, blk + 4, sc, mn);
            uint8_t byte = blk[16 + grp * 32 + l];
            int qv = (sub == 0) ? (byte & 0x0F) : (byte >> 4);
            val = d * static_cast<float>(sc) * static_cast<float>(qv) - dmin * static_cast<float>(mn);
        } else if (wtype == GGML_Q5_K) {
            int b = k / 256, r = k & 255;
            const uint8_t* blk = row + static_cast<size_t>(b) * 176;
            float d = f16_bits_to_f32(rd_u16(blk)), dmin = f16_bits_to_f32(rd_u16(blk + 2));
            int grp = r / 64, sub = (r % 64) / 32, l = r & 31;
            uint8_t sc, mn; get_scale_min_k4(grp * 2 + sub, blk + 4, sc, mn);
            uint8_t byte = blk[48 + grp * 32 + l], hb = blk[16 + l];
            uint8_t bit = static_cast<uint8_t>(1u << (grp * 2 + sub));
            int qv = ((sub == 0) ? (byte & 0x0F) : (byte >> 4)) + ((hb & bit) ? 16 : 0);
            val = d * static_cast<float>(sc) * static_cast<float>(qv) - dmin * static_cast<float>(mn);
        } else if (wtype == GGML_Q6_K) {
            int b = k / 256, r = k & 255;
            const uint8_t* blk = row + static_cast<size_t>(b) * 210;
            int half_idx = r / 128, hr = r & 127, qpart = hr / 32, l = hr & 31;
            const uint8_t* ql = blk + half_idx * 64, *qh = blk + 128 + half_idx * 32;
            const int8_t*  sc = reinterpret_cast<const int8_t*>(blk + 192) + half_idx * 8;
            float d = f16_bits_to_f32(rd_u16(blk + 208));
            int is = l / 16, qv = 0, sci = 0;
            if (qpart == 0)      { qv = (ql[l]      & 0xF) | (((qh[l] >> 0) & 3) << 4); sci = is + 0; }
            else if (qpart == 1) { qv = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4); sci = is + 2; }
            else if (qpart == 2) { qv = (ql[l]      >>  4) | (((qh[l] >> 4) & 3) << 4); sci = is + 4; }
            else                 { qv = (ql[l + 32] >>  4) | (((qh[l] >> 6) & 3) << 4); sci = is + 6; }
            val = d * static_cast<float>(sc[sci]) * static_cast<float>(qv - 32);
        } else if (wtype == GGML_IQ4_NL) {
            int b = k / 32, i = k & 31;
            const uint8_t* blk = row + static_cast<size_t>(b) * 18;
            uint8_t byte = blk[2 + (i & 15)];
            val = f16_bits_to_f32(rd_u16(blk)) * iq4nl_val((i < 16) ? (byte & 0x0F) : (byte >> 4));
        } else if (wtype == GGML_IQ4_XS) {
            int b = k / 256, r = k & 255;
            const uint8_t* blk = row + static_cast<size_t>(b) * 136;
            float d = f16_bits_to_f32(rd_u16(blk));
            uint16_t scales_h = rd_u16(blk + 2);
            const uint8_t* scales_l = blk + 4;
            int ib = r / 32, j = r & 31;
            int ls = ((scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0F) | (((scales_h >> (2 * ib)) & 3) << 4);
            uint8_t byte = blk[8 + ib * 16 + (j & 15)];
            val = d * static_cast<float>(ls - 32) * iq4nl_val((j < 16) ? (byte & 0x0F) : (byte >> 4));
        } else if (wtype == GGML_F16) {
            val = f16_bits_to_f32(rd_u16(row + k * 2));
        } else if (wtype == GGML_BF16) {
            val = bf16_bits_to_f32(rd_u16(row + k * 2));
        } else if (wtype == GGML_F32) {
            val = rd_f32(row + k * 4);
        }
        out[static_cast<size_t>(m) * embd + k] = val * scale;
    }
};

inline void launch_embed_lookup(
    sycl::queue& q, uint32_t wtype, const uint8_t* W, const int32_t* token_ids,
    float* out, int M, int embd, float scale = 1.0f, InlineTokens8 inline_toks = {}
) {
    if (!is_embed_lookup_supported(wtype))
        throw std::runtime_error("launch_embed_lookup unsupported type: " + std::to_string(wtype));
    const auto* lut = embed_lookup_needs_lut(wtype) ? iquant_detail::device_lut(q) : nullptr;
    if (embed_lookup_needs_lut(wtype) && !lut)
        throw std::runtime_error(std::string(ggml_type_name(wtype)) + " embedding LUT allocation failed");
    const size_t row_bytes = ggml_row_bytes(wtype, embd);
    const int wg = 256;
    const int blocks_per_row = (embd + wg - 1) / wg;
    prof_emit(q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(M, blocks_per_row * wg), sycl::range<2>(1, wg)),
        EmbedLookupKernel{W, token_ids, out, lut, row_bytes, wtype, M, embd, scale, inline_toks}));
}

// Batched Deterministic Argmax (handles B=1 single decode OR B<=32 wide batching!)
inline void launch_argmax_batched(sycl::queue& q, const float* logits, int B, int vocab_size, int32_t* out_ids) {
    constexpr int WG = 256;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smax(WG, h);
        sycl::local_accessor<int32_t, 1> sidx(WG, h);
        h.parallel_for(sycl::nd_range<1>(B * WG, WG), [=](sycl::nd_item<1> it) {
            int b = static_cast<int>(it.get_group(0));
            int tid = static_cast<int>(it.get_local_id(0));
            const float* lb = logits + static_cast<size_t>(b) * vocab_size;
            float best_v = -1e38f;
            int32_t best_i = 0;
            for (int i = tid; i < vocab_size; i += WG) {
                float v = lb[i];
                if (v > best_v) { best_v = v; best_i = i; }
            }
            smax[tid] = best_v;
            sidx[tid] = best_i;
            it.barrier(sycl::access::fence_space::local_space);
            for (int stride = WG / 2; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    float ov = smax[tid + stride];
                    int32_t oi = sidx[tid + stride];
                    if (ov > smax[tid] || (ov == smax[tid] && oi < sidx[tid])) {
                        smax[tid] = ov;
                        sidx[tid] = oi;
                    }
                }
                it.barrier(sycl::access::fence_space::local_space);
            }
            if (tid == 0) out_ids[b] = sidx[0];
        });
    }));
}

inline void launch_argmax(sycl::queue& q, const float* logits, int vocab_size, int32_t* out_id) {
    launch_argmax_batched(q, logits, 1, vocab_size, out_id);
}
#endif // B70_SHARED_HOST_ONLY

} // namespace b70
