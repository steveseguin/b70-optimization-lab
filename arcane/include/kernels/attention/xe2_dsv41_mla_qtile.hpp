#pragma once
// Wave-21L Track A (Z160). Multi-query MLA DPAS prefill: one 32-thread work-group owns
// QM (8 or 16) consecutive query tokens x 32 heads and runs them back to back.
//
// Per query the arithmetic is exactly H32_SPLIT_SLM with PACK_HF_SX (same 16-key tiles
// relative to each query's own window start, same Q2P2 DPAS order, same online softmax,
// same epilogue), so the output is expected to be memcmp-equal to H32_SPLIT_SLM.
// What changes per work-group:
//  * the inverse-RoPE cos / sin table for the QM positions is computed once by all 32
//    threads (same scalar sycl::cos / sycl::sin calls on the same FP32 angles) instead
//    of 32 serial pairs on each ds == 7 thread for every query;
//  * the SWA rows of consecutive queries stay hot in the same Xe-core L1;
//  * GATHER arm: one LSC gather (16 keys x 8 dwords, SoA result == K VNNI tile) per
//    thread and tile replaces 16 block loads plus the software K transpose.
// A resident shared SWA K / V window in SLM is not possible here: 135..143 rows x 2 KiB
// (K and V VNNI) per row is 270..286 KiB, and the 32 x 512 FP32 accumulators of a
// second query do not fit in 128 GRF.
#include "xe2_dsv41_mla_dpas.hpp"

#include <cstdint>
#include <cstdlib>

namespace b70::dsv41_attn {
namespace qtile_detail {

enum class QTileArm : int { QM8_GATHER = 1, QM8_BLOCK = 2, QM16_GATHER = 3 };

constexpr int arm_qm(QTileArm a) { return a == QTileArm::QM16_GATHER ? 16 : 8; }
constexpr bool arm_gather(QTileArm a) { return a != QTileArm::QM8_BLOCK; }
constexpr bool valid_arm(int a) { return a >= 1 && a <= 3; }

// The graph requests QM8_BLOCK. Keep explicit requests intact in auto mode
// so direct callers can still compare all three arms in one process.
inline QTileArm resolve_qtile_arm(QTileArm requested) noexcept {
    const char* value = std::getenv("B70_DSV41_MLA_QTILE_ARM");
    if (value && value[0] && !value[1] && valid_arm(value[0] - '0'))
        return static_cast<QTileArm>(value[0] - '0');
    return requested;
}

// Work-groups for M tokens: M / QM query blocks x 2 halves of 64 heads.
constexpr int qtile_work_groups(int M, int QM) { return (M / QM) * 2; }

// SLM: H32 split budget (51,392 B) + the QM x 32 (cos, -sin) table.
constexpr uint32_t qtile_slm_bytes(int QM) { return 51392u + static_cast<uint32_t>(QM) * 256u; }

// Rows of the union causal SWA window of queries [m0, m0 + QM) (diagnostic only).
constexpr int qtile_union_rows(int pos_first, int QM) {
    const int len_first = (pos_first + 1 < kSwa) ? (pos_first + 1) : kSwa;
    return len_first + QM - 1;
}

// Host-side argument validation; nullptr when the call is valid.
inline const char* qtile_invalid_reason(int M, int QM, int pos0, int ratio, int k_sel, bool in_order,
                                        const void* q_rot, const void* kv_rot, const void* sinks,
                                        const void* comp, const void* topk, const void* ring,
                                        const void* scratch, const void* out_hf, const void* out_sx) {
    const auto mis = [](const void* p, uintptr_t a) { return reinterpret_cast<uintptr_t>(p) % a != 0; };
    if (!in_order) return "DSV41 MLA qtile requires an in-order queue";
    if (QM != 8 && QM != 16) return "DSV41 MLA qtile QM must be 8 or 16";
    if (M != 256 && M != 512) return "DSV41 MLA qtile M must be 256 or 512";
    if (M % QM) return "DSV41 MLA qtile M must be a multiple of QM";
    if (pos0 < 0 || pos0 > INT32_MAX - M) return "DSV41 MLA qtile invalid token range";
    if (ratio < 0 || ratio > 2) return "DSV41 MLA qtile invalid ratio";
    if (k_sel < 0 || k_sel > kTopK) return "DSV41 MLA qtile invalid k_sel";
    const bool sparse = ratio && k_sel;
    if (!q_rot || !kv_rot || !sinks || !ring || !scratch || !out_hf || !out_sx)
        return "DSV41 MLA qtile null buffer";
    if (sparse && (!comp || !topk)) return "DSV41 MLA qtile sparse layer needs comp rows and top-k";
    if (mis(q_rot, 64) || mis(kv_rot, 4) || mis(sinks, 4)) return "DSV41 MLA qtile misaligned FP32 input";
    if (mis(ring, 4) || mis(scratch, 4) || (sparse && (mis(comp, 4) || mis(topk, 64))))
        return "DSV41 MLA qtile misaligned FP16 / index buffer";
    if (mis(out_hf, 64) || mis(out_sx, 64)) return "DSV41 MLA qtile outputs must be 64-byte aligned";
    return nullptr;
}

} // namespace qtile_detail
} // namespace b70::dsv41_attn

#ifndef B70_SHARED_HOST_ONLY
namespace b70::dsv41_attn {
namespace qtile_detail {

#ifndef B70_XE_LPG
template <int QM, bool GATHER>
struct Dsv41MlaQTilePrefillKernel {
    using Base = dpas_detail::GroupedMlaDpasKernel<4, false, true, true, true>;
    static constexpr int RC = 8, D_SLICES = 8, BK = 16, H_PER_WG = 32, WG_THREADS = 32;
    static constexpr int ROW_DWORDS = 8;
    static constexpr uint32_t SLM_K_OFF = Base::SLM_K_OFF, SLM_V_OFF = Base::SLM_V_OFF;
    static constexpr uint32_t SLM_SCORE_OFF = Base::SLM_SCORE_OFF, SLM_PHI_OFF = Base::SLM_PHI_OFF;
    static constexpr uint32_t SLM_PLO_OFF = Base::SLM_PLO_OFF, SLM_ALPHA_OFF = Base::SLM_ALPHA_OFF;
    static constexpr uint32_t SLM_MASK_OFF = Base::SLM_MASK_OFF;
    static constexpr uint32_t SLM_ROPE_OFF = Base::SLM_TOTAL_BYTES;   // [QM][32] cos, then [QM][32] -sin
    static constexpr uint32_t SLM_TOTAL_BYTES = SLM_ROPE_OFF + static_cast<uint32_t>(QM) * 256u;
    static_assert(QM == 8 || QM == 16);
    static_assert(Base::SLM_TOTAL_BYTES == 51392u && SLM_TOTAL_BYTES == qtile_slm_bytes(QM));
    static_assert(Base::WG_THREADS == WG_THREADS && Base::ROW_DWORDS == ROW_DWORDS && Base::H_PER_WG == H_PER_WG);

    const float* q_rot_dev;
    const float* attn_sinks_dev;
    const sycl::half* scratch_win_f16;
    const sycl::half* comp_rows_f16;
    const int32_t* topk_sorted_dev;
    int pos0;
    int prev;
    int ratio;
    int selected;
    float scale;
    detail::Rope rope;
    sycl::half* attn_out_hf_dev;
    float* attn_out_sx_dev;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM_TOTAL_BYTES>();
        const int group = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_id(1));
        const int block = group >> 1;
        const int h_wg = group & 1;
        const int qg = tid >> 3;
        const int ds = tid & 7;
        const int h0 = h_wg * H_PER_WG + qg * RC;
        const int m0 = block * QM;

        // Inverse-RoPE table: thread tid owns pair p = tid of every query in the block.
        // Same serial theta chain and expressions as the H32 epilogue (bit-identical).
        {
            const int p = tid;
            for (int q = 0; q < QM; ++q) {
                float theta = static_cast<float>(pos0 + m0 + q);
                for (int j = 0; j < p; ++j) theta *= rope.theta_step;
                float a = theta;
                if (rope.yarn) {
                    const float y = (static_cast<float>(p) - rope.low) / (rope.high - rope.low);
                    const float ramp = 1.0f - (y < 0.0f ? 0.0f : (y > 1.0f ? 1.0f : y));
                    a = (theta * (1.0f / 16.0f)) * (1.0f - ramp) + theta * ramp;
                }
                es::slm_scalar_store<float>(SLM_ROPE_OFF + static_cast<uint32_t>((q * 32 + p) * 4),
                                            sycl::cos(a) * rope.magnitude);
                es::slm_scalar_store<float>(SLM_ROPE_OFF + static_cast<uint32_t>((QM * 32 + q * 32 + p) * 4),
                                            -sycl::sin(a) * rope.magnitude);
            }
        }
        es::barrier();

        for (int q = 0; q < QM; ++q) run_query(m0 + q, q, tid, qg, ds, h0);
    }

    ESIMD_INLINE void run_query(int m, int q, int tid, int qg, int ds, int h0) const {
        using hf = sycl::half;
        constexpr auto a4 = es::properties{es::alignment<4>};
        const int pos = pos0 + m;
        const int visible = ratio ? (pos + 1) / ratio : 0;
        const int len = (pos + 1 < kSwa) ? (pos + 1) : kSwa;
        const hf* raw_base = scratch_win_f16 + static_cast<size_t>(prev + m + 1 - len) * kHeadDim;
        const int32_t* topk_m = selected ? (topk_sorted_dev + static_cast<size_t>(m) * selected) : nullptr;
        const float* q_m = q_rot_dev + static_cast<size_t>(m) * kHeads * kHeadDim;

        es::simd<hf, RC * 16> q_hi[4], q_lo[4];
        es::simd<float, RC * 16> acc[4];
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            acc[dt] = 0.0f;
            const int d = ds * 64 + dt * 16;
            #pragma unroll
            for (int r = 0; r < RC; ++r) {
                const es::simd<float, 16> qf =
                    es::block_load<float, 16>(q_m + static_cast<size_t>(h0 + r) * kHeadDim + d, a4);
                const es::simd<hf, 16> qh(qf);
                q_hi[dt].template select<16, 1>(r * 16) = qh;
                q_lo[dt].template select<16, 1>(r * 16) = es::simd<hf, 16>(qf - es::simd<float, 16>(qh));
            }
        }

        const float sink = attn_sinks_dev[h0 + ds];
        float my_m_run = sink;
        float my_l_run = ((std::bit_cast<uint32_t>(sink) & 0x7f800000u) != 0x7f800000u) ? 1.0f : 0.0f;

        const int n_raw_tiles = (len + BK - 1) / BK;
        const int n_comp_tiles = (selected + BK - 1) / BK;
        const int total_tiles = n_raw_tiles + n_comp_tiles;
        const es::simd<int32_t, 16> lane(0, 1);

        for (int t_idx = 0; t_idx < total_tiles; ++t_idx) {
            const bool is_raw = (t_idx < n_raw_tiles);
            const int tile_base = is_raw ? (t_idx * BK) : ((t_idx - n_raw_tiles) * BK);
            es::simd<int32_t, 16> vmask;
            es::simd<uint32_t, 16> byte_off;
            const hf* base;
            if (is_raw) {
                vmask = es::simd<int32_t, 16>(lane < (len - tile_base));
                base = raw_base + static_cast<size_t>(tile_base) * kHeadDim;
                byte_off = es::simd<uint32_t, 16>(lane) * static_cast<uint32_t>(kHeadDim * 2);
            } else {
                es::simd<int32_t, 16> ids(-1);
                if (tile_base + 16 <= selected) {
                    ids = es::block_load<int32_t, 16>(topk_m + tile_base, a4);
                } else {
                    const int n_rem = selected - tile_base;
                    for (int k = 0; k < n_rem; ++k) ids[k] = topk_m[tile_base + k];
                }
                const es::simd_mask<16> ok = (ids >= 0) & (ids < visible);
                if (!ok.any()) continue;   // uniform across the work-group
                vmask = es::simd<int32_t, 16>(ok);
                base = comp_rows_f16;
                es::simd<int32_t, 16> safe = ids;
                safe.merge(0, !ok);
                byte_off = es::simd<uint32_t, 16>(safe) * static_cast<uint32_t>(kCompRowHalfs * 2);
            }
            if (tid == 0) es::slm_block_store<int32_t, 16>(SLM_MASK_OFF, vmask);

            const int d_u32 = tid * ROW_DWORDS;
            es::simd<uint32_t, ROW_DWORDS> r_wide[16];
            if constexpr (GATHER) {
                // SoA result: kb[j * 16 + k] = dword (d_u32 + j) of row k == transpose_vnni_k.
                const es::simd_mask<16> on = vmask != 0;
                const es::simd<uint32_t, 16> off = byte_off + static_cast<uint32_t>(d_u32 * 4);
                es::simd<uint32_t, 16 * ROW_DWORDS> kb = es::gather<uint32_t, 16 * ROW_DWORDS, ROW_DWORDS>(
                    reinterpret_cast<const uint32_t*>(base), off, on);
                #pragma unroll
                for (int j = 0; j < ROW_DWORDS; ++j)
                    kb.template select<16, 1>(j * 16).merge(0u, !on);
                es::slm_block_store<uint32_t, 16 * ROW_DWORDS>(SLM_K_OFF + static_cast<uint32_t>(tid * 512), kb);
                #pragma unroll
                for (int k = 0; k < 16; ++k) r_wide[k] = kb.template select<ROW_DWORDS, 16>(k);
            } else {
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const uint32_t* row = reinterpret_cast<const uint32_t*>(
                        reinterpret_cast<const char*>(base) + static_cast<uint32_t>(byte_off[k]));
                    r_wide[k] = vmask[k] ? es::block_load<uint32_t, ROW_DWORDS>(row + d_u32, a4)
                                         : es::simd<uint32_t, ROW_DWORDS>(0u);
                }
                dpas_detail::store_chunk_to_slm<true>(r_wide, tid, SLM_K_OFF);
            }
            es::barrier();
            dpas_detail::store_chunk_to_slm<false>(r_wide, tid, SLM_V_OFF);

            {
                es::simd<float, RC * 16> sc = 0.0f;
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    const int tile = ds * 4 + dt;
                    const es::simd<hf, 256> kbh =
                        es::slm_block_load<hf, 256>(SLM_K_OFF + static_cast<uint32_t>(tile * 512));
                    sc = xmx::dpas<8, RC, float>(sc, kbh, q_hi[dt]);
                    sc = xmx::dpas<8, RC, float>(sc, kbh, q_lo[dt]);
                }
                #pragma unroll
                for (int r = 0; r < RC; ++r) {
                    const uint32_t off = SLM_SCORE_OFF + static_cast<uint32_t>(((qg * RC + r) * D_SLICES + ds) * 16 * 4);
                    es::slm_block_store<float, 16>(off, sc.template select<16, 1>(r * 16));
                }
            }
            es::barrier();

            {
                es::simd<float, 16> s_vec = 0.0f;
                const uint32_t s_base = SLM_SCORE_OFF + static_cast<uint32_t>((qg * RC + ds) * D_SLICES * 16 * 4);
                #pragma unroll
                for (int d_it = 0; d_it < D_SLICES; ++d_it)
                    s_vec += es::slm_block_load<float, 16>(s_base + static_cast<uint32_t>(d_it * 16 * 4));
                s_vec *= scale;

                const es::simd<int32_t, 16> vm = es::slm_block_load<int32_t, 16>(SLM_MASK_OFF);
                const bool any_valid = (vm != 0).any();
                es::simd<hf, 16> p_hi_row(hf(0.0f));
                es::simd<hf, 16> p_lo_row(hf(0.0f));
                float alpha = 1.0f;
                if (any_valid) {
                    s_vec.merge(-std::numeric_limits<float>::infinity(), vm == 0);
                    const float block_max = es::hmax<float>(s_vec);
                    const float new_max = (block_max > my_m_run) ? block_max : my_m_run;
                    alpha = (my_l_run > 0.0f) ? ((my_m_run == new_max) ? 1.0f : sycl::exp(my_m_run - new_max)) : 0.0f;
                    es::simd<float, 16> diff = s_vec - new_max;
                    diff.merge(-88.0f, vm == 0);
                    es::simd<float, 16> p_vec = es::exp(diff);
                    p_vec.merge(0.0f, vm == 0);
                    my_l_run = my_l_run * alpha + es::reduce<float>(p_vec, std::plus<>{});
                    my_m_run = new_max;
                    p_hi_row = es::simd<hf, 16>(p_vec);
                    p_lo_row = es::simd<hf, 16>(p_vec - es::simd<float, 16>(p_hi_row));
                }
                es::slm_block_store<hf, 16>(SLM_PHI_OFF + static_cast<uint32_t>((qg * RC + ds) * 32), p_hi_row);
                es::slm_block_store<hf, 16>(SLM_PLO_OFF + static_cast<uint32_t>((qg * RC + ds) * 32), p_lo_row);
                es::slm_scalar_store<float>(SLM_ALPHA_OFF + static_cast<uint32_t>((qg * RC + ds) * 4), alpha);
            }
            es::barrier();

            {
                const es::simd<float, 8> alphas = es::slm_block_load<float, 8>(SLM_ALPHA_OFF + static_cast<uint32_t>(qg * 32));
                const es::simd<hf, RC * 16> p_hi = es::slm_block_load<hf, RC * 16>(SLM_PHI_OFF + static_cast<uint32_t>(qg * 256));
                const es::simd<hf, RC * 16> p_lo = es::slm_block_load<hf, RC * 16>(SLM_PLO_OFF + static_cast<uint32_t>(qg * 256));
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
                    const es::simd<hf, 256> vb = es::slm_block_load<hf, 256>(SLM_V_OFF + static_cast<uint32_t>(tile * 512));
                    acc[dt] = xmx::dpas<8, RC, float>(acc[dt], vb, p_hi);
                    acc[dt] = xmx::dpas<8, RC, float>(acc[dt], vb, p_lo);
                }
            }
        }
        es::barrier();

        const float inv_l = (my_l_run > 0.0f) ? (1.0f / my_l_run) : 0.0f;
        es::slm_scalar_store<float>(SLM_ALPHA_OFF + static_cast<uint32_t>((qg * RC + ds) * 4), inv_l);
        es::barrier();
        const es::simd<float, 8> invs = es::slm_block_load<float, 8>(SLM_ALPHA_OFF + static_cast<uint32_t>(qg * 32));
        store_packed(m, q, h0, ds, invs, acc);
    }

    // H32 store_packed with the RoPE table read from SLM.
    ESIMD_INLINE void store_packed(int m, int q, int h0, int ds, const es::simd<float, 8>& invs,
                                   es::simd<float, RC * 16> (&acc)[4]) const {
        constexpr int kBlocksPerToken = kHeads * kHeadDim / 32;
        sycl::half* hf_m = attn_out_hf_dev + static_cast<size_t>(m) * kHeads * kHeadDim;
        es::simd<float, 2 * RC> sums;
        if (ds < 7) {
            #pragma unroll
            for (int r = 0; r < RC; ++r) {
                const float inv = invs[r];
                es::simd<float, 64> v;
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) v.template select<16, 1>(dt * 16) = acc[dt].template select<16, 1>(r * 16) * inv;
                sums.template select<2, 1>(2 * r) =
                    dpas_detail::pack_hf_sum64(hf_m + static_cast<size_t>(h0 + r) * kHeadDim + ds * 64, v);
            }
        } else {
            es::simd<float, 32> c32 = es::slm_block_load<float, 32>(SLM_ROPE_OFF + static_cast<uint32_t>(q * 128));
            es::simd<float, 32> neg_s32 =
                es::slm_block_load<float, 32>(SLM_ROPE_OFF + static_cast<uint32_t>((QM * 32 + q * 32) * 4));
            #pragma unroll
            for (int r = 0; r < RC; ++r) {
                const float inv = invs[r];
                es::simd<float, 64> v64;
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    es::simd<float, 16> v = acc[dt].template select<16, 1>(r * 16) * inv;
                    const es::simd<float, 8> c8 = c32.template select<8, 1>(dt * 8);
                    const es::simd<float, 8> s8 = neg_s32.template select<8, 1>(dt * 8);
                    const es::simd<float, 8> x = v.template select<8, 2>(0);
                    const es::simd<float, 8> y = v.template select<8, 2>(1);
                    v.template select<8, 2>(0) = x * c8 - y * s8;
                    v.template select<8, 2>(1) = x * s8 + y * c8;
                    v64.template select<16, 1>(dt * 16) = v;
                }
                sums.template select<2, 1>(2 * r) =
                    dpas_detail::pack_hf_sum64(hf_m + static_cast<size_t>(h0 + r) * kHeadDim + 448, v64);
            }
        }
        const es::simd<uint32_t, 2 * RC> lanes(0u, 1u);
        const es::simd<uint32_t, 2 * RC> byte_off = (lanes >> 1) * (16u * 4u) + (lanes & 1u) * 4u;
        float* sx = attn_out_sx_dev + static_cast<size_t>(m) * kBlocksPerToken + static_cast<size_t>(h0) * 16 +
                    static_cast<size_t>(ds) * 2;
        es::scatter<float, 2 * RC>(sx, byte_off, sums);
    }
};
#endif // B70_XE_LPG

} // namespace qtile_detail

// Whole call like attend_and_update_window_dpas(H32_SPLIT_SLM, fused pack): stage the
// window, attend, update the ring. Returns false, with nothing submitted, on Xe-LPG (no DPAS) and for FP4 compressed rows
// (attend_and_update_window_dpas serves them); throws on bad input.
inline bool attend_and_update_window_qtile(
    sycl::queue& q, RawWindowCache& raw_cache, const float* q_rot_dev, const float* kv_rot_dev,
    const float* attn_sinks_dev, const CompRows& comp_rows, const int32_t* topk_sorted_dev, int k_sel,
    int pos0, int M, int ratio, sycl::half* scratch_win_f16, sycl::half* attn_out_hf_dev, float* attn_out_sx_dev,
    qtile_detail::QTileArm arm = qtile_detail::QTileArm::QM8_BLOCK) {
    using namespace qtile_detail;
    if (comp_rows.is_fp4()) return false;
    const sycl::half* const comp_rows_f16 = comp_rows.f16;
    detail::require(valid_arm(int(arm)), "DSV41 MLA qtile invalid arm");
    arm = resolve_qtile_arm(arm);
    const int QM = arm_qm(arm);
    const int selected = ratio ? k_sel : 0;
    if (const char* why = qtile_invalid_reason(M, QM, pos0, ratio, k_sel, q.is_in_order(), q_rot_dev, kv_rot_dev,
                                               attn_sinks_dev, selected ? comp_rows_f16 : nullptr,
                                               selected ? topk_sorted_dev : nullptr, raw_cache.ring_f16,
                                               scratch_win_f16, attn_out_hf_dev, attn_out_sx_dev))
        throw std::invalid_argument(why);
#ifdef B70_XE_LPG
    (void)raw_cache; (void)q_rot_dev; (void)kv_rot_dev; (void)attn_sinks_dev; (void)comp_rows_f16;
    (void)topk_sorted_dev; (void)scratch_win_f16; (void)attn_out_hf_dev; (void)attn_out_sx_dev;
    return false;
#else
    const int end = detail::end_pos(pos0, M);
    const int n_comp = selected ? end / ratio : 0;
    const size_t n = size_t(M) * kHeads * kHeadDim;
    auto* ring = raw_cache.ring_f16;
    detail::check_buffers({{ring, kSwa * kHeadDim}, {scratch_win_f16, (size_t(M) + kSwa) * kHeadDim},
                           {attn_out_hf_dev, n}, {attn_out_sx_dev, n / 32}},
                          {{q_rot_dev, n}, {kv_rot_dev, size_t(M) * kHeadDim}, {attn_sinks_dev, kHeads},
                           {comp_rows_f16, size_t(n_comp) * kCompRowHalfs},
                           {topk_sorted_dev, size_t(M) * selected}});
    const int prev = std::min(pos0, kSwa - 1);
    const int total_stage_rows = prev + M;
    {
        const size_t threads = size_t(total_stage_rows) * dpas_detail::StageWindowEsimdKernel::THREADS_PER_ROW;
        constexpr size_t kWG = 32;
        q.parallel_for(sycl::nd_range<1>{(threads + kWG - 1) / kWG * kWG, kWG},
                       dpas_detail::StageWindowEsimdKernel{ring, kv_rot_dev, scratch_win_f16, pos0, prev,
                                                           total_stage_rows});
    }
    const float scale = 1.0f / std::sqrt(float(kHeadDim));
    const detail::Rope rope = detail::resolve_rope(ratio);
    auto launch = [&]<int QMv, bool G>() {
        using K = Dsv41MlaQTilePrefillKernel<QMv, G>;
        q.parallel_for(sycl::nd_range<2>{sycl::range<2>{size_t(qtile_work_groups(M, QMv)), K::WG_THREADS},
                                         sycl::range<2>{1, K::WG_THREADS}},
                       K{q_rot_dev, attn_sinks_dev, scratch_win_f16, selected ? comp_rows_f16 : nullptr,
                         selected ? topk_sorted_dev : nullptr, pos0, prev, ratio, selected, scale, rope,
                         attn_out_hf_dev, attn_out_sx_dev});
    };
    switch (arm) {
    case QTileArm::QM8_GATHER: launch.template operator()<8, true>(); break;
    case QTileArm::QM8_BLOCK: launch.template operator()<8, false>(); break;
    case QTileArm::QM16_GATHER: launch.template operator()<16, true>(); break;
    }
    const int retained = std::min(M, kSwa);
    {
        const size_t threads = size_t(retained) * dpas_detail::UpdateRingEsimdKernel::THREADS_PER_ROW;
        constexpr size_t kWG = 32;
        q.parallel_for(sycl::nd_range<1>{(threads + kWG - 1) / kWG * kWG, kWG},
                       dpas_detail::UpdateRingEsimdKernel{scratch_win_f16, ring, pos0, prev, M, retained});
    }
    return true;
#endif
}

} // namespace b70::dsv41_attn
#endif // B70_SHARED_HOST_ONLY
