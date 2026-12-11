#pragma once
// shared/xe2_gqa_fa_xmx_ext.hpp — Extended Xe2 XMX FlashAttention for Dense/SWA GQA Prefill (M >= 32).
// Covers:
//   - HD = 128 (swa_window >= 0, FP16 & Q8_0 KV; H_WG=4 when gqa%4==0 else H_WG=2)
//   - HD = 256 with SWA (swa_window > 0, FP16 & Q8_0 KV; H_WG=2)
//   - HD = 512 (swa_window >= 0, FP16 & Q8_0 KV; H_WG=1)
//
// Design (matches GqaFlashAttn256XmxKernel in xe2_ops.hpp, 0 B spill at grf_size<256>):
//   - SG = 16, BQ = 8 queries/WG, BK = 32 keys/tile, D_SLICES = HD / 64 (64 dims/SG: 4 MatA + 4 MatC)
//   - Exact causal + sliding-window masking:
//       * WG starts tile loop at min_k = max(0, pos0 + m0 + 1 - swa_window) (or 0 when swa_window == 0)
//         and terminates at max_k = pos0 + min(M - 1, m0 + BQ - 1).
//       * Per-row softmax masks out keys outside [max(0, q_pos + 1 - swa_window), q_pos], with zero
//         skipped rows and zero out-of-window leaks.
//   - SLM per WG:
//       * HD=128, H_WG=4 (8 SGs): 18.9 KB/WG (kv 8.4 KB + s 8.2 KB + p 2.0 KB + alpha/inv 256 B)
//       * HD=128, H_WG=2 (4 SGs): 13.7 KB/WG (kv 8.4 KB + s 4.1 KB + p 1.0 KB + alpha/inv 128 B)
//       * HD=256, H_WG=2 (8 SGs): 26.0 KB/WG (kv 16.6 KB + s 8.2 KB + p 1.0 KB + alpha/inv 128 B)
//       * HD=512, H_WG=1 (8 SGs): 41.8 KB/WG (kv 33.0 KB + s 8.2 KB + p 512 B + alpha/inv 64 B)

#include "device.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace b70 {
namespace detail {

template <int KV_STRIDE, int HD, int BK, int N_THREADS>
inline void gqa_fa_ext_stage_tile_f16(
    sycl::half* kv_tile, const sycl::half* src_f16,
    int k0, int max_k, size_t kv_dim, int kvh, int tid
) {
    using hf = sycl::half;
    constexpr int UNITS = HD / 4;
    for (int idx = tid; idx < BK * UNITS; idx += N_THREADS) {
        const int tk = idx / UNITS;
        const int d4 = (idx % UNITS) * 4;
        const int kt = k0 + tk;
        hf* dst = kv_tile + static_cast<size_t>(tk) * KV_STRIDE + d4;
        if (kt <= max_k) {
            const hf* src = src_f16 + static_cast<size_t>(kt) * kv_dim + static_cast<size_t>(kvh) * HD + d4;
            sycl::half4 hv;
            std::memcpy(&hv, __builtin_assume_aligned(src, 8), sizeof(hv));
            dst[0] = hv.x();
            dst[1] = hv.y();
            dst[2] = hv.z();
            dst[3] = hv.w();
        } else {
            const hf z = static_cast<hf>(0.0f);
            dst[0] = z;
            dst[1] = z;
            dst[2] = z;
            dst[3] = z;
        }
    }
}

template <int KV_STRIDE, int HD, int BK, int N_THREADS>
inline void gqa_fa_ext_stage_tile_q8(
    sycl::half* kv_tile, const int8_t* src_q8, const sycl::half* src_sc,
    int k0, int max_k, size_t kv_dim, int kvh, int tid
) {
    using hf = sycl::half;
    constexpr int UNITS = HD / 8;
    constexpr int HD_BLKS = HD / 32;
    const size_t kv_blks = kv_dim >> 5;
    for (int idx = tid; idx < BK * UNITS; idx += N_THREADS) {
        const int tk = idx / UNITS;
        const int d8 = (idx % UNITS) * 8;
        const int kt = k0 + tk;
        hf* dst = kv_tile + static_cast<size_t>(tk) * KV_STRIDE + d8;
        hf h0 = static_cast<hf>(0.0f), h1 = h0, h2 = h0, h3 = h0;
        hf h4 = h0, h5 = h0, h6 = h0, h7 = h0;
        if (kt <= max_k) {
            const size_t row = static_cast<size_t>(kt) * kv_dim +
                               static_cast<size_t>(kvh) * HD;
            uint64_t qw = 0;
            std::memcpy(&qw, __builtin_assume_aligned(src_q8 + row + d8, 8), sizeof(qw));
            const float sc = static_cast<float>(
                src_sc[static_cast<size_t>(kt) * kv_blks +
                       static_cast<size_t>(kvh) * HD_BLKS +
                       static_cast<size_t>(d8 >> 5)]);
            auto byte_at = [&](int shift) -> float {
                return static_cast<float>(static_cast<int8_t>(static_cast<uint8_t>(qw >> shift)));
            };
            h0 = static_cast<hf>(byte_at(0)  * sc);
            h1 = static_cast<hf>(byte_at(8)  * sc);
            h2 = static_cast<hf>(byte_at(16) * sc);
            h3 = static_cast<hf>(byte_at(24) * sc);
            h4 = static_cast<hf>(byte_at(32) * sc);
            h5 = static_cast<hf>(byte_at(40) * sc);
            h6 = static_cast<hf>(byte_at(48) * sc);
            h7 = static_cast<hf>(byte_at(56) * sc);
        }
        dst[0] = h0; dst[1] = h1; dst[2] = h2; dst[3] = h3;
        dst[4] = h4; dst[5] = h5; dst[6] = h6; dst[7] = h7;
    }
}

template <bool Q8_KV, int HD_V, int H_WG_V>
struct GqaFlashAttnExtXmxKernel {
    static_assert(HD_V == 128 || HD_V == 256 || HD_V == 512, "HD must be 128, 256, or 512");
    static_assert(H_WG_V == 1 || H_WG_V == 2 || H_WG_V == 4, "H_WG must be 1, 2, or 4");

    static constexpr int SG        = 16;
    static constexpr int HD        = HD_V;
    static constexpr int H_WG      = H_WG_V;
    static constexpr int D_SLICES  = HD / 64;         // 2 (HD=128), 4 (HD=256), or 8 (HD=512)
    static constexpr int NSG       = H_WG * D_SLICES; // 4 or 8 SGs/WG
    static constexpr int BQ        = 8;               // 8 queries/WG
    static constexpr int BK        = 32;              // 32 keys/tile
    static constexpr int KV_STRIDE = HD + 4;          // +4 halves (+8 B/row) preserves 8-byte alignment and offsets SLM banks
    static_assert(D_SLICES == 2 || D_SLICES == 4 || D_SLICES == 8, "D_SLICES must be 2, 4, or 8");
    static_assert(NSG == 4 || NSG == 8, "NSG must be 4 or 8 SGs/WG");
    static_assert(NSG * BQ * 64 <= BK * KV_STRIDE, "kv_slm must fit Q-preload staging");

    const float* Q;
    const sycl::half* k_f16;
    const sycl::half* v_f16;
    const int8_t* k_q8;
    const sycl::half* k_sc;
    const int8_t* v_q8;
    const sycl::half* v_sc;
    float* out;
    int M, pos0, n_heads, n_kv_heads, gqa_ratio, swa_window;
    float scale;
    sycl::local_accessor<sycl::half, 1> kv_slm;    // BK * KV_STRIDE (also Q-preload staging)
    sycl::local_accessor<float, 1>      s_slm;     // NSG * BQ * BK  (partial S & tail O store)
    sycl::local_accessor<sycl::half, 1> p_slm;     // H_WG * BQ * BK (softmax P)
    sycl::local_accessor<float, 1>      alpha_slm; // H_WG * BQ      (online softmax rescale)
    sycl::local_accessor<float, 1>      inv_slm;   // H_WG * BQ      (final 1/sum_e)

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
            sycl::ext::oneapi::experimental::sub_group_size<SG>
        };
    }

    void operator()(sycl::nd_item<2> it) const {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        using hf = sycl::half;
        using MatA = jm::joint_matrix<sycl::sub_group, hf, jm::use::a, 8, 16, jm::layout::row_major>;
        using MatB = jm::joint_matrix<sycl::sub_group, hf, jm::use::b, 16, 16, jm::layout::ext_intel_packed>;
        using MatC = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;

        auto sg = it.get_sub_group();
        const int h_grp      = static_cast<int>(it.get_group(0));
        const int n_q_blocks = (M + BQ - 1) / BQ;
        // LPT reverse causal order: launch longest blocks first.
        const int q_blk      = (n_q_blocks - 1) - static_cast<int>(it.get_group(1));
        const int sg_id      = static_cast<int>(sg.get_group_linear_id());
        const int lane       = static_cast<int>(sg.get_local_linear_id());
        const int tid        = sg_id * SG + lane;

        const int h_sub    = sg_id / D_SLICES;
        const int d_sub    = sg_id % D_SLICES;
        const int d_base   = d_sub * 64;
        const int m0       = q_blk * BQ;
        const int qh       = h_grp * H_WG + h_sub;
        const int kvh      = qh / gqa_ratio; // uniform across all SGs in WG when gqa_ratio % H_WG == 0
        const size_t kv_dim = static_cast<size_t>(n_kv_heads) * static_cast<size_t>(HD);
        const int last_m   = (m0 + BQ - 1 < M) ? (m0 + BQ - 1) : (M - 1);
        const int q_pos_lo = pos0 + m0;
        const int min_k    = (swa_window > 0 && q_pos_lo >= swa_window) ? (q_pos_lo - swa_window + 1) : 0;
        const int max_k    = pos0 + last_m; // inclusive causal key upper bound for this WG

        float* s_sg  = &s_slm[0] + static_cast<size_t>(sg_id) * (BQ * BK);
        auto s_sg_mp = s_slm.template get_multi_ptr<sycl::access::decorated::no>() +
                       static_cast<size_t>(sg_id) * (BQ * BK);
        auto p_h_mp  = p_slm.template get_multi_ptr<sycl::access::decorated::no>() +
                       static_cast<size_t>(h_sub) * (BQ * BK);
        hf* kv_tile  = &kv_slm[0];

        // 1. Preload Q[8, 64] into 4 MatA registers (qa0..qa3) via kv_slm temporary staging
        {
            hf* q_tmp = &kv_slm[0] + static_cast<size_t>(sg_id) * (BQ * 64);
            for (int r = 0; r < BQ; ++r) {
                const int mr = m0 + r;
                const float* qsrc = (mr < M) ? (Q + (static_cast<size_t>(mr) * n_heads + qh) * HD + d_base) : nullptr;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int d = j * SG + lane;
                    q_tmp[r * 64 + d] = qsrc ? static_cast<hf>(qsrc[d]) : static_cast<hf>(0.0f);
                }
            }
            sycl::group_barrier(sg);
        }
        auto q_tmp_mp = kv_slm.template get_multi_ptr<sycl::access::decorated::no>() +
                        static_cast<size_t>(sg_id) * (BQ * 64);
        MatA qa0, qa1, qa2, qa3;
        jm::joint_matrix_load(sg, qa0, q_tmp_mp + 0,  64);
        jm::joint_matrix_load(sg, qa1, q_tmp_mp + 16, 64);
        jm::joint_matrix_load(sg, qa2, q_tmp_mp + 32, 64);
        jm::joint_matrix_load(sg, qa3, q_tmp_mp + 48, 64);
        it.barrier(sycl::access::fence_space::local_space);

        // 4 register MatC accumulators for O[8, d_base..d_base+63]
        MatC oa0, oa1, oa2, oa3;
        jm::joint_matrix_fill(sg, oa0, 0.0f);
        jm::joint_matrix_fill(sg, oa1, 0.0f);
        jm::joint_matrix_fill(sg, oa2, 0.0f);
        jm::joint_matrix_fill(sg, oa3, 0.0f);

        float ms0 = -1e38f, ms1 = -1e38f, ms2 = -1e38f, ms3 = -1e38f;
        float ms4 = -1e38f, ms5 = -1e38f, ms6 = -1e38f, ms7 = -1e38f;
        float se0 = 0.0f, se1 = 0.0f, se2 = 0.0f, se3 = 0.0f;
        float se4 = 0.0f, se5 = 0.0f, se6 = 0.0f, se7 = 0.0f;

        MatB mb0, mb1;
        MatC sc0, sc1;
        jm::joint_matrix_fill(sg, mb0, static_cast<hf>(0.0f));
        jm::joint_matrix_fill(sg, mb1, static_cast<hf>(0.0f));

        // 2. Causal (+ SWA) FlashAttention K/V tile loop
        for (int k0 = min_k; ; k0 += BK) {
            // 2a. Cooperative load K[k0..k0+31, kvh, 0..HD-1] -> kv_slm
            if constexpr (!Q8_KV) {
                gqa_fa_ext_stage_tile_f16<KV_STRIDE, HD, BK, NSG * SG>(
                    kv_tile, k_f16, k0, max_k, kv_dim, kvh, tid);
            } else {
                gqa_fa_ext_stage_tile_q8<KV_STRIDE, HD, BK, NSG * SG>(
                    kv_tile, k_q8, k_sc, k0, max_k, kv_dim, kvh, tid);
            }
            it.barrier(sycl::access::fence_space::local_space);

            // 2b. Partial S[8, 32] over this SG's 64 dims via 8 FP16 XMX DPAS
            jm::joint_matrix_fill(sg, sc0, 0.0f);
            jm::joint_matrix_fill(sg, sc1, 0.0f);
            auto qk_step = [&](const MatA& qa, int d_off) {
                const hf* kr0 = &kv_slm[lane * KV_STRIDE + d_base + d_off];
                const hf* kr1 = &kv_slm[(16 + lane) * KV_STRIDE + d_base + d_off];
                int ei0 = 0;
                jm::joint_matrix_apply(sg, mb0, [&](hf& x) { x = kr0[ei0++]; });
                jm::joint_matrix_mad(sg, sc0, qa, mb0, sc0);
                int ei1 = 0;
                jm::joint_matrix_apply(sg, mb1, [&](hf& x) { x = kr1[ei1++]; });
                jm::joint_matrix_mad(sg, sc1, qa, mb1, sc1);
            };
            qk_step(qa0, 0);
            qk_step(qa1, 16);
            qk_step(qa2, 32);
            qk_step(qa3, 48);

            jm::joint_matrix_store(sg, sc0, s_sg_mp,      BK, jm::layout::row_major);
            jm::joint_matrix_store(sg, sc1, s_sg_mp + 16, BK, jm::layout::row_major);
            it.barrier(sycl::access::fence_space::local_space);

            // 2c. Reduce D_SLICES + causal & SWA mask + online FP32 softmax (d_sub == 0 per head)
            if (d_sub == 0) {
                const float* s_head = &s_slm[static_cast<size_t>(h_sub * D_SLICES) * (BQ * BK)];
                hf* p_h = &p_slm[static_cast<size_t>(h_sub) * (BQ * BK)];
                constexpr int S_STRIDE = BQ * BK;

                auto reduce_s = [&](int i) -> float {
                    const float* sp = s_head + i;
                    if constexpr (D_SLICES == 2) {
                        return sp[0 * S_STRIDE] + sp[1 * S_STRIDE];
                    } else if constexpr (D_SLICES == 4) {
                        return (sp[0 * S_STRIDE] + sp[1 * S_STRIDE]) +
                               (sp[2 * S_STRIDE] + sp[3 * S_STRIDE]);
                    } else {
                        static_assert(D_SLICES == 8, "D_SLICES must be 2, 4, or 8");
                        const float a = (sp[0 * S_STRIDE] + sp[1 * S_STRIDE]) +
                                        (sp[2 * S_STRIDE] + sp[3 * S_STRIDE]);
                        const float b = (sp[4 * S_STRIDE] + sp[5 * S_STRIDE]) +
                                        (sp[6 * S_STRIDE] + sp[7 * S_STRIDE]);
                        return a + b;
                    }
                };

                auto sm_row = [&](int r, float& ms, float& se) {
                    const int mr = m0 + r;
                    const int q_pos = pos0 + mr;
                    const int row_min_k = (swa_window > 0 && q_pos >= swa_window) ? (q_pos - swa_window + 1) : 0;
                    const int k_idx0 = k0 + lane;
                    const int k_idx1 = k0 + 16 + lane;
                    const bool row_ok = (mr < M);
                    const bool v0 = row_ok && (k_idx0 >= row_min_k) && (k_idx0 <= q_pos);
                    const bool v1 = row_ok && (k_idx1 >= row_min_k) && (k_idx1 <= q_pos);
                    const int i0 = r * BK + lane;
                    const int i1 = r * BK + 16 + lane;
                    const float x0 = v0 ? (reduce_s(i0) * scale) : -std::numeric_limits<float>::max();
                    const float x1 = v1 ? (reduce_s(i1) * scale) : -std::numeric_limits<float>::max();
                    if (sycl::any_of_group(sg, v0 || v1)) {
                        const float tmax = sycl::reduce_over_group(sg, sycl::fmax(x0, x1), sycl::maximum<float>());
                        const float nmax = (se > 0.0f && ms > tmax) ? ms : tmax;
                        const float a    = (se > 0.0f) ? sycl::exp(ms - nmax) : 0.0f;
                        const float e0   = v0 ? sycl::exp(x0 - nmax) : 0.0f;
                        const float e1   = v1 ? sycl::exp(x1 - nmax) : 0.0f;
                        const float tsum = sycl::reduce_over_group(sg, e0 + e1, sycl::plus<float>());
                        se = se * a + tsum;
                        ms = nmax;
                        if (lane == 0) alpha_slm[h_sub * BQ + r] = a;
                        p_h[i0] = static_cast<hf>(e0);
                        p_h[i1] = static_cast<hf>(e1);
                    } else {
                        if (lane == 0) alpha_slm[h_sub * BQ + r] = 1.0f;
                        p_h[i0] = static_cast<hf>(0.0f);
                        p_h[i1] = static_cast<hf>(0.0f);
                    }
                };
                sm_row(0, ms0, se0); sm_row(1, ms1, se1); sm_row(2, ms2, se2); sm_row(3, ms3, se3);
                sm_row(4, ms4, se4); sm_row(5, ms5, se5); sm_row(6, ms6, se6); sm_row(7, ms7, se7);
            }
            it.barrier(sycl::access::fence_space::local_space);

            // 2d. Rescale register O accumulators & cooperatively load V -> kv_slm
            {
                const float* a_h = &alpha_slm[h_sub * BQ];
                auto rescale = [&](MatC& m) {
                    int e = 0;
                    jm::joint_matrix_apply(sg, m, [&](float& x) { x *= a_h[e++]; });
                };
                rescale(oa0); rescale(oa1); rescale(oa2); rescale(oa3);
            }
            if constexpr (!Q8_KV) {
                gqa_fa_ext_stage_tile_f16<KV_STRIDE, HD, BK, NSG * SG>(
                    kv_tile, v_f16, k0, max_k, kv_dim, kvh, tid);
            } else {
                gqa_fa_ext_stage_tile_q8<KV_STRIDE, HD, BK, NSG * SG>(
                    kv_tile, v_q8, v_sc, k0, max_k, kv_dim, kvh, tid);
            }
            it.barrier(sycl::access::fence_space::local_space);

            // 2e. XMX DPAS: O[8, d_base..d_base+63] += P[8, 32] @ V[32, d_base..d_base+63]
            MatA pa0, pa1;
            jm::joint_matrix_load(sg, pa0, p_h_mp,      BK);
            jm::joint_matrix_load(sg, pa1, p_h_mp + 16, BK);
            auto pv_step = [&](MatC& oa, int d_off) {
                const int col = d_base + d_off + lane;
                int ei0 = 0;
                jm::joint_matrix_apply(sg, mb0, [&](hf& x) { x = kv_slm[(ei0++) * KV_STRIDE + col]; });
                jm::joint_matrix_mad(sg, oa, pa0, mb0, oa);
                int ei1 = 0;
                jm::joint_matrix_apply(sg, mb1, [&](hf& x) { x = kv_slm[(16 + (ei1++)) * KV_STRIDE + col]; });
                jm::joint_matrix_mad(sg, oa, pa1, mb1, oa);
            };
            pv_step(oa0, 0);
            pv_step(oa1, 16);
            pv_step(oa2, 32);
            pv_step(oa3, 48);
            it.barrier(sycl::access::fence_space::local_space);

            if (k0 > max_k - BK) break;
        }

        // 3. Broadcast 1/sum_e from d_sub == 0 and writeback normalized O[8, d_base..d_base+63]
        if (d_sub == 0 && lane == 0) {
            inv_slm[h_sub * BQ + 0] = (se0 > 0.0f) ? (1.0f / se0) : 0.0f;
            inv_slm[h_sub * BQ + 1] = (se1 > 0.0f) ? (1.0f / se1) : 0.0f;
            inv_slm[h_sub * BQ + 2] = (se2 > 0.0f) ? (1.0f / se2) : 0.0f;
            inv_slm[h_sub * BQ + 3] = (se3 > 0.0f) ? (1.0f / se3) : 0.0f;
            inv_slm[h_sub * BQ + 4] = (se4 > 0.0f) ? (1.0f / se4) : 0.0f;
            inv_slm[h_sub * BQ + 5] = (se5 > 0.0f) ? (1.0f / se5) : 0.0f;
            inv_slm[h_sub * BQ + 6] = (se6 > 0.0f) ? (1.0f / se6) : 0.0f;
            inv_slm[h_sub * BQ + 7] = (se7 > 0.0f) ? (1.0f / se7) : 0.0f;
        }
        it.barrier(sycl::access::fence_space::local_space);

        const float* inv_h = &inv_slm[h_sub * BQ];
        auto store_tile = [&](MatC& oa, int d_off) {
            int e = 0;
            jm::joint_matrix_apply(sg, oa, [&](float& x) { x *= inv_h[e++]; });
            if (m0 + BQ <= M) {
                jm::joint_matrix_store(
                    sg, oa,
                    sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(
                        out + (static_cast<size_t>(m0) * n_heads + qh) * HD + d_base + d_off),
                    static_cast<size_t>(n_heads) * HD, jm::layout::row_major);
            } else {
                jm::joint_matrix_store(sg, oa, s_sg_mp, 16, jm::layout::row_major);
                sycl::group_barrier(sg);
                for (int r = 0; r < BQ; ++r) {
                    if (m0 + r < M) {
                        out[(static_cast<size_t>(m0 + r) * n_heads + qh) * HD + d_base + d_off + lane] =
                            s_sg[r * 16 + lane];
                    }
                }
                sycl::group_barrier(sg);
            }
        };
        store_tile(oa0, 0);
        store_tile(oa1, 16);
        store_tile(oa2, 32);
        store_tile(oa3, 48);
    }
};

template <bool Q8_KV, int HD, int H_WG>
inline void launch_gqa_fa_xmx_ext_kernel(
    sycl::queue& q, const float* Q,
    const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc,
    const int8_t* v_q8, const sycl::half* v_sc,
    float* out, int M, int pos0, int n_heads, int n_kv_heads,
    int gqa_ratio, float scale, int swa_window
) {
    using KType = GqaFlashAttnExtXmxKernel<Q8_KV, HD, H_WG>;
    const int n_h_groups = n_heads / KType::H_WG;
    const int n_q_blocks = (M + KType::BQ - 1) / KType::BQ;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::half, 1> kv_slm(KType::BK * KType::KV_STRIDE, h);
        sycl::local_accessor<float, 1>      s_slm(KType::NSG * KType::BQ * KType::BK, h);
        sycl::local_accessor<sycl::half, 1> p_slm(KType::H_WG * KType::BQ * KType::BK, h);
        sycl::local_accessor<float, 1>      alpha_slm(KType::H_WG * KType::BQ, h);
        sycl::local_accessor<float, 1>      inv_slm(KType::H_WG * KType::BQ, h);
        const sycl::nd_range<2> nr(
            sycl::range<2>(static_cast<size_t>(n_h_groups),
                           static_cast<size_t>(n_q_blocks) * KType::NSG * KType::SG),
            sycl::range<2>(1, KType::NSG * KType::SG));
        h.parallel_for(
            nr,
            KType{Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out,
                  M, pos0, n_heads, n_kv_heads, gqa_ratio, swa_window, scale,
                  kv_slm, s_slm, p_slm, alpha_slm, inv_slm});
    }));
}

} // namespace detail

template <bool Q8_KV>
inline bool launch_gqa_fa_xmx_ext_if_applicable(
    sycl::queue& q, const float* Q,
    const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc,
    const int8_t* v_q8, const sycl::half* v_sc,
    float* out, int M, int pos0, int n_heads, int n_kv_heads, int head_dim,
    float scale, int swa_window = 0
) {
    static const bool use_fa_xmx     = env_flag("B70_FA_XMX", true);
    static const bool use_fa_xmx_ext = env_flag("B70_FA_XMX_EXT", true);
    if (!use_fa_xmx || !use_fa_xmx_ext) return false;
    if constexpr (Q8_KV) {
        static const bool use_fa_xmx_q8 = env_flag("B70_FA_XMX_Q8", true);
        if (!use_fa_xmx_q8) return false;
    }

    if (!q.is_in_order() || Q == nullptr || out == nullptr ||
        (reinterpret_cast<uintptr_t>(out) & 3u) != 0u ||
        M < 32 || pos0 < 0 || pos0 > std::numeric_limits<int>::max() - M - 32 ||
        n_heads <= 0 || n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0 ||
        swa_window < 0) {
        return false;
    }
    const int gqa_ratio = n_heads / n_kv_heads;
    const bool hd_match =
        (head_dim == 128 && (gqa_ratio % 2) == 0) ||
        (head_dim == 256 && swa_window > 0 && (gqa_ratio % 2) == 0) ||
        (head_dim == 512);
    if (!hd_match) return false;

    if constexpr (!Q8_KV) {
        if (k_f16 == nullptr || v_f16 == nullptr ||
            (reinterpret_cast<uintptr_t>(k_f16) & 7u) != 0u ||
            (reinterpret_cast<uintptr_t>(v_f16) & 7u) != 0u) {
            return false;
        }
    } else {
        if (k_q8 == nullptr || k_sc == nullptr || v_q8 == nullptr || v_sc == nullptr ||
            (reinterpret_cast<uintptr_t>(k_q8) & 7u) != 0u ||
            (reinterpret_cast<uintptr_t>(v_q8) & 7u) != 0u) {
            return false;
        }
    }

    if (head_dim == 128) {
        if ((gqa_ratio % 4) == 0) {
            detail::launch_gqa_fa_xmx_ext_kernel<Q8_KV, 128, 4>(
                q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out,
                M, pos0, n_heads, n_kv_heads, gqa_ratio, scale, swa_window);
        } else {
            detail::launch_gqa_fa_xmx_ext_kernel<Q8_KV, 128, 2>(
                q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out,
                M, pos0, n_heads, n_kv_heads, gqa_ratio, scale, swa_window);
        }
    } else if (head_dim == 256) {
        detail::launch_gqa_fa_xmx_ext_kernel<Q8_KV, 256, 2>(
            q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out,
            M, pos0, n_heads, n_kv_heads, gqa_ratio, scale, swa_window);
    } else {
        detail::launch_gqa_fa_xmx_ext_kernel<Q8_KV, 512, 1>(
            q, Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out,
            M, pos0, n_heads, n_kv_heads, gqa_ratio, scale, swa_window);
    }
    return true;
}

} // namespace b70
