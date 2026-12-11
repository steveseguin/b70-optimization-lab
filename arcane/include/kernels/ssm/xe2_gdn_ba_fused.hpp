#pragma once
// Qwen4 Q8_0_P beta/alpha projection and fused GDN step. One work-group per local V head.
// The two 16-subgroup GEMVs retain the reduction order of GdnBetaAlphaFusedKernel.
#include "gguf.hpp"
#include "xe2_gdn_fused.hpp"
#include <type_traits>

#ifndef B70_SHARED_HOST_ONLY
namespace b70 {

template <int S_CONST, int M_CONST, bool TREE = false> class GdnFusedBaStepKernel;
template <int S_CONST, int M_CONST, bool TREE = false> class GdnFusedBaStepSyclV2Kernel;

namespace detail {

// Carbon Pro's single-WG V2 assigns two groups of four contiguous elements
// to each lane. Its pair sums and lane ownership change the FP32 dot products.
struct GdnBaVecRow {
    sycl::float4 lo, hi;

    static GdnBaVecRow load(const float* row, int lane) {
        const auto* v = reinterpret_cast<const sycl::float4*>(row);
        return {v[lane], v[16 + lane]};
    }

    void store(float* row, int lane) const {
        auto* v = reinterpret_cast<sycl::float4*>(row);
        v[lane] = lo;
        v[16 + lane] = hi;
    }

    float dot(const GdnBaVecRow& b) const {
        return (lo.x() * b.lo.x() + lo.y() * b.lo.y()) + (lo.z() * b.lo.z() + lo.w() * b.lo.w())
             + (hi.x() * b.hi.x() + hi.y() * b.hi.y()) + (hi.z() * b.hi.z() + hi.w() * b.hi.w());
    }
};

template <int S_CONST, int M_CONST, bool TREE, bool V2>
struct GdnFusedBaStepBody {
    static_assert(S_CONST == 128);
    static_assert(M_CONST >= 1 && M_CONST <= gdn_fused::kMaxRows);
    static_assert(!V2 || M_CONST <= 8);
    static_assert(!TREE || (M_CONST >= 2 && M_CONST <= kDdTreeRows));
    static constexpr int SG     = 16;
    static constexpr int WG_SG  = S_CONST / 2;   // 64 SGs
    static constexpr int WG     = WG_SG * SG;    // 1024 threads
    static constexpr int N_P    = S_CONST / SG;  // 8
    static constexpr int NSG_H  = S_CONST / SG;  // 8
    static constexpr int CONV_T = 3 * S_CONST;   // 384 (SG 0..23)
    static constexpr int QK_T   = 2 * S_CONST;   // 256

    const float* qkvz_in;
    int in_row_stride;
    const float* conv_w;
    float* conv_state;
    size_t conv_snap_stride;
    int conv_ring_n;
    int conv_ring_active;
    const uint8_t* W_ba;
    const float* X_ba;
    const float* dt_bias;
    const float* ssm_a;
    int K_ba;
    float* beta_store;
    float* g_store;
    const float* z_base;
    int z_row_stride;
    int z_col_offset;
    const float* ssm_norm;
    float* ssm_state;
    size_t ssm_snap_stride;
    int ssm_ring_n;
    int ssm_ring_active;
    float* final_only_dst;
    float* norm_out;
    const int8_t* xebit4_signs;
    int xebit4_sign_off;
    float* q_store;
    float* k_store;
    float* v_store;
    int H_k, H_v, hv_offset, hf_v_per_k, qk_dim, v_dim;
    float eps, q_scale;
    uint32_t* qk_arrive;
    int readers_per_k;
    using SlmWord = std::conditional_t<V2, sycl::float4, float>;
    sycl::local_accessor<SlmWord, 1> slm;
    sycl::local_accessor<int, 1> s_last;
    float* tree_S = nullptr;
    b70::DdTreePlan tree{};

    using Row = std::conditional_t<V2, GdnBaVecRow, float[N_P]>;

    static void load_rows(Row& m0, Row& m1, const float* src0, const float* src1, int lane) {
        if constexpr (V2) {
            m0 = GdnBaVecRow::load(src0, lane);
            m1 = GdnBaVecRow::load(src1, lane);
        } else {
            #pragma unroll
            for (int p = 0; p < N_P; ++p) {
                m0[p] = src0[lane + p * SG];
                m1[p] = src1[lane + p * SG];
            }
        }
    }

    static void store_rows(float* dst0, float* dst1, const Row& m0, const Row& m1, int lane) {
        if constexpr (V2) {
            m0.store(dst0, lane);
            m1.store(dst1, lane);
        } else {
            #pragma unroll
            for (int p = 0; p < N_P; ++p) {
                dst0[lane + p * SG] = m0[p];
                dst1[lane + p * SG] = m1[p];
            }
        }
    }

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    float tree_tap(uint32_t anc, int x, int c, float i0, float i1, float i2) const {
        if (x >= 0) return qkvz_in[static_cast<size_t>(b70::ddt_anc_at_depth(anc, x)) * in_row_stride + c];
        return x == -3 ? i0 : (x == -2 ? i1 : i2);
    }
    static float tree_tap_slm(const float* raw, uint32_t anc, int x, int t, float i0, float i1, float i2) {
        if (x >= 0) return raw[b70::ddt_anc_at_depth(anc, x) * S_CONST + t];
        return x == -3 ? i0 : (x == -2 ? i1 : i2);
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int h_v   = static_cast<int>(it.get_group(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int tid   = sg_id * SG + lane;
        const int h_k   = b70::gdn_fused::k_head_of(h_v, H_k, hv_offset, hf_v_per_k);

        constexpr size_t MS = static_cast<size_t>(M_CONST) * S_CONST;
        float* s_q    = reinterpret_cast<float*>(&slm[0]);
        float* s_k    = s_q + MS;
        float* s_v    = s_k + MS;
        float* s_o    = s_v + MS;
        float* s_sig  = s_o + MS;
        float* s_raw  = s_sig + MS;
        float* s_nw   = s_raw + 2 * MS;
        float* s_sign = s_nw + S_CONST;
        float* s_dec  = s_sign + S_CONST;
        float* s_beta = s_dec + M_CONST;
        float* ssum   = s_beta + M_CONST;
        float* s_accb = ssum + 2 * M_CONST * NSG_H;
        float* s_acca = s_accb + M_CONST * 16;

        // ---- Phase 0: issue SSM state loads ----
        const int j0 = sg_id;
        const int j1 = sg_id + WG_SG;
        const int row0 = h_v * S_CONST + j0;
        const int row1 = h_v * S_CONST + j1;
        const bool ring_mode = (final_only_dst == nullptr) && (ssm_ring_n > 1);
        const size_t base_off = ring_mode ? (static_cast<size_t>(ssm_ring_active) * ssm_snap_stride) : 0u;
        float* mptr0 = ssm_state + base_off + static_cast<size_t>(row0) * S_CONST;
        float* mptr1 = ssm_state + base_off + static_cast<size_t>(row1) * S_CONST;
        Row m0, m1;
        if constexpr (!V2) {
            load_rows(m0, m1, mptr0, mptr1, lane);
        }

        const bool conv_ring = (conv_ring_n > 1);
        const bool qk_writer = (tid >= WG - QK_T);
        const int wu = tid - (WG - QK_T);
        const int w_which = qk_writer ? (wu / S_CONST) : 0;
        const int w_t = qk_writer ? (wu - w_which * S_CONST) : 0;
        const int w_c = w_which * qk_dim + h_k * S_CONST + w_t;
        float* w_st = conv_state + (conv_ring ? (static_cast<size_t>(conv_ring_active) * conv_snap_stride) : 0u)
                                 + static_cast<size_t>(w_c) * 3;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;
        if (qk_writer) { o0 = w_st[0]; o1 = w_st[1]; o2 = w_st[2]; }

        // ---- Phase 1: Parallel Conv1D (SG 0..23) + Beta GEMV (SG 24..39) + Alpha GEMV (SG 40..55) + Prefetch (SG 56..63) ----
        if (tid < CONV_T) {
            const int which = tid / S_CONST;
            const int t = tid - which * S_CONST;
            const int c = (which == 0) ? (h_k * S_CONST + t)
                        : ((which == 1) ? (qk_dim + h_k * S_CONST + t) : (2 * qk_dim + h_v * S_CONST + t));
            const float* cw = conv_w + static_cast<size_t>(c) * 4;
            const float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
            float* st = conv_state + (conv_ring ? (static_cast<size_t>(conv_ring_active) * conv_snap_stride) : 0u)
                                   + static_cast<size_t>(c) * 3;
            float s0 = st[0], s1 = st[1], s2 = st[2];
            [[maybe_unused]] const float i0 = s0, i1 = s1, i2 = s2;
            float* xs = (which == 0) ? s_q : ((which == 1) ? s_k : s_v);
            for (int m = 0; m < M_CONST; ++m) {
                const float cur = qkvz_in[static_cast<size_t>(m) * in_row_stride + c];
                if constexpr (TREE) {
                    const uint32_t anc = b70::ddt_anc(tree, m);
                    const int d = b70::ddt_depth(tree, m);
                    s0 = tree_tap(anc, d - 3, c, i0, i1, i2);
                    s1 = tree_tap(anc, d - 2, c, i0, i1, i2);
                    s2 = tree_tap(anc, d - 1, c, i0, i1, i2);
                }
                const float y = s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
                s0 = s1; s1 = s2; s2 = cur;
                const float act = y / (1.0f + sycl::exp(-y));
                xs[m * S_CONST + t] = act;
                if (which < 2) {
                    s_raw[(which * M_CONST + m) * S_CONST + t] = cur;
                    const float sg_s = sycl::reduce_over_group(sg, act * act, sycl::plus<float>());
                    if (lane == 0) ssum[(which * M_CONST + m) * NSG_H + (sg_id - which * NSG_H)] = sg_s;
                } else {
                    if (v_store) v_store[static_cast<size_t>(m) * v_dim + static_cast<size_t>(h_v) * S_CONST + t] = act;
                    if (conv_ring) {
                        const int dst_slot = (conv_ring_active + m) % conv_ring_n;
                        float* sp = conv_state + static_cast<size_t>(dst_slot) * conv_snap_stride + static_cast<size_t>(c) * 3;
                        sp[0] = s0; sp[1] = s1; sp[2] = s2;
                    }
                }
            }
            if (which == 2 && !conv_ring) { st[0] = s0; st[1] = s1; st[2] = s2; }
        } else if (sg_id < 56) {
            // SG 24..39 -> beta (row h_v), SG 40..55 -> alpha (row H_v + h_v)
            const bool is_alpha = (sg_id >= 40);
            const int sg_ba = is_alpha ? (sg_id - 40) : (sg_id - 24);
            const int row_ba = is_alpha ? (H_v + h_v) : h_v;
            const int N_ba = 2 * H_v;
            const int n_blocks = K_ba / 32;
            const int blk_half = lane >> 3;
            const int total_pairs = n_blocks >> 1;
            const int p_per_sg = (total_pairs + 15) / 16;
            const int b_start = (sg_ba * p_per_sg) * 2;
            int b_end = b_start + p_per_sg * 2;
            if (b_end > n_blocks) b_end = n_blocks;
            const uint8_t* qr = W_ba + static_cast<size_t>(row_ba) * static_cast<size_t>(K_ba);
            const uint16_t* dr = reinterpret_cast<const uint16_t*>(W_ba + static_cast<size_t>(N_ba) * static_cast<size_t>(K_ba))
                               + static_cast<size_t>(row_ba) * static_cast<size_t>(n_blocks);

            float acc[M_CONST];
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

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
                        const sycl::float4 xv = *reinterpret_cast<const sycl::float4*>(X_ba + static_cast<size_t>(m) * K_ba + k_off);
                        acc[m] = mac(acc[m], d, mac(mac(mac(w0 * xv.x(), w1, xv.y()), w2, xv.z()), w3, xv.w()));
                    }
                }
            }
            float* dst_acc = is_alpha ? s_acca : s_accb;
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                const float s_sum = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                if (lane == 0) dst_acc[m * 16 + sg_ba] = s_sum;
            }
        } else {
            // SG 56..63 (128 threads): prefetch ssm_norm, signs, sigmoid(z)
            const int u = tid - (56 * SG);
            s_nw[u] = ssm_norm[u];
            s_sign[u] = (xebit4_signs != nullptr) ? static_cast<float>(xebit4_signs[xebit4_sign_off + h_v * S_CONST + u]) : 1.0f;
            for (int m = 0; m < M_CONST; ++m) {
                const float zv = z_base[static_cast<size_t>(m) * z_row_stride + z_col_offset + static_cast<size_t>(h_v) * S_CONST + u];
                s_sig[m * S_CONST + u] = 1.0f / (1.0f + sycl::exp(-zv));
            }
        }

        it.barrier(sycl::access::fence_space::global_and_local);
        uint32_t arrived_before = 0u;
        if (tid == 0 && readers_per_k > 1) {
            sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::device,
                             sycl::access::address_space::global_space> ctr(qk_arrive[h_k]);
            arrived_before = ctr.fetch_add(1u);
        }

        // ---- Phase 2: Q/K L2 norm (tid < 256) + beta/alpha reduction (SG 16, SG 17) ----
        if (tid < QK_T) {
            const int which = tid / S_CONST;
            const int t = tid - which * S_CONST;
            float* xs = (which == 0) ? s_q : s_k;
            for (int m = 0; m < M_CONST; ++m) {
                const float v = (lane < NSG_H) ? ssum[(which * M_CONST + m) * NSG_H + lane] : 0.0f;
                const float tot = sycl::reduce_over_group(sg, v, sycl::plus<float>());
                xs[m * S_CONST + t] *= sycl::rsqrt(tot + eps);
            }
        } else if (sg_id == 16) {
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                const float tot = sycl::reduce_over_group(sg, s_accb[m * 16 + lane], sycl::plus<float>());
                if (lane == 0) {
                    const float bv = 1.0f / (1.0f + sycl::exp(-tot));
                    s_beta[m] = bv;
                    if (beta_store) beta_store[static_cast<size_t>(m) * H_v + h_v] = bv;
                }
            }
        } else if (sg_id == 17) {
            const float dt_v = dt_bias[h_v];
            const float sa_v = ssm_a[h_v];
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                const float tot = sycl::reduce_over_group(sg, s_acca[m * 16 + lane], sycl::plus<float>());
                if (lane == 0) {
                    const float a = tot + dt_v;
                    const float sp = (a > 20.0f) ? a : sycl::log1p(sycl::exp(a));
                    const float gv = sp * sa_v;
                    s_dec[m] = sycl::exp(gv);
                    if (g_store) g_store[static_cast<size_t>(m) * H_v + h_v] = gv;
                }
            }
        }

        it.barrier(sycl::access::fence_space::local_space);

        // ---- Phase 3: recurrence ----
        if constexpr (V2) {
            load_rows(m0, m1, mptr0, mptr1, lane);
        }
        [[maybe_unused]] const size_t tree_slot_stride = static_cast<size_t>(H_v) * S_CONST * S_CONST;
        for (int m = 0; m < M_CONST; ++m) {
            if constexpr (TREE) {
                const int rs = b70::ddt_restore(tree, m);
                if (rs >= 0) {
                    const float* rp0 = tree_S + static_cast<size_t>(rs) * tree_slot_stride + static_cast<size_t>(row0) * S_CONST;
                    const float* rp1 = tree_S + static_cast<size_t>(rs) * tree_slot_stride + static_cast<size_t>(row1) * S_CONST;
                    load_rows(m0, m1, rp0, rp1, lane);
                }
            }
            const float decay = s_dec[m], bv = s_beta[m];
            const float vv0 = s_v[m * S_CONST + j0], vv1 = s_v[m * S_CONST + j1];
            const float* kp = s_k + m * S_CONST;
            const float* qp = s_q + m * S_CONST;
            Row k_reg;
            float dot_mk0 = 0.0f, dot_mk1 = 0.0f;
            if constexpr (V2) {
                k_reg = GdnBaVecRow::load(kp, lane);
                m0.lo *= decay; m0.hi *= decay;
                m1.lo *= decay; m1.hi *= decay;
                dot_mk0 = m0.dot(k_reg);
                dot_mk1 = m1.dot(k_reg);
            } else {
                #pragma unroll
                for (int p = 0; p < N_P; ++p) {
                    const int d = lane + p * SG;
                    const float kv = kp[d];
                    k_reg[p] = kv;
                    m0[p] *= decay; m1[p] *= decay;
                    dot_mk0 += m0[p] * kv; dot_mk1 += m1[p] * kv;
                }
            }
            const float delta0 = (vv0 - sycl::reduce_over_group(sg, dot_mk0, sycl::plus<float>())) * bv;
            const float delta1 = (vv1 - sycl::reduce_over_group(sg, dot_mk1, sycl::plus<float>())) * bv;
            float dot_mq0 = 0.0f, dot_mq1 = 0.0f;
            if constexpr (V2) {
                m0.lo += delta0 * k_reg.lo; m0.hi += delta0 * k_reg.hi;
                m1.lo += delta1 * k_reg.lo; m1.hi += delta1 * k_reg.hi;
                const GdnBaVecRow q_reg = GdnBaVecRow::load(qp, lane);
                dot_mq0 = m0.dot(q_reg);
                dot_mq1 = m1.dot(q_reg);
            } else {
                #pragma unroll
                for (int p = 0; p < N_P; ++p) {
                    const int d = lane + p * SG;
                    const float qv = qp[d];
                    m0[p] += delta0 * k_reg[p]; m1[p] += delta1 * k_reg[p];
                    dot_mq0 += m0[p] * qv; dot_mq1 += m1[p] * qv;
                }
            }
            const float oo0 = sycl::reduce_over_group(sg, dot_mq0, sycl::plus<float>()) * q_scale;
            const float oo1 = sycl::reduce_over_group(sg, dot_mq1, sycl::plus<float>()) * q_scale;
            if (lane == 0) { s_o[m * S_CONST + j0] = oo0; s_o[m * S_CONST + j1] = oo1; }
            if constexpr (TREE) {
                const int ss = b70::ddt_save(tree, m);
                if (ss >= 0) {
                    float* wp0 = tree_S + static_cast<size_t>(ss) * tree_slot_stride + static_cast<size_t>(row0) * S_CONST;
                    float* wp1 = tree_S + static_cast<size_t>(ss) * tree_slot_stride + static_cast<size_t>(row1) * S_CONST;
                    store_rows(wp0, wp1, m0, m1, lane);
                }
                if (m == tree.final_row) {
                    float* wp0 = final_only_dst + static_cast<size_t>(row0) * S_CONST;
                    float* wp1 = final_only_dst + static_cast<size_t>(row1) * S_CONST;
                    store_rows(wp0, wp1, m0, m1, lane);
                }
            } else if (ring_mode) {
                const int dst_slot = (ssm_ring_active + m) % ssm_ring_n;
                const size_t dst_off = static_cast<size_t>(dst_slot) * ssm_snap_stride;
                float* sptr0 = ssm_state + dst_off + static_cast<size_t>(row0) * S_CONST;
                float* sptr1 = ssm_state + dst_off + static_cast<size_t>(row1) * S_CONST;
                store_rows(sptr0, sptr1, m0, m1, lane);
            }
        }
        if (!TREE && !ring_mode) {
            float* wptr0 = final_only_dst ? (final_only_dst + static_cast<size_t>(row0) * S_CONST) : mptr0;
            float* wptr1 = final_only_dst ? (final_only_dst + static_cast<size_t>(row1) * S_CONST) : mptr1;
            store_rows(wptr0, wptr1, m0, m1, lane);
        }
        if (tid == 0) {
            s_last[0] = (readers_per_k <= 1 || arrived_before + 1u == static_cast<uint32_t>(readers_per_k)) ? 1 : 0;
        }
        it.barrier(sycl::access::fence_space::global_and_local);

        // ---- Phase 4: gated RMSNorm + sigmoid(z) [+ FWHT] ----
        if (sg_id < M_CONST) {
            const int m = sg_id;
            float ov[N_P], sq = 0.0f;
            #pragma unroll
            for (int p = 0; p < N_P; ++p) {
                const float v = s_o[m * S_CONST + lane + p * SG];
                ov[p] = v; sq += v * v;
            }
            const float inv = sycl::rsqrt(sycl::reduce_over_group(sg, sq, sycl::plus<float>()) / static_cast<float>(S_CONST) + eps);
            const float* sgm = s_sig + m * S_CONST;
            float* op = norm_out + (static_cast<size_t>(m) * H_v + h_v) * S_CONST;
            if (xebit4_signs != nullptr) {
                #pragma unroll
                for (int p = 0; p < 8; ++p) {
                    const int i = lane + p * SG;
                    ov[p] = ov[p] * inv * s_nw[i] * sgm[i] * s_sign[i];
                }
                b70::fwht_128_sg16_inplace(sg, lane, ov);
                #pragma unroll
                for (int p = 0; p < 8; ++p) op[lane + p * SG] = ov[p];
                return;
            }
            #pragma unroll
            for (int p = 0; p < N_P; ++p) {
                const int i = lane + p * SG;
                op[i] = ov[p] * inv * s_nw[i] * sgm[i];
            }
            return;
        }

        // ---- Phase 5: Q/K conv state & replay ----
        if (qk_writer && s_last[0] != 0) {
            if (readers_per_k > 1 && wu == 0) {
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space> ctr(qk_arrive[h_k]);
                ctr.store(0u);
            }
            const float* xs = (w_which == 0) ? s_q : s_k;
            const float* raw = s_raw + static_cast<size_t>(w_which) * MS;
            float* store = (w_which == 0) ? q_store : k_store;
            if (store) {
                for (int m = 0; m < M_CONST; ++m)
                    store[static_cast<size_t>(m) * qk_dim + static_cast<size_t>(h_k) * S_CONST + w_t] = xs[m * S_CONST + w_t];
            }
            float s0 = o0, s1 = o1, s2 = o2;
            for (int m = 0; m < M_CONST; ++m) {
                const float cur = raw[m * S_CONST + w_t];
                if constexpr (TREE) {
                    const uint32_t anc = b70::ddt_anc(tree, m);
                    const int d = b70::ddt_depth(tree, m);
                    s1 = tree_tap_slm(raw, anc, d - 2, w_t, o0, o1, o2);
                    s2 = tree_tap_slm(raw, anc, d - 1, w_t, o0, o1, o2);
                }
                s0 = s1; s1 = s2; s2 = cur;
                if (conv_ring) {
                    const int dst_slot = (conv_ring_active + m) % conv_ring_n;
                    float* sp = conv_state + static_cast<size_t>(dst_slot) * conv_snap_stride + static_cast<size_t>(w_c) * 3;
                    sp[0] = s0; sp[1] = s1; sp[2] = s2;
                }
            }
            if (!conv_ring) { w_st[0] = s0; w_st[1] = s1; w_st[2] = s2; }
        }
    }
};

template <int S_CONST, int M_CONST, bool TREE, bool V2>
inline void submit_gdn_fused_ba_step(
    sycl::queue& q, const b70::gdn_fused::Plan& plan, const b70::gdn_fused::StepArgs& a,
    const uint8_t* W_ba, const float* X_ba, const float* dt_bias, const float* ssm_a, int K_ba,
    float* beta_store, float* g_store,
    float* tree_S, const DdTreePlan& tree
) {
    using KernelName = std::conditional_t<V2, GdnFusedBaStepSyclV2Kernel<S_CONST, M_CONST, TREE>,
                                             GdnFusedBaStepKernel<S_CONST, M_CONST, TREE>>;
    using KT = GdnFusedBaStepBody<S_CONST, M_CONST, TREE, V2>;
    using SlmWord = typename KT::SlmWord;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(S_CONST));
    const int qk_dim = plan.qk_dim(), v_dim = plan.v_dim();
    const size_t conv_stride = a.conv_snap_stride ? a.conv_snap_stride : (static_cast<size_t>(plan.conv_dim()) * 3);
    const size_t ssm_stride  = a.ssm_snap_stride ? a.ssm_snap_stride : (static_cast<size_t>(plan.H_v()) * S_CONST * S_CONST);
    // Two extra banks of 16 subgroup partials per row, one for beta and one for alpha.
    const size_t n_slm = gdn_fused::slm_floats(S_CONST, M_CONST) + 32 * M_CONST;
    constexpr size_t floats_per_word = sizeof(SlmWord) / sizeof(float);
    const auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<SlmWord, 1> slm((n_slm + floats_per_word - 1) / floats_per_word, h);
        sycl::local_accessor<int, 1> s_last(1, h);
        h.parallel_for<KernelName>(
            sycl::nd_range<1>(static_cast<size_t>(plan.H_v()) * KT::WG, KT::WG),
            KT{a.qkvz_in, a.in_row_stride, a.conv_w, a.conv_state, conv_stride, a.conv_ring_n, a.conv_ring_active,
               W_ba, X_ba, dt_bias, ssm_a, K_ba, beta_store, g_store,
               a.z_base, a.z_row_stride, a.z_col_offset, a.ssm_norm,
               a.ssm_state, ssm_stride, a.ssm_ring_n, a.ssm_ring_active, a.final_only_dst,
               a.norm_out, a.xebit4_signs, a.xebit4_sign_off, a.q_store, a.k_store, a.v_store,
               plan.H_k(), plan.H_v(), plan.hv_offset(), plan.hf_v_per_k(), qk_dim, v_dim,
               a.eps, q_scale, a.qk_arrive, plan.readers_per_k(), slm, s_last, tree_S, tree}
        );
    });
    ::b70::prof_emit(ev);
}

} // namespace detail

inline void launch_gdn_fused_ba_step(
    sycl::queue& q, const gdn_fused::Plan& plan, const gdn_fused::StepArgs& a,
    const uint8_t* w_ba, const float* d_cur, const float* dt_bias, const float* ssm_a, int K,
    float* beta_store, float* g_store, float* tree_S = nullptr, const DdTreePlan& tree = {}, bool use_v2 = false
) {
    gdn_fused::require_in_order(q);
    gdn_fused::check_step_args(plan, a, 128);
    if (!w_ba || !d_cur || !dt_bias || !ssm_a || K <= 0 || K % 64 != 0)
        throw std::invalid_argument("gdn_fused_ba: need Q8_0_P projection inputs and pairs of 32 weights");
    if (tree_S) {
        if (a.conv_ring_n < a.M || !a.final_only_dst)
            throw std::invalid_argument("gdn_fused_ba: tree verify needs a conv ring and a final-state slab");
        gdn_fused::check_tree_plan(tree, a.M);
    }
    const bool nontrivial_tree = (tree_S != nullptr) &&
        (tree.save4 != 0xFFFFFFFFu || tree.restore4 != 0xFFFFFFFFu || tree.final_row != a.M - 1);

    // V2 uses aligned float4 loads/stores. The scalar API also accepts
    // subviews and padded ring strides that need only float alignment.
    const auto aligned = [](const float* ptr) {
        return reinterpret_cast<uintptr_t>(ptr) % alignof(sycl::float4) == 0;
    };
    use_v2 = use_v2 && aligned(a.ssm_state) && aligned(a.final_only_dst) && aligned(tree_S)
             && (a.final_only_dst || a.ssm_ring_n <= 1 || a.ssm_snap_stride % 4 == 0);

    auto submit = [&]<int Rows, bool V2>() {
        if constexpr (Rows >= 2 && Rows <= kDdTreeRows) {
            if (nontrivial_tree)
                return detail::submit_gdn_fused_ba_step<128, Rows, true, V2>(
                    q, plan, a, w_ba, d_cur, dt_bias, ssm_a, K, beta_store, g_store, tree_S, tree);
        }
        detail::submit_gdn_fused_ba_step<128, Rows, false, V2>(
            q, plan, a, w_ba, d_cur, dt_bias, ssm_a, K, beta_store, g_store, nullptr, {});
    };
    auto launch = [&]<int Rows>() {
        if constexpr (Rows <= 8) {
            if (use_v2) return submit.template operator()<Rows, true>();
        }
        submit.template operator()<Rows, false>();
    };
    switch (a.M) {
        case 1: return launch.template operator()<1>();
        case 2: return launch.template operator()<2>();
        case 3: return launch.template operator()<3>();
        case 4: return launch.template operator()<4>();
        case 5: return launch.template operator()<5>();
        case 6: return launch.template operator()<6>();
        case 7: return launch.template operator()<7>();
        case 8: return launch.template operator()<8>();
        case 9: return launch.template operator()<9>();
        case 10: return launch.template operator()<10>();
        case 11: return launch.template operator()<11>();
        case 12: return launch.template operator()<12>();
        case 13: return launch.template operator()<13>();
        case 14: return launch.template operator()<14>();
        case 15: return launch.template operator()<15>();
        case 16: return launch.template operator()<16>();
        default: throw std::invalid_argument("gdn_fused_ba: unsupported row count");
    }
}

} // namespace b70
#endif // B70_SHARED_HOST_ONLY
