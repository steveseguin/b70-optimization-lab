#pragma once
// Grouped small-M (verify M=2..8 & short/tail prefill M=2..63) 0-ULP MoE kernels for GGUF I-quant types.
// Includes only single-TU consumer dependencies (include ONLY from qwen4_graph.hpp & its unit test!).
// Every kernel sets explicit grf_size<128> + sub_group_size<16>, 0 B spill/private/scratch, and executes the exact
// IEEE754 FP32 operation sequence of xe2_iquant_gguf.hpp (GateUp + Down) + launch_moe_slot_weighted_reduce.

#include "xe2_iquant_gguf.hpp"
#include "xe2_gemv.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace b70::iquant_moe_small_m {

inline constexpr int WG_SG = 8;   // 8 subgroups x 16 = 128 work-items/WG
inline constexpr int SG    = 16;  // Xe2 subgroup size

inline constexpr bool type_supported(uint32_t t) noexcept {
    return t == GGML_IQ3_S || t == GGML_IQ3_XXS || t == GGML_IQ2_S || t == GGML_IQ2_XS ||
           t == GGML_IQ2_XXS || t == GGML_IQ1_M || t == GGML_IQ1_S;
}

template <uint32_t WType>
inline constexpr int gu_rows_per_sg() noexcept {
    return (WType == GGML_IQ1_S || WType == GGML_IQ1_M || WType == GGML_IQ3_S) ? 1 : 2;
}

template <uint32_t WType>
inline constexpr int dn_rows_per_sg() noexcept {
    return (WType == GGML_IQ1_S || WType == GGML_IQ1_M) ? 1 : 2;
}

inline bool ptr_aligned4(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 3u) == 0u;
}

inline bool can_launch_gate_up(
    const sycl::queue& q, uint32_t w_gu_type,
    const uint8_t* W_gate, const uint8_t* W_up, const float* X, const int32_t* exp_ids, const float* act_out,
    int M, int top_k, int FF_exp, int K,
    int exp_lo, int exp_hi
) noexcept {
    if (!q.is_in_order() || !type_supported(w_gu_type)) return false;
    if (!W_gate || !X || !exp_ids || !act_out) return false;
    if (!ptr_aligned4(X) || !ptr_aligned4(exp_ids) || !ptr_aligned4(act_out)) return false;
    if (M < 2 || top_k <= 0 || top_k > iquant_detail::DownIq3sKernel::kMaxTopK) return false;
    const int64_t pairs = static_cast<int64_t>(M) * static_cast<int64_t>(top_k);
    if (pairs <= 0 || pairs > 512) return false;
    if (FF_exp <= 0 || K <= 0 || (K % 256) != 0) return false;
    if (exp_lo < 0 || exp_hi <= exp_lo || (static_cast<int64_t>(exp_hi) - static_cast<int64_t>(exp_lo)) > B70_MOE_MAX_EXP)
        return false;
    const size_t exp_rows = static_cast<size_t>(FF_exp) * (W_up ? 1u : 2u);
    if (!iquant_detail::routed_extents_fit(M, top_k, FF_exp, exp_rows,
                                           iquant_detail::row_bytes(w_gu_type, K), exp_lo, exp_hi)) {
        return false;
    }
    return true;
}

inline bool can_launch_ffn(
    const sycl::queue& q, uint32_t w_gu_type, uint32_t w_down_type,
    const uint8_t* W_gate, const uint8_t* W_up, const uint8_t* W_down,
    const float* X, const int32_t* exp_ids, const float* exp_wts,
    const float* act_scratch, const float* out,
    int M, int top_k, int FF_exp, int E, int K,
    int exp_lo, int exp_hi
) noexcept {
    if (!can_launch_gate_up(q, w_gu_type, W_gate, W_up, X, exp_ids, act_scratch,
                            M, top_k, FF_exp, K, exp_lo, exp_hi))
        return false;
    if (!type_supported(w_down_type) || !W_down || !exp_wts || !out) return false;
    if (!ptr_aligned4(exp_wts) || !ptr_aligned4(out)) return false;
    if (E <= 0 || (FF_exp % 256) != 0) return false;
    // launch_moe_slot_weighted_reduce computes total = M * E in 32-bit int.
    if (static_cast<int64_t>(M) * static_cast<int64_t>(E) > std::numeric_limits<int>::max()) return false;
    if (!iquant_detail::routed_extents_fit(M, top_k, FF_exp, static_cast<size_t>(E),
                                           iquant_detail::row_bytes(w_down_type, FF_exp), exp_lo, exp_hi)) {
        return false;
    }
    return true;
}

struct PreparedPlan {
    MoeGroupPlan plan{};
    float* d_down_slot = nullptr;
    const iquant_detail::DeviceLut* lut = nullptr;
    int max_u = 0;
    int total_pairs = 0;
    int E_for_down_slot = 0;
};

template <uint32_t WType>
inline const typename iquant_detail::IqGrid<WType>::T* iq_grid_slm_2d(
    sycl::nd_item<2> it, const iquant_detail::DeviceLut* lut
) {
    using GT = typename iquant_detail::IqGrid<WType>::T;
    constexpr int N = iquant_detail::IqGrid<WType>::N;
    auto* sm = *sycl::ext::oneapi::group_local_memory_for_overwrite<GT[N]>(it.get_group());
    const GT* g = iquant_detail::IqGrid<WType>::global(lut);
    for (int i = static_cast<int>(it.get_local_linear_id()); i < N; i += WG_SG * SG) sm[i] = g[i];
    sycl::group_barrier(it.get_group());
    return sm;
}

template <uint32_t WType, bool USE_GEGLU>
struct IqMoeGroupedSmallMGateUpKernel {
    static constexpr int R = gu_rows_per_sg<WType>();

    const uint8_t* W_gate;
    const uint8_t* W_up;
    const float* X;
    const int32_t* d_n_unique;
    const int32_t* d_u_exp;
    const int32_t* d_u_cnt;
    const int32_t* d_u_tok;
    const int32_t* d_u_slot;
    float* act_out;
    const iquant_detail::DeviceLut* lut;
    size_t rb;
    size_t exp_bytes_gate;
    size_t exp_bytes_up;
    int FF;
    int K;
    bool x_aligned16;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG>};
    }

    template <int CNT, typename GridPtrT>
    inline void eval_cnt(
        const sycl::sub_group& sg, int lane, int u, int ff0, const GridPtrT* gridt
    ) const {
        const float* xp[CNT];
        int sp[CNT];
        #pragma unroll
        for (int c = 0; c < CNT; ++c) {
            xp[c] = X + static_cast<size_t>(d_u_tok[u * 4 + c]) * static_cast<size_t>(K);
            sp[c] = d_u_slot[u * 4 + c];
        }

        const size_t le = static_cast<size_t>(d_u_exp[u]);
        const uint8_t* gp[R];
        const uint8_t* up[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const size_t ff = static_cast<size_t>(sycl::min(ff0 + r, FF - 1));
            gp[r] = W_gate + le * exp_bytes_gate + ff * rb;
            up[r] = W_up
                ? W_up + le * exp_bytes_up + ff * rb
                : W_gate + le * exp_bytes_gate + (static_cast<size_t>(FF) + ff) * rb;
        }

        float ag[R][CNT];
        float au[R][CNT];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int c = 0; c < CNT; ++c) {
                ag[r][c] = 0.0f;
                au[r][c] = 0.0f;
            }
        }

        if constexpr (WType == GGML_IQ3_S) {
            const int r8 = lane & 7, half = lane >> 3, l = r8 >> 1, second = r8 & 1;
            const int nb = K / 256;
            for (int b = 0; b < nb; ++b) {
                const size_t off = static_cast<size_t>(b) * 110u;
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint8_t* gb = gp[r] + off;
                    const uint8_t* ub = up[r] + off;
                    const float dg = iquant_detail::half_float(iquant_detail::load_u16(gb));
                    const float du = iquant_detail::half_float(iquant_detail::load_u16(ub));
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const int ib = 2 * p + half;
                        const auto gr = iquant_detail::load_iq3s_raw(gb, gridt, ib, l, second, dg);
                        const auto ur = iquant_detail::load_iq3s_raw(ub, gridt, ib, l, second, du);
                        float gf[4], uf[4];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int gv = static_cast<int>((gr.grid >> (8 * j)) & 255u);
                            const int uv = static_cast<int>((ur.grid >> (8 * j)) & 255u);
                            gf[j] = static_cast<float>((gr.signs & (1u << (second * 4 + j))) ? -gv : gv);
                            uf[j] = static_cast<float>((ur.signs & (1u << (second * 4 + j))) ? -uv : uv);
                        }
                        const int kb = b * 256 + ib * 32 + l * 8 + second * 4;
                        #pragma unroll
                        for (int c = 0; c < CNT; ++c) {
                            float x0, x1, x2, x3;
                            if (x_aligned16) {
                                const sycl::float4 xv = *reinterpret_cast<const sycl::float4*>(xp[c] + kb);
                                x0 = xv.x(); x1 = xv.y(); x2 = xv.z(); x3 = xv.w();
                            } else {
                                x0 = xp[c][kb + 0]; x1 = xp[c][kb + 1]; x2 = xp[c][kb + 2]; x3 = xp[c][kb + 3];
                            }
                            float rg = ::b70::mac(0.0f, gf[0], x0);
                            float ru = ::b70::mac(0.0f, uf[0], x0);
                            rg = ::b70::mac(rg, gf[1], x1); ru = ::b70::mac(ru, uf[1], x1);
                            rg = ::b70::mac(rg, gf[2], x2); ru = ::b70::mac(ru, uf[2], x2);
                            rg = ::b70::mac(rg, gf[3], x3); ru = ::b70::mac(ru, uf[3], x3);
                            ag[r][c] = ::b70::mac(ag[r][c], gr.db, rg);
                            au[r][c] = ::b70::mac(au[r][c], ur.db, ru);
                        }
                    }
                }
            }
        } else {
            constexpr bool kCSign = iquant_detail::kIqMoeFast<WType> && WType != GGML_IQ2_S;
            constexpr size_t kBlkBytes = iquant_detail::block_bytes(WType);
            const int nb = K / 256;
            for (int b = 0; b < nb; ++b) {
                const size_t off = static_cast<size_t>(b) * kBlkBytes;
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    auto wg_vis = [&](int k, float w) {
                        #pragma unroll
                        for (int c = 0; c < CNT; ++c) ag[r][c] = ::b70::mac(ag[r][c], w, xp[c][k]);
                    };
                    auto wu_vis = [&](int k, float w) {
                        #pragma unroll
                        for (int c = 0; c < CNT; ++c) au[r][c] = ::b70::mac(au[r][c], w, xp[c][k]);
                    };
                    iquant_detail::visit_block_g<WType, kCSign>(gp[r] + off, lut, gridt, b * 256, lane, wg_vis);
                    iquant_detail::visit_block_g<WType, kCSign>(up[r] + off, lut, gridt, b * 256, lane, wu_vis);
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int c = 0; c < CNT; ++c) {
                const float gv = sycl::reduce_over_group(sg, ag[r][c], sycl::plus<float>());
                const float uv = sycl::reduce_over_group(sg, au[r][c], sycl::plus<float>());
                if (lane == 0 && ff0 + r < FF) {
                    act_out[static_cast<size_t>(sp[c]) * static_cast<size_t>(FF) + static_cast<size_t>(ff0 + r)] =
                        iquant_detail::GateUpKernel<WType, USE_GEGLU>::act_mul(gv, uv);
                }
            }
        }
    }

    void operator()(sycl::nd_item<2> it) const {
        // Work-group-uniform early exit before SLM loads / barrier.
        const int u = static_cast<int>(it.get_group(0));
        if (u >= d_n_unique[0]) return;

        const auto* gridt = [&]() {
            if constexpr (WType == GGML_IQ3_S) {
                auto* sm = *sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t[512]>(it.get_group());
                for (int i = static_cast<int>(it.get_local_linear_id()); i < 512; i += WG_SG * SG) {
                    sm[i] = lut->iq3s[i];
                }
                sycl::group_barrier(it.get_group());
                return static_cast<const uint32_t*>(sm);
            } else if constexpr (iquant_detail::kIqMoeFast<WType>) {
                return iq_grid_slm_2d<WType>(it, lut);
            } else {
                return iquant_detail::IqGrid<WType>::global(lut);
            }
        }();

        const auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int ff0   = (static_cast<int>(it.get_group(1)) * WG_SG + sg_id) * R;
        if (ff0 >= FF) return;

        const int cnt = d_u_cnt[u];
        if (cnt <= 1)      eval_cnt<1>(sg, lane, u, ff0, gridt);
        else if (cnt == 2) eval_cnt<2>(sg, lane, u, ff0, gridt);
        else if (cnt == 3) eval_cnt<3>(sg, lane, u, ff0, gridt);
        else               eval_cnt<4>(sg, lane, u, ff0, gridt);
    }
};

template <uint32_t WType>
struct IqMoeGroupedSmallMDownKernel {
    static constexpr int R = dn_rows_per_sg<WType>();

    const uint8_t* W;
    const float* act_in;
    const int32_t* d_n_unique;
    const int32_t* d_u_exp;
    const int32_t* d_u_cnt;
    const int32_t* d_u_slot;
    float* down_slot;
    const iquant_detail::DeviceLut* lut;
    size_t rb;
    size_t exp_bytes;
    int E;
    int FF;
    bool act_aligned16;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG>};
    }

    template <int CNT, typename GridPtrT>
    inline void eval_cnt(
        const sycl::sub_group& sg, int lane, int u, int row0, const GridPtrT* gridt
    ) const {
        int sp[CNT];
        const float* xp[CNT];
        #pragma unroll
        for (int c = 0; c < CNT; ++c) {
            sp[c] = d_u_slot[u * 4 + c];
            xp[c] = act_in + static_cast<size_t>(sp[c]) * static_cast<size_t>(FF);
        }

        const size_t le = static_cast<size_t>(d_u_exp[u]);
        const uint8_t* wp[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const size_t rr = static_cast<size_t>(sycl::min(row0 + r, E - 1));
            wp[r] = W + le * exp_bytes + rr * rb;
        }

        float acc[R][CNT];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int c = 0; c < CNT; ++c) acc[r][c] = 0.0f;
        }

        if constexpr (WType == GGML_IQ3_S) {
            const int r8 = lane & 7, half = lane >> 3, l = r8 >> 1, second = r8 & 1;
            const int nb = FF / 256;
            for (int b = 0; b < nb; ++b) {
                const size_t off = static_cast<size_t>(b) * 110u;
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint8_t* wb = wp[r] + off;
                    const float dw = iquant_detail::half_float(iquant_detail::load_u16(wb));
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        const int ib = 2 * p + half;
                        const auto wr = iquant_detail::load_iq3s_raw(wb, gridt, ib, l, second, dw);
                        float wf[4];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int wv = static_cast<int>((wr.grid >> (8 * j)) & 255u);
                            wf[j] = static_cast<float>((wr.signs & (1u << (second * 4 + j))) ? -wv : wv);
                        }
                        const int kb = b * 256 + ib * 32 + l * 8 + second * 4;
                        #pragma unroll
                        for (int c = 0; c < CNT; ++c) {
                            float x0, x1, x2, x3;
                            if (act_aligned16) {
                                const sycl::float4 xv = *reinterpret_cast<const sycl::float4*>(xp[c] + kb);
                                x0 = xv.x(); x1 = xv.y(); x2 = xv.z(); x3 = xv.w();
                            } else {
                                x0 = xp[c][kb + 0]; x1 = xp[c][kb + 1]; x2 = xp[c][kb + 2]; x3 = xp[c][kb + 3];
                            }
                            float rw = ::b70::mac(0.0f, wf[0], x0);
                            rw = ::b70::mac(rw, wf[1], x1);
                            rw = ::b70::mac(rw, wf[2], x2);
                            rw = ::b70::mac(rw, wf[3], x3);
                            acc[r][c] = ::b70::mac(acc[r][c], wr.db, rw);
                        }
                    }
                }
            }
        } else {
            constexpr bool kCSign = iquant_detail::kIqMoeFast<WType> && WType != GGML_IQ2_S;
            constexpr size_t kBlkBytes = iquant_detail::block_bytes(WType);
            const int nb = FF / 256;
            for (int b = 0; b < nb; ++b) {
                const size_t off = static_cast<size_t>(b) * kBlkBytes;
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    auto w_vis = [&](int k, float w) {
                        #pragma unroll
                        for (int c = 0; c < CNT; ++c) acc[r][c] = ::b70::mac(acc[r][c], w, xp[c][k]);
                    };
                    iquant_detail::visit_block_g<WType, kCSign>(wp[r] + off, lut, gridt, b * 256, lane, w_vis);
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int c = 0; c < CNT; ++c) {
                const float dot = sycl::reduce_over_group(sg, acc[r][c], sycl::plus<float>());
                if (lane == 0 && row0 + r < E) {
                    down_slot[static_cast<size_t>(sp[c]) * static_cast<size_t>(E) + static_cast<size_t>(row0 + r)] = dot;
                }
            }
        }
    }

    void operator()(sycl::nd_item<2> it) const {
        const int u = static_cast<int>(it.get_group(0));
        if (u >= d_n_unique[0]) return;

        const auto* gridt = [&]() {
            if constexpr (WType == GGML_IQ3_S) {
                auto* sm = *sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t[512]>(it.get_group());
                for (int i = static_cast<int>(it.get_local_linear_id()); i < 512; i += WG_SG * SG) {
                    sm[i] = lut->iq3s[i];
                }
                sycl::group_barrier(it.get_group());
                return static_cast<const uint32_t*>(sm);
            } else if constexpr (iquant_detail::kIqMoeFast<WType>) {
                return iq_grid_slm_2d<WType>(it, lut);
            } else {
                return iquant_detail::IqGrid<WType>::global(lut);
            }
        }();

        const auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        const int row0  = (static_cast<int>(it.get_group(1)) * WG_SG + sg_id) * R;
        if (row0 >= E) return;

        const int cnt = d_u_cnt[u];
        if (cnt <= 1)      eval_cnt<1>(sg, lane, u, row0, gridt);
        else if (cnt == 2) eval_cnt<2>(sg, lane, u, row0, gridt);
        else if (cnt == 3) eval_cnt<3>(sg, lane, u, row0, gridt);
        else               eval_cnt<4>(sg, lane, u, row0, gridt);
    }
};

inline void launch_zero_oob_act_slots(
    sycl::queue& q, const int32_t* exp_ids, float* act_out,
    int total_pairs, int FF_exp, int exp_lo, int exp_hi
) {
    const size_t total = static_cast<size_t>(total_pairs) * static_cast<size_t>(FF_exp);
    constexpr int WG = 256;
    const size_t glob = ((total + WG - 1) / WG) * WG;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, WG), [=](sycl::nd_item<1> it) {
        const size_t idx = it.get_global_id(0);
        if (idx >= total) return;
        const size_t mk = idx / static_cast<size_t>(FF_exp);
        const int eid = exp_ids[mk];
        if (eid < exp_lo || eid >= exp_hi) act_out[idx] = 0.0f;
    }));
}

inline PreparedPlan prepare_and_launch_gate_up(
    sycl::queue& q, uint32_t w_gu_type, bool use_geglu,
    const uint8_t* W_gate, const uint8_t* W_up, const float* X,
    const int32_t* exp_ids, float* act_out,
    int M, int top_k, int FF_exp, int K,
    int exp_lo, int exp_hi, int E_for_down_slot,
    bool zero_oob_slots = false
) {
    if (!can_launch_gate_up(q, w_gu_type, W_gate, W_up, X, exp_ids, act_out, M, top_k, FF_exp, K, exp_lo, exp_hi) ||
        E_for_down_slot < 0) {
        throw std::invalid_argument("iquant_moe_small_m: invalid arguments to prepare_and_launch_gate_up");
    }
    const iquant_detail::DeviceLut* lut = iquant_detail::device_lut(q);
    if (!lut) throw std::runtime_error("iquant_moe_small_m: device_lut allocation failed");

    PreparedPlan pp{};
    pp.lut = lut;
    pp.total_pairs = M * top_k;
    pp.max_u = pp.total_pairs;
    pp.E_for_down_slot = E_for_down_slot;
    moe_scratch_pool().acquire(
        q, pp.max_u * 4, pp.max_u * 4,
        static_cast<size_t>(std::max(1, E_for_down_slot)) * static_cast<size_t>(pp.total_pairs),
        pp.plan, pp.d_down_slot);

    int32_t* d_n_unique = pp.plan.d_num_tiles;
    int32_t* d_u_exp    = pp.plan.d_tile_exp;
    int32_t* d_u_cnt    = pp.plan.d_tile_start;
    int32_t* d_u_tok    = pp.plan.d_tile_len;
    int32_t* d_u_slot   = pp.plan.d_sorted_tok;

    if (pp.total_pairs <= 64) {
        launch_moe_dedup_small_m(q, exp_ids, M, top_k, exp_lo, exp_hi, d_n_unique, d_u_exp, d_u_cnt, d_u_tok, d_u_slot);
    } else {
        launch_moe_dedup_wide_m(q, exp_ids, M, top_k, exp_lo, exp_hi, d_n_unique, d_u_exp, d_u_cnt, d_u_tok, d_u_slot);
    }
    if (zero_oob_slots) {
        launch_zero_oob_act_slots(q, exp_ids, act_out, pp.total_pairs, FF_exp, exp_lo, exp_hi);
    }

    const size_t rb = iquant_detail::row_bytes(w_gu_type, K);
    const size_t ebg = rb * (W_up ? static_cast<size_t>(FF_exp) : 2u * static_cast<size_t>(FF_exp));
    const size_t ebu = rb * static_cast<size_t>(FF_exp);
    const bool x_aligned16 = ((K & 3) == 0) && ((reinterpret_cast<uintptr_t>(X) & 15u) == 0u);

    auto run_gu = [&](auto tag) {
        constexpr uint32_t T = decltype(tag)::value;
        constexpr size_t WG_ROWS = static_cast<size_t>(WG_SG * gu_rows_per_sg<T>());
        const size_t gn = (static_cast<size_t>(FF_exp) + WG_ROWS - 1u) / WG_ROWS;
        const sycl::nd_range<2> rng(sycl::range<2>(static_cast<size_t>(pp.max_u), gn * WG_SG * SG),
                                    sycl::range<2>(1, WG_SG * SG));
        if (use_geglu) {
            prof_emit(q.parallel_for(
                rng,
                IqMoeGroupedSmallMGateUpKernel<T, true>{
                    W_gate, W_up, X, d_n_unique, d_u_exp, d_u_cnt, d_u_tok, d_u_slot,
                    act_out, lut, rb, ebg, ebu, FF_exp, K, x_aligned16}));
        } else {
            prof_emit(q.parallel_for(
                rng,
                IqMoeGroupedSmallMGateUpKernel<T, false>{
                    W_gate, W_up, X, d_n_unique, d_u_exp, d_u_cnt, d_u_tok, d_u_slot,
                    act_out, lut, rb, ebg, ebu, FF_exp, K, x_aligned16}));
        }
    };
    switch (w_gu_type) {
        case GGML_IQ3_S:   run_gu(std::integral_constant<uint32_t, GGML_IQ3_S>{});   break;
        case GGML_IQ3_XXS: run_gu(std::integral_constant<uint32_t, GGML_IQ3_XXS>{}); break;
        case GGML_IQ2_S:   run_gu(std::integral_constant<uint32_t, GGML_IQ2_S>{});   break;
        case GGML_IQ2_XS:  run_gu(std::integral_constant<uint32_t, GGML_IQ2_XS>{});  break;
        case GGML_IQ2_XXS: run_gu(std::integral_constant<uint32_t, GGML_IQ2_XXS>{}); break;
        case GGML_IQ1_M:   run_gu(std::integral_constant<uint32_t, GGML_IQ1_M>{});   break;
        case GGML_IQ1_S:   run_gu(std::integral_constant<uint32_t, GGML_IQ1_S>{});   break;
        default:
            throw std::runtime_error("iquant_moe_small_m: unsupported gate/up wtype " + std::to_string(w_gu_type));
    }
    return pp;
}

inline void launch_down_and_reduce(
    sycl::queue& q, uint32_t w_down_type,
    const uint8_t* W_down, const float* act_in,
    const int32_t* exp_ids, const float* exp_wts, float* out,
    int M, int top_k, int E, int FF_exp,
    bool add_to_out, int exp_lo, int exp_hi,
    const PreparedPlan& pp
) {
    if (!q.is_in_order() || !type_supported(w_down_type) || !W_down || !act_in || !exp_ids || !exp_wts || !out ||
        !ptr_aligned4(act_in) || !ptr_aligned4(exp_ids) || !ptr_aligned4(exp_wts) || !ptr_aligned4(out) ||
        M < 2 || top_k <= 0 || top_k > iquant_detail::DownIq3sKernel::kMaxTopK || E <= 0 || FF_exp <= 0 ||
        (FF_exp % 256) != 0 || exp_lo < 0 || exp_hi <= exp_lo ||
        (static_cast<int64_t>(exp_hi) - static_cast<int64_t>(exp_lo)) > B70_MOE_MAX_EXP ||
        static_cast<int64_t>(M) * static_cast<int64_t>(E) > std::numeric_limits<int>::max() ||
        pp.total_pairs != M * top_k || pp.E_for_down_slot < E || !pp.lut || !pp.d_down_slot ||
        !iquant_detail::routed_extents_fit(M, top_k, FF_exp, static_cast<size_t>(E),
                                           iquant_detail::row_bytes(w_down_type, FF_exp), exp_lo, exp_hi)) {
        throw std::invalid_argument("iquant_moe_small_m: invalid arguments to launch_down_and_reduce");
    }
    const size_t rb = iquant_detail::row_bytes(w_down_type, FF_exp);
    const size_t exp_bytes = rb * static_cast<size_t>(E);
    const bool act_aligned16 = ((FF_exp & 3) == 0) && ((reinterpret_cast<uintptr_t>(act_in) & 15u) == 0u);
    const int32_t* d_n_unique = pp.plan.d_num_tiles;
    const int32_t* d_u_exp    = pp.plan.d_tile_exp;
    const int32_t* d_u_cnt    = pp.plan.d_tile_start;
    const int32_t* d_u_slot   = pp.plan.d_sorted_tok;

    auto run_dn = [&](auto tag) {
        constexpr uint32_t T = decltype(tag)::value;
        constexpr size_t WG_ROWS = static_cast<size_t>(WG_SG * dn_rows_per_sg<T>());
        const size_t gn = (static_cast<size_t>(E) + WG_ROWS - 1u) / WG_ROWS;
        const sycl::nd_range<2> rng(sycl::range<2>(static_cast<size_t>(pp.max_u), gn * WG_SG * SG),
                                    sycl::range<2>(1, WG_SG * SG));
        prof_emit(q.parallel_for(
            rng,
            IqMoeGroupedSmallMDownKernel<T>{
                W_down, act_in, d_n_unique, d_u_exp, d_u_cnt, d_u_slot,
                pp.d_down_slot, pp.lut, rb, exp_bytes, E, FF_exp, act_aligned16}));
    };
    switch (w_down_type) {
        case GGML_IQ3_S:   run_dn(std::integral_constant<uint32_t, GGML_IQ3_S>{});   break;
        case GGML_IQ3_XXS: run_dn(std::integral_constant<uint32_t, GGML_IQ3_XXS>{}); break;
        case GGML_IQ2_S:   run_dn(std::integral_constant<uint32_t, GGML_IQ2_S>{});   break;
        case GGML_IQ2_XS:  run_dn(std::integral_constant<uint32_t, GGML_IQ2_XS>{});  break;
        case GGML_IQ2_XXS: run_dn(std::integral_constant<uint32_t, GGML_IQ2_XXS>{}); break;
        case GGML_IQ1_M:   run_dn(std::integral_constant<uint32_t, GGML_IQ1_M>{});   break;
        case GGML_IQ1_S:   run_dn(std::integral_constant<uint32_t, GGML_IQ1_S>{});   break;
        default:
            throw std::runtime_error("iquant_moe_small_m: unsupported down wtype " + std::to_string(w_down_type));
    }

    launch_moe_slot_weighted_reduce(q, pp.d_down_slot, exp_ids, exp_wts, out, M, top_k, E, add_to_out, exp_lo, exp_hi);
}

inline void launch_ffn(
    sycl::queue& q, uint32_t w_gu_type, uint32_t w_down_type, bool use_geglu,
    const uint8_t* W_gate, const uint8_t* W_up, const uint8_t* W_down,
    const float* X, const int32_t* exp_ids, const float* exp_wts,
    float* act_scratch, float* out,
    int M, int top_k, int FF_exp, int E, int K,
    bool add_to_out, int exp_lo, int exp_hi
) {
    if (!can_launch_ffn(q, w_gu_type, w_down_type, W_gate, W_up, W_down, X, exp_ids, exp_wts,
                        act_scratch, out, M, top_k, FF_exp, E, K, exp_lo, exp_hi)) {
        throw std::invalid_argument("iquant_moe_small_m: invalid arguments to launch_ffn");
    }
    const PreparedPlan pp = prepare_and_launch_gate_up(
        q, w_gu_type, use_geglu, W_gate, W_up, X, exp_ids, act_scratch,
        M, top_k, FF_exp, K, exp_lo, exp_hi, E, /*zero_oob_slots=*/false);
    launch_down_and_reduce(
        q, w_down_type, W_down, act_scratch, exp_ids, exp_wts, out,
        M, top_k, E, FF_exp, add_to_out, exp_lo, exp_hi, pp);
}

} // namespace b70::iquant_moe_small_m
