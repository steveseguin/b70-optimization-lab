#pragma once
// Grouped small-M (verify M=2..8 & short/tail prefill M=2..63) 0-ULP MoE kernels for GGUF I-quant types.
// Includes only single-TU consumer dependencies (include ONLY from qwen4_graph.hpp & its unit test!).
// GateUp and Down target 0 B spill/private/scratch at grf_size<128> + sub_group_size<16> and preserve the
// FP32 operation sequence of xe2_iquant_gguf.hpp (GateUp + Down) + launch_moe_slot_weighted_reduce.

#include "iquant_lut_cache.hpp"
#include "xe2_iquant_gguf.hpp"
#include "xe2_gemv.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace b70::iquant_moe_small_m {

inline constexpr int WG_SG = 8;   // 8 subgroups x 16 = 128 work-items/WG
inline constexpr int SG    = 16;  // Xe2 subgroup size

inline bool env_bool_opt(const char* name, bool default_val) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return default_val;
    if (std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 ||
        std::strcmp(v, "TRUE") == 0 || std::strcmp(v, "on") == 0 ||
        std::strcmp(v, "ON") == 0) {
        return true;
    }
    if (std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 ||
        std::strcmp(v, "FALSE") == 0 || std::strcmp(v, "off") == 0 ||
        std::strcmp(v, "OFF") == 0) {
        return false;
    }
    return default_val;
}

inline bool fast_v2_enabled() noexcept {
    return env_bool_opt("B70_IQUANT_MOE_FAST_V2", false);
}

// Decoupled Track-A SG16 coalesced 110B IQ3_S block-unpack switches:
// - B70_IQUANT_MOE_SG_VERIFY (default false): M <= 8 GateUp + VerifyDown (Card-5 ABBA 0.75x-0.97x, opt-in).
// - B70_IQUANT_MOE_SG_SMALLM (default false): M >= 9 SmallMDown with 0-SLM L1 grid (1.38x in 64-expert L2-resident Card-5 microbench, 0.79x in live 40-layer 16.8 GiB cold-DRAM prefill; opt-in).
// - B70_IQUANT_MOE_SG_SMALLM_GU (default false): M >= 9 GateUp (Card-5 ABBA 0.80x-0.83x, opt-in).
inline bool sg_verify_enabled() noexcept {
    return env_bool_opt("B70_IQUANT_MOE_SG_VERIFY", false);
}

inline bool sg_smallm_enabled() noexcept {
    return env_bool_opt("B70_IQUANT_MOE_SG_SMALLM", false);
}

inline bool sg_smallm_gu_enabled() noexcept {
    return env_bool_opt("B70_IQUANT_MOE_SG_SMALLM_GU", false);
}

inline constexpr bool verify_down_type_supported(uint32_t t) noexcept {
    return t == GGML_IQ3_S || t == GGML_IQ3_XXS || t == GGML_IQ2_S || t == GGML_IQ2_XS || t == GGML_IQ2_XXS;
}

inline constexpr bool type_supported(uint32_t t) noexcept {
    return verify_down_type_supported(t) || t == GGML_IQ1_M || t == GGML_IQ1_S;
}

template <uint32_t WType>
inline constexpr int gu_rows_per_sg() noexcept {
    return (WType == GGML_IQ1_S || WType == GGML_IQ1_M) ? 1 : 2;
}

template <uint32_t WType>
inline constexpr int dn_rows_per_sg() noexcept {
    return (WType == GGML_IQ1_S || WType == GGML_IQ1_M) ? 1 : 2;
}

inline bool ptr_aligned2(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & 1u) == 0u;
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
    if (w_gu_type == GGML_IQ3_S && (!ptr_aligned2(W_gate) || (W_up && !ptr_aligned2(W_up)))) return false;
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
    if (w_down_type == GGML_IQ3_S && !ptr_aligned2(W_down)) return false;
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

inline bool can_launch_verify_down(
    const sycl::queue& q, uint32_t w_down_type,
    const uint8_t* W_down, const float* act_in, const int32_t* exp_ids, const float* exp_wts, const float* out,
    int M, int top_k, int E, int FF_exp, int exp_lo, int exp_hi
) noexcept {
    if (!q.is_in_order() || !verify_down_type_supported(w_down_type)) return false;
    if (!W_down || !act_in || !exp_ids || !exp_wts || !out) return false;
    if (w_down_type == GGML_IQ3_S ? !ptr_aligned2(W_down) : !ptr_aligned4(W_down)) return false;
    if (!ptr_aligned4(act_in) || !ptr_aligned4(exp_ids) || !ptr_aligned4(exp_wts) || !ptr_aligned4(out)) return false;
    if (M < 2 || M > 8 || top_k < 1 || top_k > 16 || M * top_k > 64) return false;
    if (E <= 0 || FF_exp <= 0 || FF_exp % 256 != 0) return false;
    if (exp_lo < 0 || exp_hi <= exp_lo ||
        (static_cast<int64_t>(exp_hi) - static_cast<int64_t>(exp_lo)) > B70_MOE_MAX_EXP) return false;
    return iquant_detail::routed_extents_fit(M, top_k, FF_exp, static_cast<size_t>(E),
                                              iquant_detail::row_bytes(w_down_type, FF_exp), exp_lo, exp_hi);
}

struct PreparedPlan {
    MoeGroupPlan plan{};
    float* d_down_slot = nullptr;
    const iquant_detail::DeviceLut* lut = nullptr;
    int max_u = 0;
    int total_pairs = 0;
    int E_for_down_slot = 0;
    int M = 0;
    int top_k = 0;
    int exp_lo = 0;
    int exp_hi = 0;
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

// IQ3_S blocks are 110 bytes, so even a 4-byte-aligned row can have 2-byte-aligned headers.
struct Iq3sHeader {
    float d;
    uint32_t qh_lo, qh_hi, sc32;
};

inline Iq3sHeader load_iq3s_header_v1(const uint8_t* blk) {
    using iquant_detail::load_u16;
    return {iquant_detail::half_float(load_u16(blk)),
            load_u16(blk + 66) | (uint32_t(load_u16(blk + 68)) << 16),
            load_u16(blk + 70) | (uint32_t(load_u16(blk + 72)) << 16),
            load_u16(blk + 106) | (uint32_t(load_u16(blk + 108)) << 16)};
}

inline uint16_t load_u16_a2(const uint8_t* p) noexcept {
    uint16_t v;
    std::memcpy(&v, __builtin_assume_aligned(p, 2), sizeof(v));
    return v;
}

inline uint32_t load_u32_a2(const uint8_t* p) noexcept {
    return static_cast<uint32_t>(load_u16_a2(p)) |
           (static_cast<uint32_t>(load_u16_a2(p + 2)) << 16);
}

inline uint32_t load_u32_a4(const uint8_t* p) noexcept {
    uint32_t v;
    std::memcpy(&v, __builtin_assume_aligned(p, 4), sizeof(v));
    return v;
}

inline Iq3sHeader load_iq3s_header_a2(const uint8_t* blk) noexcept {
    return {iquant_detail::half_float(load_u16_a2(blk)),
            load_u32_a2(blk + 66),
            load_u32_a2(blk + 70),
            load_u32_a2(blk + 106)};
}

template <bool ALIGNED_V2>
inline Iq3sHeader load_iq3s_header(const uint8_t* blk) {
    if constexpr (ALIGNED_V2) return load_iq3s_header_a2(blk);
    else return load_iq3s_header_v1(blk);
}

struct Iq3sBlockSg16 {
    Iq3sHeader h;
    uint32_t qs_word;
    uint32_t whi_shift;
};

// Coalesced 2-byte-aligned 110B IQ3_S block loader across SG16 with strictly in-bounds 0..109 reads.
// Splits on uniform (blk & 2) so all 32-bit vector loads are 4B-aligned and uses constant-lane
// select_from_group + unconditional shift_group_left (0 SLM, 0 barriers, 0 indirect a0 shuffles).
inline Iq3sBlockSg16 load_iq3s_block_sg16_a2(
    const sycl::sub_group& sg, int lane, const uint8_t* blk
) noexcept {
    if ((reinterpret_cast<uintptr_t>(blk) & 2u) == 0u) {
        const uint32_t w_lo = load_u32_a4(blk + 4 * lane);
        const uint32_t w_hi = (lane < 11)
            ? load_u32_a4(blk + 64 + 4 * lane)
            : ((lane == 11) ? static_cast<uint32_t>(load_u16_a2(blk + 108)) : 0u);
        const uint32_t w_lo_0 = sycl::select_from_group(sg, w_lo, 0);
        const uint32_t w_hi_0 = sycl::select_from_group(sg, w_hi, 0);
        const uint32_t sh_lo = sycl::shift_group_left(sg, w_lo, 1);
        const uint32_t sh_hi = sycl::shift_group_left(sg, w_hi, 1);
        const uint32_t next_lo = (lane == 15) ? w_hi_0 : sh_lo;
        const uint32_t next_hi = (lane < 15) ? sh_hi : 0u;
        const uint32_t qs_word = (w_lo >> 16) | (next_lo << 16);
        const uint32_t whi_shift = (w_hi >> 16) | (next_hi << 16);
        const Iq3sHeader h{
            iquant_detail::half_float(static_cast<uint16_t>(w_lo_0 & 0xFFFFu)),
            sycl::select_from_group(sg, whi_shift, 0),
            sycl::select_from_group(sg, whi_shift, 1),
            sycl::select_from_group(sg, whi_shift, 10)};
        return {h, qs_word, whi_shift};
    }
    const uint16_t d16 = load_u16_a2(blk);
    const uint32_t qs_word = load_u32_a4(blk + 2 + 4 * lane);
    const uint32_t whi_shift = (lane < 11) ? load_u32_a4(blk + 66 + 4 * lane) : 0u;
    const Iq3sHeader h{
        iquant_detail::half_float(d16),
        sycl::select_from_group(sg, whi_shift, 0),
        sycl::select_from_group(sg, whi_shift, 1),
        sycl::select_from_group(sg, whi_shift, 10)};
    return {h, qs_word, whi_shift};
}

template <typename Fn>
inline void unroll_p4(Fn&& fn) {
    fn(std::integral_constant<int, 0>{});
    fn(std::integral_constant<int, 1>{});
    fn(std::integral_constant<int, 2>{});
    fn(std::integral_constant<int, 3>{});
}

template <int CNT>
inline void load_iq3s_activations(const float* const* xp, int b, int p, int lane, bool aligned16, sycl::float4* x) {
    // ib * 32 + l * 8 + second * 4 == p * 64 + lane * 4.
    const int kb = b * 256 + p * 64 + lane * 4;
    #pragma unroll
    for (int c = 0; c < CNT; ++c) {
        const float* v = xp[c] + kb;
        if (aligned16) {
            std::memcpy(&x[c], __builtin_assume_aligned(v, 16), sizeof(sycl::float4));
        } else {
            x[c] = sycl::float4(v[0], v[1], v[2], v[3]);
        }
    }
}

template <int CNT>
inline void iq3s_mac_row(const uint8_t* blk, const Iq3sHeader& h, const uint32_t* grid,
                         int p, int lane, const sycl::float4* x, float* acc) {
    const int r8 = lane & 7, second = r8 & 1, ib = 2 * p + (lane >> 3);
    const uint32_t qh_ib = ((ib < 4 ? h.qh_lo : h.qh_hi) >> (8 * (ib & 3))) & 255u;
    const uint32_t idx = blk[2 + 16 * p + lane] | ((qh_ib << (8 - r8)) & 256u);
    const uint32_t packed = grid[idx];
    const uint32_t signs = blk[74 + 8 * p + (lane >> 1)];
    const uint32_t sc_byte = (h.sc32 >> (8 * (ib >> 1))) & 255u;
    const uint32_t sn = (ib & 1) ? (sc_byte >> 4) : (sc_byte & 15u);
    const float db = h.d * static_cast<float>(1 + 2 * sn);
    float w[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int v = static_cast<int>((packed >> (8 * j)) & 255u);
        w[j] = static_cast<float>((signs & (1u << (second * 4 + j))) ? -v : v);
    }
    // Match the raw-grid oracle: scale only after the four ordered FMAs.
    #pragma unroll
    for (int c = 0; c < CNT; ++c) {
        float dot = ::b70::mac(0.0f, w[0], x[c].x());
        dot = ::b70::mac(dot, w[1], x[c].y());
        dot = ::b70::mac(dot, w[2], x[c].z());
        dot = ::b70::mac(dot, w[3], x[c].w());
        acc[c] = ::b70::mac(acc[c], db, dot);
    }
}

template <int CNT, int P, typename GridPtrT>
inline void iq3s_mac_row_sg16(
    const sycl::sub_group& sg, const Iq3sBlockSg16& blk, const GridPtrT* grid,
    int lane, const sycl::float4* x, float* acc
) {
    static_assert(P >= 0 && P < 4);
    const int r8 = lane & 7;
    const int ib = 2 * P + (lane >> 3);
    // Compile-time constant lane indices keep select_from_group free of indirect a0 addressing.
    const uint32_t q0 = sycl::select_from_group(sg, blk.qs_word, 4 * P + 0);
    const uint32_t q1 = sycl::select_from_group(sg, blk.qs_word, 4 * P + 1);
    const uint32_t q2 = sycl::select_from_group(sg, blk.qs_word, 4 * P + 2);
    const uint32_t q3 = sycl::select_from_group(sg, blk.qs_word, 4 * P + 3);
    const uint32_t qw = (lane & 8) ? ((lane & 4) ? q3 : q2) : ((lane & 4) ? q1 : q0);
    const uint32_t qs_byte = (qw >> (8 * (lane & 3))) & 255u;
    const uint32_t qh_ib = ((ib < 4 ? blk.h.qh_lo : blk.h.qh_hi) >> (8 * (ib & 3))) & 255u;
    const uint32_t idx = qs_byte | ((qh_ib << (8 - r8)) & 256u);
    const uint32_t packed = grid[idx];
    const uint32_t s_lo = sycl::select_from_group(sg, blk.whi_shift, 2 + 2 * P);
    const uint32_t s_hi = sycl::select_from_group(sg, blk.whi_shift, 3 + 2 * P);
    const uint32_t signs_w = (lane < 8) ? s_lo : s_hi;
    const uint32_t sign_nib = signs_w >> (4 * r8);
    const uint32_t sc_byte = (blk.h.sc32 >> (8 * (ib >> 1))) & 255u;
    const uint32_t sn = (ib & 1) ? (sc_byte >> 4) : (sc_byte & 15u);
    const float db = blk.h.d * static_cast<float>(1 + 2 * sn);
    float w[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int v = static_cast<int>((packed >> (8 * j)) & 255u);
        w[j] = static_cast<float>((sign_nib & (1u << j)) ? -v : v);
    }
    #pragma unroll
    for (int c = 0; c < CNT; ++c) {
        float dot = ::b70::mac(0.0f, w[0], x[c].x());
        dot = ::b70::mac(dot, w[1], x[c].y());
        dot = ::b70::mac(dot, w[2], x[c].z());
        dot = ::b70::mac(dot, w[3], x[c].w());
        acc[c] = ::b70::mac(acc[c], db, dot);
    }
}

template <uint32_t WType, bool USE_GEGLU, bool ALIGNED_V2 = true, bool SG16_COALESCED = false, bool USE_SLM_GRID = true>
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
            if constexpr (SG16_COALESCED) {
                for (int b = 0; b < K / 256; ++b) {
                    const size_t off = static_cast<size_t>(b) * 110u;
                    Iq3sBlockSg16 gb[R], ub[R];
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        gb[r] = load_iq3s_block_sg16_a2(sg, lane, gp[r] + off);
                        ub[r] = load_iq3s_block_sg16_a2(sg, lane, up[r] + off);
                    }
                    unroll_p4([&](auto p_tag) {
                        constexpr int P = decltype(p_tag)::value;
                        sycl::float4 x[CNT];
                        load_iq3s_activations<CNT>(xp, b, P, lane, x_aligned16, x);
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            iq3s_mac_row_sg16<CNT, P>(sg, gb[r], gridt, lane, x, ag[r]);
                            iq3s_mac_row_sg16<CNT, P>(sg, ub[r], gridt, lane, x, au[r]);
                        }
                    });
                }
            } else {
                constexpr int kGuUnroll = ALIGNED_V2 ? 2 : 1;
                #pragma unroll kGuUnroll
                for (int b = 0; b < K / 256; ++b) {
                    const size_t off = static_cast<size_t>(b) * 110u;
                    Iq3sHeader gh[R], uh[R];
                    #pragma unroll
                    for (int r = 0; r < R; ++r) {
                        gh[r] = load_iq3s_header<ALIGNED_V2>(gp[r] + off);
                        uh[r] = load_iq3s_header<ALIGNED_V2>(up[r] + off);
                    }
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        sycl::float4 x[CNT];
                        load_iq3s_activations<CNT>(xp, b, p, lane, x_aligned16, x);
                        #pragma unroll
                        for (int r = 0; r < R; ++r) {
                            iq3s_mac_row<CNT>(gp[r] + off, gh[r], gridt, p, lane, x, ag[r]);
                            iq3s_mac_row<CNT>(up[r] + off, uh[r], gridt, p, lane, x, au[r]);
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
                if constexpr (USE_SLM_GRID) {
                    auto* sm = *sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t[512]>(it.get_group());
                    for (int i = static_cast<int>(it.get_local_linear_id()); i < 512; i += WG_SG * SG) {
                        sm[i] = lut->iq3s[i];
                    }
                    sycl::group_barrier(it.get_group());
                    return static_cast<const uint32_t*>(sm);
                } else {
                    return lut->iq3s;
                }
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

template <uint32_t WType, bool ALIGNED_V2 = true, bool SG16_COALESCED = false, bool USE_SLM_GRID = true>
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
            const int nb = FF / 256;
            if constexpr (SG16_COALESCED) {
                for (int b = 0; b < nb; ++b) {
                    const size_t off = static_cast<size_t>(b) * 110u;
                    Iq3sBlockSg16 wb[R];
                    #pragma unroll
                    for (int r = 0; r < R; ++r) wb[r] = load_iq3s_block_sg16_a2(sg, lane, wp[r] + off);
                    unroll_p4([&](auto p_tag) {
                        constexpr int P = decltype(p_tag)::value;
                        sycl::float4 x[CNT];
                        load_iq3s_activations<CNT>(xp, b, P, lane, act_aligned16, x);
                        #pragma unroll
                        for (int r = 0; r < R; ++r) iq3s_mac_row_sg16<CNT, P>(sg, wb[r], gridt, lane, x, acc[r]);
                    });
                }
            } else if constexpr (ALIGNED_V2) {
                for (int b = 0; b < nb; ++b) {
                    const size_t off = static_cast<size_t>(b) * 110u;
                    Iq3sHeader h[R];
                    #pragma unroll
                    for (int r = 0; r < R; ++r) h[r] = load_iq3s_header_a2(wp[r] + off);
                    #pragma unroll
                    for (int p = 0; p < 4; ++p) {
                        sycl::float4 x[CNT];
                        load_iq3s_activations<CNT>(xp, b, p, lane, act_aligned16, x);
                        #pragma unroll
                        for (int r = 0; r < R; ++r) iq3s_mac_row<CNT>(wp[r] + off, h[r], gridt, p, lane, x, acc[r]);
                    }
                }
            } else {
                const int r8 = lane & 7, half = lane >> 3, l = r8 >> 1, second = r8 & 1;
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
                if constexpr (USE_SLM_GRID) {
                    auto* sm = *sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t[512]>(it.get_group());
                    for (int i = static_cast<int>(it.get_local_linear_id()); i < 512; i += WG_SG * SG) {
                        sm[i] = lut->iq3s[i];
                    }
                    sycl::group_barrier(it.get_group());
                    return static_cast<const uint32_t*>(sm);
                } else {
                    return lut->iq3s;
                }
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

// One work-group owns eight output rows across all tokens. Keep route dots in SLM
// so the ordered top-k fold needs neither a global slot buffer nor a second launch.
template <uint32_t WType, bool ALIGNED_V2 = true, bool SG16_COALESCED = false, bool USE_SLM_GRID = true>
struct IqMoeGroupedVerifyDownKernel {
    static_assert(verify_down_type_supported(WType));
    static constexpr int KRows = 8;
    static constexpr int RP = 4;
    using Grid = iquant_detail::IqGrid<WType>;
    static constexpr int N = WType == GGML_IQ3_S ? 512 : Grid::N;
    static constexpr bool kUseSlmGrid = (WType != GGML_IQ3_S) || USE_SLM_GRID;
    struct SlmWithGrid {
        typename Grid::T grid[N];
        int32_t n_u, u_exp[64], u_cnt[64], u_slot[256], ids[64];
        float wts[64], dots[64][KRows + 1];  // stride 9 spreads slot writes over banks
    };
    struct SlmNoGrid {
        int32_t n_u, u_exp[64], u_cnt[64], u_slot[256], ids[64];
        float wts[64], dots[64][KRows + 1];  // stride 9 spreads slot writes over banks
    };
    using Slm = std::conditional_t<kUseSlmGrid, SlmWithGrid, SlmNoGrid>;

    const uint8_t* W;
    const float* act_in;
    const int32_t* exp_ids;
    const float* exp_wts;
    float* out;
    const int32_t* d_n_unique;
    const int32_t* d_u_exp;
    const int32_t* d_u_cnt;
    const int32_t* d_u_slot;
    const iquant_detail::DeviceLut* lut;
    size_t rb, exp_bytes;
    int M, top_k, E, FF, exp_lo, exp_hi;
    bool add_to_out, act_aligned16;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG>};
    }

    template <int CNT, typename GridPtrT>
    inline void eval_cnt(const sycl::sub_group& sg, int lane, int u, int r0, Slm& sm, const GridPtrT* gridt) const {
        const int total_pairs = M * top_k;
        const uint8_t* we = W + static_cast<size_t>(sm.u_exp[u]) * exp_bytes;
        int sp[CNT];
        const float* xp[CNT];
        #pragma unroll
        for (int c = 0; c < CNT; ++c) {
            sp[c] = sm.u_slot[u * 4 + c];
            const int slot = sycl::clamp(sp[c], 0, total_pairs - 1);
            xp[c] = act_in + static_cast<size_t>(slot) * FF;
        }

        // Keep just RP * CNT (at most 16) accumulators live through the FF loop.
        #pragma nounroll
        for (int rp0 = 0; rp0 < KRows; rp0 += RP) {
            const uint8_t* wp[RP];
            float acc[RP][CNT]{};
            #pragma unroll
            for (int r = 0; r < RP; ++r) {
                wp[r] = we + static_cast<size_t>(sycl::min(r0 + rp0 + r, E - 1)) * rb;
            }
            for (int b = 0; b < FF / 256; ++b) {
                const size_t off = static_cast<size_t>(b) * iquant_detail::block_bytes(WType);
                if constexpr (WType == GGML_IQ3_S) {
                    if constexpr (SG16_COALESCED) {
                        Iq3sBlockSg16 wb[RP];
                        #pragma unroll
                        for (int r = 0; r < RP; ++r) wb[r] = load_iq3s_block_sg16_a2(sg, lane, wp[r] + off);
                        unroll_p4([&](auto p_tag) {
                            constexpr int P = decltype(p_tag)::value;
                            sycl::float4 x[CNT];
                            load_iq3s_activations<CNT>(xp, b, P, lane, act_aligned16, x);
                            #pragma unroll
                            for (int r = 0; r < RP; ++r)
                                iq3s_mac_row_sg16<CNT, P>(sg, wb[r], gridt, lane, x, acc[r]);
                        });
                    } else {
                        Iq3sHeader h[RP];
                        #pragma unroll
                        for (int r = 0; r < RP; ++r) h[r] = load_iq3s_header<ALIGNED_V2>(wp[r] + off);
                        #pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            sycl::float4 x[CNT];
                            load_iq3s_activations<CNT>(xp, b, p, lane, act_aligned16, x);
                            #pragma unroll
                            for (int r = 0; r < RP; ++r)
                                iq3s_mac_row<CNT>(wp[r] + off, h[r], gridt, p, lane, x, acc[r]);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < RP; ++r) {
                        auto visit = [&](int k, float w) {
                            #pragma unroll
                            for (int c = 0; c < CNT; ++c)
                                acc[r][c] = ::b70::mac(acc[r][c], w, xp[c][k]);
                        };
                        iquant_detail::visit_block_g<WType, (WType != GGML_IQ2_S)>(
                            wp[r] + off, lut, gridt, b * 256, lane, visit);
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < RP; ++r) {
                #pragma unroll
                for (int c = 0; c < CNT; ++c) {
                    const float dot = sycl::reduce_over_group(sg, acc[r][c], sycl::plus<float>());
                    if (lane == 0 && sp[c] >= 0 && sp[c] < total_pairs)
                        sm.dots[sp[c]][rp0 + r] = dot;
                }
            }
        }
    }

    void operator()(sycl::nd_item<1> it) const {
        auto& sm = *sycl::ext::oneapi::group_local_memory_for_overwrite<Slm>(it.get_group());
        const int lid = static_cast<int>(it.get_local_linear_id());
        const int total_pairs = M * top_k;
        const auto* gridt = [&]() {
            if constexpr (WType == GGML_IQ3_S) {
                if constexpr (USE_SLM_GRID) {
                    for (int i = lid; i < N; i += WG_SG * SG) sm.grid[i] = lut->iq3s[i];
                    return static_cast<const uint32_t*>(sm.grid);
                } else {
                    return lut->iq3s;
                }
            } else {
                const auto* g = Grid::global(lut);
                for (int i = lid; i < N; i += WG_SG * SG) sm.grid[i] = g[i];
                return static_cast<const typename Grid::T*>(sm.grid);
            }
        }();
        const int n_u = sycl::clamp(d_n_unique[0], 0, total_pairs);
        if (lid == 0) sm.n_u = n_u;
        if (lid < n_u) {
            sm.u_exp[lid] = d_u_exp[lid];
            const int cnt = d_u_cnt[lid];
            sm.u_cnt[lid] = cnt;
            // Dedup writes only the occupied slots of each four-hit group.
            #pragma unroll
            for (int c = 0; c < 4; ++c)
                if (c < cnt) sm.u_slot[lid * 4 + c] = d_u_slot[lid * 4 + c];
        }
        if (lid < total_pairs) {
            sm.ids[lid] = exp_ids[lid];
            sm.wts[lid] = exp_wts[lid];
            #pragma unroll
            for (int r = 0; r < KRows; ++r) sm.dots[lid][r] = 0.0f;
        }
        sycl::group_barrier(it.get_group());

        const auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int r0 = static_cast<int>(it.get_group(0)) * KRows;
        for (int u = sg_id; u < sm.n_u; u += WG_SG) {
            const int cnt = sm.u_cnt[u];
            if (cnt <= 0)      continue;
            if (cnt == 1)      eval_cnt<1>(sg, lane, u, r0, sm, gridt);
            else if (cnt == 2) eval_cnt<2>(sg, lane, u, r0, sm, gridt);
            else if (cnt == 3) eval_cnt<3>(sg, lane, u, r0, sm, gridt);
            else               eval_cnt<4>(sg, lane, u, r0, sm, gridt);
        }
        sycl::group_barrier(it.get_group());

        if (sg_id < M && lane < KRows && r0 + lane < E) {
            float sum = 0.0f;
            for (int ki = 0; ki < top_k; ++ki) {
                const int mk = sg_id * top_k + ki;
                if (sm.ids[mk] < exp_lo || sm.ids[mk] >= exp_hi) continue;
                sum = ::b70::mac(sum, sm.wts[mk], sm.dots[mk][lane]);
            }
            float& dst = out[static_cast<size_t>(sg_id) * E + r0 + lane];
            if (add_to_out) dst += sum;
            else dst = sum;
        }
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
    bool zero_oob_slots = false,
    iquant_detail::iq3s_gu_stats* out_stats = nullptr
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
    pp.M = M;
    pp.top_k = top_k;
    pp.exp_lo = exp_lo;
    pp.exp_hi = exp_hi;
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

    const bool use_v2 = fast_v2_enabled();
    const bool use_sg = (w_gu_type == GGML_IQ3_S) && (M <= 8 ? sg_verify_enabled() : sg_smallm_gu_enabled());
    auto launch_gu = [&](auto tag, auto geglu_tag, auto v2_tag, auto sg_tag, auto slm_tag) {
        constexpr uint32_t T = decltype(tag)::value;
        constexpr bool GEGLU = decltype(geglu_tag)::value;
        constexpr bool V2 = decltype(v2_tag)::value;
        constexpr bool SG16 = decltype(sg_tag)::value;
        constexpr bool SLM = decltype(slm_tag)::value;
        constexpr size_t WG_ROWS = static_cast<size_t>(WG_SG * gu_rows_per_sg<T>());
        const size_t gn = (static_cast<size_t>(FF_exp) + WG_ROWS - 1u) / WG_ROWS;
        const sycl::nd_range<2> rng(sycl::range<2>(static_cast<size_t>(pp.max_u), gn * WG_SG * SG),
                                    sycl::range<2>(1, WG_SG * SG));
        prof_emit(q.parallel_for(
            rng,
            IqMoeGroupedSmallMGateUpKernel<T, GEGLU, V2, SG16, SLM>{
                W_gate, W_up, X, d_n_unique, d_u_exp, d_u_cnt, d_u_tok, d_u_slot,
                act_out, lut, rb, ebg, ebu, FF_exp, K, x_aligned16}));
    };
    auto run_gu = [&](auto tag) {
        constexpr uint32_t T = decltype(tag)::value;
        if constexpr (T == GGML_IQ3_S) {
            if (use_sg) {
                if (use_geglu) launch_gu(tag, std::true_type{}, std::true_type{}, std::true_type{}, std::true_type{});
                else           launch_gu(tag, std::false_type{}, std::true_type{}, std::true_type{}, std::true_type{});
                return;
            }
        }
        if (use_geglu) {
            if (use_v2) launch_gu(tag, std::true_type{}, std::true_type{}, std::false_type{}, std::true_type{});
            else        launch_gu(tag, std::true_type{}, std::false_type{}, std::false_type{}, std::true_type{});
        } else {
            if (use_v2) launch_gu(tag, std::false_type{}, std::true_type{}, std::false_type{}, std::true_type{});
            else        launch_gu(tag, std::false_type{}, std::false_type{}, std::false_type{}, std::true_type{});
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
    if (w_gu_type == GGML_IQ3_S && out_stats)
        out_stats->grouped_small_m_calls.fetch_add(1, std::memory_order_relaxed);
    return pp;
}

inline void launch_verify_down_and_reduce(
    sycl::queue& q, uint32_t w_down_type,
    const uint8_t* W_down, const float* act_in,
    const int32_t* exp_ids, const float* exp_wts, float* out,
    int M, int top_k, int E, int FF_exp,
    bool add_to_out, int exp_lo, int exp_hi,
    const PreparedPlan& pp
) {
    const auto& plan = pp.plan;
    if (!can_launch_verify_down(q, w_down_type, W_down, act_in, exp_ids, exp_wts, out,
                                M, top_k, E, FF_exp, exp_lo, exp_hi) ||
        pp.M != M || pp.top_k != top_k || pp.exp_lo != exp_lo || pp.exp_hi != exp_hi ||
        pp.total_pairs != M * top_k || !pp.lut || !plan.d_num_tiles ||
        !plan.d_tile_exp || !plan.d_tile_start || !plan.d_sorted_tok) {
        throw std::invalid_argument("iquant_moe_small_m: invalid arguments to launch_verify_down_and_reduce");
    }
    const size_t rb = iquant_detail::row_bytes(w_down_type, FF_exp);
    const bool act_aligned16 = (reinterpret_cast<uintptr_t>(act_in) & 15u) == 0u;
    const bool use_v2 = fast_v2_enabled();
    const bool use_sg = (w_down_type == GGML_IQ3_S) && sg_verify_enabled();
    auto launch_vdn = [&](auto tag, auto v2_tag, auto sg_tag, auto slm_tag) {
        using Kernel = IqMoeGroupedVerifyDownKernel<
            decltype(tag)::value, decltype(v2_tag)::value, decltype(sg_tag)::value, decltype(slm_tag)::value>;
        const size_t gn = (static_cast<size_t>(E) + Kernel::KRows - 1) / Kernel::KRows;
        prof_emit(q.parallel_for(
            sycl::nd_range<1>(gn * WG_SG * SG, WG_SG * SG),
            Kernel{W_down, act_in, exp_ids, exp_wts, out,
                   plan.d_num_tiles, plan.d_tile_exp, plan.d_tile_start, plan.d_sorted_tok,
                   pp.lut, rb, rb * static_cast<size_t>(E), M, top_k, E, FF_exp, exp_lo, exp_hi,
                   add_to_out, act_aligned16}));
    };
    auto run = [&](auto tag) {
        constexpr uint32_t T = decltype(tag)::value;
        if constexpr (T == GGML_IQ3_S) {
            if (use_sg) {
                launch_vdn(tag, std::true_type{}, std::true_type{}, std::true_type{});
                return;
            }
        }
        if (use_v2) launch_vdn(tag, std::true_type{}, std::false_type{}, std::true_type{});
        else        launch_vdn(tag, std::false_type{}, std::false_type{}, std::true_type{});
    };
    switch (w_down_type) {
        case GGML_IQ3_S:   run(std::integral_constant<uint32_t, GGML_IQ3_S>{});   break;
        case GGML_IQ3_XXS: run(std::integral_constant<uint32_t, GGML_IQ3_XXS>{}); break;
        case GGML_IQ2_S:   run(std::integral_constant<uint32_t, GGML_IQ2_S>{});   break;
        case GGML_IQ2_XS:  run(std::integral_constant<uint32_t, GGML_IQ2_XS>{});  break;
        case GGML_IQ2_XXS: run(std::integral_constant<uint32_t, GGML_IQ2_XXS>{}); break;
        default: throw std::invalid_argument("iquant_moe_small_m: unsupported verify down type");
    }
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
        (w_down_type == GGML_IQ3_S && !ptr_aligned2(W_down)) ||
        !ptr_aligned4(act_in) || !ptr_aligned4(exp_ids) || !ptr_aligned4(exp_wts) || !ptr_aligned4(out) ||
        M < 2 || top_k <= 0 || top_k > iquant_detail::DownIq3sKernel::kMaxTopK || E <= 0 || FF_exp <= 0 ||
        (FF_exp % 256) != 0 || exp_lo < 0 || exp_hi <= exp_lo ||
        (static_cast<int64_t>(exp_hi) - static_cast<int64_t>(exp_lo)) > B70_MOE_MAX_EXP ||
        static_cast<int64_t>(M) * static_cast<int64_t>(E) > std::numeric_limits<int>::max() ||
        pp.M != M || pp.top_k != top_k || pp.exp_lo != exp_lo || pp.exp_hi != exp_hi ||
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
    const bool use_v2 = fast_v2_enabled();
    const bool use_sg = (w_down_type == GGML_IQ3_S) && (M > 8 ? sg_smallm_enabled() : sg_verify_enabled());

    auto launch_dn = [&](auto tag, auto v2_tag, auto sg_tag, auto slm_tag) {
        constexpr uint32_t T = decltype(tag)::value;
        constexpr bool V2 = decltype(v2_tag)::value;
        constexpr bool SG16 = decltype(sg_tag)::value;
        constexpr bool SLM = decltype(slm_tag)::value;
        constexpr size_t WG_ROWS = static_cast<size_t>(WG_SG * dn_rows_per_sg<T>());
        const size_t gn = (static_cast<size_t>(E) + WG_ROWS - 1u) / WG_ROWS;
        const sycl::nd_range<2> rng(sycl::range<2>(static_cast<size_t>(pp.max_u), gn * WG_SG * SG),
                                    sycl::range<2>(1, WG_SG * SG));
        prof_emit(q.parallel_for(
            rng,
            IqMoeGroupedSmallMDownKernel<T, V2, SG16, SLM>{
                W_down, act_in, d_n_unique, d_u_exp, d_u_cnt, d_u_slot,
                pp.d_down_slot, pp.lut, rb, exp_bytes, E, FF_exp, act_aligned16}));
    };
    auto run_dn = [&](auto tag) {
        constexpr uint32_t T = decltype(tag)::value;
        if constexpr (T == GGML_IQ3_S) {
            if (use_sg) {
                launch_dn(tag, std::true_type{}, std::true_type{}, std::false_type{});
                return;
            }
        }
        if (use_v2) launch_dn(tag, std::true_type{}, std::false_type{}, std::true_type{});
        else        launch_dn(tag, std::false_type{}, std::false_type{}, std::true_type{});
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
    bool add_to_out, int exp_lo, int exp_hi,
    iquant_detail::iq3s_gu_stats* out_stats = nullptr
) {
    if (!can_launch_ffn(q, w_gu_type, w_down_type, W_gate, W_up, W_down, X, exp_ids, exp_wts,
                        act_scratch, out, M, top_k, FF_exp, E, K, exp_lo, exp_hi)) {
        throw std::invalid_argument("iquant_moe_small_m: invalid arguments to launch_ffn");
    }
    if (can_launch_verify_down(q, w_down_type, W_down, act_scratch, exp_ids, exp_wts, out,
                               M, top_k, E, FF_exp, exp_lo, exp_hi)) {
        const PreparedPlan pp = prepare_and_launch_gate_up(
            q, w_gu_type, use_geglu, W_gate, W_up, X, exp_ids, act_scratch,
            M, top_k, FF_exp, K, exp_lo, exp_hi, 0, /*zero_oob_slots=*/false, out_stats);
        launch_verify_down_and_reduce(
            q, w_down_type, W_down, act_scratch, exp_ids, exp_wts, out,
            M, top_k, E, FF_exp, add_to_out, exp_lo, exp_hi, pp);
        return;
    }
    const PreparedPlan pp = prepare_and_launch_gate_up(
        q, w_gu_type, use_geglu, W_gate, W_up, X, exp_ids, act_scratch,
        M, top_k, FF_exp, K, exp_lo, exp_hi, E, /*zero_oob_slots=*/false, out_stats);
    launch_down_and_reduce(
        q, w_down_type, W_down, act_scratch, exp_ids, exp_wts, out,
        M, top_k, E, FF_exp, add_to_out, exp_lo, exp_hi, pp);
}

} // namespace b70::iquant_moe_small_m
