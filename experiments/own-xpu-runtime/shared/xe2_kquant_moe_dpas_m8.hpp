#pragma once
// Qwen4 balanced/speed grouped MoE. Gate/up and down use Carbon Pro's Wave-15I
// FP16 DPAS kernels (source SHA256 9c788da7c900eacfa28ff9d8d99ca731abd6f75dd923901f396ed18cc2321fda).
// Each 16-row tile occupies exactly the same storage as the original GGUF blocks.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>

namespace b70::kquant_moe_dpas {

namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

using hf = sycl::half;

inline constexpr uint32_t GGML_Q4_K = 12u;
inline constexpr uint32_t GGML_Q5_K = 13u;
inline constexpr uint32_t GGML_Q6_K = 14u;

inline constexpr size_t xmx_tile_bytes(uint32_t wtype) {
    if (wtype == GGML_Q4_K) return 2304u;
    if (wtype == GGML_Q5_K) return 2816u;
    if (wtype == GGML_Q6_K) return 3360u;
    return 0u;
}

inline constexpr size_t ggml_kquant_block_bytes(uint32_t wtype) {
    if (wtype == GGML_Q4_K) return 144u;
    if (wtype == GGML_Q5_K) return 176u;
    if (wtype == GGML_Q6_K) return 210u;
    return 0u;
}

// Every field except Q6_K's final FP16 scale is interleaved in 32-bit
// words across 16 rows. Index in halfwords so even a 210-byte Q6_K block
// starting at 2 mod 4 can be copied without type punning or rounding.
template <uint32_t WType>
constexpr size_t raw_halfword_for_xmx(size_t packed, size_t nb) {
    constexpr size_t block = ggml_kquant_block_bytes(WType) / sizeof(uint16_t);
    constexpr size_t tile = 16 * block;
    const size_t b = packed / tile;
    const size_t t = packed % tile;
    size_t row = (t / 2) % 16;
    size_t field = (t / 32) * 2 + t % 2;
    if constexpr (WType == GGML_Q6_K) {
        if (t >= tile - 16) {
            row = t - (tile - 16);
            field = block - 1;
        }
    }
    return (row * nb + b) * block + field;
}

// A band of 16 rows is contiguous in both layouts, even with multiple K
// blocks per row. One workgroup owns the whole band for the entire permutation.
// The in-place barrier requires only on-chip storage (<= 26,880 B at K=2048).
template <uint32_t WType, bool Inverse>
struct ConvertBand {
    uint16_t* weights;
    size_t nb, band;
    sycl::local_accessor<uint16_t, 1> tmp;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        uint16_t* data = weights + it.get_group_linear_id() * band;
        const size_t tid = it.get_local_linear_id();
        const size_t wg = it.get_local_range(0);
        for (size_t i = tid; i < band; i += wg) {
            const size_t dst = Inverse ? raw_halfword_for_xmx<WType>(i, nb) : i;
            tmp[dst] = data[i];
        }
        it.barrier(sycl::access::fence_space::global_and_local);
        for (size_t i = tid; i < band; i += wg) {
            const size_t src = Inverse ? i : raw_halfword_for_xmx<WType>(i, nb);
            data[i] = tmp[src];
        }
    }
};

template <bool Inverse>
inline bool convert_kquant_gpu_inplace(sycl::queue& q, uint32_t type, uint8_t* weights,
                                       int n_experts, int N, int K) {
    if (!q.is_in_order() || !weights || reinterpret_cast<uintptr_t>(weights) % 2 ||
        !ggml_kquant_block_bytes(type) || n_experts <= 0 || N <= 0 || N % 16 ||
        K <= 0 || K > 2048 || K % 256) return false;
    const size_t nb = static_cast<size_t>(K) / 256;
    const size_t band = nb * xmx_tile_bytes(type) / sizeof(uint16_t);
    const size_t groups = static_cast<size_t>(n_experts) * (N / 16);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint16_t, 1> tmp(band, h);
        auto launch = [&]<uint32_t WT>() {
            constexpr size_t wg = 128;
            h.parallel_for(sycl::nd_range<1>(groups * wg, wg),
                           ConvertBand<WT, Inverse>{reinterpret_cast<uint16_t*>(weights), nb, band, tmp});
        };
        if (type == GGML_Q4_K) launch.template operator()<GGML_Q4_K>();
        else if (type == GGML_Q5_K) launch.template operator()<GGML_Q5_K>();
        else launch.template operator()<GGML_Q6_K>();
    });
    q.wait_and_throw();
    return true;
}

inline bool repack_kquant_to_xmx_gpu_inplace(sycl::queue& q, uint32_t type, uint8_t* weights,
                                              int n_experts, int N, int K) {
    return convert_kquant_gpu_inplace<false>(q, type, weights, n_experts, N, K);
}

inline bool unrepack_kquant_from_xmx_gpu_inplace(sycl::queue& q, uint32_t type, uint8_t* weights,
                                                  int n_experts, int N, int K) {
    return convert_kquant_gpu_inplace<true>(q, type, weights, n_experts, N, K);
}

// -----------------------------------------------------------------------------
// Workspace descriptor for M <= 8 Grouped-MoE (<= ~1.5 MiB transient scratch)
// -----------------------------------------------------------------------------
struct MoeDpasScratchM8 {
    int32_t* d_n_unique = nullptr;  // [1]
    int32_t* d_u_exp    = nullptr;  // [64] local expert index 0..ne-1
    int32_t* d_u_cnt    = nullptr;  // [64] tokens routed to unique expert u (1..8)
    int32_t* d_u_tok    = nullptr;  // [64 * 8] token indices m (0..M-1)
    int32_t* d_u_slot   = nullptr;  // [64 * 8] pair slot indices m*top_k + k
    hf*      d_px       = nullptr;  // [(K/16) * 8 * 16] transposed FP16 activations
    float*   d_sx_t     = nullptr;  // [(K/32) * 8] block32 sums
    hf*      d_act_hf   = nullptr;  // [64 * FF_exp] FP16 SwiGLU intermediate
    float*   d_down_slot = nullptr; // [64 * E] per-slot Down output before weighted reduce
};

// -----------------------------------------------------------------------------
// 1. Single-Launch Fused Parallel Dedup + Transposed PackX (~3.9 us)
//    Requires M <= 8, top_k <= 8 (total_pairs <= 64), (exp_hi - exp_lo) <= 512, K % 32 == 0.
// -----------------------------------------------------------------------------
struct FusedDedupPackX {
    static constexpr int WG = 128;
    const int32_t* exp_ids;
    const float* X;
    int M, top_k, K, exp_lo, exp_hi;
    MoeDpasScratchM8 ws;
    sycl::local_accessor<uint32_t, 1> mlo, mhi;
    sycl::local_accessor<int32_t, 1> sg_uniq_sum;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        const int nb32 = K / 32;
        const int total_pairs = M * top_k;
        const int ne = exp_hi - exp_lo;
        const int wg  = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_id(0));
        if (wg < nb32) {
            const int b32 = wg;
            const int k0 = b32 * 32;
            const int m = tid >> 4;
            const int j = tid & 15;
            auto sg = it.get_sub_group();
            float v0 = 0.0f, v1 = 0.0f;
            if (m < M) {
                const float* xm = X + static_cast<size_t>(m) * K + k0;
                v0 = xm[j];
                v1 = xm[j + 16];
            }
            const hf h0 = static_cast<hf>(sycl::clamp(v0, -65504.0f, 65504.0f));
            const hf h1 = static_cast<hf>(sycl::clamp(v1, -65504.0f, 65504.0f));
            ws.d_px[(static_cast<size_t>(b32 * 2 + 0) * 8 + m) * 16 + j] = h0;
            ws.d_px[(static_cast<size_t>(b32 * 2 + 1) * 8 + m) * 16 + j] = h1;
            const float s16 = sycl::reduce_over_group(sg, static_cast<float>(h0) + static_cast<float>(h1), sycl::plus<float>());
            if (j == 0) ws.d_sx_t[static_cast<size_t>(b32) * 8 + m] = s16;
            return;
        }

        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane  = static_cast<int>(sg.get_local_linear_id());
        for (int e = tid; e < ne; e += WG) { mlo[e] = 0u; mhi[e] = 0u; }
        if (tid < 16) sg_uniq_sum[tid] = 0;
        it.barrier(sycl::access::fence_space::local_space);

        if (tid < total_pairs) {
            const int eid = exp_ids[tid];
            if (eid >= exp_lo && eid < exp_hi) {
                const int le = eid - exp_lo;
                if (tid < 32) {
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                     sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space> ref(mlo[le]);
                    ref.fetch_or(1u << tid);
                } else {
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                     sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space> ref(mhi[le]);
                    ref.fetch_or(1u << (tid - 32));
                }
            }
        }
        it.barrier(sycl::access::fence_space::local_space);

        int u_carry = 0;
        for (int base = 0; base < ne; base += WG) {
            const int e = base + tid;
            const uint32_t lo = (e < ne) ? mlo[e] : 0u;
            const uint32_t hi = (e < ne) ? mhi[e] : 0u;
            // A router normally picks each expert once per token. Split repeated
            // IDs into groups of eight too, so no metadata row can overflow.
            const int groups = (sycl::popcount(lo) + sycl::popcount(hi) + 7) / 8;
            const int u_ex = sycl::exclusive_scan_over_group(sg, groups, sycl::plus<int32_t>());
            if (lane == 15) sg_uniq_sum[sg_id] = u_ex + groups;
            it.barrier(sycl::access::fence_space::local_space);
            if (sg_id == 0) {
                const int v = (lane < 8) ? sg_uniq_sum[lane] : 0;
                const int pfx = sycl::exclusive_scan_over_group(sg, v, sycl::plus<int32_t>());
                if (lane < 8) sg_uniq_sum[lane] = pfx;
                if (lane == 7) sg_uniq_sum[8] = pfx + v;
            }
            it.barrier(sycl::access::fence_space::local_space);
            if (e < ne && groups) {
                const int u = u_carry + sg_uniq_sum[sg_id] + u_ex;
                int c = 0;
                uint32_t t0 = lo;
                while (t0) {
                    const int j = sycl::ctz(t0);
                    t0 &= (t0 - 1u);
                    ws.d_u_tok[u * 8 + c]  = j / top_k;
                    ws.d_u_slot[u * 8 + c] = j;
                    ++c;
                }
                uint32_t t1 = hi;
                while (t1) {
                    const int j = 32 + sycl::ctz(t1);
                    t1 &= (t1 - 1u);
                    ws.d_u_tok[u * 8 + c]  = j / top_k;
                    ws.d_u_slot[u * 8 + c] = j;
                    ++c;
                }
                for (int g = 0; g < groups; ++g) {
                    ws.d_u_exp[u + g] = e;
                    ws.d_u_cnt[u + g] = sycl::min(8, c - g * 8);
                }
            }
            u_carry += sg_uniq_sum[8];
            it.barrier(sycl::access::fence_space::local_space);
        }
        if (tid == 0) ws.d_n_unique[0] = u_carry;
    }
};

inline sycl::event launch_fused_dedup_packx_m8(
    sycl::queue& q, const int32_t* exp_ids, const float* X,
    int M, int top_k, int K, int exp_lo, int exp_hi, const MoeDpasScratchM8& ws
) {
    constexpr int wg = FusedDedupPackX::WG;
    return q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(K / 32 + 1) * wg, wg),
                       FusedDedupPackX{exp_ids, X, M, top_k, K, exp_lo, exp_hi, ws,
                                       {512, h}, {512, h}, {16, h}});
    });
}

// -----------------------------------------------------------------------------
// ESIMD Helpers
// -----------------------------------------------------------------------------
template <typename T, int N>
ESIMD_INLINE es::simd<T, N> load_stream_cached(const T* p) SYCL_ESIMD_FUNCTION {
    if constexpr (N <= 64) {
        return es::block_load<T, N>(p, es::properties{
            es::cache_hint_L1<es::cache_hint::streaming>,
            es::cache_hint_L2<es::cache_hint::cached>
        });
    } else {
        es::simd<T, N> res;
        res.template select<64, 1>(0)  = es::block_load<T, 64>(p, es::properties{
            es::cache_hint_L1<es::cache_hint::streaming>,
            es::cache_hint_L2<es::cache_hint::cached>
        });
        res.template select<64, 1>(64) = es::block_load<T, 64>(p + 64, es::properties{
            es::cache_hint_L1<es::cache_hint::streaming>,
            es::cache_hint_L2<es::cache_hint::cached>
        });
        return res;
    }
}

template <bool IS_Q5>
ESIMD_INLINE void unpack_k45_vnni_16(
    es::simd<uint32_t, 16> w0, es::simd<uint32_t, 16> w1,
    es::simd<uint32_t, 16> w2, es::simd<uint32_t, 16> w3,
    es::simd<uint32_t, 16> qh0, es::simd<uint32_t, 16> qh1,
    es::simd<uint32_t, 16> qh2, es::simd<uint32_t, 16> qh3,
    int nib_shift, int qh_bit, es::simd<hf, 256>& b
) SYCL_ESIMD_FUNCTION {
    const es::simd<hf, 32> neg1024(hf(-1024.0f));
    auto emit_word = [&](int p_base, es::simd<uint32_t, 16> qw, es::simd<uint32_t, 16> hw) SYCL_ESIMD_FUNCTION {
        es::simd<uint32_t, 16> q = (qw >> static_cast<uint32_t>(nib_shift)) & 0x0F0F0F0Fu;
        if constexpr (IS_Q5) {
            q |= ((hw >> static_cast<uint32_t>(qh_bit)) & 0x01010101u) << 4u;
        }
        es::simd<uint32_t, 16> p0 = ((q & 0x00FFu) | ((q & 0xFF00u) << 8u)) | 0x64006400u;
        es::simd<uint32_t, 16> p1 = (((q & 0x00FF0000u) >> 16u) | ((q & 0xFF000000u) >> 8u)) | 0x64006400u;
        b.template select<32, 1>((p_base + 0) * 32) = p0.template bit_cast_view<hf>() + neg1024;
        b.template select<32, 1>((p_base + 1) * 32) = p1.template bit_cast_view<hf>() + neg1024;
    };
    emit_word(0, w0, qh0);
    emit_word(2, w1, qh1);
    emit_word(4, w2, qh2);
    emit_word(6, w3, qh3);
}

ESIMD_INLINE void decode_k45_scales_16(
    es::simd<uint32_t, 64> hdr, int grp,
    es::simd<float, 16>& d1, es::simd<float, 16>& dm1,
    es::simd<float, 16>& d2, es::simd<float, 16>& dm2
) SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, 16> h0 = hdr.template select<16, 1>(0);
    const es::simd<uint32_t, 16> s0 = hdr.template select<16, 1>(16);
    const es::simd<uint32_t, 16> s1 = hdr.template select<16, 1>(32);
    const es::simd<uint32_t, 16> s2 = hdr.template select<16, 1>(48);
    es::simd<uint16_t, 16> d_u  = h0 & 0xFFFFu;
    es::simd<uint16_t, 16> dm_u = h0 >> 16u;
    const es::simd<float, 16> d    = es::simd<float, 16>(d_u.template bit_cast_view<hf>());
    const es::simd<float, 16> dmin = es::simd<float, 16>(dm_u.template bit_cast_view<hf>());
    es::simd<uint32_t, 16> sc0, mn0, sc1, mn1;
    if (grp < 2) {
        const uint32_t sh = static_cast<uint32_t>(grp * 16);
        sc0 = (s0 >> sh) & 63u; mn0 = (s1 >> sh) & 63u;
        sc1 = (s0 >> (sh + 8u)) & 63u; mn1 = (s1 >> (sh + 8u)) & 63u;
    } else {
        const uint32_t sh = static_cast<uint32_t>((grp - 2) * 16);
        const es::simd<uint32_t, 16> b0 = (s2 >> sh) & 0xFFu;
        const es::simd<uint32_t, 16> b1 = (s2 >> (sh + 8u)) & 0xFFu;
        sc0 = (b0 & 0x0Fu) | (((s0 >> sh) & 0xC0u) >> 2u);
        mn0 = (b0 >> 4u)   | (((s1 >> sh) & 0xC0u) >> 2u);
        sc1 = (b1 & 0x0Fu) | (((s0 >> (sh + 8u)) & 0xC0u) >> 2u);
        mn1 = (b1 >> 4u)   | (((s1 >> (sh + 8u)) & 0xC0u) >> 2u);
    }
    d1 = d * es::simd<float, 16>(sc0); dm1 = dmin * es::simd<float, 16>(mn0);
    d2 = d * es::simd<float, 16>(sc1); dm2 = dmin * es::simd<float, 16>(mn1);
}

ESIMD_INLINE void scale_bias_acc_8(
    es::simd<float, 128>& acc, es::simd<float, 128> sub_acc,
    const es::simd<float, 16>& d_s, const es::simd<float, 16>& dm_s,
    const es::simd<float, 8>& sx
) SYCL_ESIMD_FUNCTION {
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const float sx_m = sx[m];
        const es::simd<float, 16> a_m = acc.template select<16, 1>(m * 16);
        const es::simd<float, 16> s_m = sub_acc.template select<16, 1>(m * 16);
        acc.template select<16, 1>(m * 16) = esx::fma(d_s, s_m, esx::fma(-dm_s, es::simd<float, 16>(sx_m), a_m));
    }
}

ESIMD_INLINE void unpack_q6k_vnni_16(
    es::simd<uint32_t, 16> ql0, es::simd<uint32_t, 16> ql1,
    es::simd<uint32_t, 16> ql2, es::simd<uint32_t, 16> ql3,
    es::simd<uint32_t, 16> qh0, es::simd<uint32_t, 16> qh1,
    es::simd<uint32_t, 16> qh2, es::simd<uint32_t, 16> qh3,
    int ql_shift, int qh_shift, es::simd<hf, 256>& b
) SYCL_ESIMD_FUNCTION {
    const es::simd<hf, 32> neg1056(hf(-1056.0f));
    auto emit_word = [&](int p_base, es::simd<uint32_t, 16> qlw, es::simd<uint32_t, 16> qhw) SYCL_ESIMD_FUNCTION {
        const es::simd<uint32_t, 16> q =
            ((qlw >> static_cast<uint32_t>(ql_shift)) & 0x0F0F0F0Fu) |
            (((qhw >> static_cast<uint32_t>(qh_shift)) & 0x03030303u) << 4u);
        es::simd<uint32_t, 16> p0 = ((q & 0x00FFu) | ((q & 0xFF00u) << 8u)) | 0x64006400u;
        es::simd<uint32_t, 16> p1 = (((q & 0x00FF0000u) >> 16u) | ((q & 0xFF000000u) >> 8u)) | 0x64006400u;
        b.template select<32, 1>((p_base + 0) * 32) = p0.template bit_cast_view<hf>() + neg1056;
        b.template select<32, 1>((p_base + 1) * 32) = p1.template bit_cast_view<hf>() + neg1056;
    };
    emit_word(0, ql0, qh0);
    emit_word(2, ql1, qh1);
    emit_word(4, ql2, qh2);
    emit_word(6, ql3, qh3);
}

// -----------------------------------------------------------------------------
// 2. Gate + Up + SwiGLU for Q4_K_XMX / Q5_K_XMX (M = 1..8)
//    N-first grid: (FF / 16, max_u * WG_TH) x (1, WG_TH), default WG_TH = 2.
//    0 B register spill at grf_size<128>, hits 508-516 GB/s on Card 5.
// -----------------------------------------------------------------------------
template <uint32_t WType, int WG_TH = 2>
struct EsimdMoeGateUpK45DpasKernel {
    static_assert(WType == GGML_Q4_K || WType == GGML_Q5_K);
    static_assert(WG_TH >= 1 && WG_TH <= 8);
    static constexpr bool IS_Q5 = (WType == GGML_Q5_K);
    static constexpr size_t TILE_DW = IS_Q5 ? 704u : 576u;
    static constexpr size_t QS_OFF_DW = IS_Q5 ? 192u : 64u;

    const uint32_t* W_gate;
    const uint32_t* W_up;       // nullable -> fused Gate+Up in W_gate
    const hf* P_x;              // [K/16, 8, 16]
    const float* SX_T;          // [K/32, 8]
    const int32_t* d_n_unique;
    const int32_t* d_u_exp;
    const int32_t* d_u_cnt;
    const int32_t* d_u_tok;
    const int32_t* d_u_slot;
    hf* act_hf;                 // [64 * FF] FP16 output
    size_t exp_dw_g, exp_dw_u;
    int FF, K;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int wg_n = static_cast<int>(it.get_group(0));
        const int u    = static_cast<int>(it.get_group(1));
        if (u >= d_n_unique[0]) return;

        if constexpr (WG_TH > 1) es::slm_init<static_cast<uint32_t>(WG_TH) * 1024u>();

        const int tid  = static_cast<int>(it.get_local_id(1));
        const int le   = d_u_exp[u];
        const int n0   = wg_n * 16;

        const int nb = K / 256;
        const uint32_t* wg_tile_base = W_gate + static_cast<size_t>(le) * exp_dw_g + static_cast<size_t>(wg_n) * nb * TILE_DW;
        const uint32_t* wu_tile_base = W_up
            ? (W_up   + static_cast<size_t>(le) * exp_dw_u + static_cast<size_t>(wg_n) * nb * TILE_DW)
            : (W_gate + static_cast<size_t>(le) * exp_dw_g + static_cast<size_t>(FF / 16 + wg_n) * nb * TILE_DW);

        es::simd<float, 128> acc_g = 0.0f;
        es::simd<float, 128> acc_u = 0.0f;

        for (int b = tid; b < nb; b += WG_TH) {
            const uint32_t* tg = wg_tile_base + static_cast<size_t>(b) * TILE_DW;
            const uint32_t* tu = wu_tile_base + static_cast<size_t>(b) * TILE_DW;
            const es::simd<uint32_t, 64> hg = load_stream_cached<uint32_t, 64>(tg);
            const es::simd<uint32_t, 64> hu = load_stream_cached<uint32_t, 64>(tu);

            es::simd<uint32_t, 128> qhg = 0u, qhu = 0u;
            if constexpr (IS_Q5) {
                qhg = load_stream_cached<uint32_t, 128>(tg + 64u);
                qhu = load_stream_cached<uint32_t, 128>(tu + 64u);
            }

            #pragma nounroll
            for (int grp = 0; grp < 4; ++grp) {
                es::simd<uint32_t, 128> qwg = load_stream_cached<uint32_t, 128>(tg + QS_OFF_DW + grp * 128u);
                es::simd<uint32_t, 128> qwu = load_stream_cached<uint32_t, 128>(tu + QS_OFF_DW + grp * 128u);

                es::simd<float, 16> dg1, dmg1, dg2, dmg2, du1, dmu1, du2, dmu2;
                decode_k45_scales_16(hg, grp, dg1, dmg1, dg2, dmg2);
                decode_k45_scales_16(hu, grp, du1, dmu1, du2, dmu2);

                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int sb = grp * 2 + sub;
                    const int blk32 = b * 8 + sb;
                    const es::simd<hf, 128> a0 = es::block_load<hf, 128>(P_x + static_cast<size_t>(blk32 * 2 + 0) * 128u);
                    const es::simd<hf, 128> a1 = es::block_load<hf, 128>(P_x + static_cast<size_t>(blk32 * 2 + 1) * 128u);
                    const es::simd<float, 8> sx = es::block_load<float, 8>(SX_T + static_cast<size_t>(blk32) * 8u);

                    const int nsh = sub * 4;
                    es::simd<hf, 256> bw;
                    es::simd<float, 128> sub_acc;

                    unpack_k45_vnni_16<IS_Q5>(
                        qwg.template select<16, 1>(0),  qwg.template select<16, 1>(16),
                        qwg.template select<16, 1>(32), qwg.template select<16, 1>(48),
                        qhg.template select<16, 1>(0),  qhg.template select<16, 1>(16),
                        qhg.template select<16, 1>(32), qhg.template select<16, 1>(48),
                        nsh, sb, bw);
                    sub_acc = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a0);
                    unpack_k45_vnni_16<IS_Q5>(
                        qwg.template select<16, 1>(64), qwg.template select<16, 1>(80),
                        qwg.template select<16, 1>(96), qwg.template select<16, 1>(112),
                        qhg.template select<16, 1>(64), qhg.template select<16, 1>(80),
                        qhg.template select<16, 1>(96), qhg.template select<16, 1>(112),
                        nsh, sb, bw);
                    sub_acc = xmx::dpas<8, 8, float>(sub_acc, bw, a1);
                    scale_bias_acc_8(acc_g, sub_acc, (sub == 0) ? dg1 : dg2, (sub == 0) ? dmg1 : dmg2, sx);

                    unpack_k45_vnni_16<IS_Q5>(
                        qwu.template select<16, 1>(0),  qwu.template select<16, 1>(16),
                        qwu.template select<16, 1>(32), qwu.template select<16, 1>(48),
                        qhu.template select<16, 1>(0),  qhu.template select<16, 1>(16),
                        qhu.template select<16, 1>(32), qhu.template select<16, 1>(48),
                        nsh, sb, bw);
                    sub_acc = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a0);
                    unpack_k45_vnni_16<IS_Q5>(
                        qwu.template select<16, 1>(64), qwu.template select<16, 1>(80),
                        qwu.template select<16, 1>(96), qwu.template select<16, 1>(112),
                        qhu.template select<16, 1>(64), qhu.template select<16, 1>(80),
                        qhu.template select<16, 1>(96), qhu.template select<16, 1>(112),
                        nsh, sb, bw);
                    sub_acc = xmx::dpas<8, 8, float>(sub_acc, bw, a1);
                    scale_bias_acc_8(acc_u, sub_acc, (sub == 0) ? du1 : du2, (sub == 0) ? dmu1 : dmu2, sx);
                }
            }
        }

        const int cnt = d_u_cnt[u];
        if constexpr (WG_TH == 1) {
            for (int c = 0; c < cnt; ++c) {
                const int m    = d_u_tok[u * 8 + c];
                const int slot = d_u_slot[u * 8 + c];
                const es::simd<float, 16> sg = acc_g.template select<16, 1>(m * 16);
                const es::simd<float, 16> su = acc_u.template select<16, 1>(m * 16);
                const es::simd<float, 16> sw = (sg / (1.0f + es::exp(-sg))) * su;
                const size_t out_off = static_cast<size_t>(slot) * FF + static_cast<size_t>(n0);
                es::block_store<hf, 16>(act_hf + out_off, es::simd<hf, 16>(es::min(es::max(sw, -65504.0f), 65504.0f)));
            }
        } else {
            constexpr uint32_t SLM_HALF = static_cast<uint32_t>(WG_TH) * 512u;
            const uint32_t base = static_cast<uint32_t>(tid) * 512u;
            es::slm_block_store<float, 64>(base + 0u,              acc_g.template select<64, 1>(0));
            es::slm_block_store<float, 64>(base + 256u,            acc_g.template select<64, 1>(64));
            es::slm_block_store<float, 64>(SLM_HALF + base + 0u,   acc_u.template select<64, 1>(0));
            es::slm_block_store<float, 64>(SLM_HALF + base + 256u, acc_u.template select<64, 1>(64));
            es::barrier();

            for (int c = tid; c < cnt; c += WG_TH) {
                const int m    = d_u_tok[u * 8 + c];
                const int slot = d_u_slot[u * 8 + c];
                es::simd<float, 16> sg = es::slm_block_load<float, 16>(static_cast<uint32_t>(m * 64));
                es::simd<float, 16> su = es::slm_block_load<float, 16>(SLM_HALF + static_cast<uint32_t>(m * 64));
                #pragma unroll
                for (int t = 1; t < WG_TH; ++t) {
                    const uint32_t ro = static_cast<uint32_t>(t * 512 + m * 64);
                    sg += es::slm_block_load<float, 16>(ro);
                    su += es::slm_block_load<float, 16>(SLM_HALF + ro);
                }
                const es::simd<float, 16> sw = (sg / (1.0f + es::exp(-sg))) * su;
                const size_t out_off = static_cast<size_t>(slot) * FF + static_cast<size_t>(n0);
                es::block_store<hf, 16>(act_hf + out_off, es::simd<hf, 16>(es::min(es::max(sw, -65504.0f), 65504.0f)));
            }
        }
    }
};

// -----------------------------------------------------------------------------
// 4. Down Projection for Q4_K_XMX / Q5_K_XMX (U-first grid, 0 B spill)
//    Activation sums are computed directly from the registers loaded for DPAS.
// -----------------------------------------------------------------------------
template <uint32_t WType, int N_TILES = 1, int WG_TH = 1>
struct EsimdMoeDownK45DpasKernel {
    static_assert(WType == GGML_Q4_K || WType == GGML_Q5_K);
    static_assert(N_TILES == 1 || N_TILES == 2);
    static_assert(WG_TH == 1 || WG_TH == 2);
    static constexpr bool IS_Q5 = (WType == GGML_Q5_K);
    static constexpr size_t TILE_DW = IS_Q5 ? 704u : 576u;
    static constexpr size_t QS_OFF_DW = IS_Q5 ? 192u : 64u;

    const uint32_t* W_down;
    const hf* act_hf;
    const int32_t* d_n_unique;
    const int32_t* d_u_exp;
    const int32_t* d_u_cnt;
    const int32_t* d_u_slot;
    float* down_slot;
    size_t exp_dw;
    int E, FF;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int u = static_cast<int>(it.get_group(0));
        if (u >= d_n_unique[0]) return;
        if constexpr (WG_TH > 1) es::slm_init<static_cast<uint32_t>(WG_TH * N_TILES * 512)>();

        const int wg_n = static_cast<int>(it.get_group(1));
        const int tid  = static_cast<int>(it.get_local_id(1));
        const int le   = d_u_exp[u];
        const int cnt  = d_u_cnt[u];

        int slots[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) slots[c] = (c < cnt) ? d_u_slot[u * 8 + c] : 0;

        const int nb = FF / 256;
        const uint32_t* w_exp = W_down + static_cast<size_t>(le) * exp_dw;

        es::simd<float, 128> acc[N_TILES];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[nt] = 0.0f;

        #pragma nounroll
        for (int b = tid; b < nb; b += WG_TH) {
            es::simd<uint32_t, 64> hw[N_TILES];
            es::simd<uint32_t, 128> qhw[N_TILES];
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const uint32_t* tile = w_exp + static_cast<size_t>((wg_n * N_TILES + nt) * nb + b) * TILE_DW;
                hw[nt] = es::block_load<uint32_t, 64>(tile);
                if constexpr (IS_Q5) qhw[nt] = es::block_load<uint32_t, 128>(tile + 64u);
                else qhw[nt] = 0u;
            }

            #pragma nounroll
            for (int grp = 0; grp < 4; ++grp) {
                es::simd<uint32_t, 128> qw[N_TILES];
                es::simd<float, 16> d1[N_TILES], dm1[N_TILES], d2[N_TILES], dm2[N_TILES];
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const uint32_t* tile = w_exp + static_cast<size_t>((wg_n * N_TILES + nt) * nb + b) * TILE_DW;
                    qw[nt] = es::block_load<uint32_t, 128>(tile + QS_OFF_DW + grp * 128u);
                    decode_k45_scales_16(hw[nt], grp, d1[nt], dm1[nt], d2[nt], dm2[nt]);
                }

                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int sb = grp * 2 + sub;
                    const int k0 = b * 256 + sb * 32;
                    es::simd<hf, 128> a0 = hf(0.0f), a1 = hf(0.0f);
                    es::simd<float, 8> sx = 0.0f;
                    for (int c = 0; c < cnt; ++c) {
                        es::simd<hf, 32> xc = es::block_load<hf, 32>(act_hf + static_cast<size_t>(slots[c]) * FF + k0);
                        a0.template select<16, 1>(c * 16) = xc.template select<16, 1>(0);
                        a1.template select<16, 1>(c * 16) = xc.template select<16, 1>(16);
                        sx[c] = es::reduce<float>(es::simd<float, 32>(xc), std::plus<>{});
                    }

                    const int nsh = sub * 4;
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        es::simd<hf, 256> bw;
                        unpack_k45_vnni_16<IS_Q5>(
                            qw[nt].template select<16, 1>(0),  qw[nt].template select<16, 1>(16),
                            qw[nt].template select<16, 1>(32), qw[nt].template select<16, 1>(48),
                            qhw[nt].template select<16, 1>(0),  qhw[nt].template select<16, 1>(16),
                            qhw[nt].template select<16, 1>(32), qhw[nt].template select<16, 1>(48),
                            nsh, sb, bw);
                        es::simd<float, 128> sub_acc = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a0);
                        unpack_k45_vnni_16<IS_Q5>(
                            qw[nt].template select<16, 1>(64), qw[nt].template select<16, 1>(80),
                            qw[nt].template select<16, 1>(96), qw[nt].template select<16, 1>(112),
                            qhw[nt].template select<16, 1>(64), qhw[nt].template select<16, 1>(80),
                            qhw[nt].template select<16, 1>(96), qhw[nt].template select<16, 1>(112),
                            nsh, sb, bw);
                        sub_acc = xmx::dpas<8, 8, float>(sub_acc, bw, a1);
                        scale_bias_acc_8(acc[nt], sub_acc, (sub == 0) ? d1[nt] : d2[nt], (sub == 0) ? dm1[nt] : dm2[nt], sx);
                    }
                }
            }
        }

        if constexpr (WG_TH == 1) {
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int n0 = (wg_n * N_TILES + nt) * 16;
                for (int c = 0; c < cnt; ++c) {
                    es::block_store<float, 16>(
                        down_slot + static_cast<size_t>(slots[c]) * E + n0,
                        acc[nt].template select<16, 1>(c * 16));
                }
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const uint32_t rbase = static_cast<uint32_t>((nt * WG_TH + tid) * 512);
                es::slm_block_store<float, 64>(rbase + 0u,   acc[nt].template select<64, 1>(0));
                es::slm_block_store<float, 64>(rbase + 256u, acc[nt].template select<64, 1>(64));
            }
            es::barrier();
            const int total_tasks = cnt * N_TILES;
            for (int task = tid; task < total_tasks; task += WG_TH) {
                const int c = task / N_TILES, nt = task % N_TILES;
                const int n0 = (wg_n * N_TILES + nt) * 16;
                es::simd<float, 16> sum = es::slm_block_load<float, 16>(
                    static_cast<uint32_t>((nt * WG_TH) * 512 + c * 64));
                #pragma unroll
                for (int t = 1; t < WG_TH; ++t) {
                    sum += es::slm_block_load<float, 16>(
                        static_cast<uint32_t>((nt * WG_TH + t) * 512 + c * 64));
                }
                es::block_store<float, 16>(down_slot + static_cast<size_t>(slots[c]) * E + n0, sum);
            }
        }
    }
};

// -----------------------------------------------------------------------------
// 5. Down Projection for Q6_K_XMX (3360 B/tile, U-first grid, 0 B spill!)
//    WG_TH=1, N_TILES=1 hits 515.5 GB/s with ZERO SLM, ZERO barrier!
// -----------------------------------------------------------------------------
template <int N_TILES = 1, int WG_TH = 1>
struct EsimdMoeDownQ6KDpasKernel {
    static_assert(N_TILES == 1 || N_TILES == 2);
    static_assert(WG_TH == 1 || WG_TH == 2);
    static constexpr size_t TILE_BYTES = 3360u;

    const uint8_t* W_down;
    const hf* act_hf;
    const int32_t* d_n_unique;
    const int32_t* d_u_exp;
    const int32_t* d_u_cnt;
    const int32_t* d_u_slot;
    float* down_slot;
    size_t exp_bytes;
    int E, FF;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int u = static_cast<int>(it.get_group(0));
        if (u >= d_n_unique[0]) return;
        if constexpr (WG_TH > 1) es::slm_init<static_cast<uint32_t>(WG_TH * N_TILES * 512)>();

        const int wg_n = static_cast<int>(it.get_group(1));
        const int tid  = static_cast<int>(it.get_local_id(1));
        const int le   = d_u_exp[u];
        const int cnt  = d_u_cnt[u];

        int slots[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) slots[c] = (c < cnt) ? d_u_slot[u * 8 + c] : 0;

        const int nb = FF / 256;
        const uint8_t* w_exp = W_down + static_cast<size_t>(le) * exp_bytes;

        es::simd<float, 128> acc[N_TILES];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[nt] = 0.0f;

        #pragma nounroll
        for (int b = tid; b < nb; b += WG_TH) {
            #pragma nounroll
            for (int h = 0; h < 2; ++h) {
                const int k_h = b * 256 + h * 128;
                es::simd<hf, 128> a0 = hf(0.0f), a1 = hf(0.0f), a2 = hf(0.0f), a3 = hf(0.0f);
                es::simd<hf, 128> a4 = hf(0.0f), a5 = hf(0.0f), a6 = hf(0.0f), a7 = hf(0.0f);
                for (int c = 0; c < cnt; ++c) {
                    const hf* ap = act_hf + static_cast<size_t>(slots[c]) * FF + k_h;
                    es::simd<hf, 64> lo64 = es::block_load<hf, 64>(ap);
                    es::simd<hf, 64> hi64 = es::block_load<hf, 64>(ap + 64);
                    a0.template select<16, 1>(c * 16) = lo64.template select<16, 1>(0);
                    a1.template select<16, 1>(c * 16) = lo64.template select<16, 1>(16);
                    a2.template select<16, 1>(c * 16) = lo64.template select<16, 1>(32);
                    a3.template select<16, 1>(c * 16) = lo64.template select<16, 1>(48);
                    a4.template select<16, 1>(c * 16) = hi64.template select<16, 1>(0);
                    a5.template select<16, 1>(c * 16) = hi64.template select<16, 1>(16);
                    a6.template select<16, 1>(c * 16) = hi64.template select<16, 1>(32);
                    a7.template select<16, 1>(c * 16) = hi64.template select<16, 1>(48);
                }

                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const uint8_t* tile = w_exp + static_cast<size_t>((wg_n * N_TILES + nt) * nb + b) * TILE_BYTES;
                    const uint32_t* ql_p = reinterpret_cast<const uint32_t*>(tile);
                    const uint32_t* qh_p = reinterpret_cast<const uint32_t*>(tile + 2048u);
                    const uint32_t* sc_p = reinterpret_cast<const uint32_t*>(tile + 3072u);
                    const uint16_t* d_p  = reinterpret_cast<const uint16_t*>(tile + 3328u);

                    es::simd<uint32_t, 128> ql_l0 = load_stream_cached<uint32_t, 128>(ql_p + h * 256 + 0);
                    es::simd<uint32_t, 128> ql_l1 = load_stream_cached<uint32_t, 128>(ql_p + h * 256 + 128);
                    es::simd<uint32_t, 128> qh_w  = load_stream_cached<uint32_t, 128>(qh_p + h * 128);
                    es::simd<uint32_t, 32> scw = load_stream_cached<uint32_t, 32>(sc_p + h * 32);
                    es::simd<uint16_t, 16> du = load_stream_cached<uint16_t, 16>(d_p);
                    const es::simd<float, 16> dv = es::simd<float, 16>(du.template bit_cast_view<hf>());
                    es::simd<int8_t, 128> scb = scw.template bit_cast_view<int8_t>();

                    auto apply_quarter = [&](int sc_off, es::simd<float, 128> qa_dp, es::simd<float, 128> qb_dp) SYCL_ESIMD_FUNCTION {
                        const es::simd<float, 16> s0 = es::simd<float, 16>(scb.template select<16, 4>(sc_off)) * dv;
                        const es::simd<float, 16> s1 = es::simd<float, 16>(scb.template select<16, 4>(sc_off + 1)) * dv;
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) {
                            const es::simd<float, 16> cur = acc[nt].template select<16, 1>(c * 16);
                            const es::simd<float, 16> r0  = qa_dp.template select<16, 1>(c * 16);
                            const es::simd<float, 16> r1  = qb_dp.template select<16, 1>(c * 16);
                            acc[nt].template select<16, 1>(c * 16) = esx::fma(s1, r1, esx::fma(s0, r0, cur));
                        }
                    };

                    es::simd<hf, 256> bw;
                    unpack_q6k_vnni_16(
                        ql_l0.template select<16, 1>(0),  ql_l0.template select<16, 1>(16),
                        ql_l0.template select<16, 1>(32), ql_l0.template select<16, 1>(48),
                        qh_w.template select<16, 1>(0),   qh_w.template select<16, 1>(16),
                        qh_w.template select<16, 1>(32),  qh_w.template select<16, 1>(48), 0, 0, bw);
                    es::simd<float, 128> d0 = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a0);
                    unpack_q6k_vnni_16(
                        ql_l0.template select<16, 1>(64), ql_l0.template select<16, 1>(80),
                        ql_l0.template select<16, 1>(96), ql_l0.template select<16, 1>(112),
                        qh_w.template select<16, 1>(64),  qh_w.template select<16, 1>(80),
                        qh_w.template select<16, 1>(96),  qh_w.template select<16, 1>(112), 0, 0, bw);
                    es::simd<float, 128> d1 = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a1);
                    apply_quarter(0, d0, d1);

                    unpack_q6k_vnni_16(
                        ql_l1.template select<16, 1>(0),  ql_l1.template select<16, 1>(16),
                        ql_l1.template select<16, 1>(32), ql_l1.template select<16, 1>(48),
                        qh_w.template select<16, 1>(0),   qh_w.template select<16, 1>(16),
                        qh_w.template select<16, 1>(32),  qh_w.template select<16, 1>(48), 0, 2, bw);
                    d0 = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a2);
                    unpack_q6k_vnni_16(
                        ql_l1.template select<16, 1>(64), ql_l1.template select<16, 1>(80),
                        ql_l1.template select<16, 1>(96), ql_l1.template select<16, 1>(112),
                        qh_w.template select<16, 1>(64),  qh_w.template select<16, 1>(80),
                        qh_w.template select<16, 1>(96),  qh_w.template select<16, 1>(112), 0, 2, bw);
                    d1 = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a3);
                    apply_quarter(2, d0, d1);

                    unpack_q6k_vnni_16(
                        ql_l0.template select<16, 1>(0),  ql_l0.template select<16, 1>(16),
                        ql_l0.template select<16, 1>(32), ql_l0.template select<16, 1>(48),
                        qh_w.template select<16, 1>(0),   qh_w.template select<16, 1>(16),
                        qh_w.template select<16, 1>(32),  qh_w.template select<16, 1>(48), 4, 4, bw);
                    d0 = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a4);
                    unpack_q6k_vnni_16(
                        ql_l0.template select<16, 1>(64), ql_l0.template select<16, 1>(80),
                        ql_l0.template select<16, 1>(96), ql_l0.template select<16, 1>(112),
                        qh_w.template select<16, 1>(64),  qh_w.template select<16, 1>(80),
                        qh_w.template select<16, 1>(96),  qh_w.template select<16, 1>(112), 4, 4, bw);
                    d1 = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a5);
                    apply_quarter(64, d0, d1);

                    unpack_q6k_vnni_16(
                        ql_l1.template select<16, 1>(0),  ql_l1.template select<16, 1>(16),
                        ql_l1.template select<16, 1>(32), ql_l1.template select<16, 1>(48),
                        qh_w.template select<16, 1>(0),   qh_w.template select<16, 1>(16),
                        qh_w.template select<16, 1>(32),  qh_w.template select<16, 1>(48), 4, 6, bw);
                    d0 = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a6);
                    unpack_q6k_vnni_16(
                        ql_l1.template select<16, 1>(64), ql_l1.template select<16, 1>(80),
                        ql_l1.template select<16, 1>(96), ql_l1.template select<16, 1>(112),
                        qh_w.template select<16, 1>(64),  qh_w.template select<16, 1>(80),
                        qh_w.template select<16, 1>(96),  qh_w.template select<16, 1>(112), 4, 6, bw);
                    d1 = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a7);
                    apply_quarter(66, d0, d1);
                }
            }
        }

        if constexpr (WG_TH == 1) {
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int n0 = (wg_n * N_TILES + nt) * 16;
                for (int c = 0; c < cnt; ++c) {
                    es::block_store<float, 16>(
                        down_slot + static_cast<size_t>(slots[c]) * E + n0,
                        acc[nt].template select<16, 1>(c * 16));
                }
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const uint32_t rbase = static_cast<uint32_t>((nt * WG_TH + tid) * 512);
                es::slm_block_store<float, 64>(rbase + 0u,   acc[nt].template select<64, 1>(0));
                es::slm_block_store<float, 64>(rbase + 256u, acc[nt].template select<64, 1>(64));
            }
            es::barrier();
            const int total_tasks = cnt * N_TILES;
            for (int task = tid; task < total_tasks; task += WG_TH) {
                const int c = task / N_TILES, nt = task % N_TILES;
                const int n0 = (wg_n * N_TILES + nt) * 16;
                es::simd<float, 16> sum = es::slm_block_load<float, 16>(
                    static_cast<uint32_t>((nt * WG_TH) * 512 + c * 64));
                #pragma unroll
                for (int t = 1; t < WG_TH; ++t) {
                    sum += es::slm_block_load<float, 16>(
                        static_cast<uint32_t>((nt * WG_TH + t) * 512 + c * 64));
                }
                es::block_store<float, 16>(down_slot + static_cast<size_t>(slots[c]) * E + n0, sum);
            }
        }
    }
};

// -----------------------------------------------------------------------------
// 6. Vectorized ESIMD Slot-Weighted Reduction into out[M, E]
// -----------------------------------------------------------------------------
struct EsimdMoeSlotReduceKernel {
    const float* down_slot;
    const int32_t* exp_ids;
    const float* exp_wts;
    float* out;
    int M, top_k, E, exp_lo, exp_hi;
    bool add_to_out;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int m  = static_cast<int>(it.get_group(0));
        const int e0 = static_cast<int>(it.get_global_id(1)) * 32;
        if (m >= M || e0 >= E) return;
        const size_t base = static_cast<size_t>(m) * top_k;
        es::simd<float, 32> sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const int eid = exp_ids[base + k];
            if (eid >= exp_lo && eid < exp_hi) {
                const float wt = exp_wts[base + k];
                if (wt == 0.0f) continue;
                const es::simd<float, 32> v = es::block_load<float, 32>(down_slot + (base + k) * E + e0);
                sum = esx::fma(es::simd<float, 32>(wt), v, sum);
            }
        }
        float* op = out + static_cast<size_t>(m) * E + e0;
        if (add_to_out) sum += es::block_load<float, 32>(op);
        es::block_store<float, 32>(op, sum);
    }
};

inline sycl::event launch_moe_slot_reduce(
    sycl::queue& q, const float* down_slot, const int32_t* exp_ids, const float* exp_wts,
    float* out, int M, int top_k, int E, bool add_to_out, int exp_lo, int exp_hi
) {
    return q.parallel_for(
        sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(M), static_cast<size_t>(E / 32)), sycl::range<2>(1, 1)),
        EsimdMoeSlotReduceKernel{down_slot, exp_ids, exp_wts, out, M, top_k, E, exp_lo, exp_hi, add_to_out});
}

// -----------------------------------------------------------------------------
// 7. Unified Guard + Layer Launcher (Gate+Up+SwiGLU + Down + Weighted Reduce)
// -----------------------------------------------------------------------------
inline bool can_launch_kquant_moe_dpas_m8(
    const sycl::queue& q,
    uint32_t gu_wtype, uint32_t dn_wtype,
    int M, int top_k, int E, int FF_exp, int K, int exp_lo, int exp_hi,
    const void* W_gate, const void* W_down, const float* X, const float* out
) {
    const int ne = exp_hi - exp_lo;
    auto al16 = [](const void* p) { return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; };
    return q.is_in_order()
        && M >= 1 && M <= 8
        && top_k >= 1 && top_k <= 8 && (M * top_k) <= 64
        && exp_lo >= 0 && ne > 0 && ne <= 512
        && (FF_exp % 256) == 0 && FF_exp >= 256
        && (K % 256) == 0 && K >= 256
        && (E % 32) == 0 && E >= 32
        && (gu_wtype == GGML_Q4_K || gu_wtype == GGML_Q5_K)
        && (dn_wtype == GGML_Q4_K || dn_wtype == GGML_Q5_K || dn_wtype == GGML_Q6_K)
        && al16(W_gate) && al16(W_down) && al16(X) && al16(out);
}

struct DpasEvents {
    sycl::event pack, gate_up, down, reduce;
};

inline DpasEvents launch_kquant_moe_ffn_dpas_m8(
    sycl::queue& q,
    uint32_t gu_wtype, uint32_t dn_wtype,
    const void* W_gate, const void* W_up, const void* W_down,
    const float* X, const int32_t* exp_ids, const float* exp_wts, float* out,
    const MoeDpasScratchM8& ws,
    int M, int top_k, int E, int FF_exp, int K,
    bool add_to_out = false, int exp_lo = 0, int exp_hi = 256
) {
    const size_t max_u = static_cast<size_t>(M * top_k);
    const size_t eb_gu_dw = static_cast<size_t>(K / 256) * ggml_kquant_block_bytes(gu_wtype) * static_cast<size_t>(FF_exp) / 4u;
    const size_t exp_dw_g = (W_up == nullptr) ? (2u * eb_gu_dw) : eb_gu_dw;
    const size_t eb_dn_b  = static_cast<size_t>(FF_exp / 256) * ggml_kquant_block_bytes(dn_wtype) * static_cast<size_t>(E);

    auto pack = launch_fused_dedup_packx_m8(q, exp_ids, X, M, top_k, K, exp_lo, exp_hi, ws);
    auto gate = [&]<uint32_t WT, int Threads>() {
        return q.parallel_for(
            sycl::nd_range<2>({static_cast<size_t>(FF_exp / 16), max_u * Threads}, {1, Threads}),
            EsimdMoeGateUpK45DpasKernel<WT, Threads>{
                static_cast<const uint32_t*>(W_gate), static_cast<const uint32_t*>(W_up),
                ws.d_px, ws.d_sx_t, ws.d_n_unique, ws.d_u_exp, ws.d_u_cnt, ws.d_u_tok, ws.d_u_slot,
                ws.d_act_hf, exp_dw_g, eb_gu_dw, FF_exp, K});
    };
    auto gate_by_width = [&]<uint32_t WT>() {
        if (FF_exp == 256 || FF_exp == 512) return gate.template operator()<WT, 4>();
        return gate.template operator()<WT, 2>();
    };
    auto gu = gu_wtype == GGML_Q4_K ? gate_by_width.template operator()<GGML_Q4_K>()
                                    : gate_by_width.template operator()<GGML_Q5_K>();

    auto down45 = [&]<uint32_t WT, int Threads>() {
        return q.parallel_for(
            sycl::nd_range<2>({max_u, static_cast<size_t>(E / 16) * Threads}, {1, Threads}),
            EsimdMoeDownK45DpasKernel<WT, 1, Threads>{
                static_cast<const uint32_t*>(W_down), ws.d_act_hf, ws.d_n_unique, ws.d_u_exp,
                ws.d_u_cnt, ws.d_u_slot, ws.d_down_slot, eb_dn_b / 4u, E, FF_exp});
    };
    auto down_by_width = [&]<uint32_t WT>() {
        if (FF_exp == 256) return down45.template operator()<WT, 1>();
        return down45.template operator()<WT, 2>();
    };
    auto down6 = [&]<int Threads>() {
        return q.parallel_for(
            sycl::nd_range<2>({max_u, static_cast<size_t>(E / 16) * Threads}, {1, Threads}),
            EsimdMoeDownQ6KDpasKernel<1, Threads>{
                static_cast<const uint8_t*>(W_down), ws.d_act_hf, ws.d_n_unique, ws.d_u_exp,
                ws.d_u_cnt, ws.d_u_slot, ws.d_down_slot, eb_dn_b, E, FF_exp});
    };
    auto down = [&]() {
        if (dn_wtype == GGML_Q4_K) return down_by_width.template operator()<GGML_Q4_K>();
        if (dn_wtype == GGML_Q5_K) return down_by_width.template operator()<GGML_Q5_K>();
        return FF_exp == 512 ? down6.template operator()<2>() : down6.template operator()<1>();
    }();
    auto reduce = launch_moe_slot_reduce(q, ws.d_down_slot, exp_ids, exp_wts, out,
                                         M, top_k, E, add_to_out, exp_lo, exp_hi);
    return {pack, gu, down, reduce};
}

} // namespace b70::kquant_moe_dpas
