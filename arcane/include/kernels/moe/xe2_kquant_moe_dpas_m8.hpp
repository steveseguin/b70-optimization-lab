#pragma once
// Qwen4 balanced/speed grouped MoE. Gate/up and down use Carbon Pro's Wave-15I
// FP16 DPAS kernels (source SHA256 9c788da7c900eacfa28ff9d8d99ca731abd6f75dd923901f396ed18cc2321fda).
// Wave-16B (Carbon Pro) extends expert widths and reads GGML_Q8_0 down weights in place
// (source SHA256 768a33fb2fa9af5b1e88c21bacd96ebc05b5212d8e974c54c781886631b3a485).
// Each 16-row tile occupies exactly the same storage as the original GGUF blocks.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <stdexcept>

namespace b70::kquant_moe_dpas {

inline bool kquant_env_flag(const char* name, bool def) noexcept {
    const char* v = std::getenv(name);
    if (!v || !*v) return def;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 &&
           std::strcmp(v, "FALSE") != 0 && std::strcmp(v, "off") != 0 &&
           std::strcmp(v, "OFF") != 0;
}

inline bool grouped_down_nt2_enabled() noexcept {
    return kquant_env_flag("B70_KQUANT_GROUPED_DOWN_NT2", true);
}

inline bool k45_down_nt2_enabled() noexcept {
    return kquant_env_flag("B70_KQUANT_K45_DOWN_NT2", true);
}

namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

using hf = sycl::half;

inline constexpr uint32_t GGML_Q8_0 = 8u;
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
        n_experts <= 0 || N <= 0 || N % 16 || K <= 0 || K > 2048) return false;
    // Q8_0 down uses the same raw blocks in both modes.
    if (type == GGML_Q8_0) return K % 64 == 0;
    if (!ggml_kquant_block_bytes(type) || K % 256) return false;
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

// The Qwen35 trunk borrows its QKV scratch, sized for the 512-wide specialization.
template <int MaxFF = 512>
struct KquantMoeStorageT {
    static_assert(MaxFF >= 128 && MaxFF <= 2048 && MaxFF % 128 == 0);
    static constexpr int rows = 8, slots = rows * 8, emb = 2048, max_ff = MaxFF;
    alignas(16) float slot_out[slots * emb];
    alignas(16) hf    px[rows * emb];
    alignas(16) float sx[rows * (emb / 32)];
    alignas(16) hf    act[slots * max_ff];
    int32_t experts[slots], counts[slots], tokens[slots * rows], slot_ids[slots * rows], unique;

    static MoeDpasScratchM8 view(KquantMoeStorageT* s, hf* external_act = nullptr) {
        return MoeDpasScratchM8{
            &s->unique, s->experts, s->counts, s->tokens, s->slot_ids,
            s->px, s->sx, external_act ? external_act : s->act, s->slot_out};
    }
};

using KquantMoeStorage = KquantMoeStorageT<512>;
using KquantMoeStorage2048 = KquantMoeStorageT<2048>;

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

// One subgroup converts one row-major block of 32 input elements. All routed
// experts read the same rounded token and the same Q4_K/Q5_K minimum correction.
struct GroupedPackX {
    const float* x;
    hf* px;
    float* sx;
    size_t blocks;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const size_t block = it.get_group_linear_id() * sg.get_group_linear_range() + sg.get_group_linear_id();
        if (block >= blocks) return;
        const unsigned lane = sg.get_local_linear_id();
        const size_t off = block * 32 + lane;
        const hf h0 = static_cast<hf>(sycl::clamp(x[off], -65504.0f, 65504.0f));
        const hf h1 = static_cast<hf>(sycl::clamp(x[off + 16], -65504.0f, 65504.0f));
        px[off] = h0;
        px[off + 16] = h1;
        const float sum = sycl::reduce_over_group(sg, float(h0) + float(h1), sycl::plus<float>());
        if (lane == 0) sx[block] = sum;
    }
};

inline sycl::event launch_grouped_pack_x(sycl::queue& q, const float* x, int M, int K, hf* px, float* sx) {
    if (!q.is_in_order() || M <= 0 || K <= 0 || K % 32)
        throw std::invalid_argument("grouped K-quant PackX requires an in-order queue and complete 32-element blocks");
    constexpr size_t wg = 128, subgroups = wg / 16;
    const size_t blocks = size_t(M) * (K / 32);
    return q.parallel_for(sycl::nd_range<1>(((blocks + subgroups - 1) / subgroups) * wg, wg),
                          GroupedPackX{x, px, sx, blocks});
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
template <uint32_t WType, int WG_TH = 2, bool Grouped = false>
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
    const int32_t* tile_starts = nullptr;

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
        const int pair_start = Grouped ? tile_starts[u] : u * 8;
        const int cnt = d_u_cnt[u];
        es::simd<uint32_t, 8> token_rows;
        if constexpr (Grouped) {
            // Inactive DPAS lanes read row zero. Only the first cnt lanes are stored.
            const es::simd<uint32_t, 8> offsets(0, sizeof(int32_t));
            token_rows = es::gather<int32_t, 8>(d_u_tok + pair_start, offsets,
                es::simd<int, 8>(0, 1) < cnt, es::simd<int32_t, 8>(0));
        }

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
                    es::simd<hf, 128> a0, a1;
                    es::simd<float, 8> sx;
                    if constexpr (Grouped) {
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) {
                            auto x = es::block_load<hf, 32>(P_x + size_t(token_rows[c]) * K + blk32 * 32);
                            a0.template select<16, 1>(16 * c) = x.template select<16, 1>(0);
                            a1.template select<16, 1>(16 * c) = x.template select<16, 1>(16);
                        }
                        sx = es::gather<float, 8>(SX_T + blk32, token_rows * uint32_t(K / 32 * sizeof(float)));
                    } else {
                        a0 = es::block_load<hf, 128>(P_x + static_cast<size_t>(blk32 * 2 + 0) * 128u);
                        a1 = es::block_load<hf, 128>(P_x + static_cast<size_t>(blk32 * 2 + 1) * 128u);
                        sx = es::block_load<float, 8>(SX_T + static_cast<size_t>(blk32) * 8u);
                    }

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

        if constexpr (WG_TH == 1) {
            for (int c = 0; c < cnt; ++c) {
                const int m    = Grouped ? c : d_u_tok[pair_start + c];
                const int slot = d_u_slot[pair_start + c];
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
                const int m    = Grouped ? c : d_u_tok[pair_start + c];
                const int slot = d_u_slot[pair_start + c];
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
template <uint32_t WType, int N_TILES = 1, int WG_TH = 1, bool Grouped = false>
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
    int E, FF;  // E is the slot output stride (stripe width for grouped prefill).
    const int32_t* tile_starts = nullptr;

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

        const int start = Grouped ? tile_starts[u] : u * 8;
        int slots[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) slots[c] = (c < cnt) ? d_u_slot[start + c] : 0;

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
template <int N_TILES = 1, int WG_TH = 1, bool Grouped = false>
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
    int E, FF;  // E is the slot output stride (stripe width for grouped prefill).
    const int32_t* tile_starts = nullptr;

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

        const int start = Grouped ? tile_starts[u] : u * 8;
        int slots[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) slots[c] = (c < cnt) ? d_u_slot[start + c] : 0;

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
// 5b. Zero-Repack Down Projection for Raw GGML_Q8_0 (34 B/block, K_down % 64 == 0)
//     Reads raw block_q8_0 [d_fp16, qs[32]] directly via LSC vectorized gathers;
//     0 B permanent VRAM overhead, 0 ms repack, arbitrary FF_exp % 64 == 0.
// -----------------------------------------------------------------------------
ESIMD_INLINE void unpack_q8_vnni_16(
    es::simd<uint32_t, 64> w4, es::simd<hf, 256>& bw
) SYCL_ESIMD_FUNCTION {
    const es::simd<hf, 32> neg1152(hf(-1152.0f));
    auto bw_u32 = bw.template bit_cast_view<uint32_t>();
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const es::simd<uint32_t, 16> u = w4.template select<16, 1>(w * 16) ^ 0x80808080u;
        bw_u32.template select<16, 1>(w * 32 + 0)  = ((u & 0x00FFu) | ((u & 0xFF00u) << 8u)) | 0x64006400u;
        bw_u32.template select<16, 1>(w * 32 + 16) = (((u & 0x00FF0000u) >> 16u) | ((u & 0xFF000000u) >> 8u)) | 0x64006400u;
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        bw.template select<32, 1>(i * 32) += neg1152;
    }
}

ESIMD_INLINE void unpack_q8_shifted_vnni_16(
    es::simd<uint32_t, 16> v0, es::simd<uint32_t, 16> v1,
    es::simd<uint32_t, 16> v2, es::simd<uint32_t, 16> v3,
    es::simd<uint32_t, 16> v4, es::simd<hf, 256>& bw
) SYCL_ESIMD_FUNCTION {
    const es::simd<hf, 32> neg1152(hf(-1152.0f));
    auto bw_u32 = bw.template bit_cast_view<uint32_t>();
    auto emit_pair = [&](int kd, es::simd<uint32_t, 16> ahi, es::simd<uint32_t, 16> blo) SYCL_ESIMD_FUNCTION {
        bw_u32.template select<16, 1>(kd * 32 + 0)  = (((ahi & 0x00FF0000u) >> 16u) | ((ahi & 0xFF000000u) >> 8u)) | 0x64006400u;
        bw_u32.template select<16, 1>(kd * 32 + 16) = ((blo & 0x000000FFu) | ((blo & 0x0000FF00u) << 8u)) | 0x64006400u;
    };
    emit_pair(0, v0, v1);
    emit_pair(1, v1, v2);
    emit_pair(2, v2, v3);
    emit_pair(3, v3, v4);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        bw.template select<32, 1>(i * 32) += neg1152;
    }
}

ESIMD_INLINE void scale_acc_8(
    es::simd<float, 128>& acc, es::simd<float, 128> sub_acc,
    const es::simd<float, 16>& d_s
) SYCL_ESIMD_FUNCTION {
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const es::simd<float, 16> a_m = acc.template select<16, 1>(m * 16);
        const es::simd<float, 16> s_m = sub_acc.template select<16, 1>(m * 16);
        acc.template select<16, 1>(m * 16) = esx::fma(d_s, s_m, a_m);
    }
}

template <bool ACT_IS_FP32 = false, int N_TILES = 1, int WG_TH = 1,
          esx::cache_hint L1H = esx::cache_hint::cached>
struct EsimdMoeDownQ80DpasKernel {
    static_assert(N_TILES == 1 || N_TILES == 2);
    static_assert(WG_TH >= 1 && WG_TH <= 4);

    const uint8_t* W_down;
    const void* act_in;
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

        const int nb64 = FF / 64;
        const size_t rb = static_cast<size_t>(FF / 32) * 34u;
        const uint8_t* w_exp = W_down + static_cast<size_t>(le) * exp_bytes;
        const es::simd<uint32_t, 16> row_offs(0u, static_cast<uint32_t>(rb));

        es::simd<float, 128> acc[N_TILES];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[nt] = 0.0f;

        #pragma nounroll
        for (int p = tid; p < nb64; p += WG_TH) {
            const int k_pair = p * 64;
            es::simd<hf, 128> a0 = hf(0.0f), a1 = hf(0.0f), a2 = hf(0.0f), a3 = hf(0.0f);
            for (int c = 0; c < cnt; ++c) {
                es::simd<hf, 64> xc;
                if constexpr (ACT_IS_FP32) {
                    const float* ap = static_cast<const float*>(act_in) + static_cast<size_t>(slots[c]) * FF + k_pair;
                    es::simd<float, 64> xf = es::block_load<float, 64>(ap);
                    xc = es::simd<hf, 64>(es::min(es::max(xf, -65504.0f), 65504.0f));
                } else {
                    const hf* ap = static_cast<const hf*>(act_in) + static_cast<size_t>(slots[c]) * FF + k_pair;
                    xc = es::block_load<hf, 64>(ap);
                }
                a0.template select<16, 1>(c * 16) = xc.template select<16, 1>(0);
                a1.template select<16, 1>(c * 16) = xc.template select<16, 1>(16);
                a2.template select<16, 1>(c * 16) = xc.template select<16, 1>(32);
                a3.template select<16, 1>(c * 16) = xc.template select<16, 1>(48);
            }

            const size_t p_byte = static_cast<size_t>(p) * 68u;
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int n0 = (wg_n * N_TILES + nt) * 16;
                const uint32_t* tile_u32 = reinterpret_cast<const uint32_t*>(
                    w_exp + static_cast<size_t>(n0) * rb + p_byte);

                es::simd<uint32_t, 128> g0 = esx::lsc_gather<uint32_t, 8, esx::lsc_data_size::default_size,
                    L1H, esx::cache_hint::cached>(tile_u32, row_offs);
                es::simd<uint32_t, 16> g1 = esx::lsc_gather<uint32_t, 1, esx::lsc_data_size::default_size,
                    L1H, esx::cache_hint::cached>(tile_u32 + 8, row_offs);
                es::simd<uint32_t, 128> g2 = esx::lsc_gather<uint32_t, 8, esx::lsc_data_size::default_size,
                    L1H, esx::cache_hint::cached>(tile_u32 + 9, row_offs);

                es::simd<uint16_t, 16> d0_u = g0.template select<16, 1>(0) & 0xFFFFu;
                es::simd<uint16_t, 16> d1_u = g1 >> 16u;
                const es::simd<float, 16> d0_f = es::simd<float, 16>(d0_u.template bit_cast_view<hf>());
                const es::simd<float, 16> d1_f = es::simd<float, 16>(d1_u.template bit_cast_view<hf>());

                g0 ^= 0x80808080u;
                g1 ^= 0x80808080u;

                es::simd<hf, 256> bw;
                unpack_q8_shifted_vnni_16(
                    g0.template select<16, 1>(0),  g0.template select<16, 1>(16),
                    g0.template select<16, 1>(32), g0.template select<16, 1>(48),
                    g0.template select<16, 1>(64), bw);
                es::simd<float, 128> sub0 = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a0);
                unpack_q8_shifted_vnni_16(
                    g0.template select<16, 1>(64), g0.template select<16, 1>(80),
                    g0.template select<16, 1>(96), g0.template select<16, 1>(112),
                    g1, bw);
                sub0 = xmx::dpas<8, 8, float>(sub0, bw, a1);
                scale_acc_8(acc[nt], sub0, d0_f);

                unpack_q8_vnni_16(g2.template select<64, 1>(0), bw);
                es::simd<float, 128> sub1 = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a2);
                unpack_q8_vnni_16(g2.template select<64, 1>(64), bw);
                sub1 = xmx::dpas<8, 8, float>(sub1, bw, a3);
                scale_acc_8(acc[nt], sub1, d1_f);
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
        reduce(it, E);
    }

    ESIMD_INLINE void reduce(sycl::nd_item<2> it, int output_stride) const SYCL_ESIMD_FUNCTION {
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
        float* op = out + static_cast<size_t>(m) * output_stride + e0;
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
inline bool can_launch_q80_moe_down_dpas_m8(
    const sycl::queue& q,
    uint32_t dn_wtype,
    int M, int top_k, int E, int FF_exp, int exp_lo, int exp_hi,
    const void* W_down, const void* act_in, const float* out
) {
    const int ne = exp_hi - exp_lo;
    auto al16 = [](const void* p) { return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; };
    return q.is_in_order()
        && dn_wtype == GGML_Q8_0
        && M >= 1 && M <= 8
        && top_k >= 1 && top_k <= 8 && (M * top_k) <= 64
        && exp_lo >= 0 && ne > 0 && ne <= 512
        && (FF_exp % 64) == 0 && FF_exp >= 64 && FF_exp <= 2048
        && (E % 32) == 0 && E >= 32
        && al16(W_down) && al16(act_in) && al16(out);
}

inline bool can_launch_kquant_moe_dpas_m8(
    const sycl::queue& q,
    uint32_t gu_wtype, uint32_t dn_wtype,
    int M, int top_k, int E, int FF_exp, int K, int exp_lo, int exp_hi,
    const void* W_gate, const void* W_down, const float* X, const float* out
) {
    const int ne = exp_hi - exp_lo;
    auto al16 = [](const void* p) { return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; };
    const bool dn_ok = (dn_wtype == GGML_Q8_0)
        ? ((FF_exp % 64) == 0)
        : (((FF_exp % 256) == 0) && (dn_wtype == GGML_Q4_K || dn_wtype == GGML_Q5_K || dn_wtype == GGML_Q6_K));
    return q.is_in_order()
        && M >= 1 && M <= 8
        && top_k >= 1 && top_k <= 8 && (M * top_k) <= 64
        && exp_lo >= 0 && ne > 0 && ne <= 512
        && (FF_exp % 128) == 0 && FF_exp >= 128 && FF_exp <= 2048
        && (K % 256) == 0 && K >= 256
        && (E % 32) == 0 && E >= 32
        && (gu_wtype == GGML_Q4_K || gu_wtype == GGML_Q5_K)
        && dn_ok
        && al16(W_gate) && al16(W_down) && al16(X) && al16(out);
}

struct DpasEvents {
    sycl::event pack, gate_up, down, reduce;
};

template <bool ACT_IS_FP32 = false, int N_TILES = 1, int WG_TH = 1,
          esx::cache_hint L1H = esx::cache_hint::cached>
inline sycl::event launch_q80_moe_down_stage_dpas_m8(
    sycl::queue& q,
    const void* W_down, const void* act_in,
    const MoeDpasScratchM8& ws,
    size_t max_u, int E, int FF_exp
) {
    const size_t eb_dn_b = static_cast<size_t>(FF_exp / 32) * 34u * static_cast<size_t>(E);
    return q.parallel_for(
        sycl::nd_range<2>({max_u, static_cast<size_t>(E / (16 * N_TILES)) * WG_TH}, {1, WG_TH}),
        EsimdMoeDownQ80DpasKernel<ACT_IS_FP32, N_TILES, WG_TH, L1H>{
            static_cast<const uint8_t*>(W_down), act_in,
            ws.d_n_unique, ws.d_u_exp, ws.d_u_cnt, ws.d_u_slot, ws.d_down_slot,
            eb_dn_b, E, FF_exp});
}

template <bool ACT_IS_FP32 = false, int N_TILES = 1, int WG_TH = 1,
          esx::cache_hint L1H = esx::cache_hint::cached>
inline DpasEvents launch_q80_moe_down_dpas_m8(
    sycl::queue& q,
    const void* W_down, const void* act_in,
    const int32_t* exp_ids, const float* exp_wts, float* out,
    const MoeDpasScratchM8& ws,
    int M, int top_k, int E, int FF_exp,
    bool add_to_out = false, int exp_lo = 0, int exp_hi = 256
) {
    auto pack = launch_fused_dedup_packx_m8(q, exp_ids, nullptr, M, top_k, 0, exp_lo, exp_hi, ws);
    auto down = launch_q80_moe_down_stage_dpas_m8<ACT_IS_FP32, N_TILES, WG_TH, L1H>(
        q, W_down, act_in, ws, static_cast<size_t>(M) * top_k, E, FF_exp);
    auto reduce = launch_moe_slot_reduce(q, ws.d_down_slot, exp_ids, exp_wts, out,
                                         M, top_k, E, add_to_out, exp_lo, exp_hi);
    return {pack, sycl::event{}, down, reduce};
}

// The weight base is advanced by complete 16-row bands. Each local expert
// still occupies a full E rows, while the slot buffer only holds this stripe.
inline sycl::event launch_grouped_down_stripe(
    sycl::queue& q, uint32_t type, const void* weights, const MoeDpasScratchM8& ws,
    const int32_t* tile_starts, size_t max_tiles, int E, int FF, int first_col, int width
) {
    if (!q.is_in_order() || width <= 0 || width % 32 || first_col < 0 ||
        first_col % 32 || first_col > E - width || !ggml_kquant_block_bytes(type))
        throw std::invalid_argument("Invalid grouped K-quant down stripe");
    const size_t row_bytes = static_cast<size_t>(FF / 256) * ggml_kquant_block_bytes(type);
    const size_t exp_bytes = row_bytes * E;
    const auto* stripe = static_cast<const uint8_t*>(weights) + first_col * row_bytes;
    const bool nt2_grouped = grouped_down_nt2_enabled();
    const bool nt2_k45 = nt2_grouped && k45_down_nt2_enabled();
    auto launch = [&]<uint32_t WT, int Threads>() {
        if constexpr (WT == GGML_Q6_K) {
            if (nt2_grouped) {
                const sycl::nd_range<2> grid({max_tiles, static_cast<size_t>(width / 32) * Threads}, {1, Threads});
                return q.parallel_for(grid, EsimdMoeDownQ6KDpasKernel<2, Threads, true>{
                    stripe, ws.d_act_hf, ws.d_n_unique, ws.d_u_exp, ws.d_u_cnt, ws.d_u_slot,
                    ws.d_down_slot, exp_bytes, width, FF, tile_starts});
            }
            const sycl::nd_range<2> grid({max_tiles, static_cast<size_t>(width / 16) * Threads}, {1, Threads});
            return q.parallel_for(grid, EsimdMoeDownQ6KDpasKernel<1, Threads, true>{
                stripe, ws.d_act_hf, ws.d_n_unique, ws.d_u_exp, ws.d_u_cnt, ws.d_u_slot,
                ws.d_down_slot, exp_bytes, width, FF, tile_starts});
        } else {
            if (nt2_k45) {
                const sycl::nd_range<2> grid({max_tiles, static_cast<size_t>(width / 32) * Threads}, {1, Threads});
                return q.parallel_for(grid, EsimdMoeDownK45DpasKernel<WT, 2, Threads, true>{
                    reinterpret_cast<const uint32_t*>(stripe), ws.d_act_hf, ws.d_n_unique, ws.d_u_exp,
                    ws.d_u_cnt, ws.d_u_slot, ws.d_down_slot, exp_bytes / 4, width, FF, tile_starts});
            }
            const sycl::nd_range<2> grid({max_tiles, static_cast<size_t>(width / 16) * Threads}, {1, Threads});
            return q.parallel_for(grid, EsimdMoeDownK45DpasKernel<WT, 1, Threads, true>{
                reinterpret_cast<const uint32_t*>(stripe), ws.d_act_hf, ws.d_n_unique, ws.d_u_exp,
                ws.d_u_cnt, ws.d_u_slot, ws.d_down_slot, exp_bytes / 4, width, FF, tile_starts});
        }
    };
    auto by_width = [&]<uint32_t WT>() {
        if (FF == 256) return launch.template operator()<WT, 1>();
        return launch.template operator()<WT, 2>();
    };
    if (type == GGML_Q4_K) return by_width.template operator()<GGML_Q4_K>();
    if (type == GGML_Q5_K) return by_width.template operator()<GGML_Q5_K>();
    return by_width.template operator()<GGML_Q6_K>();
}

struct EsimdGroupedSlotReduceKernel {
    EsimdMoeSlotReduceKernel slots;
    int output_stride;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        slots.reduce(it, output_stride);
    }
};

inline sycl::event launch_grouped_reduce_stripe(
    sycl::queue& q, const float* down_slot, const int32_t* exp_ids, const float* exp_wts,
    float* out, int M, int top_k, int E, int exp_lo, int exp_hi, int first_col, int width
) {
    if (!q.is_in_order() || width <= 0 || width % 32 || first_col < 0 ||
        first_col % 32 || first_col > E - width)
        throw std::invalid_argument("Invalid grouped K-quant reduce stripe");
    return q.parallel_for(
        sycl::nd_range<2>({static_cast<size_t>(M), static_cast<size_t>(width / 32)}, {1, 1}),
        EsimdGroupedSlotReduceKernel{
            {down_slot, exp_ids, exp_wts, out + first_col, M, top_k, width, exp_lo, exp_hi, false}, E});
}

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
        if (FF_exp <= 512) return gate.template operator()<WT, 4>();
        return gate.template operator()<WT, 2>();
    };
    auto gu = gu_wtype == GGML_Q4_K ? gate_by_width.template operator()<GGML_Q4_K>()
                                    : gate_by_width.template operator()<GGML_Q5_K>();

    auto down = [&]() {
        if (dn_wtype == GGML_Q8_0) {
            return launch_q80_moe_down_stage_dpas_m8<false, 1, 1>(
                q, W_down, ws.d_act_hf, ws, max_u, E, FF_exp);
        }
        const size_t eb_dn_b = static_cast<size_t>(FF_exp / 256) * ggml_kquant_block_bytes(dn_wtype) * static_cast<size_t>(E);
        const bool nt2_k45 = ((E % 32) == 0) && k45_down_nt2_enabled();
        auto down45 = [&]<uint32_t WT, int Threads>() {
            if (nt2_k45) {
                return q.parallel_for(
                    sycl::nd_range<2>({max_u, static_cast<size_t>(E / 32) * Threads}, {1, Threads}),
                    EsimdMoeDownK45DpasKernel<WT, 2, Threads>{
                        static_cast<const uint32_t*>(W_down), ws.d_act_hf, ws.d_n_unique, ws.d_u_exp,
                        ws.d_u_cnt, ws.d_u_slot, ws.d_down_slot, eb_dn_b / 4u, E, FF_exp});
            }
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
            if ((E % 32) == 0) {
                return q.parallel_for(
                    sycl::nd_range<2>({max_u, static_cast<size_t>(E / 32) * Threads}, {1, Threads}),
                    EsimdMoeDownQ6KDpasKernel<2, Threads>{
                        static_cast<const uint8_t*>(W_down), ws.d_act_hf, ws.d_n_unique, ws.d_u_exp,
                        ws.d_u_cnt, ws.d_u_slot, ws.d_down_slot, eb_dn_b, E, FF_exp});
            }
            return q.parallel_for(
                sycl::nd_range<2>({max_u, static_cast<size_t>(E / 16) * Threads}, {1, Threads}),
                EsimdMoeDownQ6KDpasKernel<1, Threads>{
                    static_cast<const uint8_t*>(W_down), ws.d_act_hf, ws.d_n_unique, ws.d_u_exp,
                    ws.d_u_cnt, ws.d_u_slot, ws.d_down_slot, eb_dn_b, E, FF_exp});
        };
        if (dn_wtype == GGML_Q4_K) return down_by_width.template operator()<GGML_Q4_K>();
        if (dn_wtype == GGML_Q5_K) return down_by_width.template operator()<GGML_Q5_K>();
        return (FF_exp >= 512) ? down6.template operator()<2>() : down6.template operator()<1>();
    }();
    auto reduce = launch_moe_slot_reduce(q, ws.d_down_slot, exp_ids, exp_wts, out,
                                         M, top_k, E, add_to_out, exp_lo, exp_hi);
    return {pack, gu, down, reduce};
}

// The plan covers the whole microbatch. A stripe bounds temporary FP32 slot
// outputs without splitting an expert's token list or reading a weight band twice.
template <typename ReportStripe>
inline DpasEvents launch_kquant_moe_grouped_prefill(
    sycl::queue& q, uint32_t gu_type, uint32_t dn_type,
    const void* W_gate, const void* W_up, const void* W_down, const float* X,
    const int32_t* ids, const float* weights, float* out, const MoeDpasScratchM8& ws,
    const int32_t* tile_starts, size_t max_tiles, size_t down_scratch_floats,
    int M, int top_k, int E, int FF, int K, int lo, int hi,
    ReportStripe report_stripe
) {
    if (M <= 8 || !q.is_in_order() || (FF != 256 && FF != 512) ||
        !ggml_kquant_block_bytes(dn_type) || !can_launch_kquant_moe_dpas_m8(
            q, gu_type, dn_type, 1, top_k, E, FF, K, lo, hi, W_gate, W_down, X, out))
        throw std::invalid_argument("Unsupported grouped K-quant MoE shape or queue");
    const size_t pairs = size_t(M) * top_k;
    const int stripe = int(std::min<size_t>(E, down_scratch_floats / pairs)) / 32 * 32;
    if (!stripe) throw std::length_error("Grouped K-quant down needs 32 floats per route");

    auto pack = launch_grouped_pack_x(q, X, M, K, ws.d_px, ws.d_sx_t);
    const size_t up_dw = size_t(K / 256) * ggml_kquant_block_bytes(gu_type) * FF / 4;
    auto gate = [&]<uint32_t WT>() {
        constexpr int threads = 4; // same K partition and partial-sum order as the M8 reader
        return q.parallel_for(sycl::nd_range<2>({size_t(FF / 16), max_tiles * threads}, {1, threads}),
            EsimdMoeGateUpK45DpasKernel<WT, threads, true>{
                static_cast<const uint32_t*>(W_gate), static_cast<const uint32_t*>(W_up),
                ws.d_px, ws.d_sx_t, ws.d_n_unique, ws.d_u_exp, ws.d_u_cnt, ws.d_u_tok, ws.d_u_slot,
                ws.d_act_hf, W_up ? up_dw : 2 * up_dw, up_dw, FF, K, tile_starts});
    };
    auto gu = gu_type == GGML_Q4_K ? gate.template operator()<GGML_Q4_K>()
                                   : gate.template operator()<GGML_Q5_K>();
    sycl::event down, reduce;
    for (int first = 0; first < E; first += stripe) {
        const int width = std::min(stripe, E - first);
        down = launch_grouped_down_stripe(q, dn_type, W_down, ws, tile_starts, max_tiles, E, FF, first, width);
        reduce = launch_grouped_reduce_stripe(q, ws.d_down_slot, ids, weights, out, M, top_k, E, lo, hi, first, width);
        report_stripe(down, reduce, width);
    }
    return {pack, gu, down, reduce};
}

} // namespace b70::kquant_moe_dpas
