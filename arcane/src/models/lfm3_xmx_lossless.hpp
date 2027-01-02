// Include guards, not #pragma once: the host-only check compiles this file by itself with -Werror.
#ifndef B70_LFM3_XMX_LOSSLESS_HPP
#define B70_LFM3_XMX_LOSSLESS_HPP
// models/lfm3_xmx_lossless.hpp — Lossless three-plane BF16 XMX prefill for Q8_0 and planar Q8_0_P.
//
// X[M, K] is split exactly into three BF16 planes. Each Q8 block is accumulated in FP32 over both
// 16-element halves and all three planes, then multiplied by its FP16 scale converted to FP32. Any
// activation outside the safe three-plane range selects a complete exact-FP32 serial fallback.

#include "gguf.hpp"

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/experimental/bfloat16_math.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#endif

namespace b70::lfm3::xmx_lossless {

// ---------------------------------------------------------------------------------------------------------------------
// Host/device-safe policy and exact three-plane BF16 split (no SYCL dependency in B70_SHARED_HOST_ONLY mode)
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr float kBf16SafeMax = 5.19229686e33f;       // 2^112 (0x77800000): 32*128*|x| <= 2^124 << FLT_MAX
inline constexpr float kBf16SafeMinNormal = 9.86076132e-32f; // 2^-103 (0x0C000000): all 3 planes >= 2^-126 (normal BF16)

namespace detail {

constexpr uint32_t f32_bits(float x) noexcept {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
    return std::bit_cast<uint32_t>(x);
#else
    return sycl::bit_cast<uint32_t>(x);
#endif
}

inline uint16_t rne_bf16_bits(float f) noexcept {
    uint32_t u;
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
    std::memcpy(&u, &f, 4);
#else
    u = sycl::bit_cast<uint32_t>(f);
#endif
    if ((u & 0x7F800000u) == 0x7F800000u) {
        // Preserve Inf and make every NaN quiet. split_3p_bf16_bits rejects both before calling this helper.
        return static_cast<uint16_t>((u >> 16) | ((u & 0x007FFFFFu) != 0u ? 0x0040u : 0u));
    }
    const uint32_t round_bias = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + round_bias) >> 16);
}

inline float bf16_bits_to_float(uint16_t b) noexcept {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
    return std::bit_cast<float>(u);
#else
    return sycl::bit_cast<float>(u);
#endif
}

inline uint32_t rd_u32_alias_safe(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

// sycl::half-free IEEE-754 FP16 -> FP32 converter (subnormals scale via an exact 2^-24 FP32 multiply).
// Keeps Lfm3Q8PredicatedFallbackKernel free of aspect::fp16 so sycl-post-link isolates it from the fp16-aspect
// SWA attention image; Lfm3Q8Xmx3pKernel retains shared f16_bits_to_f32 in its own device image.
inline float f16_bits_to_f32_no_fp16(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t man  = h & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0u) {
        if (man == 0u) {
            u = sign;
        } else {
            const float v = static_cast<float>(man) * 5.9604644775390625e-8f; // 2^-24 exact normal scaling
            u = sign | f32_bits(v);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (man ? (0x00400000u | (man << 13)) : 0u);
    } else {
        u = sign | ((exp + 112u) << 23) | (man << 13);
    }
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
    return std::bit_cast<float>(u);
#else
    return sycl::bit_cast<float>(u);
#endif
}

} // namespace detail

constexpr bool is_3p_bf16_safe(float x) noexcept {
    const uint32_t u = detail::f32_bits(x);
    if ((u & 0x7F800000u) == 0x7F800000u) return false; // NaN or Inf, without device-host math differences.
    const uint32_t mag = u & 0x7FFFFFFFu;
    // [2^-103, 2^112]: every nonzero BF16 plane b0/b1/b2 is normal (>= 2^-126, no DPAS DAZ flush)
    // and every unscaled 32-element Q8 block sum is <= 32 * 128 * 2^112 = 2^124 << FLT_MAX (no overflow).
    return mag == 0u || (mag >= 0x0C000000u && mag <= 0x77800000u);
}

inline void split_3p_bf16_bits(float x, uint16_t& b0, uint16_t& b1, uint16_t& b2, bool& unsafe) noexcept {
    if (!is_3p_bf16_safe(x)) {
        // In particular, never form Inf - Inf. The fallback consumes the original X instead.
        unsafe = true;
        b0 = b1 = b2 = 0;
        return;
    }
    unsafe = false;
    b0 = detail::rne_bf16_bits(x);
    const float r1 = x - detail::bf16_bits_to_float(b0);
    b1 = detail::rne_bf16_bits(r1);
    const float r2 = r1 - detail::bf16_bits_to_float(b1);
    b2 = detail::rne_bf16_bits(r2);
}

enum class NonMoeRoute : uint8_t { SerialFp32 = 0, LosslessXmx3p = 1, BalancedXmx = 2 };

constexpr NonMoeRoute select_nonmoe_route(
    bool is_lossless, bool verifying, bool outer_verify, bool xmx_prefill_enabled,
    uint32_t wtype, int M, int N, int K, bool drafter, bool lossless_xmx3p_enabled = false
) noexcept {
    if (verifying || outer_verify || M <= 1 || !xmx_prefill_enabled || N < 16 || K <= 0)
        return NonMoeRoute::SerialFp32;
    if (is_lossless) {
        // N <= 512 excludes small-N launch_gemv_kpar shapes so every admitted shape maps strictly to GemvMRKernel
        // under SerialFp32; for Q8_0_P, M % 8 in {1..4} also excluded to avoid launch_gemv_q8p_esimd<1..4> tails.
        if (N <= 512 || (K <= 512 && N <= 2048)) return NonMoeRoute::SerialFp32;
        const bool q8p = wtype == GGML_Q8_0_P && K >= 64 && K % 64 == 0 && ((M & 7) == 0 || (M & 7) >= 5);
        const bool q80 = wtype == GGML_Q8_0 && K >= 32 && K % 32 == 0;
        if (lossless_xmx3p_enabled && M >= 8 && !drafter && (q8p || q80)) return NonMoeRoute::LosslessXmx3p;
        return NonMoeRoute::SerialFp32;
    }
    return NonMoeRoute::BalancedXmx;
}

constexpr size_t lossless_xmx3p_flag_offset(int max_m, int max_k) noexcept {
    if (max_m <= 0 || max_k <= 0) return 0;
    constexpr size_t smax = std::numeric_limits<size_t>::max();
    const size_t m = static_cast<size_t>(max_m);
    const size_t mpad = ((m + 15u) / 16u) * 16u; // int inputs make m + 15 and this product safe on size_t.
    const size_t k = static_cast<size_t>(max_k);
    if (mpad > smax / k) return 0;
    const size_t elems = mpad * k;
    constexpr size_t plane_factor = 3u * sizeof(uint16_t);
    if (elems > smax / plane_factor) return 0;
    const size_t planes_bytes = elems * plane_factor;
    if (planes_bytes > smax - 63u) return 0;
    return (planes_bytes + 63u) & ~size_t(63u);
}

constexpr size_t lossless_xmx3p_scratch_bytes(int max_m, int max_k) noexcept {
    const size_t off = lossless_xmx3p_flag_offset(max_m, max_k);
    if (off == 0 || off > std::numeric_limits<size_t>::max() - 64u) return 0;
    return off + 64u;
}

static_assert(is_3p_bf16_safe(0.0f));
static_assert(!is_3p_bf16_safe(std::numeric_limits<float>::infinity()));
static_assert(!is_3p_bf16_safe(std::numeric_limits<float>::quiet_NaN()));
static_assert(lossless_xmx3p_flag_offset(8, 64) == 6144u);
static_assert(lossless_xmx3p_scratch_bytes(8, 64) == 6208u);
static_assert(lossless_xmx3p_scratch_bytes(std::numeric_limits<int>::max(), std::numeric_limits<int>::max()) == 0);

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)

// ---------------------------------------------------------------------------------------------------------------------
// Xe2 BMG-G31 kernels: SIMD16, 128 GRFs, no private-memory design and no work-group barriers
// ---------------------------------------------------------------------------------------------------------------------
struct Lfm3Split3pBf16Kernel {
    using bf = sycl::ext::oneapi::bfloat16;
    static constexpr int WG_SG = 8;

    const float* X;
    bf* P;
    uint32_t* d_unsafe;
    int M, Mpad, K;
    size_t n_blocks, total_sg, plane;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const size_t tile = static_cast<size_t>(it.get_group(0)) * WG_SG + sg.get_group_linear_id();
        if (tile >= total_sg) return;
        if (Mpad < M) {
            if (sg.get_local_linear_id() == 0) {
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>(*d_unsafe).store(1u);
            }
            return;
        }
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const size_t m = tile / n_blocks;
        const size_t b = tile - m * n_blocks;
        const size_t k0 = b * 32u;
        const size_t off = m * static_cast<size_t>(K) + k0 + static_cast<size_t>(lane);
        float v0 = 0.0f, v1 = 0.0f;
        if (m < static_cast<size_t>(M)) {
            v0 = X[off];
            v1 = X[off + 16u];
        }
        uint16_t a0, a1, a2, b0, b1, b2;
        bool unsafe0, unsafe1;
        split_3p_bf16_bits(v0, a0, a1, a2, unsafe0);
        split_3p_bf16_bits(v1, b0, b1, b2, unsafe1);
        P[off] = sycl::bit_cast<bf>(a0);
        P[plane + off] = sycl::bit_cast<bf>(a1);
        P[2u * plane + off] = sycl::bit_cast<bf>(a2);
        P[off + 16u] = sycl::bit_cast<bf>(b0);
        P[plane + off + 16u] = sycl::bit_cast<bf>(b1);
        P[2u * plane + off + 16u] = sycl::bit_cast<bf>(b2);
        if (unsafe0 || unsafe1) {
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>(*d_unsafe).store(1u);
        }
    }
};

template <uint32_t WType, int MT, int NSG = 8>
struct Lfm3Q8Xmx3pKernel {
    static_assert(WType == GGML_Q8_0_P || WType == GGML_Q8_0);
    static_assert(MT == 1 || MT == 2);
    static_assert(NSG > 0);
    static constexpr int M_TILE = MT * 8;
    static constexpr size_t SLM_PER_SG = 128u; // one 8x16 FP32 tile, reused by MT epilogues

    const uint8_t* W;
    const sycl::ext::oneapi::bfloat16* P;
    float* Y;
    const uint32_t* d_unsafe;
    int N, K, M, Mpad;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    static inline uint16_t int_to_bf16_bits(int v) {
        return static_cast<uint16_t>(sycl::bit_cast<uint32_t>(static_cast<float>(v)) >> 16);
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
        using MatA = jm::joint_matrix<sycl::sub_group, bf, jm::use::a, 8, 16, jm::layout::row_major>;
        using MatB = jm::joint_matrix<sycl::sub_group, bf, jm::use::b, 16, 16, jm::layout::ext_intel_packed>;
        using MatC = jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16>;

        if (*d_unsafe != 0u) return; // The predicated fallback owns every output in this case.
        auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        // L2-friendly: group(0) is N and group(1) is M, so group(0) varies fastest and M-tiles share W.
        const int gn_i = static_cast<int>(it.get_group(0));
        const int gm_i = static_cast<int>(it.get_group(1));
        const int m0 = gm_i * M_TILE;
        const int n0 = (gn_i * NSG + sg_id) * 16;
        if (m0 >= M || n0 >= N) return;

        const bool col_valid = n0 + lane < N;
        const int row_n = col_valid ? n0 + lane : N - 1;
        const int n_blocks = K / 32;
        const size_t plane = static_cast<size_t>(Mpad) * static_cast<size_t>(K);
        const bf* Pm = P + static_cast<size_t>(m0) * static_cast<size_t>(K);
        auto gp = [](const bf* p) {
            return sycl::address_space_cast<sycl::access::address_space::global_space,
                                            sycl::access::decorated::no>(p);
        };

        MatC tot0, tot1, blk0, blk1, cz;
        jm::joint_matrix_fill(sg, tot0, 0.0f);
        if constexpr (MT == 2) jm::joint_matrix_fill(sg, tot1, 0.0f);
        jm::joint_matrix_fill(sg, cz, 0.0f);
        auto get_tot = [&](auto i) -> MatC& {
            if constexpr (decltype(i)::value == 0) return tot0;
            else return tot1;
        };
        auto get_blk = [&](auto i) -> MatC& {
            if constexpr (decltype(i)::value == 0) return blk0;
            else return blk1;
        };
        MatB mb;
        jm::joint_matrix_fill(sg, mb, sycl::bit_cast<bf>(uint16_t(0)));

        auto dpas_step = [&](int k_off, bool first) {
            MatA a0, a1;
            auto get_a = [&](auto i) -> MatA& {
                if constexpr (decltype(i)::value == 0) return a0;
                else return a1;
            };
            for_const<0, MT>([&](auto mt) {
                jm::joint_matrix_load(sg, get_a(mt),
                    gp(Pm + static_cast<size_t>(decltype(mt)::value * 8) * static_cast<size_t>(K) + k_off), K);
            });
            for_const<0, MT>([&](auto mt) {
                MatC& c = get_blk(mt);
                if (first) jm::joint_matrix_mad(sg, c, get_a(mt), mb, cz);
                else       jm::joint_matrix_mad(sg, c, get_a(mt), mb, c);
            });
            for_const<0, MT>([&](auto mt) {
                jm::joint_matrix_load(sg, get_a(mt),
                    gp(Pm + plane + static_cast<size_t>(decltype(mt)::value * 8) * static_cast<size_t>(K) + k_off), K);
            });
            for_const<0, MT>([&](auto mt) {
                MatC& c = get_blk(mt);
                jm::joint_matrix_mad(sg, c, get_a(mt), mb, c);
            });
            for_const<0, MT>([&](auto mt) {
                jm::joint_matrix_load(sg, get_a(mt),
                    gp(Pm + 2u * plane + static_cast<size_t>(decltype(mt)::value * 8) * static_cast<size_t>(K) + k_off), K);
            });
            for_const<0, MT>([&](auto mt) {
                MatC& c = get_blk(mt);
                jm::joint_matrix_mad(sg, c, get_a(mt), mb, c);
            });
        };

        const uint8_t* const wrow = WType == GGML_Q8_0_P
            ? W + static_cast<size_t>(row_n) * static_cast<size_t>(K)
            : W + static_cast<size_t>(row_n) * static_cast<size_t>(n_blocks) * 34u;
        const uint8_t* const scales = (WType == GGML_Q8_0_P) ? W + static_cast<size_t>(N) * static_cast<size_t>(K) : nullptr;

        for (int b = 0; b < n_blocks; ++b) {
            const uint8_t* const block = WType == GGML_Q8_0_P ? nullptr : wrow + static_cast<size_t>(b) * 34u;
            const uint8_t* const scale_ptr = WType == GGML_Q8_0_P
                ? scales + (static_cast<size_t>(row_n) * static_cast<size_t>(n_blocks) + static_cast<size_t>(b)) * 2u
                : block;
            const float d = f16_bits_to_f32(rd_u16(scale_ptr));

            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const uint8_t* const q = WType == GGML_Q8_0_P
                    ? wrow + static_cast<size_t>(b) * 32u + static_cast<size_t>(half) * 16u
                    : block + 2 + half * 16;
                bf bv[16];
                if constexpr (WType == GGML_Q8_0_P) {
                    // Alias-safe 16-byte copy; K % 64 and launcher base-alignment guard keep planar loads natural.
                    uint32_t words[4];
                    std::memcpy(words, q, sizeof(words));
                    #pragma unroll
                    for (int e = 0; e < 16; ++e) {
                        const int code = static_cast<int>(static_cast<int8_t>((words[e >> 2] >> ((e & 3) * 8)) & 0xFFu));
                        bv[e] = sycl::bit_cast<bf>(int_to_bf16_bits(code));
                    }
                } else {
                    // A raw 34-byte block is only 2-byte aligned; bytewise pair loads avoid all unaligned UB.
                    #pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const uint16_t pair = rd_u16(q + 2 * p);
                        bv[2 * p] = sycl::bit_cast<bf>(int_to_bf16_bits(static_cast<int>(static_cast<int8_t>(pair & 0xFFu))));
                        bv[2 * p + 1] = sycl::bit_cast<bf>(int_to_bf16_bits(static_cast<int>(static_cast<int8_t>(pair >> 8))));
                    }
                }
                int ei = 0;
                jm::joint_matrix_apply(sg, mb, [&](bf& x) { x = bv[ei++]; });
                dpas_step(b * 32 + half * 16, half == 0);
            }
            // Scaling a BF16 B tile would truncate the FP16 scale. Keep the block sum and scale in FP32.
            for_const<0, MT>([&](auto mt) {
                jm::joint_matrix_apply(sg, get_tot(mt), get_blk(mt),
                    [=](float& x, float& y) { x = __builtin_fmaf(d, y, x); });
            });
        }

        // Full aligned tiles store directly (n0 <= N - 16 avoids signed overflow near INT_MAX).
        const bool fast_store = (n0 <= N - 16) && ((N & 3) == 0) &&
                                ((reinterpret_cast<uintptr_t>(Y) & 15u) == 0u);
        auto c_ptr = c_slm.template get_multi_ptr<sycl::access::decorated::no>() + static_cast<size_t>(sg_id) * SLM_PER_SG;
        float* const c_base = &c_slm[0] + static_cast<size_t>(sg_id) * SLM_PER_SG;
        for_const<0, MT>([&](auto mt_c) {
            constexpr int mt = decltype(mt_c)::value;
            const int m_base = m0 + mt * 8;
            if (fast_store && m_base + 8 <= M) {
                jm::joint_matrix_store(sg, get_tot(mt_c),
                    sycl::address_space_cast<sycl::access::address_space::global_space,
                                             sycl::access::decorated::no>(
                        Y + static_cast<size_t>(m_base) * static_cast<size_t>(N) + n0),
                    N, jm::layout::row_major);
            } else {
                jm::joint_matrix_store(sg, get_tot(mt_c), c_ptr, 16, jm::layout::row_major);
                sycl::group_barrier(sg);
                if (col_valid) {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        if (m_base + e < M)
                            Y[static_cast<size_t>(m_base + e) * static_cast<size_t>(N) + n0 + lane] =
                                c_base[e * 16 + lane];
                    }
                }
                sycl::group_barrier(sg);
            }
        });
    }

    sycl::local_accessor<float, 1> c_slm;
};

// Canonical GemvMRKernel-equivalent predicated fallback: 1 SIMD16 sub-group per (m, n), WG_SG=8 (WG size 128).
// Admission enforces N > 512, 16-byte aligned X, and Q8_0_P (M % 8 == 0 || M % 8 >= 5), so every admitted shape's
// SerialFp32 counterpart in xe2_gemv.hpp executes strictly GemvMRKernel (never launch_gemv_kpar, ESIMD tail, or legacy
// scalar GEMV). Matches xe2_gemv.hpp:770-850,1282 lane-local mac() accumulation + sycl::reduce_over_group(sg, acc, plus<float>()).
template <uint32_t WType>
struct Lfm3Q8PredicatedFallbackKernel {
    static_assert(WType == GGML_Q8_0_P || WType == GGML_Q8_0);
    static constexpr int WG_SG = 8;

    const uint8_t* W;
    const float* X;
    float* Y;
    const uint32_t* d_unsafe;
    int N, K, M;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        if (*d_unsafe == 0u) return;
        auto sg = it.get_sub_group();
        const size_t out_idx = static_cast<size_t>(it.get_group(0)) * WG_SG + sg.get_group_linear_id();
        const size_t count = static_cast<size_t>(M) * static_cast<size_t>(N);
        if (out_idx >= count) return;
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int m = static_cast<int>(out_idx / static_cast<size_t>(N));
        const int n = static_cast<int>(out_idx - static_cast<size_t>(m) * static_cast<size_t>(N));
        const int n_blocks = K / 32;
        const float* const x = X + static_cast<size_t>(m) * static_cast<size_t>(K);
        float acc = 0.0f;

        if constexpr (WType == GGML_Q8_0_P) {
            const uint8_t* const qr = W + static_cast<size_t>(n) * static_cast<size_t>(K);
            const uint8_t* const dr = W + static_cast<size_t>(N) * static_cast<size_t>(K) +
                                      static_cast<size_t>(n) * static_cast<size_t>(n_blocks) * 2u;
            const int blk_half = lane >> 3;
            for (int b0 = 0; b0 < n_blocks; b0 += 16) {
                const int lim_b = (n_blocks - b0 < 16) ? (n_blocks - b0) : 16;
                for (int bi = 0; bi < lim_b; bi += 2) {
                    const int k_off = (b0 + bi) * 32 + lane * 4;
                    // Read scale directly (never sycl::select_from_group: on icpx 2026.3 / ocloc 26.44,
                    // SPIR-V subgroup shuffle builtins suppress IGC RetryManager for sibling kernels in the image).
                    const float d = detail::f16_bits_to_f32_no_fp16(
                        rd_u16(dr + static_cast<size_t>(b0 + bi + blk_half) * 2u));
                    const uint32_t q4 = detail::rd_u32_alias_safe(qr + k_off);
                    const float w0 = static_cast<float>(static_cast<int8_t>( q4        & 0xFFu));
                    const float w1 = static_cast<float>(static_cast<int8_t>((q4 >>  8) & 0xFFu));
                    const float w2 = static_cast<float>(static_cast<int8_t>((q4 >> 16) & 0xFFu));
                    const float w3 = static_cast<float>(static_cast<int8_t>((q4 >> 24) & 0xFFu));
                    const float x0 = x[k_off + 0], x1 = x[k_off + 1], x2 = x[k_off + 2], x3 = x[k_off + 3];
                    const float dot4 = ::b70::mac(::b70::mac(::b70::mac(w0 * x0, w1, x1), w2, x2), w3, x3);
                    acc = ::b70::mac(acc, d, dot4);
                }
            }
        } else {
            const uint8_t* const wrow = W + static_cast<size_t>(n) * static_cast<size_t>(n_blocks) * 34u;
            for (int b = 0; b < n_blocks; ++b) {
                const int k0 = b * 32 + lane * 2;
                const uint8_t* const blk = wrow + static_cast<size_t>(b) * 34u;
                const float d = detail::f16_bits_to_f32_no_fp16(rd_u16(blk));
                const uint16_t qpair = rd_u16(blk + 2 + lane * 2);
                const float w0 = static_cast<float>(static_cast<int8_t>(qpair & 0xFFu));
                const float w1 = static_cast<float>(static_cast<int8_t>(qpair >> 8));
                acc = ::b70::mac(acc, d, w0 * x[k0] + w1 * x[k0 + 1]);
            }
        }
        const float tot = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) Y[out_idx] = tot + 0.0f; // Match GemvMRKernel bias-free epilogue (tot + bv, bv=0.0f): canonicalizes -0.0f -> +0.0f.
    }
};

namespace detail {

template <uint32_t WType, int MT>
inline void launch_xmx_tiles(
    sycl::queue& q, const uint8_t* W, const sycl::ext::oneapi::bfloat16* P, float* Y,
    const uint32_t* d_unsafe, int N, int K, int M, int Mpad
) {
    constexpr int NSG = 8;
    const size_t gn = (static_cast<size_t>(N) + NSG * 16u - 1u) / (NSG * 16u);
    const size_t gm = (static_cast<size_t>(M) + MT * 8u - 1u) / (MT * 8u);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> c_slm(NSG * Lfm3Q8Xmx3pKernel<WType, MT, NSG>::SLM_PER_SG, h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(gn * NSG * 16u, gm), sycl::range<2>(NSG * 16u, 1)),
                       Lfm3Q8Xmx3pKernel<WType, MT, NSG>{W, P, Y, d_unsafe, N, K, M, Mpad, c_slm});
    });
}

} // namespace detail

inline bool try_launch_lossless_xmx3p(
    sycl::queue& q, uint32_t wtype, const uint8_t* W, const float* X, float* Y,
    int N, int K, int M, uint8_t* scratch_dev, size_t scratch_bytes
) {
    if (!q.is_in_order() || !W || !X || !Y || !scratch_dev) return false;
    if (M < 8 || N <= 512 || K <= 0 || (K <= 512 && N <= 2048)) return false;
    if (wtype == GGML_Q8_0_P) {
        if (K < 64 || K % 64 != 0) return false;
        if ((M & 7) >= 1 && (M & 7) <= 4) return false;
        if ((reinterpret_cast<uintptr_t>(W) & 15u) != 0u) return false;
    } else if (wtype == GGML_Q8_0) {
        if (K < 32 || K % 32 != 0) return false;
        if ((reinterpret_cast<uintptr_t>(W) & 1u) != 0u) return false;
    } else {
        return false;
    }
    if ((reinterpret_cast<uintptr_t>(X) & 15u) != 0u) return false; // Matches xe2_gemv.hpp:9877 x_ok for GemvMRKernel.
    if ((reinterpret_cast<uintptr_t>(Y) & 3u) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(scratch_dev) & 63u) != 0u) return false;
    const size_t required = lossless_xmx3p_scratch_bytes(M, K);
    if (required == 0 || scratch_bytes < required) return false;
    const size_t flag_offset = lossless_xmx3p_flag_offset(M, K);
    auto* const P = reinterpret_cast<sycl::ext::oneapi::bfloat16*>(scratch_dev);
    auto* const d_unsafe = reinterpret_cast<uint32_t*>(scratch_dev + flag_offset);
    const size_t mpad = (static_cast<size_t>(M) + 15u) & ~size_t(15u);
    if (mpad > static_cast<size_t>(std::numeric_limits<int>::max())) return false;
    const int Mpad = static_cast<int>(mpad);
    const size_t plane = mpad * static_cast<size_t>(K);
    const size_t n_blocks = static_cast<size_t>(K / 32);
    const size_t split_tiles = mpad * n_blocks;

    q.fill<uint32_t>(d_unsafe, 0u, 1);
    q.parallel_for(
        sycl::nd_range<1>(((split_tiles + Lfm3Split3pBf16Kernel::WG_SG - 1u) /
                           Lfm3Split3pBf16Kernel::WG_SG) * Lfm3Split3pBf16Kernel::WG_SG * 16u,
                          Lfm3Split3pBf16Kernel::WG_SG * 16u),
        Lfm3Split3pBf16Kernel{X, P, d_unsafe, M, Mpad, K, n_blocks, split_tiles, plane});

    if (wtype == GGML_Q8_0_P) {
        if (M < 16) detail::launch_xmx_tiles<GGML_Q8_0_P, 1>(q, W, P, Y, d_unsafe, N, K, M, Mpad);
        else        detail::launch_xmx_tiles<GGML_Q8_0_P, 2>(q, W, P, Y, d_unsafe, N, K, M, Mpad);
    } else {
        if (M < 16) detail::launch_xmx_tiles<GGML_Q8_0, 1>(q, W, P, Y, d_unsafe, N, K, M, Mpad);
        else        detail::launch_xmx_tiles<GGML_Q8_0, 2>(q, W, P, Y, d_unsafe, N, K, M, Mpad);
    }

    const size_t outputs = static_cast<size_t>(M) * static_cast<size_t>(N);
    constexpr size_t fb_wg_sg = static_cast<size_t>(Lfm3Q8PredicatedFallbackKernel<GGML_Q8_0>::WG_SG);
    const size_t fb_wgs = (outputs + fb_wg_sg - 1u) / fb_wg_sg;
    const sycl::nd_range<1> fallback_range(fb_wgs * fb_wg_sg * 16u, fb_wg_sg * 16u);
    if (wtype == GGML_Q8_0_P) {
        q.parallel_for(fallback_range, Lfm3Q8PredicatedFallbackKernel<GGML_Q8_0_P>{W, X, Y, d_unsafe, N, K, M});
    } else {
        q.parallel_for(fallback_range, Lfm3Q8PredicatedFallbackKernel<GGML_Q8_0>{W, X, Y, d_unsafe, N, K, M});
    }
    return true;
}

#endif // !B70_SHARED_HOST_ONLY && !B70_XE_LPG
} // namespace b70::lfm3::xmx_lossless
#endif // B70_LFM3_XMX_LOSSLESS_HPP
