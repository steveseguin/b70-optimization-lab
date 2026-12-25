#pragma once
// Muse Glimmer 1.5 prompt attention as an Xe2 ESIMD FlashAttention-2 kernel: 128-wide heads, 16:1 or 8:1 GQA, FP16 K/V.
//
// GqaFlashAttnExtXmxKernel<false, 128, 4> stages every K/V tile in SLM, cuts each head into two D slices that meet in SLM
// for the scores, and passes five barriers per 32 keys. Here one thread owns eight queries of one whole head. K and V come
// straight from the cache as 2D blocks already in the DPAS layout, so there is no SLM and no barrier:
//   K   transposed D32 load   [d / 2][16 keys][2]       S[8 q, 16 k] += Q[8 q, 16 d] . K
//   V   VNNI D16 load         [key / 2][16 dims][2]     O[8 q, 16 d] += P[8 q, 16 k] . V
// A work-group is H_WG threads on the heads of one K/V head, and exists only to put them on one Xe core and its L1.
//
// Registers (64 bytes each), BK = 32 with 256: Q 8 x 128 FP16 = 32, O 8 x 128 FP32 = 64, eight K or V tiles in flight = 64,
// S 8 x 32 FP32 = 16, P 8 x 32 FP16 = 8. At most 176 during the K products and 168 during the V products.
// BK = 16 with 128 keeps one tile in flight: 32 + 64 + 8 + 8 = 112. There is no array indexed at run time.
//
// Lossy like the kernel it replaces: Q and P are rounded to FP16 and the sums run in another order. Never for Lossless.
#if !defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)
#include "device.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>

namespace b70::muse {

inline constexpr int kFa2MinRows = 16;
// The variant the graph runs (measured fastest on Card 0 BMG-G31: 0 spills, 4.50x P2048).
// test_muse_1x_w1c_attn_gpu.cpp times the others.
inline constexpr int kFa2Bk = 16, kFa2Grf = 128;

struct Fa2Args {
    const float* Q;              // [M, n_heads, 128]
    const sycl::half *K, *V;     // [position, n_kv_heads, 128]
    float* out;                  // [M, n_heads, 128]
    int M, pos0, n_heads, n_kv_heads, swa_window;
    float scale;
};

// The graph runs OPT = 0. test_muse_1x_w1f_gpu.cpp times the bits, over the four 512-row chunks of a 2048-token prompt:
//            1  scores in units of ln 2 from the start, so exp2 needs no multiplication: 0.7% faster, other bits
//            2  a tile that every row sees whole skips the masks: 2% slower, the same bits
inline constexpr int kFa2Exp2 = 1, kFa2Skip = 2;
inline constexpr float kLog2e = 1.44269504088896340736f, kLn2 = 0.69314718055994530942f;

template <int H_WG, int BK, int GRF, int OPT = 0>
struct EsimdFa2Attn128Kernel {
    static constexpr int HD = 128, BQ = 8, DT = HD / 16, KT = BK / 16;
    static constexpr int IN_FLIGHT = GRF == 256 ? DT : 1;   // K or V tiles loaded ahead of their products
    static_assert(H_WG == 8 || H_WG == 16);
    static_assert((BK == 16 && (GRF == 128 || GRF == 256)) || (BK == 32 && GRF == 256),
                  "32 keys per tile do not fit 128 registers");
    Fa2Args a;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        using hf = sycl::half;
        constexpr float kNone = -1.0e38f;

        // Reverse causal order: the longest query blocks launch first.
        const int blocks = (a.M + BQ - 1) / BQ;
        const int m0 = (blocks - 1 - int(it.get_group(0))) * BQ;
        const int qh = int(it.get_group(1)) * H_WG + int(it.get_local_id(0));
        const int kvh = qh / (a.n_heads / a.n_kv_heads);
        const bool full = m0 + BQ <= a.M;

        // Row r sees keys lo[r] .. hi[r]. Rows past M see none.
        es::simd<int32_t, BQ> lo, hi;
        #pragma unroll
        for (int r = 0; r < BQ; ++r) {
            const int end = a.pos0 + m0 + r + 1;
            const bool live = m0 + r < a.M;
            lo[r] = !live ? std::numeric_limits<int32_t>::max() : a.swa_window > 0 && end > a.swa_window ? end - a.swa_window : 0;
            hi[r] = live ? end - 1 : -1;
        }
        const int min_k = lo[0], max_k = a.pos0 + std::min(m0 + BQ, a.M) - 1;

        const unsigned q_pitch = unsigned(a.n_heads * HD) * unsigned(sizeof(float)) - 1u;
        const unsigned kv_pitch = unsigned(a.n_kv_heads * HD) * unsigned(sizeof(hf)) - 1u;
        es::simd<hf, BQ * 16> q[DT];
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            es::simd<float, BQ * 16> v;
            if (full) {
                v = esx::lsc_load_2d<float, 16, BQ>(a.Q + size_t(qh) * HD, q_pitch, unsigned(a.M - 1), q_pitch, dt * 16, m0);
            } else {
                v = 0.0f;
                #pragma unroll
                for (int r = 0; r < BQ; ++r)
                    if (m0 + r < a.M)
                        v.template select<16, 1>(r * 16) =
                            es::block_load<float, 16>(a.Q + (size_t(m0 + r) * a.n_heads + qh) * HD + dt * 16);
            }
            q[dt] = es::convert<hf>(v);
        }

        // Rows past max_k lie outside the surface and read as zero.
        const auto* k_base = reinterpret_cast<const uint32_t*>(a.K + size_t(kvh) * HD);
        const hf* v_base = a.V + size_t(kvh) * HD;
        const auto load_k = [&](int key, int dt) SYCL_ESIMD_FUNCTION -> es::simd<hf, 256> {
            es::simd<uint32_t, 128> w = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                k_base, kv_pitch, unsigned(max_k), kv_pitch, dt * 8, key);
            return w.template bit_cast_view<hf>().read();
        };
        const auto load_v = [&](int key, int dt) SYCL_ESIMD_FUNCTION -> es::simd<hf, 256> {
            return esx::lsc_load_2d<hf, 16, 16, 1, false, true>(v_base, kv_pitch, unsigned(max_k), kv_pitch, dt * 16, key);
        };

        es::simd<float, BQ * 16> acc[DT];
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) acc[dt] = 0.0f;
        es::simd<float, BQ> top = kNone, sum = 0.0f;
        const es::simd<int32_t, BK> columns(0, 1);
        constexpr bool EXP2 = (OPT & kFa2Exp2) != 0, SKIP = (OPT & kFa2Skip) != 0;
        const float scale = EXP2 ? a.scale * kLog2e : a.scale;
        const auto expo = [](auto v) SYCL_ESIMD_FUNCTION {
            if constexpr (EXP2) return es::exp2(v);
            else return es::exp(v);
        };
        // Without a hole the rows start and end in order: the last live row starts last, the first one ends first.
        const int all_lo = lo[std::min(BQ, a.M - m0) - 1], all_hi = full ? int(hi[0]) : -1;

        #pragma unroll 1
        for (int k0 = min_k; k0 <= max_k; k0 += BK) {
            es::simd<float, BQ * 16> s[KT];
            #pragma unroll
            for (int kt = 0; kt < KT; ++kt) {
                s[kt] = 0.0f;
                #pragma unroll
                for (int d0 = 0; d0 < DT; d0 += IN_FLIGHT) {
                    es::simd<hf, 256> b[IN_FLIGHT];
                    #pragma unroll
                    for (int j = 0; j < IN_FLIGHT; ++j) b[j] = load_k(k0 + kt * 16, d0 + j);
                    #pragma unroll
                    for (int j = 0; j < IN_FLIGHT; ++j) s[kt] = xmx::dpas<8, BQ, float>(s[kt], b[j], q[d0 + j]);
                }
            }

            // Online softmax. A row without a key in this tile keeps its maximum and sum, and P is zero there. Whether a key
            // counts depends on its position alone, so a NaN score reaches the output.
            const es::simd<int32_t, BK> keys = columns + k0;
            const bool whole = SKIP && k0 >= all_lo && k0 + BK - 1 <= all_hi;
            es::simd<hf, BQ * 16> p[KT];
            es::simd<float, BQ> new_top, mass;
            #pragma unroll
            for (int r = 0; r < BQ; ++r) {
                es::simd<float, BK> x;
                #pragma unroll
                for (int kt = 0; kt < KT; ++kt) x.template select<16, 1>(kt * 16) = s[kt].template select<16, 1>(r * 16);
                x *= scale;
                const int32_t first = lo[r], last = hi[r];
                es::simd_mask<BK> off = 0;
                if (!whole) {
                    off = (keys < first) | (keys > last);
                    x.merge(kNone, off);
                }
                const float t = std::max(float(top[r]), es::hmax<float>(x));
                es::simd<float, BK> e = expo(es::simd<float, BK>(x - t));
                if (!whole) e.merge(0.0f, off);
                new_top[r] = t;
                mass[r] = es::reduce<float>(e, std::plus<>{});
                #pragma unroll
                for (int kt = 0; kt < KT; ++kt)
                    p[kt].template select<16, 1>(r * 16) = es::convert<hf>(es::simd<float, 16>(e.template select<16, 1>(kt * 16)));
            }
            const es::simd<float, BQ> alpha = expo(es::simd<float, BQ>(top - new_top));
            sum = sum * alpha + mass;
            top = new_top;
            if ((alpha != 1.0f).any()) {   // rare once the largest score is found
                #pragma unroll
                for (int r = 0; r < BQ; ++r) {
                    const float f = alpha[r];
                    #pragma unroll
                    for (int dt = 0; dt < DT; ++dt) acc[dt].template select<16, 1>(r * 16) *= f;
                }
            }

            #pragma unroll
            for (int kt = 0; kt < KT; ++kt) {
                #pragma unroll
                for (int d0 = 0; d0 < DT; d0 += IN_FLIGHT) {
                    es::simd<hf, 256> b[IN_FLIGHT];
                    #pragma unroll
                    for (int j = 0; j < IN_FLIGHT; ++j) b[j] = load_v(k0 + kt * 16, d0 + j);
                    #pragma unroll
                    for (int j = 0; j < IN_FLIGHT; ++j) acc[d0 + j] = xmx::dpas<8, BQ, float>(acc[d0 + j], b[j], p[kt]);
                }
            }
        }

        es::simd<float, BQ> inv;
        #pragma unroll
        for (int r = 0; r < BQ; ++r) {
            const float v = sum[r];
            inv[r] = v > 0.0f ? 1.0f / v : 0.0f;
        }
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            es::simd<float, BQ * 16> v = acc[dt];
            #pragma unroll
            for (int r = 0; r < BQ; ++r) {
                const float f = inv[r];
                v.template select<16, 1>(r * 16) *= f;
            }
            if (full) {
                esx::lsc_store_2d<float, 16, BQ>(a.out + size_t(qh) * HD, q_pitch, unsigned(a.M - 1), q_pitch, dt * 16, m0, v);
            } else {
                #pragma unroll
                for (int r = 0; r < BQ; ++r)
                    if (m0 + r < a.M)
                        es::block_store<float, 16>(a.out + (size_t(m0 + r) * a.n_heads + qh) * HD + dt * 16,
                                                   es::simd<float, 16>(v.template select<16, 1>(r * 16)));
            }
        }
    }
};

// Host checks only. 2D blocks need a base on 64 bytes, a pitch of at least 64 bytes, and sides up to 2^24.
inline bool fa2_128_ok(const Fa2Args& a, int head_dim) noexcept {
    const auto aligned = [](const void* p) { return p && (reinterpret_cast<uintptr_t>(p) & 63u) == 0; };
    constexpr int64_t kSide = int64_t(1) << 24;
    if (head_dim != 128 || a.M < kFa2MinRows || a.pos0 < 0 || a.swa_window < 0 || a.n_kv_heads < 1 || a.n_heads < 1 ||
        a.n_heads % a.n_kv_heads || (a.n_heads / a.n_kv_heads) % 8)
        return false;
    // One tile past the last key must stay in range too.
    if (int64_t(a.pos0) + a.M > kSide - 64 || int64_t(a.n_heads) * 128 * int64_t(sizeof(float)) > kSide ||
        int64_t(a.n_kv_heads) * 128 * int64_t(sizeof(sycl::half)) > kSide)
        return false;
    return aligned(a.Q) && aligned(a.K) && aligned(a.V) && aligned(a.out);
}

// The arguments must have passed fa2_128_ok, and n_heads / n_kv_heads must be a multiple of H_WG.
template <int H_WG, int BK, int GRF, int OPT = 0>
inline void submit_fa2_128(sycl::queue& q, const Fa2Args& a) {
    using Kernel = EsimdFa2Attn128Kernel<H_WG, BK, GRF, OPT>;
    const size_t blocks = size_t((a.M + Kernel::BQ - 1) / Kernel::BQ);
    ::b70::prof_emit(q.parallel_for(
        sycl::nd_range<2>({blocks * H_WG, size_t(a.n_heads / H_WG)}, {size_t(H_WG), 1}), Kernel{a}));
}

// False: nothing was submitted, take launch_gqa_attn_impl. The queue is in order.
[[nodiscard]] inline bool try_launch_fa2_128(sycl::queue& q, const Fa2Args& a, int head_dim) {
    if (!q.is_in_order() || !fa2_128_ok(a, head_dim)) return false;
    // H_WG=8 measured slightly faster than H_WG=16 across P2048/P4096 (8.987 vs 9.014 ms) and covers TP=1/2/4.
    submit_fa2_128<8, kFa2Bk, kFa2Grf>(q, a);
    return true;
}

} // namespace b70::muse
#endif
