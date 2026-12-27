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
// Lossy like the kernel it replaces: Q and P are rounded to FP16 and the sums run in another order. Never for Lossless, which has
// EsimdFa2Attn128ExactKernel below.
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
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <type_traits>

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

// ---------------------------------------------------------------------------------------------------------------------
// Wave 2M: the bits of GqaFlashAttnExtXmxKernel<false, 128, 4>, for the Lossless FP16 cache. The order of every rounding is that kernel's:
//   S     two chains of four DPAS over dimensions 0-63 and 64-127, added at the end, then times scale
//   P     FP32 online softmax over 32 keys at a time, rounded to FP16 for the products
//   O     rescaled by alpha, then P[0:16] . V[0:16] and P[16:32] . V[16:32]
// What differs between ESIMD and SIMT code and has to be asked for: denormals (ESIMD flushes them by default), exp (es::exp is one
// math.exp of x log2 e, sycl::exp reduces the range first) and 1 / x (the ESIMD operator is math.inv, SIMT code divides as IEEE 754 says).
// Q and one partial score wait in SLM that belongs to one thread, so there is no barrier. That leaves of 128 registers: O 64, S 8 x 32
// FP32 = 16, two K or V tiles 16, P 8. A block stored to SLM is read back whole: IGC of oneAPI 2026.3 forwards a 512-byte store to a
// 64-byte load as its first 8 bytes.
// ---------------------------------------------------------------------------------------------------------------------
namespace fa2_exact {
// sycl::exp(float) as IGC builds it for -fp-model=precise, on N lanes. test_muse_2m_fa2_exact_gpu.cpp compares all 2^32 arguments.
template <int N>
ESIMD_INLINE sycl::ext::intel::esimd::simd<float, N> exp(sycl::ext::intel::esimd::simd<float, N> x) SYCL_ESIMD_FUNCTION {
    namespace es = sycl::ext::intel::esimd;
    namespace esx = sycl::ext::intel::experimental::esimd;
    const es::simd<float, N> c1 = -0x1.62e4p-1f, c2 = -0x1.7f7d1cp-20f;   // -ln 2 in two parts
    const es::simd<float, N> n = es::rndz<float, N>(es::simd<float, N>(x * kLog2e));
    es::simd<float, N> f = esx::fma(n, c1, x);
    f = esx::fma(n, c2, f);
    es::simd<float, N> y = es::exp2(n) * es::exp2(es::simd<float, N>(f * kLog2e));
    y.merge(0.0f, x < -105.0f);
    y.merge(std::numeric_limits<float>::infinity(), x > 105.0f);
    return y;
}
} // namespace fa2_exact

struct EsimdFa2Attn128ExactKernel {
    static constexpr int HD = 128, BQ = 8, BK = 32, H_WG = 8, DT = HD / 16;
    static constexpr int IN_FLIGHT = 2;   // K or V tiles loaded ahead of their products. 4 measured no better, 1 slower
    static constexpr uint32_t Q_TILE = BQ * 16 * sizeof(sycl::half), S_TILE = BQ * 16 * sizeof(float);
    static constexpr uint32_t SLM_THREAD_BYTES = DT * Q_TILE + S_TILE;   // Q, and one partial score
    Fa2Args a;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        namespace ix = sycl::ext::intel::experimental;
        return sycl::ext::oneapi::experimental::properties{
            ix::grf_size<128>, sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    // What fp_control<round_to_nearest | denorm_allow> would add. oneAPI 2026.3 refuses that property on every kernel
    // (kernel_launch_helper.hpp defaults IsESIMDKernel=false), so this sets the attribute behind it.
    [[__sycl_detail__::add_ir_attributes_function(
        "sycl-floating-point-control",
        sycl::ext::intel::experimental::fp_mode::round_to_nearest | sycl::ext::intel::experimental::fp_mode::denorm_allow)]]
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        using hf = sycl::half;
        constexpr float kLowest = -std::numeric_limits<float>::max();
        es::slm_init<H_WG * SLM_THREAD_BYTES>();

        // Reverse causal order: the longest query blocks launch first.
        const int blocks = (a.M + BQ - 1) / BQ;
        const int m0 = (blocks - 1 - int(it.get_group(0))) * BQ;
        const int tid = int(it.get_local_id(0));
        const int qh = int(it.get_group(1)) * H_WG + tid;
        const int kvh = qh / (a.n_heads / a.n_kv_heads);
        const uint32_t slm_q = uint32_t(tid) * SLM_THREAD_BYTES, slm_s = slm_q + DT * Q_TILE;

        // Row r sees keys lo[r] .. hi[r]. Rows past M see none, read as zero and are not written: they lie outside the surface.
        const es::simd<int32_t, BQ> rows(0, 1);
        es::simd<int32_t, BQ> hi = rows + (a.pos0 + m0);
        es::simd<int32_t, BQ> lo = 0;
        if (a.swa_window > 0) lo = es::max<int32_t>(es::simd<int32_t, BQ>(hi + 1 - a.swa_window), lo);
        const int min_k = lo[0], max_k = a.pos0 + std::min(m0 + BQ, a.M) - 1;
        hi.merge(es::simd<int32_t, BQ>(-1), rows >= a.M - m0);

        const unsigned q_pitch = unsigned(a.n_heads * HD) * unsigned(sizeof(float)) - 1u;
        const unsigned kv_pitch = unsigned(a.n_kv_heads * HD) * unsigned(sizeof(hf)) - 1u;
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt)
            es::slm_block_store<hf, BQ * 16>(slm_q + dt * Q_TILE, es::convert<hf>(es::simd<float, BQ * 16>(esx::lsc_load_2d<float, 16, BQ>(
                a.Q + size_t(qh) * HD, q_pitch, unsigned(a.M - 1), q_pitch, dt * 16, m0))));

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
        es::simd<float, BQ> top = -1.0e38f, sum = 0.0f;
        const uint32_t nothing = uint32_t(a.M < 0);   // 0 from runtime arg (M > 0 checked), prevents launch-geometry folding
        const es::simd<int32_t, BK> columns(0, 1);

        #pragma unroll 1
        for (int k0 = min_k; k0 <= max_k; k0 += BK) {
            // The eight heads of a group read the same K and V: each thread fetches one 64-byte column of the next tile for all.
            if (const int next = k0 + BK; next <= max_k)
                esx::lsc_prefetch_2d<uint32_t, 16, BK, 1, es::cache_hint::cached, es::cache_hint::cached>(
                    tid < 4 ? k_base : reinterpret_cast<const uint32_t*>(v_base), kv_pitch, unsigned(max_k), kv_pitch, (tid & 3) * 16, next);

            es::simd<float, BQ * 16> s[2];
            #pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    s[kt] = 0.0f;
                    #pragma unroll
                    for (int d0 = half * DT / 2; d0 < (half + 1) * DT / 2; d0 += IN_FLIGHT) {
                        es::simd<hf, 256> b[IN_FLIGHT];
                        #pragma unroll
                        for (int j = 0; j < IN_FLIGHT; ++j) b[j] = load_k(k0 + kt * 16, d0 + j);
                        #pragma unroll
                        for (int j = 0; j < IN_FLIGHT; ++j) {
                            es::simd<hf, BQ * 16> q = es::slm_block_load<hf, BQ * 16>(slm_q + (d0 + j) * Q_TILE);
                            s[kt] = xmx::dpas<8, BQ, float>(s[kt], b[j], q);
                        }
                    }
                    if (half == 0) es::slm_block_store<float, BQ * 16>(slm_s, s[kt]);
                }
                s[kt] = es::slm_block_load<float, BQ * 16>(slm_s) + s[kt];
            }

            // Online softmax. A row without a key in this tile keeps its maximum and sum, and P is zero there.
            const es::simd<int32_t, BK> keys = columns + k0;
            const es::simd_mask<BQ> had = sum > 0.0f, sees = (lo < k0 + BK) & (hi >= k0) & (lo <= hi);
            es::simd<hf, BQ * 16> p[2];
            es::simd<float, BQ> new_top, mass;
            #pragma unroll
            for (int r = 0; r < BQ; ++r) {
                es::simd<float, BK> x;
                #pragma unroll
                for (int kt = 0; kt < 2; ++kt) x.template select<16, 1>(kt * 16) = s[kt].template select<16, 1>(r * 16);
                x *= a.scale;
                const int32_t first = lo[r], last = hi[r];
                const es::simd_mask<BK> off = (keys < first) | (keys > last);
                x.merge(kLowest, off);
                float t = es::hmax<float>(es::max<float>(es::simd<float, 16>(x.template select<16, 1>(0)),
                                                         es::simd<float, 16>(x.template select<16, 1>(16))));
                const float ms = top[r], se = sum[r];
                if (se > 0.0f && ms > t) t = ms;
                es::simd<float, BK> e = fa2_exact::exp<BK>(es::simd<float, BK>(x - t));
                e.merge(0.0f, off);
                new_top[r] = t;
                mass[r] = es::reduce<float>(es::simd<float, 16>(e.template select<16, 1>(0) + e.template select<16, 1>(16)), std::plus<>{});
                #pragma unroll
                for (int kt = 0; kt < 2; ++kt)
                    p[kt].template select<16, 1>(r * 16) = es::convert<hf>(es::simd<float, 16>(e.template select<16, 1>(kt * 16)));
            }
            es::simd<float, BQ> alpha = fa2_exact::exp<BQ>(es::simd<float, BQ>(top - new_top));
            alpha.merge(0.0f, !had);
            alpha.merge(1.0f, !sees);
            top.merge(new_top, sees);
            // The product is rounded before the addition. The ESIMD back end fuses the two in spite of -ffp-contract=off, and
            // does not when it cannot know the bits of the product.
            es::simd<float, BQ> kept = sum * alpha;
            kept.template bit_cast_view<uint32_t>() |= nothing;
            sum.merge(kept + mass, sees);
            if ((alpha != 1.0f).any()) {   // rare once the largest score is found; times 1 changes no bit
                #pragma unroll
                for (int r = 0; r < BQ; ++r) {
                    const float f = alpha[r];
                    #pragma unroll
                    for (int dt = 0; dt < DT; ++dt) acc[dt].template select<16, 1>(r * 16) *= f;
                }
            }

            #pragma unroll
            for (int kt = 0; kt < 2; ++kt) {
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

        const es::simd<float, BQ> one = 1.0f;
        es::simd<float, BQ> denom = sum;
        denom.merge(one, !(sum > 0.0f));
        es::simd<float, BQ> inv = es::div_ieee(one, denom);
        inv.merge(0.0f, !(sum > 0.0f));
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            #pragma unroll
            for (int r = 0; r < BQ; ++r) {
                const float f = inv[r];
                acc[dt].template select<16, 1>(r * 16) *= f;
            }
            esx::lsc_store_2d<float, 16, BQ>(a.out + size_t(qh) * HD, q_pitch, unsigned(a.M - 1), q_pitch, dt * 16, m0, acc[dt]);
        }
    }
};

inline bool fa2_128_exact_ok(const float* Q, const sycl::half* k_f16, const sycl::half* v_f16,
                             float* out, int M, int pos0, int n_heads, int n_kv_heads, int swa_window) noexcept {
    const auto aligned = [](const void* p) { return p && (reinterpret_cast<uintptr_t>(p) & 63u) == 0; };
    constexpr int64_t kSide = int64_t(1) << 24;
    if (M <= 0 || pos0 < 0 || n_heads <= 0 || n_kv_heads <= 0 || swa_window < 0 || n_heads % n_kv_heads != 0 ||
        (n_heads / n_kv_heads) % EsimdFa2Attn128ExactKernel::H_WG != 0)
        return false;
    // Bounds of the 2D surfaces also make every signed index, pitch and allocation-size calculation below non-overflowing.
    if (int64_t(pos0) + M > kSide - 64 || int64_t(n_heads) * 128 * int64_t(sizeof(float)) > kSide ||
        int64_t(n_kv_heads) * 128 * int64_t(sizeof(sycl::half)) > kSide)
        return false;
    return aligned(Q) && aligned(k_f16) && aligned(v_f16) && aligned(out);
}

// False: nothing was submitted, take launch_gqa_attn_impl<false>. The queue is in order. Any M gives the bits of the kernel above; the
// caller has to know that the dispatcher would have run that one, see fa2_128_exact_policy_enabled(). The launch is in the profile already.
[[nodiscard]] inline bool try_launch_fa2_128_exact(
    sycl::queue& q, const float* Q, const sycl::half* k_f16, const sycl::half* v_f16,
    float* out, int M, int pos0, int n_heads, int n_kv_heads, int swa_window,
    float scale, sycl::event* ev = nullptr) {
    if (!q.is_in_order() || !fa2_128_exact_ok(Q, k_f16, v_f16, out, M, pos0, n_heads, n_kv_heads, swa_window)) return false;
    const Fa2Args a{Q, k_f16, v_f16, out, M, pos0, n_heads, n_kv_heads, swa_window, scale};
    using Kernel = EsimdFa2Attn128ExactKernel;
    const size_t blocks = (size_t(M) + Kernel::BQ - 1) / Kernel::BQ;
    sycl::event e = ::b70::prof_emit(q.parallel_for(
        sycl::nd_range<2>({blocks * Kernel::H_WG, size_t(n_heads / Kernel::H_WG)}, {size_t(Kernel::H_WG), 1}), Kernel{a}));
    if (ev) *ev = e;
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// Wave 2K: the same on a Q8_0 cache (launch_kv_write_q8): int8 values at [position][K/V head][128], and one FP16 scale per 32 of them
// at [position][K/V head][4]. The values come as 2D blocks, as above. The rows of the scales are 8 or 16 bytes, less than the 64
// that a 2D block needs, so they come with one gather of 16 keys whose mask leaves out the keys behind the last one.
//   K, V   value * scale in FP16, rounded once, as the FP16 cache would hold them. A scale from 512 on (or Inf, NaN) can leave FP16:
//          a tile of 16 keys with one of those takes k_cold or v_cold, which read the keys one by one and work in FP32.
// 128 registers: Q 32 + O 64 + S 8 + the tile 8 = 112, as with FP16. Little else fits before it spills: the check is made once per tile,
// not once per 32 dimensions, the int8 values come in two halves of 2 registers, and they are scaled while they are converted.
// ---------------------------------------------------------------------------------------------------------------------
namespace q8kv {
// The scales of keys k0 .. k0 + 15, [key][4]; 0 for keys above max_k, which are not read. base on 8 bytes, row in bytes.
ESIMD_INLINE sycl::ext::intel::esimd::simd<sycl::half, 64> scales(const sycl::half* base, uint32_t row, int k0, int max_k) SYCL_ESIMD_FUNCTION {
    namespace es = sycl::ext::intel::esimd;
    const es::simd<uint32_t, 16> key(0u, 1u);
    const es::simd<uint32_t, 16> at = key * row;
    const es::simd<uint64_t, 16> none = 0;
    const es::simd_mask<16> in = es::simd<int32_t, 16>(key) <= max_k - k0;
    const size_t safe_k0 = k0 > max_k ? 0u : size_t(k0);
    const auto* p = reinterpret_cast<const uint64_t*>(reinterpret_cast<const uint8_t*>(base) + safe_k0 * row);
    es::simd<uint64_t, 16> w = es::gather<uint64_t, 16>(p, at, in, none);
    return w.template bit_cast_view<sycl::half>().read();
}
// The same with a load per key.
ESIMD_INLINE sycl::ext::intel::esimd::simd<sycl::half, 64> scales_by_key(const sycl::half* base, uint32_t row, int k0, int max_k) SYCL_ESIMD_FUNCTION {
    namespace es = sycl::ext::intel::esimd;
    es::simd<sycl::half, 64> w = 0.0f;
    #pragma unroll
    for (int k = 0; k < 16; ++k)
        if (k0 + k <= max_k)
            w.template select<4, 1>(k * 4) = es::block_load<sycl::half, 4>(base + size_t(k0 + k) * (row / 2), es::properties{es::alignment<8>});
    return w;
}
// Some scale times -128 is not finite in FP16: 512 and more, Inf and NaN. 511.75 * 128 is the largest finite value.
ESIMD_INLINE bool needs_fp32(sycl::ext::intel::esimd::simd<sycl::half, 64> scale) SYCL_ESIMD_FUNCTION {
    const sycl::ext::intel::esimd::simd<uint16_t, 64> bits = scale.template bit_cast_view<uint16_t>();
    return ((bits & uint16_t(0x7fffu)) >= uint16_t(0x6000u)).any();
}
// 16 keys x 16 dimensions for the K products, [dimension / 2][key][2], times the scales of the keys. pitch: bytes - 1, last: the last row.
ESIMD_INLINE sycl::ext::intel::esimd::simd<sycl::half, 256> k_tile(const uint32_t* base, unsigned pitch, unsigned last, int key, int dt,
                                                                   sycl::ext::intel::esimd::simd<sycl::half, 16> by_key) SYCL_ESIMD_FUNCTION {
    namespace es = sycl::ext::intel::esimd;
    es::simd<sycl::half, 256> b;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        es::simd<uint32_t, 32> w = sycl::ext::intel::experimental::esimd::lsc_load_2d<uint32_t, 2, 16, 1, true, false>(base, pitch, last, pitch, dt * 4 + h * 2, key);
        auto x = w.template bit_cast_view<int8_t>();
        #pragma unroll
        for (int p = 0; p < 4; ++p)
            #pragma unroll
            for (int e = 0; e < 2; ++e)
                b.template select<16, 2>((h * 4 + p) * 32 + e) =
                    es::convert<sycl::half>(es::simd<int8_t, 16>(x.template select<16, 4>((p >> 1) * 64 + (p & 1) * 2 + e))) * by_key;
    }
    return b;
}
// 16 keys x 16 dimensions for the V products, [key / 2][dimension][2], times the scales of the keys.
ESIMD_INLINE sycl::ext::intel::esimd::simd<sycl::half, 256> v_tile(const int8_t* base, unsigned pitch, unsigned last, int key, int dt,
                                                                   sycl::ext::intel::esimd::simd<sycl::half, 16> by_key) SYCL_ESIMD_FUNCTION {
    namespace es = sycl::ext::intel::esimd;
    es::simd<sycl::half, 256> b;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        es::simd<int8_t, 128> x = sycl::ext::intel::experimental::esimd::lsc_load_2d<int8_t, 16, 8, 1, false, false>(base, pitch, last, pitch, dt * 16, key + h * 8);
        #pragma unroll
        for (int k = 0; k < 8; ++k)
            b.template select<16, 2>((h * 8 + k) / 2 * 32 + k % 2) =
                es::convert<sycl::half>(es::simd<int8_t, 16>(x.template select<16, 1>(k * 16))) * sycl::half(by_key[h * 8 + k]);
    }
    return b;
}
// s[row][key] += q[row] . value * scale in FP32 for the keys up to last. A key that a row does not see may hold anything: the mask comes later.
ESIMD_INLINE void k_cold(sycl::ext::intel::esimd::simd<float, 128>& s, sycl::ext::intel::esimd::simd<sycl::half, 128> (&q)[8], const int8_t* base,
                         unsigned pitch, const sycl::half* sc, uint32_t sc_row, int last, int key) SYCL_ESIMD_FUNCTION {
    namespace es = sycl::ext::intel::esimd;
    #pragma unroll 1
    for (int k = 0; k < 16 && key + k <= last; ++k) {
        const size_t at = size_t(key + k);
        es::simd<sycl::half, 4> scale = es::block_load<sycl::half, 4>(sc + at * (sc_row / 2), es::properties{es::alignment<8>});
        const es::simd<uint16_t, 4> sbits = scale.template bit_cast_view<uint16_t>();
        es::simd<int8_t, 128> x = es::block_load<int8_t, 128>(base + at * (size_t(pitch) + 1u), es::properties{es::alignment<64>});
        es::simd<float, 8> dot = 0.0f;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const sycl::half sh = sycl::half(scale[dt >> 1]);
            const bool safe = (uint16_t(sbits[dt >> 1]) & uint16_t(0x7fffu)) < uint16_t(0x6000u);
            const es::simd<int8_t, 16> xi = x.template select<16, 1>(dt * 16);
            // Match the fast path's FP16 rounding for safe keys so an invisible oversized key cannot alter visible rows.
            const es::simd<float, 16> y = safe ? es::convert<float>(es::simd<sycl::half, 16>(es::convert<sycl::half>(xi) * sh))
                                               : es::convert<float>(xi) * float(sh);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const es::simd<float, 16> z = es::convert<float>(es::simd<sycl::half, 16>(q[dt].template select<16, 1>(r * 16))) * y;
                dot[r] += es::reduce<float>(z, std::plus<>{});
            }
        }
        const es::simd_mask<16> here = es::simd<int32_t, 16>(0, 1) == k;
        #pragma unroll
        for (int r = 0; r < 8; ++r) s.template select<16, 1>(r * 16).merge(es::simd<float, 16>(float(dot[r])), here);
    }
}
// acc[dimension / 16][row] += p[row][key] * value * scale in FP32, for the keys that the row sees and no others: a masked key may hold
// anything. p is used up.
ESIMD_INLINE void v_cold(sycl::ext::intel::esimd::simd<float, 128> (&acc)[8], sycl::ext::intel::esimd::simd<sycl::half, 128>& p,
                         sycl::ext::intel::esimd::simd<uint32_t, 8> see, const int8_t* base, unsigned pitch, const sycl::half* sc, uint32_t sc_row,
                         int last, int key) SYCL_ESIMD_FUNCTION {
    namespace es = sycl::ext::intel::esimd;
    #pragma unroll 1
    for (int k = 0; k < 16 && key + k <= last; ++k) {
        const size_t at = size_t(key + k);
        es::simd<sycl::half, 4> scale = es::block_load<sycl::half, 4>(sc + at * (sc_row / 2), es::properties{es::alignment<8>});
        const es::simd<uint16_t, 4> sbits = scale.template bit_cast_view<uint16_t>();
        es::simd<int8_t, 128> x = es::block_load<int8_t, 128>(base + at * (size_t(pitch) + 1u), es::properties{es::alignment<64>});
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if ((uint32_t(see[r]) >> k) & 1u) {
                const float w = float(sycl::half(p[r * 16]));
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) {
                    const sycl::half sh = sycl::half(scale[dt >> 1]);
                    const bool safe = (uint16_t(sbits[dt >> 1]) & uint16_t(0x7fffu)) < uint16_t(0x6000u);
                    const es::simd<int8_t, 16> xi = x.template select<16, 1>(dt * 16);
                    // Match the fast path's FP16 rounding for safe keys so an invisible oversized key cannot alter visible rows.
                    const es::simd<float, 16> y = safe ? es::convert<float>(es::simd<sycl::half, 16>(es::convert<sycl::half>(xi) * sh))
                                                       : es::convert<float>(xi) * float(sh);
                    acc[dt].template select<16, 1>(r * 16) += y * w;
                }
            }
            p.template select<15, 1>(r * 16) = es::simd<sycl::half, 15>(p.template select<15, 1>(r * 16 + 1));
        }
    }
}
} // namespace q8kv

// Flat: IGC then sees every pointer as one.
struct Fa2Q8Args {
    const float* Q;                  // [M, n_heads, 128]
    const int8_t *K, *V;             // [position, n_kv_heads, 128]
    const sycl::half *Ksc, *Vsc;     // [position, n_kv_heads, 4]
    float* out;                      // [M, n_heads, 128]
    int M, pos0, n_heads, n_kv_heads, swa_window;
    float scale;
};

// BY_KEY: the scales with a load per key instead of one gather.
inline constexpr int kQ8ByKey = 1;

template <int H_WG, int BQ = 8, int GRF = 128, int OPT = 0>
struct EsimdFa2Attn128Q8Kernel {
    static constexpr int HD = 128, BK = 16, DT = HD / 16;
    static_assert((H_WG == 8 || H_WG == 16) && BQ == 8 && GRF == 128);
    Fa2Q8Args a;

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

        // Row r sees keys lo[r] .. hi[r]. Rows past M see none, read as zero and are not written: they lie outside the surface.
        const es::simd<int32_t, BQ> rows(0, 1);
        es::simd<int32_t, BQ> hi = rows + (a.pos0 + m0);
        es::simd<int32_t, BQ> lo = 0;
        if (a.swa_window > 0) lo = es::max<int32_t>(es::simd<int32_t, BQ>(hi + 1 - a.swa_window), lo);
        const int min_k = lo[0], max_k = a.pos0 + std::min(m0 + BQ, a.M) - 1;
        hi.merge(es::simd<int32_t, BQ>(-1), rows >= a.M - m0);

        const unsigned q_pitch = unsigned(a.n_heads * HD) * unsigned(sizeof(float)) - 1u;
        const unsigned kv_pitch = unsigned(a.n_kv_heads * HD) - 1u;
        const uint32_t sc_row = uint32_t(a.n_kv_heads) * 8u;
        es::simd<hf, 128> q[DT];
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt)
            q[dt] = es::convert<hf>(es::simd<float, 128>(esx::lsc_load_2d<float, 16, 8>(
                a.Q + size_t(qh) * HD, q_pitch, unsigned(a.M - 1), q_pitch, dt * 16, m0)));

        const auto* k_base = reinterpret_cast<const uint32_t*>(a.K + size_t(kvh) * HD);
        const int8_t* v_base = a.V + size_t(kvh) * HD;
        const hf *ks_base = a.Ksc + size_t(kvh) * 4, *vs_base = a.Vsc + size_t(kvh) * 4;
        const auto load_scales = [&](const hf* p, int k0) SYCL_ESIMD_FUNCTION {
            if constexpr ((OPT & kQ8ByKey) != 0) return q8kv::scales_by_key(p, sc_row, k0, max_k);
            else return q8kv::scales(p, sc_row, k0, max_k);
        };

        es::simd<float, 128> acc[DT];
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) acc[dt] = 0.0f;
        es::simd<float, BQ> top = kNone, sum = 0.0f;   // the maximum in units of ln 2
        const float scale = a.scale * kLog2e;

        #pragma unroll 1
        for (int k0 = min_k; k0 <= max_k; k0 += BK) {
            es::simd<float, 128> s = 0.0f;
            {
                es::simd<hf, 64> sc = load_scales(ks_base, k0);
                if (!q8kv::needs_fp32(sc)) [[likely]] {
                    #pragma unroll
                    for (int dt = 0; dt < DT; ++dt)
                        s = xmx::dpas<8, 8, float>(s, q8kv::k_tile(k_base, kv_pitch, unsigned(max_k), k0, dt, sc.template select<16, 4>(dt >> 1)), q[dt]);
                } else {
                    q8kv::k_cold(s, q, reinterpret_cast<const int8_t*>(k_base), kv_pitch, ks_base, sc_row, max_k, k0);
                }
            }

            // One bit per key that a row sees.
            const es::simd<int32_t, BQ> zero = 0, most = BK;
            const es::simd<int32_t, BQ> skip = es::min<int32_t>(es::max<int32_t>(es::simd<int32_t, BQ>(lo - k0), zero), most);
            const es::simd<int32_t, BQ> count = es::min<int32_t>(es::max<int32_t>(es::simd<int32_t, BQ>(hi - k0 + 1), zero), most);
            es::simd<uint32_t, BQ> see = es::simd<uint32_t, BQ>(1u) << es::simd<uint32_t, BQ>(count);
            see -= 1u;
            see &= es::simd<uint32_t, BQ>(0xffffu) << es::simd<uint32_t, BQ>(skip);

            // Online softmax. A row without a key in this tile keeps its maximum and sum, and P is zero there. Whether a key
            // counts depends on its position alone.
            es::simd<hf, 128> p;
            es::simd<float, BQ> new_top, mass;
            #pragma unroll
            for (int r = 0; r < BQ; ++r) {
                const es::simd_mask<16> off = es::unpack_mask<16>(~uint32_t(see[r]));
                es::simd<float, 16> x = s.template select<16, 1>(r * 16) * scale;
                x.merge(kNone, off);
                const float t = std::max(float(top[r]), es::hmax<float>(x));
                es::simd<float, 16> e = es::exp2(es::simd<float, 16>(x - t));
                e.merge(0.0f, off);
                new_top[r] = t;
                mass[r] = es::reduce<float>(e, std::plus<>{});
                p.template select<16, 1>(r * 16) = es::convert<hf>(e);
            }
            const es::simd<float, BQ> alpha = es::exp2(es::simd<float, BQ>(top - new_top));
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

            es::simd<hf, 64> sc = load_scales(vs_base, k0);
            if (!q8kv::needs_fp32(sc)) [[likely]] {
                #pragma unroll
                for (int dt = 0; dt < DT; ++dt)
                    acc[dt] = xmx::dpas<8, 8, float>(acc[dt], q8kv::v_tile(v_base, kv_pitch, unsigned(max_k), k0, dt, sc.template select<16, 4>(dt >> 1)), p);
            } else {
                q8kv::v_cold(acc, p, see, v_base, kv_pitch, vs_base, sc_row, max_k, k0);
            }
        }

        #pragma unroll
        for (int r = 0; r < BQ; ++r) {
            const float v = sum[r], f = v != v ? v : v > 0.0f ? 1.0f / v : 0.0f;
            #pragma unroll
            for (int dt = 0; dt < DT; ++dt) acc[dt].template select<16, 1>(r * 16) *= f;
        }
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt)
            esx::lsc_store_2d<float, 16, 8>(a.out + size_t(qh) * HD, q_pitch, unsigned(a.M - 1), q_pitch, dt * 16, m0, acc[dt]);
    }
};

// Host checks only, as fa2_128_ok. The scales are read as 8 bytes per key and head.
inline bool fa2_128_q8_ok(const Fa2Q8Args& a, int head_dim) noexcept {
    const auto aligned = [](const void* p, uintptr_t n) { return p && reinterpret_cast<uintptr_t>(p) % n == 0; };
    constexpr int64_t kSide = int64_t(1) << 24;
    if (head_dim != 128 || a.M < kFa2MinRows || a.pos0 < 0 || a.swa_window < 0 || a.n_kv_heads < 1 || a.n_heads < 1 ||
        a.n_heads % a.n_kv_heads || (a.n_heads / a.n_kv_heads) % 8)
        return false;
    if (int64_t(a.pos0) + a.M > kSide - 64 || int64_t(a.n_heads) * 128 * int64_t(sizeof(float)) > kSide || int64_t(a.n_kv_heads) * 128 > kSide)
        return false;
    return aligned(a.Q, 64) && aligned(a.K, 64) && aligned(a.V, 64) && aligned(a.out, 64) && aligned(a.Ksc, 8) && aligned(a.Vsc, 8);
}

// The arguments must have passed fa2_128_q8_ok, and n_heads / n_kv_heads must be a multiple of H_WG.
template <int H_WG, int BQ = 8, int GRF = 128, int OPT = 0>
inline void submit_fa2_128_q8(sycl::queue& q, const Fa2Q8Args& a) {
    const size_t blocks = size_t((a.M + BQ - 1) / BQ);
    ::b70::prof_emit(q.parallel_for(sycl::nd_range<2>({blocks * H_WG, size_t(a.n_heads / H_WG)}, {size_t(H_WG), 1}),
                                    EsimdFa2Attn128Q8Kernel<H_WG, BQ, GRF, OPT>{a}));
}

// False: nothing was submitted, take launch_gqa_attn_impl<true>. The queue is in order.
[[nodiscard]] inline bool try_launch_fa2_128_q8(sycl::queue& q, const Fa2Q8Args& a, int head_dim) {
    if (!q.is_in_order() || !fa2_128_q8_ok(a, head_dim)) return false;
    submit_fa2_128_q8<8>(q, a);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// Wave 2P: the same on the int8 values themselves, 32 keys at a time. B70_MUSE_Q8_KV_S8_DPAS=0 keeps Wave 2K above.
//   Q x K   A = Q as 16-bit codes, a signed high and an unsigned low byte, [row][32 dims], one step per row and 32 dimensions; B = K, one
//           transposed D32 load of 16 keys x 32 dims, [dim / 4][key][4]. ((A_hi . B) << 8) + A_lo . B is exact in s32: 32 * 128 * 32512 < 2^27.
//   P x V   A = weight * |scale of V| as uint8, [row][32 keys], one step per row and group; B = V, one VNNI D8 load of 32 keys x 16 dims,
//           [key / 4][dim][4]. |sum| <= 32 * 255 * 128 < 2^20, so one DPAS does and s32 to FP32 is exact.
// Q has two DPAS because an error of a score grows with the scale of the scores and lands in an exponent; one of a weight does neither.
// The 8 bits of P are lossy next to the 11 of Wave 2K; K and V are used as stored.
// The scales of K multiply the s32 scores, so they are not rounded to FP16 and any finite one will do.
//   P       is relative to the largest weight of the row in the tile, not in the whole run: with one step for all, thousands of small
//           weights of a long context would round to 0 while the sum still counted them.
//   0 ULP   nothing that a row does not see may move its bits. So each row takes its step from its own products, where the keys that it does
//           not see are 0, and no choice for all eight rows changes the result of one: see the negative scales of V in tile().
//   Inf, NaN of a scale: of K the score is NaN; of V the key counts as 0 here and v_not_finite adds it in FP32 to the rows that see it.
// SLM: the codes of Q only, 2048 bytes that belong to one thread, so there is no barrier. 64 threads of them are the 128 KiB of an Xe core:
// more per thread would leave threads idle. A block is read back with the size and offset it was stored with, never in part.
// 128 registers. Kept: O 64, steps of Q 2, top and sum 1, see 1, addresses and masks about 4 = 72. On top of it,
//   K        S of the first 16 keys 8, S 8, scales 2, K 8, products 8, one half of the codes of Q 4 = 110
//   softmax  S 16, P 8, a row and its exp2 4, maxima and sums 1 = 101
//   V        P 8, scales 4, codes 4, steps 2, then a key factor 2 and one row in FP32 2 = 94, or V 8 and products 8 = 106
// These are counts by hand. An array of simd stays in registers only if every index is a constant after unrolling.
// ---------------------------------------------------------------------------------------------------------------------
namespace q8s8 {
inline constexpr int kKeys = 32, kGroups = 4;                  // keys per tile, groups of 32 dimensions
inline constexpr uint32_t kQHalf = 8 * 32;                     // SLM of a thread: the codes of Q, [group][high, low][row][32]
inline constexpr uint32_t kThreadSlm = kGroups * 2 * kQHalf;
static_assert(kThreadSlm == 2048);
inline constexpr float kQ15 = 32512.0f;                        // 127 * 256
inline constexpr float kMagic = 12582912.0f;                   // 1.5 * 2^23: the low 16 bits of x + kMagic are the integer next to x
inline constexpr float kTiny = 1e-30f;                         // kQ15 / kTiny is finite
inline constexpr float kNone = std::numeric_limits<float>::lowest();
inline constexpr uint16_t kNotFinite = 0x7c00;                 // the magnitude of an FP16 value from here on is Inf or NaN

// high * 256 + low of 32 values that had kMagic added.
ESIMD_INLINE void split(sycl::ext::intel::esimd::simd<float, 32> x, int r, sycl::ext::intel::esimd::simd<int8_t, 256>& high,
                        sycl::ext::intel::esimd::simd<uint8_t, 256>& low) SYCL_ESIMD_FUNCTION {
    namespace es = sycl::ext::intel::esimd;
    es::simd<uint16_t, 32> w = x.template bit_cast_view<uint16_t>().template select<32, 2>(0);
    low.template select<32, 1>(r * 32) = w.template bit_cast_view<uint8_t>().template select<32, 2>(0);
    high.template select<32, 1>(r * 32) = w.template bit_cast_view<int8_t>().template select<32, 2>(1);
}

// The steps of eight rows of Q, with the scale of the scores in them.
struct QSteps {
    sycl::ext::intel::esimd::simd<float, 8> step[kGroups];     // [group][row]
};

// The codes of eight rows of Q to SLM. Rows from the end of the surface on read as zero: codes and steps of 0. A group with Inf or NaN has a
// NaN step. scale: with log2 e in it. Nothing else is live yet, so the groups may overlap.
ESIMD_INLINE QSteps store_q(const float* base, unsigned pitch, unsigned last, int m0, uint32_t slm, float scale) SYCL_ESIMD_FUNCTION {
    namespace es = sycl::ext::intel::esimd;
    namespace esx = sycl::ext::intel::experimental::esimd;
    QSteps out;
    #pragma unroll
    for (int g = 0; g < kGroups; ++g) {
        es::simd<float, 128> v[2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) v[j] = esx::lsc_load_2d<float, 16, 8>(base, pitch, last, pitch, g * 32 + j * 16, m0);
        es::simd<int8_t, 256> high;
        es::simd<uint8_t, 256> low;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            es::simd<float, 32> x;
            #pragma unroll
            for (int j = 0; j < 2; ++j) x.template select<16, 1>(j * 16) = v[j].template select<16, 1>(r * 16);
            const es::simd<float, 32> mag = es::abs(x);
            const es::simd_mask<32> finite = mag <= std::numeric_limits<float>::max();
            const bool ok = finite.all();
            const float most = ok ? es::hmax<float>(mag) : 0.0f;
            const bool live = most > kTiny;
            out.step[g][r] = !ok ? std::numeric_limits<float>::quiet_NaN() : live ? (most * (1.0f / kQ15)) * scale : 0.0f;
            x = x * (live ? kQ15 / most : 0.0f) + kMagic;
            split(x, r, high, low);
        }
        es::slm_block_store<int8_t, 256>(slm + uint32_t(g) * 2u * kQHalf, high);
        es::slm_block_store<uint8_t, 256>(slm + uint32_t(g) * 2u * kQHalf + kQHalf, low);
    }
    return out;
}

// The scales of keys k0 .. k0 + 15, four FP16 per key; 0 for keys above max_k, which are not read. A row of 8, 16 or 32 bytes (1, 2 or 4
// K/V heads) comes in blocks of 256 bytes at most. Those run up to 24 bytes into key k0 + 16, so that one must exist; else a gather.
ESIMD_INLINE sycl::ext::intel::esimd::simd<uint64_t, 16> scales(const sycl::half* base, uint32_t row, int k0, int max_k) SYCL_ESIMD_FUNCTION {
    namespace es = sycl::ext::intel::esimd;
    if (k0 > max_k) return es::simd<uint64_t, 16>(0);
    constexpr auto al = es::properties{es::alignment<8>};
    const auto* p = reinterpret_cast<const uint64_t*>(reinterpret_cast<const uint8_t*>(base) + size_t(k0) * row);
    es::simd<uint64_t, 16> w;
    if (k0 + 16 <= max_k && row == 16u) {
        es::simd<uint64_t, 32> b = es::block_load<uint64_t, 32>(p, al);
        w = b.template select<16, 2>(0);
    } else if (k0 + 16 <= max_k && row == 8u) {
        w = es::block_load<uint64_t, 16>(p, al);
    } else if (k0 + 16 <= max_k && row == 32u) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            es::simd<uint64_t, 32> b = es::block_load<uint64_t, 32>(p + h * 32, al);
            w.template select<8, 1>(h * 8) = b.template select<8, 4>(0);
        }
    } else {
        es::simd<sycl::half, 64> s = q8kv::scales(base, row, k0, max_k);
        w = s.template bit_cast_view<uint64_t>();
    }
    return w;
}

// Bit k of a row: key k of the tile is in from .. to - 1.
ESIMD_INLINE sycl::ext::intel::esimd::simd<uint32_t, 8> keys_between(sycl::ext::intel::esimd::simd<int32_t, 8> from,
                                                                     sycl::ext::intel::esimd::simd<int32_t, 8> to) SYCL_ESIMD_FUNCTION {
    namespace es = sycl::ext::intel::esimd;
    const es::simd<int32_t, 8> zero = 0, most = kKeys;
    from = es::min<int32_t>(es::max<int32_t>(from, zero), most);
    to = es::min<int32_t>(es::max<int32_t>(to, zero), most);
    // A shift takes the count modulo 32.
    const es::simd<uint32_t, 8> up = es::simd<uint32_t, 8>(from) & 31u, down = es::simd<uint32_t, 8>(most - to) & 31u;
    es::simd<uint32_t, 8> a = es::simd<uint32_t, 8>(0xffffffffu) << up, b = es::simd<uint32_t, 8>(0xffffffffu) >> down;
    a.merge(0u, from == most);
    b.merge(0u, to == zero);
    return a & b;
}

// acc[dimension / 16][row] += p[row][key] * rel[row] * value * scale in FP32, for the scales that are Inf or NaN and the rows that see their key.
// p: [row / 4][row % 4][key].
ESIMD_INLINE void v_not_finite(sycl::ext::intel::esimd::simd<float, 128> (&acc)[8], sycl::ext::intel::esimd::simd<sycl::half, 128> (&p)[2],
                               const sycl::ext::intel::esimd::simd<float, 8>& rel, const sycl::ext::intel::esimd::simd<uint32_t, 8>& see,
                               const int8_t* base, unsigned pitch, const sycl::half* sc, uint32_t sc_row, int last, int k0) SYCL_ESIMD_FUNCTION {
    namespace es = sycl::ext::intel::esimd;
    #pragma unroll 1
    for (int k = 0; k < kKeys && k0 + k <= last; ++k) {
        const size_t at = size_t(k0 + k);
        es::simd<sycl::half, 4> scale = es::block_load<sycl::half, 4>(sc + at * (sc_row / 2), es::properties{es::alignment<8>});
        const es::simd<uint16_t, 4> mag = scale.template bit_cast_view<uint16_t>() & uint16_t(0x7fffu);
        if (!(mag >= kNotFinite).any()) continue;
        es::simd<int8_t, 128> x = es::block_load<int8_t, 128>(base + at * (size_t(pitch) + 1u), es::properties{es::alignment<64>});
        const es::simd_mask<32> here = es::simd<int32_t, 32>(0, 1) == k;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (((uint32_t(see[r]) >> k) & 1u) == 0u) continue;
            es::simd<float, 32> only = 0.0f;
            only.merge(es::convert<float>(es::simd<sycl::half, 32>(p[r >> 2].template select<32, 1>((r & 3) * 32))), here);
            const float w = es::hmax<float>(only) * float(rel[r]);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt)
                if (uint16_t(mag[dt >> 1]) >= kNotFinite)
                    acc[dt].template select<16, 1>(r * 16) +=
                        es::convert<float>(es::simd<int8_t, 16>(x.template select<16, 1>(dt * 16))) * float(sycl::half(scale[dt >> 1])) * w;
        }
    }
}

// What a thread keeps from tile to tile.
struct Run {
    sycl::ext::intel::esimd::simd<float, 128> acc[8];          // [dimension / 16][row][16]
    sycl::ext::intel::esimd::simd<float, 8> top, sum;          // top: the maximum in units of ln 2
};
// One K/V head. pitch: bytes - 1. last: the last row that may be read.
struct Cache {
    const uint32_t* k;
    const int8_t* v;
    const sycl::half *k_sc, *v_sc;
    unsigned pitch;
    uint32_t sc_row;
    int last;
};

// acc[dimension / 16] += z * step, by row.
ESIMD_INLINE void add_rows(sycl::ext::intel::esimd::simd<float, 128>& acc, sycl::ext::intel::esimd::simd<int32_t, 128>& z,
                           const sycl::ext::intel::esimd::simd<float, 8>& step) SYCL_ESIMD_FUNCTION {
    namespace es = sycl::ext::intel::esimd;
    #pragma unroll
    for (int r = 0; r < 8; ++r)
        acc.template select<16, 1>(r * 16) += es::convert<float>(es::simd<int32_t, 16>(z.template select<16, 1>(r * 16))) * float(step[r]);
}

// The scores of keys k0 .. k0 + 15, [row][key], in units of ln 2. The codes of Q are at slm.
ESIMD_INLINE sycl::ext::intel::esimd::simd<float, 128> scores(const QSteps& q_step, uint32_t slm, const Cache& c, int k0) SYCL_ESIMD_FUNCTION {
    namespace es = sycl::ext::intel::esimd;
    namespace esx = sycl::ext::intel::experimental::esimd;
    namespace xmx = sycl::ext::intel::esimd::xmx;
    using hf = sycl::half;
    es::simd<uint64_t, 16> sc = scales(c.k_sc, c.sc_row, k0, c.last);
    {   // Inf would give the scores +-Inf, and -Inf is a weight of 0.
        auto bits = sc.template bit_cast_view<uint16_t>();
        const es::simd<uint16_t, 64> mag = bits & uint16_t(0x7fffu);
        if (es::hmax<uint16_t>(mag) >= kNotFinite) [[unlikely]] {
            es::simd<uint16_t, 64> fixed = bits;
            fixed.merge(uint16_t(0x7e00u), mag == kNotFinite);
            bits = fixed;
        }
    }
    es::simd<float, 128> s = 0.0f;
    #pragma unroll 1
    for (int g = 0; g < kGroups; ++g) {
        es::simd<int32_t, 128> z;
        {
            es::simd<int8_t, 512> b;
            {
                es::simd<uint32_t, 128> w = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(c.k, c.pitch, unsigned(c.last), c.pitch, g * 8, k0);
                b = w.template bit_cast_view<int8_t>().read();
            }
            const uint32_t at = slm + uint32_t(g) * 2u * kQHalf;
            {
                const es::simd<int8_t, 256> high = es::slm_block_load<int8_t, 256>(at);
                z = xmx::dpas<8, 8, int32_t>(b, high);
            }
            z <<= 8;
            {
                const es::simd<uint8_t, 256> low = es::slm_block_load<uint8_t, 256>(at + kQHalf);
                z = xmx::dpas<8, 8, int32_t>(z, b, low);
            }
        }
        const es::simd<float, 16> by_key = es::convert<float>(es::simd<hf, 16>(sc.template bit_cast_view<hf>().template select<16, 4>(0)));
        sc >>= 16;                                             // the scale of the next group is the low one now
        const es::simd<float, 8> qst = (g == 0) ? q_step.step[0] : (g == 1) ? q_step.step[1] : (g == 2) ? q_step.step[2] : q_step.step[3];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const es::simd<float, 16> f = by_key * float(qst[r]);
            s.template select<16, 1>(r * 16) += es::convert<float>(es::simd<int32_t, 16>(z.template select<16, 1>(r * 16))) * f;
        }
    }
    return s;
}

// acc[dimension / 16] += codes . V * step for the 32 dimensions of group g.
ESIMD_INLINE void add_values(sycl::ext::intel::esimd::simd<float, 128> (&acc)[8], const Cache& c, int g, int k0,
                             const sycl::ext::intel::esimd::simd<uint8_t, 256>& codes,
                             const sycl::ext::intel::esimd::simd<float, 8>& step) SYCL_ESIMD_FUNCTION {
    namespace es = sycl::ext::intel::esimd;
    namespace esx = sycl::ext::intel::experimental::esimd;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const es::simd<int8_t, 512> b = esx::lsc_load_2d<int8_t, 16, 32, 1, false, true>(
            c.v, c.pitch, unsigned(c.last), c.pitch, g * 32 + j * 16, k0);
        es::simd<int32_t, 128> z = sycl::ext::intel::esimd::xmx::dpas<8, 8, int32_t>(b, codes);
        if (g == 0) add_rows(acc[j], z, step);
        else if (g == 1) add_rows(acc[2 + j], z, step);
        else if (g == 2) add_rows(acc[4 + j], z, step);
        else add_rows(acc[6 + j], z, step);
    }
}

// Keys k0 .. k0 + 31 for eight rows, whose Q store_q left at slm. see: one bit per key. A row that sees none keeps its result.
ESIMD_INLINE void tile(Run& run, const QSteps& q_step, uint32_t slm, const Cache& c, sycl::ext::intel::esimd::simd<uint32_t, 8> see,
                       int k0) SYCL_ESIMD_FUNCTION {
    namespace es = sycl::ext::intel::esimd;
    using hf = sycl::half;
    const bool whole = (see == 0xffffffffu).all();

    // Online softmax, with the weights relative to the largest score of the tile. A row without a key here keeps its maximum and sum,
    // and its weights are 0. Whether a key counts depends on its position alone, so a NaN score reaches the output through the sum.
    es::simd<hf, 128> p[2];                                    // [row / 4][row % 4][key], 0 .. 1: finer than the codes made of it
    es::simd<float, 8> rel;                                    // the largest score of the tile over that of the run
    {
        es::simd<float, 8> here, mass;
        {
            es::simd<float, 128> s0 = scores(q_step, slm, c, k0);   // [row][16]
            es::simd<float, 128> s1 = scores(q_step, slm, c, k0 + 16);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                es::simd<float, 32> x;
                x.template select<16, 1>(0) = s0.template select<16, 1>(r * 16);
                x.template select<16, 1>(16) = s1.template select<16, 1>(r * 16);
                if (!whole) x.merge(kNone, es::unpack_mask<32>(~uint32_t(see[r])));
                const float t = es::hmax<float>(x);
                x = es::exp2(es::simd<float, 32>(x - t));
                if (!whole) x.merge(0.0f, es::unpack_mask<32>(~uint32_t(see[r])));
                here[r] = t;
                mass[r] = es::reduce<float>(x, std::plus<>{});
                p[r >> 2].template select<32, 1>((r & 3) * 32) = es::convert<hf>(x);
            }
        }
        es::simd<float, 8> top = run.top;
        top.merge(here, here > top);                           // not for a NaN
        rel = es::exp2(es::simd<float, 8>(here - top));
        const es::simd<float, 8> alpha = es::exp2(es::simd<float, 8>(run.top - top));
        run.sum = run.sum * alpha + mass * rel;
        run.top = top;
        if ((alpha != 1.0f).any()) {   // rare once the largest score is found
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float f = alpha[r];
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) run.acc[dt].template select<16, 1>(r * 16) *= f;
            }
        }
    }

    es::simd<uint64_t, 32> sc;
    #pragma unroll
    for (int h = 0; h < 2; ++h) sc.template select<16, 1>(h * 16) = scales(c.v_sc, c.sc_row, k0 + h * 16, c.last);
    {
        auto bits = sc.template bit_cast_view<uint16_t>();
        const es::simd<uint16_t, 128> mag = bits & uint16_t(0x7fffu);
        if ((mag >= kNotFinite).any()) [[unlikely]] {
            v_not_finite(run.acc, p, rel, see, c.v, c.pitch, c.v_sc, c.sc_row, c.last, k0);
            es::simd<uint16_t, 128> fixed = bits;
            fixed.merge(uint16_t(0u), mag >= kNotFinite);
            bits = fixed;
        }
    }
    #pragma unroll 1
    for (int g = 0; g < kGroups; ++g) {
        es::simd<uint8_t, 256> codes;                          // [row][key]
        es::simd<float, 8> step;
        uint32_t negative;                                     // one bit per key
        {
            es::simd<float, 32> by_key = es::convert<float>(es::simd<hf, 32>(sc.template bit_cast_view<hf>().template select<32, 4>(0)));
            sc >>= 16;                                         // as for K
            negative = es::pack_mask<32>(by_key < 0.0f);
            by_key = es::abs(by_key);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {                      // one row in FP32 at a time
                es::simd<float, 32> x = es::convert<float>(es::simd<hf, 32>(p[r >> 2].template select<32, 1>((r & 3) * 32))) * by_key;
                const float m = es::hmax<float>(x);
                const bool live = m > kTiny;                   // if not, the codes are 0 and the step does not matter
                step[r] = m * (1.0f / 255.0f);
                x = x * (live ? 255.0f / m : 0.0f) + kMagic;
                codes.template select<32, 1>(r * 32) = x.template bit_cast_view<uint8_t>().template select<32, 4>(0);
            }
            step *= rel;
        }
        // V after the codes, whose FP32 row is dead by now.
        add_values(run.acc, c, g, k0, codes, step);
        // Keys with a negative scale went in with the wrong sign: take them off twice. Signed codes for the whole tile instead would halve
        // the steps of a row because of a key that only another row sees. Here such a row has codes of 0 and adds -0.0, which keeps its bits.
        if (negative != 0u) [[unlikely]] {
            #pragma unroll
            for (int r = 0; r < 8; ++r) codes.template select<32, 1>(r * 32).merge(uint8_t(0), es::unpack_mask<32>(~negative));
            step *= -2.0f;
            add_values(run.acc, c, g, k0, codes, step);
        }
    }
}

// Divides by the sums. A NaN sum gives NaN, a row that saw no key 0.
ESIMD_INLINE void normalize(Run& run) SYCL_ESIMD_FUNCTION {
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const float v = run.sum[r], f = v != v ? v : v > 0.0f ? 1.0f / v : 0.0f;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) run.acc[dt].template select<16, 1>(r * 16) *= f;
    }
}
} // namespace q8s8

template <int H_WG = 8, int BQ = 8, int GRF = 128>
struct EsimdFa2Attn128Q8S8Kernel {
    static constexpr int HD = 128, BK = q8s8::kKeys, DT = HD / 16;
    static_assert((H_WG == 8 || H_WG == 16) && BQ == 8 && GRF == 128);
    Fa2Q8Args a;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        es::slm_init<H_WG * q8s8::kThreadSlm>();

        // Reverse causal order: the longest query blocks launch first.
        const int blocks = (a.M + BQ - 1) / BQ;
        const int m0 = (blocks - 1 - int(it.get_group(0))) * BQ;
        const int tid = int(it.get_local_id(0));
        const int qh = int(it.get_group(1)) * H_WG + tid;
        const int kvh = qh / (a.n_heads / a.n_kv_heads);
        const uint32_t slm = uint32_t(tid) * q8s8::kThreadSlm;

        // Row r sees keys lo[r] .. hi[r]. Rows past M see none, read as zero and are not written: they lie outside the surface.
        const es::simd<int32_t, BQ> rows(0, 1);
        es::simd<int32_t, BQ> hi = rows + (a.pos0 + m0);
        es::simd<int32_t, BQ> lo = 0;
        if (a.swa_window > 0) lo = es::max<int32_t>(es::simd<int32_t, BQ>(hi + 1 - a.swa_window), lo);
        const int min_k = lo[0], max_k = a.pos0 + std::min(m0 + BQ, a.M) - 1;
        hi.merge(es::simd<int32_t, BQ>(-1), rows >= a.M - m0);

        const unsigned q_pitch = unsigned(a.n_heads * HD) * unsigned(sizeof(float)) - 1u;
        const q8s8::Cache c{reinterpret_cast<const uint32_t*>(a.K + size_t(kvh) * HD), a.V + size_t(kvh) * HD, a.Ksc + size_t(kvh) * 4,
                            a.Vsc + size_t(kvh) * 4, unsigned(a.n_kv_heads * HD) - 1u, uint32_t(a.n_kv_heads) * 8u, max_k};
        // Of the threads of a group, which read the same K and V, four bring them to their L1: 64 bytes of 32 keys each.
        const auto fetch = [&](int k0) SYCL_ESIMD_FUNCTION {
            if (k0 > max_k || tid > 3) return;
            const auto* base = (tid & 2) ? reinterpret_cast<const uint32_t*>(c.v) : c.k;
            esx::lsc_prefetch_2d<uint32_t, 16, BK, 1, esx::cache_hint::cached, esx::cache_hint::cached>(
                base, c.pitch, unsigned(c.last), c.pitch, (tid & 1) * 16, k0);
        };
        fetch(min_k);
        const q8s8::QSteps q_step = q8s8::store_q(a.Q + size_t(qh) * HD, q_pitch, unsigned(a.M - 1), m0, slm, a.scale * kLog2e);

        q8s8::Run run;
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) run.acc[dt] = 0.0f;
        run.top = q8s8::kNone, run.sum = 0.0f;

        #pragma unroll 1
        for (int k0 = min_k; k0 <= max_k; k0 += BK) {
            fetch(k0 + BK);
            q8s8::tile(run, q_step, slm, c, q8s8::keys_between(es::simd<int32_t, BQ>(lo - k0), es::simd<int32_t, BQ>(hi - k0 + 1)), k0);
        }

        q8s8::normalize(run);
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt)
            esx::lsc_store_2d<float, 16, 8>(a.out + size_t(qh) * HD, q_pitch, unsigned(a.M - 1), q_pitch, dt * 16, m0, run.acc[dt]);
    }
};

// As submit_fa2_128_q8, with the same conditions.
template <int H_WG, int BQ = 8, int GRF = 128>
inline void submit_fa2_128_q8_s8(sycl::queue& q, const Fa2Q8Args& a) {
    const size_t blocks = size_t((a.M + BQ - 1) / BQ);
    ::b70::prof_emit(q.parallel_for(sycl::nd_range<2>({blocks * H_WG, size_t(a.n_heads / H_WG)}, {size_t(H_WG), 1}),
                                    EsimdFa2Attn128Q8S8Kernel<H_WG, BQ, GRF>{a}));
}

// ---------------------------------------------------------------------------------------------------------------------
// Wave 2T: the kernel above with the same arithmetic in the same order, so the same bits, and less around it. B70_MUSE_FA2_Q8_S8_V2=0 keeps
// Wave 2P.
//   P       the eight divisions of a group of codes in one instruction. A scalar one per row cost more than converting the rows twice.
//   Q       one read of the codes of a group from SLM serves both halves of the 32 keys: 8 blocks of 256 bytes per tile, not 16.
//   V       both blocks of a group are asked for before the first product.
//   scales  32 keys at once if a row of them is 16 bytes, which is Muse, and two more threads of a group prefetch them.
//   masks   a tile that all rows see whole has none, with one branch for the tile.
// 128 registers. Kept 72 as above. K: S 16, scales 4, codes of Q 8, K 8, products 8 = 116, and 2 for a row in FP32.
// V: P 8, scales 4, codes 4, V 16, products 8 = 112.
// Measured and dropped: the loops over the groups unrolled, V loaded before the codes of P, and a copy of the whole tile without masks all
// need a thread buffer and are slower than Wave 2P; cache hints on the loads and K loaded ahead of the sums change nothing; a prefetch two
// tiles ahead is slower.
// ---------------------------------------------------------------------------------------------------------------------
namespace q8s8v2 {
using q8s8::Cache;
using q8s8::QSteps;
using q8s8::Run;
using q8s8::kGroups;
using q8s8::kKeys;
using q8s8::kQHalf;

// One step per row of Q, not per row and group. Rejected: no faster, and the small groups of a row with an outlier lose bits. Only
// test_muse_2p_q8_kv_s8_dpas_gpu.cpp with B70_MUSE_2T_SWEEP builds it, to measure that.
inline constexpr int kRowStep = 1;
// Wave 2AB: explicit 16-wide paired SIMD folds across all 8 rows in softmax and V-quant (B70_MUSE_FA2_Q8_S8_V3=0 keeps V2).
inline constexpr int kFold = 2;
// Wave 2AH: Q as one signed byte per value, 127 steps per row and group, so one DPAS per 16 keys and group instead of two and half the SLM
// (B70_MUSE_FA2_Q8_S8_I8Q=1; default off). Lossy next to V3: an error of a score grows with the scale of the scores.
inline constexpr int kI8Q = 4;
inline constexpr uint32_t kI8QThreadSlm = kGroups * kQHalf;    // [group][row][32]
template <int OPT> inline constexpr uint32_t kThreadSlmOf = (OPT & kI8Q) ? kI8QThreadSlm : q8s8::kThreadSlm;

// q8s8::store_q with one signed byte per value. A group with Inf or NaN has codes of 0 and a NaN step; no code is below -127.
ESIMD_INLINE QSteps store_q_i8(const float* base, unsigned pitch, unsigned last, int m0, uint32_t slm, float scale) SYCL_ESIMD_FUNCTION {
    namespace es = sycl::ext::intel::esimd;
    namespace esx = sycl::ext::intel::experimental::esimd;
    QSteps out;
    #pragma unroll
    for (int g = 0; g < kGroups; ++g) {
        es::simd<float, 128> v[2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) v[j] = esx::lsc_load_2d<float, 16, 8>(base, pitch, last, pitch, g * 32 + j * 16, m0);
        es::simd<int8_t, 256> codes;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            es::simd<float, 32> x;
            #pragma unroll
            for (int j = 0; j < 2; ++j) x.template select<16, 1>(j * 16) = v[j].template select<16, 1>(r * 16);
            const es::simd<float, 32> mag = es::abs(x);
            const es::simd_mask<32> finite = mag <= std::numeric_limits<float>::max();
            const bool ok = finite.all();
            const float most = ok ? es::hmax<float>(mag) : 0.0f;
            const bool live = most > q8s8::kTiny;
            out.step[g][r] = !ok ? std::numeric_limits<float>::quiet_NaN() : live ? (most * (1.0f / 127.0f)) * scale : 0.0f;
            x.merge(0.0f, !finite);                            // 0 * Inf is a NaN
            x *= live ? 127.0f / most : 0.0f;
            x = es::max<float>(es::min<float>(x, es::simd<float, 32>(127.0f)), es::simd<float, 32>(-127.0f)) + q8s8::kMagic;
            codes.template select<32, 1>(r * 32) = x.template bit_cast_view<int8_t>().template select<32, 4>(0);
        }
        es::slm_block_store<int8_t, 256>(slm + uint32_t(g) * kQHalf, codes);
    }
    return out;
}

// The maximum or the sum of each of eight rows of 16.
template <bool MAX>
ESIMD_INLINE sycl::ext::intel::esimd::simd<float, 8> fold(sycl::ext::intel::esimd::simd<float, 128> a) SYCL_ESIMD_FUNCTION {
    namespace es = sycl::ext::intel::esimd;
    const auto op = [](auto x, auto y) __attribute__((always_inline)) SYCL_ESIMD_FUNCTION {
        if constexpr (MAX) return decltype(x)(es::max<float>(x, y));
        else return decltype(x)(x + y);
    };
    es::simd<float, 64> b;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        b.template select<16, 1>(i * 16) = op(es::simd<float, 16>(a.template select<16, 2>(i * 32)), es::simd<float, 16>(a.template select<16, 2>(i * 32 + 1)));
    es::simd<float, 32> c;
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        c.template select<16, 1>(i * 16) = op(es::simd<float, 16>(b.template select<16, 2>(i * 32)), es::simd<float, 16>(b.template select<16, 2>(i * 32 + 1)));
    es::simd<float, 16> d = op(es::simd<float, 16>(c.template select<16, 2>(0)), es::simd<float, 16>(c.template select<16, 2>(1)));
    return op(es::simd<float, 8>(d.template select<8, 2>(0)), es::simd<float, 8>(d.template select<8, 2>(1)));
}

// The scales of keys k0 .. k0 + 31. ROW: the bytes of a row of them if known, else 0. The blocks run up to 8 bytes into key k0 + 32.
template <int ROW>
ESIMD_INLINE sycl::ext::intel::esimd::simd<uint64_t, 32> scales32(const sycl::half* base, uint32_t row, int k0, int max_k) SYCL_ESIMD_FUNCTION {
    namespace es = sycl::ext::intel::esimd;
    es::simd<uint64_t, 32> w;
    if (ROW == 16 && k0 + kKeys <= max_k) [[likely]] {
        const auto* p = reinterpret_cast<const uint64_t*>(reinterpret_cast<const uint8_t*>(base) + size_t(k0) * 16u);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            es::simd<uint64_t, 32> b = es::block_load<uint64_t, 32>(p + h * 32, es::properties{es::alignment<8>});
            w.template select<16, 1>(h * 16) = b.template select<16, 2>(0);
        }
    } else {
        #pragma unroll
        for (int h = 0; h < 2; ++h) w.template select<16, 1>(h * 16) = q8s8::scales(base, row, k0 + h * 16, max_k);
    }
    return w;
}

ESIMD_INLINE sycl::ext::intel::esimd::simd<float, 8> step_of(const QSteps& q, int g) SYCL_ESIMD_FUNCTION {
    return (g == 0) ? q.step[0] : (g == 1) ? q.step[1] : (g == 2) ? q.step[2] : q.step[3];
}

// The scores of keys k0 .. k0 + 31, [half][row][key], as two calls of q8s8::scores.
template <int ROW, int OPT>
ESIMD_INLINE void scores32(sycl::ext::intel::esimd::simd<float, 128> (&s)[2], const QSteps& q_step, uint32_t slm, const Cache& c,
                           int k0) SYCL_ESIMD_FUNCTION {
    namespace es = sycl::ext::intel::esimd;
    namespace esx = sycl::ext::intel::experimental::esimd;
    namespace xmx = sycl::ext::intel::esimd::xmx;
    using hf = sycl::half;
    es::simd<uint64_t, 32> sc = scales32<ROW>(c.k_sc, c.sc_row, k0, c.last);
    {   // Inf would give the scores +-Inf, and -Inf is a weight of 0.
        auto bits = sc.template bit_cast_view<uint16_t>();
        const es::simd<uint16_t, 128> mag = bits & uint16_t(0x7fffu);
        if ((mag >= q8s8::kNotFinite).any()) [[unlikely]] {
            es::simd<uint16_t, 128> fixed = bits;
            fixed.merge(uint16_t(0x7e00u), mag == q8s8::kNotFinite);
            bits = fixed;
        }
    }
    s[0] = 0.0f, s[1] = 0.0f;
    const auto group = [&](int g) __attribute__((always_inline)) SYCL_ESIMD_FUNCTION {
        const uint32_t at = slm + uint32_t(g) * ((OPT & kI8Q) ? 1u : 2u) * kQHalf;
        const es::simd<int8_t, 256> high = es::slm_block_load<int8_t, 256>(at);
        es::simd<uint8_t, 256> low;
        if constexpr ((OPT & kI8Q) == 0) low = es::slm_block_load<uint8_t, 256>(at + kQHalf);
        const es::simd<float, 8> qst = (OPT & kRowStep) ? q_step.step[0] : step_of(q_step, g);
        const auto load = [&](int h) __attribute__((always_inline)) SYCL_ESIMD_FUNCTION -> es::simd<int8_t, 512> {
            es::simd<uint32_t, 128> w = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                c.k, c.pitch, unsigned(c.last), c.pitch, g * 8, k0 + h * 16);
            return w.template bit_cast_view<int8_t>().read();
        };
        const auto dot = [&](const es::simd<int8_t, 512>& b) __attribute__((always_inline)) SYCL_ESIMD_FUNCTION -> es::simd<int32_t, 128> {
            es::simd<int32_t, 128> z = xmx::dpas<8, 8, int32_t>(b, high);
            if constexpr ((OPT & kI8Q) != 0) return z;
            z <<= 8;
            return xmx::dpas<8, 8, int32_t>(z, b, low);
        };
        const auto add = [&](int h, es::simd<int32_t, 128>& z) __attribute__((always_inline)) SYCL_ESIMD_FUNCTION {
            const es::simd<float, 16> by_key =
                es::convert<float>(es::simd<hf, 16>(sc.template bit_cast_view<hf>().template select<16, 4>(h * 64)));
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const es::simd<float, 16> x = es::convert<float>(es::simd<int32_t, 16>(z.template select<16, 1>(r * 16)));
                if constexpr ((OPT & kRowStep) != 0) s[h].template select<16, 1>(r * 16) += x * by_key;
                else s[h].template select<16, 1>(r * 16) += x * es::simd<float, 16>(by_key * float(qst[r]));
            }
        };
        es::simd<int8_t, 512> b = load(0);
        es::simd<int32_t, 128> z = dot(b);
        add(0, z);
        b = load(1);
        z = dot(b);
        add(1, z);
        sc >>= 16;                                             // the scale of the next group is the low one now
    };
    #pragma unroll 1
    for (int g = 0; g < kGroups; ++g) group(g);
    if constexpr ((OPT & kRowStep) != 0) {
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            #pragma unroll
            for (int r = 0; r < 8; ++r) s[h].template select<16, 1>(r * 16) *= float(q_step.step[0][r]);
    }
}

// Dimensions g * 32 + j * 16 on of V, for keys k0 .. k0 + 31.
ESIMD_INLINE sycl::ext::intel::esimd::simd<int8_t, 512> load_v(const Cache& c, int g, int j, int k0) SYCL_ESIMD_FUNCTION {
    namespace esx = sycl::ext::intel::experimental::esimd;
    return esx::lsc_load_2d<int8_t, 16, 32, 1, false, true>(c.v, c.pitch, unsigned(c.last), c.pitch, g * 32 + j * 16, k0);
}

// As q8s8::add_values, with both blocks of V loaded.
ESIMD_INLINE void add_values(sycl::ext::intel::esimd::simd<float, 128> (&acc)[8], int g, const sycl::ext::intel::esimd::simd<int8_t, 512>& b0,
                             const sycl::ext::intel::esimd::simd<int8_t, 512>& b1, const sycl::ext::intel::esimd::simd<uint8_t, 256>& codes,
                             const sycl::ext::intel::esimd::simd<float, 8>& step) SYCL_ESIMD_FUNCTION {
    namespace es = sycl::ext::intel::esimd;
    const auto add = [&](int j, const es::simd<int8_t, 512>& b) __attribute__((always_inline)) SYCL_ESIMD_FUNCTION {
        es::simd<int32_t, 128> z = es::xmx::dpas<8, 8, int32_t>(b, codes);
        if (g == 0) q8s8::add_rows(acc[j], z, step);
        else if (g == 1) q8s8::add_rows(acc[2 + j], z, step);
        else if (g == 2) q8s8::add_rows(acc[4 + j], z, step);
        else q8s8::add_rows(acc[6 + j], z, step);
    };
    add(0, b0);
    add(1, b1);
}

// OPT == 0: as q8s8::tile, bit for bit; kFold: paired 16-wide reductions (Speed/Balanced --kv q8_0 only).
template <int ROW, int OPT>
ESIMD_INLINE void tile(Run& run, const QSteps& q_step, uint32_t slm, const Cache& c, sycl::ext::intel::esimd::simd<uint32_t, 8> see,
                       int k0) SYCL_ESIMD_FUNCTION {
    namespace es = sycl::ext::intel::esimd;
    using hf = sycl::half;

    es::simd<hf, 128> p[2];                                    // [row / 4][row % 4][key]
    es::simd<float, 8> rel;                                    // the largest score of the tile over that of the run
    {
        es::simd<float, 8> here, mass;
        {
            es::simd<float, 128> s[2];
            scores32<ROW, OPT>(s, q_step, slm, c, k0);
            const auto soft = [&](auto masked) __attribute__((always_inline)) SYCL_ESIMD_FUNCTION {
                if constexpr ((OPT & kFold) != 0) {
                    const auto hide = [&](float with) __attribute__((always_inline)) SYCL_ESIMD_FUNCTION {
                        #pragma unroll
                        for (int h = 0; h < 2; ++h)
                            #pragma unroll
                            for (int r = 0; r < 8; ++r)
                                s[h].template select<16, 1>(r * 16).merge(es::simd<float, 16>(with), es::unpack_mask<16>((~uint32_t(see[r]) >> (h * 16)) & 0xffffu));
                    };
                    if constexpr (decltype(masked)::value) hide(q8s8::kNone);
                    here = fold<true>(es::max<float>(s[0], s[1]));
                    #pragma unroll
                    for (int h = 0; h < 2; ++h)
                        #pragma unroll
                        for (int r = 0; r < 8; ++r)
                            s[h].template select<16, 1>(r * 16) =
                                es::exp2(es::simd<float, 16>(s[h].template select<16, 1>(r * 16) - float(here[r])));
                    if constexpr (decltype(masked)::value) hide(0.0f);
                    mass = fold<false>(s[0] + s[1]);
                    #pragma unroll
                    for (int h = 0; h < 2; ++h)
                        #pragma unroll
                        for (int r = 0; r < 8; ++r)
                            p[r >> 2].template select<16, 1>((r & 3) * 32 + h * 16) = es::convert<hf>(es::simd<float, 16>(s[h].template select<16, 1>(r * 16)));
                } else {
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        es::simd<float, 32> x;
                        x.template select<16, 1>(0) = s[0].template select<16, 1>(r * 16);
                        x.template select<16, 1>(16) = s[1].template select<16, 1>(r * 16);
                        if constexpr (decltype(masked)::value) x.merge(q8s8::kNone, es::unpack_mask<32>(~uint32_t(see[r])));
                        const float t = es::hmax<float>(x);
                        x = es::exp2(es::simd<float, 32>(x - t));
                        if constexpr (decltype(masked)::value) x.merge(0.0f, es::unpack_mask<32>(~uint32_t(see[r])));
                        here[r] = t;
                        mass[r] = es::reduce<float>(x, std::plus<>{});
                        p[r >> 2].template select<32, 1>((r & 3) * 32) = es::convert<hf>(x);
                    }
                }
            };
            if ((see == 0xffffffffu).all()) soft(std::false_type{});
            else soft(std::true_type{});
        }
        es::simd<float, 8> top = run.top;
        top.merge(here, here > top);                           // not for a NaN
        rel = es::exp2(es::simd<float, 8>(here - top));
        const es::simd<float, 8> alpha = es::exp2(es::simd<float, 8>(run.top - top));
        run.sum = run.sum * alpha + mass * rel;
        run.top = top;
        if ((alpha != 1.0f).any()) {   // rare once the largest score is found
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float f = alpha[r];
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) run.acc[dt].template select<16, 1>(r * 16) *= f;
            }
        }
    }

    es::simd<uint64_t, 32> sc = scales32<ROW>(c.v_sc, c.sc_row, k0, c.last);
    {
        auto bits = sc.template bit_cast_view<uint16_t>();
        const es::simd<uint16_t, 128> mag = bits & uint16_t(0x7fffu);
        if ((mag >= q8s8::kNotFinite).any()) [[unlikely]] {
            q8s8::v_not_finite(run.acc, p, rel, see, c.v, c.pitch, c.v_sc, c.sc_row, c.last, k0);
            es::simd<uint16_t, 128> fixed = bits;
            fixed.merge(uint16_t(0u), mag >= q8s8::kNotFinite);
            bits = fixed;
        }
    }
    const auto group = [&](int g) __attribute__((always_inline)) SYCL_ESIMD_FUNCTION {
        es::simd<uint8_t, 256> codes;                          // [row][key]
        es::simd<float, 8> step;
        uint32_t negative;                                     // one bit per key
        {
            es::simd<float, 32> by_key = es::convert<float>(es::simd<hf, 32>(sc.template bit_cast_view<hf>().template select<32, 4>(0)));
            sc >>= 16;
            negative = es::pack_mask<32>(by_key < 0.0f);
            by_key = es::abs(by_key);
            const auto row = [&](int r) __attribute__((always_inline)) SYCL_ESIMD_FUNCTION -> es::simd<float, 32> {
                return es::convert<float>(es::simd<hf, 32>(p[r >> 2].template select<32, 1>((r & 3) * 32))) * by_key;
            };
            es::simd<float, 8> most;                           // each row twice in FP32, so that there is one division for all
            if constexpr ((OPT & kFold) != 0) {
                es::simd<float, 128> a;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    es::simd<float, 32> v = row(r);
                    a.template select<16, 1>(r * 16) = es::max<float>(es::simd<float, 16>(v.template select<16, 1>(0)), es::simd<float, 16>(v.template select<16, 1>(16)));
                }
                most = fold<true>(a);
            } else {
                #pragma unroll
                for (int r = 0; r < 8; ++r) most[r] = es::hmax<float>(row(r));
            }
            const auto live = most > q8s8::kTiny;
            es::simd<float, 8> denom = most;
            denom.merge(1.0f, !live);
            es::simd<float, 8> mul = 255.0f / denom;
            mul.merge(0.0f, !live);                            // the codes are 0 then and the step does not matter
            step = most * (1.0f / 255.0f);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                es::simd<float, 32> x = row(r) * float(mul[r]) + q8s8::kMagic;
                codes.template select<32, 1>(r * 32) = x.template bit_cast_view<uint8_t>().template select<32, 4>(0);
            }
            step *= rel;
        }
        const es::simd<int8_t, 512> b0 = load_v(c, g, 0, k0), b1 = load_v(c, g, 1, k0);
        add_values(run.acc, g, b0, b1, codes, step);
        if (negative != 0u) [[unlikely]] {                     // as in q8s8::tile
            #pragma unroll
            for (int r = 0; r < 8; ++r) codes.template select<32, 1>(r * 32).merge(uint8_t(0), es::unpack_mask<32>(~negative));
            step *= -2.0f;
            add_values(run.acc, g, b0, b1, codes, step);
        }
    };
    #pragma unroll 1
    for (int g = 0; g < kGroups; ++g) group(g);
}

#ifdef B70_MUSE_2T_SWEEP
// q8s8::store_q with one step for all 128 dimensions of a row, in step[0].
ESIMD_INLINE QSteps store_q_by_row(const float* base, unsigned pitch, unsigned last, int m0, uint32_t slm, float scale) SYCL_ESIMD_FUNCTION {
    namespace es = sycl::ext::intel::esimd;
    namespace esx = sycl::ext::intel::experimental::esimd;
    QSteps out;
    es::simd<float, 8> most = 0.0f, bad = 0.0f, mul;
    #pragma unroll 1
    for (int j = 0; j < 8; ++j) {
        es::simd<float, 128> v = es::abs(es::simd<float, 128>(esx::lsc_load_2d<float, 16, 8>(base, pitch, last, pitch, j * 16, m0)));
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const es::simd<float, 16> x = v.template select<16, 1>(r * 16);
            if (!(x <= std::numeric_limits<float>::max()).all()) bad[r] = 1.0f;
            else most[r] = std::max(float(most[r]), es::hmax<float>(x));
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        const bool ok = bad[r] == 0.0f, live = ok && most[r] > q8s8::kTiny;
        mul[r] = live ? q8s8::kQ15 / float(most[r]) : 0.0f;
        out.step[0][r] = !ok ? std::numeric_limits<float>::quiet_NaN() : live ? (float(most[r]) * (1.0f / q8s8::kQ15)) * scale : 0.0f;
    }
    out.step[1] = out.step[2] = out.step[3] = out.step[0];
    #pragma unroll 1
    for (int g = 0; g < kGroups; ++g) {
        es::simd<float, 128> v[2];
        #pragma unroll
        for (int j = 0; j < 2; ++j) v[j] = esx::lsc_load_2d<float, 16, 8>(base, pitch, last, pitch, g * 32 + j * 16, m0);
        es::simd<int8_t, 256> high;
        es::simd<uint8_t, 256> low;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            es::simd<float, 32> x;
            #pragma unroll
            for (int j = 0; j < 2; ++j) x.template select<16, 1>(j * 16) = v[j].template select<16, 1>(r * 16);
            x = x * float(mul[r]) + q8s8::kMagic;
            q8s8::split(x, r, high, low);
        }
        es::slm_block_store<int8_t, 256>(slm + uint32_t(g) * 2u * kQHalf, high);
        es::slm_block_store<uint8_t, 256>(slm + uint32_t(g) * 2u * kQHalf + kQHalf, low);
    }
    return out;
}
#endif
} // namespace q8s8v2

template <int H_WG = 8, int ROW = 0, int OPT = 0>
struct EsimdFa2Attn128Q8S8V2Kernel {
    static constexpr int HD = 128, BK = q8s8::kKeys, DT = HD / 16, BQ = 8, GRF = 128;
    static_assert((H_WG == 8 || H_WG == 16) && (ROW == 0 || ROW == 16));
#ifndef B70_MUSE_2T_SWEEP
    static_assert(OPT == 0 || OPT == q8s8v2::kFold || OPT == (q8s8v2::kFold | q8s8v2::kI8Q), "other OPT require B70_MUSE_2T_SWEEP");
#endif
    static_assert((OPT & (q8s8v2::kRowStep | q8s8v2::kI8Q)) != (q8s8v2::kRowStep | q8s8v2::kI8Q),
                  "kRowStep writes 2048 B/thread and overflows kI8QThreadSlm (1024 B/thread)");
    Fa2Q8Args a;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        es::slm_init<H_WG * q8s8v2::kThreadSlmOf<OPT>>();

        // As in EsimdFa2Attn128Q8S8Kernel.
        const int blocks = (a.M + BQ - 1) / BQ;
        const int m0 = (blocks - 1 - int(it.get_group(0))) * BQ;
        const int tid = int(it.get_local_id(0));
        const int qh = int(it.get_group(1)) * H_WG + tid;
        const int kvh = qh / (a.n_heads / a.n_kv_heads);
        const uint32_t slm = uint32_t(tid) * q8s8v2::kThreadSlmOf<OPT>;

        const es::simd<int32_t, BQ> rows(0, 1);
        es::simd<int32_t, BQ> hi = rows + (a.pos0 + m0);
        es::simd<int32_t, BQ> lo = 0;
        if (a.swa_window > 0) lo = es::max<int32_t>(es::simd<int32_t, BQ>(hi + 1 - a.swa_window), lo);
        const int min_k = lo[0], max_k = a.pos0 + std::min(m0 + BQ, a.M) - 1;
        hi.merge(es::simd<int32_t, BQ>(-1), rows >= a.M - m0);

        const unsigned q_pitch = unsigned(a.n_heads * HD) * unsigned(sizeof(float)) - 1u;
        const uint32_t sc_row = ROW ? uint32_t(ROW) : uint32_t(a.n_kv_heads) * 8u;
        const Cache c{reinterpret_cast<const uint32_t*>(a.K + size_t(kvh) * HD), a.V + size_t(kvh) * HD, a.Ksc + size_t(kvh) * 4,
                      a.Vsc + size_t(kvh) * 4, unsigned(a.n_kv_heads * HD) - 1u, sc_row, max_k};
        // Four threads of a group bring K and V to the L1, 64 bytes of 32 keys each, and two more the scales.
        const auto fetch = [&](int k0) __attribute__((always_inline)) SYCL_ESIMD_FUNCTION {
            if (tid > 5 || k0 > max_k) return;
            if (tid > 3) {
                if constexpr (ROW == 16) {                     // 512 bytes: the 32 keys exist, so no line of them is out of bounds
                    if (k0 + BK > max_k) return;
                    const auto* p = reinterpret_cast<const uint8_t*>(tid == 4 ? c.k_sc : c.v_sc) + size_t(k0) * sc_row;
                    es::prefetch(reinterpret_cast<const uint32_t*>(p), es::simd<uint32_t, 8>(0u, 64u),
                                 es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>});
                }
                return;
            }
            const auto* base = (tid & 2) ? reinterpret_cast<const uint32_t*>(c.v) : c.k;
            esx::lsc_prefetch_2d<uint32_t, 16, BK, 1, esx::cache_hint::cached, esx::cache_hint::cached>(
                base, c.pitch, unsigned(c.last), c.pitch, (tid & 1) * 16, k0);
        };
        fetch(min_k);
        QSteps q_step;
#ifdef B70_MUSE_2T_SWEEP
        if constexpr ((OPT & q8s8v2::kRowStep) != 0) q_step = q8s8v2::store_q_by_row(a.Q + size_t(qh) * HD, q_pitch, unsigned(a.M - 1), m0, slm, a.scale * kLog2e);
        else
#endif
        if constexpr ((OPT & q8s8v2::kI8Q) != 0) q_step = q8s8v2::store_q_i8(a.Q + size_t(qh) * HD, q_pitch, unsigned(a.M - 1), m0, slm, a.scale * kLog2e);
        else
            q_step = q8s8::store_q(a.Q + size_t(qh) * HD, q_pitch, unsigned(a.M - 1), m0, slm, a.scale * kLog2e);

        Run run;
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) run.acc[dt] = 0.0f;
        run.top = q8s8::kNone, run.sum = 0.0f;

        #pragma unroll 1
        for (int k0 = min_k; k0 <= max_k; k0 += BK) {
            fetch(k0 + BK);
            q8s8v2::tile<ROW, OPT>(run, q_step, slm, c, q8s8::keys_between(es::simd<int32_t, BQ>(lo - k0), es::simd<int32_t, BQ>(hi - k0 + 1)), k0);
        }

        q8s8::normalize(run);
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt)
            esx::lsc_store_2d<float, 16, 8>(a.out + size_t(qh) * HD, q_pitch, unsigned(a.M - 1), q_pitch, dt * 16, m0, run.acc[dt]);
    }
    using Cache = q8s8::Cache;
    using QSteps = q8s8::QSteps;
    using Run = q8s8::Run;
};

// The arguments must have passed fa2_128_q8_ok, and n_heads / n_kv_heads must be a multiple of H_WG.
template <int H_WG, int ROW, int OPT = 0>
inline void submit_fa2_128_q8_s8_v2(sycl::queue& q, const Fa2Q8Args& a) {
    if constexpr (ROW != 0) {
        if (a.n_kv_heads != 2) throw std::invalid_argument("FA2 Q8 S8 V2: ROW==16 requires n_kv_heads == 2");
    }
    constexpr int BQ = 8;
    const size_t blocks = size_t((a.M + BQ - 1) / BQ);
    ::b70::prof_emit(q.parallel_for(sycl::nd_range<2>({blocks * H_WG, size_t(a.n_heads / H_WG)}, {size_t(H_WG), 1}),
                                    EsimdFa2Attn128Q8S8V2Kernel<H_WG, ROW, OPT>{a}));
}

// B70_MUSE_FA2_Q8_S8_V2=0: Wave 2P.
inline bool fa2_q8_s8_v2_enabled() noexcept {
    static const bool on = [] {
        const char* const v = std::getenv("B70_MUSE_FA2_Q8_S8_V2");
        return !v || !*v || std::strcmp(v, "0") != 0;
    }();
    return on;
}

// B70_MUSE_FA2_Q8_S8_V3=0: Wave 2T V2 (exact V1 bits).
inline bool fa2_q8_s8_v3_enabled() noexcept {
    static const bool on = [] {
        const char* const v = std::getenv("B70_MUSE_FA2_Q8_S8_V3");
        return !v || !*v || std::strcmp(v, "0") != 0;
    }();
    return on;
}

// B70_MUSE_FA2_Q8_S8_I8Q=1: V3 with Q as one signed byte. Opt-in, and only where V2 and V3 are on.
inline bool fa2_q8_s8_i8q_enabled() noexcept {
    static const bool on = [] {
        const char* const v = std::getenv("B70_MUSE_FA2_Q8_S8_I8Q");
        return v && std::strcmp(v, "1") == 0;
    }();
    return on;
}

[[nodiscard]] inline bool try_launch_fa2_128_q8_s8(sycl::queue& q, const Fa2Q8Args& a, int head_dim,
                                                   bool v2 = fa2_q8_s8_v2_enabled(), bool v3 = fa2_q8_s8_v3_enabled(),
                                                   bool i8q = fa2_q8_s8_i8q_enabled()) {
    if (!q.is_in_order() || !fa2_128_q8_ok(a, head_dim)) return false;
    if (!v2) submit_fa2_128_q8_s8<8>(q, a);
    else if (!v3) {
        if (a.n_kv_heads == 2) submit_fa2_128_q8_s8_v2<8, 16, 0>(q, a);   // groups of 16, all heads of a K/V head, are no faster
        else submit_fa2_128_q8_s8_v2<8, 0, 0>(q, a);
    } else if (i8q) {
        if (a.n_kv_heads == 2) submit_fa2_128_q8_s8_v2<8, 16, q8s8v2::kFold | q8s8v2::kI8Q>(q, a);
        else submit_fa2_128_q8_s8_v2<8, 0, q8s8v2::kFold | q8s8v2::kI8Q>(q, a);
    } else {
        if (a.n_kv_heads == 2) submit_fa2_128_q8_s8_v2<8, 16, q8s8v2::kFold>(q, a);
        else submit_fa2_128_q8_s8_v2<8, 0, q8s8v2::kFold>(q, a);
    }
    return true;
}

} // namespace b70::muse
#else
namespace b70::muse {
template <class... Args> inline bool fa2_128_exact_ok(const Args&...) noexcept { return false; }
template <class... Args> [[nodiscard]] inline bool try_launch_fa2_128_exact(const Args&...) noexcept { return false; }
} // namespace b70::muse
#endif
