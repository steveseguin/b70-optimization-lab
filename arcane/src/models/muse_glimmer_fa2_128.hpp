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
    const auto* p = reinterpret_cast<const uint64_t*>(reinterpret_cast<const uint8_t*>(base) + size_t(k0) * row);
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

} // namespace b70::muse
#else
namespace b70::muse {
template <class... Args> inline bool fa2_128_exact_ok(const Args&...) noexcept { return false; }
template <class... Args> [[nodiscard]] inline bool try_launch_fa2_128_exact(const Args&...) noexcept { return false; }
} // namespace b70::muse
#endif
