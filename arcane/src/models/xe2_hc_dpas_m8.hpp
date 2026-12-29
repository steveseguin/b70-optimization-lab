#pragma once

#include "xe2_xebit4.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace b70::hc_dpas_m8 {

namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using bf = sycl::ext::oneapi::bfloat16;
using hf = sycl::half;

inline constexpr int streams = 4;
inline constexpr int embedding = 2048;
inline constexpr int low_rank = 256;
inline constexpr int dimension = streams * embedding;
inline constexpr int tile_m = 8;
inline constexpr int tile_n = 16;
inline constexpr int counter_count = (low_rank + streams + tile_n - 1) / tile_n;
// [weight tile][K split][token][output lane]. FP16 uses eight splits, BF16 four.
inline constexpr size_t partial_count(bool bf16) {
    return counter_count * (bf16 ? 4 : 8) * tile_m * tile_n;
}

// Transposed Q8 bytes for 16 weights at 16 output columns, dequantized into
// VNNI pairs in the operand precision used by DPAS.
template <typename XT>
ESIMD_INLINE void unpack_vnni_zero_shift(
    es::simd<uint32_t, 64> words, es::simd<hf, 16> scale, es::simd<XT, 256>& out
) SYCL_ESIMD_FUNCTION {
    auto bytes = words.template bit_cast_view<int8_t>();
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const auto q = bytes.template select<16, 4>(w * 64 + j);
            auto pair = out.template select<16, 2>(w * 64 + (j / 2) * 32 + j % 2);
            if constexpr (std::is_same_v<XT, bf>) {
                pair = es::simd<bf, 16>(es::simd<float, 16>(q) * es::simd<float, 16>(scale));
            } else {
                pair = es::simd<hf, 16>(q) * scale;
            }
        }
    }
}

template <typename XT, int K>
ESIMD_INLINE es::simd<XT, 128> load_input(
    const float* x, unsigned height_minus_one, int k
) SYCL_ESIMD_FUNCTION {
    // 2D surface bounds mask DPAS rows M..7 in hardware for both X and lo.
    constexpr unsigned pitch_minus_one = K * sizeof(float) - 1;
    return es::simd<XT, 128>(esx::lsc_load_2d<float, 16, 8, 1, false, false>(
        x, pitch_minus_one, height_minus_one, pitch_minus_one, k, 0));
}

template <typename XT>
ESIMD_INLINE void accumulate_block(
    es::simd<float, 128>& acc, es::simd<uint32_t, 128> weights, es::simd<uint16_t, 16> scale_bits,
    es::simd<XT, 128> a0, es::simd<XT, 128> a1
) SYCL_ESIMD_FUNCTION {
    const es::simd<hf, 16> scale = scale_bits.template bit_cast_view<hf>();
    es::simd<XT, 256> packed;
    unpack_vnni_zero_shift(weights.template select<64, 1>(0), scale, packed);
    acc = xmx::dpas<8, 8, float>(acc, packed, a0);
    unpack_vnni_zero_shift(weights.template select<64, 1>(64), scale, packed);
    acc = xmx::dpas<8, 8, float>(acc, packed, a1);
}

// Wave-15D V4. Each workgroup computes an 8x16 partial. The last K split
// finishes the tile and resets its counter for the next in-order launch.
template <int N_TILES, int KS_WG, int WG_TH, bool USE_BF16, bool STREAM_W>
struct EsDpasDownV4Kernel {
    static_assert(N_TILES == 1 && !STREAM_W);
    static_assert(KS_WG == (USE_BF16 ? 4 : 8) && WG_TH == (USE_BF16 ? 16 : 8));
    const uint8_t* w;
    const float* x;
    float* lo;
    float* inject;
    float* partial;
    uint32_t* count;
    int weight_rows, m_count;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using XT = std::conditional_t<USE_BF16, bf, hf>;
        constexpr int blocks = dimension / 32;
        constexpr int blocks_per_thread = blocks / (KS_WG * WG_TH);
        constexpr unsigned scale_pitch = blocks * sizeof(hf) - 1;
        constexpr int tile_bytes = tile_m * tile_n * sizeof(float);
        es::slm_init<WG_TH * tile_bytes>();

        const int tiles = (weight_rows + tile_n - 1) / tile_n;
        const int group = static_cast<int>(it.get_group(0));
        const int split = group / tiles;
        const int tile = group % tiles;
        const int col = tile * tile_n;
        const int tid = static_cast<int>(it.get_local_id(0));
        const int start = (split * WG_TH + tid) * blocks_per_thread;
        const auto* qs = reinterpret_cast<const uint32_t*>(w);
        const auto* scales = reinterpret_cast<const uint32_t*>(w + size_t(weight_rows) * dimension);
        const unsigned height = weight_rows - 1;
        const unsigned x_height = m_count - 1;
        // The surface height also masks the 12 unused columns of the inject tile.
        auto scale_pairs = esx::lsc_load_2d<uint32_t, 4, 16, 1, true, false>(
            scales, scale_pitch, height, scale_pitch, start / 2, col);
        es::simd<float, 128> acc = 0.0f;
        for (int j = 0; j < blocks_per_thread; j += 2) {
            const int b = start + j;
            auto w0 = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                qs, dimension - 1, height, dimension - 1, b * 8, col);
            auto w1 = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                qs, dimension - 1, height, dimension - 1, (b + 1) * 8, col);
            auto a0 = load_input<XT, dimension>(x, x_height, b * 32);
            auto a1 = load_input<XT, dimension>(x, x_height, b * 32 + 16);
            auto a2 = load_input<XT, dimension>(x, x_height, b * 32 + 32);
            auto a3 = load_input<XT, dimension>(x, x_height, b * 32 + 48);
            es::simd<uint32_t, 16> d = scale_pairs.template select<16, 1>((j / 2) * 16);
            accumulate_block(acc, w0, es::simd<uint16_t, 16>(d & 0xffffu), a0, a1);
            accumulate_block(acc, w1, es::simd<uint16_t, 16>(d >> 16), a2, a3);
        }

        es::slm_block_store<float, 64>(tid * tile_bytes, acc.template select<64, 1>(0));
        es::slm_block_store<float, 64>(tid * tile_bytes + 256, acc.template select<64, 1>(64));
        es::barrier();

        constexpr es::properties store_policy{es::cache_hint_L1<es::cache_hint::uncached>,
                                               es::cache_hint_L2<es::cache_hint::write_back>};
        constexpr es::properties load_policy{es::cache_hint_L1<es::cache_hint::uncached>,
                                              es::cache_hint_L2<es::cache_hint::cached>};
        const int m = tid;
        if (m < m_count) {
            es::simd<float, 16> sum = es::slm_block_load<float, 16>(m * 64);
            #pragma unroll
            for (int t = 1; t < WG_TH; ++t)
                sum += es::slm_block_load<float, 16>(t * tile_bytes + m * 64);
            es::block_store<float, 16>(partial + ((tile * KS_WG + split) * tile_m + m) * tile_n, sum, store_policy);
            // Publish each writer's L1-bypassing store before the leader signals arrival.
            es::fence<es::memory_kind::global, es::fence_flush_op::none, es::fence_scope::gpu>();
        }
        es::barrier();
        if (tid == 0) {
            es::simd<uint32_t, 1> offset = 0, one = 1, zero = 0;
            auto prev = es::atomic_update<es::atomic_op::add>(count + tile, offset, one);
            const bool last = prev[0] == KS_WG - 1;
            if (last) es::atomic_update<es::atomic_op::xchg>(count + tile, offset, zero);
            es::slm_scalar_store<uint32_t>(0, last);
        }
        es::barrier();

        if (m < m_count && es::slm_scalar_load<uint32_t>(0)) {
            const float* row = partial + (tile * KS_WG * tile_m + m) * tile_n;
            es::simd<float, 16> dot = es::block_load<float, 16>(row, load_policy);
            #pragma unroll
            for (int k = 1; k < KS_WG; ++k)
                dot += es::block_load<float, 16>(row + k * tile_m * tile_n, load_policy);
            es::simd<float, 16> v = dot * 0.25f;
            if (col < low_rank) {
                es::block_store<float, 16>(lo + m * low_rank + col, v / (1.0f + es::exp(-v)));
            } else if (inject) {
                es::block_store<float, 4>(inject + m * streams, v.template select<4, 1>(0));
            }
        }
    }
};

// Wave-15D V3. Four K splits per stream, two adjacent 16-column embedding tiles.
template <int E_TILES, int KS_WG, bool USE_BF16>
struct EsDpasUpV3Kernel {
    static_assert(E_TILES == 2 && KS_WG == 4);
    static constexpr int WG_TH = streams * KS_WG;
    const uint8_t* w;
    const float* lo;
    const float* xn;
    float* cur;
    int m_count;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using XT = std::conditional_t<USE_BF16, bf, hf>;
        constexpr int tile_bytes = tile_m * tile_n * sizeof(float);
        es::slm_init<WG_TH * E_TILES * tile_bytes>();
        const int e_base = static_cast<int>(it.get_group(0)) * tile_n * E_TILES;
        const int tid = static_cast<int>(it.get_local_id(0));
        const int stream = tid / KS_WG;
        const int split = tid % KS_WG;
        const int b = split * 2;
        const auto* qs = reinterpret_cast<const uint32_t*>(w);
        const auto* scales = reinterpret_cast<const uint32_t*>(w + size_t(dimension) * low_rank);

        es::simd<uint32_t, 64> scale_pairs[E_TILES];
        es::simd<uint32_t, 128> w0[E_TILES], w1[E_TILES];
        #pragma unroll
        for (int et = 0; et < E_TILES; ++et) {
            const int col = stream * embedding + e_base + et * tile_n;
            scale_pairs[et] = es::block_load<uint32_t, 64>(scales + col * 4);
            w0[et] = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                qs, low_rank - 1, dimension - 1, low_rank - 1, b * 8, col);
            w1[et] = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                qs, low_rank - 1, dimension - 1, low_rank - 1, (b + 1) * 8, col);
        }
        const unsigned height = m_count - 1;
        auto a0 = load_input<XT, low_rank>(lo, height, b * 32);
        auto a1 = load_input<XT, low_rank>(lo, height, b * 32 + 16);
        auto a2 = load_input<XT, low_rank>(lo, height, b * 32 + 32);
        auto a3 = load_input<XT, low_rank>(lo, height, b * 32 + 48);
        #pragma unroll
        for (int et = 0; et < E_TILES; ++et) {
            es::simd<float, 128> acc = 0.0f;
            es::simd<uint32_t, 16> d = scale_pairs[et].template select<16, 4>(split);
            accumulate_block(acc, w0[et], es::simd<uint16_t, 16>(d & 0xffffu), a0, a1);
            accumulate_block(acc, w1[et], es::simd<uint16_t, 16>(d >> 16), a2, a3);
            const int base = (et * WG_TH + tid) * tile_bytes;
            es::slm_block_store<float, 64>(base, acc.template select<64, 1>(0));
            es::slm_block_store<float, 64>(base + 256, acc.template select<64, 1>(64));
        }
        es::barrier();

        const int m = tid / E_TILES;
        const int et = tid % E_TILES;
        if (m < m_count) {
            const int e = e_base + et * tile_n;
            es::simd<float, 16> sum = 0.0f;
            #pragma unroll
            for (int s = 0; s < streams; ++s) {
                const int base = (et * WG_TH + s * KS_WG) * tile_bytes + m * 64;
                es::simd<float, 16> g = es::slm_block_load<float, 16>(base);
                #pragma unroll
                for (int k = 1; k < KS_WG; ++k)
                    g += es::slm_block_load<float, 16>(base + k * tile_bytes);
                auto v = es::block_load<float, 16>(xn + (m * streams + s) * embedding + e);
                es::simd<float, 16> sigmoid = 1.0f / (1.0f + es::exp(-g));
                sum = (s == 0) ? v * sigmoid : esx::fma(v, sigmoid, sum);
            }
            es::block_store<float, 16>(cur + m * embedding + e, sum * 0.25f);
        }
    }
};

// Wave-15P (Carbon Pro). Each workgroup finishes one 16-column tile of the
// FP16 down projection in SLM, including the optional four inject rows.
struct HcDownDpasNoAtomicKernel {
    static constexpr int wg_threads = 64;
    static constexpr int tile_bytes = tile_m * tile_n * sizeof(float);

    const uint8_t* w;
    const float* x;
    float* lo;
    float* inject;
    int weight_rows, m_count;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int blocks = dimension / 32;
        constexpr unsigned scale_pitch = blocks * sizeof(hf) - 1;
        es::slm_init<wg_threads * tile_bytes>(); // 32 KiB

        const int tile = static_cast<int>(it.get_group(0));
        const int col = tile * tile_n;
        const int tid = static_cast<int>(it.get_local_id(0));
        const int start = tid * 4;

        const auto* qs = reinterpret_cast<const uint32_t*>(w);
        const auto* scales = reinterpret_cast<const uint32_t*>(w + static_cast<size_t>(weight_rows) * dimension);
        const unsigned height = static_cast<unsigned>(weight_rows - 1);
        const unsigned x_height = static_cast<unsigned>(m_count - 1);

        auto scale_pairs = esx::lsc_load_2d<uint32_t, 4, 16, 1, true, false>(
            scales, scale_pitch, height, scale_pitch, start / 2, col);
        es::simd<float, 128> acc = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; j += 2) {
            const int b = start + j;
            auto w0 = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                qs, dimension - 1, height, dimension - 1, b * 8, col);
            auto w1 = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                qs, dimension - 1, height, dimension - 1, (b + 1) * 8, col);
            auto a0 = load_input<hf, dimension>(x, x_height, b * 32);
            auto a1 = load_input<hf, dimension>(x, x_height, b * 32 + 16);
            auto a2 = load_input<hf, dimension>(x, x_height, b * 32 + 32);
            auto a3 = load_input<hf, dimension>(x, x_height, b * 32 + 48);
            es::simd<uint32_t, 16> d = scale_pairs.template select<16, 1>((j / 2) * 16);
            accumulate_block(acc, w0, es::simd<uint16_t, 16>(d & 0xffffu), a0, a1);
            accumulate_block(acc, w1, es::simd<uint16_t, 16>(d >> 16), a2, a3);
        }

        es::slm_block_store<float, 64>(static_cast<uint32_t>(tid * tile_bytes), acc.template select<64, 1>(0));
        es::slm_block_store<float, 64>(static_cast<uint32_t>(tid * tile_bytes + 256), acc.template select<64, 1>(64));
        es::barrier();

        // Keep V4's two-level FP32 sum order (eight adjacent threads per split).
        constexpr int groups = 8;
        constexpr int chunk = wg_threads / groups;
        if (tid < m_count * groups) {
            const int m = tid / groups;
            const int g = tid % groups;
            const int t0 = g * chunk;
            es::simd<float, 16> s = es::slm_block_load<float, 16>(static_cast<uint32_t>(t0 * tile_bytes + m * 64));
            #pragma unroll
            for (int dt = 1; dt < chunk; ++dt) {
                s += es::slm_block_load<float, 16>(static_cast<uint32_t>((t0 + dt) * tile_bytes + m * 64));
            }
            es::slm_block_store<float, 16>(static_cast<uint32_t>(t0 * tile_bytes + m * 64), s);
        }
        es::barrier();
        if (tid < m_count) {
            const int m = tid;
            es::simd<float, 16> sum = es::slm_block_load<float, 16>(static_cast<uint32_t>(m * 64));
            #pragma unroll
            for (int g = 1; g < groups; ++g) {
                sum += es::slm_block_load<float, 16>(static_cast<uint32_t>((g * chunk) * tile_bytes + m * 64));
            }
            es::simd<float, 16> v = sum * 0.25f;
            if (col < low_rank) {
                es::block_store<float, 16>(lo + m * low_rank + col, v / (1.0f + es::exp(-v)));
            } else if (inject) {
                es::block_store<float, 4>(inject + m * streams, v.template select<4, 1>(0));
            }
        }
    }
};

// Wave-15P (Carbon Pro). One workgroup owns all 128 columns of a signed FWHT
// block. Both the original and the rotated FP32 rows are available to consumers.
struct HcUpDpasFwht16x64Kernel {
    static constexpr int e_tiles = 8;
    static constexpr int k_splits = 2;
    static constexpr int wg_threads = e_tiles * streams * k_splits;
    static constexpr int tile_bytes = tile_m * tile_n * sizeof(float);

    const uint8_t* w;
    const float* lo;
    const float* xn;
    const int8_t* signs;
    float* cur_out;
    float* cur_rot;
    int m_count;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<wg_threads * tile_bytes>(); // 32 KiB
        const int blk = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_id(0));
        const int et = tid / (streams * k_splits);
        const int stream = (tid / k_splits) % streams;
        const int split = tid % k_splits;
        const int e_base = blk * 128;
        const int e = e_base + et * 16;
        const int col = stream * embedding + e;

        const auto* qs = reinterpret_cast<const uint32_t*>(w);
        const auto* scales = reinterpret_cast<const uint32_t*>(w + static_cast<size_t>(dimension) * low_rank);
        es::simd<uint32_t, 64> scale_pairs = es::block_load<uint32_t, 64>(scales + col * 4);
        const unsigned height = static_cast<unsigned>(m_count - 1);

        es::simd<float, 128> acc = 0.0f;
        const int b_start = split * 4;
        #pragma unroll
        for (int j = 0; j < 4; j += 2) {
            const int b = b_start + j;
            auto w0 = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                qs, low_rank - 1, dimension - 1, low_rank - 1, b * 8, col);
            auto w1 = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                qs, low_rank - 1, dimension - 1, low_rank - 1, (b + 1) * 8, col);
            auto a0 = load_input<hf, low_rank>(lo, height, b * 32);
            auto a1 = load_input<hf, low_rank>(lo, height, b * 32 + 16);
            auto a2 = load_input<hf, low_rank>(lo, height, b * 32 + 32);
            auto a3 = load_input<hf, low_rank>(lo, height, b * 32 + 48);
            es::simd<uint32_t, 16> d = scale_pairs.template select<16, 4>(b >> 1);
            accumulate_block(acc, w0, es::simd<uint16_t, 16>(d & 0xffffu), a0, a1);
            accumulate_block(acc, w1, es::simd<uint16_t, 16>(d >> 16), a2, a3);
        }

        const uint32_t base = static_cast<uint32_t>(tid * tile_bytes);
        es::slm_block_store<float, 64>(base,       acc.template select<64, 1>(0));
        es::slm_block_store<float, 64>(base + 256, acc.template select<64, 1>(64));
        es::barrier();

        // Each thread writes 16 columns of one token's unrotated activation.
        const int m = tid / e_tiles;
        const int t_et = tid % e_tiles;
        es::simd<float, 16> out16 = 0.0f;
        if (m < m_count) {
            const int te = e_base + t_et * 16;
            #pragma unroll
            for (int s = 0; s < streams; ++s) {
                const uint32_t sb = static_cast<uint32_t>((t_et * 8 + s * k_splits) * tile_bytes + m * 64);
                es::simd<float, 16> g = es::slm_block_load<float, 16>(sb)
                                      + es::slm_block_load<float, 16>(sb + static_cast<uint32_t>(tile_bytes));
                const es::simd<float, 16> v = es::block_load<float, 16>(xn + (static_cast<size_t>(m) * streams + s) * embedding + te);
                const es::simd<float, 16> sig = 1.0f / (1.0f + es::exp(-g));
                out16 = (s == 0) ? (v * sig) : esx::fma(v, sig, out16);
            }
            out16 *= 0.25f;
            es::block_store<float, 16>(cur_out + static_cast<size_t>(m) * embedding + te, out16);
        }
        es::barrier(); // All DPAS partial reads must finish before SLM is reused for FWHT.
        if (m < m_count) {
            es::slm_block_store<float, 16>(static_cast<uint32_t>((m * 128 + t_et * 16) * 4), out16);
        }
        es::barrier();
        if (tid < m_count) {
            constexpr auto al = es::properties{es::alignment<16>};
            es::simd<float, 128> v = es::slm_block_load<float, 128>(static_cast<uint32_t>(tid * 128 * 4));
            es::simd<int8_t, 128> s8 = es::block_load<int8_t, 128>(signs + e_base);
            ::b70::detail::fwht_inplace_esimd<128>(v, s8);
            es::block_store<float, 128>(cur_rot + static_cast<size_t>(tid) * embedding + e_base, v, al);
        }
    }
};

// The graph checks the actual Q8_0_P shape, M in [5,8], and queue ordering
// before submission. weight_rows describes the stored scale-plane offset.
inline sycl::event launch_down(sycl::queue& q, const uint8_t* w, const float* x, float* lo,
                               float* inject, float* partial, uint32_t* count,
                               int weight_rows, int m, bool bf16) {
    const size_t tiles = (weight_rows + tile_n - 1) / tile_n;
    if (bf16) {
        return q.parallel_for(sycl::nd_range<1>(tiles * 4 * 16, 16),
            EsDpasDownV4Kernel<1, 4, 16, true, false>{w, x, lo, inject, partial, count, weight_rows, m});
    }
    return q.parallel_for(sycl::nd_range<1>(tiles * 8 * 8, 8),
        EsDpasDownV4Kernel<1, 8, 8, false, false>{w, x, lo, inject, partial, count, weight_rows, m});
}

inline sycl::event launch_up(sycl::queue& q, const uint8_t* w, const float* lo, const float* xn,
                             float* cur, int m, bool bf16) {
    constexpr size_t tiles = embedding / (2 * tile_n);
    const sycl::nd_range<1> range(tiles * 16, 16);
    if (bf16)
        return q.parallel_for(range, EsDpasUpV3Kernel<2, 4, true>{w, lo, xn, cur, m});
    return q.parallel_for(range, EsDpasUpV3Kernel<2, 4, false>{w, lo, xn, cur, m});
}

inline sycl::event launch_down_noatomic(sycl::queue& q, const uint8_t* w, const float* x, float* lo,
                                        float* inject, int weight_rows, int m) {
    const size_t tiles = (weight_rows + tile_n - 1) / tile_n;
    constexpr int wg = HcDownDpasNoAtomicKernel::wg_threads;
    return q.parallel_for(sycl::nd_range<1>(tiles * wg, wg),
        HcDownDpasNoAtomicKernel{w, x, lo, inject, weight_rows, m});
}

inline sycl::event launch_up_fwht(sycl::queue& q, const uint8_t* w, const float* lo, const float* xn,
                                  const int8_t* signs, float* cur, float* rot, int m) {
    constexpr int blocks = embedding / (HcUpDpasFwht16x64Kernel::e_tiles * tile_n);
    constexpr int wg = HcUpDpasFwht16x64Kernel::wg_threads;
    return q.parallel_for(sycl::nd_range<1>(blocks * wg, wg),
        HcUpDpasFwht16x64Kernel{w, lo, xn, signs, cur, rot, m});
}

} // namespace b70::hc_dpas_m8
