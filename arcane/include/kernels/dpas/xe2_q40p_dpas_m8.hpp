#pragma once

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>

// Carbon Pro's Wave-15F Card-5 kernels for DFlash-2 draft projections.
// q40p_dpas_kernels.hpp SHA256 098aea00c5405b23a5a27ea93f9a245afd8e8c8df717c0a9c601c1a055198654
// X is row-major FP32. The hardware 2D load zero-fills rows beyond M and
// the reduction stores only live rows. No padding or global scratch is needed.
namespace b70::q40p_dpas_m8 {

namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

ESIMD_INLINE void unpack_q40p_vnni_f16(
    es::simd<uint32_t, 16> w0,
    es::simd<uint32_t, 16> w1,
    es::simd<sycl::half, 32> d2,
    es::simd<sycl::half, 256>& b
) SYCL_ESIMD_FUNCTION {
    using hf = sycl::half;
    const es::simd<uint32_t, 16> w0_lo = w0 & 0x0F0F0F0Fu;
    const es::simd<uint32_t, 16> w0_hi = (w0 >> 4u) & 0x0F0F0F0Fu;
    const es::simd<uint32_t, 16> w1_lo = w1 & 0x0F0F0F0Fu;
    const es::simd<uint32_t, 16> w1_hi = (w1 >> 4u) & 0x0F0F0F0Fu;

    const es::simd<hf, 32> neg1032(hf(-1032.0f));
    auto emit = [&](int pair, es::simd<uint32_t, 16> bits) SYCL_ESIMD_FUNCTION {
        bits |= 0x64006400u;
        const es::simd<hf, 32> q_sub = bits.template bit_cast_view<hf>() + neg1032;
        b.template select<32, 1>(pair * 32) = q_sub * d2;
    };
    emit(0, (w0_lo & 0x00FFu) | ((w0_lo & 0xFF00u) << 8u));
    emit(1, ((w0_lo & 0x00FF0000u) >> 16u) | ((w0_lo & 0xFF000000u) >> 8u));
    emit(2, (w0_hi & 0x00FFu) | ((w0_hi & 0xFF00u) << 8u));
    emit(3, ((w0_hi & 0x00FF0000u) >> 16u) | ((w0_hi & 0xFF000000u) >> 8u));
    emit(4, (w1_lo & 0x00FFu) | ((w1_lo & 0xFF00u) << 8u));
    emit(5, ((w1_lo & 0x00FF0000u) >> 16u) | ((w1_lo & 0xFF000000u) >> 8u));
    emit(6, (w1_hi & 0x00FFu) | ((w1_hi & 0xFF00u) << 8u));
    emit(7, ((w1_hi & 0x00FF0000u) >> 16u) | ((w1_hi & 0xFF000000u) >> 8u));
}

template <int N_TILES, int WG_TH>
struct EsimdQ40PDpasKernel {
    static_assert(N_TILES == 1 || N_TILES == 4);
    static_assert(WG_TH == 8 || WG_TH == 16);

    const uint32_t* q_pack; // [K/8, N]
    const uint16_t* d_pack; // [K/32, N] FP16
    const float* X;         // [M, K]
    float* Y;               // [M, N]
    int N, K, M;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using hf = sycl::half;
        constexpr int NT = 16 * N_TILES;
        constexpr int SLM_BYTES = WG_TH * N_TILES * 512;
        static_assert(SLM_BYTES <= 64 * 1024);
        es::slm_init<SLM_BYTES>();

        const size_t n0 = it.get_group(0) * NT;
        const int tid = static_cast<int>(it.get_local_id(0));

        const size_t N_sz = static_cast<size_t>(N);
        const unsigned x_surf_w = static_cast<unsigned>(static_cast<size_t>(K) * sizeof(float)) - 1u;
        const unsigned x_surf_h = static_cast<unsigned>(M) - 1u;

        es::simd<float, 128> acc[N_TILES];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[nt] = 0.0f;

        auto load_q = [&](size_t off) SYCL_ESIMD_FUNCTION -> es::simd<uint32_t, NT> {
            return es::block_load<uint32_t, NT>(q_pack + off);
        };

        const int n_urows = K / 64;
        const int u_per_th = (n_urows + WG_TH - 1) / WG_TH;
        const int ur_start = tid * u_per_th;
        const int ur_end = (ur_start + u_per_th < n_urows) ? (ur_start + u_per_th) : n_urows;
        for (int ur = ur_start; ur < ur_end; ++ur) {
            es::simd<uint16_t, NT> dw0 = es::block_load<uint16_t, NT>(d_pack + (static_cast<size_t>(ur) * 2) * N_sz + n0);
            es::simd<uint16_t, NT> dw1 = es::block_load<uint16_t, NT>(d_pack + (static_cast<size_t>(ur) * 2 + 1) * N_sz + n0);
            es::simd<hf, NT> df0 = dw0.template bit_cast_view<hf>();
            es::simd<hf, NT> df1 = dw1.template bit_cast_view<hf>();

            const size_t r_ur = static_cast<size_t>(ur) * 8;
            es::simd<uint32_t, NT> qw0 = load_q(r_ur * N_sz + n0);
            es::simd<uint32_t, NT> qw1 = load_q((r_ur + 1) * N_sz + n0);

            #pragma unroll
            for (int g_idx = 0; g_idx < 4; ++g_idx) {
                const size_t k_g = (r_ur + g_idx * 2) * 8;
                const es::simd<float, 128> xf = esx::lsc_load_2d<float, 16, 8, 1, false, false>(
                    X, x_surf_w, x_surf_h, x_surf_w, static_cast<int>(k_g), 0);

                es::simd<uint32_t, NT> qw0_n = 0u, qw1_n = 0u;
                if (g_idx < 3) {
                    const size_t rn = r_ur + (g_idx + 1) * 2;
                    qw0_n = load_q(rn * N_sz + n0);
                    qw1_n = load_q((rn + 1) * N_sz + n0);
                }

                const es::simd<hf, 128> a(es::min(es::max(xf, -65504.0f), 65504.0f));
                es::simd<hf, NT>& df = (g_idx < 2) ? df0 : df1;
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    es::simd<hf, 32> d2;
                    d2.template select<16, 2>(0) = df.template select<16, 1>(nt * 16);
                    d2.template select<16, 2>(1) = df.template select<16, 1>(nt * 16);
                    es::simd<hf, 256> b;
                    unpack_q40p_vnni_f16(
                        qw0.template select<16, 1>(nt * 16),
                        qw1.template select<16, 1>(nt * 16),
                        d2, b);
                    acc[nt] = xmx::dpas<8, 8, float>(acc[nt], b, a);
                }
                if (g_idx < 3) { qw0 = qw0_n; qw1 = qw1_n; }
            }
        }

        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const uint32_t base = static_cast<uint32_t>((nt * WG_TH + tid) * 512);
            es::slm_block_store<float, 64>(base,       acc[nt].template select<64, 1>(0));
            es::slm_block_store<float, 64>(base + 256, acc[nt].template select<64, 1>(64));
        }
        es::barrier();

        const int total_tasks = M * N_TILES;
        for (int task = tid; task < total_tasks; task += WG_TH) {
            const int m  = task / N_TILES;
            const int nt = task % N_TILES;
            es::simd<float, 16> sum = es::slm_block_load<float, 16>(
                static_cast<uint32_t>((nt * WG_TH) * 512 + m * 64));
            #pragma unroll
            for (int t = 1; t < WG_TH; ++t) {
                sum += es::slm_block_load<float, 16>(
                    static_cast<uint32_t>((nt * WG_TH + t) * 512 + m * 64));
            }
            es::block_store<float, 16>(Y + static_cast<size_t>(m) * N_sz + n0 + nt * 16, sum);
        }
    }
};

// Row-major Q8_0_P consists of [N, K] int8 followed by [N, K/32] FP16 scales.
ESIMD_INLINE void unpack_q80p_vnni_f16(
    es::simd<uint32_t, 64> w_dwords, // 4 K-dwords x 16 N-cols (transposed from [16 N-rows, 4 dwords])
    es::simd<sycl::half, 32> d2,
    es::simd<sycl::half, 256>& b
) SYCL_ESIMD_FUNCTION {
    using hf = sycl::half;
    const es::simd<hf, 32> neg1152(hf(-1152.0f));
    #pragma unroll
    for (int kd = 0; kd < 4; ++kd) {
        es::simd<uint32_t, 16> u = w_dwords.template select<16, 1>(kd * 16) ^ 0x80808080u;
        es::simd<uint32_t, 16> b01 = ((u & 0x00FFu) | ((u & 0xFF00u) << 8u)) | 0x64006400u;
        es::simd<uint32_t, 16> b23 = (((u & 0x00FF0000u) >> 16u) | ((u & 0xFF000000u) >> 8u)) | 0x64006400u;
        b.template select<32, 1>((kd * 2 + 0) * 32) = (b01.template bit_cast_view<hf>() + neg1152) * d2;
        b.template select<32, 1>((kd * 2 + 1) * 32) = (b23.template bit_cast_view<hf>() + neg1152) * d2;
    }
}

template <int N_TILES, int WG_TH>
struct EsimdQ80PDpasKernel {
    static_assert(N_TILES == 1);
    static_assert(WG_TH == 8 || WG_TH == 16 || WG_TH == 32);

    const uint8_t* W_i8;    // [N, K]
    const uint16_t* d_pack; // [N, K/32]
    const float* X;         // [M, K]
    float* Y;               // [M, N]
    int N, K, M;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using hf = sycl::half;
        constexpr int NT = 16 * N_TILES;
        constexpr int SLM_BYTES = WG_TH * N_TILES * 512;
        static_assert(SLM_BYTES <= 64 * 1024);
        es::slm_init<SLM_BYTES>();

        const size_t n0 = it.get_group(0) * NT;
        const int tid = static_cast<int>(it.get_local_id(0));

        const unsigned x_surf_w = static_cast<unsigned>(static_cast<size_t>(K) * sizeof(float)) - 1u;
        const unsigned x_surf_h = static_cast<unsigned>(M) - 1u;
        const unsigned w_surf_w = static_cast<unsigned>(K) - 1u;
        const unsigned w_surf_h = static_cast<unsigned>(N) - 1u;
        const unsigned d_surf_w = static_cast<unsigned>(static_cast<size_t>(K / 32) * sizeof(uint16_t)) - 1u;
        const unsigned d_surf_h = static_cast<unsigned>(N) - 1u;
        const uint32_t* W_u32 = reinterpret_cast<const uint32_t*>(W_i8);

        es::simd<float, 128> acc[N_TILES];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[nt] = 0.0f;

        // Each thread owns whole scale pairs, including when the number
        // of pairs is not divisible by WG_TH.
        const int pairs = K / 64;
        const int pairs_per_thread = (pairs + WG_TH - 1) / WG_TH;
        const int start = tid * pairs_per_thread;
        const int end = start + pairs_per_thread < pairs ? start + pairs_per_thread : pairs;
        for (int pair = start; pair < end; ++pair) {
            const size_t blk_even = static_cast<size_t>(pair) * 2;
            es::simd<uint16_t, 32> dw;
            // The narrow packed scale plane has less than a cache line per
            // row for K < 1024. Gather one dword (two FP16 scales) per row.
            if (K < 1024) {
                const size_t row_bytes = static_cast<size_t>(K) / 16;
                const es::simd<size_t, 16> row_offsets(0, row_bytes);
                const uint16_t* first = d_pack + n0 * static_cast<size_t>(K / 32) + blk_even;
                auto packed = es::gather<uint32_t, 16>(reinterpret_cast<const uint32_t*>(first), row_offsets);
                dw = packed.template bit_cast_view<uint16_t>();
            } else {
                dw = esx::lsc_load_2d<uint16_t, 2, 16, 1, false, false>(
                    d_pack, d_surf_w, d_surf_h, d_surf_w, static_cast<int>(blk_even), static_cast<int>(n0));
            }
            for (int sb = 0; sb < 2; ++sb) {
                const size_t k_blk = (blk_even + sb) * 32;
                const es::simd<float, 128> xf0 = esx::lsc_load_2d<float, 16, 8, 1, false, false>(
                    X, x_surf_w, x_surf_h, x_surf_w, static_cast<int>(k_blk), 0);
                const es::simd<float, 128> xf1 = esx::lsc_load_2d<float, 16, 8, 1, false, false>(
                    X, x_surf_w, x_surf_h, x_surf_w, static_cast<int>(k_blk + 16), 0);
                const es::simd<hf, 128> a0(es::min(es::max(xf0, -65504.0f), 65504.0f));
                const es::simd<hf, 128> a1(es::min(es::max(xf1, -65504.0f), 65504.0f));

                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    es::simd<uint32_t, 128> wt = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                        W_u32, w_surf_w, w_surf_h, w_surf_w, static_cast<int>(k_blk / 4), static_cast<int>(n0 + nt * 16));
                    es::simd<uint16_t, 16> dw_sub = dw.template select<16, 2>(sb);
                    es::simd<hf, 16> d_hf = dw_sub.template bit_cast_view<hf>();
                    es::simd<hf, 32> d2;
                    d2.template select<16, 2>(0) = d_hf;
                    d2.template select<16, 2>(1) = d_hf;
                    es::simd<hf, 256> b;
                    unpack_q80p_vnni_f16(wt.template select<64, 1>(0), d2, b);
                    acc[nt] = xmx::dpas<8, 8, float>(acc[nt], b, a0);
                    unpack_q80p_vnni_f16(wt.template select<64, 1>(64), d2, b);
                    acc[nt] = xmx::dpas<8, 8, float>(acc[nt], b, a1);
                }
            }
        }

        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const uint32_t base = static_cast<uint32_t>((nt * WG_TH + tid) * 512);
            es::slm_block_store<float, 64>(base,       acc[nt].template select<64, 1>(0));
            es::slm_block_store<float, 64>(base + 256, acc[nt].template select<64, 1>(64));
        }
        es::barrier();

        const size_t N_sz = static_cast<size_t>(N);
        const int total_tasks = M * N_TILES;
        for (int task = tid; task < total_tasks; task += WG_TH) {
            const int m  = task / N_TILES;
            const int nt = task % N_TILES;
            es::simd<float, 16> sum = es::slm_block_load<float, 16>(
                static_cast<uint32_t>((nt * WG_TH) * 512 + m * 64));
            #pragma unroll
            for (int t = 1; t < WG_TH; ++t) {
                sum += es::slm_block_load<float, 16>(
                    static_cast<uint32_t>((nt * WG_TH + t) * 512 + m * 64));
            }
            es::block_store<float, 16>(Y + static_cast<size_t>(m) * N_sz + n0 + nt * 16, sum);
        }
    }
};

enum class Format { q40p, q80p };

struct Tile {
    int n_tiles;
    int wg_threads;
};

constexpr Tile select_tile(Format format, int N, int K) {
    if (format == Format::q40p) {
        if (N >= 8192 && N % 64 == 0) return {4, 8};
        if (N <= 2048 && K % 512 == 0) return {1, 16};
    } else {
        if (N <= 512 && K >= 1024) return {1, 32};
        if (N <= 2048 && K >= 512) return {1, 16};
    }
    return {1, 8};
}

inline bool can_launch(Format format, bool in_order, const void* packed, const float* X, const float* Y,
                       int N, int K, int M) {
    // Q4_0_P's producer packs K in multiples of 256. For Q8_0_P this makes
    // the scale pitch K/16 a multiple of 16 bytes and gives full 64-K pairs.
    constexpr int surface_max = 1 << 24;
    if (!in_order || M < 1 || M > 8 || N <= 0 || N % 16 != 0 || K <= 0 || K % 256 != 0 ||
        K > surface_max / static_cast<int>(sizeof(float))) return false;
    if (format == Format::q80p && N > surface_max) return false;
    // N % 16 and K % 256 also preserve base alignment at both scale planes.
    auto aligned = [](const void* p, size_t bytes) {
        return p != nullptr && reinterpret_cast<uintptr_t>(p) % bytes == 0;
    };
    return aligned(packed, format == Format::q80p ? 64 : 16) && aligned(X, 64) && aligned(Y, 16);
}

inline std::optional<sycl::event> launch_q40p(sycl::queue& q, const void* packed, const float* X,
                                              float* Y, int N, int K, int M) {
    if (!can_launch(Format::q40p, q.is_in_order(), packed, X, Y, N, K, M)) return std::nullopt;
    const auto* weights = static_cast<const uint32_t*>(packed);
    const auto* scales = reinterpret_cast<const uint16_t*>(
        static_cast<const uint8_t*>(packed) + static_cast<size_t>(N) * static_cast<size_t>(K / 2));
    auto launch = [&]<int NT, int WG>() {
        const size_t groups = static_cast<size_t>(N) / (16 * NT);
        return q.parallel_for(sycl::nd_range<1>(groups * WG, WG),
                              EsimdQ40PDpasKernel<NT, WG>{weights, scales, X, Y, N, K, M});
    };
    const auto tile = select_tile(Format::q40p, N, K);
    if (tile.n_tiles == 4) return launch.template operator()<4, 8>();
    if (tile.wg_threads == 16) return launch.template operator()<1, 16>();
    return launch.template operator()<1, 8>();
}

inline std::optional<sycl::event> launch_q80p(sycl::queue& q, const void* packed, const float* X,
                                              float* Y, int N, int K, int M) {
    if (!can_launch(Format::q80p, q.is_in_order(), packed, X, Y, N, K, M)) return std::nullopt;
    const auto* weights = static_cast<const uint8_t*>(packed);
    const auto* scales = reinterpret_cast<const uint16_t*>(weights + static_cast<size_t>(N) * static_cast<size_t>(K));
    auto launch = [&]<int WG>() {
        const size_t groups = static_cast<size_t>(N) / 16;
        return q.parallel_for(sycl::nd_range<1>(groups * WG, WG),
                              EsimdQ80PDpasKernel<1, WG>{weights, scales, X, Y, N, K, M});
    };
    const auto tile = select_tile(Format::q80p, N, K);
    if (tile.wg_threads == 32) return launch.template operator()<32>();
    if (tile.wg_threads == 16) return launch.template operator()<16>();
    return launch.template operator()<8>();
}

} // namespace b70::q40p_dpas_m8
