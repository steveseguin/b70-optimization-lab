#pragma once
// Wave-15Q Track C (Carbon Pro): Zero-Repack Q8_0_P ESIMD xmx::dpas GEMM for M = 1..8 (and M > 8 sliced).
//
// Features:
//   - Operates directly on existing GGML_Q8_0_P weights in-place:
//     * 0 B extra permanent VRAM, 0 B temp scratch, 0 ms repack/unrepack overhead.
//     * Supports partial 16-column tiles via hardware 2D clamping and a scalar tail
//       and arbitrary K % 256 == 0 (K <= 4,194,304) with 64B-aligned W, D, and X.
//   - Uses Xe2 hardware 2D LSC transpose loads (esx::lsc_load_2d<uint32_t, 8, 16, 1, true>)
//     + branchless XOR/OR bit-hack int8 -> FP16 VNNI unpacking + xmx::dpas<8, RC, float>.
//   - Dedicated RC = 4 (M = 1..4) and RC = 8 (M = 5..8) specializations, K-split in SLM with
//     M-independent WG_K selection (0-ULP deterministic between plain decode M=1 and verify M=1+k).
//   - Strict grf_size<128> with 0 B register spill across all instantiations.

#include "device.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace b70::q8p_dpas {

namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

using hf = sycl::half;

// A shortlist can write fewer rows than the physical shard. Its scale plane and
// reduction geometry still belong to the full shard.
inline bool can_launch_q8p_dpas_m8(const sycl::queue& q, uint32_t wtype,
                                   const void* W, const float* X, const float* Y,
                                   int N, int K, int M, const float* bias = nullptr,
                                   int weight_rows = 0) {
    constexpr int max_extent = 1 << 24;
    if (weight_rows == 0) weight_rows = N;
    if (wtype != GGML_Q8_0_P || !W || !X || !Y || !q.is_in_order() ||
        M < 1 || N < 16 || N > max_extent || weight_rows < N ||
        K < 256 || K % 256 != 0 || K > max_extent / static_cast<int>(sizeof(float)))
        return false;
    const uintptr_t w = reinterpret_cast<uintptr_t>(W);
    const uintptr_t scales = w + static_cast<size_t>(weight_rows) * K;
    // Every full-tile block store requires a 16-byte aligned row start.
    return ((w | scales | reinterpret_cast<uintptr_t>(X)) & 63u) == 0 &&
           ((reinterpret_cast<uintptr_t>(Y) | reinterpret_cast<uintptr_t>(bias)) & 15u) == 0 &&
           (M == 1 || N % 4 == 0);
}

// -----------------------------------------------------------------------------
// ESIMD Helpers
// -----------------------------------------------------------------------------
template <int RC>
ESIMD_INLINE es::simd<hf, RC * 16> load_x_tile_hf(
    const float* X, unsigned x_surf_w, unsigned x_surf_h, int k_off
) SYCL_ESIMD_FUNCTION {
    const es::simd<float, RC * 16> xf = esx::lsc_load_2d<float, 16, RC, 1, false, false>(
        X, x_surf_w, x_surf_h, x_surf_w, k_off, 0);
    return es::simd<hf, RC * 16>(es::min(es::max(xf, -65504.0f), 65504.0f));
}

template <int RC>
ESIMD_INLINE void scale_acc_rc(
    es::simd<float, RC * 16>& acc,
    es::simd<float, RC * 16> sub_acc,
    const es::simd<float, 16>& df
) SYCL_ESIMD_FUNCTION {
    #pragma unroll
    for (int m = 0; m < RC; ++m) {
        const es::simd<float, 16> a_m = acc.template select<16, 1>(m * 16);
        const es::simd<float, 16> s_m = sub_acc.template select<16, 1>(m * 16);
        acc.template select<16, 1>(m * 16) = esx::fma(df, s_m, a_m);
    }
}

// Converts 16x16 int8 block (64 uint32_t transposed: 16 rows x 4 dwords per row) into
// VNNI-2 FP16 B-matrix [8][16][2] using exact FP16 bias 1024 + (q ^ 0x80) - 1152.
ESIMD_INLINE void unpack_q8_vnni_16(es::simd<uint32_t, 64> w4, es::simd<hf, 256>& bw) SYCL_ESIMD_FUNCTION {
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

template <int RC, int WG_K>
ESIMD_INLINE void epilogue_reduce_store(
    int tid, int n0, int N, int M,
    es::simd<float, RC * 16>& acc,
    float* Y, const float* bias, bool add_to_y
) SYCL_ESIMD_FUNCTION {
    const size_t N_sz = static_cast<size_t>(N);
    const int n_rem = (N - n0 < 16) ? (N - n0) : 16;

    auto write_row = [&](int m, es::simd<float, 16> rv) SYCL_ESIMD_FUNCTION {
        float* dst = Y + static_cast<size_t>(m) * N_sz + n0;
        if (n_rem == 16) {
            if (bias != nullptr) rv += es::block_load<float, 16>(bias + n0);
            if (add_to_y)        rv += es::block_load<float, 16>(dst);
            es::block_store<float, 16>(dst, rv);
        } else {
            for (int c = 0; c < n_rem; ++c) {
                float v = rv[c];
                if (bias != nullptr) v += bias[n0 + c];
                if (add_to_y)        v += dst[c];
                dst[c] = v;
            }
        }
    };

    if constexpr (WG_K == 1) {
        if (n0 >= N) return;
        for (int m = 0; m < M; ++m) {
            write_row(m, acc.template select<16, 1>(m * 16));
        }
    } else {
        constexpr uint32_t STRIDE_BYTES = static_cast<uint32_t>(RC * 16 * 4);
        const uint32_t base = static_cast<uint32_t>(tid) * STRIDE_BYTES;
        es::slm_block_store<float, 64>(base + 0u, acc.template select<64, 1>(0));
        if constexpr (RC == 8) {
            es::slm_block_store<float, 64>(base + 256u, acc.template select<64, 1>(64));
        }
        es::barrier();
        if (n0 >= N) return;
        for (int m = tid; m < M; m += WG_K) {
            es::simd<float, 16> sum = es::slm_block_load<float, 16>(static_cast<uint32_t>(m) * 64u);
            #pragma unroll
            for (int t = 1; t < WG_K; ++t) {
                sum += es::slm_block_load<float, 16>(static_cast<uint32_t>(t) * STRIDE_BYTES + static_cast<uint32_t>(m) * 64u);
            }
            write_row(m, sum);
        }
    }
}

// -----------------------------------------------------------------------------
// Zero-Repack Q8_0_P ESIMD DPAS Kernel (RC = 4 or 8)
// -----------------------------------------------------------------------------
template <int RC, int WG_K>
struct EsimdQ8PDpasKernel {
    static_assert(RC == 4 || RC == 8);
    static_assert(WG_K >= 1 && WG_K <= 24);

    const uint8_t* W;
    const uint32_t* D32;
    const float* X;
    float* Y;
    const float* bias;
    int N, K, M;
    bool add_to_y;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        if constexpr (WG_K > 1) es::slm_init<static_cast<uint32_t>(WG_K * RC * 16 * 4)>();
        const int tid = static_cast<int>(it.get_local_id(1));
        const int n0  = static_cast<int>(it.get_group(0)) * 16;
        const int nb  = K / 32;
        const int n_pairs = nb >> 1;

        const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W);
        const unsigned w_surf_w = static_cast<unsigned>(K) - 1u;
        const unsigned w_surf_h = static_cast<unsigned>(N) - 1u;
        const unsigned d_surf_w = static_cast<unsigned>(nb * 2) - 1u;
        const unsigned x_surf_w = static_cast<unsigned>(static_cast<size_t>(K) * sizeof(float)) - 1u;
        const unsigned x_surf_h = static_cast<unsigned>(M) - 1u;

        es::simd<float, RC * 16> acc = 0.0f;

        if (n0 < N) {
            #pragma nounroll
            for (int p = tid; p < n_pairs; p += WG_K) {
                const int b0 = p * 2;
                const int k0 = b0 * 32;
                const es::simd<hf, RC * 16> a0 = load_x_tile_hf<RC>(X, x_surf_w, x_surf_h, k0 + 0);
                const es::simd<hf, RC * 16> a1 = load_x_tile_hf<RC>(X, x_surf_w, x_surf_h, k0 + 16);
                const es::simd<hf, RC * 16> a2 = load_x_tile_hf<RC>(X, x_surf_w, x_surf_h, k0 + 32);
                const es::simd<hf, RC * 16> a3 = load_x_tile_hf<RC>(X, x_surf_w, x_surf_h, k0 + 48);

                es::simd<uint32_t, 16> dp = esx::lsc_load_2d<uint32_t, 1, 16, 1, true, false>(
                    D32, d_surf_w, w_surf_h, d_surf_w, p, n0);
                es::simd<uint32_t, 128> w_tr0 = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                    W32, w_surf_w, w_surf_h, w_surf_w, b0 * 8, n0);
                es::simd<uint32_t, 128> w_tr1 = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                    W32, w_surf_w, w_surf_h, w_surf_w, (b0 + 1) * 8, n0);

                es::simd<uint16_t, 16> d0_u = dp & 0xFFFFu;
                es::simd<uint16_t, 16> d1_u = dp >> 16u;
                const es::simd<float, 16> d0_f = es::simd<float, 16>(d0_u.template bit_cast_view<hf>());
                const es::simd<float, 16> d1_f = es::simd<float, 16>(d1_u.template bit_cast_view<hf>());

                es::simd<hf, 256> bw;
                unpack_q8_vnni_16(w_tr0.template select<64, 1>(0), bw);
                es::simd<float, RC * 16> sub0 = xmx::dpas<8, RC, float>(es::simd<float, RC * 16>(0.0f), bw, a0);
                unpack_q8_vnni_16(w_tr0.template select<64, 1>(64), bw);
                sub0 = xmx::dpas<8, RC, float>(sub0, bw, a1);
                scale_acc_rc<RC>(acc, sub0, d0_f);

                unpack_q8_vnni_16(w_tr1.template select<64, 1>(0), bw);
                es::simd<float, RC * 16> sub1 = xmx::dpas<8, RC, float>(es::simd<float, RC * 16>(0.0f), bw, a2);
                unpack_q8_vnni_16(w_tr1.template select<64, 1>(64), bw);
                sub1 = xmx::dpas<8, RC, float>(sub1, bw, a3);
                scale_acc_rc<RC>(acc, sub1, d1_f);
            }
        }

        epilogue_reduce_store<RC, WG_K>(tid, n0, N, M, acc, Y, bias, add_to_y);
    }
};

// -----------------------------------------------------------------------------
// Launchers & Dispatch
// -----------------------------------------------------------------------------
// M-independent WG_K selection ensures 0-ULP determinism between plain M=1 and verify M=1+k.
inline int select_wg_k(int N, int K) {
    const int n_pairs = K / 64;
    if (N >= 65536) {
        if ((n_pairs % 8) == 0) return 8;
        if ((n_pairs % 5) == 0) return 5;
        return 4;
    }
    if ((n_pairs % 20) == 0) return 20;
    if ((n_pairs % 24) == 0) return 24;
    if ((n_pairs % 16) == 0) return 16;
    if ((n_pairs % 10) == 0) return 10;
    if ((n_pairs % 8)  == 0) return 8;
    return 4;
}

template <int RC, int WG_K>
inline sycl::event launch_q8p_dpas_slice(
    sycl::queue& q,
    const uint8_t* W, const uint32_t* scales, const float* X, float* Y,
    int N, int K, int M_slice, const float* bias, bool add_to_y
) {
    const size_t g_n = static_cast<size_t>((N + 15) / 16);
    const sycl::nd_range<2> rng(sycl::range<2>(g_n, WG_K), sycl::range<2>(1u, WG_K));
    return q.parallel_for(rng, EsimdQ8PDpasKernel<RC, WG_K>{W, scales, X, Y, bias, N, K, M_slice, add_to_y});
}

template <int RC>
inline sycl::event dispatch_wgk_rc(
    sycl::queue& q,
    const uint8_t* W, const uint32_t* scales, const float* X, float* Y,
    int N, int K, int M_slice, int wg_k,
    const float* bias, bool add_to_y
) {
    if (wg_k == 24) return launch_q8p_dpas_slice<RC, 24>(q, W, scales, X, Y, N, K, M_slice, bias, add_to_y);
    if (wg_k == 20) return launch_q8p_dpas_slice<RC, 20>(q, W, scales, X, Y, N, K, M_slice, bias, add_to_y);
    if (wg_k == 16) return launch_q8p_dpas_slice<RC, 16>(q, W, scales, X, Y, N, K, M_slice, bias, add_to_y);
    if (wg_k == 10) return launch_q8p_dpas_slice<RC, 10>(q, W, scales, X, Y, N, K, M_slice, bias, add_to_y);
    if (wg_k == 8)  return launch_q8p_dpas_slice<RC, 8>(q, W, scales, X, Y, N, K, M_slice, bias, add_to_y);
    if (wg_k == 5)  return launch_q8p_dpas_slice<RC, 5>(q, W, scales, X, Y, N, K, M_slice, bias, add_to_y);
    return launch_q8p_dpas_slice<RC, 4>(q, W, scales, X, Y, N, K, M_slice, bias, add_to_y);
}

inline bool launch_q8p_dpas_m8(
    sycl::queue& q, uint32_t wtype,
    const uint8_t* W, const float* X, float* Y,
    int N, int K, int M,
    const float* bias = nullptr, bool add_to_y = false, int weight_rows = 0
) {
    if (weight_rows == 0) weight_rows = N;
    if (!can_launch_q8p_dpas_m8(q, wtype, W, X, Y, N, K, M, bias, weight_rows))
        return false;

    const auto* scales = reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(weight_rows) * K);
    const int wg_k = select_wg_k(weight_rows, K);
    for (int row = 0; row < M;) {
        const int count = std::min(8, M - row);
        const float* xp = X + static_cast<size_t>(row) * static_cast<size_t>(K);
        float* yp = Y + static_cast<size_t>(row) * static_cast<size_t>(N);
        auto ev = count <= 4
            ? dispatch_wgk_rc<4>(q, W, scales, xp, yp, N, K, count, wg_k, bias, add_to_y)
            : dispatch_wgk_rc<8>(q, W, scales, xp, yp, N, K, count, wg_k, bias, add_to_y);
        ::b70::prof_emit(ev);
        row += count;
    }
    return true;
}

} // namespace b70::q8p_dpas
