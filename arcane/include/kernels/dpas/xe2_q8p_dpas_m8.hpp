#pragma once
// Gemini Carbon Pro, Wave-15R Track C, Card 5. Generalized zero-repack Q8_0_P ESIMD xmx::dpas GEMM.
// Submitted header SHA-256 af99dbdd8280b18aba0fd1d762ff77d6a2e075be3332412460e04d9366bf47e0.
// Supports Gemma-4 26B-A4B (K % 64 == 0 incl. wdown K=2112, K=2816, K=4096/8192, M=1..8 & M>8),
// Qwen3.8-27B (K=5120, K=6144), and Qwen4 (K=2048, K=4096) directly in-place on GGML_Q8_0_P.
//
// Features:
//   - 0 B extra permanent VRAM, 0 B temp scratch, 0 ms repack/unrepack overhead.
//   - Arbitrary N >= 16 (non-multiples of 16 via hardware 2D clamping + scalar tail epilogue)
//     and arbitrary K % 64 == 0 (K <= 4,194,304) with 64B-aligned W and X (D is 64B-aligned automatically).
//   - Xe2 hardware 2D LSC transpose loads + branchless XOR/OR int8->FP16 VNNI unpacking + xmx::dpas<8, RC, float>.
//   - Dedicated RC=4 (M=1..4) and RC=8 (M=5..8, M>8 sliced) specializations, N_TILES in {1, 2},
//     M-independent (NT, WG_K) selection for 0-ULP VerifyScope determinism.
//   - grf_size<128>. Carbon measured zero spill in the standalone Card-5 kernels.

#include "ggml_types.hpp"
#include "prof_hook.hpp"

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

inline constexpr uint32_t kGgmlQ80P = GGML_Q8_0_P;

// The 2D messages encode a 24-bit surface extent. K is also used as a float pitch.
inline bool is_q8p_dpas_eligible(uint32_t wtype, const void* W, int N, int K) noexcept {
    constexpr int max_extent = 1 << 24;
    return wtype == kGgmlQ80P && W && (reinterpret_cast<uintptr_t>(W) & 63u) == 0 &&
           N >= 16 && N <= max_extent && K >= 64 && K % 64 == 0 &&
           K <= max_extent / static_cast<int>(sizeof(float));
}

// Qwen's shortlist can write fewer rows than the physical shard. Keep its
// qualified shapes and its full-shard scale offset and reduction geometry.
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

// Reinterpret (1024 + (q ^ 0x80)) - 1152 as signed Q8 values in VNNI-2 FP16 layout.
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

template <int RC, int N_TILES, int WG_K, bool Generalized>
ESIMD_INLINE void epilogue_reduce_store(
    int tid, int n0_g, int N, int M,
    es::simd<float, RC * 16> (&acc)[N_TILES],
    float* Y, const float* bias, bool add_to_y
) SYCL_ESIMD_FUNCTION {
    const size_t N_sz = static_cast<size_t>(N);
    auto write_row = [&](int n0, int m, es::simd<float, 16> rv) SYCL_ESIMD_FUNCTION {
        const int n_rem = (N - n0 < 16) ? (N - n0) : 16;
        float* dst = Y + static_cast<size_t>(m) * N_sz + n0;
        if (n_rem == 16 && (!Generalized || (reinterpret_cast<uintptr_t>(dst) & 15u) == 0)) {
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
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int n0 = n0_g + nt * 16;
            if (n0 >= N) continue;
            for (int m = 0; m < M; ++m) {
                write_row(n0, m, acc[nt].template select<16, 1>(m * 16));
            }
        }
    } else {
        constexpr uint32_t STRIDE_BYTES = static_cast<uint32_t>(RC * 16 * 4);
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const uint32_t base = static_cast<uint32_t>(nt * WG_K + tid) * STRIDE_BYTES;
            es::slm_block_store<float, 64>(base + 0u, acc[nt].template select<64, 1>(0));
            if constexpr (RC == 8) {
                es::slm_block_store<float, 64>(base + 256u, acc[nt].template select<64, 1>(64));
            }
        }
        es::barrier();
        for (int task = tid; task < M * N_TILES; task += WG_K) {
            const int m  = task / N_TILES;
            const int nt = task - m * N_TILES;
            const int n0 = n0_g + nt * 16;
            if (n0 >= N) continue;
            es::simd<float, 16> sum = es::slm_block_load<float, 16>(
                static_cast<uint32_t>(nt * WG_K) * STRIDE_BYTES + static_cast<uint32_t>(m) * 64u);
            #pragma unroll
            for (int t = 1; t < WG_K; ++t) {
                sum += es::slm_block_load<float, 16>(
                    static_cast<uint32_t>(nt * WG_K + t) * STRIDE_BYTES + static_cast<uint32_t>(m) * 64u);
            }
            write_row(n0, m, sum);
        }
    }
}

template <int RC, int N_TILES, int WG_K, bool Generalized>
struct EsimdQ8PDpasKernel {
    static_assert(RC == 4 || RC == 8);
    static_assert(N_TILES == 1 || N_TILES == 2);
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
        if constexpr (WG_K > 1) es::slm_init<static_cast<uint32_t>(N_TILES * WG_K * RC * 16 * 4)>();
        const int tid     = static_cast<int>(it.get_local_id(1));
        const int n0_g    = static_cast<int>(it.get_group(0)) * N_TILES * 16;
        const int nb      = K / 32;
        const int n_pairs = nb >> 1;

        const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W);
        const unsigned w_surf_w = static_cast<unsigned>(K) - 1u;
        const unsigned w_surf_h = static_cast<unsigned>(N) - 1u;
        const unsigned d_surf_w = static_cast<unsigned>(nb * 2) - 1u;
        const unsigned x_surf_w = static_cast<unsigned>(static_cast<size_t>(K) * sizeof(float)) - 1u;
        const unsigned x_surf_h = static_cast<unsigned>(M) - 1u;

        es::simd<float, RC * 16> acc[N_TILES];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) acc[nt] = 0.0f;

        if (n0_g < N) {
            #pragma nounroll
            for (int p = tid; p < n_pairs; p += WG_K) {
                const int b0 = p * 2;
                const int k0 = b0 * 32;
                const es::simd<hf, RC * 16> a0 = load_x_tile_hf<RC>(X, x_surf_w, x_surf_h, k0 + 0);
                const es::simd<hf, RC * 16> a1 = load_x_tile_hf<RC>(X, x_surf_w, x_surf_h, k0 + 16);
                const es::simd<hf, RC * 16> a2 = load_x_tile_hf<RC>(X, x_surf_w, x_surf_h, k0 + 32);
                const es::simd<hf, RC * 16> a3 = load_x_tile_hf<RC>(X, x_surf_w, x_surf_h, k0 + 48);

                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const int n0 = n0_g + nt * 16;
                    if (n0 >= N) continue;

                    es::simd<uint32_t, 16> dp;
                    if (!Generalized || (K & 255) == 0) {
                        dp = esx::lsc_load_2d<uint32_t, 1, 16, 1, true, false>(
                            D32, d_surf_w, w_surf_h, d_surf_w, p, n0);
                    } else {
                        const uint32_t d_row_bytes = static_cast<uint32_t>(nb) * 2u;
                        // Use offsets relative to this tile so a large scale plane cannot wrap a 32-bit gather.
                        es::simd<uint32_t, 16> rows(0u, 1u);
                        rows = es::min(rows, static_cast<uint32_t>(N - 1 - n0));
                        const uint32_t* tile = D32 + static_cast<size_t>(n0) * n_pairs + p;
                        dp = es::gather<uint32_t, 16>(tile, rows * d_row_bytes);
                    }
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
                    scale_acc_rc<RC>(acc[nt], sub0, d0_f);

                    unpack_q8_vnni_16(w_tr1.template select<64, 1>(0), bw);
                    es::simd<float, RC * 16> sub1 = xmx::dpas<8, RC, float>(es::simd<float, RC * 16>(0.0f), bw, a2);
                    unpack_q8_vnni_16(w_tr1.template select<64, 1>(64), bw);
                    sub1 = xmx::dpas<8, RC, float>(sub1, bw, a3);
                    scale_acc_rc<RC>(acc[nt], sub1, d1_f);
                }
            }
        }

        epilogue_reduce_store<RC, N_TILES, WG_K, Generalized>(tid, n0_g, N, M, acc, Y, bias, add_to_y);
    }
};

struct Config {
    int n_tiles;
    int wg_k;
};

// M-independent selection keeps 0-ULP determinism between M=1 decode and M=1+k MTP verify.
inline Config select_config(int N, int K) noexcept {
    const int n_pairs = K / 64;
    if (N >= 65536) {
        if ((n_pairs % 8) == 0) return {1, 8};
        if ((n_pairs % 5) == 0) return {1, 5};
        return {1, 4};
    }
    if ((N == 2816 || N == 4096) && (n_pairs % 11) == 0) {
        return {2, 11};
    }
    if ((n_pairs % 20) == 0) return {1, 20};
    if ((n_pairs % 24) == 0) return {1, 24};
    if ((n_pairs % 16) == 0) return {1, 16};
    if ((n_pairs % 11) == 0) return {1, 11};
    if ((n_pairs % 10) == 0) return {1, 10};
    if ((n_pairs % 8)  == 0) return {1, 8};
    if ((n_pairs % 5)  == 0) return {1, 5};
    if (n_pairs >= 4)        return {1, 4};
    return {1, 1};
}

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

template <int RC, int N_TILES, int WG_K, bool Generalized>
inline sycl::event launch_q8p_dpas_slice(
    sycl::queue& q,
    const uint8_t* W, const uint32_t* scales, const float* X, float* Y,
    int N, int K, int M_slice, const float* bias, bool add_to_y
) {
    const size_t g_n = static_cast<size_t>((N + 16 * N_TILES - 1) / (16 * N_TILES));
    const sycl::nd_range<2> rng(sycl::range<2>(g_n, WG_K), sycl::range<2>(1u, WG_K));
    return q.parallel_for(rng, EsimdQ8PDpasKernel<RC, N_TILES, WG_K, Generalized>{W, scales, X, Y, bias, N, K, M_slice, add_to_y});
}

template <int RC, bool Generalized>
inline sycl::event dispatch_cfg_rc(
    sycl::queue& q,
    const uint8_t* W, const uint32_t* scales, const float* X, float* Y,
    int N, int K, int M_slice, Config cfg,
    const float* bias, bool add_to_y
) {
    auto launch = [&]<int NT, int WK>() {
        return launch_q8p_dpas_slice<RC, NT, WK, Generalized>(q, W, scales, X, Y, N, K, M_slice, bias, add_to_y);
    };
    if constexpr (Generalized) {
        if (cfg.n_tiles == 2) return launch.template operator()<2, 11>();
        if (cfg.wg_k == 11) return launch.template operator()<1, 11>();
        if (cfg.wg_k == 1) return launch.template operator()<1, 1>();
    }
    switch (cfg.wg_k) {
        case 24: return launch.template operator()<1, 24>();
        case 20: return launch.template operator()<1, 20>();
        case 16: return launch.template operator()<1, 16>();
        case 10: return launch.template operator()<1, 10>();
        case 8:  return launch.template operator()<1, 8>();
        case 5:  return launch.template operator()<1, 5>();
        default: return launch.template operator()<1, 4>();
    }
}

template <bool Generalized>
inline void launch_slices(sycl::queue& q, const uint8_t* W, const float* X, float* Y,
                          int N, int K, int M, const float* bias, bool add_to_y,
                          int weight_rows, Config cfg, sycl::event* out_ev, ProfEmitFn emit = nullptr) {
    const auto* scales = reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(weight_rows) * K);
    for (int row = 0; row < M;) {
        const int count = std::min(8, M - row);
        const float* xp = X + static_cast<size_t>(row) * K;
        float* yp = Y + static_cast<size_t>(row) * N;
        auto ev = count <= 4
            ? dispatch_cfg_rc<4, Generalized>(q, W, scales, xp, yp, N, K, count, cfg, bias, add_to_y)
            : dispatch_cfg_rc<8, Generalized>(q, W, scales, xp, yp, N, K, count, cfg, bias, add_to_y);
        (void)(emit ? emit(ev) : ev);
        row += count;
        if (out_ev && row == M) *out_ev = ev;
    }
}

// Existing Qwen API: weight_rows locates the physical scale plane even for a shortlist.
inline bool launch_q8p_dpas_m8(
    sycl::queue& q, uint32_t wtype, const uint8_t* W, const float* X, float* Y,
    int N, int K, int M, const float* bias = nullptr, bool add_to_y = false, int weight_rows = 0,
    ProfEmitFn emit = nullptr
) {
    if (!can_launch_q8p_dpas_m8(q, wtype, W, X, Y, N, K, M, bias, weight_rows)) return false;
    if (weight_rows == 0) weight_rows = N;
    launch_slices<false>(q, W, X, Y, N, K, M, bias, add_to_y, weight_rows, {1, select_wg_k(weight_rows, K)}, nullptr, emit);
    return true;
}

// Generalized launch on a complete N-row planar weight. geometry_rows selects the
// reduction order and must agree between serial decode and the target verify pass.
inline bool launch_q8p_dpas_m8(
    sycl::queue& q, uint32_t wtype, const uint8_t* W, const float* X, float* Y,
    int N, int K, int M, const float* bias, bool add_to_y, sycl::event* out_ev, int geometry_rows,
    ProfEmitFn emit = nullptr
) {
    if (!is_q8p_dpas_eligible(wtype, W, N, K) || M < 1 || geometry_rows < N || !q.is_in_order() ||
        !X || (reinterpret_cast<uintptr_t>(X) & 63u) != 0 || !Y ||
        ((reinterpret_cast<uintptr_t>(Y) | reinterpret_cast<uintptr_t>(bias)) & 15u) != 0) return false;
    launch_slices<true>(q, W, X, Y, N, K, M, bias, add_to_y, N, select_config(geometry_rows, K), out_ev, emit);
    return true;
}

} // namespace b70::q8p_dpas
