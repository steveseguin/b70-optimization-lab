#pragma once
// Carbon Pro, Wave-15E Track C. FP16 VNNI unpack and contiguous-K DPAS
// from xebit4_dpas_kernels.hpp (SHA256 402f28673497d3da0861ab5a83859df5773a0e8933489970b230a3653904d575).

#include "ggml_types.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cstdint>

namespace b70::xebit4_dpas_m8 {

namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

// FP16 bits 0x6400 | q encode 1024 + q. FMA with -1032 * (u+1)
// yields the exact integer (q-8) * (u+1) in VNNI pair order.
ESIMD_INLINE void unpack_xebit4_vnni(
    es::simd<uint32_t, 16> w0,
    es::simd<uint32_t, 16> w1,
    es::simd<uint16_t, 16> uw,
    int g,
    es::simd<sycl::half, 256>& b
) SYCL_ESIMD_FUNCTION {
    using hf = sycl::half;

    const es::simd<uint32_t, 16> w0_lo = w0 & 0x0F0F0F0Fu;
    const es::simd<uint32_t, 16> w0_hi = (w0 >> 4u) & 0x0F0F0F0Fu;
    const es::simd<uint32_t, 16> w1_lo = w1 & 0x0F0F0F0Fu;
    const es::simd<uint32_t, 16> w1_hi = (w1 >> 4u) & 0x0F0F0F0Fu;

    const es::simd<hf, 16> ug =
        es::simd<hf, 16>((uw >> static_cast<uint16_t>(4 * g)) & static_cast<uint16_t>(0xFu)) + hf(1.0f);
    es::simd<hf, 32> ug2;
    ug2.select<16, 2>(0) = ug;
    ug2.select<16, 2>(1) = ug;
    const es::simd<hf, 32> bias = ug2 * hf(-1032.0f);
    auto emit = [&](int pair, es::simd<uint32_t, 16> bits) SYCL_ESIMD_FUNCTION {
        bits |= 0x64006400u;
        const es::simd<hf, 32> h2 = bits.bit_cast_view<hf>();
        b.select<32, 1>(pair * 32) = esx::fma(h2, ug2, bias);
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
struct EsimdXeBit4DpasV2Kernel {
    static_assert((N_TILES == 1 && (WG_TH == 8 || WG_TH == 16)) ||
                  (N_TILES == 4 && WG_TH == 8));

    const uint32_t* q_pack; // [K/8, N]
    const uint16_t* u_pack; // [K/64, N]
    const float* d_row;     // [N]
    const float* X_rot;     // [M, K]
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
        es::slm_init<SLM_BYTES>();

        const int g   = static_cast<int>(it.get_group(0));
        const int n0  = g * NT;
        const int tid = static_cast<int>(it.get_local_id(0));

        const size_t N_sz = static_cast<size_t>(N);
        const unsigned x_surf_w = static_cast<unsigned>(K) * 4u - 1u;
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
        const int ur_end   = (ur_start + u_per_th < n_urows) ? (ur_start + u_per_th) : n_urows;
        for (int ur = ur_start; ur < ur_end; ++ur) {
            es::simd<uint16_t, NT> uw = es::block_load<uint16_t, NT>(u_pack + static_cast<size_t>(ur) * N_sz + n0);
            const int r_ur = ur * 8;
            es::simd<uint32_t, NT> qw0 = load_q(static_cast<size_t>(r_ur + 0) * N_sz + n0);
            es::simd<uint32_t, NT> qw1 = load_q(static_cast<size_t>(r_ur + 1) * N_sz + n0);
            #pragma unroll
            for (int g_idx = 0; g_idx < 4; ++g_idx) {
                const int k_g = (r_ur + g_idx * 2) * 8;
                const es::simd<float, 128> xf = esx::lsc_load_2d<float, 16, 8, 1, false, false>(
                    X_rot, x_surf_w, x_surf_h, x_surf_w, k_g, 0);

                es::simd<uint32_t, NT> qw0_n = 0u, qw1_n = 0u;
                if (g_idx < 3) {
                    const int rn = r_ur + (g_idx + 1) * 2;
                    qw0_n = load_q(static_cast<size_t>(rn + 0) * N_sz + n0);
                    qw1_n = load_q(static_cast<size_t>(rn + 1) * N_sz + n0);
                }

                const es::simd<hf, 128> a(es::min(es::max(xf, -65504.0f), 65504.0f));
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    es::simd<hf, 256> b;
                    unpack_xebit4_vnni(
                        qw0.template select<16, 1>(nt * 16),
                        qw1.template select<16, 1>(nt * 16),
                        uw.template select<16, 1>(nt * 16), g_idx, b);
                    acc[nt] = xmx::dpas<8, 8, float>(acc[nt], b, a);
                }

                if (g_idx < 3) {
                    qw0 = qw0_n;
                    qw1 = qw1_n;
                }
            }
        }

        // SLM reduction across WG_TH threads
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
            const es::simd<float, 16> dr = es::block_load<float, 16>(d_row + n0 + nt * 16);
            es::block_store<float, 16>(Y + static_cast<size_t>(m) * N_sz + n0 + nt * 16, sum * dr);
        }
    }
};

// The graph checks the in-order queue, 64-byte X surface alignment,
// 5 <= M <= 8, positive N divisible by 16 and positive K divisible by 256.
inline sycl::event launch(sycl::queue& q, const uint8_t* W, const float* rot, float* out,
                          int N, int K, int M) {
    const auto* q_pack = reinterpret_cast<const uint32_t*>(W);
    const auto* u_pack = reinterpret_cast<const uint16_t*>(W + xebit4_u_offset(N, K));
    const auto* d_row = reinterpret_cast<const float*>(W + xebit4_d_offset(N, K));
    auto submit = [&]<int N_TILES, int WG_TH>() {
        const size_t groups = static_cast<size_t>(N / (16 * N_TILES));
        return q.parallel_for(sycl::nd_range<1>(groups * WG_TH, WG_TH),
                              EsimdXeBit4DpasV2Kernel<N_TILES, WG_TH>{
                                  q_pack, u_pack, d_row, rot, out, N, K, M});
    };
    if (N >= 8192 && N % 64 == 0) return submit.template operator()<4, 8>();
    if (N <= 2048 && K % 512 == 0) return submit.template operator()<1, 16>();
    return submit.template operator()<1, 8>();
}

} // namespace b70::xebit4_dpas_m8
