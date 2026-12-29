#pragma once
// Carbon Pro, Wave-15G Track C: XeBit4 FP16 gate/up + sigmoid gate and FWHT/down + add.
// Source shexp_dpas_kernels.hpp SHA-256 5f06381370e5c22eee12b831c631e878ffbd9f0bc52b2005249a57e80906a085.
// Qwen4 only. DPAS narrows the rotated input and intermediate activations to FP16.
#include "ggml_types.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cstddef>
#include <cstdint>

namespace b70::shexp_dpas_m8 {

namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

using hf = sycl::half;

// FP16 bits 0x6400 | q encode 1024 + q exactly. FMA with -1032 * (u + 1) yields
// the exact integer (q - 8) * (u + 1) in [-128, 112] in VNNI-2 pair order.
ESIMD_INLINE void unpack_xebit4_vnni(
    es::simd<uint32_t, 16> w0,
    es::simd<uint32_t, 16> w1,
    es::simd<uint16_t, 16> uw,
    int g,
    es::simd<hf, 256>& b
) SYCL_ESIMD_FUNCTION {
    const es::simd<uint32_t, 16> w0_lo = w0 & 0x0F0F0F0Fu;
    const es::simd<uint32_t, 16> w0_hi = (w0 >> 4u) & 0x0F0F0F0Fu;
    const es::simd<uint32_t, 16> w1_lo = w1 & 0x0F0F0F0Fu;
    const es::simd<uint32_t, 16> w1_hi = (w1 >> 4u) & 0x0F0F0F0Fu;

    const es::simd<hf, 16> ug =
        es::simd<hf, 16>((uw >> static_cast<uint16_t>(4 * g)) & static_cast<uint16_t>(0xFu)) + hf(1);
    es::simd<hf, 32> ug2;
    ug2.select<16, 2>(0) = ug;
    ug2.select<16, 2>(1) = ug;
    const es::simd<hf, 32> bias = ug2 * hf(-1032);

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

template <int N_ELEMS, int ROWS, int HALF_COLS>
ESIMD_INLINE void fwht_bfly_2d(es::simd<float, N_ELEMS>& v) SYCL_ESIMD_FUNCTION {
    auto v2 = v.template bit_cast_view<float, ROWS, 2 * HALF_COLS>();
    es::simd<float, N_ELEMS / 2> a = v2.template select<ROWS, 1, HALF_COLS, 1>(0, 0).read();
    es::simd<float, N_ELEMS / 2> b = v2.template select<ROWS, 1, HALF_COLS, 1>(0, HALF_COLS).read();
    es::simd<float, N_ELEMS / 2> s = a + b;
    es::simd<float, N_ELEMS / 2> d = a - b;
    v2.template select<ROWS, 1, HALF_COLS, 1>(0, 0)         = s.template bit_cast_view<float, ROWS, HALF_COLS>();
    v2.template select<ROWS, 1, HALF_COLS, 1>(0, HALF_COLS) = d.template bit_cast_view<float, ROWS, HALF_COLS>();
}

ESIMD_INLINE void fwht128_inplace(
    es::simd<float, 128>& v,
    const es::simd<int8_t, 128>& s8
) SYCL_ESIMD_FUNCTION {
    constexpr float inv_sqrt128 = 0.08838834764831845f;
    v = v * es::simd<float, 128>(s8);
    {
        es::simd<float, 64> a = v.template select<64, 2>(0);
        es::simd<float, 64> b = v.template select<64, 2>(1);
        v.template select<64, 2>(0) = a + b;
        v.template select<64, 2>(1) = a - b;
    }
    fwht_bfly_2d<128, 32, 2>(v);
    fwht_bfly_2d<128, 16, 4>(v);
    fwht_bfly_2d<128,  8, 8>(v);
    fwht_bfly_2d<128,  4, 16>(v);
    fwht_bfly_2d<128,  2, 32>(v);
    es::simd<float, 64> a = v.template select<64, 1>(0);
    es::simd<float, 64> b = v.template select<64, 1>(64);
    v.template select<64, 1>(0)  = (a + b) * inv_sqrt128;
    v.template select<64, 1>(64) = (a - b) * inv_sqrt128;
}

template <int N>
ESIMD_INLINE es::simd<hf, N> to_finite_half(es::simd<float, N> v) SYCL_ESIMD_FUNCTION {
    return es::simd<hf, N>(es::min(es::max(v, -65504.0f), 65504.0f));
}

ESIMD_INLINE es::simd<hf, 128> load_2d_f32_to_hf(
    const float* ptr, unsigned surf_w, unsigned surf_h, int k_col
) SYCL_ESIMD_FUNCTION {
    const es::simd<float, 128> xf = esx::lsc_load_2d<float, 16, 8, 1, false, false>(
        ptr, surf_w, surf_h, surf_w, k_col, 0);
    return to_finite_half(xf);
}

// -----------------------------------------------------------------------------
// 1. EsimdShexpGateUpSwigluGateDpasKernel
//    Grid: (SFF / 16) WGs x WG_TH threads. Each WG owns 16 gate + 16 up cols.
//    WG 0 computes gate_out[0..M-1] = sigmoid(dot(x_cur[m], w_gate)) via 2D LSC.
// -----------------------------------------------------------------------------
template <int SFF, int WG_TH>
struct EsimdShexpGateUpSwigluGateDpasKernel {
    static_assert(SFF == 128 || SFF == 256 || SFF == 512);
    static_assert(WG_TH == 16 || WG_TH == 32);

    const uint32_t* q_pack;   // [K/8, 2 * SFF]
    const uint16_t* u_pack;   // [K/64, 2 * SFF]
    const float* d_row;       // [2 * SFF]
    const float* X_rot;       // [M, K] (64B aligned)
    const float* x_cur;       // [M, E] (64B aligned, nullable if w_gate == nullptr)
    const float* w_gate;      // [E] (16B aligned, nullable -> gate = 1.0f)
    hf* act_out;              // [M, SFF] FP16 SwiGLU activation
    float* gate_out;          // [M] FP32 sigmoid gate (nullable)
    int E, K, M;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr uint32_t SLM_DPAS_BYTES = static_cast<uint32_t>(WG_TH) * 256u * sizeof(float);
        constexpr uint32_t SLM_GATE_BYTES = 8u * static_cast<uint32_t>(WG_TH) * sizeof(float);
        es::slm_init<SLM_DPAS_BYTES + SLM_GATE_BYTES>();

        const int wg  = static_cast<int>(it.get_group(0));
        const size_t n0 = static_cast<size_t>(wg) * 16;
        const int tid = static_cast<int>(it.get_local_id(0));
        const size_t N_gu = static_cast<size_t>(2 * SFF);

        // WG 0 computes the gate dot product once for each row via 2D LSC loads.
        if (wg == 0 && w_gate != nullptr && gate_out != nullptr) {
            constexpr auto al = es::properties{es::alignment<16>};
            const unsigned x_surf_w = static_cast<unsigned>(E) * 4u - 1u;
            const unsigned x_surf_h = static_cast<unsigned>(M) - 1u;
            const int elems_per_th  = E / WG_TH; // 64 (WG=32) or 128 (WG=16)
            const size_t e_start    = static_cast<size_t>(tid) * elems_per_th;

            es::simd<float, 128> gacc = 0.0f;
            for (int c = 0; c < elems_per_th; c += 64) {
                const size_t e_off = e_start + c;
                es::simd<float, 64> w64 = es::block_load<float, 64>(w_gate + e_off, al);
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    es::simd<float, 128> xr = esx::lsc_load_2d<float, 16, 8, 1, false, false>(
                        x_cur, x_surf_w, x_surf_h, x_surf_w, static_cast<int>(e_off) + sub * 16, 0);
                    const es::simd<float, 16> w16 = w64.template select<16, 1>(sub * 16);
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        gacc.template select<16, 1>(m * 16) += xr.template select<16, 1>(m * 16) * w16;
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                const float s = es::reduce<float>(gacc.template select<16, 1>(m * 16).read(), std::plus<>{});
                es::slm_scalar_store<float>(
                    SLM_DPAS_BYTES + static_cast<uint32_t>((m * WG_TH + tid) * sizeof(float)), s);
            }
        }

        const unsigned sw = static_cast<unsigned>(K) * 4u - 1u;
        const unsigned sh = static_cast<unsigned>(M) - 1u;

        es::simd<float, 128> acc_g = 0.0f;
        es::simd<float, 128> acc_u = 0.0f;
        const int n_urows = K / 64;
        const int u_per   = (n_urows + WG_TH - 1) / WG_TH;
        const int ur0     = tid * u_per;
        const int ur1     = (ur0 + u_per < n_urows) ? (ur0 + u_per) : n_urows;

        for (int ur = ur0; ur < ur1; ++ur) {
            const size_t u_base = static_cast<size_t>(ur) * N_gu + n0;
            const es::simd<uint16_t, 16> uw_g = es::block_load<uint16_t, 16>(u_pack + u_base);
            const es::simd<uint16_t, 16> uw_u = es::block_load<uint16_t, 16>(u_pack + u_base + SFF);
            const int r_ur = ur * 8;
            es::simd<uint32_t, 16> qg0 = es::block_load<uint32_t, 16>(q_pack + static_cast<size_t>(r_ur + 0) * N_gu + n0);
            es::simd<uint32_t, 16> qg1 = es::block_load<uint32_t, 16>(q_pack + static_cast<size_t>(r_ur + 1) * N_gu + n0);
            es::simd<uint32_t, 16> qu0 = es::block_load<uint32_t, 16>(q_pack + static_cast<size_t>(r_ur + 0) * N_gu + n0 + SFF);
            es::simd<uint32_t, 16> qu1 = es::block_load<uint32_t, 16>(q_pack + static_cast<size_t>(r_ur + 1) * N_gu + n0 + SFF);
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const es::simd<hf, 128> a = load_2d_f32_to_hf(X_rot, sw, sh, (r_ur + g * 2) * 8);
                es::simd<uint32_t, 16> qg0_n = 0u, qg1_n = 0u, qu0_n = 0u, qu1_n = 0u;
                if (g < 3) {
                    const int rn = r_ur + (g + 1) * 2;
                    qg0_n = es::block_load<uint32_t, 16>(q_pack + static_cast<size_t>(rn + 0) * N_gu + n0);
                    qg1_n = es::block_load<uint32_t, 16>(q_pack + static_cast<size_t>(rn + 1) * N_gu + n0);
                    qu0_n = es::block_load<uint32_t, 16>(q_pack + static_cast<size_t>(rn + 0) * N_gu + n0 + SFF);
                    qu1_n = es::block_load<uint32_t, 16>(q_pack + static_cast<size_t>(rn + 1) * N_gu + n0 + SFF);
                }
                es::simd<hf, 256> b;
                unpack_xebit4_vnni(qg0, qg1, uw_g, g, b);
                acc_g = xmx::dpas<8, 8, float>(acc_g, b, a);
                unpack_xebit4_vnni(qu0, qu1, uw_u, g, b);
                acc_u = xmx::dpas<8, 8, float>(acc_u, b, a);
                if (g < 3) { qg0 = qg0_n; qg1 = qg1_n; qu0 = qu0_n; qu1 = qu1_n; }
            }
        }

        const uint32_t off = static_cast<uint32_t>(tid * 256u * sizeof(float));
        es::slm_block_store<float, 64>(off + 0u,   acc_g.template select<64, 1>(0));
        es::slm_block_store<float, 64>(off + 256u, acc_g.template select<64, 1>(64));
        es::slm_block_store<float, 64>(off + 512u, acc_u.template select<64, 1>(0));
        es::slm_block_store<float, 64>(off + 768u, acc_u.template select<64, 1>(64));
        es::barrier();

        if (tid < M) {
            const int m = tid;
            es::simd<float, 16> sg = 0.0f, su = 0.0f;
            for (int t = 0; t < WG_TH; ++t) {
                const uint32_t ro = static_cast<uint32_t>((t * 256u + m * 16u) * sizeof(float));
                sg += es::slm_block_load<float, 16>(ro);
                su += es::slm_block_load<float, 16>(ro + 512u);
            }
            const es::simd<float, 16> dg = es::block_load<float, 16>(d_row + n0);
            const es::simd<float, 16> du = es::block_load<float, 16>(d_row + (n0 + SFF));
            const es::simd<float, 16> gv = sg * dg;
            const es::simd<float, 16> uv = su * du;
            const es::simd<float, 16> sw_val = gv * (1.0f / (1.0f + es::exp(-gv))) * uv;
            const auto h = to_finite_half(sw_val);
            es::block_store<hf, 16>(act_out + static_cast<size_t>(m) * SFF + n0, h);

            if (wg == 0 && gate_out != nullptr) {
                float g_val = 1.0f;
                if (w_gate != nullptr) {
                    const es::simd<float, WG_TH> gp = es::slm_block_load<float, WG_TH>(
                        SLM_DPAS_BYTES + static_cast<uint32_t>(m * WG_TH * sizeof(float)));
                    const float tot = es::reduce<float>(gp, std::plus<>{});
                    g_val = 1.0f / (1.0f + es::exp(-tot));
                }
                gate_out[static_cast<size_t>(m)] = g_val;
            }
        }
    }
};

// -----------------------------------------------------------------------------
// 2. EsimdShexpFwhtDownGateAddDpasKernel
//    Grid: (E / (16 * TPW * N_TILES_TH)) WGs x WG_TH threads.
//    Reads FP16 act_in[M, SFF], runs parallel Block-128 signed FWHT into packed
//    [k_tile, 8, 16] FP16 SLM, computes XeBit4 Down via xmx::dpas<8, 8, float>,
//    scales by d_row * gate_in[M], and accumulates into dst[M, E] via 2D LSC RMW.
// -----------------------------------------------------------------------------
template <int SFF, int N_TILES_TH, int WG_TH, int KS_WG>
struct EsimdShexpFwhtDownGateAddDpasKernel {
    static_assert(SFF == 128 || SFF == 256 || SFF == 512);
    static_assert(WG_TH >= 1 && (WG_TH & (WG_TH - 1)) == 0 && WG_TH <= 16);
    static_assert(KS_WG >= 1 && (SFF / 64) % KS_WG == 0);
    static_assert(WG_TH % KS_WG == 0);
    static constexpr int N_UROWS  = SFF / 64;
    static constexpr int U_PER_TH = N_UROWS / KS_WG;
    static constexpr int TPW      = WG_TH / KS_WG;
    static constexpr int N_BLKS   = SFF / 128;

    const uint32_t* q_pack;   // [SFF/8, E]
    const uint16_t* u_pack;   // [SFF/64, E]
    const float* d_row;       // [E]
    const hf* act_in;         // [M, SFF] FP16 unrotated SwiGLU activation
    const int8_t* signs_dn;   // [K_global]
    const float* gate_in;     // [M] FP32 sigmoid gate (nullable -> 1.0f)
    float* dst;               // [M, E] FP32 (64B aligned, accumulated in-place)
    int E, M, k_sign_off;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto al = es::properties{es::alignment<16>};
        constexpr uint32_t SLM_ACT_BYTES  = 8u * static_cast<uint32_t>(SFF) * sizeof(hf);
        constexpr uint32_t SLM_DPAS_OFF   = SLM_ACT_BYTES;
        constexpr uint32_t SLM_DPAS_BYTES = (KS_WG > 1) ? (static_cast<uint32_t>(WG_TH * N_TILES_TH) * 512u) : 0u;
        es::slm_init<SLM_DPAS_OFF + SLM_DPAS_BYTES>();

        const int wg  = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0));
        const int lt  = lid / KS_WG;
        const int ks  = lid % KS_WG;
        const size_t n0 = (static_cast<size_t>(wg) * TPW + lt) * N_TILES_TH * 16;
        const size_t E_sz = static_cast<size_t>(E);

        for (int idx = lid; idx < N_BLKS * 8; idx += WG_TH) {
            const int m   = idx / N_BLKS;
            const int blk = idx % N_BLKS;
            // DPAS reads all eight rows from SLM, even when the destination has a tail.
            es::simd<hf, 128> vh = hf(0);
            if (m < M) {
                const size_t k0 = static_cast<size_t>(blk) * 128;
                const size_t sign_offset = static_cast<size_t>(k_sign_off) + k0;
                const es::simd<int8_t, 128> s8 = es::block_load<int8_t, 128>(signs_dn + sign_offset);
                es::simd<float, 128> v(es::block_load<hf, 128>(act_in + static_cast<size_t>(m) * SFF + k0, al));
                fwht128_inplace(v, s8);
                vh = to_finite_half(v);
            }
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const uint32_t tile_off = static_cast<uint32_t>(((blk * 8 + c) * 8 + m) * 16 * sizeof(hf));
                es::slm_block_store<hf, 16>(tile_off, vh.template select<16, 1>(c * 16));
            }
        }
        if constexpr (WG_TH > 1) es::barrier();

        es::simd<float, 128> acc[N_TILES_TH];
        #pragma unroll
        for (int nt = 0; nt < N_TILES_TH; ++nt) acc[nt] = 0.0f;

        const int ur0 = ks * U_PER_TH;
        #pragma unroll
        for (int u_off = 0; u_off < U_PER_TH; ++u_off) {
            const int ur = ur0 + u_off;
            es::simd<uint16_t, 16> uw[N_TILES_TH];
            #pragma unroll
            for (int nt = 0; nt < N_TILES_TH; ++nt) {
                uw[nt] = es::block_load<uint16_t, 16>(u_pack + static_cast<size_t>(ur) * E_sz + n0 + nt * 16);
            }
            const int r_ur = ur * 8;
            es::simd<uint32_t, 16> qw0[N_TILES_TH], qw1[N_TILES_TH];
            #pragma unroll
            for (int nt = 0; nt < N_TILES_TH; ++nt) {
                const size_t ncol = n0 + nt * 16;
                qw0[nt] = es::block_load<uint32_t, 16>(q_pack + static_cast<size_t>(r_ur + 0) * E_sz + ncol);
                qw1[nt] = es::block_load<uint32_t, 16>(q_pack + static_cast<size_t>(r_ur + 1) * E_sz + ncol);
            }
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                const int k_tile = ur * 4 + g;
                const es::simd<hf, 128> a = es::slm_block_load<hf, 128>(static_cast<uint32_t>(k_tile * 128u * sizeof(hf)));
                es::simd<uint32_t, 16> qw0_n[N_TILES_TH], qw1_n[N_TILES_TH];
                if (g < 3) {
                    const int rn = r_ur + (g + 1) * 2;
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES_TH; ++nt) {
                        const size_t ncol = n0 + nt * 16;
                        qw0_n[nt] = es::block_load<uint32_t, 16>(q_pack + static_cast<size_t>(rn + 0) * E_sz + ncol);
                        qw1_n[nt] = es::block_load<uint32_t, 16>(q_pack + static_cast<size_t>(rn + 1) * E_sz + ncol);
                    }
                }
                #pragma unroll
                for (int nt = 0; nt < N_TILES_TH; ++nt) {
                    es::simd<hf, 256> b;
                    unpack_xebit4_vnni(qw0[nt], qw1[nt], uw[nt], g, b);
                    acc[nt] = xmx::dpas<8, 8, float>(acc[nt], b, a);
                }
                if (g < 3) {
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES_TH; ++nt) { qw0[nt] = qw0_n[nt]; qw1[nt] = qw1_n[nt]; }
                }
            }
        }

        if constexpr (KS_WG > 1) {
            #pragma unroll
            for (int nt = 0; nt < N_TILES_TH; ++nt) {
                const uint32_t base = SLM_DPAS_OFF + static_cast<uint32_t>((lid * N_TILES_TH + nt) * 512u);
                es::slm_block_store<float, 64>(base + 0u,   acc[nt].template select<64, 1>(0));
                es::slm_block_store<float, 64>(base + 256u, acc[nt].template select<64, 1>(64));
            }
            es::barrier();
            if (ks != 0) return;
            for (int t = 1; t < KS_WG; ++t) {
                #pragma unroll
                for (int nt = 0; nt < N_TILES_TH; ++nt) {
                    const uint32_t base = SLM_DPAS_OFF + static_cast<uint32_t>(((lt * KS_WG + t) * N_TILES_TH + nt) * 512u);
                    acc[nt].template select<64, 1>(0)  += es::slm_block_load<float, 64>(base + 0u);
                    acc[nt].template select<64, 1>(64) += es::slm_block_load<float, 64>(base + 256u);
                }
            }
        }

        es::simd<float, 8> g_vals = 1.0f;
        if (gate_in != nullptr) {
            if (M == 8) {
                g_vals = es::block_load<float, 8>(gate_in);
            } else {
                const es::simd<uint32_t, 8> offsets(0, sizeof(float));
                const es::simd_mask<8> valid = es::simd<int, 8>(0, 1) < M;
                g_vals = es::gather<float, 8>(gate_in, offsets, valid, g_vals);
            }
        }

        const unsigned dst_w = static_cast<unsigned>(E) * 4u - 1u;
        const unsigned dst_h = static_cast<unsigned>(M) - 1u;

        #pragma unroll
        for (int nt = 0; nt < N_TILES_TH; ++nt) {
            const size_t ncol = n0 + nt * 16;
            const es::simd<float, 16> dr = es::block_load<float, 16>(d_row + ncol);
            es::simd<float, 128> prev = esx::lsc_load_2d<float, 16, 8, 1, false, false>(
                dst, dst_w, dst_h, dst_w, static_cast<int>(ncol), 0);
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                const float gm = static_cast<float>(g_vals[m]);
                prev.template select<16, 1>(m * 16) += acc[nt].template select<16, 1>(m * 16) * dr * gm;
            }
            esx::lsc_store_2d<float, 16, 8>(dst, dst_w, dst_h, dst_w, static_cast<int>(ncol), 0, prev);
        }
    }
};

// The gate weight is the graph's uploaded FP32 vector. A missing vector means unit gate.
// act and gate are disjoint per-rank scratch, with at least m*sff halves and m floats.
struct LaunchArgs {
    const uint8_t *w_gu, *w_down;
    const float *x_rot, *x_cur, *w_gate;
    const int8_t* signs_dn;
    hf* act;
    float *gate, *dst;
    int e, sff, m, had_block, had_k_global, had_k_off;
};

inline bool valid_sign_slice(int block, int global_k, int off, int width) {
    return block == 128 && width > 0 && width % 128 == 0 &&
           off >= 0 && off % 128 == 0 && global_k >= width && off <= global_k - width;
}

inline bool can_launch(bool in_order, const LaunchArgs& a) {
    auto aligned = [](const void* ptr, size_t bytes) {
        return ptr && (reinterpret_cast<uintptr_t>(ptr) % bytes == 0);
    };
    return in_order && a.m >= 5 && a.m <= 8 && a.e == 2048 &&
           (a.sff == 128 || a.sff == 256 || a.sff == 512) &&
           valid_sign_slice(a.had_block, a.had_k_global, a.had_k_off, a.sff) &&
           aligned(a.w_gu, 64) && aligned(a.w_down, 64) && aligned(a.x_rot, 64) &&
           aligned(a.x_cur, 64) && aligned(a.dst, 64) && aligned(a.act, 64) &&
           aligned(a.signs_dn, 16) && (!a.w_gate || (aligned(a.w_gate, 16) && a.gate)) &&
           (!a.gate || aligned(a.gate, 32));
}

// Caller checks can_launch once before any input rotation or kernel submission.
// Separate events keep the graph's two existing stage profiling buckets.
inline sycl::event launch_gate_up(sycl::queue& q, const LaunchArgs& a) {
    const int n = 2 * a.sff;
    const auto* qp = reinterpret_cast<const uint32_t*>(a.w_gu);
    const auto* up = reinterpret_cast<const uint16_t*>(a.w_gu + xebit4_u_offset(n, a.e));
    const auto* dr = reinterpret_cast<const float*>(a.w_gu + xebit4_d_offset(n, a.e));
    auto submit = [&]<int SFF>() {
        constexpr int wg = 32;
        return q.parallel_for(sycl::nd_range<1>(size_t(SFF / 16) * wg, wg),
            EsimdShexpGateUpSwigluGateDpasKernel<SFF, wg>{
                qp, up, dr, a.x_rot, a.x_cur, a.w_gate, a.act, a.gate, a.e, a.e, a.m});
    };
    if (a.sff == 128) return submit.template operator()<128>();
    if (a.sff == 256) return submit.template operator()<256>();
    return submit.template operator()<512>();
}

inline sycl::event launch_down(sycl::queue& q, const LaunchArgs& a) {
    const auto* qp = reinterpret_cast<const uint32_t*>(a.w_down);
    const auto* up = reinterpret_cast<const uint16_t*>(a.w_down + xebit4_u_offset(a.e, a.sff));
    const auto* dr = reinterpret_cast<const float*>(a.w_down + xebit4_d_offset(a.e, a.sff));
    auto submit = [&]<int SFF>() {
        constexpr int wg = 16, ks = SFF / 64;
        constexpr size_t cols_per_wg = 16 * (wg / ks);
        return q.parallel_for(sycl::nd_range<1>((size_t(a.e) / cols_per_wg) * wg, wg),
            EsimdShexpFwhtDownGateAddDpasKernel<SFF, 1, wg, ks>{
                qp, up, dr, a.act, a.signs_dn, a.w_gate ? a.gate : nullptr,
                a.dst, a.e, a.m, a.had_k_off});
    };
    if (a.sff == 128) return submit.template operator()<128>();
    if (a.sff == 256) return submit.template operator()<256>();
    return submit.template operator()<512>();
}

} // namespace b70::shexp_dpas_m8
