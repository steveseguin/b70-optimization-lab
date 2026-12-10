#pragma once
// Carbon Pro's Wave-15H Track C kernels, Q8_0_P shared experts for Qwen4
// verification batches of 5..8 rows. Prototype SHA-256:
// f642d03526f254d327f601751555a5161dbe43581db9bdeb1ed160ed78602da2.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cstddef>
#include <cstdint>

namespace b70::q80p_shexp_dpas_m8 {

namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

using hf = sycl::half;

// Unpack 64 dwords (4 K-dwords x 16 N-cols transposed by 2D LSC) of int8 Q8_0_P weights
// into 256 VNNI-2 FP16 elements [K=16, N=16] using exact 0x6400 offset trick + d2 scale.
ESIMD_INLINE void unpack_q80p_vnni_f16(
    es::simd<uint32_t, 64> w_dwords,
    es::simd<hf, 32> d2,
    es::simd<hf, 256>& b
) SYCL_ESIMD_FUNCTION {
    const es::simd<hf, 32> neg1152(hf(-1152));
    #pragma unroll
    for (int kd = 0; kd < 4; ++kd) {
        es::simd<uint32_t, 16> u = w_dwords.template select<16, 1>(kd * 16) ^ 0x80808080u;
        es::simd<uint32_t, 16> b01 = ((u & 0x00FFu) | ((u & 0xFF00u) << 8u)) | 0x64006400u;
        es::simd<uint32_t, 16> b23 = (((u & 0x00FF0000u) >> 16u) | ((u & 0xFF000000u) >> 8u)) | 0x64006400u;
        b.template select<32, 1>((kd * 2 + 0) * 32) = (b01.template bit_cast_view<hf>() + neg1152) * d2;
        b.template select<32, 1>((kd * 2 + 1) * 32) = (b23.template bit_cast_view<hf>() + neg1152) * d2;
    }
}

template <int N>
ESIMD_INLINE es::simd<hf, N> to_finite_half(es::simd<float, N> v) SYCL_ESIMD_FUNCTION {
    return es::simd<hf, N>(es::min(es::max(v, -65504.0f), 65504.0f));
}

// -----------------------------------------------------------------------------
// 1. Q80PShexpGateUpSwigluGateDpasKernel
//    Grid: (SFF / 16) WGs x WG_TH threads.
//    Each WG computes 16 Gate cols and 16 Up cols in FP16 xmx::dpas<8, 8, float>,
//    fuses SwiGLU -> FP16 act_out[M, SFF], and WG 0 computes gate_out[M] = sigmoid(dot(X, w_gate_inp)).
//    Supports both separate W_gate/W_up [SFF, E] and fused W_gate [2*SFF, E] (W_up == nullptr).
// -----------------------------------------------------------------------------
template <int SFF, int WG_TH>
struct Q80PShexpGateUpSwigluGateDpasKernel {
    static_assert(SFF == 128 || SFF == 256 || SFF == 512);
    static_assert(WG_TH == 32);

    const uint8_t* W_gate;   // Q8_0_P [SFF, E] or fused [2*SFF, E]
    const uint8_t* W_up;     // Q8_0_P [SFF, E] or nullptr
    const float* X;          // [M, E] FP32 (64B aligned)
    const float* w_gate_inp; // [E] FP32 (64B aligned, nullable -> no gate_out written)
    hf* act_out;             // [M, SFF] FP16
    float* gate_out;         // [M] FP32 (nullable)
    int E, M;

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

        // WG 0 computes sigmoid(dot(X[m], w_gate_inp)) across its WG_TH threads.
        if (wg == 0 && w_gate_inp != nullptr && gate_out != nullptr) {
            constexpr auto al = es::properties{es::alignment<16>};
            const unsigned x_surf_w = static_cast<unsigned>(E) * 4u - 1u;
            const unsigned x_surf_h = static_cast<unsigned>(M) - 1u;
            const int elems_per_th  = E / WG_TH; // 64 when E=2048, WG_TH=32
            const size_t e_start    = static_cast<size_t>(tid) * elems_per_th;

            es::simd<float, 128> gacc = 0.0f;
            for (int c = 0; c < elems_per_th; c += 64) {
                const size_t e_off = e_start + c;
                es::simd<float, 64> w64 = es::block_load<float, 64>(w_gate_inp + e_off, al);
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    es::simd<float, 128> xr = esx::lsc_load_2d<float, 16, 8, 1, false, false>(
                        X, x_surf_w, x_surf_h, x_surf_w, static_cast<int>(e_off) + sub * 16, 0);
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

        const bool fused = (W_up == nullptr);
        const size_t n_rows_g = fused ? static_cast<size_t>(2 * SFF) : static_cast<size_t>(SFF);
        const uint32_t* Wg_u32 = reinterpret_cast<const uint32_t*>(W_gate);
        const uint32_t* Wu_u32 = reinterpret_cast<const uint32_t*>(fused ? W_gate : W_up);
        const uint16_t* dg_pack = reinterpret_cast<const uint16_t*>(W_gate + n_rows_g * static_cast<size_t>(E));
        const uint16_t* du_pack = fused
            ? dg_pack
            : reinterpret_cast<const uint16_t*>(W_up + static_cast<size_t>(SFF) * static_cast<size_t>(E));
        const int u_row_off = fused ? SFF : 0;

        const unsigned x_surf_w  = static_cast<unsigned>(E) * 4u - 1u;
        const unsigned x_surf_h  = static_cast<unsigned>(M) - 1u;
        const unsigned w_surf_w  = static_cast<unsigned>(E) - 1u;
        const unsigned w_surf_h  = static_cast<unsigned>(n_rows_g) - 1u;
        const unsigned wu_surf_h = fused ? w_surf_h : (static_cast<unsigned>(SFF) - 1u);
        const unsigned d_surf_w  = static_cast<unsigned>(E / 32) * 2u - 1u;

        es::simd<float, 128> acc_g = 0.0f, acc_u = 0.0f;
        const int pairs = E / 64;
        const int pairs_per_th = pairs / WG_TH;
        const int p0 = tid * pairs_per_th;

        for (int j = 0; j < pairs_per_th; ++j) {
            const int blk_even = (p0 + j) * 2;
            es::simd<uint16_t, 32> dwg = esx::lsc_load_2d<uint16_t, 2, 16, 1, false, false>(
                dg_pack, d_surf_w, w_surf_h, d_surf_w, blk_even, static_cast<int>(n0));
            es::simd<uint16_t, 32> dwu = esx::lsc_load_2d<uint16_t, 2, 16, 1, false, false>(
                du_pack, d_surf_w, wu_surf_h, d_surf_w, blk_even, static_cast<int>(n0 + u_row_off));
            #pragma unroll
            for (int sb = 0; sb < 2; ++sb) {
                const int k_blk = (blk_even + sb) * 32;
                const es::simd<hf, 128> a0 = to_finite_half(
                    esx::lsc_load_2d<float, 16, 8, 1, false, false>(X, x_surf_w, x_surf_h, x_surf_w, k_blk, 0));
                const es::simd<hf, 128> a1 = to_finite_half(
                    esx::lsc_load_2d<float, 16, 8, 1, false, false>(X, x_surf_w, x_surf_h, x_surf_w, k_blk + 16, 0));
                es::simd<uint32_t, 128> wtg = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                    Wg_u32, w_surf_w, w_surf_h, w_surf_w, k_blk / 4, static_cast<int>(n0));
                es::simd<uint32_t, 128> wtu = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                    Wu_u32, w_surf_w, wu_surf_h, w_surf_w, k_blk / 4, static_cast<int>(n0 + u_row_off));

                es::simd<hf, 16> dg_hf = dwg.template select<16, 2>(sb).template bit_cast_view<hf>();
                es::simd<hf, 16> du_hf = dwu.template select<16, 2>(sb).template bit_cast_view<hf>();
                es::simd<hf, 32> dg2, du2;
                dg2.template select<16, 2>(0) = dg_hf; dg2.template select<16, 2>(1) = dg_hf;
                du2.template select<16, 2>(0) = du_hf; du2.template select<16, 2>(1) = du_hf;
                es::simd<hf, 256> b;
                unpack_q80p_vnni_f16(wtg.template select<64, 1>(0), dg2, b);
                acc_g = xmx::dpas<8, 8, float>(acc_g, b, a0);
                unpack_q80p_vnni_f16(wtg.template select<64, 1>(64), dg2, b);
                acc_g = xmx::dpas<8, 8, float>(acc_g, b, a1);
                unpack_q80p_vnni_f16(wtu.template select<64, 1>(0), du2, b);
                acc_u = xmx::dpas<8, 8, float>(acc_u, b, a0);
                unpack_q80p_vnni_f16(wtu.template select<64, 1>(64), du2, b);
                acc_u = xmx::dpas<8, 8, float>(acc_u, b, a1);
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
            #pragma unroll
            for (int t = 0; t < WG_TH; ++t) {
                const uint32_t ro = static_cast<uint32_t>((t * 256u + m * 16u) * sizeof(float));
                sg += es::slm_block_load<float, 16>(ro);
                su += es::slm_block_load<float, 16>(ro + 512u);
            }
            const es::simd<float, 16> sw_val = sg * (1.0f / (1.0f + es::exp(-sg))) * su;
            const es::simd<hf, 16> h = to_finite_half(sw_val);
            es::block_store<hf, 16>(act_out + static_cast<size_t>(m) * SFF + n0, h);

            if (wg == 0 && w_gate_inp != nullptr && gate_out != nullptr) {
                const es::simd<float, WG_TH> gp = es::slm_block_load<float, WG_TH>(
                    SLM_DPAS_BYTES + static_cast<uint32_t>(m * WG_TH * sizeof(float)));
                const float tot = es::reduce<float>(gp, std::plus<>{});
                gate_out[static_cast<size_t>(m)] = 1.0f / (1.0f + es::exp(-tot));
            }
        }
    }
};

// -----------------------------------------------------------------------------
// 2. Q80PShexpDownGateAddDpasKernel
//    Grid: (E / 16) WGs x KS_WG threads (KS_WG = SFF / 64 -> 8 for 512, 4 for 256, 2 for 128).
//    Reads FP16 act_in[M, SFF], Q8_0_P W_dn[E, SFF] (L1-streaming, L2-cached),
//    accumulates via xmx::dpas<8, 8, float>, scales by gate_in[M] (or 1.0f if null),
//    and accumulates directly into dst[M, E] via 2D LSC RMW.
// -----------------------------------------------------------------------------
template <int SFF, int WG_TH>
struct Q80PShexpDownGateAddDpasKernel {
    static_assert(SFF == 128 || SFF == 256 || SFF == 512);
    static_assert(WG_TH == SFF / 64);

    const uint8_t* W_dn;  // [E, SFF] Q8_0_P
    const hf* act_in;     // [M, SFF] FP16
    const float* gate_in; // [M] FP32 (nullable -> gate = 1.0f)
    float* dst;           // [M, E] FP32 (64B aligned, accumulated in-place)
    int E, M;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr uint32_t SLM_BYTES = static_cast<uint32_t>(WG_TH) * 512u;
        es::slm_init<SLM_BYTES>();

        const size_t n0 = it.get_group(0) * 16;
        const int ks    = static_cast<int>(it.get_local_id(0));

        const uint16_t* d_pack = reinterpret_cast<const uint16_t*>(W_dn + static_cast<size_t>(E) * SFF);
        const uint32_t* W_u32  = reinterpret_cast<const uint32_t*>(W_dn);
        const unsigned a_surf_w = static_cast<unsigned>(SFF) * 2u - 1u;
        const unsigned a_surf_h = static_cast<unsigned>(M) - 1u;
        const unsigned w_surf_w = static_cast<unsigned>(SFF) - 1u;
        const unsigned w_surf_h = static_cast<unsigned>(E) - 1u;
        const unsigned d_surf_w = static_cast<unsigned>(SFF / 32) * 2u - 1u;
        const unsigned d_surf_h = static_cast<unsigned>(E) - 1u;
        const unsigned dst_w    = static_cast<unsigned>(E) * 4u - 1u;
        const unsigned dst_h    = static_cast<unsigned>(M) - 1u;

        // Each thread owns one 64-K block pair (2 Q8_0 blocks).
        const int b = ks * 2;
        es::simd<uint16_t, 32> dw;
        if constexpr (SFF < 512) {
            const size_t row_dwords = static_cast<size_t>(SFF / 64);
            const es::simd<size_t, 16> row_offsets(0, row_dwords * 4u);
            const uint16_t* first = d_pack + n0 * static_cast<size_t>(SFF / 32) + b;
            auto packed = es::gather<uint32_t, 16>(reinterpret_cast<const uint32_t*>(first), row_offsets);
            dw = packed.template bit_cast_view<uint16_t>();
        } else {
            dw = esx::lsc_load_2d<uint16_t, 2, 16, 1, false, false>(
                d_pack, d_surf_w, d_surf_h, d_surf_w, b, static_cast<int>(n0));
        }

        const int k0 = b * 32;
        const es::simd<hf, 128> a0 = esx::lsc_load_2d<hf, 16, 8, 1, false, false>(act_in, a_surf_w, a_surf_h, a_surf_w, k0, 0);
        const es::simd<hf, 128> a1 = esx::lsc_load_2d<hf, 16, 8, 1, false, false>(act_in, a_surf_w, a_surf_h, a_surf_w, k0 + 16, 0);
        const es::simd<hf, 128> a2 = esx::lsc_load_2d<hf, 16, 8, 1, false, false>(act_in, a_surf_w, a_surf_h, a_surf_w, k0 + 32, 0);
        const es::simd<hf, 128> a3 = esx::lsc_load_2d<hf, 16, 8, 1, false, false>(act_in, a_surf_w, a_surf_h, a_surf_w, k0 + 48, 0);

        es::simd<uint32_t, 128> wt0 = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false,
            esx::cache_hint::streaming, esx::cache_hint::cached>(
            W_u32, w_surf_w, w_surf_h, w_surf_w, k0 / 4, static_cast<int>(n0));
        es::simd<uint32_t, 128> wt1 = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false,
            esx::cache_hint::streaming, esx::cache_hint::cached>(
            W_u32, w_surf_w, w_surf_h, w_surf_w, (k0 + 32) / 4, static_cast<int>(n0));

        es::simd<hf, 16> d_hf0 = dw.template select<16, 2>(0).template bit_cast_view<hf>();
        es::simd<hf, 16> d_hf1 = dw.template select<16, 2>(1).template bit_cast_view<hf>();
        es::simd<hf, 32> d2_0, d2_1;
        d2_0.template select<16, 2>(0) = d_hf0; d2_0.template select<16, 2>(1) = d_hf0;
        d2_1.template select<16, 2>(0) = d_hf1; d2_1.template select<16, 2>(1) = d_hf1;

        es::simd<float, 128> acc = 0.0f;
        es::simd<hf, 256> bb;
        unpack_q80p_vnni_f16(wt0.template select<64, 1>(0),  d2_0, bb); acc = xmx::dpas<8, 8, float>(acc, bb, a0);
        unpack_q80p_vnni_f16(wt0.template select<64, 1>(64), d2_0, bb); acc = xmx::dpas<8, 8, float>(acc, bb, a1);
        unpack_q80p_vnni_f16(wt1.template select<64, 1>(0),  d2_1, bb); acc = xmx::dpas<8, 8, float>(acc, bb, a2);
        unpack_q80p_vnni_f16(wt1.template select<64, 1>(64), d2_1, bb); acc = xmx::dpas<8, 8, float>(acc, bb, a3);

        const uint32_t base = static_cast<uint32_t>(ks) * 512u;
        es::slm_block_store<float, 64>(base + 0u,   acc.template select<64, 1>(0));
        es::slm_block_store<float, 64>(base + 256u, acc.template select<64, 1>(64));
        es::barrier();
        if (ks != 0) return;

        for (int t = 1; t < WG_TH; ++t) {
            const uint32_t tb = static_cast<uint32_t>(t) * 512u;
            acc.template select<64, 1>(0)  += es::slm_block_load<float, 64>(tb + 0u);
            acc.template select<64, 1>(64) += es::slm_block_load<float, 64>(tb + 256u);
        }

        es::simd<float, 8> g_vals = 1.0f;
        if (gate_in != nullptr) {
            if (M == 8) {
                g_vals = es::block_load<float, 8>(gate_in);
            } else {
                const es::simd<size_t, 8> offsets(0, sizeof(float));
                const es::simd_mask<8> valid = es::simd<int, 8>(0, 1) < M;
                g_vals = es::gather<float, 8>(gate_in, offsets, valid, g_vals);
            }
        }

        es::simd<float, 128> prev = esx::lsc_load_2d<float, 16, 8, 1, false, false>(
            dst, dst_w, dst_h, dst_w, static_cast<int>(n0), 0);
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const float gm = static_cast<float>(g_vals[m]);
            prev.template select<16, 1>(m * 16) += acc.template select<16, 1>(m * 16) * gm;
        }
        esx::lsc_store_2d<float, 16, 8>(dst, dst_w, dst_h, dst_w, static_cast<int>(n0), 0, prev);
    }
};

// -----------------------------------------------------------------------------
// Launchers & Guard Contract
// -----------------------------------------------------------------------------
struct LaunchArgs {
    const uint8_t* w_gate;     // Q8_0_P [SFF, E] or fused [2*SFF, E] if w_up == nullptr
    const uint8_t* w_up;       // Q8_0_P [SFF, E] or nullptr (fused)
    const uint8_t* w_down;     // Q8_0_P [E, SFF]
    const float* x_cur;        // [M, E] FP32 (64B aligned)
    const float* w_gate_inp;   // [E] FP32 (64B aligned, nullable -> unit gate)
    hf* act;                   // [M, SFF] FP16 scratch (64B aligned)
    float* gate;               // [M] FP32 scratch (64B aligned, required if w_gate_inp != nullptr)
    float* dst;                // [M, E] FP32 (64B aligned, accumulated in-place)
    int e;                     // 2048
    int sff;                   // 128, 256, or 512
    int m;                     // 5..8
};

inline bool can_launch(bool in_order, const LaunchArgs& a) {
    auto aligned = [](const void* ptr) {
        return ptr != nullptr && (reinterpret_cast<uintptr_t>(ptr) % 64 == 0u);
    };
    return in_order &&
           a.m >= 5 && a.m <= 8 &&
           a.e == 2048 &&
           (a.sff == 128 || a.sff == 256 || a.sff == 512) &&
           aligned(a.w_gate) && (!a.w_up || aligned(a.w_up)) &&
           aligned(a.w_down) && aligned(a.x_cur) &&
           aligned(a.act) && aligned(a.dst) &&
           (!a.gate || aligned(a.gate)) &&
           (!a.w_gate_inp || (aligned(a.w_gate_inp) && a.gate));
}

inline bool can_launch(const sycl::queue& q, const LaunchArgs& a) {
    return can_launch(q.is_in_order(), a);
}

// Check both stages with can_launch before submitting either kernel.
inline sycl::event launch_gate_up(sycl::queue& q, const LaunchArgs& a) {
    auto submit = [&]<int SFF>() {
        constexpr int wg = 32;
        return q.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(SFF / 16) * wg, wg),
            Q80PShexpGateUpSwigluGateDpasKernel<SFF, wg>{
                a.w_gate, a.w_up, a.x_cur, a.w_gate_inp, a.act,
                a.w_gate_inp ? a.gate : nullptr, a.e, a.m});
    };
    if (a.sff == 128) return submit.template operator()<128>();
    if (a.sff == 256) return submit.template operator()<256>();
    return submit.template operator()<512>();
}

inline sycl::event launch_down(sycl::queue& q, const LaunchArgs& a) {
    auto submit = [&]<int SFF>() {
        constexpr int wg = SFF / 64;
        return q.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(a.e / 16) * wg, wg),
            Q80PShexpDownGateAddDpasKernel<SFF, wg>{
                a.w_down, a.act, a.w_gate_inp ? a.gate : nullptr, a.dst, a.e, a.m});
    };
    if (a.sff == 128) return submit.template operator()<128>();
    if (a.sff == 256) return submit.template operator()<256>();
    return submit.template operator()<512>();
}

} // namespace b70::q80p_shexp_dpas_m8
