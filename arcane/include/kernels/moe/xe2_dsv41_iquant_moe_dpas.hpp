#pragma once
// DeepSeek-V4.1-Flash grouped routed-MoE XMX DPAS kernels for Xe2 (B70).
// Supports IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S across M = 1..max_m
// with exact 0-ULP M-invariance, asymmetric SwiGLU clamping, and FP32 activation
// fallback when dn_type is non-I-quant (e.g. blk.00 GGML_Q2_K).

#include "xe2_iq12_moe_dpas_m8.hpp"   // also pulls in xe2_iq3_moe_dpas_m8.hpp
#include "dsv41_ep.hpp"
#include "device.hpp"
#include "platform.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace b70::dsv41_moe_dpas {

namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using hf = sycl::half;

inline constexpr bool is_dsv41_dpas_type(uint32_t wtype) noexcept {
    return iq12_moe_dpas::is_iq12_dpas_type(wtype) || iq3_moe_dpas::is_iq3_dpas_type(wtype);
}

namespace detail {

inline constexpr size_t round_up_256(size_t v) noexcept {
    return (v + 255u) & ~size_t(255u);
}

inline size_t checked_mul(size_t a, size_t b, const char* msg) {
    if (a && b > std::numeric_limits<size_t>::max() / a) {
        throw std::invalid_argument(msg);
    }
    return a * b;
}

template <class A, class B>
inline void require_disjoint(const A* a, size_t na, const B* b, size_t nb) {
    const size_t ax = checked_mul(na, sizeof(A), "DSV41 byte extent overflow");
    const size_t by = checked_mul(nb, sizeof(B), "DSV41 byte extent overflow");
    if (dsv41_ep::ranges_overlap_bytes(a, ax, b, by)) {
        throw std::invalid_argument("launch_dsv41_routed_moe_dpas: overlapping buffer range");
    }
}

inline constexpr size_t block_bytes(uint32_t wtype) noexcept {
    return iq12_moe_dpas::is_iq12_dpas_type(wtype)
        ? iq12_moe_dpas::block_bytes(wtype)
        : iq3_moe_dpas::block_bytes(wtype);
}

inline constexpr size_t xmx_tile_bytes(uint32_t wtype) noexcept {
    return 16u * block_bytes(wtype);
}

template <uint32_t WType>
inline constexpr size_t tile_dw() noexcept {
    if constexpr (iq12_moe_dpas::is_iq12_dpas_type(WType)) {
        return iq12_moe_dpas::tile_dw<WType>();
    } else if constexpr (WType == GGML_IQ3_S) {
        return iq3_moe_dpas::kIq3sTileDw;
    } else {
        static_assert(WType == GGML_IQ3_XXS);
        return iq3_moe_dpas::kIq3xxsTileDw;
    }
}

template <uint32_t WType>
inline constexpr int lut_dw_for() noexcept {
    if constexpr (iq12_moe_dpas::is_iq12_dpas_type(WType)) {
        return iq12_moe_dpas::lut_dw_for<WType>();
    } else if constexpr (WType == GGML_IQ3_S) {
        return 1024;
    } else {
        static_assert(WType == GGML_IQ3_XXS);
        return 512;
    }
}

inline constexpr size_t kTotalLutDw =
    iq12_moe_dpas::iq2s_hf.size() +
    iq12_moe_dpas::iq2xs_hf.size() +
    iq12_moe_dpas::iq2xxs_hf.size() +
    iq12_moe_dpas::iq1m_hf.size() +
    iq3_moe_dpas::iq3s_hf.size() +
    iq3_moe_dpas::iq3xxs_hf.size();

struct MetaOffsets {
    size_t exp = 0;
    size_t cnt = 0;
    size_t tok = 0;
    size_t slot = 0;
    size_t wt = 0;
    size_t total = 0;
};

inline MetaOffsets compute_meta_offsets(int n_tiles) {
    const size_t n = static_cast<size_t>(n_tiles);
    MetaOffsets o{};
    o.exp   = 0u;
    o.cnt   = o.exp  + round_up_256(checked_mul(n, sizeof(int32_t), "DSV41 meta overflow"));
    o.tok   = o.cnt  + round_up_256(checked_mul(n, sizeof(int32_t), "DSV41 meta overflow"));
    o.slot  = o.tok  + round_up_256(checked_mul(n, 8u * sizeof(int32_t), "DSV41 meta overflow"));
    o.wt    = o.slot + round_up_256(checked_mul(n, 8u * sizeof(int32_t), "DSV41 meta overflow"));
    o.total = o.wt   + round_up_256(checked_mul(n, 8u * sizeof(float), "DSV41 meta overflow"));
    return o;
}

template <bool Inverse>
inline bool convert_dsv41_gpu_inplace(sycl::queue& q, uint32_t type, uint8_t* weights,
                                      int n_experts, int N, int K) {
    if (!q.is_in_order() || !weights || (reinterpret_cast<uintptr_t>(weights) & 1u) != 0 ||
        !is_dsv41_dpas_type(type) || n_experts <= 0 || n_experts > 512 ||
        N <= 0 || (N % 16) != 0 || K <= 0 || K > 5120 || (K % 256) != 0)
        return false;
    const size_t nb = static_cast<size_t>(K) / 256u;
    const size_t band_hw = nb * (xmx_tile_bytes(type) / sizeof(uint16_t));
    const size_t groups = static_cast<size_t>(n_experts) * static_cast<size_t>(N / 16);
    constexpr size_t wg = 128u;
    if (groups > std::numeric_limits<size_t>::max() / wg) return false;
    auto ev = q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint16_t, 1> tmp(band_hw, h);
        auto run_iq12 = [&]<uint32_t WT>() {
            h.parallel_for(sycl::nd_range<1>(groups * wg, wg),
                           iq12_moe_dpas::ConvertIq12BandKernel<WT, Inverse>{
                               reinterpret_cast<uint16_t*>(weights), nb, band_hw, tmp});
        };
        auto run_iq3 = [&]<uint32_t WT>() {
            h.parallel_for(sycl::nd_range<1>(groups * wg, wg),
                           iq3_moe_dpas::ConvertIq3BandKernel<WT, Inverse>{
                               reinterpret_cast<uint16_t*>(weights), nb, band_hw, tmp});
        };
        if (type == GGML_IQ2_S)        run_iq12.template operator()<GGML_IQ2_S>();
        else if (type == GGML_IQ2_XS)  run_iq12.template operator()<GGML_IQ2_XS>();
        else if (type == GGML_IQ2_XXS) run_iq12.template operator()<GGML_IQ2_XXS>();
        else if (type == GGML_IQ1_S)   run_iq12.template operator()<GGML_IQ1_S>();
        else if (type == GGML_IQ1_M)   run_iq12.template operator()<GGML_IQ1_M>();
        else if (type == GGML_IQ3_S)   run_iq3.template operator()<GGML_IQ3_S>();
        else                           run_iq3.template operator()<GGML_IQ3_XXS>();
    });
    ::b70::prof_emit(ev);
    q.wait_and_throw();
    return true;
}

// Convert [M, E] FP32 activations into clamped FP16 in ws.d_x_hf.
struct Dsv41PackXHalfKernel {
    const float* x;
    hf* x_hf;
    size_t n_elems; // M * E (divisible by 256)

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        const size_t idx = it.get_global_linear_id() * 4u;
        if (idx >= n_elems) return;
        const auto v = *reinterpret_cast<const sycl::float4*>(x + idx);
        sycl::vec<hf, 4> h;
        h[0] = static_cast<hf>(sycl::fmin(sycl::fmax(v[0], -65504.0f), 65504.0f));
        h[1] = static_cast<hf>(sycl::fmin(sycl::fmax(v[1], -65504.0f), 65504.0f));
        h[2] = static_cast<hf>(sycl::fmin(sycl::fmax(v[2], -65504.0f), 65504.0f));
        h[3] = static_cast<hf>(sycl::fmin(sycl::fmax(v[3], -65504.0f), 65504.0f));
        *reinterpret_cast<sycl::vec<hf, 4>*>(x_hf + idx) = h;
    }
};

// Load up to cnt <= 8 activation rows into DPAS A matrices a0 (first 16 K) and a1 (second 16 K).
template <typename ElemT, bool CacheL1>
ESIMD_INLINE void load_act_rows_32(
    const ElemT* act_base,
    int stride_k,
    int k0,
    int cnt,
    const es::simd<int32_t, 8>& row_ids,
    es::simd<hf, 128>& a0,
    es::simd<hf, 128>& a1
) SYCL_ESIMD_FUNCTION {
    a0 = hf(0.0f);
    a1 = hf(0.0f);
    for (int c = 0; c < cnt; ++c) {
        const int r = row_ids[c];
        const ElemT* p = act_base + static_cast<size_t>(r) * static_cast<size_t>(stride_k) + k0;
        es::simd<hf, 32> xc;
        if constexpr (std::is_same_v<ElemT, float>) {
            const es::simd<float, 32> xf = es::block_load<float, 32>(p);
            xc = es::simd<hf, 32>(es::min(es::max(xf, -65504.0f), 65504.0f));
        } else if constexpr (CacheL1) {
            xc = es::block_load<hf, 32>(p, es::properties{
                es::cache_hint_L1<es::cache_hint::cached>,
                es::cache_hint_L2<es::cache_hint::cached>
            });
        } else {
            xc = es::block_load<hf, 32>(p);
        }
        a0.template select<16, 1>(c * 16) = xc.template select<16, 1>(0);
        a1.template select<16, 1>(c * 16) = xc.template select<16, 1>(16);
    }
}

// Paired Gate + Up evaluation for IQ1/IQ2: loads a0, a1 once per blk32 and reuses across Gate and Up.
template <uint32_t WType, typename LoadA>
ESIMD_INLINE void eval_iq12_tile_pair(
    const uint32_t* tg,
    const uint32_t* tu,
    int b,
    LoadA&& load_a,
    es::simd<float, 128>& acc_g,
    es::simd<float, 128>& acc_u
) SYCL_ESIMD_FUNCTION {
    using iq12_moe_dpas::kIq1mOffQhDw;
    using iq12_moe_dpas::kIq1mOffQsDw;
    using iq12_moe_dpas::kIq1mOffScalesDw;
    using iq12_moe_dpas::kIq1sOffDHw;
    using iq12_moe_dpas::kIq1sOffQhDw;
    using iq12_moe_dpas::kIq1sOffQsDw;
    using iq12_moe_dpas::kIq2sOffDHw;
    using iq12_moe_dpas::kIq2sOffQhDw;
    using iq12_moe_dpas::kIq2sOffQsDw;
    using iq12_moe_dpas::kIq2sOffScalesDw;
    using iq12_moe_dpas::kIq2sOffSignsDw;
    using iq12_moe_dpas::kIq2xsOffDHw;
    using iq12_moe_dpas::kIq2xsOffQsDw;
    using iq12_moe_dpas::kIq2xsOffScalesDw;
    using iq12_moe_dpas::kIq2xxsOffDHw;
    using iq12_moe_dpas::kIq2xxsOffQvDw;
    using iq12_moe_dpas::kIq2xxsOffSvDw;
    using iq12_moe_dpas::load_stream_cached;
    using iq12_moe_dpas::parity7_to_8;
    using iq12_moe_dpas::scale_acc_8;
    using iq12_moe_dpas::unpack_iq1_vnni_16;
    using iq12_moe_dpas::unpack_iq2_vnni_16;

    if constexpr (WType == GGML_IQ2_S) {
        es::simd<uint16_t, 16> dg_u = load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tg) + kIq2sOffDHw);
        es::simd<uint16_t, 16> du_u = load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tu) + kIq2sOffDHw);
        const es::simd<float, 16> dqg = es::simd<float, 16>(dg_u.template bit_cast_view<hf>()) * 0.25f;
        const es::simd<float, 16> dqu = es::simd<float, 16>(du_u.template bit_cast_view<hf>()) * 0.25f;
        es::simd<uint32_t, 32> qhg = load_stream_cached<uint32_t, 32>(tg + kIq2sOffQhDw);
        es::simd<uint32_t, 32> qhu = load_stream_cached<uint32_t, 32>(tu + kIq2sOffQhDw);
        es::simd<uint32_t, 32> scg = load_stream_cached<uint32_t, 32>(tg + kIq2sOffScalesDw);
        es::simd<uint32_t, 32> scu = load_stream_cached<uint32_t, 32>(tu + kIq2sOffScalesDw);

        #pragma nounroll
        for (int half = 0; half < 2; ++half) {
            es::simd<uint32_t, 64> qsg = load_stream_cached<uint32_t, 64>(tg + kIq2sOffQsDw + half * 64u);
            es::simd<uint32_t, 64> qsu = load_stream_cached<uint32_t, 64>(tu + kIq2sOffQsDw + half * 64u);
            es::simd<uint32_t, 64> sgg = load_stream_cached<uint32_t, 64>(tg + kIq2sOffSignsDw + half * 64u);
            es::simd<uint32_t, 64> sgu = load_stream_cached<uint32_t, 64>(tu + kIq2sOffSignsDw + half * 64u);
            const es::simd<uint32_t, 16> qhg_h = qhg.template select<16, 1>(half * 16);
            const es::simd<uint32_t, 16> qhu_h = qhu.template select<16, 1>(half * 16);
            const es::simd<uint32_t, 16> scg_h = scg.template select<16, 1>(half * 16);
            const es::simd<uint32_t, 16> scu_h = scu.template select<16, 1>(half * 16);

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int ib = half * 4 + j;
                const uint32_t sh = static_cast<uint32_t>(8 * j);
                es::simd<hf, 128> a0, a1;
                load_a(b * 8 + ib, a0, a1);

                auto run_one = [&](es::simd<uint32_t, 64>& qs, es::simd<uint32_t, 64>& sg,
                                   const es::simd<uint32_t, 16>& qh_h, const es::simd<uint32_t, 16>& sc_h,
                                   const es::simd<float, 16>& dq, es::simd<float, 128>& acc) SYCL_ESIMD_FUNCTION {
                    const es::simd<uint32_t, 16> qs_ib = qs.template select<16, 1>(j * 16);
                    const es::simd<uint32_t, 16> sg_ib = sg.template select<16, 1>(j * 16);
                    const es::simd<uint32_t, 16> qh_ib = (qh_h >> sh) & 0xFFu;
                    const es::simd<uint32_t, 16> sc_ib = (sc_h >> sh) & 0xFFu;
                    es::simd<hf, 256> bw;
                    unpack_iq2_vnni_16(
                        (qs_ib & 0xFFu)         | ((qh_ib & 0x03u) << 8u), sg_ib & 0xFFu,
                        ((qs_ib >> 8u) & 0xFFu) | (((qh_ib >> 2u) & 0x03u) << 8u), (sg_ib >> 8u) & 0xFFu,
                        bw);
                    const es::simd<float, 128> s0 = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a0);
                    scale_acc_8(acc, s0, dq * (0.5f + es::simd<float, 16>(sc_ib & 0x0Fu)));

                    unpack_iq2_vnni_16(
                        ((qs_ib >> 16u) & 0xFFu) | (((qh_ib >> 4u) & 0x03u) << 8u), (sg_ib >> 16u) & 0xFFu,
                        (qs_ib >> 24u)           | (((qh_ib >> 6u) & 0x03u) << 8u), sg_ib >> 24u,
                        bw);
                    const es::simd<float, 128> s1 = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a1);
                    scale_acc_8(acc, s1, dq * (0.5f + es::simd<float, 16>(sc_ib >> 4u)));
                };
                run_one(qsg, sgg, qhg_h, scg_h, dqg, acc_g);
                run_one(qsu, sgu, qhu_h, scu_h, dqu, acc_u);
            }
        }
    } else if constexpr (WType == GGML_IQ2_XS) {
        es::simd<uint16_t, 16> dg_u = load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tg) + kIq2xsOffDHw);
        es::simd<uint16_t, 16> du_u = load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tu) + kIq2xsOffDHw);
        const es::simd<float, 16> dqg = es::simd<float, 16>(dg_u.template bit_cast_view<hf>()) * 0.25f;
        const es::simd<float, 16> dqu = es::simd<float, 16>(du_u.template bit_cast_view<hf>()) * 0.25f;
        es::simd<uint32_t, 32> scg = load_stream_cached<uint32_t, 32>(tg + kIq2xsOffScalesDw);
        es::simd<uint32_t, 32> scu = load_stream_cached<uint32_t, 32>(tu + kIq2xsOffScalesDw);

        #pragma nounroll
        for (int half = 0; half < 2; ++half) {
            es::simd<uint32_t, 128> qsg = load_stream_cached<uint32_t, 128>(tg + kIq2xsOffQsDw + half * 128u);
            es::simd<uint32_t, 128> qsu = load_stream_cached<uint32_t, 128>(tu + kIq2xsOffQsDw + half * 128u);
            const es::simd<uint32_t, 16> scg_h = scg.template select<16, 1>(half * 16);
            const es::simd<uint32_t, 16> scu_h = scu.template select<16, 1>(half * 16);

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int ib = half * 4 + j;
                const uint32_t sh = static_cast<uint32_t>(8 * j);
                es::simd<hf, 128> a0, a1;
                load_a(b * 8 + ib, a0, a1);

                auto run_one = [&](es::simd<uint32_t, 128>& qs, const es::simd<uint32_t, 16>& sc_h,
                                   const es::simd<float, 16>& dq, es::simd<float, 128>& acc) SYCL_ESIMD_FUNCTION {
                    const es::simd<uint32_t, 16> sc_ib = (sc_h >> sh) & 0xFFu;
                    es::simd<hf, 256> bw;
                    {
                        const es::simd<uint32_t, 16> qs0 = qs.template select<16, 1>(j * 32 + 0);
                        const es::simd<uint32_t, 16> q0 = qs0 & 0xFFFFu;
                        const es::simd<uint32_t, 16> q1 = qs0 >> 16u;
                        unpack_iq2_vnni_16(q0 & 511u, parity7_to_8(q0 >> 9u),
                                           q1 & 511u, parity7_to_8(q1 >> 9u), bw);
                        const es::simd<float, 128> s0 = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a0);
                        scale_acc_8(acc, s0, dq * (0.5f + es::simd<float, 16>(sc_ib & 0x0Fu)));
                    }
                    {
                        const es::simd<uint32_t, 16> qs1 = qs.template select<16, 1>(j * 32 + 16);
                        const es::simd<uint32_t, 16> q0 = qs1 & 0xFFFFu;
                        const es::simd<uint32_t, 16> q1 = qs1 >> 16u;
                        unpack_iq2_vnni_16(q0 & 511u, parity7_to_8(q0 >> 9u),
                                           q1 & 511u, parity7_to_8(q1 >> 9u), bw);
                        const es::simd<float, 128> s1 = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a1);
                        scale_acc_8(acc, s1, dq * (0.5f + es::simd<float, 16>(sc_ib >> 4u)));
                    }
                };
                run_one(qsg, scg_h, dqg, acc_g);
                run_one(qsu, scu_h, dqu, acc_u);
            }
        }
    } else if constexpr (WType == GGML_IQ2_XXS) {
        es::simd<uint16_t, 16> dg_u = load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tg) + kIq2xxsOffDHw);
        es::simd<uint16_t, 16> du_u = load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tu) + kIq2xxsOffDHw);
        const es::simd<float, 16> dqg = es::simd<float, 16>(dg_u.template bit_cast_view<hf>()) * 0.25f;
        const es::simd<float, 16> dqu = es::simd<float, 16>(du_u.template bit_cast_view<hf>()) * 0.25f;

        #pragma nounroll
        for (int half = 0; half < 2; ++half) {
            es::simd<uint32_t, 64> qvg = load_stream_cached<uint32_t, 64>(tg + kIq2xxsOffQvDw + half * 64u);
            es::simd<uint32_t, 64> qvu = load_stream_cached<uint32_t, 64>(tu + kIq2xxsOffQvDw + half * 64u);
            es::simd<uint32_t, 64> svg = load_stream_cached<uint32_t, 64>(tg + kIq2xxsOffSvDw + half * 64u);
            es::simd<uint32_t, 64> svu = load_stream_cached<uint32_t, 64>(tu + kIq2xxsOffSvDw + half * 64u);

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int ib = half * 4 + j;
                es::simd<hf, 128> a0, a1;
                load_a(b * 8 + ib, a0, a1);

                auto run_one = [&](es::simd<uint32_t, 64>& qv, es::simd<uint32_t, 64>& sv,
                                   const es::simd<float, 16>& dq, es::simd<float, 128>& acc) SYCL_ESIMD_FUNCTION {
                    const es::simd<uint32_t, 16> qv_ib = qv.template select<16, 1>(j * 16);
                    const es::simd<uint32_t, 16> sv_ib = sv.template select<16, 1>(j * 16);
                    const es::simd<float, 16> db = dq * (0.5f + es::simd<float, 16>(sv_ib >> 28u));
                    es::simd<hf, 256> bw;
                    unpack_iq2_vnni_16(qv_ib & 0xFFu,         parity7_to_8(sv_ib & 127u),
                                       (qv_ib >> 8u) & 0xFFu, parity7_to_8((sv_ib >> 7u) & 127u), bw);
                    es::simd<float, 128> sub_acc = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a0);
                    unpack_iq2_vnni_16((qv_ib >> 16u) & 0xFFu, parity7_to_8((sv_ib >> 14u) & 127u),
                                       qv_ib >> 24u,           parity7_to_8((sv_ib >> 21u) & 127u), bw);
                    sub_acc = xmx::dpas<8, 8, float>(sub_acc, bw, a1);
                    scale_acc_8(acc, sub_acc, db);
                };
                run_one(qvg, svg, dqg, acc_g);
                run_one(qvu, svu, dqu, acc_u);
            }
        }
    } else if constexpr (WType == GGML_IQ1_S) {
        es::simd<uint16_t, 16> dg_bits = load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tg) + kIq1sOffDHw);
        es::simd<uint16_t, 16> du_bits = load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(tu) + kIq1sOffDHw);
        const es::simd<float, 16> dg = es::simd<float, 16>(dg_bits.template bit_cast_view<hf>());
        const es::simd<float, 16> du = es::simd<float, 16>(du_bits.template bit_cast_view<hf>());

        #pragma nounroll
        for (int pair = 0; pair < 4; ++pair) {
            const es::simd<uint32_t, 16> qhg_pair = load_stream_cached<uint32_t, 16>(tg + kIq1sOffQhDw + pair * 16);
            const es::simd<uint32_t, 16> qhu_pair = load_stream_cached<uint32_t, 16>(tu + kIq1sOffQhDw + pair * 16);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int ib = 2 * pair + j;
                es::simd<hf, 128> a0, a1;
                load_a(b * 8 + ib, a0, a1);

                auto run_one = [&](const uint32_t* tile, const es::simd<uint32_t, 16>& qh_pair,
                                   const es::simd<float, 16>& d, es::simd<float, 128>& acc) SYCL_ESIMD_FUNCTION {
                    const es::simd<uint32_t, 16> qh = (qh_pair >> (16 * j)) & 0xFFFFu;
                    const es::simd<uint32_t, 16> qs = load_stream_cached<uint32_t, 16>(tile + kIq1sOffQsDw + ib * 16);
                    const es::simd<float, 16> db = d * es::simd<float, 16>(1u + 2u * ((qh >> 12u) & 7u));
                    const es::simd<uint32_t, 16> delta_signs = (qh >> 15u) * 0x88u;
                    es::simd<hf, 256> bw;
                    unpack_iq1_vnni_16(
                        (qs & 0xFFu)         | ((qh & 7u) << 8u),
                        ((qs >> 8u) & 0xFFu) | (((qh >> 3u) & 7u) << 8u), delta_signs, bw);
                    es::simd<float, 128> sub_acc = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a0);
                    unpack_iq1_vnni_16(
                        ((qs >> 16u) & 0xFFu) | (((qh >> 6u) & 7u) << 8u),
                        (qs >> 24u)           | (((qh >> 9u) & 7u) << 8u), delta_signs, bw);
                    sub_acc = xmx::dpas<8, 8, float>(sub_acc, bw, a1);
                    scale_acc_8(acc, sub_acc, db);
                };
                run_one(tg, qhg_pair, dg, acc_g);
                run_one(tu, qhu_pair, du, acc_u);
            }
        }
    } else {
        static_assert(WType == GGML_IQ1_M);
        es::simd<uint32_t, 32> scg = load_stream_cached<uint32_t, 32>(tg + kIq1mOffScalesDw);
        es::simd<uint32_t, 32> scu = load_stream_cached<uint32_t, 32>(tu + kIq1mOffScalesDw);
        const es::simd<uint32_t, 16> scg_lo = scg.template select<16, 1>(0);
        const es::simd<uint32_t, 16> scg_hi = scg.template select<16, 1>(16);
        const es::simd<uint32_t, 16> scu_lo = scu.template select<16, 1>(0);
        const es::simd<uint32_t, 16> scu_hi = scu.template select<16, 1>(16);
        es::simd<uint16_t, 16> dg_bits =
            ((scg_lo >> 12u) & 0x000Fu) | ((scg_lo >> 24u) & 0x00F0u) |
            ((scg_hi >>  4u) & 0x0F00u) | ((scg_hi >> 16u) & 0xF000u);
        es::simd<uint16_t, 16> du_bits =
            ((scu_lo >> 12u) & 0x000Fu) | ((scu_lo >> 24u) & 0x00F0u) |
            ((scu_hi >>  4u) & 0x0F00u) | ((scu_hi >> 16u) & 0xF000u);
        const es::simd<float, 16> dvg = es::simd<float, 16>(dg_bits.template bit_cast_view<hf>());
        const es::simd<float, 16> dvu = es::simd<float, 16>(du_bits.template bit_cast_view<hf>());

        #pragma nounroll
        for (int half = 0; half < 2; ++half) {
            es::simd<uint32_t, 64> qsg = load_stream_cached<uint32_t, 64>(tg + kIq1mOffQsDw + half * 64u);
            es::simd<uint32_t, 64> qsu = load_stream_cached<uint32_t, 64>(tu + kIq1mOffQsDw + half * 64u);
            es::simd<uint32_t, 32> qhg = load_stream_cached<uint32_t, 32>(tg + kIq1mOffQhDw + half * 32u);
            es::simd<uint32_t, 32> qhu = load_stream_cached<uint32_t, 32>(tu + kIq1mOffQhDw + half * 32u);
            const es::simd<uint32_t, 16> scg_h = (half == 0) ? scg_lo : scg_hi;
            const es::simd<uint32_t, 16> scu_h = (half == 0) ? scu_lo : scu_hi;

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int ib = half * 4 + j;
                const uint32_t sc_sh = static_cast<uint32_t>((j >> 1) * 16 + (j & 1) * 6);
                es::simd<hf, 128> a0, a1;
                load_a(b * 8 + ib, a0, a1);

                auto run_one = [&](es::simd<uint32_t, 64>& qs, es::simd<uint32_t, 32>& qh,
                                   const es::simd<uint32_t, 16>& sc_h, const es::simd<float, 16>& dv,
                                   es::simd<float, 128>& acc) SYCL_ESIMD_FUNCTION {
                    const es::simd<uint32_t, 16> qs_ib = qs.template select<16, 1>(j * 16);
                    es::simd<uint32_t, 16> qh_dw = qh.template select<16, 1>((j >> 1) * 16);
                    const es::simd<uint32_t, 16> qh_ib = (j & 1) ? (qh_dw >> 16u) : (qh_dw & 0xFFFFu);
                    es::simd<hf, 256> bw;
                    {
                        const es::simd<uint32_t, 16> qh0 = qh_ib & 0xFFu;
                        const es::simd<float, 16> db0 = dv * es::simd<float, 16>(1u + 2u * ((sc_h >> sc_sh) & 7u));
                        unpack_iq1_vnni_16(
                            (qs_ib & 0xFFu)         | ((qh0 & 0x07u) << 8u),
                            ((qs_ib >> 8u) & 0xFFu) | (((qh0 >> 4u) & 0x07u) << 8u), qh0, bw);
                        const es::simd<float, 128> s0 = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a0);
                        scale_acc_8(acc, s0, db0);
                    }
                    {
                        const es::simd<uint32_t, 16> qh1 = (qh_ib >> 8u) & 0xFFu;
                        const es::simd<float, 16> db1 = dv * es::simd<float, 16>(1u + 2u * ((sc_h >> (sc_sh + 3u)) & 7u));
                        unpack_iq1_vnni_16(
                            ((qs_ib >> 16u) & 0xFFu) | ((qh1 & 0x07u) << 8u),
                            (qs_ib >> 24u)           | (((qh1 >> 4u) & 0x07u) << 8u), qh1, bw);
                        const es::simd<float, 128> s1 = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a1);
                        scale_acc_8(acc, s1, db1);
                    }
                };
                run_one(qsg, qhg, scg_h, dvg, acc_g);
                run_one(qsu, qhu, scu_h, dvu, acc_u);
            }
        }
    }
}

// Unified single (Down) or paired (Gate+Up) tile evaluation for IQ3_S / IQ3_XXS.
template <uint32_t WType, bool Paired, typename LoadA>
ESIMD_INLINE void eval_iq3_tile(
    const uint32_t* t0,
    const uint32_t* t1,
    int b,
    LoadA&& load_a,
    es::simd<float, 128>& acc0,
    es::simd<float, 128>& acc1
) SYCL_ESIMD_FUNCTION {
    using iq3_moe_dpas::kIq3sOffDHw;
    using iq3_moe_dpas::kIq3sOffQhDw;
    using iq3_moe_dpas::kIq3sOffQsDw;
    using iq3_moe_dpas::kIq3sOffScalesDw;
    using iq3_moe_dpas::kIq3sOffSignsDw;
    using iq3_moe_dpas::kIq3xxsOffDHw;
    using iq3_moe_dpas::kIq3xxsOffQsDw;
    using iq3_moe_dpas::kIq3xxsOffSvDw;
    using iq3_moe_dpas::load_stream_cached;
    using iq3_moe_dpas::scale_acc_8;
    using iq3_moe_dpas::unpack_iq3s_vnni_16;
    using iq3_moe_dpas::unpack_iq3xxs_vnni_16;

    if constexpr (WType == GGML_IQ3_S) {
        const es::simd<uint32_t, 16> sc0 = load_stream_cached<uint32_t, 16>(t0 + kIq3sOffScalesDw);
        es::simd<uint16_t, 16> d0_u = load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(t0) + kIq3sOffDHw);
        const es::simd<float, 16> dv0 = es::simd<float, 16>(d0_u.template bit_cast_view<hf>());
        es::simd<uint32_t, 32> qh0 = load_stream_cached<uint32_t, 32>(t0 + kIq3sOffQhDw);

        es::simd<uint32_t, 16> sc1{};
        es::simd<float, 16> dv1{};
        es::simd<uint32_t, 32> qh1{};
        if constexpr (Paired) {
            sc1 = load_stream_cached<uint32_t, 16>(t1 + kIq3sOffScalesDw);
            es::simd<uint16_t, 16> d1_u = load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(t1) + kIq3sOffDHw);
            dv1 = es::simd<float, 16>(d1_u.template bit_cast_view<hf>());
            qh1 = load_stream_cached<uint32_t, 32>(t1 + kIq3sOffQhDw);
        }

        #pragma nounroll
        for (int half = 0; half < 2; ++half) {
            es::simd<uint32_t, 128> qs0 = load_stream_cached<uint32_t, 128>(t0 + kIq3sOffQsDw + half * 128u);
            es::simd<uint32_t, 64>  sg0 = load_stream_cached<uint32_t, 64>(t0 + kIq3sOffSignsDw + half * 64u);
            const es::simd<uint32_t, 16> qh0_h = qh0.template select<16, 1>(half * 16);

            es::simd<uint32_t, 128> qs1{};
            es::simd<uint32_t, 64>  sg1{};
            es::simd<uint32_t, 16>  qh1_h{};
            if constexpr (Paired) {
                qs1 = load_stream_cached<uint32_t, 128>(t1 + kIq3sOffQsDw + half * 128u);
                sg1 = load_stream_cached<uint32_t, 64>(t1 + kIq3sOffSignsDw + half * 64u);
                qh1_h = qh1.template select<16, 1>(half * 16);
            }

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int ib = half * 4 + j;
                const uint32_t qh_sh = static_cast<uint32_t>(8 * j);
                const uint32_t sc_sh = static_cast<uint32_t>(4 * ib);
                es::simd<hf, 128> a0, a1;
                load_a(b * 8 + ib, a0, a1);

                auto run_one = [&](es::simd<uint32_t, 128>& qs, es::simd<uint32_t, 64>& sg,
                                   const es::simd<uint32_t, 16>& qh_h, const es::simd<uint32_t, 16>& sc,
                                   const es::simd<float, 16>& dv, es::simd<float, 128>& acc) SYCL_ESIMD_FUNCTION {
                    const es::simd<uint32_t, 16> qh_ib = (qh_h >> qh_sh) & 0xFFu;
                    const es::simd<uint32_t, 16> sg_ib = sg.template select<16, 1>(j * 16);
                    const es::simd<uint32_t, 16> sn    = (sc >> sc_sh) & 15u;
                    const es::simd<float, 16> db       = dv * es::simd<float, 16>(1u + 2u * sn);
                    es::simd<hf, 256> bw;
                    unpack_iq3s_vnni_16(qs.template select<16, 1>(j * 32 + 0),  qh_ib & 0x0Fu,        sg_ib & 0xFFFFu, bw);
                    es::simd<float, 128> sub_acc = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a0);
                    unpack_iq3s_vnni_16(qs.template select<16, 1>(j * 32 + 16), (qh_ib >> 4u) & 0x0Fu, sg_ib >> 16u,   bw);
                    sub_acc = xmx::dpas<8, 8, float>(sub_acc, bw, a1);
                    scale_acc_8(acc, sub_acc, db);
                };
                run_one(qs0, sg0, qh0_h, sc0, dv0, acc0);
                if constexpr (Paired) {
                    run_one(qs1, sg1, qh1_h, sc1, dv1, acc1);
                }
            }
        }
    } else {
        static_assert(WType == GGML_IQ3_XXS);
        es::simd<uint16_t, 16> d0_u = load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(t0) + kIq3xxsOffDHw);
        const es::simd<float, 16> dv0 = es::simd<float, 16>(d0_u.template bit_cast_view<hf>()) * 0.5f;
        es::simd<float, 16> dv1{};
        if constexpr (Paired) {
            es::simd<uint16_t, 16> d1_u = load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(t1) + kIq3xxsOffDHw);
            dv1 = es::simd<float, 16>(d1_u.template bit_cast_view<hf>()) * 0.5f;
        }

        #pragma nounroll
        for (int half = 0; half < 2; ++half) {
            es::simd<uint32_t, 128> qs0 = load_stream_cached<uint32_t, 128>(t0 + kIq3xxsOffQsDw + half * 128u);
            es::simd<uint32_t, 64>  sv0 = load_stream_cached<uint32_t, 64>(t0 + kIq3xxsOffSvDw + half * 64u);
            es::simd<uint32_t, 128> qs1{};
            es::simd<uint32_t, 64>  sv1{};
            if constexpr (Paired) {
                qs1 = load_stream_cached<uint32_t, 128>(t1 + kIq3xxsOffQsDw + half * 128u);
                sv1 = load_stream_cached<uint32_t, 64>(t1 + kIq3xxsOffSvDw + half * 64u);
            }

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int ib = half * 4 + j;
                es::simd<hf, 128> a0, a1;
                load_a(b * 8 + ib, a0, a1);

                auto run_one = [&](es::simd<uint32_t, 128>& qs, es::simd<uint32_t, 64>& sv,
                                   const es::simd<float, 16>& dv, es::simd<float, 128>& acc) SYCL_ESIMD_FUNCTION {
                    const es::simd<uint32_t, 16> sv_ib = sv.template select<16, 1>(j * 16);
                    const es::simd<float, 16> db = dv * (0.5f + es::simd<float, 16>(sv_ib >> 28u));
                    es::simd<hf, 256> bw;
                    unpack_iq3xxs_vnni_16(qs.template select<16, 1>(j * 32 + 0),  sv_ib, 0, bw);
                    es::simd<float, 128> sub_acc = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a0);
                    unpack_iq3xxs_vnni_16(qs.template select<16, 1>(j * 32 + 16), sv_ib, 1, bw);
                    sub_acc = xmx::dpas<8, 8, float>(sub_acc, bw, a1);
                    scale_acc_8(acc, sub_acc, db);
                };
                run_one(qs0, sv0, dv0, acc0);
                if constexpr (Paired) {
                    run_one(qs1, sv1, dv1, acc1);
                }
            }
        }
    }
}

inline constexpr int kInlineMaxTiles = 12;

struct InlineGuMeta12 {
    uint32_t exp_cnt[kInlineMaxTiles];
    uint32_t tok_slot[kInlineMaxTiles * 8];
};

struct InlineDnMeta12 {
    uint32_t exp_cnt[kInlineMaxTiles];
    uint16_t slot[kInlineMaxTiles * 8];
    float wt[kInlineMaxTiles * 8];
};

template <uint32_t WType, bool ACT_OUT_FP32>
struct EsimdDsv41GateUpDpasKernel {
    static_assert(is_dsv41_dpas_type(WType));
    static constexpr int WG_N = 8;
    static constexpr int LUT_DW = lut_dw_for<WType>();
    static constexpr size_t TILE_DW = tile_dw<WType>();
    static constexpr uint32_t SLM_GRID_BYTES = static_cast<uint32_t>(LUT_DW) * 4u;

    const uint32_t* W_gate;
    const uint32_t* W_up;
    const hf* d_x_hf;
    const uint32_t* grid_lut;
    const int32_t* d_u_exp;     // nullable: when null, read inl (zero H2D memcpy / wait)
    const int32_t* d_u_cnt;
    const int32_t* d_u_tok;
    const int32_t* d_u_slot;
    InlineGuMeta12 inl;
    hf* act_hf;
    float* fallback_act_f32;
    size_t exp_dw_gu;
    int FF, K;
    float clamp_exp;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM_GRID_BYTES>();
        const size_t u_blk = it.get_group(0);
        const int loc_flat = static_cast<int>(it.get_local_id(1));

        iq3_moe_dpas::load_lut_slm<LUT_DW, WG_N>(grid_lut, loc_flat);
        es::barrier();

        const int wg_n = static_cast<int>(it.get_group(1)) * WG_N + loc_flat;
        const int n0 = wg_n * 16;
        if (n0 >= FF) return;

        int le = 0, cnt = 0;
        es::simd<int32_t, 8> toks = 0;
        es::simd<int32_t, 8> slots = 0;
        if (d_u_exp) {
            le = d_u_exp[u_blk];
            cnt = d_u_cnt[u_blk];
            toks = es::block_load<int32_t, 8>(d_u_tok + u_blk * 8u);
            slots = es::block_load<int32_t, 8>(d_u_slot + u_blk * 8u);
        } else {
            #pragma unroll
            for (int k = 0; k < kInlineMaxTiles; ++k) {
                if (static_cast<int>(u_blk) == k) {
                    const uint32_t ec = inl.exp_cnt[k];
                    le = static_cast<int>(ec & 0xFFFFu);
                    cnt = static_cast<int>(ec >> 16u);
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        const uint32_t ts = inl.tok_slot[k * 8 + c];
                        toks[c] = static_cast<int32_t>(ts & 0xFFFFu);
                        slots[c] = static_cast<int32_t>(ts >> 16u);
                    }
                }
            }
        }

        const int nb = K / 256;
        const size_t tile_off = static_cast<size_t>(le) * exp_dw_gu + static_cast<size_t>(wg_n) * nb * TILE_DW;
        const uint32_t* wg_tile_base = W_gate + tile_off;
        const uint32_t* wu_tile_base = W_up   + tile_off;

        es::simd<float, 128> acc_g = 0.0f;
        es::simd<float, 128> acc_u = 0.0f;

        #pragma nounroll
        for (int b = 0; b < nb; ++b) {
            const uint32_t* tg = wg_tile_base + static_cast<size_t>(b) * TILE_DW;
            const uint32_t* tu = wu_tile_base + static_cast<size_t>(b) * TILE_DW;
            auto load_a = [&](int blk32, es::simd<hf, 128>& a0, es::simd<hf, 128>& a1) SYCL_ESIMD_FUNCTION {
                load_act_rows_32<hf, true>(d_x_hf, K, blk32 * 32, cnt, toks, a0, a1);
            };
            if constexpr (iq12_moe_dpas::is_iq12_dpas_type(WType)) {
                eval_iq12_tile_pair<WType>(tg, tu, b, load_a, acc_g, acc_u);
            } else {
                eval_iq3_tile<WType, true>(tg, tu, b, load_a, acc_g, acc_u);
            }
        }

        const es::simd<float, 16> lim_hi(clamp_exp);
        const es::simd<float, 16> lim_lo(-clamp_exp);
        for (int c = 0; c < cnt; ++c) {
            const int slot = slots[c];
            const es::simd<float, 16> sg = acc_g.template select<16, 1>(c * 16);
            const es::simd<float, 16> su = acc_u.template select<16, 1>(c * 16);
            const es::simd<float, 16> g  = es::min(sg, lim_hi);
            const es::simd<float, 16> u  = es::min(es::max(su, lim_lo), lim_hi);
            const es::simd<float, 16> sw = (g / (1.0f + es::exp(-g))) * u;
            if constexpr (ACT_OUT_FP32) {
                es::block_store<float, 16>(fallback_act_f32 + static_cast<size_t>(slot) * FF + n0, sw);
            } else {
                es::block_store<hf, 16>(act_hf + static_cast<size_t>(slot) * FF + n0,
                                        es::simd<hf, 16>(es::min(es::max(sw, -65504.0f), 65504.0f)));
            }
        }
    }
};

template <uint32_t WType>
struct EsimdDsv41DownScaleDpasKernel {
    static_assert(is_dsv41_dpas_type(WType));
    static constexpr int WG_N = 8;
    static constexpr int LUT_DW = lut_dw_for<WType>();
    static constexpr size_t TILE_DW = tile_dw<WType>();
    static constexpr uint32_t SLM_GRID_BYTES = static_cast<uint32_t>(LUT_DW) * 4u;

    const uint32_t* W_down;
    const hf* act_hf;
    const uint32_t* grid_lut;
    const int32_t* d_u_exp;     // nullable: when null, read inl (zero H2D memcpy / wait)
    const int32_t* d_u_cnt;
    const int32_t* d_u_slot;
    const float* d_u_wt;
    InlineDnMeta12 inl;
    float* out;
    size_t exp_dw;
    int E, FF;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM_GRID_BYTES>();
        const size_t u_blk = it.get_group(0);
        const int loc_flat = static_cast<int>(it.get_local_id(1));

        iq3_moe_dpas::load_lut_slm<LUT_DW, WG_N>(grid_lut, loc_flat);
        es::barrier();

        const int wg_n = static_cast<int>(it.get_group(1)) * WG_N + loc_flat;
        const int n0 = wg_n * 16;
        if (n0 >= E) return;

        int le = 0, cnt = 0;
        es::simd<int32_t, 8> slots = 0;
        es::simd<float, 8> wts = 0.0f;
        if (d_u_exp) {
            le = d_u_exp[u_blk];
            cnt = d_u_cnt[u_blk];
            slots = es::block_load<int32_t, 8>(d_u_slot + u_blk * 8u);
            wts = es::block_load<float, 8>(d_u_wt + u_blk * 8u);
        } else {
            #pragma unroll
            for (int k = 0; k < kInlineMaxTiles; ++k) {
                if (static_cast<int>(u_blk) == k) {
                    const uint32_t ec = inl.exp_cnt[k];
                    le = static_cast<int>(ec & 0xFFFFu);
                    cnt = static_cast<int>(ec >> 16u);
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        slots[c] = static_cast<int32_t>(inl.slot[k * 8 + c]);
                        wts[c] = inl.wt[k * 8 + c];
                    }
                }
            }
        }

        const int nb = FF / 256;
        const uint32_t* w_exp = W_down + static_cast<size_t>(le) * exp_dw;

        es::simd<float, 128> acc = 0.0f;

        #pragma nounroll
        for (int b = 0; b < nb; ++b) {
            const uint32_t* tile = w_exp + (static_cast<size_t>(wg_n) * nb + b) * TILE_DW;
            auto load_a = [&](int blk32, es::simd<hf, 128>& a0, es::simd<hf, 128>& a1) SYCL_ESIMD_FUNCTION {
                load_act_rows_32<hf, true>(act_hf, FF, blk32 * 32, cnt, slots, a0, a1);
            };
            if constexpr (iq12_moe_dpas::is_iq12_dpas_type(WType)) {
                iq12_moe_dpas::eval_iq12_tile<WType>(tile, b, load_a, acc);
            } else {
                es::simd<float, 128> unused_acc;
                eval_iq3_tile<WType, false>(tile, nullptr, b, load_a, acc, unused_acc);
            }
        }

        for (int c = 0; c < cnt; ++c) {
            const int slot = slots[c];
            const float wt = wts[c];
            es::block_store<float, 16>(
                out + static_cast<size_t>(slot) * E + n0,
                acc.template select<16, 1>(c * 16) * wt);
        }
    }
};

template <typename Fn>
inline void dispatch_dsv41_type(uint32_t wtype, Fn&& fn) {
    if (wtype == GGML_IQ2_S)        fn.template operator()<GGML_IQ2_S>();
    else if (wtype == GGML_IQ2_XS)  fn.template operator()<GGML_IQ2_XS>();
    else if (wtype == GGML_IQ2_XXS) fn.template operator()<GGML_IQ2_XXS>();
    else if (wtype == GGML_IQ1_S)   fn.template operator()<GGML_IQ1_S>();
    else if (wtype == GGML_IQ1_M)   fn.template operator()<GGML_IQ1_M>();
    else if (wtype == GGML_IQ3_S)   fn.template operator()<GGML_IQ3_S>();
    else                            fn.template operator()<GGML_IQ3_XXS>();
}

} // namespace detail

inline bool repack_dsv41_moe_to_xmx_gpu_inplace(sycl::queue& q, uint32_t type, uint8_t* weights,
                                                int n_experts, int N, int K) {
    return detail::convert_dsv41_gpu_inplace<false>(q, type, weights, n_experts, N, K);
}

inline bool unrepack_dsv41_moe_from_xmx_gpu_inplace(sycl::queue& q, uint32_t type, uint8_t* weights,
                                                    int n_experts, int N, int K) {
    return detail::convert_dsv41_gpu_inplace<true>(q, type, weights, n_experts, N, K);
}

struct Dsv41MoeDpasWorkspace {
    sycl::half* d_x_hf = nullptr;        // [max_m * E]
    sycl::half* d_act_hf = nullptr;      // [max_hits * FF]
    uint8_t*    d_meta = nullptr;        // packed device tile metadata + slot weights
    uint32_t*   d_luts = nullptr;        // device copy of iq2s_hf, iq2xs_hf, iq2xxs_hf, iq1m_hf, iq3s_hf, iq3xxs_hf
    const uint32_t *d_iq2s_hf = nullptr, *d_iq2xs_hf = nullptr, *d_iq2xxs_hf = nullptr,
                   *d_iq1m_hf = nullptr, *d_iq3s_hf = nullptr, *d_iq3xxs_hf = nullptr;
    int max_m = 0, max_hits = 0, alloc_e = 0, alloc_ff = 0;
    mutable uint64_t meta_upload_gen = 0;

    template <uint32_t WType>
    const uint32_t* lut_for() const noexcept {
        if constexpr (WType == GGML_IQ2_S)        return d_iq2s_hf;
        else if constexpr (WType == GGML_IQ2_XS)  return d_iq2xs_hf;
        else if constexpr (WType == GGML_IQ2_XXS) return d_iq2xxs_hf;
        else if constexpr (WType == GGML_IQ1_S || WType == GGML_IQ1_M) return d_iq1m_hf;
        else if constexpr (WType == GGML_IQ3_S)   return d_iq3s_hf;
        else {
            static_assert(WType == GGML_IQ3_XXS);
            return d_iq3xxs_hf;
        }
    }

    size_t allocate(DeviceContext* d, int max_m_in, int max_hits_in, int E = 5120, int FF = 2304) {
        using namespace detail;
        if (max_m_in < 1 || max_hits_in < 1 || E <= 0 || (E % 256) != 0 || FF <= 0 || (FF % 256) != 0) {
            throw std::invalid_argument("Dsv41MoeDpasWorkspace::allocate: invalid dimensions");
        }
        const size_t x_elems    = checked_mul(static_cast<size_t>(max_m_in), static_cast<size_t>(E), "DSV41 ws overflow");
        const size_t act_elems  = checked_mul(static_cast<size_t>(max_hits_in), static_cast<size_t>(FF), "DSV41 ws overflow");
        const size_t x_bytes    = round_up_256(checked_mul(x_elems, sizeof(hf), "DSV41 ws overflow"));
        const size_t act_bytes  = round_up_256(checked_mul(act_elems, sizeof(hf), "DSV41 ws overflow"));
        const size_t meta_bytes = compute_meta_offsets(max_hits_in).total;
        const size_t lut_bytes  = round_up_256(kTotalLutDw * sizeof(uint32_t));
        if (x_bytes > std::numeric_limits<size_t>::max() - act_bytes) throw std::invalid_argument("DSV41 ws overflow");
        size_t total = x_bytes + act_bytes;
        if (total > std::numeric_limits<size_t>::max() - meta_bytes) throw std::invalid_argument("DSV41 ws overflow");
        total += meta_bytes;
        if (total > std::numeric_limits<size_t>::max() - lut_bytes) throw std::invalid_argument("DSV41 ws overflow");
        total += lut_bytes;

        if (!d) return total;

        d_x_hf   = d->alloc_dev<hf>(x_elems);
        d_act_hf = d->alloc_dev<hf>(act_elems);
        d_meta   = d->alloc_dev<uint8_t>(meta_bytes);
        d_luts   = d->alloc_dev<uint32_t>(kTotalLutDw);
        max_m    = max_m_in;
        max_hits = max_hits_in;
        alloc_e  = E;
        alloc_ff = FF;
        meta_upload_gen = 0;

        uint32_t* dst = d_luts;
        auto bind_lut = [&](const auto& arr) -> const uint32_t* {
            const uint32_t* p = dst;
            dst += arr.size();
            return p;
        };
        d_iq2s_hf   = bind_lut(iq12_moe_dpas::iq2s_hf);
        d_iq2xs_hf  = bind_lut(iq12_moe_dpas::iq2xs_hf);
        d_iq2xxs_hf = bind_lut(iq12_moe_dpas::iq2xxs_hf);
        d_iq1m_hf   = bind_lut(iq12_moe_dpas::iq1m_hf);
        d_iq3s_hf   = bind_lut(iq3_moe_dpas::iq3s_hf);
        d_iq3xxs_hf = bind_lut(iq3_moe_dpas::iq3xxs_hf);

        PageAlignedBuffer<uint32_t> lut_stage;
        lut_stage.resize(kTotalLutDw);
        uint32_t* hp = lut_stage.data();
        auto copy_lut = [&](const auto& arr) {
            std::memcpy(hp, arr.data(), arr.size() * sizeof(uint32_t));
            hp += arr.size();
        };
        copy_lut(iq12_moe_dpas::iq2s_hf);
        copy_lut(iq12_moe_dpas::iq2xs_hf);
        copy_lut(iq12_moe_dpas::iq2xxs_hf);
        copy_lut(iq12_moe_dpas::iq1m_hf);
        copy_lut(iq3_moe_dpas::iq3s_hf);
        copy_lut(iq3_moe_dpas::iq3xxs_hf);
        d->q.memcpy(d_luts, lut_stage.data(), kTotalLutDw * sizeof(uint32_t));
        d->q.wait_and_throw();
        return total;
    }
};

struct Dsv41MoEDpasPreparedPlan {
    int n_hits = 0;
    int M = 0;
    int min_tok = 0;
    int max_tok = -1;
    int n_tiles = 0;
    bool use_inline = false;
    bool meta_uploaded = false;
    size_t meta_bytes = 0;
    const uint8_t* ws_meta = nullptr;
    uint64_t upload_gen = 0;
    detail::InlineGuMeta12 gu_inl{};
    detail::InlineDnMeta12 dn_inl{};
};

inline Dsv41MoEDpasPreparedPlan prepare_dsv41_routed_moe_dpas_meta(
    sycl::queue& q,
    const dsv41_ep::EpRankHit* hits, int n_hits, int M,
    int n_local_experts,
    const Dsv41MoeDpasWorkspace& ws,
    PageAlignedBuffer<uint8_t>& host_stage
) {
    using namespace detail;
    using iq3_moe_dpas::aligned16;

    if (!q.is_in_order() || !hits || n_hits < 1 || M < 1 || n_local_experts <= 0 ||
        ws.max_m < M || ws.max_hits < n_hits || !aligned16(ws.d_meta)) {
        throw std::invalid_argument("prepare_dsv41_routed_moe_dpas_meta: invalid argument or alignment");
    }

    // Group hits by local_expert into tiles of 1..8 hits without heap allocations on normal shapes.
    std::array<int, 512> stack_head{};
    std::array<int, 512> stack_cnt{};
    std::array<int, 2048> stack_next{};
    std::vector<int> heap_head, heap_cnt, heap_next;
    int* head = nullptr;
    int* exp_cnt = nullptr;
    int* next = nullptr;
    if (n_local_experts <= 512) {
        stack_head.fill(-1);
        head = stack_head.data();
        exp_cnt = stack_cnt.data();
    } else {
        heap_head.assign(static_cast<size_t>(n_local_experts), -1);
        heap_cnt.assign(static_cast<size_t>(n_local_experts), 0);
        head = heap_head.data();
        exp_cnt = heap_cnt.data();
    }
    if (n_hits <= 2048) {
        next = stack_next.data();
    } else {
        heap_next.resize(static_cast<size_t>(n_hits));
        next = heap_next.data();
    }

    int min_tok = M;
    int max_tok = -1;
    for (int j = n_hits - 1; j >= 0; --j) {
        const auto& h = hits[j];
        if (h.token_idx < 0 || h.token_idx >= M ||
            h.local_expert < 0 || h.local_expert >= n_local_experts ||
            !std::isfinite(h.weight)) {
            throw std::invalid_argument("launch_dsv41_routed_moe_dpas: invalid EpRankHit");
        }
        if (h.token_idx < min_tok) min_tok = h.token_idx;
        if (h.token_idx > max_tok) max_tok = h.token_idx;
        next[j] = head[h.local_expert];
        head[h.local_expert] = j;
        ++exp_cnt[h.local_expert];
    }

    int n_tiles = 0;
    for (int le = 0; le < n_local_experts; ++le) {
        n_tiles += (exp_cnt[le] + 7) / 8;
    }

    Dsv41MoEDpasPreparedPlan plan{};
    plan.n_hits = n_hits;
    plan.M = M;
    plan.min_tok = min_tok;
    plan.max_tok = max_tok;
    plan.n_tiles = n_tiles;
    plan.use_inline = (n_tiles <= kInlineMaxTiles) && (n_hits <= kInlineMaxTiles * 8);

    if (plan.use_inline) {
        int u = 0;
        for (int le = 0; le < n_local_experts; ++le) {
            int j = head[le];
            while (j != -1) {
                int c = 0;
                while (j != -1 && c < 8) {
                    const uint32_t tok = static_cast<uint32_t>(hits[j].token_idx);
                    const uint32_t slot = static_cast<uint32_t>(j);
                    plan.gu_inl.tok_slot[u * 8 + c] = (tok & 0xFFFFu) | (slot << 16u);
                    plan.dn_inl.slot[u * 8 + c] = static_cast<uint16_t>(slot);
                    plan.dn_inl.wt[u * 8 + c] = hits[j].weight;
                    j = next[j];
                    ++c;
                }
                const uint32_t ec = (static_cast<uint32_t>(le) & 0xFFFFu) | (static_cast<uint32_t>(c) << 16u);
                plan.gu_inl.exp_cnt[u] = ec;
                plan.dn_inl.exp_cnt[u] = ec;
                ++u;
            }
        }
    } else {
        const MetaOffsets mo = compute_meta_offsets(n_tiles);
        if (host_stage.count < mo.total || !host_stage.data()) {
            host_stage.resize(mo.total);
        }

        auto* h_exp  = reinterpret_cast<int32_t*>(host_stage.data() + mo.exp);
        auto* h_cnt  = reinterpret_cast<int32_t*>(host_stage.data() + mo.cnt);
        auto* h_tok  = reinterpret_cast<int32_t*>(host_stage.data() + mo.tok);
        auto* h_slot = reinterpret_cast<int32_t*>(host_stage.data() + mo.slot);
        auto* h_wt   = reinterpret_cast<float*>(host_stage.data() + mo.wt);

        int u = 0;
        for (int le = 0; le < n_local_experts; ++le) {
            int j = head[le];
            while (j != -1) {
                h_exp[u] = le;
                int c = 0;
                while (j != -1 && c < 8) {
                    h_tok[u * 8 + c]  = hits[j].token_idx;
                    h_slot[u * 8 + c] = j;
                    h_wt[u * 8 + c]   = hits[j].weight;
                    j = next[j];
                    ++c;
                }
                h_cnt[u] = c;
                for (int p = c; p < 8; ++p) {
                    h_tok[u * 8 + p]  = 0;
                    h_slot[u * 8 + p] = 0;
                    h_wt[u * 8 + p]   = 0.0f;
                }
                ++u;
            }
        }

        const uint64_t next_gen = ++ws.meta_upload_gen;
        q.memcpy(ws.d_meta, host_stage.data(), mo.total);
        q.wait_and_throw();
        plan.meta_uploaded = true;
        plan.meta_bytes = mo.total;
        plan.ws_meta = ws.d_meta;
        plan.upload_gen = next_gen;
    }
    return plan;
}

inline bool launch_dsv41_routed_moe_dpas_prepared(
    sycl::queue& q,
    uint32_t gu_type, const uint8_t* w_gate, const uint8_t* w_up,
    uint32_t dn_type, const uint8_t* w_down,
    const float* x, float* out, float* fallback_act_f32,
    const Dsv41MoEDpasPreparedPlan& plan,
    int n_local_experts, int FF, int E, float clamp_exp,
    const Dsv41MoeDpasWorkspace& ws
) {
    using namespace detail;
    using iq3_moe_dpas::aligned16;

    const int n_hits = plan.n_hits;
    const int M = plan.M;
    const int min_tok = plan.min_tok;
    const int max_tok = plan.max_tok;
    const int n_tiles = plan.n_tiles;

    if (!q.is_in_order() || !is_dsv41_dpas_type(gu_type) ||
        n_hits < 1 || M < 1 || min_tok < 0 || max_tok < min_tok || max_tok >= M ||
        n_tiles < 1 || n_local_experts <= 0 ||
        FF <= 0 || (FF % 256) != 0 || E <= 0 || (E % 256) != 0 ||
        !(clamp_exp > 0.0f) || !std::isfinite(clamp_exp) ||
        ws.max_m < M || ws.max_hits < n_hits || ws.alloc_e != E || ws.alloc_ff != FF ||
        !aligned16(w_gate) || !aligned16(w_up) || !aligned16(x) ||
        !aligned16(ws.d_x_hf) || !aligned16(ws.d_act_hf) ||
        !aligned16(ws.d_meta) || !aligned16(ws.d_luts)) {
        throw std::invalid_argument("launch_dsv41_routed_moe_dpas: invalid argument or alignment");
    }

    const bool run_down = is_dsv41_dpas_type(dn_type);
    size_t dn_exp_bytes = 0;
    if (run_down) {
        if (!aligned16(w_down) || !aligned16(out)) {
            throw std::invalid_argument("launch_dsv41_routed_moe_dpas: invalid w_down or out");
        }
    } else {
        if (!aligned16(fallback_act_f32)) {
            throw std::invalid_argument("launch_dsv41_routed_moe_dpas: invalid fallback_act_f32");
        }
    }

    const size_t x_elems = checked_mul(static_cast<size_t>(M), static_cast<size_t>(E), "DSV41 extent overflow");
    const size_t act_elems = checked_mul(static_cast<size_t>(n_hits), static_cast<size_t>(FF), "DSV41 extent overflow");
    const size_t out_elems = checked_mul(static_cast<size_t>(n_hits), static_cast<size_t>(E), "DSV41 extent overflow");
    const size_t gu_exp_bytes = checked_mul(
        checked_mul(static_cast<size_t>(E / 256), block_bytes(gu_type), "DSV41 bank overflow"),
        static_cast<size_t>(FF), "DSV41 bank overflow");
    const size_t gu_bank_bytes = checked_mul(static_cast<size_t>(n_local_experts), gu_exp_bytes, "DSV41 bank overflow");

    if (run_down) {
        dn_exp_bytes = checked_mul(
            checked_mul(static_cast<size_t>(FF / 256), block_bytes(dn_type), "DSV41 bank overflow"),
            static_cast<size_t>(E), "DSV41 bank overflow");
        const size_t dn_bank_bytes = checked_mul(static_cast<size_t>(n_local_experts), dn_exp_bytes, "DSV41 bank overflow");
        require_disjoint(out, out_elems, x, x_elems);
        require_disjoint(out, out_elems, w_gate, gu_bank_bytes);
        require_disjoint(out, out_elems, w_up, gu_bank_bytes);
        require_disjoint(out, out_elems, w_down, dn_bank_bytes);
        require_disjoint(out, out_elems, ws.d_x_hf, x_elems);
        require_disjoint(out, out_elems, ws.d_act_hf, act_elems);
    } else {
        require_disjoint(fallback_act_f32, act_elems, x, x_elems);
        require_disjoint(fallback_act_f32, act_elems, w_gate, gu_bank_bytes);
        require_disjoint(fallback_act_f32, act_elems, w_up, gu_bank_bytes);
        require_disjoint(fallback_act_f32, act_elems, ws.d_x_hf, x_elems);
        require_disjoint(fallback_act_f32, act_elems, ws.d_act_hf, act_elems);
    }

    const int32_t* d_u_exp  = nullptr;
    const int32_t* d_u_cnt  = nullptr;
    const int32_t* d_u_tok  = nullptr;
    const int32_t* d_u_slot = nullptr;
    const float*   d_u_wt   = nullptr;
    if (!plan.use_inline) {
        if (!plan.meta_uploaded || plan.ws_meta != ws.d_meta || plan.upload_gen == 0 ||
            plan.upload_gen != ws.meta_upload_gen) {
            throw std::invalid_argument("launch_dsv41_routed_moe_dpas_prepared: metadata not uploaded or stale");
        }
        const MetaOffsets mo = compute_meta_offsets(n_tiles);
        d_u_exp  = reinterpret_cast<const int32_t*>(ws.d_meta + mo.exp);
        d_u_cnt  = reinterpret_cast<const int32_t*>(ws.d_meta + mo.cnt);
        d_u_tok  = reinterpret_cast<const int32_t*>(ws.d_meta + mo.tok);
        d_u_slot = reinterpret_cast<const int32_t*>(ws.d_meta + mo.slot);
        d_u_wt   = reinterpret_cast<const float*>(ws.d_meta + mo.wt);
    }

    // 1. Pack only the active token span [min_tok .. max_tok] FP32 inputs -> clamped FP16 in ws.d_x_hf.
    // Preserves dsv41_ep Ep6ActivationSpan bounds on remote peer callbacks.
    {
        const size_t span_off = static_cast<size_t>(min_tok) * static_cast<size_t>(E);
        const size_t span_elems = static_cast<size_t>(max_tok - min_tok + 1) * static_cast<size_t>(E);
        const size_t n_vec = span_elems / 4u;
        constexpr size_t wg = 256u;
        const size_t groups = (n_vec + wg - 1u) / wg;
        auto ev_pack = q.parallel_for(
            sycl::nd_range<1>(groups * wg, wg),
            Dsv41PackXHalfKernel{x + span_off, ws.d_x_hf + span_off, span_elems});
        ::b70::prof_emit(ev_pack);
    }

    // 2. Gate + Up + Clamped SwiGLU -> ws.d_act_hf (or fallback_act_f32 when dn_type falls back).
    {
        const size_t exp_dw_gu = gu_exp_bytes / sizeof(uint32_t);
        auto launch_gu = [&]<uint32_t WT, bool ACT_OUT_FP32>() {
            using Kernel = EsimdDsv41GateUpDpasKernel<WT, ACT_OUT_FP32>;
            const uint32_t* lut = ws.lut_for<WT>();
            if (!aligned16(lut)) throw std::invalid_argument("launch_dsv41_routed_moe_dpas: null gate/up LUT");
            const size_t groups = (static_cast<size_t>(FF / 16) + Kernel::WG_N - 1u) / Kernel::WG_N;
            auto ev_gu = q.parallel_for(
                sycl::nd_range<2>({static_cast<size_t>(n_tiles), groups * Kernel::WG_N}, {1, Kernel::WG_N}),
                Kernel{reinterpret_cast<const uint32_t*>(w_gate), reinterpret_cast<const uint32_t*>(w_up),
                       ws.d_x_hf, lut, d_u_exp, d_u_cnt, d_u_tok, d_u_slot, plan.gu_inl,
                       ws.d_act_hf, fallback_act_f32, exp_dw_gu, FF, E, clamp_exp});
            ::b70::prof_emit(ev_gu);
        };
        dispatch_dsv41_type(gu_type, [&]<uint32_t WT>() {
            if (run_down) launch_gu.template operator()<WT, false>();
            else          launch_gu.template operator()<WT, true>();
        });
    }

    if (!run_down) {
        return false;
    }

    // 3. Down + fused slot weight scale -> FP32 out[slot * E + n0].
    {
        const size_t exp_dw_dn = dn_exp_bytes / sizeof(uint32_t);
        dispatch_dsv41_type(dn_type, [&]<uint32_t WT>() {
            using Kernel = EsimdDsv41DownScaleDpasKernel<WT>;
            const uint32_t* lut = ws.lut_for<WT>();
            if (!aligned16(lut)) throw std::invalid_argument("launch_dsv41_routed_moe_dpas: null down LUT");
            const size_t groups = (static_cast<size_t>(E / 16) + Kernel::WG_N - 1u) / Kernel::WG_N;
            auto ev_dn = q.parallel_for(
                sycl::nd_range<2>({static_cast<size_t>(n_tiles), groups * Kernel::WG_N}, {1, Kernel::WG_N}),
                Kernel{reinterpret_cast<const uint32_t*>(w_down), ws.d_act_hf, lut,
                       d_u_exp, d_u_cnt, d_u_slot, d_u_wt, plan.dn_inl, out, exp_dw_dn, E, FF});
            ::b70::prof_emit(ev_dn);
        });
    }

    return true;
}

inline bool launch_dsv41_routed_moe_dpas(
    sycl::queue& q,
    uint32_t gu_type, const uint8_t* w_gate, const uint8_t* w_up,
    uint32_t dn_type, const uint8_t* w_down,
    const float* x, float* out, float* fallback_act_f32,
    const dsv41_ep::EpRankHit* hits, int n_hits, int M,
    int n_local_experts, int FF, int E, float clamp_exp,
    const Dsv41MoeDpasWorkspace& ws,
    PageAlignedBuffer<uint8_t>& host_stage
) {
    const Dsv41MoEDpasPreparedPlan plan =
        prepare_dsv41_routed_moe_dpas_meta(q, hits, n_hits, M, n_local_experts, ws, host_stage);
    return launch_dsv41_routed_moe_dpas_prepared(
        q, gu_type, w_gate, w_up, dn_type, w_down, x, out, fallback_act_f32,
        plan, n_local_experts, FF, E, clamp_exp, ws);
}

} // namespace b70::dsv41_moe_dpas
