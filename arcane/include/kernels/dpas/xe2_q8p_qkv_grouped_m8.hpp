#pragma once
// kernels/dpas/xe2_q8p_qkv_grouped_m8.hpp — Issue #295 Single-Dispatch Grouped Q8_0_P Q/K/V Verifier (M=5..8).
// Included ONLY by src/models/qwen4_graph.hpp (1-TU isolation; does not touch xe2_q8p_dpas_m8.hpp).
//
// Preserves the exact EsimdQ8PDpasKernel<RC, 1, WG_K, false> tile body, K-pair reduction,
// scale order, and epilogue store for bit-identical 0-ULP output vs the three Wave-15R split
// Q8_0_P Q/K/V launches whenever all three shards qualify and share the same WG_K.

#include "xe2_q8p_dpas_m8.hpp"
#include "prof_hook.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace b70::q8p_qkv_grouped {

namespace es  = b70::q8p_dpas::es;
namespace esx = b70::q8p_dpas::esx;
namespace xmx = b70::q8p_dpas::xmx;
using hf = b70::q8p_dpas::hf;

struct GroupedQkvLayout {
    int g_q = 0;
    int g_qk = 0;
    int g_total = 0;
    int wg_k = 0;
    bool valid = false;
};

inline GroupedQkvLayout plan_grouped_q8p_qkv(int Nq, int Nk, int Nv, int K) noexcept {
    GroupedQkvLayout p{};
    if (Nq < 16 || Nk < 16 || Nv < 16 || K < 256 || (K % 256) != 0) return p;
    const int wk_q = b70::q8p_dpas::select_wg_k(Nq, K);
    const int wk_k = b70::q8p_dpas::select_wg_k(Nk, K);
    const int wk_v = b70::q8p_dpas::select_wg_k(Nv, K);
    if (wk_q != wk_k || wk_q != wk_v) return p;
    const int n_q = (Nq + 15) / 16;
    const int n_k = (Nk + 15) / 16;
    const int n_v = (Nv + 15) / 16;
    p.g_q = n_q;
    p.g_qk = n_q + n_k;
    p.g_total = p.g_qk + n_v;
    p.wg_k = wk_q;
    p.valid = p.g_total > 0;
    return p;
}

template <int RC, int WG_K>
struct EsimdQ8PQkvGroupedDpasKernel {
    static_assert(RC == 4 || RC == 8);
    static_assert(WG_K >= 1 && WG_K <= 24);

    const uint8_t* Wq;
    const uint32_t* Dq;
    float* Yq;
    int Nq;

    const uint8_t* Wk;
    const uint32_t* Dk;
    float* Yk;
    int Nk;

    const uint8_t* Wv;
    const uint32_t* Dv;
    float* Yv;
    int Nv;

    const float* X;
    int K, M;
    int g_q, g_qk;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        if constexpr (WG_K > 1) es::slm_init<static_cast<uint32_t>(WG_K * RC * 16 * 4)>();
        const int tid = static_cast<int>(it.get_local_id(1));
        const int grp = static_cast<int>(it.get_group(0));

        const uint8_t* W = Wv;
        const uint32_t* D32 = Dv;
        float* Y = Yv;
        int N = Nv;
        int n0_g = (grp - g_qk) * 16;
        if (grp < g_q) {
            W = Wq;
            D32 = Dq;
            Y = Yq;
            N = Nq;
            n0_g = grp * 16;
        } else if (grp < g_qk) {
            W = Wk;
            D32 = Dk;
            Y = Yk;
            N = Nk;
            n0_g = (grp - g_q) * 16;
        }

        const int nb = K / 32;
        const int n_pairs = nb >> 1;

        const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W);
        const unsigned w_surf_w = static_cast<unsigned>(K) - 1u;
        const unsigned w_surf_h = static_cast<unsigned>(N) - 1u;
        const unsigned d_surf_w = static_cast<unsigned>(nb * 2) - 1u;
        const unsigned x_surf_w = static_cast<unsigned>(static_cast<size_t>(K) * sizeof(float)) - 1u;
        const unsigned x_surf_h = static_cast<unsigned>(M) - 1u;

        es::simd<float, RC * 16> acc[1];
        acc[0] = 0.0f;

        if (n0_g < N) {
            #pragma nounroll
            for (int p = tid; p < n_pairs; p += WG_K) {
                const int b0 = p * 2;
                const int k0 = b0 * 32;
                const es::simd<hf, RC * 16> a0 = b70::q8p_dpas::load_x_tile_hf<RC>(X, x_surf_w, x_surf_h, k0 + 0);
                const es::simd<hf, RC * 16> a1 = b70::q8p_dpas::load_x_tile_hf<RC>(X, x_surf_w, x_surf_h, k0 + 16);
                const es::simd<hf, RC * 16> a2 = b70::q8p_dpas::load_x_tile_hf<RC>(X, x_surf_w, x_surf_h, k0 + 32);
                const es::simd<hf, RC * 16> a3 = b70::q8p_dpas::load_x_tile_hf<RC>(X, x_surf_w, x_surf_h, k0 + 48);

                es::simd<uint32_t, 16> dp = esx::lsc_load_2d<uint32_t, 1, 16, 1, true, false>(
                    D32, d_surf_w, w_surf_h, d_surf_w, p, n0_g);
                es::simd<uint32_t, 128> w_tr0 = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                    W32, w_surf_w, w_surf_h, w_surf_w, b0 * 8, n0_g);
                es::simd<uint32_t, 128> w_tr1 = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                    W32, w_surf_w, w_surf_h, w_surf_w, (b0 + 1) * 8, n0_g);

                es::simd<uint16_t, 16> d0_u = dp & 0xFFFFu;
                es::simd<uint16_t, 16> d1_u = dp >> 16u;
                const es::simd<float, 16> d0_f = es::simd<float, 16>(d0_u.template bit_cast_view<hf>());
                const es::simd<float, 16> d1_f = es::simd<float, 16>(d1_u.template bit_cast_view<hf>());

                es::simd<hf, 256> bw;
                b70::q8p_dpas::unpack_q8_vnni_16(w_tr0.template select<64, 1>(0), bw);
                es::simd<float, RC * 16> sub0 = xmx::dpas<8, RC, float>(es::simd<float, RC * 16>(0.0f), bw, a0);
                b70::q8p_dpas::unpack_q8_vnni_16(w_tr0.template select<64, 1>(64), bw);
                sub0 = xmx::dpas<8, RC, float>(sub0, bw, a1);
                b70::q8p_dpas::scale_acc_rc<RC>(acc[0], sub0, d0_f);

                b70::q8p_dpas::unpack_q8_vnni_16(w_tr1.template select<64, 1>(0), bw);
                es::simd<float, RC * 16> sub1 = xmx::dpas<8, RC, float>(es::simd<float, RC * 16>(0.0f), bw, a2);
                b70::q8p_dpas::unpack_q8_vnni_16(w_tr1.template select<64, 1>(64), bw);
                sub1 = xmx::dpas<8, RC, float>(sub1, bw, a3);
                b70::q8p_dpas::scale_acc_rc<RC>(acc[0], sub1, d1_f);
            }
        }

        b70::q8p_dpas::epilogue_reduce_store<RC, 1, WG_K, false>(tid, n0_g, N, M, acc, Y, nullptr, false);
    }
};

inline bool can_launch_q8p_qkv_grouped_m8(
    const sycl::queue& q,
    uint32_t q_type, const void* Wq, const float* Yq, int Nq,
    uint32_t k_type, const void* Wk, const float* Yk, int Nk,
    uint32_t v_type, const void* Wv, const float* Yv, int Nv,
    const float* X, int K, int M
) {
    if (M < 5 || M > 8) return false;
    if (!b70::q8p_dpas::can_launch_q8p_dpas_m8(q, q_type, Wq, X, Yq, Nq, K, M) ||
        !b70::q8p_dpas::can_launch_q8p_dpas_m8(q, k_type, Wk, X, Yk, Nk, K, M) ||
        !b70::q8p_dpas::can_launch_q8p_dpas_m8(q, v_type, Wv, X, Yv, Nv, K, M)) {
        return false;
    }
    const auto plan = plan_grouped_q8p_qkv(Nq, Nk, Nv, K);
    return plan.valid && (plan.wg_k == 4 || plan.wg_k == 5 || plan.wg_k == 8 ||
                          plan.wg_k == 10 || plan.wg_k == 16 || plan.wg_k == 20 || plan.wg_k == 24);
}

template <int RC, int WG_K>
inline sycl::event launch_q8p_qkv_grouped_wgk(
    sycl::queue& q,
    const uint8_t* Wq, const uint32_t* Dq, float* Yq, int Nq,
    const uint8_t* Wk, const uint32_t* Dk, float* Yk, int Nk,
    const uint8_t* Wv, const uint32_t* Dv, float* Yv, int Nv,
    const float* X, int K, int M, int g_q, int g_qk, int g_total
) {
    const sycl::nd_range<2> rng(sycl::range<2>(static_cast<size_t>(g_total), WG_K),
                                sycl::range<2>(1u, WG_K));
    return q.parallel_for(rng, EsimdQ8PQkvGroupedDpasKernel<RC, WG_K>{
        Wq, Dq, Yq, Nq, Wk, Dk, Yk, Nk, Wv, Dv, Yv, Nv, X, K, M, g_q, g_qk
    });
}

inline bool launch_q8p_qkv_grouped_m8(
    sycl::queue& q,
    uint32_t q_type, const uint8_t* Wq, float* Yq, int Nq,
    uint32_t k_type, const uint8_t* Wk, float* Yk, int Nk,
    uint32_t v_type, const uint8_t* Wv, float* Yv, int Nv,
    const float* X, int K, int M, ProfEmitFn emit = nullptr
) {
    if (!can_launch_q8p_qkv_grouped_m8(q, q_type, Wq, Yq, Nq, k_type, Wk, Yk, Nk,
                                       v_type, Wv, Yv, Nv, X, K, M)) {
        return false;
    }
    const auto plan = plan_grouped_q8p_qkv(Nq, Nk, Nv, K);
    const auto* Dq = reinterpret_cast<const uint32_t*>(Wq + static_cast<size_t>(Nq) * K);
    const auto* Dk = reinterpret_cast<const uint32_t*>(Wk + static_cast<size_t>(Nk) * K);
    const auto* Dv = reinterpret_cast<const uint32_t*>(Wv + static_cast<size_t>(Nv) * K);
    sycl::event ev;
    switch (plan.wg_k) {
        case 24: ev = launch_q8p_qkv_grouped_wgk<8, 24>(q, Wq, Dq, Yq, Nq, Wk, Dk, Yk, Nk, Wv, Dv, Yv, Nv, X, K, M, plan.g_q, plan.g_qk, plan.g_total); break;
        case 20: ev = launch_q8p_qkv_grouped_wgk<8, 20>(q, Wq, Dq, Yq, Nq, Wk, Dk, Yk, Nk, Wv, Dv, Yv, Nv, X, K, M, plan.g_q, plan.g_qk, plan.g_total); break;
        case 16: ev = launch_q8p_qkv_grouped_wgk<8, 16>(q, Wq, Dq, Yq, Nq, Wk, Dk, Yk, Nk, Wv, Dv, Yv, Nv, X, K, M, plan.g_q, plan.g_qk, plan.g_total); break;
        case 10: ev = launch_q8p_qkv_grouped_wgk<8, 10>(q, Wq, Dq, Yq, Nq, Wk, Dk, Yk, Nk, Wv, Dv, Yv, Nv, X, K, M, plan.g_q, plan.g_qk, plan.g_total); break;
        case 8:  ev = launch_q8p_qkv_grouped_wgk<8, 8>(q, Wq, Dq, Yq, Nq, Wk, Dk, Yk, Nk, Wv, Dv, Yv, Nv, X, K, M, plan.g_q, plan.g_qk, plan.g_total); break;
        case 5:  ev = launch_q8p_qkv_grouped_wgk<8, 5>(q, Wq, Dq, Yq, Nq, Wk, Dk, Yk, Nk, Wv, Dv, Yv, Nv, X, K, M, plan.g_q, plan.g_qk, plan.g_total); break;
        default: ev = launch_q8p_qkv_grouped_wgk<8, 4>(q, Wq, Dq, Yq, Nq, Wk, Dk, Yk, Nk, Wv, Dv, Yv, Nv, X, K, M, plan.g_q, plan.g_qk, plan.g_total); break;
    }
    (void)(emit ? emit(ev) : ev);
    return true;
}

} // namespace b70::q8p_qkv_grouped
