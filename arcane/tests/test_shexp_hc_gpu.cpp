// shared/test_shexp_hc_gpu.cpp — Wave-9A Track A device gate for the XeBit4 shared-expert decode kernels.
//
// gate (default): 0-ULP bit compare, E = 2048, sff = 128 / 256 / 512, M = 1..8, XeBit4 multi-GPU flag off and on:
//   shexp gate-up  launch_xebit4_shexp_gu_m_prerotated<M> (production dispatch, new tiling) vs the pre-Wave-9A
//                  dispatch launched directly (ShexpGateUpSwigluXeBit4EsimdKernel<M, 16|8, 16|8> / w8g twin);
//   shexp down     ShexpDownGateAddXeBit4EsimdKernel<M, SFF> (hoisted weight loads) vs a verbatim copy of the
//                  pre-Wave-9A kernel (LegacyShexpDownGateAddKernel below);
//   both           row m of every M = 2..8 launch == the M = 1 launch on row m alone (VerifyScope row invariance).
//   hc up + FWHT   launch_xebit4_hc_up_pre_mean_fwht_q8p M = 1..8 (verify mode) row invariance vs M = 1.
// Inputs carry NaN / +-Inf / subnormals / +-0 / negatives (X rows and scales).
// bench: cold-DRAM (weights rotated over a 256 MiB pool) us/launch and GB/s, old vs new, M = 1, 3, 8.
//
// Build:  icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31 -O2 -std=c++20 -Wall -Wextra -fp-model=precise \
//           -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Wno-overriding-option \
//           shared/test_shexp_hc_gpu.cpp -o test_shexp_hc_gpu
// Run:    ZE_AFFINITY_MASK=<card> ./test_shexp_hc_gpu [gate|bench]
#include "device.hpp"
#include "dispatch_m.hpp"
#include "gguf.hpp"
#include "kernel_plan_config.hpp"
#include "xe2_xebit4.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace b70 {
// Verbatim pre-Wave-9A ShexpDownGateAddXeBit4EsimdKernel (renamed): the 0-ULP reference.
template <int M_CONST, int SFF_CONST>
struct LegacyShexpDownGateAddKernel {
    static constexpr int NT = 16;
    static constexpr int KS = SFF_CONST / 64;   // 8 (512), 4 (256), 2 (128)
    static constexpr int TPW = 8 / KS;          // 1 (512), 2 (256), 4 (128)
    static constexpr int WG = TPW * KS;         // 8 always
    static constexpr int N_BLKS = SFF_CONST / 128; // 4, 2, 1

    const uint32_t* q_pack; // [SFF_CONST/8, E]
    const uint16_t* u_pack; // [SFF_CONST/64, E]
    const float* d_row;     // [E]
    const float* act_in;    // [M_CONST, SFF_CONST]
    const int8_t* signs;    // [K_global]
    const float* x_cur;     // [M_CONST, 2048]
    const float* w_gate;    // [2048] (nullable; if null -> gate = 1.0)
    float* dst;             // [M_CONST, E] (added in-place!)
    int E, k_sign_off;

    // Wave-8C: M_CONST = 7..8 is reached from verify mode only; wide GRF there
    // (WG = 8 threads). SLM at M_CONST = 8, SFF = 512: 0.5 + 16 + 4 KiB.
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<::b70::verify_wide_grf(M_CONST, 6)>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<16>};
        // Non-overlapping SLM regions eliminate the mid-kernel reuse barrier (only 2 barriers total!):
        //   [0 .. SLM_DOT_BYTES):                       M_CONST * 16 floats (exact 16 logical gate dot partials!)
        //   [SLM_DOT_BYTES .. SLM_RED_OFF):             M_CONST * SFF_CONST floats (rotated act)
        //   [SLM_RED_OFF .. SLM_RED_OFF+SLM_RED_BYTES): TPW * KS * M_CONST * NT floats (KS reduce)
        constexpr uint32_t SLM_DOT_BYTES = static_cast<uint32_t>(M_CONST * 16 * sizeof(float));
        constexpr uint32_t SLM_ACT_BYTES = static_cast<uint32_t>(M_CONST * SFF_CONST * sizeof(float));
        constexpr uint32_t SLM_RED_OFF   = SLM_DOT_BYTES + SLM_ACT_BYTES;
        constexpr uint32_t SLM_RED_BYTES = static_cast<uint32_t>(TPW * KS * M_CONST * NT * sizeof(float));
        es::slm_init(SLM_RED_OFF + SLM_RED_BYTES);

        const int lid = static_cast<int>(it.get_local_id(0)); // 0..7
        const int lt  = lid / KS; // 0..TPW-1
        const int ks  = lid % KS; // 0..KS-1
        const int n0  = (static_cast<int>(it.get_group(0)) * TPW + lt) * NT;
        if (n0 >= E) return;

        // 1a. Compute exact 16 logical gate dot partials (8 threads x 2 chunks of 128 floats = 2048!)
        if (w_gate != nullptr) {
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                const int p_idx = lid * 2 + c;
                const int e_off = p_idx * 128;
                const es::simd<float, 64> w0 = es::block_load<float, 64>(w_gate + e_off +  0, al);
                const es::simd<float, 64> w1 = es::block_load<float, 64>(w_gate + e_off + 64, al);
                #pragma unroll
                for (int m = 0; m < M_CONST; ++m) {
                    const float* xm = x_cur + static_cast<size_t>(m) * static_cast<size_t>(E) + e_off;
                    es::simd<float, 64> p = es::block_load<float, 64>(xm +  0, al) * w0
                                          + es::block_load<float, 64>(xm + 64, al) * w1;
                    const float s = es::reduce<float>(p, std::plus<>{});
                    es::slm_scalar_store<float>(static_cast<uint32_t>((m * 16 + p_idx) * sizeof(float)), s);
                }
            }
        }

        // 1b. Parallel FWHT_128 across ALL N_BLKS * M_CONST blocks using all 8 threads!
        for (int idx = lid; idx < N_BLKS * M_CONST; idx += WG) {
            const int m   = idx / N_BLKS;
            const int blk = idx % N_BLKS;
            const int k0  = blk * 128;
            const es::simd<int8_t, 128> s8 = es::block_load<int8_t, 128>(signs + k_sign_off + k0);
            es::simd<float, 128> v = es::block_load<float, 128>(
                act_in + static_cast<size_t>(m) * static_cast<size_t>(SFF_CONST) + k0, al);
            detail::fwht_inplace_esimd<128>(v, s8);
            es::slm_block_store<float, 128>(
                SLM_DOT_BYTES + static_cast<uint32_t>((m * SFF_CONST + k0) * sizeof(float)), v);
        }
        es::barrier();

        // 2. XeBit4 GEMV reading rotated act directly from SLM (KS == SFF_CONST/64 -> 1 ur per thread!)
        const int ur = ks;
        const size_t E_sz = static_cast<size_t>(E);
        const es::simd<uint16_t, NT> uw = es::block_load<uint16_t, NT>(u_pack + static_cast<size_t>(ur) * E_sz + n0);
        const int r_ur = ur * 8;
        es::simd<uint32_t, NT> qw0 = es::block_load<uint32_t, NT>(q_pack + static_cast<size_t>(r_ur + 0) * E_sz + n0);
        es::simd<uint32_t, NT> qw1 = es::block_load<uint32_t, NT>(q_pack + static_cast<size_t>(r_ur + 1) * E_sz + n0);

        es::simd<float, NT> acc[M_CONST];
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) acc[m] = 0.0f;

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const es::simd<float, NT> ug =
                es::simd<float, NT>((uw >> static_cast<uint16_t>(4 * g)) & static_cast<uint16_t>(0xFu)) + 1.0f;
            const int k_g = ur * 64 + g * 16;
            es::simd<float, 16> xv[M_CONST];
            float sx[M_CONST];
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                xv[m] = es::slm_block_load<float, 16>(
                    SLM_DOT_BYTES + static_cast<uint32_t>((m * SFF_CONST + k_g) * sizeof(float)));
                sx[m] = es::reduce<float>(xv[m], std::plus<>{});
            }
            es::simd<uint32_t, NT> qw0_n = 0u, qw1_n = 0u;
            if (g < 3) {
                const int rn = r_ur + (g + 1) * 2;
                qw0_n = es::block_load<uint32_t, NT>(q_pack + static_cast<size_t>(rn + 0) * E_sz + n0);
                qw1_n = es::block_load<uint32_t, NT>(q_pack + static_cast<size_t>(rn + 1) * E_sz + n0);
            }
            es::simd<float, NT> gacc[M_CONST];
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) gacc[m] = 0.0f;
            {
                es::simd<uint32_t, NT> lo4 = qw0 & 0x0F0F0F0Fu;
                es::simd<uint32_t, NT> hi4 = (qw0 >> 4u) & 0x0F0F0F0Fu;
                auto lb = lo4.template bit_cast_view<uint8_t>();
                auto hb = hi4.template bit_cast_view<uint8_t>();
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const es::simd<float, NT> q_lo = es::simd<float, NT>(lb.template select<NT, 4>(b));
                    const es::simd<float, NT> q_hi = es::simd<float, NT>(hb.template select<NT, 4>(b));
                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) {
                        gacc[m] += q_lo * static_cast<float>(xv[m][b]);
                        gacc[m] += q_hi * static_cast<float>(xv[m][4 + b]);
                    }
                }
            }
            {
                es::simd<uint32_t, NT> lo4 = qw1 & 0x0F0F0F0Fu;
                es::simd<uint32_t, NT> hi4 = (qw1 >> 4u) & 0x0F0F0F0Fu;
                auto lb = lo4.template bit_cast_view<uint8_t>();
                auto hb = hi4.template bit_cast_view<uint8_t>();
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const es::simd<float, NT> q_lo = es::simd<float, NT>(lb.template select<NT, 4>(b));
                    const es::simd<float, NT> q_hi = es::simd<float, NT>(hb.template select<NT, 4>(b));
                    #pragma unroll
                    for (int m = 0; m < M_CONST; ++m) {
                        gacc[m] += q_lo * static_cast<float>(xv[m][8 + b]);
                        gacc[m] += q_hi * static_cast<float>(xv[m][12 + b]);
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) acc[m] += (gacc[m] - 8.0f * sx[m]) * ug;
            if (g < 3) { qw0 = qw0_n; qw1 = qw1_n; }
        }

        // Write partials to dedicated non-overlapping SLM_RED region -> only 1 reduce barrier!
        const uint32_t base_off = SLM_RED_OFF + static_cast<uint32_t>((lt * KS + ks) * M_CONST * NT * sizeof(float));
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            es::slm_block_store<float, NT>(base_off + static_cast<uint32_t>(m * NT * sizeof(float)), acc[m]);
        }
        es::barrier();
        if (ks != 0) return;

        for (int t = 1; t < KS; ++t) {
            const uint32_t t_off = SLM_RED_OFF + static_cast<uint32_t>((lt * KS + t) * M_CONST * NT * sizeof(float));
            #pragma unroll
            for (int m = 0; m < M_CONST; ++m) {
                acc[m] += es::slm_block_load<float, NT>(t_off + static_cast<uint32_t>(m * NT * sizeof(float)));
            }
        }

        const es::simd<float, NT> dr = es::block_load<float, NT>(d_row + n0);
        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            float g_val = 1.0f;
            if (w_gate != nullptr) {
                const es::simd<float, 16> dp = es::slm_block_load<float, 16>(static_cast<uint32_t>(m * 16 * sizeof(float)));
                const float tot = es::reduce<float>(dp, std::plus<>{});
                g_val = 1.0f / (1.0f + es::exp(-tot));
            }
            float* outp = dst + static_cast<size_t>(m) * E_sz + n0;
            const es::simd<float, NT> prev = es::block_load<float, NT>(outp);
            es::block_store<float, NT>(outp, prev + (acc[m] * dr) * g_val);
        }
    }
};

} // namespace b70

using namespace b70;

namespace {

constexpr int E = 2048;
constexpr int MMAX = 8;

std::mt19937 rng(20261208u);

// TEST_EDGE_MASK (bit i keeps edge value i; default all) bisects edge-value effects.
float edge_float(uint32_t i) {
    static const float v[] = {0.0f, -0.0f, 1e-40f, -3e-39f, 1.17549435e-38f, -2.5f, 1e9f, -1e-30f};
    static const unsigned mask = std::getenv("TEST_EDGE_MASK") ? std::strtoul(std::getenv("TEST_EDGE_MASK"), nullptr, 0) : 0xFFu;
    return ((mask >> (i % 8)) & 1u) ? v[i % 8] : 0.5f;
}

std::vector<float> rand_f(size_t n, float lo, float hi, bool edges) {
    std::uniform_real_distribution<float> d(lo, hi);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = d(rng);
    if (edges)
        for (size_t i = 0; i < n; i += 37) v[i] = edge_float(static_cast<uint32_t>(i / 37));
    return v;
}

// Row 5 of a [rows, K] activation carries NaN and +-Inf (the whole row's outputs become non-finite, which
// still has to match bit for bit); every row carries subnormals, +-0 and negatives.
void poison_row(std::vector<float>& v, int K, int row) {
    if (std::getenv("TEST_NO_NAN")) return;
    if (static_cast<size_t>((row + 1) * K) > v.size() || K < 120) return;
    v[static_cast<size_t>(row) * K + 3] = std::nanf("");
    v[static_cast<size_t>(row) * K + 70] = INFINITY;
    v[static_cast<size_t>(row) * K + 115] = -INFINITY;
}

std::vector<uint8_t> rand_xebit4(int N, int K) {
    std::vector<uint8_t> w(xebit4_expert_bytes(N, K), 0);
    std::uniform_int_distribution<int> b(0, 255);
    const size_t dof = xebit4_d_offset(N, K);
    for (size_t i = 0; i < dof; ++i) w[i] = static_cast<uint8_t>(b(rng));
    std::vector<float> d = rand_f(static_cast<size_t>(N), -0.02f, 0.02f, true);
    std::memcpy(w.data() + dof, d.data(), d.size() * sizeof(float));
    return w;
}

template <class T>
T* dev_up(sycl::queue& q, const std::vector<T>& h) {
    T* p = sycl::malloc_device<T>(h.size(), q);
    if (!p) throw std::runtime_error("malloc_device failed");
    q.memcpy(p, h.data(), h.size() * sizeof(T));
    q.wait_and_throw();
    return p;
}
template <class T>
std::vector<T> dev_down(sycl::queue& q, const T* p, size_t n) {
    std::vector<T> h(n);
    q.memcpy(h.data(), p, n * sizeof(T));
    q.wait_and_throw();
    return h;
}

size_t count_bit_diffs(const float* a, const float* b, size_t n) {
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) bad += (std::memcmp(a + i, b + i, 4) != 0);
    return bad;
}

// ------------------------------------------------------------------------------------------ legacy launchers
// Pre-Wave-9A launch_xebit4_shexp_gu_m_prerotated<M> dispatch, verbatim.
template <int MC>
void legacy_gu(sycl::queue& q, const uint8_t* W_gu, const float* X_rot, float* act_out, int sff, int K) {
    const int N_gu = 2 * sff;
    const uint32_t* qp = reinterpret_cast<const uint32_t*>(W_gu);
    const uint16_t* up = reinterpret_cast<const uint16_t*>(W_gu + xebit4_u_offset(N_gu, K));
    const float* dr = reinterpret_cast<const float*>(W_gu + xebit4_d_offset(N_gu, K));
    const int n_urows = K / 64;
    if constexpr (MC >= 6 && MC <= 8) {
        if (kernel_plan::xebit4_plan().w8g_shexp && !xebit4_is_multi_gpu() && (sff % 16) == 0 && n_urows >= 16 &&
            q.is_in_order()) {
            const int nw = 2 * (sff / 16);
            q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(nw) * 16, 16),
                w8g_xebit4::ShexpGUW8GKernel<MC>{qp, up, dr, X_rot, act_out, sff, K, n_urows});
            return;
        }
    }
    if (xebit4_is_multi_gpu() && sff <= 256 && (sff % 8) == 0 && n_urows >= 8) {
        q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(sff / 8) * 8u, 8u),
            ShexpGateUpSwigluXeBit4EsimdKernel<MC, 8, 8>{qp, up, dr, X_rot, act_out, sff, K, n_urows});
        return;
    }
    if (!xebit4_is_multi_gpu()) {
        q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(sff / 16) * 16u, 16u),
            ShexpGateUpSwigluXeBit4EsimdKernel<MC, 16, 16>{qp, up, dr, X_rot, act_out, sff, K, n_urows});
    } else {
        q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(sff / 16) * 8u, 8u),
            ShexpGateUpSwigluXeBit4EsimdKernel<MC, 16, 8>{qp, up, dr, X_rot, act_out, sff, K, n_urows});
    }
}

template <int MC>
void legacy_down(sycl::queue& q, const uint8_t* W, const float* act, const int8_t* signs, const float* x_cur,
                 const float* w_gate, float* dst, int sff) {
    const uint32_t* qp = reinterpret_cast<const uint32_t*>(W);
    const uint16_t* up = reinterpret_cast<const uint16_t*>(W + xebit4_u_offset(E, sff));
    const float* dr = reinterpret_cast<const float*>(W + xebit4_d_offset(E, sff));
    auto go = [&](auto tag) {
        constexpr int S = decltype(tag)::value;
        const size_t n_wgs = static_cast<size_t>(E / (16 * (8 / (S / 64))));
        q.parallel_for(sycl::nd_range<1>(n_wgs * 8, 8),
            LegacyShexpDownGateAddKernel<MC, S>{qp, up, dr, act, signs, x_cur, w_gate, dst, E, 0});
    };
    if (sff == 512) go(std::integral_constant<int, 512>{});
    else if (sff == 256) go(std::integral_constant<int, 256>{});
    else go(std::integral_constant<int, 128>{});
}
template <int MC>
void new_down(sycl::queue& q, const uint8_t* W, const float* act, const int8_t* signs, const float* x_cur,
              const float* w_gate, float* dst, int sff) {
    const uint32_t* qp = reinterpret_cast<const uint32_t*>(W);
    const uint16_t* up = reinterpret_cast<const uint16_t*>(W + xebit4_u_offset(E, sff));
    const float* dr = reinterpret_cast<const float*>(W + xebit4_d_offset(E, sff));
    auto go = [&](auto tag) {
        constexpr int S = decltype(tag)::value;
        const size_t n_wgs = static_cast<size_t>(E / (16 * (8 / (S / 64))));
        q.parallel_for(sycl::nd_range<1>(n_wgs * 8, 8),
            ShexpDownGateAddXeBit4EsimdKernel<MC, S>{qp, up, dr, act, signs, x_cur, w_gate, dst, E, 0});
    };
    if (sff == 512) go(std::integral_constant<int, 512>{});
    else if (sff == 256) go(std::integral_constant<int, 256>{});
    else go(std::integral_constant<int, 128>{});
}

template <class Fn>
void for_m(int M, Fn&& fn) {
    switch (M) {
    case 1: fn(std::integral_constant<int, 1>{}); break;
    case 2: fn(std::integral_constant<int, 2>{}); break;
    case 3: fn(std::integral_constant<int, 3>{}); break;
    case 4: fn(std::integral_constant<int, 4>{}); break;
    case 5: fn(std::integral_constant<int, 5>{}); break;
    case 6: fn(std::integral_constant<int, 6>{}); break;
    case 7: fn(std::integral_constant<int, 7>{}); break;
    default: fn(std::integral_constant<int, 8>{}); break;
    }
}

int g_fail = 0;
void report(const char* what, int sff, bool mgpu, int M, size_t bad, size_t n) {
    if (bad) {
        ++g_fail;
        std::printf("  FAIL %-34s sff=%3d mgpu=%d M=%d: %zu/%zu bits differ\n", what, sff, mgpu ? 1 : 0, M, bad, n);
    }
}

// ------------------------------------------------------------------------------------------------ gate
void gate(sycl::queue& q) {
    const int K = E;
    std::vector<float> xh = rand_f(static_cast<size_t>(MMAX) * K, -3.0f, 3.0f, true);
    poison_row(xh, K, 5);
    float* X = dev_up(q, xh);
    size_t checks = 0;
    for (int sff : {128, 256, 512}) {
        // ---- gate-up
        std::vector<uint8_t> wh = rand_xebit4(2 * sff, K);
        uint8_t* W = dev_up(q, wh);
        float* o_new = sycl::malloc_device<float>(static_cast<size_t>(MMAX) * sff, q);
        float* o_leg = sycl::malloc_device<float>(static_cast<size_t>(MMAX) * sff, q);
        for (bool mgpu : {false, true}) {
            xebit4_set_multi_gpu(mgpu, false);
            if (mgpu && !xebit4_is_multi_gpu()) {
                std::printf("  NOTE: B70_MULTI_GPU_WG_CAP=0 disabled multi-GPU WG cap; skipping redundant mgpu=1 pass\n");
                continue;
            }
            std::vector<std::vector<float>> m1(MMAX);
            for (int r = 0; r < MMAX; ++r) {
                launch_xebit4_shexp_gu_m_prerotated<1>(q, kernel_plan::xebit4_plan(), W, X + static_cast<size_t>(r) * K, o_new, sff, K);
                m1[r] = dev_down(q, o_new, static_cast<size_t>(sff));
            }
            for (int M = 1; M <= MMAX; ++M) {
                q.fill(o_new, 0.0f, static_cast<size_t>(MMAX) * sff);
                q.fill(o_leg, 1.0f, static_cast<size_t>(MMAX) * sff);
                q.wait_and_throw();
                for_m(M, [&](auto t) {
                    launch_xebit4_shexp_gu_m_prerotated<decltype(t)::value>(q, kernel_plan::xebit4_plan(), W, X, o_new, sff, K);
                    legacy_gu<decltype(t)::value>(q, W, X, o_leg, sff, K);
                });
                const size_t n = static_cast<size_t>(M) * sff;
                std::vector<float> a = dev_down(q, o_new, n), b = dev_down(q, o_leg, n);
                report("gate_up new vs legacy", sff, mgpu, M, count_bit_diffs(a.data(), b.data(), n), n);
                for (int r = 0; r < M; ++r)
                    report("gate_up row vs M=1", sff, mgpu, M,
                           count_bit_diffs(a.data() + static_cast<size_t>(r) * sff, m1[r].data(), sff), sff);
                checks += 1 + M;
            }
        }
        xebit4_set_multi_gpu(false, false);
        sycl::free(W, q);
        sycl::free(o_new, q);
        sycl::free(o_leg, q);

        // ---- down (+ sigmoid gate + residual add)
        std::vector<uint8_t> wdh = rand_xebit4(E, sff);
        uint8_t* WD = dev_up(q, wdh);
        std::vector<float> acth = rand_f(static_cast<size_t>(MMAX) * sff, -4.0f, 4.0f, true);
        poison_row(acth, sff, 5);
        float* act = dev_up(q, acth);
        std::vector<int8_t> sh(static_cast<size_t>(sff));
        for (auto& s : sh) s = (rng() & 1u) ? 1 : -1;
        int8_t* signs = dev_up(q, sh);
        std::vector<float> xch = rand_f(static_cast<size_t>(MMAX) * E, -2.0f, 2.0f, true);
        float* xc = dev_up(q, xch);
        float* wg = dev_up(q, rand_f(static_cast<size_t>(E), -0.05f, 0.05f, true));
        std::vector<float> dst0 = rand_f(static_cast<size_t>(MMAX) * E, -1.0f, 1.0f, true);
        float* d_new = dev_up(q, dst0);
        float* d_leg = dev_up(q, dst0);
        for (bool gated : {true, false}) {
            const float* wgp = gated ? wg : nullptr;
            std::vector<std::vector<float>> m1(MMAX);
            for (int r = 0; r < MMAX; ++r) {
                q.memcpy(d_new, dst0.data(), dst0.size() * sizeof(float));
                q.wait_and_throw();
                new_down<1>(q, WD, act + static_cast<size_t>(r) * sff, signs, xc + static_cast<size_t>(r) * E, wgp,
                            d_new + static_cast<size_t>(r) * E, sff);
                m1[r] = dev_down(q, d_new + static_cast<size_t>(r) * E, static_cast<size_t>(E));
            }
            for (int M = 1; M <= MMAX; ++M) {
                q.memcpy(d_new, dst0.data(), dst0.size() * sizeof(float));
                q.memcpy(d_leg, dst0.data(), dst0.size() * sizeof(float));
                q.wait_and_throw();
                for_m(M, [&](auto t) {
                    new_down<decltype(t)::value>(q, WD, act, signs, xc, wgp, d_new, sff);
                    legacy_down<decltype(t)::value>(q, WD, act, signs, xc, wgp, d_leg, sff);
                });
                const size_t n = static_cast<size_t>(MMAX) * E;
                std::vector<float> a = dev_down(q, d_new, n), b = dev_down(q, d_leg, n);
                report(gated ? "down(gated) new vs legacy" : "down(ungated) new vs legacy", sff, false, M,
                       count_bit_diffs(a.data(), b.data(), n), n);
                for (int r = 0; r < M; ++r) {
                    // Row invariance is required where production runs (Qwen4 always passes the shared-expert gate);
                    // w_gate == nullptr is checked new == legacy only (see the PRE-EXISTING line).
                    if (gated)
                        report("down row vs M=1", sff, false, M,
                               count_bit_diffs(a.data() + static_cast<size_t>(r) * E, m1[r].data(), E), E);
                    if (std::getenv("TEST_DEBUG") && M == 2) {
                        for (int e = 0; e < E; ++e) {
                            const float x = a[static_cast<size_t>(r) * E + e], y = m1[r][e];
                            if (std::memcmp(&x, &y, 4) != 0) {
                                std::printf("    dbg sff=%d gated=%d row=%d first e=%d: M2=%a M1=%a dst0=%a\n", sff, gated ? 1 : 0, r, e, x, y,
                                            dst0[static_cast<size_t>(r) * E + e]);
                                break;
                            }
                        }
                    }
                    if (!gated) {
                        const size_t bl = count_bit_diffs(b.data() + static_cast<size_t>(r) * E, m1[r].data(), E);
                        if (bl) std::printf("  PRE-EXISTING (info) ungated down: legacy kernel row %d of M=%d differs from M=1 in %zu/%d\n", r, M, bl, E);
                    }
                }
                checks += 1 + M;
            }
        }
        for (void* p : {static_cast<void*>(WD), static_cast<void*>(act), static_cast<void*>(signs),
                        static_cast<void*>(xc), static_cast<void*>(wg), static_cast<void*>(d_new),
                        static_cast<void*>(d_leg)})
            sycl::free(p, q);
    }

    // ---- HC Up pre-mean + FWHT (Q8_0_P), verify mode M = 1..8 vs M = 1 per row.
    {
        // Q8_0_P layout is consumed opaquely by the kernel: random bytes with sane fp16 scales are enough for a
        // bit-identity check (the same bytes feed every launch). W_up [E rows, 256 K] -> row bytes from the kernel.
        const size_t wbytes = static_cast<size_t>(E) * 4u * 256u * 2u; // generous upper bound, zero-padded
        std::vector<uint8_t> wh(wbytes);
        for (auto& b : wh) b = static_cast<uint8_t>(rng());
        // keep any fp16 scale finite-ish: clear exponent-all-ones patterns
        for (size_t i = 1; i < wbytes; i += 2) if ((wh[i] & 0x7Cu) == 0x7Cu) wh[i] &= 0x3Fu;
        uint8_t* W = dev_up(q, wh);
        std::vector<float> loh = rand_f(static_cast<size_t>(MMAX) * 256u, -1.0f, 1.0f, true);
        float* lo = dev_up(q, loh);
        std::vector<float> xnh = rand_f(static_cast<size_t>(MMAX) * 4u * E, -2.0f, 2.0f, true);
        float* xn = dev_up(q, xnh);
        float* out = sycl::malloc_device<float>(static_cast<size_t>(MMAX) * E, q);
        std::vector<std::vector<float>> m1o(MMAX), m1r(MMAX);
        VerifyScope vs;
        bool ran = true;
        for (int r = 0; r < MMAX && ran; ++r) {
            ran = launch_xebit4_hc_up_pre_mean_fwht_q8p(q, xebit4_scratch_pool(), kernel_plan::xebit4_plan(), W, lo + static_cast<size_t>(r) * 256u,
                                                         xn + static_cast<size_t>(r) * 4u * E, out, E, 1, 7);
            q.wait_and_throw();
            m1o[r] = dev_down(q, out, static_cast<size_t>(E));
            m1r[r] = dev_down(q, xebit4_scratch_pool().acquire_rot_f32(q, static_cast<size_t>(E)), static_cast<size_t>(E));
        }
        for (int M = 2; M <= MMAX && ran; ++M) {
            ran = launch_xebit4_hc_up_pre_mean_fwht_q8p(q, xebit4_scratch_pool(), kernel_plan::xebit4_plan(), W, lo, xn, out, E, M, 7);
            q.wait_and_throw();
            std::vector<float> o = dev_down(q, out, static_cast<size_t>(M) * E);
            std::vector<float> rt = dev_down(q, xebit4_scratch_pool().acquire_rot_f32(q, static_cast<size_t>(M) * E),
                                             static_cast<size_t>(M) * E);
            for (int r = 0; r < M; ++r) {
                report("hc_up cur row vs M=1 (verify)", E, false, M,
                       count_bit_diffs(o.data() + static_cast<size_t>(r) * E, m1o[r].data(), E), E);
                report("hc_up rot row vs M=1 (verify)", E, false, M,
                       count_bit_diffs(rt.data() + static_cast<size_t>(r) * E, m1r[r].data(), E), E);
            }
            checks += 2 * M;
        }
        if (!ran) { ++g_fail; std::printf("  FAIL hc_up launcher refused a verify-mode M\n"); }
        sycl::free(W, q); sycl::free(lo, q); sycl::free(xn, q); sycl::free(out, q);
    }
    std::printf("GATE shexp/hc_up: %zu comparisons, %d failing => %s\n", checks, g_fail, g_fail ? "FAIL" : "PASS");
}

// ------------------------------------------------------------------------------------------------ bench
template <class Fn>
double time_us(sycl::queue& q, int iters, Fn&& fn) {
    for (int i = 0; i < 8; ++i) fn(i);
    q.wait_and_throw();
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) fn(i);
    q.wait_and_throw();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
}

void bench(sycl::queue& q) {
    const int K = E;
    const size_t pool_bytes = 256ull << 20;
    float* X = dev_up(q, rand_f(static_cast<size_t>(MMAX) * K, -1.0f, 1.0f, false));
    float* out = sycl::malloc_device<float>(static_cast<size_t>(MMAX) * 4096, q);
    std::printf("cold-DRAM bench (weights rotated over 256 MiB), us/launch incl. launch overhead\n");
    for (int sff : {128, 256, 512}) {
        const size_t gb = xebit4_expert_bytes(2 * sff, K);
        const size_t db = xebit4_expert_bytes(E, sff);
        const int ncp = static_cast<int>(pool_bytes / (gb + db));
        uint8_t* pool = sycl::malloc_device<uint8_t>(static_cast<size_t>(ncp) * (gb + db), q);
        q.memset(pool, 0x5A, static_cast<size_t>(ncp) * (gb + db));
        std::vector<float> d(static_cast<size_t>(2 * sff), 0.01f);
        for (int c = 0; c < ncp; ++c) {
            // valid finite scales for every copy (d stays alive through q.wait_and_throw() below)
            q.memcpy(pool + static_cast<size_t>(c) * (gb + db) + xebit4_d_offset(2 * sff, K), d.data(), d.size() * 4);
        }
        int8_t* signs = dev_up(q, std::vector<int8_t>(static_cast<size_t>(sff), 1));
        float* act = dev_up(q, rand_f(static_cast<size_t>(MMAX) * sff, -1.0f, 1.0f, false));
        float* xc = dev_up(q, rand_f(static_cast<size_t>(MMAX) * E, -1.0f, 1.0f, false));
        float* wg = dev_up(q, rand_f(static_cast<size_t>(E), -0.05f, 0.05f, false));
        float* dst = dev_up(q, std::vector<float>(static_cast<size_t>(MMAX) * E, 0.0f));
        q.wait_and_throw();
        auto gw = [&](int i) { return pool + static_cast<size_t>(i % ncp) * (gb + db); };
        auto dw = [&](int i) { return pool + static_cast<size_t>(i % ncp) * (gb + db) + gb; };
        for (bool mgpu : {true, false}) {
            xebit4_set_multi_gpu(mgpu, false);
            for (int M : {1, 3, 8}) {
                double tl = 0, tn = 0, dl = 0, dn = 0;
                for_m(M, [&](auto t) {
                    constexpr int MC = decltype(t)::value;
                    tl = time_us(q, 2000, [&](int i) { legacy_gu<MC>(q, gw(i), X, out, sff, K); });
                    tn = time_us(q, 2000, [&](int i) { launch_xebit4_shexp_gu_m_prerotated<MC>(q, kernel_plan::xebit4_plan(), gw(i), X, out, sff, K); });
                    dl = time_us(q, 2000, [&](int i) { legacy_down<MC>(q, dw(i), act, signs, xc, wg, dst, sff); });
                    dn = time_us(q, 2000, [&](int i) { new_down<MC>(q, dw(i), act, signs, xc, wg, dst, sff); });
                });
                std::printf("  sff=%3d mgpu=%d M=%d | gate_up old %6.2f us (%6.1f GB/s) new %6.2f us (%6.1f GB/s) %.2fx"
                            " | down old %6.2f us (%6.1f GB/s) new %6.2f us (%6.1f GB/s) %.2fx\n",
                            sff, mgpu ? 1 : 0, M, tl, gb / tl / 1e3, tn, gb / tn / 1e3, tl / tn,
                            dl, db / dl / 1e3, dn, db / dn / 1e3, dl / dn);
            }
        }
        xebit4_set_multi_gpu(false, false);
        for (void* p : {static_cast<void*>(pool), static_cast<void*>(signs), static_cast<void*>(act),
                        static_cast<void*>(xc), static_cast<void*>(wg), static_cast<void*>(dst)})
            sycl::free(p, q);
    }
    sycl::free(X, q);
    sycl::free(out, q);
}

} // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "gate";
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
    if (mode == "bench") bench(q);
    else gate(q);
    return g_fail ? 1 : 0;
}
