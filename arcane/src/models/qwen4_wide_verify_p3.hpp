#pragma once
// Wave-27E: the rest of the launches that a multi-slot verify step made once per 8 rows, for its 9..64 rows.
// As in qwen4_wide_verify_fast.hpp, every row keeps the bits of a serial M = 1 step: the products, running sums and order
// of additions of the shared kernels, which read the weights again for every 8 rows. Here one launch covers all rows.
//   launch_head         [N][2048] repacked Q6_K     one sum per column over K, two scaled FP16 DPAS sums per 32 columns
//   launch_head_q8p     [N][2048] Q8_0_P            Wave-39 A3, FP16 DPAS: not the bits of the FP32 kernels, see HeadQ8P
//   launch_gate_up      [2 * 512][2048] Q8_0_P      8 splits of K x 32 running sums, then SiLU(gate) * up
//   launch_down         [2048][512] Q8_0_P          32 running sums (qdf2_wide::WideQ8PK)
//   launch_router       [256][2048] BF16            8 splits of K x 64 running sums
//   launch_beta_alpha   [2 * 32][2048] Q8_0_P       16 splits of K x 16 sums of 4-term dots, sigmoid / softplus
// Card 4, cold, against the 8-row launches:
// 1.9-4.8x, 1.05-1.7x, 1.4-3.1x, 1.4-2.4x and 1.4-3.5x at 9..64 rows.
// The caller keeps Lossless and M <= 8 on the shared launchers. B70_QWEN4_WIDE_VERIFY_P3=0 = those for every M.
#include "platform.hpp"
#include "qwen4_df2_wide.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>

namespace b70::qwen4_wvp {

inline constexpr int kMinRows = 9, kMaxRows = 64;

inline bool enabled() {
#ifndef B70_XE_LPG
    // Without the ESIMD decode kernels an M = 1 step has other bits.
    static const bool on = ::b70::env_flag("B70_QWEN4_WIDE_VERIFY_P3", true) && ::b70::env_flag("B70_ESIMD_DECODE", true);
    return on;
#else
    return false;
#endif
}

#ifndef B70_XE_LPG

namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using hf = sycl::half;

struct Grf128 {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
};

// FP16 rows of the head: the clamp and rounding of the shared kernel, done once per row instead of once per 16 outputs.
// KEEP_NF: finite-only saturation so Inf and NaN stay intact (Wave-39 A3 HeadQ8P verify parity).
template <bool KEEP_NF = false>
struct HeadPackT : Grf128 {
    const float* x;
    hf* p;
    HeadPackT(const float* x_, hf* p_) : x(x_), p(p_) {}
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto al = es::properties{es::alignment<64>};
        const size_t at = it.get_global_id(0) * 256;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            es::simd<float, 64> v = es::block_load<float, 64>(x + at + i * 64, al);
            if constexpr (KEEP_NF) {
                es::simd<uint32_t, 64> u = v.template bit_cast_view<uint32_t>();
                const es::simd<uint32_t, 64> a = u & 0x7fffffffu, top = (u & 0x80000000u) | 0x477fe000u;
                u.merge(top, (a > 0x477fe000u) & (a < 0x7f800000u));
                es::block_store<hf, 64>(p + at + i * 64, es::simd<hf, 64>(u.template bit_cast_view<float>()), al);
            } else {
                es::block_store<hf, 64>(p + at + i * 64, es::simd<hf, 64>(es::min(es::max(v, -65504.0f), 65504.0f)), al);
            }
        }
    }
};
using HeadPack = HeadPackT<false>;

// 16 output columns x MT * 8 rows per thread; the threads of a group read the same weight tile for up to 64 rows.
template <int MT>
struct HeadQ6 : Grf128 {
    static constexpr int K = 2048, NB = K / 256, TILE = 16 * 210;
    const uint8_t* w;    // per 16 rows and 256 K: 48 dwords of codes, 4 of scales, all interleaved over the rows, 16 FP16 d
    const hf* x;         // [M][K]
    float* y;            // [M][n]
    int n, M;

    HeadQ6(const uint8_t* w_, const hf* x_, float* y_, int n_, int m) : w(w_), x(x_), y(y_), n(n_), M(m) {}

    template <int N>
    static SYCL_ESIMD_FUNCTION es::simd<uint32_t, N> load(const uint32_t* p) {
        return es::block_load<uint32_t, N>(p, es::properties{es::cache_hint_L1<es::cache_hint::streaming>,
                                                             es::cache_hint_L2<es::cache_hint::cached>, es::alignment<16>});
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const size_t tile = it.get_global_id(0);
        const int r0 = static_cast<int>(it.get_global_id(1)) * MT * 8;
        const unsigned xw = K * 2u - 1u, xh = static_cast<unsigned>(M) - 1u;
        es::simd<float, 128> acc[MT];
#pragma unroll
        for (int t = 0; t < MT; ++t) acc[t] = 0.0f;
#pragma unroll 1
        for (int g = 0; g < NB * 2; ++g) {             // 128 columns
            const int h = g & 1;
            const auto* t = reinterpret_cast<const uint32_t*>(w + (tile * NB + static_cast<size_t>(g >> 1)) * TILE);
            es::simd<uint32_t, 128> ql[2], qh;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                ql[i].template select<64, 1>(0) = load<64>(t + h * 256 + i * 128);
                ql[i].template select<64, 1>(64) = load<64>(t + h * 256 + i * 128 + 64);
            }
            qh.template select<64, 1>(0) = load<64>(t + 512 + h * 128);
            qh.template select<64, 1>(64) = load<64>(t + 512 + h * 128 + 64);
            es::simd<uint32_t, 32> sc = load<32>(t + 768 + h * 32);
            es::simd<uint32_t, 8> du = load<8>(t + 832);
            const es::simd<float, 16> dv = es::simd<hf, 16>(du.template bit_cast_view<hf>());
#pragma unroll
            for (int u = 0; u < 8; ++u) {              // 16 columns
                const int hi = u >> 2, l = (u >> 1) & 1, s = u & 1;
                es::simd<hf, 128> a[MT];
#pragma unroll
                for (int i = 0; i < MT; ++i)           // rows past M load as zero and are not stored
                    a[i] = esx::lsc_load_2d<hf, 16, 8, 1, false, false>(x, xw, xh, xw, g * 128 + u * 16, r0 + i * 8);
                es::simd<hf, 256> b;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int e = (s * 4 + i) * 16;
                    const es::simd<uint32_t, 16> q = ((ql[l].template select<16, 1>(e) >> uint32_t(4 * hi)) & 0x0F0F0F0Fu) |
                                                     (((qh.template select<16, 1>(e) >> uint32_t(4 * hi + 2 * l)) & 0x03030303u) << 4u);
                    es::simd<uint32_t, 16> p0 = ((q & 0x00FFu) | ((q & 0xFF00u) << 8u)) | 0x64006400u;    // hf 1024 + q
                    es::simd<uint32_t, 16> p1 = (((q & 0x00FF0000u) >> 16u) | ((q & 0xFF000000u) >> 8u)) | 0x64006400u;
                    b.template select<32, 1>(i * 64) = p0.template bit_cast_view<hf>() + hf(-1056.0f);
                    b.template select<32, 1>(i * 64 + 32) = p1.template bit_cast_view<hf>() + hf(-1056.0f);
                }
                const es::simd<int8_t, 16> s8 = sc.template bit_cast_view<int8_t>().template select<16, 4>(hi * 64 + l * 2 + s);
                const es::simd<float, 16> sd = es::simd<float, 16>(s8) * dv;
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    es::simd<float, 128> r = xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), b, a[i]);
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        const es::simd<float, 16> v = acc[i].template select<16, 1>(m * 16), p = r.template select<16, 1>(m * 16);
                        acc[i].template select<16, 1>(m * 16) = esx::fma<float, 16>(sd, p, v);
                    }
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MT * 8; ++m)
            if (r0 + m < M)
                es::block_store<float, 16>(y + static_cast<size_t>(r0 + m) * static_cast<size_t>(n) + tile * 16,
                                           acc[m / 8].template select<16, 1>(m % 8 * 16), es::properties{es::alignment<16>});
    }
};

// The planar Q8_0_P head: [n][K] int8, then [n][K / 32] FP16 scales. As HeadQ6, one thread per 16 outputs and MT * 8 rows.
// The bytes are exact in FP16, two DPAS cover the 32 columns of a scale, and the scale is applied in FP32. The products and
// their order differ from the FP32 kernels (qdf2_wide::WideQ8PK), so the last bits do too.
// B70_QWEN4_WIDE_VERIFY_HEAD_Q8P=0 = those.
template <int MT>
struct HeadQ8P : Grf128 {
    static constexpr int K = 2048;
    const uint8_t* w;
    const hf* x;         // [M][K]
    float* y;            // [M][n]
    int n, M;

    HeadQ8P(const uint8_t* w_, const hf* x_, float* y_, int n_, int m) : w(w_), x(x_), y(y_), n(n_), M(m) {}

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const size_t tile = it.get_global_id(0);
        const int r0 = static_cast<int>(it.get_global_id(1)) * MT * 8;
        const unsigned xw = K * 2u - 1u, xh = static_cast<unsigned>(M) - 1u;
        // A surface of its own for every 16 weight rows, so its height does not depend on n.
        const auto* wt = reinterpret_cast<const uint32_t*>(w + tile * (16 * K));
        const auto* dt = reinterpret_cast<const uint32_t*>(w + static_cast<size_t>(n) * K + tile * (16 * K / 16));
        es::simd<float, 128> acc[MT];
#pragma unroll
        for (int t = 0; t < MT; ++t) acc[t] = 0.0f;
#pragma unroll 1
        for (int g = 0; g < K / 128; ++g) {            // 128 columns
            es::simd<uint32_t, 32> ds = esx::lsc_load_2d<uint32_t, 2, 16, 1, true, false>(dt, K / 16 - 1, 15, K / 16 - 1, g * 2, 0);
#pragma unroll
            for (int b = 0; b < 4; ++b) {              // 32 columns, one scale per output
                es::simd<uint32_t, 128> q = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(wt, K - 1, 15, K - 1, g * 32 + b * 8, 0);
                es::simd<float, 128> r[MT];
#pragma unroll
                for (int s = 0; s < 2; ++s) {          // 16 columns
                    es::simd<hf, 128> a[MT];
#pragma unroll
                    for (int i = 0; i < MT; ++i)       // rows past M load as zero and are not stored
                        a[i] = esx::lsc_load_2d<hf, 16, 8, 1, false, false>(x, xw, xh, xw, g * 128 + b * 32 + s * 16, r0 + i * 8);
                    es::simd<hf, 256> v;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const es::simd<uint32_t, 16> u = q.template select<16, 1>((s * 4 + i) * 16) ^ 0x80808080u;   // code + 128
                        es::simd<uint32_t, 16> p0 = ((u & 0x00FFu) | ((u & 0xFF00u) << 8u)) | 0x64006400u;           // hf 1024 + that
                        es::simd<uint32_t, 16> p1 = (((u & 0x00FF0000u) >> 16u) | ((u & 0xFF000000u) >> 8u)) | 0x64006400u;
                        v.template select<32, 1>(i * 64) = p0.template bit_cast_view<hf>() + hf(-1152.0f);
                        v.template select<32, 1>(i * 64 + 32) = p1.template bit_cast_view<hf>() + hf(-1152.0f);
                    }
#pragma unroll
                    for (int i = 0; i < MT; ++i)
                        r[i] = xmx::dpas<8, 8, float>(s ? r[i] : es::simd<float, 128>(0.0f), v, a[i]);
                }
                const es::simd<hf, 16> dh = ds.template bit_cast_view<hf>().template select<16, 2>((b >> 1) * 32 + (b & 1));
                const es::simd<float, 16> dv = dh;
#pragma unroll
                for (int i = 0; i < MT; ++i)
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        const es::simd<float, 16> o = acc[i].template select<16, 1>(m * 16), p = r[i].template select<16, 1>(m * 16);
                        acc[i].template select<16, 1>(m * 16) = esx::fma<float, 16>(dv, p, o);
                    }
            }
        }
#pragma unroll
        for (int m = 0; m < MT * 8; ++m)
            if (r0 + m < M)
                es::block_store<float, 16>(y + static_cast<size_t>(r0 + m) * static_cast<size_t>(n) + tile * 16,
                                           acc[m / 8].template select<16, 1>(m % 8 * 16), es::properties{es::alignment<16>});
    }
};

// Eight splits of 256 columns, one thread each, for NR weight rows x 8 activation rows; the partial sums are added in
// ascending order. gate_up: Q8_0_P, 32 running sums, weight rows r and r + 512 in one group, SiLU(gate) * up.
// router: BF16, 64 running sums. A group takes T blocks of NR weight rows.
template <bool GU, int T>
struct Split8 : Grf128 {
    static constexpr int K = 2048, KS = 8, L = GU ? 2 : 4, NR = 8 / L, MR = 8, WIN = 4, HALF = GU ? 2 : 1, WG = T * HALF * KS;
    static constexpr uint32_t SLOT = NR * MR * 4;
    const uint8_t* w;
    const float* x;      // [M][K]
    float* y;            // gate_up: [M][512], router: [M][256]
    int M;               // >= 8
    float zero;          // a literal 0.0f would be folded away

    Split8(const uint8_t* w_, const float* x_, float* y_, int m) : w(w_), x(x_), y(y_), M(m), zero(0.0f) {}

    static SYCL_ESIMD_FUNCTION es::simd<float, NR * MR> total(int first) {
        es::simd<float, NR * MR> s = es::slm_block_load<float, NR * MR>(static_cast<uint32_t>(first) * SLOT);
#pragma unroll
        for (int t = 1; t < KS; ++t) s += es::slm_block_load<float, NR * MR>(static_cast<uint32_t>(first + t) * SLOT);
        return s;
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        constexpr auto al = es::properties{es::alignment<16>};
        es::slm_init<WG * SLOT>();
        const int lid = static_cast<int>(it.get_local_id(1)), ks = lid % KS, half = lid / KS % HALF;
        const int c = (static_cast<int>(it.get_group(1)) * T + lid / (KS * HALF)) * NR, r = c + half * 512;
        const int own = static_cast<int>(it.get_group(0)) * MR, m0 = own + MR <= M ? own : M - MR;   // a short last tile reruns rows
        const unsigned p = K * 4u - 1u, xh = static_cast<unsigned>(M) - 1u;
        const uint8_t* wr = w + static_cast<size_t>(r) * (GU ? K : 2 * K);
        const int k0 = ks * 256;
        es::simd<float, MR * 16> acc[NR * L], xf[WIN];   // [8 rows][16 columns]
#pragma unroll
        for (int i = 0; i < NR * L; ++i) acc[i] = 0.0f;
#pragma unroll
        for (int i = 0; i < WIN; ++i) xf[i] = esx::lsc_load_2d<float, 16, MR, 1, false, false>(x, p, xh, p, k0 + i * 16, m0);
#pragma unroll 1
        for (int s = 0; s < (GU ? 2 : 4); ++s) {       // 128 bytes of every weight row
            constexpr int TS = GU ? 8 : 4;             // tiles of 16 columns in them
            es::simd<uint32_t, 32> qw[NR];
            es::simd<float, 4> df[NR];
#pragma unroll
            for (int n = 0; n < NR; ++n) {
                qw[n] = es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t*>(wr + static_cast<size_t>(n) * (GU ? K : 2 * K) + (GU ? k0 : 2 * k0) + s * 128), al);
                if constexpr (GU) {
                    const auto* d = reinterpret_cast<const uint16_t*>(w + size_t(1024) * K) + static_cast<size_t>(r) * (K / 32);
                    es::simd<uint32_t, 2> u = es::block_load<uint32_t, 2>(reinterpret_cast<const uint32_t*>(d + n * (K / 32) + k0 / 32 + s * 4), es::properties{es::alignment<4>});
                    df[n] = es::simd<hf, 4>(u.template bit_cast_view<hf>());
                }
            }
#pragma unroll
            for (int t = 0; t < TS; ++t) {
#pragma unroll
                for (int n = 0; n < NR; ++n) {
                    es::simd<float, 16> wf;
                    if constexpr (GU) {
                        wf = es::simd<float, 16>(qw[n].template bit_cast_view<int8_t>().template select<16, 1>(t * 16)) * float(df[n][t / 2]);
                    } else {
                        es::simd<uint32_t, 16> u = es::simd<uint32_t, 16>(qw[n].template bit_cast_view<uint16_t>().template select<16, 1>(t * 16)) << 16u;
                        wf = u.template bit_cast_view<float>();
                    }
#pragma unroll
                    for (int m = 0; m < MR; ++m)
                        acc[n * L + t % L].template select<16, 1>(m * 16) += wf * xf[t % WIN].template select<16, 1>(m * 16);
                }
                // The last WIN tiles belong to the next split: loaded, never used.
                xf[t % WIN] = esx::lsc_load_2d<float, 16, MR, 1, false, false>(x, p, xh, p, k0 + (s * TS + t + WIN) * 16, m0);
            }
        }
        es::simd<float, NR * MR> part;                 // [8 rows][NR weight rows]
#pragma unroll
        for (int n = 0; n < NR; ++n)
#pragma unroll
            for (int m = 0; m < MR; ++m) {
                es::simd<float, L * 16> a;
#pragma unroll
                for (int l = 0; l < L; ++l) a.template select<16, 1>(l * 16) = acc[n * L + l].template select<16, 1>(m * 16);
                part[m * NR + n] = es::reduce<float>(a, std::plus<>{});
            }
        es::slm_block_store<float, NR * MR>(static_cast<uint32_t>(lid) * SLOT, part);
        es::barrier();
        if (ks != 0 || half != 0) return;
        es::simd<float, NR * MR> v = total(lid);
        if constexpr (GU) {
            const es::simd<float, NR * MR> up = total(lid + KS), den = 1.0f + es::exp(-v);
            v = (v / den) * up;
        } else {
            v += es::simd<float, NR * MR>(zero);
        }
#pragma unroll
        for (int m = 0; m < MR; ++m)
            if (m0 + m >= own)
                es::block_store<float, NR>(y + static_cast<size_t>(m0 + m) * (GU ? 512u : 256u) + c,
                                           v.template select<NR, 1>(m * NR), es::properties{es::alignment<4>});
    }
};

// GdnBetaAlphaFusedKernel<GGML_Q8_0_P, 8> of xe2_gemv.hpp over all 8-row tiles at once. SIMT, because its sigmoid and
// softplus are sycl::exp and sycl::log1p.
struct BetaAlpha {
    static constexpr int MR = 8, NSG = 16, SG = 16, H = 32, K = 2048;
    const uint8_t* w;
    const float *x, *dt_bias, *ssm_a;
    float *beta, *g;
    int M;               // >= 8
    sycl::local_accessor<float, 1> part;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<SG>};
    }

    void operator()(sycl::nd_item<2> it) const {
        const auto sg = it.get_sub_group();
        const int row = static_cast<int>(it.get_group(1)), own = static_cast<int>(it.get_group(0)) * MR;
        const int m0 = own + MR <= M ? own : M - MR;
        const int id = static_cast<int>(sg.get_group_linear_id()), lane = static_cast<int>(sg.get_local_linear_id());
        const uint8_t* q = w + static_cast<size_t>(row) * K;
        const auto* d = reinterpret_cast<const uint16_t*>(w + size_t(2 * H) * K) + row * (K / 32) + id * 4;
        const float* xm = x + static_cast<size_t>(m0) * K;
        float acc[MR];
#pragma unroll
        for (int m = 0; m < MR; ++m) acc[m] = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int k = id * 128 + i * 64 + lane * 4;
            const uint32_t q4 = *reinterpret_cast<const uint32_t*>(q + k);
            const float dv = ::b70::f16_bits_to_f32(d[i * 2 + (lane >> 3)]);
            const float w0 = static_cast<float>(static_cast<int8_t>(q4 & 0xFFu)), w1 = static_cast<float>(static_cast<int8_t>((q4 >> 8) & 0xFFu));
            const float w2 = static_cast<float>(static_cast<int8_t>((q4 >> 16) & 0xFFu)), w3 = static_cast<float>(static_cast<int8_t>((q4 >> 24) & 0xFFu));
#pragma unroll
            for (int m = 0; m < MR; ++m) {
                const sycl::float4 v = *reinterpret_cast<const sycl::float4*>(xm + static_cast<size_t>(m) * K + k);
                acc[m] = ::b70::mac(acc[m], dv, ::b70::mac(::b70::mac(::b70::mac(w0 * v.x(), w1, v.y()), w2, v.z()), w3, v.w()));
            }
        }
#pragma unroll
        for (int m = 0; m < MR; ++m) {
            const float s = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
            if (lane == 0) part[m * NSG + id] = s;
        }
        it.barrier(sycl::access::fence_space::local_space);
        if (id != 0) return;
        const bool is_beta = row < H;
        const int h = is_beta ? row : row - H;
        const float dt = is_beta ? 0.0f : dt_bias[h], sa = is_beta ? 0.0f : ssm_a[h];
#pragma unroll
        for (int m = 0; m < MR; ++m) {
            const float tot = sycl::reduce_over_group(sg, part[m * NSG + lane], sycl::plus<float>());
            if (lane == 0 && m0 + m >= own) {
                const size_t at = static_cast<size_t>(m0 + m) * H + static_cast<size_t>(h);
                if (is_beta) {
                    beta[at] = 1.0f / (1.0f + sycl::exp(-tot));
                } else {
                    const float a = tot + dt;
                    const float sp = (a > 20.0f) ? a : sycl::log1p(sycl::exp(a));
                    g[at] = sp * sa;
                }
            }
        }
    }
};

inline bool a64(const void* p) { return p != nullptr && (reinterpret_cast<uintptr_t>(p) & 63u) == 0u; }
template <class... P>
inline bool ok(const sycl::queue& q, int M, const P*... p) {
    return M >= kMinRows && M <= kMaxRows && q.is_in_order() && (a64(p) && ...);
}
inline size_t tiles_of(int M) { return static_cast<size_t>((M + 7) / 8); }

template <template <int> class Head, int MT>
inline void run_head(sycl::queue& q, const uint8_t* w, const hf* p, float* y, int n, int M) {
    const size_t team = static_cast<size_t>((M + MT * 8 - 1) / (MT * 8));
    ::b70::prof_emit(q.parallel_for(sycl::nd_range<2>({static_cast<size_t>(n / 16), team}, {1, team}), Head<MT>(w, p, y, n, M)));
}
template <template <int> class Head, bool KEEP_NF = false>
inline void run_heads(sycl::queue& q, const uint8_t* w, const float* x, hf* p, float* y, int n, int M) {
    ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * 8, 8), HeadPackT<KEEP_NF>(x, p)));
    if (M <= 16)                   run_head<Head, 2>(q, w, p, y, n, M);
    else if (M <= 24)              run_head<Head, 3>(q, w, p, y, n, M);
    else if (M <= 32)              run_head<Head, 4>(q, w, p, y, n, M);
    else if (M <= 48)              run_head<Head, 3>(q, w, p, y, n, M);
    else                           run_head<Head, 4>(q, w, p, y, n, M);
}

// y [M][n] = x [M][2048] . w^T for an n x 2048 Q6_K weight repacked by dense_kquant_iq4xs_dpas, n >= 65536 (one split of K).
// scratch: M * 2048 FP16. False: nothing was launched.
inline bool launch_head(sycl::queue& q, const uint8_t* w, const float* x, hf* scratch, float* y, int n, int M) {
    if (!ok(q, M, x, scratch) || !w || !y || n < 65536 || n % 16 != 0 ||
        ((reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(y)) & 15u) != 0u) return false;
    run_heads<HeadQ6>(q, w, x, scratch, y, n, M);
    return true;
}

inline bool head_q8p_enabled() {
    static const bool on = ::b70::env_flag("B70_QWEN4_WIDE_VERIFY_HEAD_Q8P", true);
    return on;
}

// y [M][n] = x [M][2048] . w^T for a planar n x 2048 Q8_0_P weight. scratch: M * 2048 FP16. False: nothing was launched.
inline bool launch_head_q8p(sycl::queue& q, const uint8_t* w, const float* x, hf* scratch, float* y, int n, int M) {
    if (!head_q8p_enabled() || !ok(q, M, w, x, scratch) || !y || n < 65536 || n % 16 != 0 ||
        (reinterpret_cast<uintptr_t>(y) & 15u) != 0u) return false;
    run_heads<HeadQ8P, true>(q, w, x, scratch, y, n, M);
    return true;
}

// act [M][512] = SiLU(x . gate^T) * (x . up^T), w = [gate | up].
inline bool launch_gate_up(sycl::queue& q, const uint8_t* w, const float* x, float* act, int M) {
    if (!ok(q, M, w, x, act)) return false;
    using Kn = Split8<true, 2>;
    ::b70::prof_emit(q.parallel_for(sycl::nd_range<2>({tiles_of(M), static_cast<size_t>(512 / Kn::NR * Kn::HALF * Kn::KS)}, {1, Kn::WG}), Kn(w, x, act, M)));
    return true;
}

// y [M][2048] = act [M][512] . w^T.
inline bool launch_down(sycl::queue& q, const uint8_t* w, const float* act, float* y, int M) {
    if (!ok(q, M, w, act, y)) return false;
    using Kn = ::b70::qdf2_wide::WideQ8PK;
    constexpr int N = 2048, K = 512;
    ::b70::prof_emit(q.parallel_for(sycl::nd_range<2>({static_cast<size_t>(N / Kn::NR), tiles_of(M)}, {4, tiles_of(M)}),
                                    Kn{w, reinterpret_cast<const uint16_t*>(w + size_t(N) * K), act, y, N, K, M}));
    return true;
}

// logits [M][256] = x . w^T.
inline bool launch_router(sycl::queue& q, const uint8_t* w, const float* x, float* logits, int M) {
    if (!ok(q, M, w, x, logits)) return false;
    using Kn = Split8<false, 4>;
    ::b70::prof_emit(q.parallel_for(sycl::nd_range<2>({tiles_of(M), static_cast<size_t>(256 / Kn::NR * Kn::KS)}, {1, Kn::WG}), Kn(w, x, logits, M)));
    return true;
}

// beta [M][32] = sigmoid(x . w[0..31]), g [M][32] = softplus(x . w[32..63] + dt_bias) * ssm_a.
inline bool launch_beta_alpha(sycl::queue& q, const uint8_t* w, const float* x, const float* dt_bias, const float* ssm_a,
                              float* beta, float* g, int M) {
    if (!ok(q, M, w, x) || !dt_bias || !ssm_a || !beta || !g) return false;
    ::b70::prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> part(BetaAlpha::MR * BetaAlpha::NSG, h);
        constexpr size_t wg = BetaAlpha::NSG * BetaAlpha::SG;
        h.parallel_for(sycl::nd_range<2>({tiles_of(M), 2 * BetaAlpha::H * wg}, {1, wg}), BetaAlpha{w, x, dt_bias, ssm_a, beta, g, M, part});
    }));
    return true;
}

#else

inline bool launch_gate_up(sycl::queue&, const uint8_t*, const float*, float*, int) { return false; }
inline bool launch_down(sycl::queue&, const uint8_t*, const float*, float*, int) { return false; }
inline bool launch_router(sycl::queue&, const uint8_t*, const float*, float*, int) { return false; }
inline bool launch_beta_alpha(sycl::queue&, const uint8_t*, const float*, const float*, const float*, float*, float*, int) { return false; }

#endif  // !B70_XE_LPG

}  // namespace b70::qwen4_wvp
