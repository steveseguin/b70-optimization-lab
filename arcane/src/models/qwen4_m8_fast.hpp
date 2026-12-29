#pragma once
// Wave-25Y/26A: Qwen4 XeBit4 M = 1..8 decode / verify kernels (HC up + FWHT, shared expert, GDN and QSA projections).
// Every kernel reproduces the bits of the production kernel it replaces: same per-row accumulation, reduction order
// and lane mapping; only the work split, load order and launch count differ. B70_QWEN4_M8_FAST=0 = old dispatch.
// Include after xe2_xebit4.hpp (detail::fwht_inplace_esimd) and gguf.hpp (xebit4_u_offset / xebit4_d_offset).
#include "device.hpp"
#include "kernel_plan_config.hpp"
#include "platform.hpp"
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <cstdint>
#include <functional>
#include <type_traits>

namespace b70::qwen4_m8 {
namespace es = sycl::ext::intel::esimd;
namespace ex = sycl::ext::oneapi::experimental;

inline bool enabled() {
    static const bool v = env_flag("B70_QWEN4_M8_FAST", true);
    return v;
}

template <int M> constexpr int rows_of(int groups, int g) {
    const int first = (M + groups - 1) / groups;   // the first group takes the larger share
    return g == 0 ? first : M - first;
}

// ---- 1. HC up + pre-gated mean + FWHT_128, M = 5 (E = 2048, hc = 4, lr = 256, Q8_0_P) --------------------------
// Work-group = 64 threads = one 128-element Hadamard block x one row group (3 + 2 rows), so all 32 Xe cores run.
// A thread computes the gates of two neighbouring elements; then one thread per row applies xn, mean and FWHT.
// Only M = 5 beats the production kernels; other widths measured 0.86-1.05x.
template <int ROWS>
SYCL_ESIMD_FUNCTION inline void hc_up_rows(const uint8_t* w, const float* lo, const float* xn, const int8_t* signs,
                                           float* cur, float* rot, int first, int blk, int lid) {
    constexpr auto al = es::properties{es::alignment<16>};
    constexpr int E = 2048, N = 4 * E;
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(w + size_t(N) * 256u);
    const int e = blk * 128 + lid * 2;
    es::simd<uint32_t, 64> q[4][2];        // [stream][element]: 256 weights
    es::simd<uint16_t, 16> d[4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const size_t row = size_t(s * E + e);
        q[s][0] = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(w + row * 256u), al);
        q[s][1] = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(w + row * 256u + 256u), al);
        d[s] = es::block_load<uint16_t, 16>(scales + row * 8u, al);
    }
    es::simd<float, 8> gate[ROWS];         // [element][stream]
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const es::simd<float, 16> df = es::simd<sycl::half, 16>(d[s].template bit_cast_view<sycl::half>());
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            auto cb = q[s][i].template bit_cast_view<int8_t>();
            es::simd<float, 32> a[2][ROWS];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const es::simd<float, 32> wfd =
                    es::simd<float, 32>(cb.template select<32, 1>(j * 32)) * float(df[i * 8 + j]);
                #pragma unroll
                for (int m = 0; m < ROWS; ++m) {
                    const es::simd<float, 32> lv = es::block_load<float, 32>(lo + size_t(first + m) * 256u + j * 32, al);
                    if ((j & 3) == 0) a[j >> 2][m] = wfd * lv;
                    else              a[j >> 2][m] += wfd * lv;
                }
            }
            #pragma unroll
            for (int m = 0; m < ROWS; ++m) gate[m][i * 4 + s] = es::reduce<float>(a[0][m] + a[1][m], std::plus<>{});
        }
    }
    #pragma unroll
    for (int m = 0; m < ROWS; ++m) {
        gate[m] = 1.0f / (1.0f + es::exp(-gate[m]));
        es::slm_block_store<float, 8>(uint32_t((m * 512 + lid * 8) * sizeof(float)), gate[m]);
    }
    es::barrier();
    if (lid >= ROWS) return;
    const size_t row = size_t(first + lid);
    es::simd<float, 128> v;
    #pragma unroll
    for (int s = 0; s < 4; ++s) {
        const es::simd<float, 128> xv = es::block_load<float, 128>(xn + row * N + s * E + blk * 128, al);
        es::simd<float, 128> g;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            es::simd<float, 128> part = es::slm_block_load<float, 128>(uint32_t((lid * 512 + p * 128) * sizeof(float)));
            g.template select<32, 1>(p * 32) = part.template select<32, 4>(s);
        }
        if (s == 0) v = xv * g;
        else        v = sycl::ext::intel::experimental::esimd::fma(xv, g, v);
    }
    v *= 0.25f;
    es::block_store<float, 128>(cur + row * E + blk * 128, v, al);
    const es::simd<int8_t, 128> s8 = es::block_load<int8_t, 128>(signs + blk * 128);
    b70::detail::fwht_inplace_esimd<128>(v, s8);
    es::block_store<float, 128>(rot + row * E + blk * 128, v, al);
}

struct HcUpFwhtM5Kernel {
    const uint8_t* w;
    const float *lo, *xn;
    const int8_t* signs;
    float *cur, *rot;
    auto get(ex::properties_tag) const { return ex::properties{sycl::ext::intel::experimental::grf_size<128>}; }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init(3 * 512 * sizeof(float));
        const int wg = int(it.get_group(0)), lid = int(it.get_local_id(0));
        if ((wg & 1) == 0) hc_up_rows<3>(w, lo, xn, signs, cur, rot, 0, wg >> 1, lid);
        else               hc_up_rows<2>(w, lo, xn, signs, cur, rot, 3, wg >> 1, lid);
    }
};

inline sycl::event launch_hc_up_fwht_m5(sycl::queue& q, const uint8_t* w, const float* lo, const float* xn,
                                        const int8_t* signs, float* cur, float* rot) {
    return q.parallel_for(sycl::nd_range<1>(32 * 64, 64), HcUpFwhtM5Kernel{w, lo, xn, signs, cur, rot});
}

// ---- 2. Shared-expert down + FWHT(act) + sigmoid gate + add in one launch (E = 2048) ---------------------------
// Twin of ShexpDownGateAddXeBit4EsimdKernel: one u-row per thread, KS = SFF / 64, NT = 16. Work-groups are split by
// row group, and the gate dot (16 logical partials) and FWHT are spread over all TPW * KS threads.
template <int ROWS, int SFF, int TPW>
SYCL_ESIMD_FUNCTION inline void shexp_down_rows(const uint32_t* qp, const uint16_t* up, const float* dr,
                                                const float* act, const int8_t* signs, const float* x,
                                                const float* wg_gate, float* dst, int first, int tile, int lid) {
    constexpr auto al = es::properties{es::alignment<16>};
    constexpr int NT = 16, KS = SFF / 64, WG = TPW * KS, BLKS = SFF / 128, E = 2048;
    constexpr uint32_t ACT = ROWS * 16 * 4, RED = ACT + ROWS * SFF * 4;
    const int lt = lid / KS, ks = lid % KS, n0 = (tile * TPW + lt) * NT;
    const es::simd<uint16_t, NT> uw = es::block_load<uint16_t, NT>(up + size_t(ks) * E + n0);
    es::simd<uint32_t, NT> qw[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) qw[r] = es::block_load<uint32_t, NT>(qp + size_t(ks * 8 + r) * E + n0);
    for (int p = lid; p < 16; p += WG) {
        const es::simd<float, 64> w0 = es::block_load<float, 64>(wg_gate + p * 128, al);
        const es::simd<float, 64> w1 = es::block_load<float, 64>(wg_gate + p * 128 + 64, al);
        #pragma unroll
        for (int m = 0; m < ROWS; ++m) {
            const float* xm = x + size_t(first + m) * E + p * 128;
            const es::simd<float, 64> v = es::block_load<float, 64>(xm, al) * w0 + es::block_load<float, 64>(xm + 64, al) * w1;
            es::slm_scalar_store<float>(uint32_t((m * 16 + p) * 4), es::reduce<float>(v, std::plus<>{}));
        }
    }
    for (int i = lid; i < BLKS * ROWS; i += WG) {
        const int m = i / BLKS, k0 = (i % BLKS) * 128;
        const es::simd<int8_t, 128> s8 = es::block_load<int8_t, 128>(signs + k0);
        es::simd<float, 128> v = es::block_load<float, 128>(act + size_t(first + m) * SFF + k0, al);
        b70::detail::fwht_inplace_esimd<128>(v, s8);
        es::slm_block_store<float, 128>(ACT + uint32_t((m * SFF + k0) * 4), v);
    }
    es::barrier();
    es::simd<float, NT> acc[ROWS];
    #pragma unroll
    for (int m = 0; m < ROWS; ++m) acc[m] = 0.0f;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const es::simd<float, NT> ug = es::simd<float, NT>((uw >> uint16_t(4 * g)) & uint16_t(0xFu)) + 1.0f;
        es::simd<float, 16> xv[ROWS];
        float sx[ROWS];
        es::simd<float, NT> ga[ROWS];
        #pragma unroll
        for (int m = 0; m < ROWS; ++m) {
            xv[m] = es::slm_block_load<float, 16>(ACT + uint32_t((m * SFF + ks * 64 + g * 16) * 4));
            sx[m] = es::reduce<float>(xv[m], std::plus<>{});
            ga[m] = 0.0f;
        }
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            es::simd<uint32_t, NT> lo4 = qw[2 * g + sub] & 0x0F0F0F0Fu;
            es::simd<uint32_t, NT> hi4 = (qw[2 * g + sub] >> 4u) & 0x0F0F0F0Fu;
            auto lb = lo4.template bit_cast_view<uint8_t>();
            auto hb = hi4.template bit_cast_view<uint8_t>();
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                const es::simd<float, NT> ql = es::simd<float, NT>(lb.template select<NT, 4>(b));
                const es::simd<float, NT> qh = es::simd<float, NT>(hb.template select<NT, 4>(b));
                #pragma unroll
                for (int m = 0; m < ROWS; ++m) {
                    ga[m] += ql * float(xv[m][sub * 8 + b]);
                    ga[m] += qh * float(xv[m][sub * 8 + 4 + b]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < ROWS; ++m) acc[m] += (ga[m] - 8.0f * sx[m]) * ug;
    }
    #pragma unroll
    for (int m = 0; m < ROWS; ++m) es::slm_block_store<float, NT>(RED + uint32_t((lid * ROWS + m) * NT * 4), acc[m]);
    es::barrier();
    if (ks != 0) return;
    for (int t = 1; t < KS; ++t)
        #pragma unroll
        for (int m = 0; m < ROWS; ++m)
            acc[m] += es::slm_block_load<float, NT>(RED + uint32_t(((lid + t) * ROWS + m) * NT * 4));
    const es::simd<float, NT> dv = es::block_load<float, NT>(dr + n0);
    #pragma unroll
    for (int m = 0; m < ROWS; ++m) {
        const es::simd<float, 16> dp = es::slm_block_load<float, 16>(uint32_t(m * 16 * 4));
        const float gate = 1.0f / (1.0f + es::exp(-es::reduce<float>(dp, std::plus<>{})));
        float* out = dst + size_t(first + m) * E + n0;
        const es::simd<float, NT> prev = es::block_load<float, NT>(out);
        es::block_store<float, NT>(out, prev + (acc[m] * dv) * gate);
    }
}

template <int M, int G, int SFF, int TPW>
struct ShexpDownKernel {
    static constexpr int R0 = rows_of<M>(G, 0), R1 = M - R0, WG = TPW * (SFF / 64);
    static_assert(M >= G && (G == 1 || G == 2) && 128 % TPW == 0);
    const uint32_t* qp; const uint16_t* up; const float *dr, *act; const int8_t* signs; const float *x, *gate; float* dst;
    auto get(ex::properties_tag) const { return ex::properties{sycl::ext::intel::experimental::grf_size<128>}; }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init(uint32_t(R0 * (16 + SFF + WG * 16) * sizeof(float)));
        const int wg = int(it.get_group(0)), lid = int(it.get_local_id(0));
        if (wg % G == 0) shexp_down_rows<R0, SFF, TPW>(qp, up, dr, act, signs, x, gate, dst, 0, wg / G, lid);
        else if constexpr (G == 2)
            shexp_down_rows<R1, SFF, TPW>(qp, up, dr, act, signs, x, gate, dst, R0, wg / G, lid);
    }
};

template <int M, int G, int SFF, int TPW>
inline sycl::event launch_shexp_down(sycl::queue& q, const uint8_t* w, const float* act, const int8_t* signs,
                                     const float* x, const float* gate, float* dst) {
    using K = ShexpDownKernel<M, G, SFF, TPW>;
    return q.parallel_for(sycl::nd_range<1>(size_t(128 / TPW) * G * K::WG, K::WG),
        K{reinterpret_cast<const uint32_t*>(w), reinterpret_cast<const uint16_t*>(w + b70::xebit4_u_offset(2048, SFF)),
          reinterpret_cast<const float*>(w + b70::xebit4_d_offset(2048, SFF)), act, signs, x, gate, dst});
}

// ---- 3. Dense XeBit4 projections: GDN Q/K/V/Z, GDN out, QSA Q+K+V, QSA gate + out ------------------------------
// Per output column the live kernels fix KL partial sums over the 64-K units and one addition tree; the tile width (NT),
// the row split (G) and the load order are free, so only those change. What pays: 64 inputs per load, weight loads that
// skip L1, and one thread per output row in the final sum. AHEAD also fetches the next unit's first words early.
enum class Tree { seq, pair, quad };   // KL = 4 ascending; KL = 16: (p + p+8) ascending; KL = 16: 4 x 4

struct XbTile { const uint32_t* qp; const uint16_t* up; const float* dr; float* y; int n, n0; };

template <int NT, class T>
ESIMD_INLINE es::simd<T, NT> xb_load(const T* p) SYCL_ESIMD_FUNCTION {
    return es::block_load<T, NT>(p, es::properties{es::cache_hint_L1<es::cache_hint::uncached>,
                                                   es::cache_hint_L2<es::cache_hint::cached>});
}

template <int ROWS, int NT, int KL, Tree TR, bool ADD0, bool AHEAD>
ESIMD_INLINE void xb_dense_rows(const XbTile& t, const float* x, int K, int first, uint32_t part, int ks, float zero) SYCL_ESIMD_FUNCTION {
    const int units = K / 64;
    const uint32_t row_b = KL * NT * 4;
    const size_t n = size_t(t.n);
    const uint32_t* qp = t.qp + t.n0;
    const uint16_t* up = t.up + t.n0;
    es::simd<float, NT> acc[ROWS];
    #pragma unroll
    for (int m = 0; m < ROWS; ++m) acc[m] = 0.0f;
    es::simd<uint32_t, NT> qw0, qw1;
    es::simd<uint16_t, NT> uw;
    if constexpr (AHEAD) {
        uw = xb_load<NT>(up + size_t(ks) * n);
        qw0 = xb_load<NT>(qp + size_t(ks * 8) * n);
        qw1 = xb_load<NT>(qp + size_t(ks * 8 + 1) * n);
    }
    for (int ur = ks; ur < units; ur += KL) {
        const int r_ur = ur * 8;
        if constexpr (!AHEAD) {
            uw = xb_load<NT>(up + size_t(ur) * n);
            qw0 = xb_load<NT>(qp + size_t(r_ur) * n);
            qw1 = xb_load<NT>(qp + size_t(r_ur + 1) * n);
        }
        es::simd<float, 64> xu[ROWS];
        #pragma unroll
        for (int m = 0; m < ROWS; ++m) xu[m] = es::block_load<float, 64>(x + size_t(first + m) * K + ur * 64);
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const es::simd<float, NT> ug = es::simd<float, NT>((uw >> uint16_t(4 * g)) & uint16_t(0xFu)) + 1.0f;
            es::simd<float, 16> xv[ROWS];
            float sx[ROWS];
            #pragma unroll
            for (int m = 0; m < ROWS; ++m) {
                xv[m] = xu[m].template select<16, 1>(g * 16);
                sx[m] = es::reduce<float>(xv[m], std::plus<>{});
            }
            es::simd<uint32_t, NT> n0 = 0u, n1 = 0u;
            if (g < 3) {
                n0 = xb_load<NT>(qp + size_t(r_ur + 2 * g + 2) * n);
                n1 = xb_load<NT>(qp + size_t(r_ur + 2 * g + 3) * n);
            } else if constexpr (AHEAD) if (ur + KL < units) {
                uw = xb_load<NT>(up + size_t(ur + KL) * n);
                n0 = xb_load<NT>(qp + size_t(r_ur + 8 * KL) * n);
                n1 = xb_load<NT>(qp + size_t(r_ur + 8 * KL + 1) * n);
            }
            es::simd<float, NT> ga[ROWS];
            #pragma unroll
            for (int m = 0; m < ROWS; ++m) ga[m] = 0.0f;
            const auto half = [&](es::simd<uint32_t, NT>& w, auto off) SYCL_ESIMD_FUNCTION {
                constexpr int o = decltype(off)::value;
                es::simd<uint32_t, NT> lo4 = w & 0x0F0F0F0Fu;
                es::simd<uint32_t, NT> hi4 = (w >> 4u) & 0x0F0F0F0Fu;
                auto lb = lo4.template bit_cast_view<uint8_t>();
                auto hb = hi4.template bit_cast_view<uint8_t>();
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const es::simd<float, NT> ql = es::simd<float, NT>(lb.template select<NT, 4>(b));
                    const es::simd<float, NT> qh = es::simd<float, NT>(hb.template select<NT, 4>(b));
                    #pragma unroll
                    for (int m = 0; m < ROWS; ++m) {
                        ga[m] += ql * float(xv[m][o + b]);
                        ga[m] += qh * float(xv[m][o + 4 + b]);
                    }
                }
            };
            half(qw0, std::integral_constant<int, 0>{});
            half(qw1, std::integral_constant<int, 8>{});
            #pragma unroll
            for (int m = 0; m < ROWS; ++m) acc[m] += (ga[m] - 8.0f * sx[m]) * ug;
            qw0 = n0;
            qw1 = n1;
        }
    }
    #pragma unroll
    for (int m = 0; m < ROWS; ++m) es::slm_block_store<float, NT>(part + m * row_b + ks * NT * 4, acc[m]);
    es::barrier();
    if (ks >= ROWS) return;
    const es::simd<float, NT> dv = es::block_load<float, NT>(t.dr + t.n0);
    for (int m = ks; m < ROWS; m += KL) {          // one thread per output row
        const auto part_at = [&](int j) SYCL_ESIMD_FUNCTION { return es::slm_block_load<float, NT>(part + m * row_b + j * NT * 4); };
        es::simd<float, NT> s;
        #pragma unroll
        for (int i = 0; i < (TR == Tree::seq ? KL : TR == Tree::pair ? 8 : 4); ++i) {
            es::simd<float, NT> v;
            if constexpr (TR == Tree::seq) v = part_at(i);
            else if constexpr (TR == Tree::pair) v = part_at(i) + part_at(i + 8);
            else v = ((part_at(4 * i) + part_at(4 * i + 1)) + part_at(4 * i + 2)) + part_at(4 * i + 3);
            if (i == 0) s = v;
            else        s += v;
        }
        // The live kernel adds a run-time zero bias (-0 becomes +0); a literal 0.0f would be folded away.
        if constexpr (ADD0) s = s * dv + es::simd<float, NT>(zero);
        else                s = s * dv;
        es::block_store<float, NT>(t.y + size_t(first + m) * t.n + t.n0, s);
    }
}

struct XbMat { const uint32_t* qp; const uint16_t* up; const float* dr; float* y; int n; };
inline XbMat xb_mat(const uint8_t* w, float* y, int n, int k) {
    return {reinterpret_cast<const uint32_t*>(w), reinterpret_cast<const uint16_t*>(w + b70::xebit4_u_offset(n, k)),
            reinterpret_cast<const float*>(w + b70::xebit4_d_offset(n, k)), y, n};
}

// SEG = 3: Q, K and V tiles in one launch.
template <int M, int G, int NT, int KL, int TPW, Tree TR, bool ADD0, bool AHEAD, int SEG = 1>
struct XbDenseKernel {
    static constexpr int R0 = rows_of<M>(G, 0), R1 = M - R0, WG = TPW * KL;
    static constexpr uint32_t SLM = uint32_t(R0 * 4 * TPW * KL * NT);
    static_assert(M >= G && (G == 1 || G == 2) && (KL == 16 || TR == Tree::seq));
    XbMat a, b, c;
    const float* x;
    int K;
    float zero;
    auto get(ex::properties_tag) const { return ex::properties{sycl::ext::intel::experimental::grf_size<128>}; }
    template <int ROWS> ESIMD_INLINE void rows(int first, int tile, int lid) const SYCL_ESIMD_FUNCTION {
        XbTile t;
        const int ta = a.n / NT, tb = ta + b.n / NT;
        if (SEG == 1 || tile < ta) t = {a.qp, a.up, a.dr, a.y, a.n, tile * NT};
        else if (tile < tb)        t = {b.qp, b.up, b.dr, b.y, b.n, (tile - ta) * NT};
        else                       t = {c.qp, c.up, c.dr, c.y, c.n, (tile - tb) * NT};
        const uint32_t part = uint32_t(lid / KL * ROWS * KL * NT * 4);
        xb_dense_rows<ROWS, NT, KL, TR, ADD0, AHEAD>(t, x, K, first, part, lid % KL, zero);
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init(SLM);
        const int wg = int(it.get_group(0)), lid = int(it.get_local_id(0)), tile = wg / G * TPW + lid / KL;
        if (wg % G == 0) rows<R0>(0, tile, lid);
        else if constexpr (G == 2) rows<R1>(R0, tile, lid);
    }
};

template <int M, int G, int NT, int KL, int TPW, Tree TR, bool ADD0, bool AHEAD, int SEG = 1>
inline sycl::event launch_xb_dense(sycl::queue& q, XbMat a, XbMat b, XbMat c, const float* x, int K) {
    using Kn = XbDenseKernel<M, G, NT, KL, TPW, TR, ADD0, AHEAD, SEG>;
    const int tiles = (a.n + (SEG == 3 ? b.n + c.n : 0)) / NT;
    return q.parallel_for(sycl::nd_range<1>(size_t(tiles / TPW) * G * Kn::WG, Kn::WG), Kn{a, b, c, x, K, 0.0f});
}

// ---- Runtime dispatch. false = nothing launched, the caller runs the original path. ------------------------------
template <class F> inline void with_rows(int m, F&& f) {
    switch (m) {
        case 1: f(std::integral_constant<int, 1>{}); break;
        case 2: f(std::integral_constant<int, 2>{}); break;
        case 3: f(std::integral_constant<int, 3>{}); break;
        case 4: f(std::integral_constant<int, 4>{}); break;
        case 5: f(std::integral_constant<int, 5>{}); break;
        case 6: f(std::integral_constant<int, 6>{}); break;
        case 7: f(std::integral_constant<int, 7>{}); break;
        default: f(std::integral_constant<int, 8>{}); break;
    }
}
template <class... P> inline bool aligned16(const P*... p) {
    return ((p && (reinterpret_cast<uintptr_t>(p) & 15u) == 0) && ...);
}
// The old-driver multi-GPU mode (work-groups capped at 8 threads, KS = 8 gate/up order) keeps its own kernels.
inline bool usable(const sycl::queue& q, int m) {
    return enabled() && m >= 1 && m <= 8 && q.is_in_order() && !b70::xebit4_is_multi_gpu();
}

// HC up into cur (M x 2048) and its rotation into the pool's FP32 buffer, as launch_xebit4_hc_up_pre_mean_fwht_q8p.
inline bool try_hc_up_fwht(sycl::queue& q, const uint8_t* w, const float* lo, const float* xn, float* cur,
                           int e, int m, int had_seed) {
    static const int fuse = env_int("B70_XEBIT4_FUSE_HC_FWHT", -1);
    if (m != 5 || !usable(q, m) || e != 2048 || (fuse >= 0 && fuse < 2) || !aligned16(w, lo, xn, cur)) return false;
    auto& pool = b70::xebit4_scratch_pool();
    const int8_t* signs = pool.get_signs(q, had_seed, e);
    b70::prof_emit(launch_hc_up_fwht_m5(q, w, lo, xn, signs, cur, pool.acquire_rot_f32(q, size_t(m) * e)));
    return true;
}

// Shared-expert gate + up + SwiGLU on the FP32 rotation left by the routed gate/up: the production kernel's KS = 16
// order with rows spread over work-groups. Widths without a measured gain return false.
inline bool try_shexp_gate_up(sycl::queue& q, const uint8_t* w, float* act, int sff, int k, int m) {
    if (!usable(q, m) || k != 2048 || m < 2 || (sff != 128 && sff != 256 && sff != 512)) return false;
    if (sff == 512 && m >= 5 && m <= 7) return false;
    const float* rot = b70::xebit4_scratch_pool().acquire_rot_f32(q, size_t(m) * k);
    const auto go = [&](auto r) {
        constexpr int R = decltype(r)::value;
        b70::prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(sff / 16) * (m / R) * 16, 16),
            b70::ShexpGateUpSwigluXeBit4EsimdKernel<R, 16, 16, true, true>{
                reinterpret_cast<const uint32_t*>(w), reinterpret_cast<const uint16_t*>(w + b70::xebit4_u_offset(2 * sff, k)),
                reinterpret_cast<const float*>(w + b70::xebit4_d_offset(2 * sff, k)), rot, act, sff, k, k / 64}));
    };
    if (sff == 512 && m == 8) go(std::integral_constant<int, 2>{});
    else go(std::integral_constant<int, 1>{});
    return true;
}

inline bool try_shexp_down(sycl::queue& q, const uint8_t* w, const float* act, const float* x, const float* gate,
                           float* dst, int e, int sff, int m) {
    if (!usable(q, m) || e != 2048 || (sff != 128 && sff != 256 && sff != 512) || !aligned16(act, x, gate)) return false;
    const auto meta = b70::XeBit4MetaRegistry::instance().get(w, sff);
    if (meta.had_block != 128) return false;
    const int8_t* signs = b70::xebit4_scratch_pool().get_signs(
        q, meta.had_seed, meta.had_k_global > 0 ? meta.had_k_global : sff) + meta.had_k_off;
    const auto go = [&](auto sf) {
        constexpr int SFF = decltype(sf)::value;
        with_rows(m, [&](auto mt) {
            constexpr int M = decltype(mt)::value, G = M <= (SFF == 512 ? 3 : 1) ? 1 : 2;
            b70::prof_emit(launch_shexp_down<M, G, SFF, 1024 / SFF>(q, w, act, signs, x, gate, dst));
        });
    };
    if (sff == 128) go(std::integral_constant<int, 128>{});
    else if (sff == 256) go(std::integral_constant<int, 256>{});
    else if (sff == 512) go(std::integral_constant<int, 512>{});
    else return false;
    return true;
}

// The dense projections below replace the M = 1..7 / verify kernels only (never
// the M >= 8 XMX prefill path). Only shapes and widths with a measured gain on both drivers are listed.
template <class F> inline bool with_wide_rows(int m, F&& f) {
    if (m < 3 || m > 8) return false;
    with_rows(m, [&](auto mt) { if constexpr (decltype(mt)::value >= 3) f(mt); });
    return true;
}

// Rotated cur rows in the pool's FP32 scratch, as launch_xebit4_gemm makes them; reuse = the producer already did.
inline const float* rotated_cur(sycl::queue& q, const uint8_t* w, const float* cur, int k, int m, bool reuse) {
    auto& pool = b70::xebit4_scratch_pool();
    float* x = pool.acquire_rot_f32(q, size_t(m) * k);
    if (!reuse) b70::launch_xebit4_fwht_f32(q, pool, b70::kernel_plan::xebit4_plan(), cur, x, m, k, b70::XeBit4MetaRegistry::instance().get(w, k));
    return x;
}

// GDN Q/K/V/Z: N = 6144 (2 cards), 3072 (4 cards). N = 12288 already runs at memory speed.
inline bool try_gdn_qkv(sycl::queue& q, const uint8_t* w, const float* cur, float* y, int n, int k, int m, bool reuse) {
    if (!usable(q, m) || k != 2048 || !aligned16(w, cur, y) || !((n == 6144 && m >= 3) || (n == 3072 && m >= 7))) return false;
    const float* rot = rotated_cur(q, w, cur, k, m, reuse);
    const XbMat a = xb_mat(w, y, n, k);
    return with_wide_rows(m, [&](auto mt) {
        constexpr int M = decltype(mt)::value;
        if (n == 6144) {
            constexpr bool split = M == 3 || M >= 7;
            b70::prof_emit(launch_xb_dense<M, split ? 2 : 1, split ? 32 : 16, 4, 4, Tree::seq, true, true>(q, a, a, a, rot, k));
        } else if constexpr (M >= 7) {
            b70::prof_emit(launch_xb_dense<M, 1, 32, 16, 1, Tree::pair, true, true>(q, a, a, a, rot, k));
        }
    });
}

// GDN out and QSA out: N = 2048, K = 4096 / 2048 / 1024.
// after_gate = QSA: the unchanged gate launch before it leaves a few widths below 1.10x for the pair.
inline bool try_out(sycl::queue& q, const uint8_t* w, const float* rot, float* y, int n, int k, int m, bool after_gate) {
    if (after_gate && ((k == 1024 && (m == 6 || m == 7)) || (k == 2048 && m == 6) || (k == 4096 && m == 5))) return false;
    if (!usable(q, m) || n != 2048 || (k != 4096 && k != 2048 && k != 1024) || m < 4 || (m == 5 && k != 4096) ||
        !aligned16(w, rot, y)) return false;
    const XbMat a = xb_mat(w, y, n, k);
    return with_wide_rows(m, [&](auto mt) {
        constexpr int M = decltype(mt)::value;
        if constexpr (M == 6 || M == 8) if (k == 1024) {
            b70::prof_emit(launch_xb_dense<M, 1, 32, 16, 1, Tree::pair, true, false>(q, a, a, a, rot, k));
            return;
        }
        if constexpr (M >= 4) b70::prof_emit(launch_xb_dense<M, 1, 32, 16, 1, Tree::pair, true, true>(q, a, a, a, rot, k));
    });
}

// QSA Q + K + V in one launch, 4 x 4 addition tree of the live fused kernel.
inline bool try_qsa_qkv(sycl::queue& q, const uint8_t* wq, float* yq, int nq, const uint8_t* wk, float* yk, int nk,
                        const uint8_t* wv, float* yv, int nv, const float* cur, int k, int m, bool reuse) {
    const bool shape = (nq == 8192 && nk == 512 && m >= 7) || (nq == 4096 && nk == 256 && m >= 6);
    if (!usable(q, m) || k != 2048 || nv != nk || !shape || !aligned16(wq, wk, wv, yq, yk, yv, cur)) return false;
    const float* rot = rotated_cur(q, wq, cur, k, m, reuse);
    return with_wide_rows(m, [&](auto mt) {
        constexpr int M = decltype(mt)::value;
        if constexpr (M >= 6)
            b70::prof_emit(launch_xb_dense<M, 1, 32, 16, 1, Tree::quad, false, false, 3>(
                q, xb_mat(wq, yq, nq, k), xb_mat(wk, yk, nk, k), xb_mat(wv, yv, nv, k), rot, k));
    });
}
} // namespace b70::qwen4_m8
