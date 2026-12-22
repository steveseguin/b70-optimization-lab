#pragma once
#include "device.hpp"
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#ifndef B70_XE_LPG
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>

namespace b70::detail {
// Defined in xe2_xebit4.hpp.
template <int BLOCK>
SYCL_ESIMD_FUNCTION inline void fwht_inplace_esimd(
    sycl::ext::intel::esimd::simd<float, BLOCK>& v,
    const sycl::ext::intel::esimd::simd<int8_t, BLOCK>& s8);
}
#endif

namespace b70::qwen4_wide {

// Q8_0_P [beta; alpha], 32 heads, K=2048. Give each tile of tokens its
// own workgroup while keeping the original two 64-element passes per SG.
struct WideBetaAlpha {
    static constexpr int Rows = 16;
    const uint8_t* weights;
    const float *x, *dt, *a;
    float *beta, *g;
    int rows;
    sycl::local_accessor<float, 1> sums;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id(), s = sg.get_group_linear_id();
        const int row = it.get_group(0) % 64, first = (it.get_group(0) / 64) * Rows;
        const auto* scales = reinterpret_cast<const sycl::half*>(weights + 64 * 2048);
        float acc[Rows] = {};
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int k = s * 128 + i * 64 + lane * 4;
            const auto w = reinterpret_cast<const sycl::vec<int8_t, 4>*>(weights + row * 2048 + k)->convert<float>();
            const float d = scales[row * 64 + k / 32];
            #pragma unroll
            for (int m = 0; m < Rows; ++m) {
                const int token = sycl::min(first + m, rows - 1);
                const auto v = *reinterpret_cast<const sycl::float4*>(x + token * 2048 + k);
                acc[m] = mac(acc[m], d, mac(mac(mac(w[0] * v[0], w[1], v[1]), w[2], v[2]), w[3], v[3]));
            }
        }
        #pragma unroll
        for (int m = 0; m < Rows; ++m) {
            const float sum = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
            if (lane == 0) sums[m * 16 + s] = sum;
        }
        it.barrier(sycl::access::fence_space::local_space);
        if (first + s >= rows) return;
        const float total = sycl::reduce_over_group(sg, sums[s * 16 + lane], sycl::plus<float>());
        if (lane == 0) {
            const int h = row % 32, out = (first + s) * 32 + h;
            if (row < 32) beta[out] = 1.f / (1.f + sycl::exp(-total));
            else {
                const float z = total + dt[h];
                g[out] = (z > 20.f ? z : sycl::log1p(sycl::exp(z))) * a[h];
            }
        }
    }
};

inline void launch_wide_ba(sycl::queue& q, const uint8_t* weights, const float* x,
                           const float* dt, const float* a, float* beta, float* g, int rows) {
    constexpr int Rows = WideBetaAlpha::Rows;
    const size_t groups = 64 * ((rows + Rows - 1) / Rows);
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sums(Rows * 16, h);
        h.parallel_for(sycl::nd_range<1>(groups * 256, 256),
                       WideBetaAlpha{weights, x, dt, a, beta, g, rows, sums});
    }));
}

// Exactly two BF16x8 products per lane, with the same FMA chain and
// 8-subgroup reduction as launch_gemv_kpar_typed<GGML_BF16,8,...>.
struct WideRouter {
    static constexpr int Rows = 8;
    const uint16_t* weights;
    const float* x;
    float* logits;
    int rows;
    sycl::local_accessor<float, 1> sums;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id(), s = sg.get_group_linear_id();
        const int row = it.get_group(0) % 256, first = (it.get_group(0) / 256) * Rows;
        float acc[Rows] = {};
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int k = i * 1024 + (s * 16 + lane) * 8;
            const auto w = *reinterpret_cast<const sycl::ushort8*>(weights + row * 2048 + k);
            #pragma unroll
            for (int m = 0; m < Rows; ++m) {
                const int token = sycl::min(first + m, rows - 1);
                const auto* src = reinterpret_cast<const sycl::float4*>(x + token * 2048 + k);
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    acc[m] = mac(acc[m], bf16_bits_to_f32(w[j]), src[j / 4][j % 4]);
            }
        }
        #pragma unroll
        for (int m = 0; m < Rows; ++m) {
            const float sum = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
            if (lane == 0) sums[m * 8 + s] = sum;
        }
        it.barrier(sycl::access::fence_space::local_space);
        if (first + s >= rows) return;
        const float part = lane < 8 ? sums[s * 8 + lane] : 0.f;
        const float total = sycl::reduce_over_group(sg, part, sycl::plus<float>());
        if (lane == 0) logits[(first + s) * 256 + row] = total + 0.f;
    }
};

inline void launch_router_logits(sycl::queue& q, const uint8_t* weights, const float* x,
                                 float* logits, int rows) {
    constexpr int Rows = WideRouter::Rows;
    const size_t groups = 256 * ((rows + Rows - 1) / Rows);
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sums(Rows * 8, h);
        h.parallel_for(sycl::nd_range<1>(groups * 128, 128),
                       WideRouter{reinterpret_cast<const uint16_t*>(weights), x, logits, rows, sums});
    }));
}

// One SG per token. Reduce each contiguous group of 16 first, then the
// 16 partials in lane order. Select on rounded probabilities, including ties.
template<int K>
struct WideTopK {
    static_assert(K == 6 || K == 8);
    const float* logits;
    int32_t* ids;
    float* weights;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id(), m = it.get_group(0);
        float p[16], mx = -1e38f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            p[i] = logits[m * 256 + i * 16 + lane];
            mx = sycl::max(mx, p[i]);
        }
        mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
        float partial = 0;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            p[i] = sycl::exp(p[i] - mx);
            const float v = sycl::reduce_over_group(sg, p[i], sycl::plus<float>());
            if (lane == i) partial = v;
        }
        const float denom = sycl::reduce_over_group(sg, partial, sycl::plus<float>());
        const float inv = denom > 0.f ? 1.f / denom : 0.f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) p[i] *= inv;
        float sum = 0, selected = 0;
        int id = 0;
        for (int j = 0; j < K; ++j) {
            float best = p[0];
            #pragma unroll
            for (int i = 1; i < 16; ++i) best = sycl::max(best, p[i]);
            best = sycl::reduce_over_group(sg, best, sycl::maximum<float>());
            int cand = 256;
            #pragma unroll
            for (int i = 15; i >= 0; --i) if (p[i] == best) cand = i * 16 + lane;
            const int pick = sycl::reduce_over_group(sg, cand, sycl::minimum<int>());
            if (lane == j) { id = pick; selected = best; }
            sum += best;
            #pragma unroll
            for (int i = 0; i < 16; ++i) if (pick == i * 16 + lane) p[i] = -1e38f;
        }
        if (lane < K) {
            ids[m * K + lane] = id;
            weights[m * K + lane] = selected * (1.f / (sum + 1e-20f));
        }
    }
};

using WideTop6 = WideTopK<6>;
using WideTop8 = WideTopK<8>;

#ifndef B70_XE_LPG
// One 8x16 or 16x16 output tile per group. The eight original 1024-wide K splits
// meet in local memory, so the SiLU, inject and FP16 pack need no second
// launch. Input and output planes must be disjoint across workgroups.
template<int Rows>
struct WideHcFused {
    static_assert(Rows == 8 || Rows == 16);
    const uint8_t* weights;
    const sycl::half* packed;
    float *lo, *inject;
    sycl::half* up;
    sycl::local_accessor<float, 1> sums;
    int rows;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        namespace jm = sycl::ext::oneapi::experimental::matrix;
        using H = sycl::half;
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id(), split = sg.get_group_linear_id();
        const int id = it.get_group(0);
        const int col = id % 17 * 16 + lane, first = (id / 17) * Rows;
        // Keep all lanes active through DPAS and the barrier, including
        // the last tile with just four valid inject columns.
        const int wrow = sycl::min(col, 259);
        const auto* scales = reinterpret_cast<const H*>(weights + 260 * 8192);
        jm::joint_matrix<sycl::sub_group, H, jm::use::a, 8, 16, jm::layout::row_major> a, a1;
        jm::joint_matrix<sycl::sub_group, H, jm::use::b, 16, 16, jm::layout::ext_intel_packed> b;
        jm::joint_matrix<sycl::sub_group, float, jm::use::accumulator, 8, 16> acc, acc1;
        if constexpr (Rows == 16) jm::joint_matrix_fill(sg, acc1, 0.f);
        jm::joint_matrix_fill(sg, acc, 0.f);
        jm::joint_matrix_fill(sg, b, H(0));
        #pragma unroll 4
        for (int t = 0; t < 64; ++t) {
            const int k = split * 1024 + t * 16;
            const H scale = scales[wrow * 256 + k / 32];
            const auto w = *reinterpret_cast<const sycl::vec<int8_t, 16>*>(weights + wrow * 8192 + k);
            int j = 0;
            jm::joint_matrix_apply(sg, b, [&](H& x) { x = H(w[j++]) * scale; });
            const auto p = sycl::address_space_cast<sycl::access::address_space::global_space,
                sycl::access::decorated::no>(packed + first * 8192 + k);
            jm::joint_matrix_load(sg, a, p, 8192);
            if constexpr (Rows == 16) jm::joint_matrix_load(sg, a1, p + 8 * 8192, 8192);
            jm::joint_matrix_mad(sg, acc, a, b, acc);
            if constexpr (Rows == 16) jm::joint_matrix_mad(sg, acc1, a1, b, acc1);
        }

        float out[Rows];
        int j = 0;
        jm::joint_matrix_apply(sg, acc, [&](float& x) { out[j++] = x; });
        if constexpr (Rows == 16) jm::joint_matrix_apply(sg, acc1, [&](float& x) { out[j++] = x; });
        #pragma unroll
        for (int m = 0; m < Rows; ++m) sums[split * Rows * 16 + m * 16 + lane] = out[m];
        it.barrier(sycl::access::fence_space::local_space);

        // Each SG now owns one or two tokens. Preserve ascending split order.
        for (int t = split; t < Rows; t += 8) {
            const int token = first + t;
            if (token >= rows || col >= 260) return;
            float sum = sums[t * 16 + lane];
            #pragma unroll
            for (int i = 1; i < 8; ++i) sum += sums[i * Rows * 16 + t * 16 + lane];
            const float v = sum * 0.25f;
            if (col < 256) {
                const float val = v / (1.f + sycl::exp(-v));
                lo[token * 256 + col] = val;
                up[token * 256 + col] = H(sycl::clamp(val, -65504.f, 65504.f));
            } else {
                inject[token * 4 + col - 256] = v;
            }
        }
    }
};

template<int Rows>
inline void launch_hc_tile(sycl::queue& q, const uint8_t* w, const sycl::half* x,
                           float* lo, float* inj, sycl::half* up, int rows) {
    const size_t groups = ((rows + Rows - 1) / Rows) * 17;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sums(8 * Rows * 16, h);
        h.parallel_for(sycl::nd_range<1>(groups * 128, 128), WideHcFused<Rows>{w, x, lo, inj, up, sums, rows});
    }));
}

inline void launch_wide_hc(sycl::queue& q, const uint8_t* w, const sycl::half* x,
                           float* lo, float* inj, sycl::half* up, int rows) {
    // Four 8-row tiles regressed on generic BMG AOT. Reuse weights across
    // two DPAS accumulators in that range. The input has 32 rows of storage.
    if (rows <= 24) launch_hc_tile<8>(q, w, x, lo, inj, up, rows);
    else launch_hc_tile<16>(q, w, x, lo, inj, up, rows);
}
#endif

#ifndef B70_XE_LPG
// Wave-25S: wide decode XMX kernels. One launch reads each Q8_0_P / BF16 weight
// once for all rows. A work-group splits K (or the four HC streams) over its
// threads and meets in SLM; thread t then owns row t. grf_size<128>.
namespace xmx_wide {
namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
using hf = sycl::half;
using bf = sycl::ext::oneapi::bfloat16;

struct Grf128 {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
};

// 16 rows x 16 columns of int8 (4 per dword, transposed) times the row scale, VNNI.
SYCL_ESIMD_FUNCTION inline es::simd<hf, 256> q8p_vnni(es::simd<uint32_t, 64> w, es::simd<hf, 16> d) {
    es::simd<hf, 256> b;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const es::simd<uint32_t, 16> u = w.template select<16, 1>(i * 16);
        b.template select<16, 2>(i * 64 +  0) = es::simd<hf, 16>(es::simd<int8_t, 16>(u & 0xFFu)) * d;
        b.template select<16, 2>(i * 64 +  1) = es::simd<hf, 16>(es::simd<int8_t, 16>((u >> 8) & 0xFFu)) * d;
        b.template select<16, 2>(i * 64 + 32) = es::simd<hf, 16>(es::simd<int8_t, 16>((u >> 16) & 0xFFu)) * d;
        b.template select<16, 2>(i * 64 + 33) = es::simd<hf, 16>(es::simd<int8_t, 16>(u >> 24)) * d;
    }
    return b;
}

SYCL_ESIMD_FUNCTION inline es::simd<uint16_t, 128> bf_round(es::simd<float, 128> f) {
    const es::simd<uint32_t, 128> u = f.template bit_cast_view<uint32_t>();
    return es::simd<uint16_t, 128>((u + 0x7fffu + ((u >> 16u) & 1u)) >> 16u);
}

// SLM [row][split][16]: each thread stores its 8*MT x 16 tile; the row owner adds S partials.
template<int S, int MT>
SYCL_ESIMD_FUNCTION inline void slm_put(es::simd<float, 128> (&acc)[MT], int split, int m0 = 0) {
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int r = 0; r < 8; ++r)
            es::slm_block_store<float, 16>(uint32_t(((m0 + i * 8 + r) * S + split) * 64), acc[i].template select<16, 1>(r * 16));
}
template<int S>
SYCL_ESIMD_FUNCTION inline es::simd<float, 16> slm_sum(int row) {
    static_assert(S == 16 || S == 32);
    es::simd<float, S * 16> v;
    #pragma unroll
    for (int i = 0; i < S / 4; ++i)
        v.template select<64, 1>(i * 64) = es::slm_block_load<float, 64>(uint32_t((row * S + i * 4) * 64));
    if constexpr (S == 32) v.template select<256, 1>(0) += v.template select<256, 1>(256);
    v.template select<128, 1>(0) += v.template select<128, 1>(128);
    v.template select<64, 1>(0) += v.template select<64, 1>(64);
    v.template select<32, 1>(0) += v.template select<32, 1>(32);
    return v.template select<16, 1>(0) + v.template select<16, 1>(16);
}

// hc_down_inject: [260, 8192] Q8_0_P. One group per 16 outputs,
// 16 K splits x WM halves of 16 rows; the halves share the weights through L1.
template<int WM>
struct HcDown : Grf128 {
    const uint8_t* weights; const hf* packed;
    float *lo, *inject; hf* up; int rows;
    HcDown(const uint8_t* w, const hf* p, float* l, float* j, hf* u, int m)
        : weights(w), packed(p), lo(l), inject(j), up(u), rows(m) {}
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int K = 8192, N = 260, MT = 2, S = 16, C = K / S;
        es::slm_init<S * WM * MT * 512>();
        const int col = int(it.get_group(0)) * 16, t = int(it.get_local_id(0));
        const int split = t % S, m0 = t / S * MT * 8, k0 = split * C;
        const auto* w32 = reinterpret_cast<const uint32_t*>(weights);
        const auto* d32 = reinterpret_cast<const uint32_t*>(weights + N * K);
        es::simd<uint32_t, C / 64 * 16> d;
        #pragma unroll
        for (int i = 0; i < C / 64; i += 4)
            d.template select<64, 1>(i * 16) = esx::lsc_load_2d<uint32_t, 4, 16, 1, true, false>(d32, 511, N - 1, 511, k0 / 64 + i, col);
        es::simd<float, 128> acc[MT];
        #pragma unroll
        for (int i = 0; i < MT; ++i) acc[i] = 0.f;
        for (int b = 0; b < C / 32; ++b) {
            const int k = k0 + b * 32;
            es::simd<uint32_t, 128> w = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(w32, K - 1, N - 1, K - 1, k / 4, col);
            const es::simd<uint32_t, 16> dp = d.template select<16, 1>((b >> 1) * 16);
            es::simd<uint16_t, 16> d16 = (dp >> ((b & 1) * 16)) & 0xFFFFu;
            const es::simd<hf, 16> scale = d16.template bit_cast_view<hf>();
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                es::simd<hf, 128> a[MT];
                #pragma unroll
                for (int i = 0; i < MT; ++i) {
                    a[i] = esx::lsc_load_2d<hf, 16, 8, 1, false, false>(packed, K * 2 - 1, rows - 1, K * 2 - 1, k + h * 16, m0 + i * 8);
                }
                const es::simd<hf, 256> bv = q8p_vnni(w.template select<64, 1>(h * 64), scale);
                #pragma unroll
                for (int i = 0; i < MT; ++i) acc[i] = es::xmx::dpas<8, 8, float>(acc[i], bv, a[i]);
            }
        }
        slm_put<S, MT>(acc, split, m0);
        es::barrier();
        if (t >= rows) return;
        es::simd<float, 16> v = slm_sum<S>(t) * 0.25f;
        if (col < 256) {
            const es::simd<float, 16> y = v / (1.f + es::exp(-v));
            es::block_store<float, 16>(lo + t * 256 + col, y);
            const es::simd<hf, 16> yh = es::min<float>(es::max<float>(y, -65504.f), 65504.f);
            es::block_store<hf, 16>(up + t * 256 + col, yh, es::properties{es::alignment<16>});
        } else {
            es::block_store<float, 4>(inject + t * 4, v.template select<4, 1>(0));
        }
    }
};
// rows <= 32. Every row runs the same arithmetic at any width.
inline void launch_hc_down(sycl::queue& q, const uint8_t* w, const hf* p, float* lo, float* inj, hf* up, int rows) {
    if (rows <= 16) prof_emit(q.parallel_for(sycl::nd_range<1>(17 * 16, 16), HcDown<1>(w, p, lo, inj, up, rows)));
    else prof_emit(q.parallel_for(sycl::nd_range<1>(17 * 32, 32), HcDown<2>(w, p, lo, inj, up, rows)));
}

// hc_up [8192, 256] Q8_0_P + sigmoid gate + mean of the four streams + signed FWHT-128.
// One group per 128 output columns and MT * 8 rows, 4 streams x 8 tiles = 32 threads.
// Same K order, sigmoid and stream order as the two launches it replaces.
template<int MT>
struct HcUpMean : Grf128 {
    const uint8_t* weights; const hf* lo; const float* xn; const int8_t* signs;
    float* cur; hf* rot; int rows;
    HcUpMean(const uint8_t* w, const hf* l, const float* x, const int8_t* s, float* c, hf* r, int m)
        : weights(w), lo(l), xn(x), signs(s), cur(c), rot(r), rows(m) {}
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int E = 2048, N = 8192, K = 256;
        es::slm_init<32 * MT * 512>();
        const int g = int(it.get_group(0)), base = g % 16 * 128, t = int(it.get_local_id(0));
        const int m0 = g / 16 * MT * 8, s = t >> 3, c = (t & 7) * 16, n = s * E + base + c;
        const auto* w32 = reinterpret_cast<const uint32_t*>(weights);
        const auto* d32 = reinterpret_cast<const uint32_t*>(weights + N * K);
        es::simd<uint32_t, 64> d = esx::lsc_load_2d<uint32_t, 4, 16, 1, true, false>(d32, 15, N - 1, 15, 0, n);
        es::simd<float, 128> acc[MT];
        #pragma unroll
        for (int i = 0; i < MT; ++i) acc[i] = 0.f;
        for (int b = 0; b < 8; ++b) {
            es::simd<uint32_t, 128> w = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(w32, K - 1, N - 1, K - 1, b * 8, n);
            const es::simd<uint32_t, 16> dp = d.template select<16, 1>((b >> 1) * 16);
            es::simd<uint16_t, 16> d16 = (dp >> ((b & 1) * 16)) & 0xFFFFu;
            const es::simd<hf, 16> scale = d16.template bit_cast_view<hf>();
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                es::simd<hf, 128> a[MT];
                #pragma unroll
                for (int i = 0; i < MT; ++i)
                    a[i] = esx::lsc_load_2d<hf, 16, 8, 1, false, false>(lo, K * 2 - 1, rows - 1, K * 2 - 1, b * 32 + h * 16, m0 + i * 8);
                const es::simd<hf, 256> bv = q8p_vnni(w.template select<64, 1>(h * 64), scale);
                #pragma unroll
                for (int i = 0; i < MT; ++i) acc[i] = es::xmx::dpas<8, 8, float>(acc[i], bv, a[i]);
            }
        }
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            es::simd<float, 128> v = esx::lsc_load_2d<float, 16, 8, 1, false, false>(xn, N * 4 - 1, rows - 1, N * 4 - 1, n, m0 + i * 8);
            const es::simd<float, 128> g = es::inv(es::simd<float, 128>(1.f + es::exp(-acc[i])));
            v *= g;
            #pragma unroll
            for (int r = 0; r < 8; ++r)
                es::slm_block_store<float, 16>(uint32_t((((i * 8 + r) * 4 + s) * 128 + c) * 4), v.template select<16, 1>(r * 16));
        }
        es::barrier();
        constexpr auto al = es::properties{es::alignment<16>};
        // MT = 1 covers rows 0..15; the next eight threads clear padding rows 16..31.
        if (t >= MT * 8) {
            if (MT == 1 && t < 16 && rot)
                es::block_store<hf, 128>(rot + (m0 + 8 + t) * E + base, es::simd<hf, 128>(hf(0)), al);
            return;
        }
        const int row = m0 + t;
        if (row < rows) {
            es::simd<float, 128> sum = 0.f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                es::simd<float, 128> v;
                v.template select<64, 1>(0) = es::slm_block_load<float, 64>(uint32_t((t * 4 + j) * 512));
                v.template select<64, 1>(64) = es::slm_block_load<float, 64>(uint32_t((t * 4 + j) * 512 + 256));
                sum += v;
            }
            sum *= 0.25f;
            es::block_store<float, 128>(cur + row * E + base, sum, al);
            if (rot) {
                const es::simd<int8_t, 128> s8 = es::block_load<int8_t, 128>(signs + base);
                ::b70::detail::fwht_inplace_esimd<128>(sum, s8);
                const es::simd<hf, 128> h = es::min<float>(es::max<float>(sum, -65504.f), 65504.f);
                es::block_store<hf, 128>(rot + row * E + base, h, al);
            }
        } else if (rot) {
            es::block_store<hf, 128>(rot + row * E + base, es::simd<hf, 128>(hf(0)), al);
        }
    }
};
// 9..32 rows, 32 groups either way. rot (optional) is [32, 2048], zero beyond rows.
inline void launch_hc_up_mean(sycl::queue& q, const uint8_t* w, const hf* lo, const float* xn, const int8_t* signs, float* cur, hf* rot, int rows) {
    const sycl::nd_range<1> range(32 * 32, 32);
    if (rows <= 16) prof_emit(q.parallel_for(range, HcUpMean<1>(w, lo, xn, signs, cur, rot, rows)));
    else prof_emit(q.parallel_for(range, HcUpMean<2>(w, lo, xn, signs, cur, rot, rows)));
}

// Router [256, 2048] BF16 x FP32 rows, as two BF16 planes made in registers.
template<int MT>
struct Router : Grf128 {
    const uint16_t* weights; const float* x; float* logits; int rows;
    Router(const uint8_t* w, const float* xx, float* y, int m) : weights(reinterpret_cast<const uint16_t*>(w)), x(xx), logits(y), rows(m) {}
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int K = 2048, N = 256, S = 32, C = K / S;
        es::slm_init<S * MT * 512>();
        const int col = int(it.get_group(0)) * 16, t = int(it.get_local_id(0)), k0 = t * C;
        es::simd<float, 128> acc[MT];
        #pragma unroll
        for (int i = 0; i < MT; ++i) acc[i] = 0.f;
        for (int k = k0; k < k0 + C; k += 16) {
            es::simd<uint32_t, 128> w = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                reinterpret_cast<const uint32_t*>(weights), K * 2 - 1, N - 1, K * 2 - 1, k / 2, col);
            const es::simd<bf, 256> bv = w.template bit_cast_view<bf>();
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                es::simd<float, 128> v = esx::lsc_load_2d<float, 16, 8, 1, false, false>(x, K * 4 - 1, rows - 1, K * 4 - 1, k, i * 8);
                es::simd<uint16_t, 128> hi = bf_round(v);
                es::simd<uint32_t, 128> hw = es::simd<uint32_t, 128>(hi) << 16u;
                const es::simd<float, 128> rem = v - hw.template bit_cast_view<float>();
                es::simd<uint16_t, 128> low = bf_round(rem);
                acc[i] = es::xmx::dpas<8, 8, float>(acc[i], bv, es::simd<bf, 128>(hi.template bit_cast_view<bf>()));
                acc[i] = es::xmx::dpas<8, 8, float>(acc[i], bv, es::simd<bf, 128>(low.template bit_cast_view<bf>()));
            }
        }
        slm_put<S, MT>(acc, t);
        es::barrier();
        if (t < rows && t < MT * 8) es::block_store<float, 16>(logits + t * N + col, slm_sum<S>(t));
    }
};
inline void launch_router(sycl::queue& q, const uint8_t* w, const float* x, float* y, int rows) {
    const sycl::nd_range<1> range(16 * 32, 32);
    if (rows <= 16) prof_emit(q.parallel_for(range, Router<2>(w, x, y, rows)));
    else prof_emit(q.parallel_for(range, Router<4>(w, x, y, rows)));
}
} // namespace xmx_wide
#endif

} // namespace b70::qwen4_wide
