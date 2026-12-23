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
// FWHT = false packs the unrotated mean to FP16 instead (Wave-26B, Q8_0_P consumers).
template<int MT, bool FWHT = true>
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
                if constexpr (FWHT) {
                    const es::simd<int8_t, 128> s8 = es::block_load<int8_t, 128>(signs + base);
                    ::b70::detail::fwht_inplace_esimd<128>(sum, s8);
                }
                const es::simd<hf, 128> h = es::min<float>(es::max<float>(sum, -65504.f), 65504.f);
                es::block_store<hf, 128>(rot + row * E + base, h, al);
            }
        } else if (rot) {
            es::block_store<hf, 128>(rot + row * E + base, es::simd<hf, 128>(hf(0)), al);
        }
    }
};
// 9..32 rows, 32 groups either way. rot (optional) is [32, 2048], zero beyond rows.
template<bool FWHT = true>
inline void launch_hc_up_mean(sycl::queue& q, const uint8_t* w, const hf* lo, const float* xn, const int8_t* signs, float* cur, hf* rot, int rows) {
    const sycl::nd_range<1> range(32 * 32, 32);
    if (rows <= 16) prof_emit(q.parallel_for(range, HcUpMean<1, FWHT>(w, lo, xn, signs, cur, rot, rows)));
    else prof_emit(q.parallel_for(range, HcUpMean<2, FWHT>(w, lo, xn, signs, cur, rot, rows)));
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

// Wave-25U: XeBit4 projections in one launch. The K splits of a 16-column tile meet in SLM.
// Weights: q [K/8, N] nibbles, u [K/64, N] four 4-bit scales, d [N] FP32. The split count of each
// kernel is fixed, so a row has the same bits at any width.
struct XbW {
    const uint32_t* q = nullptr; const uint16_t* u = nullptr; const float* d = nullptr;
    int n = 0, k = 0;
    static XbW of(const uint8_t* w, int n, int k) {
        return {reinterpret_cast<const uint32_t*>(w), reinterpret_cast<const uint16_t*>(w + xebit4_u_offset(n, k)),
                reinterpret_cast<const float*>(w + xebit4_d_offset(n, k)), n, k};
    }
};

// 16 columns x 16 K, VNNI. 0x6400 | q is FP16 1024 + q, so the FMA gives the exact (q - 8) * (s + 1).
SYCL_ESIMD_FUNCTION inline es::simd<hf, 256> xb_vnni(es::simd<uint32_t, 32> w, es::simd<uint16_t, 16> u, int g) {
    const es::simd<hf, 16> s = es::simd<hf, 16>((u >> uint16_t(4 * g)) & uint16_t(15)) + hf(1);
    es::simd<hf, 32> s2;
    s2.template select<16, 2>(0) = s;
    s2.template select<16, 2>(1) = s;
    const es::simd<hf, 32> bias = s2 * hf(-1032);
    es::simd<hf, 256> b;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const es::simd<uint32_t, 16> v = w.template select<16, 1>(i / 2 * 16);
        const es::simd<uint32_t, 16> x = (v >> uint32_t(4 * (i & 1))) & 0x0F0F0F0Fu;
        es::simd<uint32_t, 16> lo = (x & 0xFFu) | ((x & 0xFF00u) << 8u) | 0x64006400u;
        es::simd<uint32_t, 16> hi = ((x >> 16u) & 0xFFu) | ((x >> 8u) & 0xFF0000u) | 0x64006400u;
        b.template select<32, 1>(i * 64) = esx::fma(es::simd<hf, 32>(lo.template bit_cast_view<hf>()), s2, bias);
        b.template select<32, 1>(i * 64 + 32) = esx::fma(es::simd<hf, 32>(hi.template bit_cast_view<hf>()), s2, bias);
    }
    return b;
}

// Sum K in [k0, k0 + C) for MT * 8 rows from m0 and NT 16-column tiles, `gap` columns apart. FP16 activations
// come from the plane p [rows, K], or for p == null from SLM tiles [K / 16][SR rows][16] at byte 0.
template<int NT, int MT, int C, int SR>
SYCL_ESIMD_FUNCTION inline void xb_acc(es::simd<float, 128> (&acc)[NT][MT], const XbW& w, const hf* p, int rows,
                                       int col, int gap, int k0, int m0) {
    #pragma unroll
    for (int n = 0; n < NT; ++n)
        #pragma unroll
        for (int i = 0; i < MT; ++i) acc[n][i] = 0.f;
    for (int k = k0; k < k0 + C; k += 64) {
        es::simd<uint32_t, 128> q[NT];
        es::simd<uint16_t, 16> u[NT];
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            q[n] = esx::lsc_load_2d<uint32_t, 16, 8, 1, false, false>(w.q, w.n * 4 - 1, w.k / 8 - 1, w.n * 4 - 1, col + n * gap, k / 8);
            u[n] = es::block_load<uint16_t, 16>(w.u + size_t(k / 64) * w.n + col + n * gap);
        }
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            es::simd<hf, 128> a[MT];
            #pragma unroll
            for (int i = 0; i < MT; ++i) {
                if constexpr (SR > 0) a[i] = es::slm_block_load<hf, 128>(uint32_t(((k / 16 + g) * SR + m0 + i * 8) * 32));
                else a[i] = esx::lsc_load_2d<hf, 16, 8, 1, false, false>(p, w.k * 2 - 1, rows - 1, w.k * 2 - 1, k + g * 16, m0 + i * 8);
            }
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                const es::simd<hf, 256> b = xb_vnni(q[n].template select<32, 1>(g * 32), u[n], g);
                #pragma unroll
                for (int i = 0; i < MT; ++i) acc[n][i] = es::xmx::dpas<8, 8, float>(acc[n][i], b, a[i]);
            }
        }
    }
}

// SLM partials [row][S splits][W columns] at byte base.
template<int W, int S, int NT, int MT>
SYCL_ESIMD_FUNCTION inline void xb_put(es::simd<float, 128> (&acc)[NT][MT], uint32_t base, int split, int col, int m0) {
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            es::simd<float, NT * 16> v;
            #pragma unroll
            for (int n = 0; n < NT; ++n) v.template select<16, 1>(n * 16) = acc[n][i].template select<16, 1>(r * 16);
            es::slm_block_store<float, NT * 16>(base + uint32_t((((m0 + i * 8 + r) * S + split) * W + col) * 4), v);
        }
}
template<int W, int S>
SYCL_ESIMD_FUNCTION inline es::simd<float, W> xb_sum(uint32_t base, int row) {
    constexpr int F = W * S < 64 ? W * S : 64;
    static_assert(F == W || F == 2 * W || F == 4 * W);
    base += uint32_t(row * S * W * 4);
    es::simd<float, F> v = es::slm_block_load<float, F>(base);
    #pragma unroll
    for (int i = F; i < W * S; i += F) v += es::slm_block_load<float, F>(base + uint32_t(i * 4));
    if constexpr (F == 4 * W) v.template select<F / 2, 1>(0) += v.template select<F / 2, 1>(F / 2);
    if constexpr (F >= 2 * W) v.template select<W, 1>(0) += v.template select<W, 1>(W);
    return v.template select<W, 1>(0);
}

// Up to three projections of one rotated FP16 input [rows, K]. One group per 16 columns, S threads.
template<int MT, int S, int K>
struct XbDense : Grf128 {
    // Separate members: indexing an array of them would put the arguments in scratch memory.
    XbW w0, w1, w2; float *y0, *y1, *y2; const hf* p; int rows, g1, g2;
    XbDense(const XbW (&w)[3], float* const (&y)[3], const hf* pp, int m)
        : w0(w[0]), w1(w[1]), w2(w[2]), y0(y[0]), y1(y[1]), y2(y[2]), p(pp), rows(m), g1(w0.n / 16), g2(g1 + w1.n / 16) {}
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<MT * 8 * S * 64>();
        const int g = int(it.get_group(0)), t = int(it.get_local_id(0));
        const bool b = g >= g1, c = g >= g2;
        const int col = (g - (c ? g2 : b ? g1 : 0)) * 16;
        XbW a;
        a.q = c ? w2.q : b ? w1.q : w0.q;
        a.u = c ? w2.u : b ? w1.u : w0.u;
        a.d = c ? w2.d : b ? w1.d : w0.d;
        a.n = c ? w2.n : b ? w1.n : w0.n;
        a.k = K;
        float* const y = c ? y2 : b ? y1 : y0;
        es::simd<float, 128> acc[1][MT];
        xb_acc<1, MT, K / S, 0>(acc, a, p, rows, col, 16, t * (K / S), 0);
        xb_put<16, S>(acc, 0, t, 0, 0);
        es::barrier();
        const es::simd<float, 16> d = es::block_load<float, 16>(a.d + col);
        for (int r = t; r < MT * 8 && r < rows; r += S)
            es::block_store<float, 16>(y + size_t(r) * a.n + col, es::simd<float, 16>(xb_sum<16, S>(0, r) * d));
    }
};
// rows <= 32, every N a multiple of 16.
template<int S, int K>
inline void launch_xb_dense(sycl::queue& q, const XbW (&w)[3], float* const (&y)[3], const hf* p, int rows) {
    const sycl::nd_range<1> range(size_t(w[0].n + w[1].n + w[2].n) / 16 * S, S);
    if (rows <= 16) prof_emit(q.parallel_for(range, XbDense<2, S, K>(w, y, p, rows)));
    else prof_emit(q.parallel_for(range, XbDense<4, S, K>(w, y, p, rows)));
}

// Shared-expert gate + up + SwiGLU: act [rows, 512] FP32. 32 groups of 16 + 16 columns, 16 K splits x WM
// halves of 16 rows. Group g also computes gate[g] = sigmoid(cur[g] . w_gate) in 32 fixed parts.
template<int WM>
struct XbShexpGateUp : Grf128 {
    XbW w; const hf* p; const float *cur, *w_gate; float *act, *gate; int rows;
    XbShexpGateUp(const XbW& ww, const hf* pp, const float* c, const float* wg, float* a, float* g, int m)
        : w(ww), p(pp), cur(c), w_gate(wg), act(a), gate(g), rows(m) {}
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int MT = 2, S = 16, T = S * WM, K = 2048, FF = 512, D = 2 / WM;
        constexpr uint32_t G = T * S * 32 * 4;
        es::slm_init<G + 32 * 4>();
        const int g = int(it.get_group(0)), t = int(it.get_local_id(0)), col = g * 16, split = t % S, m0 = t / S * 16;
        es::simd<float, 64> x[D], z[D];
        if (g < rows) {
            #pragma unroll
            for (int i = 0; i < D; ++i) {
                x[i] = es::block_load<float, 64>(cur + g * K + (t * D + i) * 64);
                z[i] = es::block_load<float, 64>(w_gate + (t * D + i) * 64);
            }
        }
        es::simd<float, 128> acc[2][MT];
        xb_acc<2, MT, K / S, 0>(acc, w, p, rows, col, FF, split * (K / S), m0);
        xb_put<32, S>(acc, 0, split, 0, m0);
        if (g < rows) {
            #pragma unroll
            for (int i = 0; i < D; ++i)
                es::slm_scalar_store<float>(G + uint32_t((t * D + i) * 4), es::reduce<float>(es::simd<float, 64>(x[i] * z[i]), std::plus<>()));
        }
        es::barrier();
        if (t < rows) {
            es::simd<float, 32> v = xb_sum<32, S>(0, t);
            const es::simd<float, 16> a = v.template select<16, 1>(0) * es::block_load<float, 16>(w.d + col);
            const es::simd<float, 16> b = v.template select<16, 1>(16) * es::block_load<float, 16>(w.d + FF + col);
            es::block_store<float, 16>(act + t * FF + col, es::simd<float, 16>(a / (1.f + es::exp(-a)) * b));
        }
        if (t == T - 1 && g < rows) {
            const float sum = es::reduce<float>(es::slm_block_load<float, 32>(G), std::plus<>());
            es::block_store<float, 1>(gate + g, es::simd<float, 1>(1.f / (1.f + es::exp(es::simd<float, 1>(-sum)))));
        }
    }
};

// Shared-expert down [2048, 512]: signed FWHT-128 of act into SLM, product, out += gate * y.
// 32 groups of 64 columns, four 16-column tiles x 8 K splits.
template<int MT>
struct XbShexpDown : Grf128 {
    XbW w; const float *act, *gate; const int8_t* signs; float* out; int rows;
    XbShexpDown(const XbW& ww, const float* a, const float* g, const int8_t* s, float* o, int m)
        : w(ww), act(a), gate(g), signs(s), out(o), rows(m) {}
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int K = 512, R = MT * 8, S = 8, T = 32;
        constexpr uint32_t P = R * K * 2;
        es::slm_init<P + R * S * 256>();
        const int t = int(it.get_local_id(0)), base = int(it.get_group(0)) * 64;
        for (int j = t; j < R * 4; j += T) {
            const int r = j / 4, k = j % 4 * 128;
            es::simd<hf, 128> h = hf(0);
            if (r < rows) {
                es::simd<float, 128> v = es::block_load<float, 128>(act + r * K + k, es::properties{es::alignment<16>});
                ::b70::detail::fwht_inplace_esimd<128>(v, es::block_load<int8_t, 128>(signs + k));
                h = es::min<float>(es::max<float>(v, -65504.f), 65504.f);
            }
            #pragma unroll
            for (int c = 0; c < 8; ++c)
                es::slm_block_store<hf, 16>(uint32_t(((k / 16 + c) * R + r) * 32), h.template select<16, 1>(c * 16));
        }
        es::barrier();
        const int split = t % S, c = t / S * 16;
        es::simd<float, 128> acc[1][MT];
        xb_acc<1, MT, K / S, R>(acc, w, nullptr, rows, base + c, 16, split * (K / S), 0);
        xb_put<64, S>(acc, P, split, c, 0);
        es::barrier();
        if (t >= R || t >= rows) return;
        const es::simd<float, 1> gv = es::block_load<float, 1>(gate + t);
        float* o = out + t * w.n + base;
        es::simd<float, 64> v = es::block_load<float, 64>(o);
        v += xb_sum<64, S>(P, t) * es::block_load<float, 64>(w.d + base) * float(gv[0]);
        es::block_store<float, 64>(o, v);
    }
};
// rows <= 32. gate [rows] and act [rows, 512] are scratch between the two launches.
inline void launch_xb_shexp_gate_up(sycl::queue& q, const uint8_t* w, const hf* p, const float* cur, const float* w_gate, float* act, float* gate, int rows) {
    const XbW ww = XbW::of(w, 1024, 2048);
    if (rows <= 16) prof_emit(q.parallel_for(sycl::nd_range<1>(32 * 16, 16), XbShexpGateUp<1>(ww, p, cur, w_gate, act, gate, rows)));
    else prof_emit(q.parallel_for(sycl::nd_range<1>(32 * 32, 32), XbShexpGateUp<2>(ww, p, cur, w_gate, act, gate, rows)));
}
inline void launch_xb_shexp_down(sycl::queue& q, const uint8_t* w, const float* act, const float* gate, const int8_t* signs, float* out, int rows) {
    const XbW ww = XbW::of(w, 2048, 512);
    const sycl::nd_range<1> range(32 * 32, 32);
    if (rows <= 16) prof_emit(q.parallel_for(range, XbShexpDown<2>(ww, act, gate, signs, out, rows)));
    else prof_emit(q.parallel_for(range, XbShexpDown<4>(ww, act, gate, signs, out, rows)));
}
// Wave-26B: GGUF UD-Q4_K_XL wide decode (Balanced / Speed, 16..32 rows). FP16 activations, every weight read once.
// Q8_0_P tensor [n, K]: int8 [n][K], FP16 scales [n][K/32]. `row` selects a part of a fused tensor.
struct Q8W { const uint8_t* p = nullptr; int n = 0, row = 0; };

// FP16 activation tile [8 rows, 16 K] from a packed plane, or from FP32 rows. Rows past the surface read as zero.
struct ActF16 {
    const hf* p; int rows, k;
    SYCL_ESIMD_FUNCTION es::simd<hf, 128> operator()(int x, int m) const {
        return esx::lsc_load_2d<hf, 16, 8, 1, false, false>(p, k * 2 - 1, rows - 1, k * 2 - 1, x, m);
    }
};
struct ActF32 {
    const float* p; int rows, k;
    SYCL_ESIMD_FUNCTION es::simd<hf, 128> operator()(int x, int m) const {
        const es::simd<float, 128> v = esx::lsc_load_2d<float, 16, 8, 1, false, false>(p, k * 4 - 1, rows - 1, k * 4 - 1, x, m);
        return es::simd<hf, 128>(es::min<float>(es::max<float>(v, -65504.f), 65504.f));
    }
};

// Sum K in [k0, k0 + C) for MT * 8 rows from m0 and 16 columns from col.
template<int MT, int K, int C, class Act>
SYCL_ESIMD_FUNCTION inline void q8_acc(es::simd<float, 128> (&acc)[MT], const Q8W& w, const Act& act, int col, int k0, int m0) {
    constexpr int D = C / 64 < 4 ? C / 64 : 4;
    const auto* w32 = reinterpret_cast<const uint32_t*>(w.p);
    const uint8_t* scales = w.p + size_t(w.n) * K;
    #pragma unroll
    for (int i = 0; i < MT; ++i) acc[i] = 0.f;
    for (int k1 = k0; k1 < k0 + C; k1 += D * 64) {
        es::simd<uint32_t, D * 16> d;
        if constexpr (K >= 1024) {
            d = esx::lsc_load_2d<uint32_t, D, 16, 1, true, false>(reinterpret_cast<const uint32_t*>(scales), K / 16 - 1, w.n - 1,
                                                                 K / 16 - 1, k1 / 64, w.row + col);
        } else {   // a 2D surface needs a pitch of 64 bytes
            static_assert(K == 512);
            es::simd<uint32_t, 128> all = es::block_load<uint32_t, 128>(
                reinterpret_cast<const uint32_t*>(scales + size_t(w.row + col) * (K / 16)), es::properties{es::alignment<16>});
            #pragma unroll
            for (int i = 0; i < D; ++i) d.template select<16, 1>(i * 16) = all.template select<16, 8>(k1 / 64 + i);
        }
        #pragma unroll
        for (int b = 0; b < D * 2; ++b) {
            const int k = k1 + b * 32;
            es::simd<uint32_t, 128> v = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(w32, K - 1, w.n - 1, K - 1, k / 4, w.row + col);
            const es::simd<uint32_t, 16> dp = d.template select<16, 1>((b >> 1) * 16);
            es::simd<uint16_t, 16> d16 = (dp >> ((b & 1) * 16)) & 0xFFFFu;
            const es::simd<hf, 16> scale = d16.template bit_cast_view<hf>();
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                es::simd<hf, 128> a[MT];
                #pragma unroll
                for (int i = 0; i < MT; ++i) a[i] = act(k + h * 16, m0 + i * 8);
                const es::simd<hf, 256> bv = q8p_vnni(v.template select<64, 1>(h * 64), scale);
                #pragma unroll
                for (int i = 0; i < MT; ++i) acc[i] = es::xmx::dpas<8, 8, float>(acc[i], bv, a[i]);
            }
        }
    }
}

// Up to three projections of one FP16 input [rows, K]. One group per 16 columns; its S threads split K and meet in SLM.
template<int MT, int S, int K>
struct Q8Dense : Grf128 {
    Q8W w0, w1, w2; float *y0, *y1, *y2; const hf* p; int rows, g1, g2;
    Q8Dense(const Q8W (&w)[3], float* const (&y)[3], const hf* pp, int m)
        : w0(w[0]), w1(w[1]), w2(w[2]), y0(y[0]), y1(y[1]), y2(y[2]), p(pp), rows(m), g1(w0.n / 16), g2(g1 + w1.n / 16) {}
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<MT * 8 * S * 64>();
        const int g = int(it.get_group(0)), t = int(it.get_local_id(0));
        const bool b = g >= g1, c = g >= g2;
        const int col = (g - (c ? g2 : b ? g1 : 0)) * 16;
        Q8W w;
        w.p = c ? w2.p : b ? w1.p : w0.p;
        w.n = c ? w2.n : b ? w1.n : w0.n;
        float* const y = c ? y2 : b ? y1 : y0;
        es::simd<float, 128> acc[1][MT];
        q8_acc<MT, K, K / S>(acc[0], w, ActF16{p, rows, K}, col, t * (K / S), 0);
        xb_put<16, S>(acc, 0, t, 0, 0);
        es::barrier();
        for (int r = t; r < MT * 8 && r < rows; r += S)
            es::block_store<float, 16>(y + size_t(r) * w.n + col, xb_sum<16, S>(0, r));
    }
};
// rows <= 32, every N a multiple of 16.
template<int S, int K>
inline void launch_q8_dense(sycl::queue& q, const Q8W (&w)[3], float* const (&y)[3], const hf* p, int rows) {
    const sycl::nd_range<1> range(size_t(w[0].n + w[1].n + w[2].n) / 16 * S, S);
    if (rows <= 16) prof_emit(q.parallel_for(range, Q8Dense<2, S, K>(w, y, p, rows)));
    else prof_emit(q.parallel_for(range, Q8Dense<4, S, K>(w, y, p, rows)));
}

// p [rows, K] = FP16(x * sigmoid(gate)), or FP16(x) without a gate. K is a multiple of 128.
struct GatePack : Grf128 {
    const float *x, *gate; hf* p;
    GatePack(const float* xx, const float* g, hf* pp) : x(xx), gate(g), p(pp) {}
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto al = es::properties{es::alignment<16>};
        const size_t o = it.get_global_id(0) * 128;
        es::simd<float, 128> v = es::block_load<float, 128>(x + o, al);
        if (gate) v *= es::inv(es::simd<float, 128>(1.f + es::exp(es::simd<float, 128>(-es::block_load<float, 128>(gate + o, al)))));
        es::block_store<hf, 128>(p + o, es::simd<hf, 128>(es::min<float>(es::max<float>(v, -65504.f), 65504.f)), al);
    }
};
inline void launch_gate_pack(sycl::queue& q, const float* x, const float* gate, hf* p, int rows, int k) {
    prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(rows) * k / 128, 16), GatePack(x, gate, p)));
}

// Q8_0_P shared expert, gate rows then up rows in one tensor [1024, 2048]. Same shape and outputs as XbShexpGateUp.
template<int WM>
struct Q8ShexpGateUp : Grf128 {
    const uint8_t* w; const hf* p; const float *cur, *w_gate; float *act, *gate; int rows;
    Q8ShexpGateUp(const uint8_t* ww, const hf* pp, const float* c, const float* wg, float* a, float* g, int m)
        : w(ww), p(pp), cur(c), w_gate(wg), act(a), gate(g), rows(m) {}
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int MT = 2, S = 16, T = S * WM, K = 2048, FF = 512, D = 2 / WM;
        constexpr uint32_t G = T * S * 32 * 4;
        es::slm_init<G + 32 * 4>();
        const int g = int(it.get_group(0)), t = int(it.get_local_id(0)), col = g * 16, split = t % S, m0 = t / S * 16;
        if (g < rows) {
            #pragma unroll
            for (int i = 0; i < D; ++i) {
                const es::simd<float, 64> x = es::block_load<float, 64>(cur + g * K + (t * D + i) * 64);
                const es::simd<float, 64> z = es::block_load<float, 64>(w_gate + (t * D + i) * 64);
                es::slm_scalar_store<float>(G + uint32_t((t * D + i) * 4), es::reduce<float>(es::simd<float, 64>(x * z), std::plus<>()));
            }
        }
        const ActF16 a{p, rows, K};
        es::simd<float, 128> acc[2][MT];
        q8_acc<MT, K, K / S>(acc[0], Q8W{w, 2 * FF, 0}, a, col, split * (K / S), m0);
        q8_acc<MT, K, K / S>(acc[1], Q8W{w, 2 * FF, FF}, a, col, split * (K / S), m0);
        xb_put<32, S>(acc, 0, split, 0, m0);
        es::barrier();
        if (t < rows) {
            es::simd<float, 32> v = xb_sum<32, S>(0, t);
            const es::simd<float, 16> u = v.template select<16, 1>(0);
            es::block_store<float, 16>(act + t * FF + col, es::simd<float, 16>(u / (1.f + es::exp(-u)) * v.template select<16, 1>(16)));
        }
        if (t == T - 1 && g < rows) {
            const float sum = es::reduce<float>(es::slm_block_load<float, 32>(G), std::plus<>());
            es::block_store<float, 1>(gate + g, es::simd<float, 1>(1.f / (1.f + es::exp(es::simd<float, 1>(-sum)))));
        }
    }
};
// Q8_0_P shared-expert down [2048, 512]: out += gate * (act . w). 32 groups of 64 columns, 8 K splits.
template<int MT>
struct Q8ShexpDown : Grf128 {
    const uint8_t* w; const float *act, *gate; float* out; int rows;
    Q8ShexpDown(const uint8_t* ww, const float* a, const float* g, float* o, int m) : w(ww), act(a), gate(g), out(o), rows(m) {}
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int N = 2048, K = 512, S = 8;
        es::slm_init<MT * 8 * S * 256>();
        const int t = int(it.get_local_id(0)), base = int(it.get_group(0)) * 64, c = t / S * 16;
        es::simd<float, 128> acc[1][MT];
        q8_acc<MT, K, K / S>(acc[0], Q8W{w, N, 0}, ActF32{act, rows, K}, base + c, t % S * (K / S), 0);
        xb_put<64, S>(acc, 0, t % S, c, 0);
        es::barrier();
        if (t >= MT * 8 || t >= rows) return;
        const es::simd<float, 1> gv = es::block_load<float, 1>(gate + t);
        float* o = out + t * N + base;
        es::simd<float, 64> v = es::block_load<float, 64>(o);
        v += xb_sum<64, S>(0, t) * float(gv[0]);
        es::block_store<float, 64>(o, v);
    }
};
inline void launch_q8_shexp_gate_up(sycl::queue& q, const uint8_t* w, const hf* p, const float* cur, const float* w_gate, float* act, float* gate, int rows) {
    if (rows <= 16) prof_emit(q.parallel_for(sycl::nd_range<1>(32 * 16, 16), Q8ShexpGateUp<1>(w, p, cur, w_gate, act, gate, rows)));
    else prof_emit(q.parallel_for(sycl::nd_range<1>(32 * 32, 32), Q8ShexpGateUp<2>(w, p, cur, w_gate, act, gate, rows)));
}
inline void launch_q8_shexp_down(sycl::queue& q, const uint8_t* w, const float* act, const float* gate, float* out, int rows) {
    const sycl::nd_range<1> range(32 * 32, 32);
    if (rows <= 16) prof_emit(q.parallel_for(range, Q8ShexpDown<2>(w, act, gate, out, rows)));
    else prof_emit(q.parallel_for(range, Q8ShexpDown<4>(w, act, gate, out, rows)));
}

// lm_head [n, 2048], Q6_K repacked by dense_kquant_iq4xs_dpas: per 16 rows and 256 K, the 52 dwords of
// {ql[128], qh[64], sc[16]} interleaved over the rows, then 16 FP16 d. One thread per 16 rows.
// The sub-block scale is taken as sc * d * 256 so that small d stays a normal FP16. A tile with a scale too large
// for that (|sc * d| may reach 8) drops the factor from the first such block on.
template<int MT>
struct HeadQ6K : Grf128 {
    const uint8_t* w; const hf* p; float* y; int n, rows;
    HeadQ6K(const uint8_t* ww, const hf* pp, float* yy, int nn, int m) : w(ww), p(pp), y(yy), n(nn), rows(m) {}
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int K = 2048, NB = K / 256, TB = 16 * 210;
        constexpr auto al = es::properties{es::alignment<16>};
        const int tile = int(it.get_global_id(0));
        if (tile * 16 >= n) return;
        const ActF16 act{p, rows, K};
        es::simd<float, 128> acc[MT];
        #pragma unroll
        for (int i = 0; i < MT; ++i) acc[i] = 0.f;
        float unit = 256.f;
        for (int b = 0; b < NB; ++b) {
            const auto* t = reinterpret_cast<const uint32_t*>(w + (size_t(tile) * NB + b) * TB);
            es::simd<uint32_t, 64> sc = es::block_load<uint32_t, 64>(t + 48 * 16, al);
            es::simd<float, 16> d = es::simd<float, 16>(es::block_load<hf, 16>(reinterpret_cast<const hf*>(t + 52 * 16), al));
            // 128 * 32 * unit * |d| must stay <= 65504 (FLT16_MAX) for every finite FP16 d.
            // At unit = 1/8192, max |bv| = 128 * 32 * 65504 / 8192 = 32752 (2x headroom).
            if (unit > 1.f / 8192.f && (es::abs(d) > 15.99f).any()) {
                const float scale = (1.f / 8192.f) / unit;
                #pragma unroll
                for (int i = 0; i < MT; ++i) acc[i] *= scale;
                unit = 1.f / 8192.f;
            } else if (unit > 1.f && (es::abs(d) > 0.0624f).any()) {
                #pragma unroll
                for (int i = 0; i < MT; ++i) acc[i] *= 1.f / 256.f;
                unit = 1.f;
            }
            d *= unit;
            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                es::simd<uint32_t, 128> qh = es::block_load<uint32_t, 128>(t + (32 + g * 8) * 16, al);
                #pragma unroll
                for (int l = 0; l < 2; ++l) {
                    es::simd<uint32_t, 128> ql = es::block_load<uint32_t, 128>(t + (g * 16 + l * 8) * 16, al);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int hi = j >> 1, s = j & 1, part = hi * 2 + l, si = g * 8 + part * 2 + s;
                        const es::simd<uint32_t, 16> sd = sc.template select<16, 1>(si / 4 * 16);
                        const es::simd<int32_t, 16> sb = es::simd<int32_t, 16>(sd << uint32_t(24 - si % 4 * 8)) >> 24;
                        const es::simd<hf, 16> sh = es::simd<hf, 16>(es::simd<float, 16>(sb) * d);
                        es::simd<hf, 32> s2;
                        s2.template select<16, 2>(0) = sh;
                        s2.template select<16, 2>(1) = sh;
                        es::simd<hf, 256> bv;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            const int e = (s * 4 + i) * 16;
                            const es::simd<uint32_t, 16> x = ((ql.template select<16, 1>(e) >> uint32_t(4 * hi)) & 0x0F0F0F0Fu) |
                                                             (((qh.template select<16, 1>(e) >> uint32_t(2 * part)) & 0x03030303u) << 4u);
                            #pragma unroll
                            for (int z = 0; z < 2; ++z) {
                                es::simd<hf, 32> v;
                                v.template select<16, 2>(0) = es::simd<hf, 16>(es::simd<uint16_t, 16>((x >> uint32_t(z * 16)) & 0xFFu));
                                v.template select<16, 2>(1) = es::simd<hf, 16>(es::simd<uint16_t, 16>((x >> uint32_t(z * 16 + 8)) & 0xFFu));
                                bv.template select<32, 1>(i * 64 + z * 32) = es::simd<hf, 32>(v - hf(32)) * s2;   // no 32 * s2 term to overflow
                            }
                        }
                        const int k = b * 256 + g * 128 + part * 32 + s * 16;
                        es::simd<hf, 128> a[MT];
                        #pragma unroll
                        for (int i = 0; i < MT; ++i) a[i] = act(k, i * 8);
                        #pragma unroll
                        for (int i = 0; i < MT; ++i) acc[i] = es::xmx::dpas<8, 8, float>(acc[i], bv, a[i]);
                    }
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            acc[i] *= 1.f / unit;
            #pragma unroll
            for (int r = 0; r < 8; ++r)
                if (i * 8 + r < rows) es::block_store<float, 16>(y + size_t(i * 8 + r) * n + tile * 16, acc[i].template select<16, 1>(r * 16));
        }
    }
};
inline void launch_head_q6k(sycl::queue& q, const uint8_t* w, const hf* p, float* y, int n, int rows) {
    const sycl::nd_range<1> range((size_t(n) / 16 + 7) / 8 * 8, 8);
    if (rows <= 16) prof_emit(q.parallel_for(range, HeadQ6K<2>(w, p, y, n, rows)));
    else prof_emit(q.parallel_for(range, HeadQ6K<4>(w, p, y, n, rows)));
}

// Wave-26C: launch_moe_group_plan for at most 256 routes and 256 experts, as a rank sort instead of a serial
// scan over the experts. Thread t owns routes [16t, 16t + 16). key = expert * 256 + route is unique, so a route's
// position is the number of smaller keys and every m_tile-th route of an expert heads a tile. Same tiles in the
// same order; routes of one expert are always in route order. d_slot_to_pos is not written.
struct RoutePlan : Grf128 {
    static constexpr int MaxRoutes = 256;
    const int32_t *ids; int32_t *n_tiles, *tile_exp, *tile_start, *tile_len, *tok, *slot; int routes, top_k, m_tile;
    template<class Plan>   // MoeGroupPlan
    RoutePlan(const int32_t* e, const Plan& p, int n, int k)
        : ids(e), n_tiles(p.d_num_tiles), tile_exp(p.d_tile_exp), tile_start(p.d_tile_start), tile_len(p.d_tile_len),
          tok(p.d_sorted_tok), slot(p.d_sorted_slot), routes(n), top_k(k), m_tile(p.m_tile) {}
    SYCL_ESIMD_FUNCTION static int less(es::simd<uint16_t, MaxRoutes>& keys, uint32_t v) {
        es::simd<uint32_t, 8> n;
        #pragma unroll
        for (int i = 0; i < 8; ++i) n[i] = es::pack_mask(es::simd<uint16_t, 32>(keys.template select<32, 1>(i * 32)) < uint16_t(v));
        return es::reduce<int>(es::simd<int, 8>(es::cbit(n)), std::plus<>());
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<MaxRoutes * 2 + 16 * 4>();
        const int t = int(it.get_local_id(0));
        const es::simd<uint16_t, 32> ramp(0, 1);
        es::simd<uint16_t, MaxRoutes> keys;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const es::simd<uint16_t, 32> r = ramp + uint16_t(i * 32);
            const es::simd_mask<32> on = es::simd<int, 32>(r) < routes;
            const es::simd<int32_t, 32> e = es::gather<int32_t, 32>(ids, es::simd<uint32_t, 32>(r) * 4u, on, es::simd<int32_t, 32>(0));
            es::simd<uint16_t, 32> k = es::simd<uint16_t, 32>(es::simd<uint16_t, 32>(e & 255) << 8) | r;
            k.merge(uint16_t(0xFFFF), !on);   // sorts last: a real route 255 leaves no padding
            keys.template select<32, 1>(i * 32) = k;
        }
        es::simd<uint16_t, 16> head(uint16_t(0xFFFF));
        es::simd<int32_t, 16> pos(0), len(0), own(t * 16, 1);
        es::simd<uint32_t, 16> at4(0u);
        int heads = 0;
        #pragma unroll 1
        for (int j = 0; j < 16; ++j) {
            const int s = t * 16 + j;
            if (s >= routes) break;
            const uint32_t key = keys[s], e = key >> 8;
            const int at = less(keys, key), first = less(keys, e << 8);
            const int last = e == 255 ? routes : less(keys, (e + 1) << 8);
            at4[j] = uint32_t(at) * 4u;
            if ((at - first) % m_tile == 0) {
                head[j] = uint16_t(key);
                pos[j] = at;
                len[j] = last - at < m_tile ? last - at : m_tile;
                ++heads;
            }
        }
        const es::simd_mask<16> mine = own < routes;
        es::scatter<int32_t, 16>(slot, at4, own, mine);
        es::scatter<int32_t, 16>(tok, at4, es::simd<int32_t, 16>(own / top_k), mine);
        es::slm_block_store<uint16_t, 16>(uint32_t(t * 32), head);
        es::slm_scalar_store<int32_t>(uint32_t(MaxRoutes * 2 + t * 4), heads);
        es::barrier();
        if (t == 0) {
            const es::simd<int32_t, 16> n = es::slm_block_load<int32_t, 16>(uint32_t(MaxRoutes * 2));
            es::simd<int32_t, 2> out;
            out[0] = es::reduce<int32_t>(n, std::plus<>());
            out[1] = routes;
            es::block_store<int32_t, 2>(n_tiles, out);
        }
        if (!heads) return;
        keys.template select<128, 1>(0) = es::slm_block_load<uint16_t, 128>(0u);
        keys.template select<128, 1>(128) = es::slm_block_load<uint16_t, 128>(256u);
        #pragma unroll 1
        for (int j = 0; j < 16; ++j)
            if (int(len[j])) at4[j] = uint32_t(less(keys, uint32_t(head[j]))) * 4u;
        const es::simd_mask<16> is_head = len > 0;
        es::scatter<int32_t, 16>(tile_exp, at4, es::simd<int32_t, 16>(head >> 8), is_head);
        es::scatter<int32_t, 16>(tile_start, at4, pos, is_head);
        es::scatter<int32_t, 16>(tile_len, at4, len, is_head);
    }
};
// All 16 threads always run, so that thread 0 can sum the SLM head counts.
template<class Plan>
inline void launch_route_plan(sycl::queue& q, const int32_t* ids, int rows, int top_k, const Plan& plan) {
    if (!q.is_in_order() || rows < 1 || top_k < 1 || int64_t(rows) * top_k > RoutePlan::MaxRoutes || plan.m_tile < 1)
        throw std::invalid_argument("route plan shape");
    prof_emit(q.parallel_for(sycl::nd_range<1>(16, 16), RoutePlan(ids, plan, rows * top_k, top_k)));
}

// Wave-26D: grouped K-quant MoE for prefill (>= kPfMoeMinRoutes = 3072 routes; >= 384 rows at top-8, >= 512 at top-6). Routes are grouped into tiles of up to 32 rows of one
// expert, so an expert is read and decoded once per 32 rows instead of once per 8. Weights become one FP16 plane with
// the block scale and minimum already applied, so DPAS sums straight into the result.
// Every 4 K elements are stored as (0, 2, 1, 3): then a masked dword of packed weights is already a VNNI pair.
template<int N>
SYCL_ESIMD_FUNCTION inline es::simd<hf, N> pf_swap(es::simd<hf, N> v) {
    const es::simd<hf, N / 4> t = v.template select<N / 4, 4>(1);
    v.template select<N / 4, 4>(1) = v.template select<N / 4, 4>(2).read();
    v.template select<N / 4, 4>(2) = t;
    return v;
}

// The rows of one tile in SLM as [K step of 16][8-row group][8][16], 512 K at a time (32 KB). Thread t stages row t.
inline constexpr int kPfSlm = 32 * 512 * 2;
SYCL_ESIMD_FUNCTION inline void pf_stage(es::simd<hf, 128> v, int row, int k) {   // K elements [k, k + 128) of the chunk
    #pragma unroll
    for (int s = 0; s < 8; ++s)
        es::slm_block_store<hf, 16>(uint32_t(((k / 16 + s) * 32 + row) * 32), v.template select<16, 1>(s * 16));
}
SYCL_ESIMD_FUNCTION inline es::simd<hf, 128> pf_tile(int step, int i) {
    return es::slm_block_load<hf, 128>(uint32_t((step * 32 + i * 8) * 32), es::properties{es::alignment<16>});
}
struct PfActX {   // FP32 token rows
    const float* x; const int32_t* tok; int t, cnt;
    SYCL_ESIMD_FUNCTION void begin(int b) const {
        if (b & 1) return;
        if (b) es::barrier();   // the previous chunk has been read by all threads
        if (t < cnt) {
            const float* s = x + size_t(int(es::block_load<int32_t, 1>(tok + t)[0])) * 2048 + b * 256;
            #pragma unroll 1
            for (int k = 0; k < 512; k += 128) {
                es::simd<float, 128> v;
                v.template select<64, 1>(0) = es::block_load<float, 64>(s + k, es::properties{es::alignment<16>});
                v.template select<64, 1>(64) = es::block_load<float, 64>(s + k + 64, es::properties{es::alignment<16>});
                pf_stage(pf_swap<128>(es::simd<hf, 128>(es::min<float>(es::max<float>(v, -65504.f), 65504.f))), t, k);
            }
        }
        es::barrier();
    }
    SYCL_ESIMD_FUNCTION es::simd<hf, 128> operator()(int step, int i) const { return pf_tile(step & 31, i); }
};
struct PfActH {   // FP16 rows of the tile, already in K order
    const hf* a; int t, cnt;
    SYCL_ESIMD_FUNCTION void begin(int b) const {
        if (b) return;
        if (t < cnt)
            #pragma unroll 1
            for (int k = 0; k < 512; k += 128)
                pf_stage(es::block_load<hf, 128>(a + size_t(t) * 512 + k, es::properties{es::alignment<16>}), t, k);
        es::barrier();
    }
    SYCL_ESIMD_FUNCTION es::simd<hf, 128> operator()(int step, int i) const { return pf_tile(step, i); }
};

// acc[t] += a[m0 .. m0 + 8 MT][K] . w[t][16 columns], for NT tiles of a repacked Q4_K (12), Q5_K (13) or Q6_K (14) tensor.
// Weights are held as w * unit, so that small scales stay normal FP16 and large ones do not overflow. Returns 1 / unit.
template<uint32_t T, int NT, int MT, int K, class Act>
SYCL_ESIMD_FUNCTION inline float pf_kq_acc(es::simd<float, 128> (&acc)[NT][MT], const uint32_t* const (&w)[NT], const Act& act) {
    static_assert(T >= 12 && T <= 14 && K % 256 == 0);
    constexpr auto al = es::properties{es::alignment<16>};
    constexpr int DW = T == 12 ? 576 : T == 13 ? 704 : 840, QS = T == 12 ? 64 : T == 13 ? 192 : 0;
    #pragma unroll
    for (int n = 0; n < NT; ++n)
        #pragma unroll
        for (int i = 0; i < MT; ++i) acc[n][i] = 0.f;
    // |w| <= 4096 * max(|d|, |dmin|) for all three types. The scales of a Q6_K tile sit behind its 8-bit sub-scales.
    es::simd<hf, 32> top = hf(0);
    #pragma unroll 1
    for (int b = 0; b < K / 256; ++b)
        #pragma unroll
        for (int n = 0; n < NT; ++n) {
            const auto* d = reinterpret_cast<const hf*>(w[n] + b * DW + (T == 14 ? 832 : 0));
            if constexpr (T == 14) top.template select<16, 1>(0) = es::max<hf>(top.template select<16, 1>(0).read(), es::abs<hf>(es::block_load<hf, 16>(d, al)));
            else top = es::max<hf>(top, es::abs<hf>(es::block_load<hf, 32>(d, al)));
        }
    const float unit = (top > hf(15.9f)).any() ? 1.f / 8192.f : (top > hf(0.06f)).any() ? 1.f : 256.f;
    #pragma unroll 1
    for (int b = 0; b < K / 256; ++b) {
        act.begin(b);
        // One 16-element K step si (of 16): activations once, then one VNNI tile per weight tile.
        auto step = [&](int si, auto&& decode) SYCL_ESIMD_FUNCTION {
            es::simd<hf, 128> a[MT];
            #pragma unroll
            for (int i = 0; i < MT; ++i)
                a[i] = act(b * 16 + si, i);
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                es::simd<hf, 256> bv;
                decode(n, bv);
                #pragma unroll
                for (int i = 0; i < MT; ++i) acc[n][i] = es::xmx::dpas<8, 8, float>(acc[n][i], bv, a[i]);
            }
        };
        auto two = [](es::simd<float, 16> v) SYCL_ESIMD_FUNCTION {
            const es::simd<hf, 16> h = v;
            es::simd<hf, 32> r;
            r.template select<16, 2>(0) = h;
            r.template select<16, 2>(1) = h;
            return r;
        };
        #pragma unroll 1
        for (int s = 0; s < 2; ++s) {
            // Block headers are reloaded close to their use on purpose: kept live, they spill.
            if constexpr (T == 14) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    es::simd<uint32_t, 64> qh[NT];
                    es::simd<uint32_t, 32> hd[NT];   // 8-bit sub-scales
                    es::simd<hf, 16> d6[NT];
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        hd[n] = es::block_load<uint32_t, 32>(w[n] + b * DW + 768 + h * 32, al);
                        d6[n] = es::block_load<hf, 16>(reinterpret_cast<const hf*>(w[n] + b * DW + 832), al);
                    }
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) qh[n] = es::block_load<uint32_t, 64>(w[n] + b * DW + 512 + h * 128 + s * 64, al);
                    #pragma unroll
                    for (int l = 0; l < 2; ++l) {
                        es::simd<uint32_t, 64> ql[NT];
                        #pragma unroll
                        for (int n = 0; n < NT; ++n) ql[n] = es::block_load<uint32_t, 64>(w[n] + b * DW + h * 256 + l * 128 + s * 64, al);
                        #pragma unroll
                        for (int hi = 0; hi < 2; ++hi) {
                            const int part = hi * 2 + l, si = h * 8 + part * 2 + s;
                            step(si, [&](int n, es::simd<hf, 256>& bv) SYCL_ESIMD_FUNCTION {
                                const es::simd<uint32_t, 16> sd = hd[n].template select<16, 1>(part / 2 * 16);
                                const es::simd<int32_t, 16> sb = es::simd<int32_t, 16>(sd << uint32_t(24 - part % 2 * 16 - s * 8)) >> 24;
                                const es::simd<hf, 32> sc = two(es::simd<float, 16>(sb) * es::simd<float, 16>(d6[n]) * unit);
                                #pragma unroll
                                for (int i = 0; i < 4; ++i)
                                    #pragma unroll
                                    for (int z = 0; z < 2; ++z) {
                                        es::simd<uint32_t, 16> v =
                                            ((ql[n].template select<16, 1>(i * 16) >> uint32_t(hi * 4 + z * 8)) & 0x000F000Fu) |
                                            (((qh[n].template select<16, 1>(i * 16) >> uint32_t(part * 2 + z * 8)) & 0x00030003u) << 4u) | 0x64006400u;
                                        const es::simd<hf, 32> e = v.template bit_cast_view<hf>() + hf(-1056);   // 1024 + q
                                        bv.template select<32, 1>(i * 64 + z * 32) = e * sc;
                                    }
                            });
                        }
                    }
                }
            } else {
                es::simd<uint32_t, 64> qh[NT];
                if constexpr (T == 13)
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) qh[n] = es::block_load<uint32_t, 64>(w[n] + b * DW + 64 + s * 64, al);
                #pragma unroll 1   // unrolled, loads and scales of later blocks are hoisted and spill
                for (int g = 0; g < 4; ++g) {
                    es::simd<uint32_t, 64> qs[NT];
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) qs[n] = es::block_load<uint32_t, 64>(w[n] + b * DW + QS + g * 128 + s * 64, al);
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int sb = g * 2 + j;
                        step(sb * 2 + s, [&](int n, es::simd<hf, 256>& bv) SYCL_ESIMD_FUNCTION {
                            es::simd<uint32_t, 64> hd = es::block_load<uint32_t, 64>(w[n] + b * DW, al);   // {d, dmin}, then 6-bit scales and minimums
                            es::simd<uint32_t, 16> h0 = hd.template select<16, 1>(0);
                            const es::simd<uint32_t, 16> s1 = hd.template select<16, 1>(16),
                                                         s2 = hd.template select<16, 1>(32), s3 = hd.template select<16, 1>(48);
                            es::simd<uint32_t, 16> qd, qm;
                            if (sb < 4) {
                                qd = (s1 >> uint32_t(sb * 8)) & 63u;
                                qm = (s2 >> uint32_t(sb * 8)) & 63u;
                            } else {
                                const uint32_t o = uint32_t(sb - 4) * 8u;
                                qd = ((s3 >> o) & 15u) | (((s1 >> (o + 6u)) & 3u) << 4u);
                                qm = ((s3 >> (o + 4u)) & 15u) | (((s2 >> (o + 6u)) & 3u) << 4u);
                            }
                            es::simd<hf, 32> hv = h0.template bit_cast_view<hf>();
                            const es::simd<hf, 32> sc = two(es::simd<float, 16>(es::simd<hf, 16>(hv.template select<16, 2>(0))) * es::simd<float, 16>(qd) * unit);
                            const es::simd<hf, 32> mn = two(es::simd<float, 16>(es::simd<hf, 16>(hv.template select<16, 2>(1))) * es::simd<float, 16>(qm) * unit);
                            #pragma unroll
                            for (int i = 0; i < 4; ++i)
                                #pragma unroll
                                for (int z = 0; z < 2; ++z) {
                                    es::simd<uint32_t, 16> v = ((qs[n].template select<16, 1>(i * 16) >> uint32_t(j * 4 + z * 8)) & 0x000F000Fu) | 0x64006400u;
                                    if constexpr (T == 13) v |= ((qh[n].template select<16, 1>(i * 16) >> uint32_t(sb + z * 8)) & 0x00010001u) << 4u;
                                    const es::simd<hf, 32> e = v.template bit_cast_view<hf>() + hf(-1024);
                                    bv.template select<32, 1>(i * 64 + z * 32) = e * sc - mn;
                                }
                        });
                    }
                }
            }
        }
    }
    return 1.f / unit;
}

// act [routes, 512] = FP16(silu(gate) * up) in tile order, K order as above. 32 threads per tile, 16 columns each.
template<uint32_t T>
struct PfMoeGateUp : Grf128 {
    static constexpr int K = 2048, FF = 512;
    const uint32_t *wg, *wu; const float* x; const int32_t *n_tiles, *exp, *start, *len, *tok; hf* act; size_t stride; int routes;
    template<class Plan>
    PfMoeGateUp(const uint8_t* g, const uint8_t* u, size_t st, const float* xx, hf* a, const Plan& s, int n)
        : wg(reinterpret_cast<const uint32_t*>(g)), wu(reinterpret_cast<const uint32_t*>(u)), x(xx), n_tiles(s.d_num_tiles),
          exp(s.d_tile_exp), start(s.d_tile_start), len(s.d_tile_len), tok(s.d_sorted_tok), act(a), stride(st / 4), routes(n) {}
    template<int MT>
    SYCL_ESIMD_FUNCTION void run(int e, int m0, int cnt, int c) const {
        constexpr int DW = T == 12 ? 576 : 704;
        const size_t o = size_t(e) * stride + size_t(c) * (K / 256) * DW;
        const uint32_t* const w[2] = {wg + o, wu + o};
        es::simd<float, 128> acc[2][MT];
        const float f = pf_kq_acc<T, 2, MT, K>(acc, w, PfActX{x, tok + m0, c, cnt});
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            es::simd<float, 128> g = acc[0][i] * f;
            es::simd<float, 128> v = g / (1.f + es::exp(es::simd<float, 128>(-g))) * (acc[1][i] * f);
            es::simd<hf, 128> h = pf_swap<128>(es::simd<hf, 128>(es::min<float>(es::max<float>(v, -65504.f), 65504.f)));
            if (i * 8 + 8 <= cnt) {
                esx::lsc_store_2d<hf, 16, 8>(act, FF * 2 - 1, routes - 1, FF * 2 - 1, c * 16, m0 + i * 8, h);
            } else {
                #pragma unroll
                for (int r = 0; r < 8; ++r)
                    if (i * 8 + r < cnt) es::block_store<hf, 16>(act + size_t(m0 + i * 8 + r) * FF + c * 16, h.template select<16, 1>(r * 16));
            }
        }
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<kPfSlm>();
        const int t = int(it.get_group(0)), c = int(it.get_local_id(0));
        const es::simd<int32_t, 1> nt = es::block_load<int32_t, 1>(n_tiles);
        if (t >= int(nt[0])) return;
        const int e = es::block_load<int32_t, 1>(exp + t)[0], m0 = es::block_load<int32_t, 1>(start + t)[0], cnt = es::block_load<int32_t, 1>(len + t)[0];
        if (cnt > 24) run<4>(e, m0, cnt, c);
        else if (cnt > 16) run<3>(e, m0, cnt, c);
        else if (cnt > 8) run<2>(e, m0, cnt, c);
        else run<1>(e, m0, cnt, c);
    }
};

// slots [routes, 2048] = FP16(act . down) at the route's own slot. 64 threads per tile, 32 columns each.
template<uint32_t T>
struct PfMoeDown : Grf128 {
    static constexpr int K = 512, E = 2048;
    const uint32_t* wd; const hf* act; const int32_t *n_tiles, *exp, *start, *len, *slot; hf* out; size_t stride;
    template<class Plan>
    PfMoeDown(const uint8_t* d, size_t st, const hf* a, hf* o, const Plan& s)
        : wd(reinterpret_cast<const uint32_t*>(d)), act(a), n_tiles(s.d_num_tiles), exp(s.d_tile_exp), start(s.d_tile_start),
          len(s.d_tile_len), slot(s.d_sorted_slot), out(o), stride(st / 4) {}
    template<int MT>
    SYCL_ESIMD_FUNCTION void run(int e, int m0, int cnt, int c) const {
        constexpr int DW = T == 12 ? 576 : T == 13 ? 704 : 840;
        const uint32_t* w0 = wd + size_t(e) * stride + size_t(c) * 2 * (K / 256) * DW;
        const uint32_t* const w[2] = {w0, w0 + (K / 256) * DW};
        es::simd<float, 128> acc[2][MT];
        const float f = pf_kq_acc<T, 2, MT, K>(acc, w, PfActH{act + size_t(m0) * K, c, cnt});
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            const es::simd<int32_t, 8> s = es::gather<int32_t, 8>(slot + m0 + i * 8, es::simd<uint32_t, 8>(0u, 4u),
                                                                  es::simd<int32_t, 8>(i * 8, 1) < cnt, es::simd<int32_t, 8>(0));
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (i * 8 + r >= cnt) continue;
                es::simd<float, 32> v;
                v.template select<16, 1>(0) = acc[0][i].template select<16, 1>(r * 16) * f;
                v.template select<16, 1>(16) = acc[1][i].template select<16, 1>(r * 16) * f;
                es::block_store<hf, 32>(out + size_t(int(s[r])) * E + c * 32, es::simd<hf, 32>(es::min<float>(es::max<float>(v, -65504.f), 65504.f)));
            }
        }
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<kPfSlm>();
        const int t = int(it.get_group(0)), c = int(it.get_local_id(0));
        const es::simd<int32_t, 1> nt = es::block_load<int32_t, 1>(n_tiles);
        if (t >= int(nt[0])) return;
        const int e = es::block_load<int32_t, 1>(exp + t)[0], m0 = es::block_load<int32_t, 1>(start + t)[0], cnt = es::block_load<int32_t, 1>(len + t)[0];
        if (cnt > 24) run<4>(e, m0, cnt, c);
        else if (cnt > 16) run<3>(e, m0, cnt, c);
        else if (cnt > 8) run<2>(e, m0, cnt, c);
        else run<1>(e, m0, cnt, c);
    }
};

// out [rows, 2048] = sum over the top_k slots, in route order, of weight * slot.
struct PfMoeReduce : Grf128 {
    static constexpr int E = 2048;
    const hf* slots; const int32_t* ids; const float* wts; float* out; int top_k;
    PfMoeReduce(const hf* s, const int32_t* e, const float* w, float* o, int k) : slots(s), ids(e), wts(w), out(o), top_k(k) {}
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto al = es::properties{es::alignment<16>};
        const int id = int(it.get_global_id(0)), m = id / 16, c = id % 16 * 128;
        es::simd<float, 128> sum = 0.f;
        #pragma unroll 1
        for (int k = 0; k < top_k; ++k) {
            const size_t s = size_t(m) * top_k + k;
            if (uint32_t(int(es::block_load<int32_t, 1>(ids + s)[0])) >= 256u) continue;   // not in the plan: no slot was written
            const es::simd<float, 1> w = es::block_load<float, 1>(wts + s);
            sum += es::simd<float, 128>(es::block_load<hf, 128>(slots + s * E + c, al)) * float(w[0]);
        }
        es::block_store<float, 128>(out + size_t(m) * E + c, sum, al);
    }
};

// Routed experts of one prefill chunk: gate/up [256, 512, 2048] and down [256, 2048, 512], repacked K-quants of one card.
// `slots` holds rows * top_k * 2048 halves, `act` rows * top_k * 512. The plan must be built with m_tile = 32.
// Below 3072 routes (12 per expert: 384 rows at top-8, 512 at top-6) the gain over the 8-row tiles of the general path
// falls under 1.15x. Matching kXbPfMinRoutes avoids the M=512, top-6 Speed-mode WC fallback cliff.
inline constexpr int64_t kPfMoeMinRoutes = 3072;
inline bool pf_moe_ok(const sycl::queue& q, uint32_t gu, uint32_t dn, std::initializer_list<const void*> ptrs, int rows, int top_k) {
    if (!q.is_in_order() || top_k < 1 || top_k > 8 || int64_t(rows) * top_k < kPfMoeMinRoutes || int64_t(rows) * top_k * 2048 > INT32_MAX ||
        (gu != 12 && gu != 13) || (dn != 13 && dn != 14)) return false;
    for (const void* p : ptrs)
        if (!p || (reinterpret_cast<uintptr_t>(p) & 63u)) return false;
    return true;
}
template<class Plan>
inline void launch_pf_moe_gate_up(sycl::queue& q, uint32_t type, const uint8_t* g, const uint8_t* u, const float* x, hf* act, const Plan& p, int routes) {
    if (p.m_tile != 32 || p.max_tiles <= 0 || (type != 12 && type != 13))
        throw std::invalid_argument("pf_moe_gate_up preconditions");
    const sycl::nd_range<1> range(size_t(p.max_tiles) * 32, 32);
    const size_t stride = size_t(512) * 8 * (type == 12 ? 144 : 176);
    if (type == 12) prof_emit(q.parallel_for(range, PfMoeGateUp<12>(g, u, stride, x, act, p, routes)));
    else prof_emit(q.parallel_for(range, PfMoeGateUp<13>(g, u, stride, x, act, p, routes)));
}
template<class Plan>
inline void launch_pf_moe_down(sycl::queue& q, uint32_t type, const uint8_t* d, const hf* act, hf* slots, const int32_t* ids, const float* wts, float* out,
                               const Plan& p, int rows, int top_k) {
    if (p.m_tile != 32 || p.max_tiles <= 0 || (type != 13 && type != 14))
        throw std::invalid_argument("pf_moe_down preconditions");
    const sycl::nd_range<1> range(size_t(p.max_tiles) * 64, 64);
    const size_t stride = size_t(2048) * 2 * (type == 13 ? 176 : 210);
    if (type == 13) prof_emit(q.parallel_for(range, PfMoeDown<13>(d, stride, act, slots, p)));
    else prof_emit(q.parallel_for(range, PfMoeDown<14>(d, stride, act, slots, p)));
    prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(rows) * 16, 16), PfMoeReduce(slots, ids, wts, out, top_k)));
}
} // namespace xmx_wide
#endif

} // namespace b70::qwen4_wide
