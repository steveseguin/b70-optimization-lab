#pragma once
#include "device.hpp"
#include <sycl/ext/oneapi/matrix/matrix.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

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

} // namespace b70::qwen4_wide
