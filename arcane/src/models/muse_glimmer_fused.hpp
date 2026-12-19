#pragma once
// Muse Glimmer 1.5: fused small per-layer kernels for serial and verify passes.
// Each fused kernel repeats, per output value, the exact expressions, loop
// order and reduction trees of the kernels it replaces. It only saves launches:
//   - qk_prep: per-head Q and K RMSNorm, interleaved RoPE (SWA layers), FP16 KV
//     write and the ring twin copy (replaces up to six launches).
//   - post_add_rmsnorm: Gemma-style post-norm residual add followed by the next
//     RMSNorm of the residual stream (replaces two launches).
// Built with -fp-model=precise -ffp-contract=off like every Arcane kernel.
#include "xe2_ops.hpp"

#include <cstdint>
#include <stdexcept>

namespace b70::muse {

// One 16-lane subgroup per (row, head). Q heads come first, then KV heads.
// The KV-head subgroup also converts the matching V head.
struct QkPrepKernel {
    float* q;
    float* k;
    const float* v;
    const float* q_norm;
    const float* k_norm;
    sycl::half* keys;
    sycl::half* values;
    int M, h_local, kv_local, pos0, row0, cap;
    float eps, theta;
    bool rope;

    static constexpr int SG = 16, D = 128, PerLane = D / SG;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::sub_group_size<16>,
            sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int per_row = h_local + kv_local;
        // Uniform per subgroup, so the collectives below see whole subgroups.
        const int idx = static_cast<int>(it.get_group(0)) * (static_cast<int>(it.get_local_range(0)) / SG) +
                        static_cast<int>(sg.get_group_linear_id());
        if (idx >= M * per_row) return;
        const int m = idx / per_row, hh = idx % per_row;
        const bool is_q = hh < h_local;
        const int h = is_q ? hh : hh - h_local;
        float* hptr = is_q ? q + (static_cast<size_t>(m) * h_local + h) * D
                           : k + (static_cast<size_t>(m) * kv_local + h) * D;
        const float* weight = is_q ? q_norm : k_norm;
        // launch_head_rmsnorm: lane-strided sum of squares, then subgroup reduction.
        float val[PerLane];
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < PerLane; ++j) {
            const float t = hptr[lane + SG * j];
            val[j] = t;
            s += t * t;
        }
        s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
        const float inv = sycl::rsqrt(s / static_cast<float>(D) + eps);
#pragma unroll
        for (int j = 0; j < PerLane; ++j) {
            const float w = weight ? weight[lane + SG * j] : 1.0f;
            val[j] = val[j] * inv * w;
        }
        // launch_rope (non-NeoX, rope_dim == head_dim): pair (2i, 2i+1) sits in lanes (l, l^1).
        if (rope) {
            const int pos = pos0 + m;
#pragma unroll
            for (int j = 0; j < PerLane; ++j) {
                const int e = lane + SG * j;
                const int i = e >> 1;
                const float other = sycl::permute_group_by_xor(sg, val[j], 1);
                float freq = sycl::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(D));
                const float angle = static_cast<float>(pos) * freq;
                const float c = sycl::cos(angle);
                const float sn = sycl::sin(angle);
                const bool even = (e & 1) == 0;
                const float x0 = even ? val[j] : other;
                const float x1 = even ? other : val[j];
                val[j] = even ? (x0 * c - x1 * sn) : (x0 * sn + x1 * c);
            }
        }
#pragma unroll
        for (int j = 0; j < PerLane; ++j) hptr[lane + SG * j] = val[j];
        if (is_q) return;
        // launch_kv_write_f16, then the ring mirror copies the same 16-bit values.
        const int kv_dim = kv_local * D;
        const int r = row0 + m;
        const size_t dst = static_cast<size_t>(r) * kv_dim + static_cast<size_t>(h) * D;
        const size_t twin = cap ? static_cast<size_t>(r < cap ? r + cap : r - cap) * kv_dim + static_cast<size_t>(h) * D
                                : 0;
        const float* vptr = v + (static_cast<size_t>(m) * kv_local + h) * D;
#pragma unroll
        for (int j = 0; j < PerLane; ++j) {
            const int e = lane + SG * j;
            const sycl::half kh = static_cast<sycl::half>(val[j]);
            const sycl::half vh = static_cast<sycl::half>(vptr[e]);
            keys[dst + e] = kh;
            values[dst + e] = vh;
            if (cap) {
                keys[twin + e] = kh;
                values[twin + e] = vh;
            }
        }
    }
};

// rope: SWA layer (RoPE at logical positions pos0..pos0+M-1). row0: first
// physical KV row. cap: ring capacity for the twin copy, 0 for none.
inline sycl::event launch_qk_prep(sycl::queue& q, float* qb, float* kb, const float* vb, const float* q_norm,
                                  const float* k_norm, sycl::half* keys, sycl::half* values, int M, int h_local,
                                  int kv_local, int head_dim, float eps, bool rope, int pos0, float theta, int row0,
                                  int cap) {
    if (!q.is_in_order()) throw std::invalid_argument("Muse qk_prep needs an in-order queue");
    if (head_dim != QkPrepKernel::D || M < 1 || h_local < 1 || kv_local < 1 || row0 < 0 || pos0 < 0 ||
        (cap && (row0 + M > 2 * cap || M > cap)))
        throw std::invalid_argument("Muse qk_prep: unsupported shape");
    constexpr int WG = 8 * QkPrepKernel::SG;
    const size_t items = static_cast<size_t>(M) * (h_local + kv_local) * QkPrepKernel::SG;
    const size_t glob = (items + WG - 1) / WG * WG;
    return q.parallel_for(sycl::nd_range<1>(glob, WG),
                          QkPrepKernel{qb, kb, vb, q_norm, k_norm, keys, values, M, h_local, kv_local, pos0, row0,
                                       cap, eps, theta, rope});
}

// x[m] += rms(pm[m]) * post_norm (Gemma4PlePostNormAddScaleKernel<false>), then
// out[m] = rmsnorm(x[m]) * weight (launch_rmsnorm). One 256-item group per row;
// each item reads back only the residual values it wrote.
struct PostAddRmsnormKernel {
    float* x;
    const float* pm;
    const float* post_norm;
    const float* weight;
    float* out;
    int E;
    float post_eps, eps;
    sycl::local_accessor<float, 1> s1, s2;
    static constexpr int WG = 256;

    // The reductions below run through shared local memory in a fixed order; the subgroup size does not enter.
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::sub_group_size<16>,
            sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const int m = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_id(0));
        const float* pr = pm + static_cast<size_t>(m) * E;
        float* xm = x + static_cast<size_t>(m) * E;
        float* om = out + static_cast<size_t>(m) * E;
        float s = 0.0f;
        for (int i = tid; i < E; i += WG) {
            const float v = pr[i];
            s += v * v;
        }
        s1[tid] = s;
        it.barrier(sycl::access::fence_space::local_space);
        for (int st = WG / 2; st > 0; st >>= 1) {
            if (tid < st) s1[tid] += s1[tid + st];
            it.barrier(sycl::access::fence_space::local_space);
        }
        const float inv = sycl::rsqrt(s1[0] / static_cast<float>(E) + post_eps);
        float t = 0.0f;
        for (int i = tid; i < E; i += WG) {
            const float normed = pr[i] * inv * post_norm[i];
            const float sum = xm[i] + normed;
            xm[i] = sum;
            t += sum * sum;
        }
        s2[tid] = t;
        it.barrier(sycl::access::fence_space::local_space);
        for (int st = WG / 2; st > 0; st >>= 1) {
            if (tid < st) s2[tid] += s2[tid + st];
            it.barrier(sycl::access::fence_space::local_space);
        }
        const float inv2 = sycl::rsqrt(s2[0] / static_cast<float>(E) + eps) * 1.0f;
        for (int i = tid; i < E; i += WG) {
            const float w = weight ? weight[i] : 1.0f;
            om[i] = xm[i] * inv2 * w;
        }
    }
};

inline sycl::event launch_post_add_rmsnorm(sycl::queue& q, float* x, const float* pm, const float* post_norm,
                                           float post_eps, const float* weight, float* out, int M, int E,
                                           float eps) {
    if (!q.is_in_order()) throw std::invalid_argument("Muse post_add_rmsnorm needs an in-order queue");
    if (M < 1 || E < 1) throw std::invalid_argument("Muse post_add_rmsnorm: shape");
    return q.submit([&](sycl::handler& h) {
        constexpr int WG = PostAddRmsnormKernel::WG;
        sycl::local_accessor<float, 1> s1(WG, h), s2(WG, h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(M) * WG, WG),
                       PostAddRmsnormKernel{x, pm, post_norm, weight, out, E, post_eps, eps, s1, s2});
    });
}

} // namespace b70::muse
