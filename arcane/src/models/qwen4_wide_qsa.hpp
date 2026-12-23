#pragma once

#include "device.hpp"
#include "qwen4_wide_qsa_fast.hpp"
#include <algorithm>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace b70::qwen4_wide {

inline constexpr int kMaxSplits = 16;
inline constexpr int kHeadDim = 256;

// A split stores an unnormalized vector and (max, denominator). Keep the
// statistics in a separate plane so every vector stays naturally aligned.
constexpr size_t partial_floats(int slots, int heads) {
    return size_t(slots) * heads * kMaxSplits * (kHeadDim + 2);
}

constexpr int simt_split_count(int rows, int heads, int kv_heads, int max_len) {
    // Below the old flash dispatch threshold, its generic kernel already
    // distributes each head over 16 subgroups. Keep it for short prompts.
    if (rows * (heads / 4) < 40 && max_len < 1024) return 1;
    const int groups = rows * kv_heads;
    return std::max(1, std::min({kMaxSplits, max_len / 128, (256 + groups - 1) / groups}));
}

// The ESIMD kernels also beat the generic kernel on short prompts (1.4-10x on B70), so they take every length: at least two
// splits (the caller runs the generic kernel for one). Short splits fill the card best at about half its threads.
inline int split_count(int rows, int heads, int kv_heads, int max_len) {
    if (!fast::enabled()) return simt_split_count(rows, heads, kv_heads, max_len);
    const int groups = rows * kv_heads;
    const int workgroups = max_len < 1024 ? 128 : 256;
    return std::max(2, std::min({kMaxSplits, max_len / 64, (workgroups + groups - 1) / groups}));
}

struct WideQsaArgs {
    const float* query;
    const sycl::half *k_f16, *v_f16;
    const int8_t* k_q8;
    const sycl::half* k_sc;
    const int8_t* v_q8;
    const sycl::half* v_sc;
    const int32_t *slots, *positions;
    int slot_ctx, kv_heads, splits;
    float scale;
    float* vectors;
    sycl::float2* stats = nullptr;
};

// One KV head per workgroup. Each subgroup loads one token for
// all queries, sharing dequantized K and V through 2 KiB of SLM per token.
template<bool Q8_KV, int NSG>
struct Qwen4WideQsaSplitKernel {
    static_assert(NSG == 4 || NSG == 8);
    WideQsaArgs a;
    sycl::local_accessor<sycl::float8, 1> cache;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    using F8 = sycl::float8;
    static F8 load(const sycl::half* fp, const int8_t* q8, const sycl::half* sc, size_t off) {
        if constexpr (Q8_KV) {
            const auto v = *reinterpret_cast<const sycl::vec<int8_t, 8>*>(q8 + off);
            return v.convert<float>() * float(sc[off >> 5]);
        } else {
            return reinterpret_cast<const sycl::half8*>(fp + off)->convert<float>();
        }
    }

    static float dot4(sycl::float4 x, sycl::float4 y) {
        return x[0]*y[0] + x[1]*y[1] + x[2]*y[2] + x[3]*y[3];
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id();
        const int wg = it.get_group(0);
        const int group = wg / a.splits;
        const int split = wg % a.splits;
        const int b = group / a.kv_heads;
        const int kvh = group % a.kv_heads;
        const int subgroup = sg.get_group_linear_id();
        const int head = group * NSG + subgroup;
        const int len = a.positions[b] + 1; // validated against slot_ctx by the graph
        const int chunk = 1 + (len - 1) / a.splits;
        const int begin = split * chunk;
        const int end = sycl::min(len, begin + chunk);
        const size_t base_pos = size_t(a.slots[b]) * size_t(a.slot_ctx);
        const int kv_dim = a.kv_heads * kHeadDim;
        const int d = lane * 8;
        const auto* q = reinterpret_cast<const F8*>(a.query + head * kHeadDim + d);
        const F8 q0 = q[0], q1 = q[16];
        F8 acc0(0.f), acc1(0.f);
        float m = -1e38f, l = 0.f;
        for (int t = begin; t < end; t += NSG) {
            const int count = sycl::min(NSG, end - t);
            if (subgroup < count) {
                // off/32 includes slot, token, KV head and lane for Q8 scales.
                const size_t off = (base_pos + t + subgroup) * kv_dim + kvh * kHeadDim + d;
                const int i = subgroup * 64 + lane;
                cache[i]      = load(a.k_f16, a.k_q8, a.k_sc, off);
                cache[i + 16] = load(a.k_f16, a.k_q8, a.k_sc, off + 128);
                cache[i + 32] = load(a.v_f16, a.v_q8, a.v_sc, off);
                cache[i + 48] = load(a.v_f16, a.v_q8, a.v_sc, off + 128);
            }
            it.barrier(sycl::access::fence_space::local_space);
            for (int j = 0; j < count; ++j) {
                const int i = j * 64 + lane;
                const F8 k0 = cache[i], k1 = cache[i + 16];
                const F8 v0 = cache[i + 32], v1 = cache[i + 48];
                const float dot = dot4(q0.lo(), k0.lo()) + dot4(q0.hi(), k0.hi()) +
                                  dot4(q1.lo(), k1.lo()) + dot4(q1.hi(), k1.hi());
                const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * a.scale;
                if (score > m) {
                    const float w = sycl::exp(m - score);
                    l = l * w + 1.f;
                    acc0 = acc0 * w + v0;
                    acc1 = acc1 * w + v1;
                    m = score;
                } else {
                    const float w = sycl::exp(score - m);
                    l += w;
                    acc0 += v0 * w;
                    acc1 += v1 * w;
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
        }
        // Empty ranges publish (-1e38, 0) and zero vectors even on scratch reuse.
        const int tile = head * a.splits + split;
        auto* p = reinterpret_cast<F8*>(a.vectors + tile * kHeadDim + d);
        p[0] = acc0;
        p[16] = acc1;
        if (lane == 0) a.stats[tile] = sycl::float2(m, l);
    }
};

struct Qwen4WideQsaMergeKernel {
    const float* vectors;
    const sycl::float2* stats;
    float* out;
    int splits;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id();
        const int head = it.get_group(0);
        const int first = head * splits;
        const auto ml = lane < splits ? stats[first + lane] : sycl::float2(-1e38f, 0.f);
        const float m = sycl::reduce_over_group(sg, float(ml[0]), sycl::maximum<float>());
        const float w = ml[1] > 0.f ? sycl::exp(ml[0] - m) : 0.f;
        const float l = sycl::reduce_over_group(sg, w * ml[1], sycl::plus<float>());
        sycl::float8 acc0(0.f), acc1(0.f);
        for (int s = 0; s < splits; ++s) {
            const float weight = sycl::group_broadcast(sg, w, s);
            const auto* p = reinterpret_cast<const sycl::float8*>(
                vectors + (first + s) * kHeadDim + lane * 8);
            acc0 += p[0] * weight;
            acc1 += p[16] * weight;
        }
        const float inv = l > 0.f ? 1.f / l : 0.f;
        auto* dest = reinterpret_cast<sycl::float8*>(out + head * kHeadDim + lane * 8);
        dest[0] = acc0 * inv;
        dest[16] = acc1 * inv;
    }
};

// The graph uses an in-order queue for KV write, split, merge and scratch reuse.
template<bool Q8_KV>
inline void launch_split_qsa(sycl::queue& q, int rows, int heads, WideQsaArgs a, float* out) {
    const size_t total = size_t(rows) * heads;
    const size_t work = total * a.splits * 16;
    a.stats = reinterpret_cast<sycl::float2*>(a.vectors + total * a.splits * kHeadDim);
    static_assert(kMaxSplits <= fast::kSplitLimit && kHeadDim == fast::kHD);
    const void* k = Q8_KV ? static_cast<const void*>(a.k_q8) : a.k_f16;
    const void* v = Q8_KV ? static_cast<const void*>(a.v_q8) : a.v_f16;
    if (fast::try_launch<Q8_KV>(q, rows, heads,
                                {a.query, k, a.k_sc, v, a.v_sc, a.slots, a.positions, a.slot_ctx, a.kv_heads, a.splits,
                                 a.scale, a.vectors, reinterpret_cast<float*>(a.stats), out}))
        return;
    const auto submit = [&]<int NSG>() {
        prof_emit(q.submit([&](sycl::handler& h) {
            sycl::local_accessor<sycl::float8, 1> cache(NSG * 64, h);
            h.parallel_for(sycl::nd_range<1>(work, NSG * 16), Qwen4WideQsaSplitKernel<Q8_KV, NSG>{a, cache});
        }));
    };
    if (heads == 8 * a.kv_heads) submit.template operator()<8>();
    else                         submit.template operator()<4>();
    prof_emit(q.parallel_for(sycl::nd_range<1>(total * 16, 16),
        Qwen4WideQsaMergeKernel{a.vectors, a.stats, out, a.splits}));
}

} // namespace b70::qwen4_wide
