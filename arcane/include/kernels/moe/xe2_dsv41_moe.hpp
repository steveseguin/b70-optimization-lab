#pragma once
// DeepSeek-V4.1-Flash. See llama.cpp 7d7f0287530b, deepseek41.cpp
// (build_engram and FFN) and llama-graph.cpp (build_moe_ffn).
// Use -fp-model=precise -ffp-contract=off for the ordered FP32 expressions.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace b70::dsv41 {
namespace moe_detail {

template<class Body>
struct Kernel {
    Body body;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const { body(it); }
};

inline bool positive(float x) { return x > 0.0f && std::isfinite(x); }

inline size_t product(size_t a, size_t b) {
    if (!a || !b || a > SIZE_MAX / b) throw std::invalid_argument("DSV41 invalid extent");
    return a * b;
}

// Check whole byte ranges, including views into a larger USM allocation.
template<class A, class B>
inline void disjoint(const A* a, size_t na, const B* b, size_t nb) {
    const uintptr_t x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b);
    const size_t ax = product(na, sizeof(A)), by = product(nb, sizeof(B));
    if (ax > UINTPTR_MAX - x || by > UINTPTR_MAX - y || (x < y + by && y < x + ax))
        throw std::invalid_argument("DSV41 overlapping or invalid output range");
}

inline sycl::nd_range<1> padded(size_t n) {
    return sycl::nd_range<1>{((n - 1) / 256 + 1) * 256, 256};
}

} // namespace moe_detail

inline void launch_dsv41_route_topk(sycl::queue& q, const float* logits, const float* exp_probs_b,
                                    int32_t* out_ids, float* out_weights, int M, int n_expert,
                                    int top_k, float w_scale = 1.5f, float norm_eps = 1e-20f) {
    const bool supported = (n_expert == 384 && top_k == 6) || (n_expert == 128 && top_k == 3);
    if (!q.is_in_order() || !logits || !out_ids || !out_weights || M <= 0 ||
        !supported || !moe_detail::positive(w_scale) || !moe_detail::positive(norm_eps))
        throw std::invalid_argument("DSV41 invalid top-k router arguments");
    const size_t n = moe_detail::product(M, n_expert), slots = moe_detail::product(M, top_k);
    moe_detail::disjoint(out_ids, slots, out_weights, slots);
    const auto check = [&](auto* out) {
        moe_detail::disjoint(out, slots, logits, n);
        if (exp_probs_b) moe_detail::disjoint(out, slots, exp_probs_b, n_expert);
    };
    check(out_ids);
    check(out_weights);

    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> chosen(top_k, h);
        h.parallel_for(sycl::nd_range<1>{n, size_t(n_expert)}, moe_detail::Kernel{[=](sycl::nd_item<1> it) {
            const uint32_t i = it.get_local_linear_id();
            const size_t base = it.get_group(0) * top_k;
            const float x = logits[it.get_global_linear_id()];
            const float sp = x > 20.0f ? x : sycl::log1p(sycl::exp(x));
            const float score = sycl::sqrt(sp);
            const float sel = score + (exp_probs_b ? exp_probs_b[i] : 0.0f);

            // Sort FP32 bits numerically (collapse +/-0), then prefer smaller IDs.
            // Even -inf outranks the zero key used for an already selected lane.
            const uint32_t bits = sycl::bit_cast<uint32_t>(sel == 0.0f ? 0.0f : sel);
            const uint32_t rank = bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
            uint64_t key = (uint64_t(rank) << 32) | ~i;
            for (int k = 0; k < top_k; ++k) {
                const uint64_t best = sycl::reduce_over_group(it.get_group(), key, sycl::maximum<uint64_t>());
                if (key == best) {
                    out_ids[base + k] = static_cast<int32_t>(i);
                    chosen[k] = score;
                    key = 0;
                }
            }
            sycl::group_barrier(it.get_group());
            if (i < uint32_t(top_k)) {
                float sum = chosen[0];
                for (int k = 1; k < top_k; ++k) sum = sum + chosen[k];
                out_weights[base + i] = (chosen[i] / (sum + norm_eps)) * w_scale;
            }
        }});
    });
}

inline void launch_dsv41_route_top6(sycl::queue& q, const float* logits, const float* exp_probs_b,
                                    int32_t* out_ids, float* out_weights, int M, int n_expert = 384,
                                    int top_k = 6, float w_scale = 1.5f, float norm_eps = 1e-20f) {
    launch_dsv41_route_topk(q, logits, exp_probs_b, out_ids, out_weights, M, n_expert, top_k, w_scale, norm_eps);
}

inline void launch_dsv41_swiglu_clamp(sycl::queue& q, const float* gate, const float* up,
                                      float* dst, size_t n_elems, float limit = 10.0f) {
    if (!q.is_in_order() || !gate || !up || !dst || !n_elems || n_elems > SIZE_MAX / sizeof(float)
        || !moe_detail::positive(limit))
        throw std::invalid_argument("DSV41 invalid SwiGLU arguments");
    if (dst != gate) moe_detail::disjoint(dst, n_elems, gate, n_elems);
    if (dst != up) moe_detail::disjoint(dst, n_elems, up, n_elems);
    q.parallel_for(moe_detail::padded(n_elems), moe_detail::Kernel{
        [=](sycl::nd_item<1> it) {
            const size_t i = it.get_global_linear_id();
            if (i >= n_elems) return;
            const float g = sycl::fmin(gate[i], limit);
            const float u = sycl::fmax(-limit, sycl::fmin(up[i], limit));
            dst[i] = (g / (1.0f + sycl::exp(-g))) * u;
        }});
}

inline void launch_dsv41_ordered_combine6(sycl::queue& q, const float* slot_down,
                                          const float* slot_weights, const float* shexp_down,
                                          float* dst, int M, int D = 5120) {
    if (!q.is_in_order() || !slot_down || !dst || M <= 0 || D <= 0)
        throw std::invalid_argument("DSV41 invalid combine arguments");
    const size_t n = moe_detail::product(M, D);
    moe_detail::disjoint(dst, n, slot_down, moe_detail::product(n, 6));
    if (slot_weights) moe_detail::disjoint(dst, n, slot_weights, size_t(M) * 6);
    if (shexp_down) moe_detail::disjoint(dst, n, shexp_down, n);
    q.parallel_for(moe_detail::padded(n), moe_detail::Kernel{[=](sycl::nd_item<1> it) {
        const size_t i = it.get_global_linear_id();
        if (i >= n) return;
        const size_t first = (i / D) * 6, d = i % D;
        const auto value = [&](size_t k) {
            const float x = slot_down[(first + k) * D + d];
            return slot_weights ? x * slot_weights[first + k] : x;
        };
        const float routed = value(0) + value(1) + value(2) + value(3) + value(4) + value(5);
        dst[i] = routed + (shexp_down ? shexp_down[i] : 0.0f);
    }});
}

inline void launch_dsv41_dequant_q5k_rows(sycl::queue& q, const uint8_t* raw_q5k,
                                          float* dst_f32, int total_rows) {
    if (!q.is_in_order() || !raw_q5k || !dst_f32 || total_rows <= 0)
        throw std::invalid_argument("DSV41 invalid Q5_K rows");
    const size_t n = moe_detail::product(total_rows, 256);
    moe_detail::disjoint(dst_f32, n, raw_q5k, size_t(total_rows) * 176);
    // One lane per packed byte. Two SG16s share the two six-bit scale/min pairs.
    q.parallel_for(sycl::nd_range<1>{n / 2, 128}, moe_detail::Kernel{[=](sycl::nd_item<1> it) {
        const size_t row = it.get_group(0);
        const int i = it.get_local_linear_id(), pair = i / 32, lane = i % 32;
        const uint8_t* b = raw_q5k + row * 176;
        const auto half_at = [&](int off) {
            const uint16_t bits = b[off] | (uint16_t(b[off + 1]) << 8);
            return static_cast<float>(sycl::bit_cast<sycl::half>(bits));
        };
        const float d = half_at(0), dmin = half_at(2);
        const uint8_t* sc = b + 4;
        const int hi = b[16 + lane], lo = b[48 + i];
#pragma unroll
        for (int side = 0; side < 2; ++side) {
            const int j = pair * 2 + side;
            const int scale = j < 4 ? sc[j] & 63 : (sc[j + 4] & 15) | ((sc[j - 4] >> 6) << 4);
            const int minval = j < 4 ? sc[j + 4] & 63 : (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4);
            const int quant = ((lo >> (side * 4)) & 15) | (((hi >> j) & 1) << 4);
            dst_f32[row * 256 + j * 32 + lane] = (d * scale) * quant - dmin * minval;
        }
    }});
}

inline void launch_dsv41_engram_inject(sycl::queue& q, const float* x_streams, const float* kv_proj,
                                       const float* engram_gate, const float* keep, float* out_streams,
                                       int M, int D = 5120, float rms_eps = 1e-20f) {
    if (!q.is_in_order() || !x_streams || !kv_proj || !engram_gate || !out_streams ||
        M <= 0 || D <= 0 || !moe_detail::positive(rms_eps))
        throw std::invalid_argument("DSV41 invalid Engram arguments");
    const size_t md = moe_detail::product(M, D), n = moe_detail::product(md, 4);
    if (out_streams != x_streams) moe_detail::disjoint(out_streams, n, x_streams, n);
    moe_detail::disjoint(out_streams, n, kv_proj, moe_detail::product(md, 5));
    moe_detail::disjoint(out_streams, n, engram_gate, size_t(D) * 4);
    if (keep) moe_detail::disjoint(out_streams, n, keep, M);

    constexpr size_t wg = 256;
    const size_t width = D, global = moe_detail::product(M, 4 * wg);
    q.parallel_for(sycl::nd_range<1>{global, wg}, moe_detail::Kernel{[=](sycl::nd_item<1> it) {
        const size_t row = it.get_group(0), m = row / 4, s = row % 4;
        const size_t lane = it.get_local_linear_id();
        const float* x = x_streams + row * width;
        const float* key = kv_proj + (5 * m + s) * width;
        const float* value = kv_proj + (5 * m + 4) * width;
        float xx = 0.0f, kk = 0.0f;
        for (size_t d = lane; d < width; d += wg) {
            xx += x[d] * x[d];
            kk += key[d] * key[d];
        }
        const auto group = it.get_group();
        const float rx = sycl::rsqrt(sycl::reduce_over_group(group, xx, sycl::plus<float>()) / D + rms_eps);
        const float rk = sycl::rsqrt(sycl::reduce_over_group(group, kk, sycl::plus<float>()) / D + rms_eps);
        float partial = 0.0f;
        for (size_t d = lane; d < width; d += wg)
            partial += (x[d] * rx) * (key[d] * rk) * engram_gate[s * width + d];
        const float dot = sycl::reduce_over_group(group, partial, sycl::plus<float>()) / sycl::sqrt(float(D));
        sycl::group_barrier(group); // All reads for the dot must retire before in-place updates.
        const float mag = sycl::sqrt(sycl::fmax(sycl::fabs(dot), 1e-6f));
        const float sign = dot < 0.0f ? -1.0f : 1.0f;
        const float g = (1.0f / (1.0f + sycl::exp(-(mag * sign)))) * (keep ? keep[m] : 1.0f);
        for (size_t d = lane; d < width; d += wg)
            out_streams[row * width + d] = x[d] + value[d] * g;
    }});
}

} // namespace b70::dsv41
