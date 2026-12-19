#pragma once
// Issue #240 / Wave-20F: Fuse Gemma-4 exact final_logit_softcap into a 2-stage
// parallel (64 WGs/row -> 1 WG/row) ID+optional-value argmax kernel.
//
// Arithmetic & tie/edge semantics intentionally match:
//   1. launch_logit_softcap: (cap > 0.0f) ? (cap * sycl::tanh(raw / cap)) : raw  (exact divide)
//   2. launch_argmax_batched: -1e38f / ID0 sentinel, strict '>' local scan, lower-ID tie fold
//   3. Gemma4LogitGatherKernel (when out_vals != nullptr): exact softcapped scalar at winning ID

#include <cmath>
#include <cstddef>
#include <cstdint>
#ifndef B70_SHARED_HOST_ONLY
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace b70 {

inline constexpr int kGemma4ArgmaxParts = 64;
inline constexpr int kGemma4ArgmaxWg = 256;

struct Gemma4ArgmaxPick {
    int32_t id = 0;
    float val = 0.0f;
};

// The Gemma path retains its exact division. Muse's two ggml_scale operations round
// the pre-scaled logit first, then multiply by the FP32 reciprocal of the cap.
inline float gemma4_softcap_value(float raw, float cap, float pre_scale = 1.0f) noexcept {
    const float scaled = pre_scale == 1.0f ? raw : raw * pre_scale;
    if (!(cap > 0.0f)) return scaled;
    const float input = pre_scale == 1.0f ? raw / cap : scaled * (1.0f / cap);
#ifdef __SYCL_DEVICE_ONLY__
    return cap * sycl::tanh(input);
#else
    return cap * std::tanh(input);
#endif
}

inline Gemma4ArgmaxPick gemma4_softcap_argmax_ref(const float* logits, int V, float cap,
                                                 float pre_scale = 1.0f) noexcept {
    if (!logits || V <= 0) return {0, -1e38f};
    float best_v = -1e38f;
    int32_t best_i = 0;
    for (int i = 0; i < V; ++i) {
        const float v = gemma4_softcap_value(logits[i], cap, pre_scale);
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    return {best_i, gemma4_softcap_value(logits[best_i], cap, pre_scale)};
}

#ifndef B70_SHARED_HOST_ONLY

struct Gemma4SoftcapArgmaxPartKernel {
    const float* logits;
    int V;
    float cap, pre_scale;
    float* part_vals;
    int32_t* part_ids;
    sycl::local_accessor<float, 1> smax;
    sycl::local_accessor<int32_t, 1> sidx;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>,
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        const int g = static_cast<int>(it.get_group(0));
        const int b = g / kGemma4ArgmaxParts;
        const int part = g - b * kGemma4ArgmaxParts;
        const int tid = static_cast<int>(it.get_local_id(0));
        const float* lb = logits + static_cast<size_t>(b) * static_cast<size_t>(V);

        float best_v = -1e38f;
        int32_t best_i = 0;
        constexpr int kStep = kGemma4ArgmaxParts * kGemma4ArgmaxWg;
        for (int i = part * kGemma4ArgmaxWg + tid; i < V; i += kStep) {
            const float v = gemma4_softcap_value(lb[i], cap, pre_scale);
            if (v > best_v) {
                best_v = v;
                best_i = i;
            }
        }

        smax[tid] = best_v;
        sidx[tid] = best_i;
        it.barrier(sycl::access::fence_space::local_space);
        for (int stride = kGemma4ArgmaxWg / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                const float ov = smax[tid + stride];
                const int32_t oi = sidx[tid + stride];
                if (ov > smax[tid] || (ov == smax[tid] && oi < sidx[tid])) {
                    smax[tid] = ov;
                    sidx[tid] = oi;
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
        }
        if (tid == 0) {
            const size_t out_off = static_cast<size_t>(b) * kGemma4ArgmaxParts + static_cast<size_t>(part);
            part_vals[out_off] = smax[0];
            part_ids[out_off] = sidx[0];
        }
    }
};

struct Gemma4SoftcapArgmaxFoldKernel {
    const float* logits;
    const float* part_vals;
    const int32_t* part_ids;
    int V;
    float cap, pre_scale;
    int32_t* out_ids;
    float* out_vals;
    sycl::local_accessor<float, 1> smax;
    sycl::local_accessor<int32_t, 1> sidx;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>,
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        const int b = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_id(0));
        const size_t base = static_cast<size_t>(b) * kGemma4ArgmaxParts;
        smax[tid] = part_vals[base + static_cast<size_t>(tid)];
        sidx[tid] = part_ids[base + static_cast<size_t>(tid)];
        it.barrier(sycl::access::fence_space::local_space);
        for (int stride = kGemma4ArgmaxParts / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                const float ov = smax[tid + stride];
                const int32_t oi = sidx[tid + stride];
                if (ov > smax[tid] || (ov == smax[tid] && oi < sidx[tid])) {
                    smax[tid] = ov;
                    sidx[tid] = oi;
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
        }
        if (tid == 0) {
            const int32_t win = sidx[0];
            out_ids[b] = win;
            if (out_vals != nullptr) {
                const size_t clamped = (win >= 0 && win < V) ? static_cast<size_t>(win) : 0u;
                const float raw = logits[static_cast<size_t>(b) * static_cast<size_t>(V) + clamped];
                out_vals[b] = gemma4_softcap_value(raw, cap, pre_scale);
            }
        }
    }
};

inline void launch_gemma4_softcap_argmax(
    sycl::queue& q, const float* logits, int B, int V, float cap,
    float* part_vals, int32_t* part_ids, int32_t* out_ids, float* out_vals = nullptr, float pre_scale = 1.0f
) {
    if (B <= 0 || V <= 0) return;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smax(kGemma4ArgmaxWg, h);
        sycl::local_accessor<int32_t, 1> sidx(kGemma4ArgmaxWg, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(B) * kGemma4ArgmaxParts * kGemma4ArgmaxWg, kGemma4ArgmaxWg),
            Gemma4SoftcapArgmaxPartKernel{logits, V, cap, pre_scale, part_vals, part_ids, smax, sidx});
    }));
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smax(kGemma4ArgmaxParts, h);
        sycl::local_accessor<int32_t, 1> sidx(kGemma4ArgmaxParts, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(B) * kGemma4ArgmaxParts, kGemma4ArgmaxParts),
            Gemma4SoftcapArgmaxFoldKernel{logits, part_vals, part_ids, V, cap, pre_scale, out_ids, out_vals, smax, sidx});
    }));
}

// First stage only: kGemma4ArgmaxParts (value, ID) maxima per row, IDs local
// to these logits. Folding them with the same rule gives the two-stage pick.
inline void launch_gemma4_softcap_argmax_parts(
    sycl::queue& q, const float* logits, int B, int V, float cap,
    float* part_vals, int32_t* part_ids, float pre_scale = 1.0f
) {
    if (B <= 0 || V <= 0) return;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smax(kGemma4ArgmaxWg, h);
        sycl::local_accessor<int32_t, 1> sidx(kGemma4ArgmaxWg, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(B) * kGemma4ArgmaxParts * kGemma4ArgmaxWg, kGemma4ArgmaxWg),
            Gemma4SoftcapArgmaxPartKernel{logits, V, cap, pre_scale, part_vals, part_ids, smax, sidx});
    }));
}

#endif // B70_SHARED_HOST_ONLY

} // namespace b70
