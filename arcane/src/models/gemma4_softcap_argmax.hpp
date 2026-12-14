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

inline Gemma4ArgmaxPick gemma4_softcap_argmax_ref(const float* logits, int V, float cap) noexcept {
    if (!logits || V <= 0) return {0, -1e38f};
    float best_v = -1e38f;
    int32_t best_i = 0;
    for (int i = 0; i < V; ++i) {
        const float raw = logits[i];
        const float v = (cap > 0.0f) ? (cap * std::tanh(raw / cap)) : raw;
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    const float raw_win = logits[best_i];
    const float val_win = (cap > 0.0f) ? (cap * std::tanh(raw_win / cap)) : raw_win;
    return {best_i, val_win};
}

#ifndef B70_SHARED_HOST_ONLY

struct Gemma4SoftcapArgmaxPartKernel {
    const float* logits;
    int V;
    float cap;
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
        if (cap > 0.0f) {
            for (int i = part * kGemma4ArgmaxWg + tid; i < V; i += kStep) {
                const float v = cap * sycl::tanh(lb[i] / cap);
                if (v > best_v) {
                    best_v = v;
                    best_i = i;
                }
            }
        } else {
            for (int i = part * kGemma4ArgmaxWg + tid; i < V; i += kStep) {
                const float v = lb[i];
                if (v > best_v) {
                    best_v = v;
                    best_i = i;
                }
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
    float cap;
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
                out_vals[b] = (cap > 0.0f) ? (cap * sycl::tanh(raw / cap)) : raw;
            }
        }
    }
};

inline void launch_gemma4_softcap_argmax(
    sycl::queue& q, const float* logits, int B, int V, float cap,
    float* part_vals, int32_t* part_ids, int32_t* out_ids, float* out_vals = nullptr
) {
    if (B <= 0 || V <= 0) return;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smax(kGemma4ArgmaxWg, h);
        sycl::local_accessor<int32_t, 1> sidx(kGemma4ArgmaxWg, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(B) * kGemma4ArgmaxParts * kGemma4ArgmaxWg, kGemma4ArgmaxWg),
            Gemma4SoftcapArgmaxPartKernel{logits, V, cap, part_vals, part_ids, smax, sidx});
    }));
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smax(kGemma4ArgmaxParts, h);
        sycl::local_accessor<int32_t, 1> sidx(kGemma4ArgmaxParts, h);
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(B) * kGemma4ArgmaxParts, kGemma4ArgmaxParts),
            Gemma4SoftcapArgmaxFoldKernel{logits, part_vals, part_ids, V, cap, out_ids, out_vals, smax, sidx});
    }));
}

#endif // B70_SHARED_HOST_ONLY

} // namespace b70
