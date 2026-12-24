#pragma once
// Wave-28J: the Engram gate and add of DeepSeek-V4.1 (dsv41::launch_dsv41_engram_inject), reading every stream and key
// row once. Same 256 lanes, same per-lane sums and the same three group reductions in the same order, so the result is
// bit-identical (0-ULP); x and key stay in registers between the passes. Card 4, cold DRAM: 1.22-1.83x at 1..512 rows.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace b70::dsv41_engram_fast {

inline constexpr int kD = 5120, kWg = 256, kSg = 16, kSteps = kD / kWg;

struct InjectKernel {
    float* streams;      // [M, 4, 5120], updated in place
    const float* kv;     // [M, 5, 5120]: four keys, one value
    const float* gate;   // [4, 5120]
    float eps;
    int d;               // kD as a run-time value: the division and square root stay those of the shipped kernel

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>, sycl::ext::oneapi::experimental::sub_group_size<kSg>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto group = it.get_group();
        const size_t row = it.get_group(0), m = row / 4, s = row % 4, lane = it.get_local_linear_id();
        float* xp = streams + row * kD + lane;
        const float* kp = kv + (5 * m + s) * kD + lane;
        const float* vp = kv + (5 * m + 4) * kD + lane;
        const float* gp = gate + s * kD + lane;
        float x[kSteps], key[kSteps], xx = 0.0f, kk = 0.0f;
        #pragma unroll
        for (int i = 0; i < kSteps; ++i) {
            x[i] = xp[i * kWg];
            key[i] = kp[i * kWg];
            xx += x[i] * x[i];
            kk += key[i] * key[i];
        }
        const float rx = sycl::rsqrt(sycl::reduce_over_group(group, xx, sycl::plus<float>()) / d + eps);
        const float rk = sycl::rsqrt(sycl::reduce_over_group(group, kk, sycl::plus<float>()) / d + eps);
        float partial = 0.0f;
        #pragma unroll
        for (int i = 0; i < kSteps; ++i) partial += (x[i] * rx) * (key[i] * rk) * gp[i * kWg];
        const float dot = sycl::reduce_over_group(group, partial, sycl::plus<float>()) / sycl::sqrt(float(d));
        const float mag = sycl::sqrt(sycl::fmax(sycl::fabs(dot), 1e-6f));
        const float sign = dot < 0.0f ? -1.0f : 1.0f;
        const float g = 1.0f / (1.0f + sycl::exp(-(mag * sign)));
        // Every lane writes only what it alone has read, so the in-place update needs no barrier.
        #pragma unroll
        for (int i = 0; i < kSteps; ++i) xp[i * kWg] = x[i] + vp[i * kWg] * g;
    }
};

// streams [M, 4, 5120] += value * gate(streams, key), in place. False (nothing launched) outside its scope.
[[nodiscard]] inline bool try_launch_inject(sycl::queue& q, float* streams, const float* kv, const float* gate, int M,
                                            int D, float eps) {
#if defined(B70_XE_LPG)
    (void)q; (void)streams; (void)kv; (void)gate; (void)M; (void)D; (void)eps;
    return false;   // bit-identity is only measured on Xe2
#else
    const auto al = [](const void* p) { return p && !(uintptr_t(p) & 63u); };
    if (!q.is_in_order() || D != kD || M < 1 || M > (1 << 20) || !al(streams) || !al(kv) || !al(gate) ||
        !(eps > 0.0f) || !std::isfinite(eps))
        return false;
    const auto apart = [&](const float* p, size_t n) {
        const uintptr_t a = uintptr_t(streams), b = uintptr_t(p);
        const size_t sa = size_t(M) * 4 * kD * sizeof(float);
        const size_t sb = n * sizeof(float);
        if (sa > std::numeric_limits<uintptr_t>::max() - a || sb > std::numeric_limits<uintptr_t>::max() - b)
            return false;
        return a + sa <= b || b + sb <= a;
    };
    if (!apart(kv, size_t(M) * 5 * kD) || !apart(gate, size_t(4) * kD)) return false;
    q.parallel_for(sycl::nd_range<1>{size_t(M) * 4 * kWg, kWg}, InjectKernel{streams, kv, gate, eps, D});
    return true;
#endif
}

} // namespace b70::dsv41_engram_fast
