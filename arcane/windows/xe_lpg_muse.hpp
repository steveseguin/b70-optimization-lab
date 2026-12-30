#pragma once
#if !defined(_WIN32) || !defined(B70_XE_LPG)
#error "Only the Windows Xe-LPG Muse graph uses this dispatch"
#endif

#include "ggml_types.hpp"
#ifndef B70_SHARED_HOST_ONLY
#include "xe_lpg_muse_tiles.hpp"
#include "xe_lpg_muse_upload.hpp"
#include "iquant_lut_cache.hpp"
#endif

namespace b70::xe_lpg_muse {

// Unsloth UD-IQ3_XXS uses all three. Embeddings have their own eligibility check.
inline constexpr bool raw_iquant(uint32_t t) noexcept {
    return t == GGML_IQ3_XXS || t == GGML_IQ3_S || t == GGML_IQ2_S;
}

#ifndef B70_SHARED_HOST_ONLY
// A full compile-time prompt tile or a single decode row. Keep the GGUF visitor,
// SIMD16 lane assignment, FMA order and reduction from iquant_detail::GemmKernel.
template<uint32_t Type, int Rows>
struct RawIqTile {
    const uint8_t* w;
    const float* x;
    float* y;
    const iquant_detail::DeviceLut* lut;
    int n, k;
    size_t jobs;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const size_t job = it.get_group_linear_id() * iquant_detail::WG_SG + sg.get_group_linear_id();
        if (job >= jobs) return;
        const int lane = int(sg.get_local_linear_id());
        const int row = int(job % n);
        const int first = int(job / n) * Rows;
        const int blocks = k / 256;
        const uint8_t* p = w + size_t(row) * blocks * iquant_detail::block_bytes(Type);
        const float* in = x + size_t(first) * k;
        float acc[Rows] = {};
        for (int b = 0; b < blocks; ++b) {
            iquant_detail::visit_block<Type>(p, lut, b * 256, lane, [&](int i, float weight) {
                #pragma unroll
                for (int r = 0; r < Rows; ++r)
                    acc[r] = mac(acc[r], weight, in[r * k + i]);
            });
            p += iquant_detail::block_bytes(Type);
        }
        #pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const float v = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
            if (lane == 0) y[size_t(first + r) * n + row] = v;
        }
    }
};

template<uint32_t Type, int Rows>
inline void raw_tile(sycl::queue& q, const iquant_detail::DeviceLut* lut, const uint8_t* w,
                     const float* x, float* y, int n, int k, int m) {
    const size_t jobs = size_t(n) * (m / Rows);
    iquant_detail::launch_nd(q, jobs, RawIqTile<Type, Rows>{w, x, y, lut, n, k, jobs});
}

// Complete prompt tiles share the unpack across four tokens. A separate
// one-row specialization keeps decode and 1..3 remaining tokens branch-free.
inline bool try_iquant(sycl::queue& q, const DevWeight& w, const float* src, float* dst, int m) {
    if (!raw_iquant(w.type)) return false;
    if (!w.ptr || !src || !dst || w.K < 1 || w.K % 256 || w.N < 1 || m < 1 ||
        !iquant_detail::aligned4(src) || !iquant_detail::aligned4(dst))
        throw std::invalid_argument("Muse: invalid Xe-LPG I-quant projection");
    const auto* lut = iquant_detail::device_lut(q);
    if (!lut) throw std::runtime_error("Muse: Xe-LPG I-quant lookup table unavailable");
    const int full = m / 4 * 4;
    const auto launch = [&]<uint32_t Type>() {
        if (full) raw_tile<Type, 4>(q, lut, w.ptr, src, dst, w.N, w.K, full);
        if (full < m)
            raw_tile<Type, 1>(q, lut, w.ptr, src + size_t(full) * w.K,
                              dst + size_t(full) * w.N, w.N, w.K, m - full);
    };
    switch (w.type) {
        case GGML_IQ3_XXS: launch.template operator()<GGML_IQ3_XXS>(); break;
        case GGML_IQ3_S:   launch.template operator()<GGML_IQ3_S>(); break;
        case GGML_IQ2_S:   launch.template operator()<GGML_IQ2_S>(); break;
        default: return false;
    }
    return true;
}
#endif

} // namespace b70::xe_lpg_muse
