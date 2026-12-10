#pragma once
// Gemma-4 E4B/E2B PLE kernels. Kept independent of xe2_ops.hpp so their
// standalone exactness/performance gate has a small AOT compilation unit.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cstddef>
#include <stdexcept>

namespace b70 {

template <bool PrefixProjection = false>
struct Gemma4PlePrepareLocalKernel {
    static constexpr int SG = 16;
    static constexpr int WG_PAIRS = 16;
    const float *ple_proj, *ple_tok, *proj_norm_w;
    float* out_per_layer;
    int M, L, E_ple;
    float proj_eps, inv_sqrt2, sqrt_e_ple;
    int projection_layers;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const size_t pair = it.get_group(0) * WG_PAIRS + sg.get_group_linear_id();
        if (pair >= static_cast<size_t>(M) * L) return;
        const size_t m = pair / L;
        const size_t l = pair % L;
        // In the prefix arm only token staging is compact; projection stays full.
        size_t projection_pair = pair;
        if constexpr (PrefixProjection) projection_pair = m * projection_layers + l;
        const float* p_row = ple_proj + projection_pair * E_ple;
        const float* t_row = ple_tok + pair * E_ple;
        float* o_row = out_per_layer + (l * M + m) * E_ple;
        float s = 0.0f;
        for (int i = lane; i < E_ple; i += SG) {
            const float v = p_row[i];
            s += v * v;
        }
        s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
        const float inv_rms = sycl::rsqrt(s / static_cast<float>(E_ple) + proj_eps);
        for (int i = lane; i < E_ple; i += SG) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
            const float proj_normed = p_row[i] * inv_rms * proj_norm_w[i];
            o_row[i] = (proj_normed + t_row[i] * sqrt_e_ple) * inv_sqrt2;
        }
    }
};

template <bool PrefixProjection = false>
inline sycl::event launch_gemma4_ple_prepare_local(
    sycl::queue& q,
    const float* ple_proj, const float* ple_tok, const float* proj_norm_w,
    float* out_per_layer, int M, int L, int E_ple,
    float proj_eps, float inv_sqrt2, float sqrt_e_ple, int projection_layers = 0
) {
    if (!q.is_in_order()) throw std::invalid_argument("Gemma-4 PLE needs an in-order queue");
    if (M <= 0 || L <= 0 || E_ple <= 0) throw std::invalid_argument("Invalid Gemma-4 PLE dimensions");
    using Kernel = Gemma4PlePrepareLocalKernel<PrefixProjection>;
    if constexpr (PrefixProjection) {
        if (projection_layers < L) throw std::invalid_argument("Gemma-4 PLE projection stride smaller than live width");
    }
    constexpr int pairs = Kernel::WG_PAIRS;
    constexpr int wg = pairs * Kernel::SG;
    const size_t num_wgs = (static_cast<size_t>(M) * L + pairs - 1) / pairs;
    return q.parallel_for(
        sycl::nd_range<1>(num_wgs * wg, wg),
        Kernel{ple_proj, ple_tok, proj_norm_w, out_per_layer,
               M, L, E_ple, proj_eps, inv_sqrt2, sqrt_e_ple, projection_layers}
    );
}

// Bit-exact fusion of launch_rmsnorm + launch_add_inplace + optional
// launch_scale_by_dev_scalar. The 256-lane accumulation and SLM reduction tree
// deliberately match launch_rmsnorm; each arithmetic operation remains separate.
template <bool HasScale>
struct Gemma4PlePostNormAddScaleKernel {
    static constexpr int WG = 256;
    static constexpr int SG = 16;
    const float *ple_out, *post_norm, *layer_output_scale;
    float* x;
    int E;
    float eps;
    sycl::local_accessor<float, 1> ssum;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        const int m = static_cast<int>(it.get_group(0));
        const int tid = static_cast<int>(it.get_local_id(0));
        const float* pm = ple_out + static_cast<size_t>(m) * E;
        float* xm = x + static_cast<size_t>(m) * E;
        float s = 0.0f;
        for (int i = tid; i < E; i += WG) {
            const float v = pm[i];
            s += v * v;
        }
        ssum[tid] = s;
        it.barrier(sycl::access::fence_space::local_space);
        for (int st = WG / 2; st > 0; st >>= 1) {
            if (tid < st) ssum[tid] += ssum[tid + st];
            it.barrier(sycl::access::fence_space::local_space);
        }
        const float inv = sycl::rsqrt(ssum[0] / static_cast<float>(E) + eps);
        const float scale = HasScale ? layer_output_scale[0] : 1.0f;
        for (int i = tid; i < E; i += WG) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
            const float normed = pm[i] * inv * post_norm[i];
            const float sum = xm[i] + normed;
            xm[i] = HasScale ? sum * scale : sum;
        }
    }
};

inline sycl::event launch_gemma4_ple_post_norm_add_scale(
    sycl::queue& q, float* x, const float* ple_out, const float* post_norm,
    const float* layer_output_scale, int M, int E, float eps
) {
    if (!q.is_in_order()) throw std::invalid_argument("Gemma-4 PLE needs an in-order queue");
    return q.submit([&](sycl::handler& h) {
        constexpr int wg = 256;
        sycl::local_accessor<float, 1> ssum(wg, h);
        const sycl::nd_range<1> range(static_cast<size_t>(M) * wg, wg);
        if (layer_output_scale) {
            h.parallel_for(range, Gemma4PlePostNormAddScaleKernel<true>{
                ple_out, post_norm, layer_output_scale, x, E, eps, ssum});
        } else {
            h.parallel_for(range, Gemma4PlePostNormAddScaleKernel<false>{
                ple_out, post_norm, layer_output_scale, x, E, eps, ssum});
        }
    });
}

} // namespace b70
