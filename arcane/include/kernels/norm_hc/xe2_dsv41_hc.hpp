#pragma once
// DeepSeek-V4.1-Flash single-pass hyper-connections. Layout and evaluation order
// follow build_hc_mixes / build_hc_sinkhorn in llama.cpp 7d7f0287530b and the
// V4.1 graph's lagged pre coefficients. Compile with -ffp-contract=off.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>

namespace b70::dsv41_hc {

inline constexpr uint32_t D = 5120;
inline constexpr uint32_t S = 4;
inline constexpr uint32_t D_FLAT = S * D;
inline constexpr uint32_t MIX_OUT = 2 * S + S * S;
inline constexpr float kHcEps = 1e-6f;
inline constexpr float kMixRmsEps = 1e-20f;
inline constexpr float kRmsEps = 1e-20f;
inline constexpr int kSinkhornIters = 20;

namespace detail {

constexpr uint32_t WG = 256;
constexpr uint32_t SG = 16;
static_assert(WG == SG * SG && D % WG == 0);

// icpx diagnoses mixing [[sycl::reqd_sub_group_size(16)]] with kernel
// properties. Specify that requirement in the same property list as the GRFs.
struct Properties {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG>};
    }
};

inline void validate(sycl::queue& q, uint32_t m, uint32_t width) {
    if (!q.is_in_order()) throw std::invalid_argument("DSV41 HC requires an in-order queue");
    if (!m || width != D || size_t(m) > SIZE_MAX / sizeof(float) / D_FLAT)
        throw std::invalid_argument("DSV41 HC expects [M>0, 4, 5120]");
}

struct FloatRange {
    const float* ptr;
    size_t count;
};

// validate() bounds every count by M * D_FLAT. Check partial aliases too.
inline void validate_disjoint(std::initializer_list<FloatRange> buffers) {
    for (auto i = buffers.begin(); i != buffers.end(); ++i) {
        const uintptr_t x = reinterpret_cast<uintptr_t>(i->ptr);
        const size_t bytes = i->count * sizeof(float);
        if (!i->ptr || bytes > UINTPTR_MAX - x)
            throw std::invalid_argument("invalid DSV41 HC buffer");
        for (auto j = buffers.begin(); j != i; ++j) {
            const uintptr_t y = reinterpret_cast<uintptr_t>(j->ptr);
            if (x < y + j->count * sizeof(float) && y < x + bytes)
                throw std::invalid_argument("overlapping DSV41 HC buffers");
        }
    }
}

struct Mean : Properties {
    const float* streams;
    float* out;

    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        const float* x = streams + (i / D) * D_FLAT + i % D;
        out[i] = (((x[0] + x[D]) + x[2 * D]) + x[3 * D]) * 0.25f;
    }
};

struct Replicate : Properties {
    const float* x;
    float *streams, *identity;

    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id(), m = i / D, d = i % D;
        const float v = x[i];
        for (uint32_t s = 0; s < S; ++s) streams[m * D_FLAT + s * D + d] = v;
        if (identity && d < S) identity[m * S + d] = d == 0 ? 1.0f : 0.0f;
    }
};

// All long reductions fold lane + 256*i in ascending i, then two SG16
// butterflies. Only the 16 subgroup partials cross a work-group barrier.
inline float sum16(sycl::sub_group sg, float x) {
    x += sycl::permute_group_by_xor(sg, x, 8);
    x += sycl::permute_group_by_xor(sg, x, 4);
    x += sycl::permute_group_by_xor(sg, x, 2);
    x += sycl::permute_group_by_xor(sg, x, 1);
    return x;
}

using Partials = sycl::local_accessor<float, 1>;

inline float sum256(sycl::nd_item<1> it, const Partials& partials, float x) {
    const auto sg = it.get_sub_group();
    const auto lane = sg.get_local_linear_id();
    const float subtotal = sum16(sg, x);
    if (lane == 0) partials[sg.get_group_linear_id()] = subtotal;
    it.barrier(sycl::access::fence_space::local_space);
    return sum16(sg, partials[lane]);
}

// One work-group projects two consecutive outputs. Computing the same RMS
// per pair lets even M=1 use multiple groups without a global scratch vector.
// GGUF ne=[20480,24] is row-major fn[24][20480], with j contiguous.
struct Project : Properties {
    const float *streams, *fn, *scale, *base;
    float *pre, *post, *comb;
    float eps;
    Partials partials;

    void operator()(sycl::nd_item<1> it) const {
        const size_t pair = it.get_group(0), m = pair / (MIX_OUT / 2);
        const uint32_t k = 2 * (pair % (MIX_OUT / 2));
        const uint32_t l = it.get_local_linear_id();
        const float* x = streams + m * D_FLAT;
        const float* w = fn + k * D_FLAT;
        float ss = 0.0f;
#pragma unroll 4
        for (uint32_t j = l; j < D_FLAT; j += WG) ss += x[j] * x[j];
        const float r = sycl::rsqrt(sum256(it, partials, ss) / D_FLAT + kMixRmsEps);

        float a = 0.0f, b = 0.0f;
#pragma unroll 4
        for (uint32_t j = l; j < D_FLAT; j += WG) {
            const float v = x[j] * r;
            a += w[j] * v;
            b += w[D_FLAT + j] * v;
        }

        const auto sg = it.get_sub_group();
        const auto lane = sg.get_local_linear_id(), sid = sg.get_group_linear_id();
        a = sum16(sg, a);
        b = sum16(sg, b);
        it.barrier(sycl::access::fence_space::local_space); // retire all RMS reads before reuse
        if (lane == 0) {
            partials[sid] = a;
            partials[SG + sid] = b;
        }
        it.barrier(sycl::access::fence_space::local_space);
        if (sid < 2) {
            const uint32_t i = k + sid;
            const float dot = sum16(sg, partials[SG * sid + lane]);
            if (lane == 0) {
                const float mix = dot * scale[i < S ? 0 : i < 2 * S ? 1 : 2] + base[i];
                if (i < 2 * S) {
                    const float sigmoid = 1.0f / (1.0f + sycl::exp(-mix));
                    if (i < S) pre[m * S + i] = sigmoid + eps;
                    else post[m * S + i - S] = 2.0f * sigmoid;
                } else {
                    comb[m * S * S + i - 2 * S] = mix;
                }
            }
        }
    }
};

// Each lane holds one C[src,dst] throughout. Read the four lanes in index
// order, so every lane in a given row or column uses the same denominator.
template<uint32_t Stride>
inline float sum4(sycl::sub_group sg, float v, uint32_t start) {
    return sycl::select_from_group(sg, v, start)
         + sycl::select_from_group(sg, v, start + Stride)
         + sycl::select_from_group(sg, v, start + 2 * Stride)
         + sycl::select_from_group(sg, v, start + 3 * Stride);
}

struct Sinkhorn : Properties {
    float* comb;
    float eps;
    int iters;

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const uint32_t lane = sg.get_local_linear_id();
        const uint32_t row = lane / S * S, col = lane % S;
        float* c = comb + it.get_group(0) * S * S;
        float v = c[lane];
        float max_v = sycl::fmax(v, sycl::permute_group_by_xor(sg, v, 1));
        max_v = sycl::fmax(max_v, sycl::permute_group_by_xor(sg, max_v, 2));
        v = sycl::exp(v - max_v);
        v = v / sum4<1>(sg, v, row) + eps;
        v /= sum4<S>(sg, v, col) + eps;
        for (int i = 1; i < iters; ++i) {
            v /= sum4<1>(sg, v, row) + eps;
            v /= sum4<S>(sg, v, col) + eps;
        }
        c[lane] = v;
    }
};

inline float collapse(const float* x, const float* p) {
    return p[0] * x[0] + p[1] * x[D] + p[2] * x[2 * D] + p[3] * x[3 * D];
}

template<bool SaveCollapse>
struct CollapseNorm : Properties {
    const float *streams, *pre_prev, *norm_w;
    float *out, *unnormed;
    float eps;
    Partials partials;

    void operator()(sycl::nd_item<1> it) const {
        const size_t m = it.get_group(0);
        const uint32_t l = it.get_local_linear_id();
        const float* x = streams + m * D_FLAT;
        const float* p = pre_prev + m * S;
        float ss = 0.0f;
#pragma unroll 2
        for (uint32_t d = l; d < D; d += WG) {
            const float h = collapse(x + d, p);
            ss += h * h;
        }
        const float r = sycl::rsqrt(sum256(it, partials, ss) / D + eps);
        // Recompute each value to avoid a private vector or a full-row SLM tile.
#pragma unroll 2
        for (uint32_t d = l; d < D; d += WG) {
            const float h = collapse(x + d, p);
            if constexpr (SaveCollapse) unnormed[m * D + d] = h;
            out[m * D + d] = (h * r) * norm_w[d];
        }
    }
};

struct PostCombine : Properties {
    const float *f, *res, *post, *comb;
    float* out;

    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id(), m = i / D;
        const size_t off = m * D_FLAT + i % D;
        const float* x = res + off;
        const float* c = comb + m * S * S;
        // One work-item owns all destinations at d, including for out == res.
        const float x0 = x[0], x1 = x[D], x2 = x[2 * D], x3 = x[3 * D];
        const float y = f[i];
#pragma unroll
        for (uint32_t j = 0; j < S; ++j) {
            const float r = c[j] * x0 + c[S + j] * x1 + c[2 * S + j] * x2 + c[3 * S + j] * x3;
            out[off + j * D] = post[m * S + j] * y + r;
        }
    }
};

} // namespace detail

// All buffers are contiguous device FP32. Outputs must be disjoint from
// inputs and each other, except the exact in-place residual case below.
inline sycl::event launch_dsv41_hc_init_replicate(
    sycl::queue& q, const float* x_in, float* x_streams, float* pre_prev_identity,
    uint32_t M, uint32_t width = D) {
    detail::validate(q, M, width);
    if (!x_in || !x_streams || x_in == x_streams ||
        (pre_prev_identity && (x_streams == pre_prev_identity || x_in == pre_prev_identity)))
        throw std::invalid_argument("invalid DSV41 HC init buffers");
    return q.parallel_for(sycl::nd_range<1>{size_t(M) * D, detail::WG},
                          detail::Replicate{{}, x_in, x_streams, pre_prev_identity});
}

inline sycl::event launch_dsv41_hc_mix_sinkhorn(
    sycl::queue& q, const float* x_streams, const float* w_fn, const float* w_scale, const float* w_base,
    float* out_pre, float* out_post, float* out_c, uint32_t M, uint32_t width = D,
    float hc_eps = kHcEps, int sinkhorn_iters = kSinkhornIters) {
    detail::validate(q, M, width);
    if (!x_streams || !w_fn || !w_scale || !w_base || !out_pre || !out_post || !out_c ||
        out_pre == out_post || out_pre == out_c || out_post == out_c ||
        out_pre == x_streams || out_pre == w_fn || out_pre == w_scale || out_pre == w_base ||
        out_post == x_streams || out_post == w_fn || out_post == w_scale || out_post == w_base ||
        out_c == x_streams || out_c == w_fn || out_c == w_scale || out_c == w_base)
        throw std::invalid_argument("invalid DSV41 HC mix buffers");
    if (!(hc_eps > 0.0f) || !std::isfinite(hc_eps) || sinkhorn_iters <= 0)
        throw std::invalid_argument("invalid DSV41 HC Sinkhorn parameters");
    q.submit([&](sycl::handler& h) {
        detail::Partials partials(2 * detail::SG, h);
        h.parallel_for(sycl::nd_range<1>{size_t(M) * (MIX_OUT / 2) * detail::WG, detail::WG},
                       detail::Project{{}, x_streams, w_fn, w_scale, w_base,
                                       out_pre, out_post, out_c, hc_eps, partials});
    });
    // The in-order queue makes all 16 logits visible to the token's subgroup.
    return q.parallel_for(sycl::nd_range<1>{size_t(M) * detail::SG, detail::SG},
                          detail::Sinkhorn{{}, out_c, hc_eps, sinkhorn_iters});
}

inline sycl::event launch_dsv41_hc_collapse_rmsnorm(
    sycl::queue& q, const float* x_streams, const float* pre_prev, const float* norm_w,
    float* out_normed, uint32_t M, uint32_t width = D, float rms_eps = kRmsEps) {
    detail::validate(q, M, width);
    if (!x_streams || !pre_prev || !norm_w || !out_normed ||
        out_normed == x_streams || out_normed == pre_prev || out_normed == norm_w)
        throw std::invalid_argument("invalid DSV41 HC collapse buffers");
    if (!(rms_eps > 0.0f) || !std::isfinite(rms_eps))
        throw std::invalid_argument("invalid DSV41 HC RMS epsilon");
    return q.submit([&](sycl::handler& h) {
        detail::Partials partials(detail::SG, h);
        h.parallel_for(sycl::nd_range<1>{size_t(M) * detail::WG, detail::WG},
                       detail::CollapseNorm<false>{{}, x_streams, pre_prev, norm_w, out_normed, nullptr,
                                                   rms_eps, partials});
    });
}

// DSpark input taps at entry to target blocks 37, 38 and 39 (deepseek4.cpp::build_hc_mean).
inline sycl::event launch_dsv41_hc_mean(
    sycl::queue& q, const float* x_streams, float* out_mean, uint32_t M, uint32_t width = D) {
    detail::validate(q, M, width);
    detail::validate_disjoint({{x_streams, size_t(M) * D_FLAT}, {out_mean, size_t(M) * D}});
    return q.parallel_for(sycl::nd_range<1>{size_t(M) * D, detail::WG},
                          detail::Mean{{}, x_streams, out_mean});
}

// DSpark conf_proj consumes the raw collapse and output_w consumes the normalized row
// (dflash.cpp:1591-1598). Both come from the same FP32 value in one kernel.
inline sycl::event launch_dsv41_hc_collapse_and_rmsnorm(
    sycl::queue& q, const float* x_streams, const float* pre_prev, const float* norm_w,
    float* out_unnormed, float* out_normed, uint32_t M, uint32_t width = D, float rms_eps = kRmsEps) {
    detail::validate(q, M, width);
    detail::validate_disjoint({{x_streams, size_t(M) * D_FLAT}, {pre_prev, size_t(M) * S}, {norm_w, D},
                               {out_unnormed, size_t(M) * D}, {out_normed, size_t(M) * D}});
    if (!(rms_eps > 0.0f) || !std::isfinite(rms_eps))
        throw std::invalid_argument("invalid DSV41 HC RMS epsilon");
    return q.submit([&](sycl::handler& h) {
        detail::Partials partials(detail::SG, h);
        h.parallel_for(sycl::nd_range<1>{size_t(M) * detail::WG, detail::WG},
                       detail::CollapseNorm<true>{{}, x_streams, pre_prev, norm_w, out_normed, out_unnormed,
                                                  rms_eps, partials});
    });
}

inline sycl::event launch_dsv41_hc_post_combine(
    sycl::queue& q, const float* f_out, const float* residual_streams, const float* post,
    const float* c_mat, float* out_streams, uint32_t M, uint32_t width = D) {
    detail::validate(q, M, width);
    if (!f_out || !residual_streams || !post || !c_mat || !out_streams ||
        out_streams == f_out || out_streams == post || out_streams == c_mat)
        throw std::invalid_argument("invalid DSV41 HC post buffers");
    return q.parallel_for(sycl::nd_range<1>{size_t(M) * D, detail::WG},
                          detail::PostCombine{{}, f_out, residual_streams, post, c_mat, out_streams});
}

} // namespace b70::dsv41_hc
