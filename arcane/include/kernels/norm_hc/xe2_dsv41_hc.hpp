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

inline void validate_extent(uint32_t m, uint32_t width) {
    if (!m || width != D || size_t(m) > SIZE_MAX / sizeof(float) / D_FLAT)
        throw std::invalid_argument("DSV41 HC expects [M>0, 4, 5120]");
}

inline void validate(sycl::queue& q, uint32_t m, uint32_t width) {
    if (!q.is_in_order()) throw std::invalid_argument("DSV41 HC requires an in-order queue");
    validate_extent(m, width);
}

struct FloatRange {
    const float* ptr;
    size_t count;
};

// validate() bounds every count by M * D_FLAT. Check partial aliases too.
// The optional exception applies only to the specific pair of buffer slots (allow_idx_a, allow_idx_b)
// when they hold the exact same base pointer, so a 3rd buffer aliased to that pointer still fails.
inline void validate_disjoint(std::initializer_list<FloatRange> buffers, size_t allow_idx_a = SIZE_MAX,
                              size_t allow_idx_b = SIZE_MAX) {
    for (auto i = buffers.begin(); i != buffers.end(); ++i) {
        const size_t idx_i = size_t(i - buffers.begin());
        const uintptr_t x = reinterpret_cast<uintptr_t>(i->ptr);
        const size_t bytes = i->count * sizeof(float);
        if (!i->ptr || bytes > UINTPTR_MAX - x)
            throw std::invalid_argument("invalid DSV41 HC buffer");
        for (auto j = buffers.begin(); j != i; ++j) {
            const size_t idx_j = size_t(j - buffers.begin());
            const uintptr_t y = reinterpret_cast<uintptr_t>(j->ptr);
            const bool pair_allowed = (idx_i == allow_idx_a && idx_j == allow_idx_b) ||
                                      (idx_i == allow_idx_b && idx_j == allow_idx_a);
            if (pair_allowed && i->ptr == j->ptr)
                continue;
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

// ---------------------------------------------------------------------------
// Wave-20N fast paths. Every kernel below reproduces the reference kernels
// above bit for bit (memcmp == 0): each lane l still folds j = l + 256*k in
// ascending k, the same SG16 butterflies run in the same subgroup order, and
// the epilogue arithmetic is spelled identically. Only the mapping of
// (row, output) pairs to work-groups and the reuse of loaded data change.
// ---------------------------------------------------------------------------

inline void validate_sinkhorn_params(float hc_eps, int sinkhorn_iters) {
    if (!(hc_eps > 0.0f) || !std::isfinite(hc_eps) || sinkhorn_iters <= 0)
        throw std::invalid_argument("invalid DSV41 HC Sinkhorn parameters");
}

inline void validate_rms_eps(float rms_eps) {
    if (!(rms_eps > 0.0f) || !std::isfinite(rms_eps))
        throw std::invalid_argument("invalid DSV41 HC RMS epsilon");
}

// Identical arithmetic to Sinkhorn::operator() for one 16-lane subgroup.
inline float sinkhorn16(sycl::sub_group sg, float v, float eps, int iters) {
    const uint32_t lane = sg.get_local_linear_id();
    const uint32_t row = lane / S * S, col = lane % S;
    float max_v = sycl::fmax(v, sycl::permute_group_by_xor(sg, v, 1));
    max_v = sycl::fmax(max_v, sycl::permute_group_by_xor(sg, max_v, 2));
    v = sycl::exp(v - max_v);
    v = v / sum4<1>(sg, v, row) + eps;
    v /= sum4<S>(sg, v, col) + eps;
    for (int i = 1; i < iters; ++i) {
        v /= sum4<1>(sg, v, row) + eps;
        v /= sum4<S>(sg, v, col) + eps;
    }
    return v;
}

// One work-group owns MT token rows x NOUT consecutive outputs. Rows past M
// are clamped to M-1 for loads and never stored. With NOUT == MIX_OUT the
// group also holds all 16 logits of each row and runs Sinkhorn in place.
template<uint32_t MT, uint32_t NOUT, bool Fuse, uint32_t Unroll>
struct ProjectTile : Properties {
    static_assert(MT >= 1 && MT <= SG && MIX_OUT % NOUT == 0 && (!Fuse || NOUT == MIX_OUT));
    static constexpr uint32_t kGroups = MIX_OUT / NOUT;
    static constexpr uint32_t kPartials = MT * NOUT * SG;
    static constexpr uint32_t kLogits = Fuse ? MT * S * S : 1;

    const float *streams, *fn, *scale, *base;
    float *pre, *post, *comb;
    float eps;
    int iters;
    uint32_t M;
    Partials partials, logits;

    void operator()(sycl::nd_item<1> it) const {
        const size_t g = it.get_group(0);
        const size_t m0 = g / kGroups * MT;
        const uint32_t k0 = uint32_t(g % kGroups) * NOUT;
        const uint32_t l = it.get_local_linear_id();
        const auto sg = it.get_sub_group();
        const uint32_t lane = sg.get_local_linear_id(), sid = sg.get_group_linear_id();

        const float* x[MT];
#pragma unroll
        for (uint32_t t = 0; t < MT; ++t) x[t] = streams + sycl::min(m0 + t, size_t(M) - 1) * D_FLAT;

        float ss[MT];
#pragma unroll
        for (uint32_t t = 0; t < MT; ++t) ss[t] = 0.0f;
#pragma unroll Unroll
        for (uint32_t j = l; j < D_FLAT; j += WG) {
#pragma unroll
            for (uint32_t t = 0; t < MT; ++t) ss[t] += x[t][j] * x[t][j];
        }
#pragma unroll
        for (uint32_t t = 0; t < MT; ++t) {
            const float sub = sum16(sg, ss[t]);
            if (lane == 0) partials[t * SG + sid] = sub;
        }
        it.barrier(sycl::access::fence_space::local_space);
        float r[MT];
#pragma unroll
        for (uint32_t t = 0; t < MT; ++t)
            r[t] = sycl::rsqrt(sum16(sg, partials[t * SG + lane]) / D_FLAT + kMixRmsEps);

        float acc[MT][NOUT];
#pragma unroll
        for (uint32_t t = 0; t < MT; ++t)
#pragma unroll
            for (uint32_t o = 0; o < NOUT; ++o) acc[t][o] = 0.0f;
        const float* w = fn + size_t(k0) * D_FLAT;
#pragma unroll Unroll
        for (uint32_t j = l; j < D_FLAT; j += WG) {
            float v[MT];
#pragma unroll
            for (uint32_t t = 0; t < MT; ++t) v[t] = x[t][j] * r[t];
#pragma unroll
            for (uint32_t o = 0; o < NOUT; ++o) {
                const float wj = w[o * D_FLAT + j];
#pragma unroll
                for (uint32_t t = 0; t < MT; ++t) acc[t][o] += wj * v[t];
            }
        }

        it.barrier(sycl::access::fence_space::local_space); // retire all RMS reads before reuse
#pragma unroll
        for (uint32_t t = 0; t < MT; ++t)
#pragma unroll
            for (uint32_t o = 0; o < NOUT; ++o) {
                const float sub = sum16(sg, acc[t][o]);
                if (lane == 0) partials[(t * NOUT + o) * SG + sid] = sub;
            }
        it.barrier(sycl::access::fence_space::local_space);
        for (uint32_t idx = sid; idx < MT * NOUT; idx += SG) {
            const uint32_t t = idx / NOUT, i = k0 + idx % NOUT;
            const size_t m = m0 + t;
            const float dot = sum16(sg, partials[idx * SG + lane]);
            if (lane == 0) {
                const float mix = dot * scale[i < S ? 0 : i < 2 * S ? 1 : 2] + base[i];
                if (i < 2 * S) {
                    if (m < M) {
                        const float sigmoid = 1.0f / (1.0f + sycl::exp(-mix));
                        if (i < S) pre[m * S + i] = sigmoid + eps;
                        else post[m * S + i - S] = 2.0f * sigmoid;
                    }
                } else if constexpr (Fuse) {
                    logits[t * S * S + i - 2 * S] = mix;
                } else if (m < M) {
                    comb[m * S * S + i - 2 * S] = mix;
                }
            }
        }
        if constexpr (Fuse) {
            it.barrier(sycl::access::fence_space::local_space);
            if (sid < MT && m0 + sid < M) {
                const float v = sinkhorn16(sg, logits[sid * S * S + lane], eps, iters);
                comb[(m0 + sid) * S * S + lane] = v;
            }
        }
    }
};

// Same values as CollapseNorm<SaveCollapse>, but every lane keeps its 20
// collapsed values in registers so x_streams is read once instead of twice.
template<bool SaveCollapse>
struct CollapseNormCached : Properties {
    static constexpr uint32_t kElems = D / WG;
    const float *streams, *pre_prev, *norm_w;
    float *out, *unnormed;
    float eps;
    Partials partials;

    void operator()(sycl::nd_item<1> it) const {
        const size_t m = it.get_group(0);
        const uint32_t l = it.get_local_linear_id();
        const float* x = streams + m * D_FLAT;
        const float* p = pre_prev + m * S;
        float h[kElems];
        float ss = 0.0f;
#pragma unroll
        for (uint32_t i = 0; i < kElems; ++i) {
            h[i] = collapse(x + l + WG * i, p);
            ss += h[i] * h[i];
        }
        const float r = sycl::rsqrt(sum256(it, partials, ss) / D + eps);
#pragma unroll
        for (uint32_t i = 0; i < kElems; ++i) {
            const uint32_t d = l + WG * i;
            if constexpr (SaveCollapse) unnormed[m * D + d] = h[i];
            out[m * D + d] = (h[i] * r) * norm_w[d];
        }
    }
};

// PostCombine with Vec consecutive d per work-item. Per-element arithmetic is
// spelled exactly as in PostCombine; one work-item still reads every source
// stream at its d before writing any destination, so out == res stays exact.
template<uint32_t Vec>
struct PostCombineVec : Properties {
    using V = sycl::vec<float, Vec>;
    const float *f, *res, *post, *comb;
    float* out;

    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id() * Vec, m = i / D;
        const size_t off = m * D_FLAT + i % D;
        const float* c = comb + m * S * S;
        const V x0 = *reinterpret_cast<const V*>(res + off);
        const V x1 = *reinterpret_cast<const V*>(res + off + D);
        const V x2 = *reinterpret_cast<const V*>(res + off + 2 * D);
        const V x3 = *reinterpret_cast<const V*>(res + off + 3 * D);
        const V y = *reinterpret_cast<const V*>(f + i);
#pragma unroll
        for (uint32_t j = 0; j < S; ++j) {
            const float cj0 = c[j], cj1 = c[S + j], cj2 = c[2 * S + j], cj3 = c[3 * S + j];
            const float pj = post[m * S + j];
            V o;
#pragma unroll
            for (int e = 0; e < int(Vec); ++e) {
                const float r = cj0 * x0[e] + cj1 * x1[e] + cj2 * x2[e] + cj3 * x3[e];
                o[e] = pj * y[e] + r;
            }
            *reinterpret_cast<V*>(out + off + j * D) = o;
        }
    }
};

template<uint32_t MT, uint32_t NOUT, bool Fuse, uint32_t Unroll>
inline sycl::event launch_project_tile(sycl::queue& q, const float* x_streams, const float* w_fn, const float* w_scale,
                                const float* w_base, float* out_pre, float* out_post, float* out_c, uint32_t M,
                                float hc_eps, int sinkhorn_iters) {
    using K = ProjectTile<MT, NOUT, Fuse, Unroll>;
    const size_t groups = (size_t(M) + MT - 1) / MT * K::kGroups;
    sycl::event e = q.submit([&](sycl::handler& h) {
        Partials partials(K::kPartials, h), logits(K::kLogits, h);
        h.parallel_for(sycl::nd_range<1>{groups * WG, WG},
                       K{{}, x_streams, w_fn, w_scale, w_base, out_pre, out_post, out_c, hc_eps, sinkhorn_iters,
                         M, partials, logits});
    });
    if constexpr (!Fuse)
        e = q.parallel_for(sycl::nd_range<1>{size_t(M) * SG, SG}, Sinkhorn{{}, out_c, hc_eps, sinkhorn_iters});
    return e;
}

// Wave-20N tile plan from the Card-4 sweep (B70_W20N_SWEEP=1 in
// tests/test_dsv41_w20n_hc_gpu.cpp; reference 2 outputs/WG, unroll 4):
//   M<=2  1 output/WG, unroll 16 (more groups in flight; M=1 13.2 -> 10.3 us)
//   M<=16 3 outputs/WG, unroll 16 (M=6 15.6 -> 12.8 us)
//   M<=24 2 rows x 3 outputs (M=24 33.1 -> 19.6 us)
//   else  4 rows x 6 outputs: fn read M/4 times, x 4x (M=512 633 -> 166 us)
// Fused Sinkhorn (NOUT=24) was exact but slower at every M (one group per row).
inline sycl::event launch_mix_fast(sycl::queue& q, const float* x, const float* fn, const float* scale,
                                   const float* base, float* pre, float* post, float* comb, uint32_t M,
                                   float hc_eps, int iters) {
    if (M <= 2) return launch_project_tile<1, 1, false, 16>(q, x, fn, scale, base, pre, post, comb, M, hc_eps, iters);
    if (M <= 16) return launch_project_tile<1, 3, false, 16>(q, x, fn, scale, base, pre, post, comb, M, hc_eps, iters);
    if (M <= 24) return launch_project_tile<2, 3, false, 8>(q, x, fn, scale, base, pre, post, comb, M, hc_eps, iters);
    return launch_project_tile<4, 6, false, 4>(q, x, fn, scale, base, pre, post, comb, M, hc_eps, iters);
}

// PostCombineVec<4> wins on Card 4 only in this band (M=16 2.6 -> 1.8 us,
// M=64 6.9 -> 4.4 us). Below it the launch dominates; above it both kernels
// run at memory bandwidth and tie, so the reference kernel is kept there.
inline bool post_combine_fast_ok(uint32_t M) { return M >= 16 && M <= 128; }

inline bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

// Wave-20Y: one work-group owns a token. Each lane preserves PostCombine's
// read-all-then-write-all in-place contract at d = l + 256*i, then folds the
// same 20 collapsed values and uses the same sum256 reduction as
// CollapseNormCached. Only the redundant stream read and second launch vanish.
struct PostCombineCollapseRmsNorm : Properties {
    static constexpr uint32_t kElems = D / WG;
    const float *f, *res, *post, *comb, *pre_next, *norm_w;
    float *out_streams, *out;
    float eps;
    Partials partials;

    void operator()(sycl::nd_item<1> it) const {
        const size_t m = it.get_group(0);
        const uint32_t l = it.get_local_linear_id();
        const float* x = res + m * D_FLAT;
        float* o = out_streams + m * D_FLAT;
        float c[S * S], pj[S], p[S];
#pragma unroll
        for (uint32_t j = 0; j < S * S; ++j) c[j] = comb[m * S * S + j];
#pragma unroll
        for (uint32_t j = 0; j < S; ++j) {
            pj[j] = post[m * S + j];
            p[j] = pre_next[m * S + j];
        }
        float h[kElems];
        float ss = 0.0f;
#pragma unroll
        for (uint32_t i = 0; i < kElems; ++i) {
            const uint32_t d = l + WG * i;
            const float x0 = x[d], x1 = x[D + d], x2 = x[2 * D + d], x3 = x[3 * D + d];
            const float y = f[m * D + d];
            float s[S];
#pragma unroll
            for (uint32_t j = 0; j < S; ++j) {
                const float r = c[j] * x0 + c[S + j] * x1 + c[2 * S + j] * x2 + c[3 * S + j] * x3;
                s[j] = pj[j] * y + r;
            }
#pragma unroll
            for (uint32_t j = 0; j < S; ++j) o[j * D + d] = s[j];
            h[i] = p[0] * s[0] + p[1] * s[1] + p[2] * s[2] + p[3] * s[3];
            ss += h[i] * h[i];
        }
        const float r = sycl::rsqrt(sum256(it, partials, ss) / D + eps);
#pragma unroll
        for (uint32_t i = 0; i < kElems; ++i) {
            const uint32_t d = l + WG * i;
            out[m * D + d] = (h[i] * r) * norm_w[d];
        }
    }
};

// ---------------------------------------------------------------------------
// Wave-21G single-pass mix (Balanced, opt-in, NOT bit-exact). Uses
// dot(w, x * r) == r * dot(w, x): x_streams is read once while the group
// accumulates the row's sum of squares and all 24 dots, then scales by r.
// Lane l owns token row m0 + l; each of the NSG subgroups owns a contiguous
// D_FLAT / NSG column slice. w is loaded lane-strided (one coalesced 64-byte
// row per output) and broadcast per column with select_from_group, so a w
// element feeds 16 rows. The NSG partial vectors fold in a fixed SLM tree
// (deterministic run to run), then one subgroup per row runs Sinkhorn.
// ---------------------------------------------------------------------------
template<uint32_t NSG>
struct MixSinglePass : Properties {
    static constexpr uint32_t kRows = SG;
    static constexpr uint32_t kAcc = MIX_OUT + 1; // 24 dots + sum of squares
    static constexpr uint32_t kCols = D_FLAT / NSG;
    static constexpr uint32_t kStep = SG;
    static constexpr uint32_t kRed = NSG / 2 * kAcc * SG;
    static_assert(NSG >= kRows && (NSG & (NSG - 1)) == 0 && kCols % kStep == 0);
    static_assert(kRows * kAcc <= kRed);

    const float *streams, *fn, *scale, *base;
    float *pre, *post, *comb;
    float eps;
    int iters;
    uint32_t M;
    Partials red;

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const uint32_t lane = sg.get_local_linear_id(), sid = sg.get_group_linear_id();
        const size_t m0 = size_t(it.get_group(0)) * kRows;
        const size_t row = sycl::min(m0 + lane, size_t(M) - 1);
        const uint32_t c0 = sid * kCols;
        const float* x = streams + row * D_FLAT + c0;
        const float* w = fn + c0 + lane;

        float acc[kAcc];
#pragma unroll
        for (uint32_t o = 0; o < kAcc; ++o) acc[o] = 0.0f;
        for (uint32_t jb = 0; jb < kCols; jb += kStep) {
            float xv[kStep];
#pragma unroll
            for (uint32_t q4 = 0; q4 < kStep / 4; ++q4) {
                const auto v = *reinterpret_cast<const sycl::vec<float, 4>*>(x + jb + 4 * q4);
#pragma unroll
                for (int e = 0; e < 4; ++e) xv[4 * q4 + e] = v[e];
            }
            float wv[MIX_OUT];
#pragma unroll
            for (uint32_t o = 0; o < MIX_OUT; ++o) wv[o] = w[o * D_FLAT + jb];
#pragma unroll
            for (uint32_t jj = 0; jj < kStep; ++jj) {
                const float xj = xv[jj];
                acc[MIX_OUT] = sycl::fma(xj, xj, acc[MIX_OUT]);
#pragma unroll
                for (uint32_t o = 0; o < MIX_OUT; ++o)
                    acc[o] = sycl::fma(xj, sycl::select_from_group(sg, wv[o], jj), acc[o]);
            }
        }

        for (uint32_t h = NSG / 2; h >= 1; h /= 2) {
            if (sid >= h && sid < 2 * h)
#pragma unroll
                for (uint32_t o = 0; o < kAcc; ++o) red[((sid - h) * kAcc + o) * SG + lane] = acc[o];
            it.barrier(sycl::access::fence_space::local_space);
            if (sid < h)
#pragma unroll
                for (uint32_t o = 0; o < kAcc; ++o) acc[o] += red[(sid * kAcc + o) * SG + lane];
            it.barrier(sycl::access::fence_space::local_space);
        }
        if (sid == 0) {
            const float r = sycl::rsqrt(acc[MIX_OUT] / D_FLAT + kMixRmsEps);
#pragma unroll
            for (uint32_t i = 0; i < MIX_OUT; ++i)
                red[lane * kAcc + i] = (acc[i] * r) * scale[i < S ? 0 : i < 2 * S ? 1 : 2] + base[i];
        }
        it.barrier(sycl::access::fence_space::local_space);
        if (sid < kRows && m0 + sid < M) {
            const size_t m = m0 + sid;
            if (lane < 2 * S) {
                const float sigmoid = 1.0f / (1.0f + sycl::exp(-red[sid * kAcc + lane]));
                if (lane < S) pre[m * S + lane] = sigmoid + eps;
                else post[m * S + lane - S] = 2.0f * sigmoid;
            }
            comb[m * S * S + lane] = sinkhorn16(sg, red[sid * kAcc + 2 * S + lane], eps, iters);
        }
    }
};

template<uint32_t NSG>
inline sycl::event launch_mix_single_pass(sycl::queue& q, const float* x, const float* fn, const float* scale,
                                          const float* base, float* pre, float* post, float* comb, uint32_t M,
                                          float hc_eps, int iters) {
    using K = MixSinglePass<NSG>;
    const size_t groups = (size_t(M) + K::kRows - 1) / K::kRows;
    return q.submit([&](sycl::handler& h) {
        Partials red(K::kRed, h);
        h.parallel_for(sycl::nd_range<1>{groups * NSG * SG, NSG * SG},
                       K{{}, x, fn, scale, base, pre, post, comb, hc_eps, iters, M, red});
    });
}

// Wave-21G Card-4 sweep (B70_W21G_SWEEP=1 in tests/test_dsv41_w21g_hc_dpas_mix_gpu.cpp,
// incumbent launch_mix_fast vs single pass NSG=32): M=128 35.0 vs 51.4 us (incumbent
// wins), M=160 58.8 vs 51.8, M=256 65.1 vs 54.3, M=512 162.1 vs 90.1 us. The single pass
// has a ~48 us per-group floor, so it engages only from M=160. NSG=64 is within 3%
// at M<=256 and 7% slower at M=512; NSG=16 is slower everywhere.
inline constexpr uint32_t kMixSinglePassSubgroups = 32;
inline constexpr uint32_t kMixSinglePassMinM = 160;

inline bool mix_single_pass_ok(sycl::queue& q, const float* x, uint32_t M) {
    return M >= kMixSinglePassMinM && aligned16(x) &&
           q.get_device().get_info<sycl::info::device::max_work_group_size>() >= kMixSinglePassSubgroups * SG;
}

// Only the exact residual/out_streams alias is legal. Check both against all
// other ranges, including partial overlaps, without rejecting that alias.
inline void validate_post_combine_collapse_io(
    const float* f, const float* res, const float* post, const float* comb, const float* pre_next,
    const float* norm_w, const float* out_streams, const float* out_normed, uint32_t M) {
    const size_t ns = size_t(M) * D_FLAT, nd = size_t(M) * D, nc = size_t(M) * S;
    validate_disjoint({{res, ns}, {f, nd}, {post, nc}, {comb, nc * S}, {pre_next, nc}, {norm_w, D},
                       {out_streams, ns}, {out_normed, nd}}, 0, 6);
}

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
    float hc_eps = kHcEps, int sinkhorn_iters = kSinkhornIters, bool fast = true,
    bool single_pass_fast = false) {
    detail::validate(q, M, width);
    if (!x_streams || !w_fn || !w_scale || !w_base || !out_pre || !out_post || !out_c ||
        out_pre == out_post || out_pre == out_c || out_post == out_c ||
        out_pre == x_streams || out_pre == w_fn || out_pre == w_scale || out_pre == w_base ||
        out_post == x_streams || out_post == w_fn || out_post == w_scale || out_post == w_base ||
        out_c == x_streams || out_c == w_fn || out_c == w_scale || out_c == w_base)
        throw std::invalid_argument("invalid DSV41 HC mix buffers");
    detail::validate_sinkhorn_params(hc_eps, sinkhorn_iters);
    // Wave-21G Balanced opt-in: not bit-exact with the paths below (see
    // detail::MixSinglePass). Ineligible shapes take the unchanged paths.
    if (single_pass_fast && detail::mix_single_pass_ok(q, x_streams, M)) {
        return detail::launch_mix_single_pass<detail::kMixSinglePassSubgroups>(
            q, x_streams, w_fn, w_scale, w_base, out_pre, out_post, out_c, M, hc_eps, sinkhorn_iters);
    }
    if (fast) {
        return detail::launch_mix_fast(q, x_streams, w_fn, w_scale, w_base, out_pre, out_post, out_c, M, hc_eps,
                                       sinkhorn_iters);
    }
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
    float* out_normed, uint32_t M, uint32_t width = D, float rms_eps = kRmsEps, bool fast = true) {
    detail::validate(q, M, width);
    if (!x_streams || !pre_prev || !norm_w || !out_normed ||
        out_normed == x_streams || out_normed == pre_prev || out_normed == norm_w)
        throw std::invalid_argument("invalid DSV41 HC collapse buffers");
    detail::validate_rms_eps(rms_eps);
    return q.submit([&](sycl::handler& h) {
        detail::Partials partials(detail::SG, h);
        const sycl::nd_range<1> range{size_t(M) * detail::WG, detail::WG};
        if (fast)
            h.parallel_for(range, detail::CollapseNormCached<false>{{}, x_streams, pre_prev, norm_w, out_normed,
                                                                    nullptr, rms_eps, partials});
        else
            h.parallel_for(range, detail::CollapseNorm<false>{{}, x_streams, pre_prev, norm_w, out_normed, nullptr,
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
    float* out_unnormed, float* out_normed, uint32_t M, uint32_t width = D, float rms_eps = kRmsEps,
    bool fast = true) {
    detail::validate(q, M, width);
    detail::validate_disjoint({{x_streams, size_t(M) * D_FLAT}, {pre_prev, size_t(M) * S}, {norm_w, D},
                               {out_unnormed, size_t(M) * D}, {out_normed, size_t(M) * D}});
    detail::validate_rms_eps(rms_eps);
    return q.submit([&](sycl::handler& h) {
        detail::Partials partials(detail::SG, h);
        const sycl::nd_range<1> range{size_t(M) * detail::WG, detail::WG};
        if (fast)
            h.parallel_for(range, detail::CollapseNormCached<true>{{}, x_streams, pre_prev, norm_w, out_normed,
                                                                   out_unnormed, rms_eps, partials});
        else
            h.parallel_for(range, detail::CollapseNorm<true>{{}, x_streams, pre_prev, norm_w, out_normed, out_unnormed,
                                                  rms_eps, partials});
    });
}

inline sycl::event launch_dsv41_hc_post_combine(
    sycl::queue& q, const float* f_out, const float* residual_streams, const float* post,
    const float* c_mat, float* out_streams, uint32_t M, uint32_t width = D, bool fast = true) {
    detail::validate(q, M, width);
    if (!f_out || !residual_streams || !post || !c_mat || !out_streams ||
        out_streams == f_out || out_streams == post || out_streams == c_mat)
        throw std::invalid_argument("invalid DSV41 HC post buffers");
    if (fast && detail::post_combine_fast_ok(M) && detail::aligned16(f_out) &&
        detail::aligned16(residual_streams) && detail::aligned16(out_streams))
        return q.parallel_for(sycl::nd_range<1>{size_t(M) * D / 4, detail::WG},
                              detail::PostCombineVec<4>{{}, f_out, residual_streams, post, c_mat, out_streams});
    return q.parallel_for(sycl::nd_range<1>{size_t(M) * D, detail::WG},
                          detail::PostCombine{{}, f_out, residual_streams, post, c_mat, out_streams});
}

inline sycl::event launch_dsv41_hc_post_combine_collapse_rmsnorm(
    sycl::queue& q, const float* f_out, const float* residual_streams,
    const float* post, const float* c_mat, const float* pre_next, const float* norm_w,
    float* out_streams, float* out_normed, uint32_t M,
    uint32_t width = D, float rms_eps = kRmsEps, bool fast = true) {
    detail::validate(q, M, width);
    detail::validate_rms_eps(rms_eps);
    detail::validate_post_combine_collapse_io(f_out, residual_streams, post, c_mat, pre_next, norm_w,
                                               out_streams, out_normed, M);
    // Below 256 rows the incumbent's 20 post-combine work-groups per token
    // outperform a single fused work-group despite the second launch. Keep the
    // exact same dispatch as the sequential public entry points in that band.
    if (M < 256) {
        launch_dsv41_hc_post_combine(q, f_out, residual_streams, post, c_mat, out_streams, M, width, fast);
        return launch_dsv41_hc_collapse_rmsnorm(q, out_streams, pre_next, norm_w, out_normed, M, width,
                                                rms_eps, fast);
    }
    return q.submit([&](sycl::handler& h) {
        detail::Partials partials(detail::SG, h);
        h.parallel_for(sycl::nd_range<1>{size_t(M) * detail::WG, detail::WG},
                       detail::PostCombineCollapseRmsNorm{{}, f_out, residual_streams, post, c_mat, pre_next,
                                                          norm_w, out_streams, out_normed, rms_eps, partials});
    });
}

} // namespace b70::dsv41_hc
