#pragma once
// Wave-26B. Included by inkling2_dflash2.hpp after the shared geometry and
// reference arithmetic. B70_INK_DF2_FAST=0 selects the original pack and kernels.
#ifndef B70_XE_LPG
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
namespace b70::ink_df2::fast {
inline bool enabled(const sycl::queue& q) {
    static const bool on = env_flag("B70_INK_DF2_FAST", true);
    return on && q.is_in_order();
}

inline bool aligned(const void* p) {
    return p && (reinterpret_cast<uintptr_t>(p) & 63u) == 0;
}

static_assert(B == 8 && E % 256 == 0 && QD % 256 == 0 && KVD % 32 == 0 && F % 16 == 0 && CPROJ % 16 == 0);

namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using hf = sycl::half;

// As in qwen4_df2_fast.hpp, match the SIMT sycl::exp by splitting x * log2(e)
// into an integer and a remainder. A direct es::exp changes the low bits.
template <int N>
ESIMD_INLINE es::simd<float, N> exp_simt(es::simd<float, N> x) SYCL_ESIMD_FUNCTION {
    const es::simd<float, N> log2e = sycl::bit_cast<float>(0x3FB8AA3Bu);
    const es::simd<float, N> ln2hi = sycl::bit_cast<float>(0xBF317200u);
    const es::simd<float, N> ln2lo = sycl::bit_cast<float>(0xB5BFBE8Eu);
    const es::simd<float, N> w = es::trunc<float>(es::simd<float, N>(x * log2e));
    const es::simd<float, N> f = esx::fma(w, ln2lo, esx::fma(w, ln2hi, x));
    es::simd<float, N> r = es::exp2(w) * es::exp2(es::simd<float, N>(f * log2e));
    r.merge(es::simd<float, N>(0.0f), x < sycl::bit_cast<float>(0xC2D20000u));
    r.merge(es::simd<float, N>(INFINITY), x > sycl::bit_cast<float>(0x42D20000u));
    return r;
}

// Inkling packs adjacent K values in the low and high nibbles of each byte.
// Build the exactly representable halves 1024 + nibble, then subtract 1032.
// Multiplication by an integer in [-8, 7] rounds just once to the DPAS half.
ESIMD_INLINE es::simd<hf, 256> unpack(es::simd<uint32_t, 32> words, es::simd<hf, 32> d) SYCL_ESIMD_FUNCTION {
    es::simd<hf, 256> b;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        es::simd<uint32_t, 16> w = words.select<16, 1>((i / 4) * 16);
        w >>= 8 * (i % 4);
        es::simd<uint32_t, 16> h = 0x64006400u | (w & 15u) | ((w & 240u) << 12);
        es::simd<hf, 32> a = h.bit_cast_view<hf>() - hf(1032.f);
        b.select<32, 1>(i * 32) = a * d;
    }
    return b;
}

// One work-group owns one or two 16-column tiles. Each of its eight threads
// owns the same K slice as one Q4GemmK subgroup, then sums one row in order.
enum class Kind { GateUp, Qkv, Out, Conv };

template<Kind Op>
struct Projection {
    const uint32_t *w0, *w1, *w2;
    const uint16_t* x;
    const float* fp32;
    float *y0, *y1, *y2;
    uint16_t* act;
    static constexpr bool gate = Op == Kind::GateUp, qkv = Op == Kind::Qkv;
    static constexpr int K = Op == Kind::Out ? QD : E;
    static constexpr int N = gate || qkv ? 2 : 1;
    static constexpr int groups = (gate ? F : qkv ? (QD + 2 * KVD) / 2 : Op == Kind::Conv ? CPROJ : E) / 16;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int kb = K / 32, steps = kb / 8;
        es::slm_init<N * 8 * 512>();
        const int tid = it.get_local_id(0);
        int tile = it.get_group(0) * (qkv ? 2 : 1);
        int rows = Op == Kind::Conv ? CPROJ : E;
        const uint32_t* w = w0;
        float* out = y0;
        if constexpr (qkv) {
            rows = QD;
            if (tile >= QD / 16) {
                tile -= QD / 16;
                rows = KVD;
                w = w1;
                out = y1;
                if (tile >= KVD / 16) {
                    tile -= KVD / 16;
                    w = w2;
                    out = y2;
                }
            }
        }
        es::simd<float, 128> acc[N];
        acc[0] = 0.f;
        if constexpr (N == 2) acc[1] = 0.f;
#pragma unroll 3
        for (int i = 0; i < steps; ++i) {
            const int b = tid * steps + i;
            es::simd<uint16_t, 256> xx;
            if constexpr (Op != Kind::Out) xx = esx::lsc_load_2d<uint16_t, 32, 8, 1, false, false>(
                x, E * 2 - 1, 7, E * 2 - 1, b * 32, 0);
#pragma unroll
            for (int j = 0; j < N; ++j) {
                const uint32_t* base = (gate && j ? w1 : w) + (tile + (qkv ? j : 0)) * kb * 72;
                const uint32_t* p = base + b * 64;
                auto codes = es::block_load<uint32_t, 64>(p, es::properties{
                    es::cache_hint_L1<es::cache_hint::uncached>, es::cache_hint_L2<es::cache_hint::cached>});
                auto ds = es::block_load<uint32_t, 8>(base + kb * 64 + b * 8, es::properties{
                    es::cache_hint_L1<es::cache_hint::uncached>, es::cache_hint_L2<es::cache_hint::cached>});
                es::simd<hf, 32> d;
                d.select<16, 2>(0) = ds.bit_cast_view<hf>();
                d.select<16, 2>(1) = ds.bit_cast_view<hf>();
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    es::simd<hf, 128> a;
                    if constexpr (Op == Kind::Out) {
                        // Same rounding as Q4InputK. The attention output is still FP32 here.
                        a = esx::lsc_load_2d<float, 16, 8, 1, false, false>(
                            fp32, K * 4 - 1, 7, K * 4 - 1, b * 32 + h * 16, 0);
                    } else a = xx.bit_cast_view<hf, 8, 32>().select<8, 1, 16, 1>(0, h * 16).bit_cast_view<hf>();
                    acc[j] = xmx::dpas<8, 8, float>(acc[j], unpack(codes.select<32, 1>(h * 32), d), a);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < N; ++j) {
            es::slm_block_store<float, 64>((j * 8 + tid) * 512, acc[j].template select<64, 1>(0));
            es::slm_block_store<float, 64>((j * 8 + tid) * 512 + 256, acc[j].template select<64, 1>(64));
        }
        es::barrier();
        es::simd<float, 16> y[N];
#pragma unroll
        for (int j = 0; j < N; ++j) {
            y[j] = 0.f;
#pragma unroll
            for (int s = 0; s < 8; ++s) y[j] += es::slm_block_load<float, 16>((j * 8 + s) * 512 + tid * 64);
        }
        if constexpr (gate) {
            es::simd<float, 16> den = 1.0f + exp_simt<16>(-y[0]);
            es::simd<hf, 16> h = es::div_ieee(y[0], den) * y[1];
            es::block_store<uint16_t, 16>(act + tid * F + tile * 16, h.bit_cast_view<uint16_t>());
        } else {
#pragma unroll
            for (int j = 0; j < N; ++j)
                es::block_store<float, 16>(out + tid * rows + (tile + j) * 16, y[j]);
        }
    }
};

template<Kind Op>
inline void launch(sycl::queue& q, Projection<Op> kernel) {
    prof_emit(q.parallel_for(sycl::nd_range<1>(Projection<Op>::groups * 8, 8), kernel));
}

namespace dense = inkling_ops::dense_detail;
static_assert(NL == 5 && B == 8 && SG == 16 && KVD * NL <= F && E / 256 >= B);

struct Context {
    const uint32_t* w[2 * NL];  // K, V for each layer
    const float* norm[NL];
    sycl::half *k[NL], *v[NL];
};

// Named arguments avoid a private array of pointers indexed by the layer.
template<class T>
struct Five {
    T a, b, c, d, e;
    T pick(int i) const { return i == 0 ? a : i == 1 ? b : i == 2 ? c : i == 3 ? d : e; }
};
template<class T>
inline Five<T> five(T const* a) { return {a[0], a[1], a[2], a[3], a[4]}; }

// Reuse the original Q8 DPAS segment and ascending fold. For a single row,
// split inline. Otherwise share one split across all tiles and projections.
template<bool FC, int RC>
struct ContextProject : dense::KernelProperties {
    Five<const uint32_t*> w0, w1;
    const float* x;
    const uint16_t* parts;
    float *k, *v;
    int m;
    sycl::local_accessor<float, 1> partial;

    void operator()(sycl::nd_item<1> it) const {
        constexpr int rows = FC ? E : KVD, segs = (FC ? FCAT : E) / 256;
        const int group = it.get_group(0), tile = group % (rows / SG), job = group / (rows / SG);
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id(), s = sg.get_group_linear_id();
        const auto* w = job < NL ? w0.pick(job) : w1.pick(job - NL);
        const dense::RowsJob j{w, x, nullptr, 0, rows, GGML_Q8_0, parts};
        dense::CompactProjectionRows<segs, RC, RC == B> op{{}, {}, m, partial};
        const auto sum = op.template segment<GGML_Q8_0>(j, tile, s, lane);
#pragma unroll
        for (int r = 0; r < RC; ++r) partial[(s * RC + r) * SG + lane] = sum[r];
        it.barrier(sycl::access::fence_space::local_space);
        if (s < m) {
            float y = 0.0f;
#pragma unroll
            for (int g = 0; g < segs; ++g) y += partial[(g * RC + s) * SG + lane];
            ((job & 1) ? v : k)[((job / 2) * B + s) * rows + tile * SG + lane] = y;
        }
    }
};

struct ContextStore : dense::KernelProperties {
    Five<const float*> norm;
    Five<sycl::half*> keys, values;
    const float *freq, *k, *v;
    int pos, m;
    sycl::local_accessor<float, 1> slm;

    void operator()(sycl::nd_item<1> it) const {
        const int g = it.get_group(0), layer = g / (m * HKV), r = (g / HKV) % m;
        const int c = (g % HKV) * HD + it.get_local_id(0);
        const int src = (layer * B + r) * KVD + c, dst = ((pos + r) & (RING - 1)) * KVD + c;
        const float ko = detail::head_norm_rope(it, k[src], norm.pick(layer), freq, pos + r, &slm[0]);
        keys.pick(layer)[dst] = sycl::half(ko);
        values.pick(layer)[dst] = sycl::half(v[src]);
    }
};

template<bool FC>
inline void project(sycl::queue& q, const float* x, const uint32_t* const* w, uint16_t* parts, float* k, float* v, int m) {
    constexpr int cols = FC ? FCAT : E, segs = cols / 256;
    constexpr int groups = (FC ? E : 2 * NL * KVD) / SG;
    if (m > 1) inkling_ops::split_projection_input(q, x, parts, m, cols);
    prof_emit(q.submit([&](sycl::handler& h) {
        auto run = [&]<int RC>() {
            sycl::local_accessor<float, 1> p(segs * RC * SG, h);
            ContextProject<FC, RC> op{{}, {}, {}, x, parts, k, v, m, p};
            if constexpr (FC) op.w0.a = *w;
            else {
                op.w0 = five(w);
                op.w1 = five(w + NL);
            }
            h.parallel_for(sycl::nd_range<1>(groups * segs * SG, segs * SG), op);
        };
        if (m == 1) run.template operator()<2>();
        else run.template operator()<B>();
    }));
}

inline void store(sycl::queue& q, const Context& ctx, const float* freq, const float* k, const float* v, int pos, int m) {
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> slm(HD / SG + HD, h);
        h.parallel_for(sycl::nd_range<1>(NL * m * KVD, HD),
                       ContextStore{{}, five(ctx.norm), five(ctx.k), five(ctx.v), freq, k, v, pos, m, slm});
    }));
}

// Keep the stock 32/64-key span kernels. Inkling splits the Q.K dot into
// four or two chains, unlike the 128-key Qwen4 path. Only the span merge
// changes here. Lanes share each exponential and broadcast in span order.
template<int Cap>
struct Combine : inkling_ops::dense_detail::KernelProperties {
    df2_attn::Geom g;
    void operator()(sycl::nd_item<1> it) const {
        const int row = it.get_group(0), d = it.get_local_id(0);
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id(), base = row * ATTN_NCH_CAP;
        constexpr int planes = (Cap + SG - 1) / SG;
        float m[planes], l[planes], f[planes];
        float mx = -INFINITY;
#pragma unroll
        for (int i = 0; i < planes; ++i) {
            int c = i * SG + lane;
            m[i] = c < g.nch ? g.pM[base + c] : -INFINITY;
            l[i] = c < g.nch ? g.pL[base + c] : 0.f;
        }
#pragma unroll
        for (int c = 0; c < Cap; ++c)
            mx = sycl::max(mx, sycl::select_from_group(sg, m[c / SG], c % SG));
#pragma unroll
        for (int i = 0; i < planes; ++i)
            f[i] = m[i] > -INFINITY && mx > -INFINITY ? sycl::exp(m[i] - mx) : 0.f;
        float su = 0.f, ov = 0.f;
#pragma unroll
        for (int c = 0; c < Cap; ++c) {
            float w = sycl::select_from_group(sg, f[c / SG], c % SG);
            float z = sycl::select_from_group(sg, l[c / SG], c % SG);
            if (c < g.nch) {
                su += z * w;
                ov += g.pO[(base + c) * HD + d] * w;
            }
        }
        int h = row / (B * G), r = row % (B * G);
        g.out[(r / G) * QD + (h * G + r % G) * HD + d] = su > 0.f ? ov / su : 0.f;
    }
};
inline void combine(sycl::queue& q, df2_attn::Geom g) {
    auto run = [&]<int N>() {
        prof_emit(q.parallel_for(sycl::nd_range<1>(B * QD, HD), Combine<N>{{}, g}));
    };
    if (g.nch <= 8) run.template operator()<8>();
    else if (g.nch <= 16) run.template operator()<16>();
    else run.template operator()<32>();
}

inline bool attention(sycl::queue& q, df2_attn::Geom g, const df2_attn::Plan& plan) {
    static_assert(ATTN_NCH_CAP == 32 && G == 4 && HD == df2_attn::HD && B * G == 32);
    if (!enabled(q) || plan.ch != 64 || plan.nch < 7 || plan.nch > ATTN_NCH_CAP ||
        plan.span < 64 || plan.span % 64 || plan.multi != (plan.span > 64) ||
        g.nctx < 0 || g.nctx >= WIN || g.nk != g.nctx + B || plan.nch != 1 + (g.nk - 1) / plan.span ||
        g.nr != B * G || g.nch_ld != ATTN_NCH_CAP || g.out_ld != QD ||
        !aligned(g.pM) || !aligned(g.pL) || !aligned(g.pO) || !aligned(g.out)) return false;
    g.nch = plan.nch;
    g.span = plan.span;
    g.nrh = B * G / df2_attn::RH;
    g.rows = B * G;
    const size_t groups = size_t(HKV) * g.nch * g.nrh;
    if (plan.multi)
        prof_emit(df2_attn::detail::submit_span<df2_attn::SpanK<64, G, false, true>>(q, g, groups));
    else
        prof_emit(df2_attn::detail::submit_span<df2_attn::SpanK<64, G, false, false>>(q, g, groups));
    combine(q, g);
    return true;
}
}  // namespace b70::ink_df2::fast
#endif
