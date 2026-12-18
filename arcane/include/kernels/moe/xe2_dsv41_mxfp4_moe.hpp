#pragma once
// Grouped DeepSeek-V4.1 routed-MoE MXFP4 kernels. Lossless preserves the scalar
// GGML order; Balanced uses fixed K=32, RC=8 XMX tiles independent of M.
#include "../quant/xe2_dsv41_mxfp4.hpp"
#ifndef B70_SHARED_HOST_ONLY
#include <sycl/ext/intel/esimd.hpp>
#endif
#include <algorithm>
#include <vector>

namespace b70::dsv41_mxfp4_moe {

struct Mxfp4MoeGroup {
    int32_t expert;
    int32_t start;
    int32_t count;
    int32_t tile0;
};

// Hits must be expert-sorted and each expert contiguous. Hit indices themselves
// remain arbitrary, so this is independent of EP=6 and its fixed plan size.
inline std::vector<Mxfp4MoeGroup> build_mxfp4_moe_groups(const int32_t* hit_expert, int n_hits) {
    if (n_hits < 1 || n_hits > 512 * 64 || !hit_expert)
        throw std::invalid_argument("mxfp4_moe: invalid hits");
    std::vector<Mxfp4MoeGroup> g;
    int tiles = 0;
    for (int s = 0; s < n_hits;) {
        if (hit_expert[s] < 0) throw std::invalid_argument("mxfp4_moe: negative expert");
        if (s && hit_expert[s] < hit_expert[s - 1]) throw std::invalid_argument("mxfp4_moe: unsorted hits");
        int e = s + 1;
        while (e < n_hits && hit_expert[e] == hit_expert[s]) ++e;
        g.push_back({hit_expert[s], s, e - s, tiles});
        tiles += (e - s + 7) / 8;
        s = e;
    }
    return g;
}
inline int mxfp4_moe_group_tiles(const std::vector<Mxfp4MoeGroup>& g) {
    return g.empty() ? 0 : g.back().tile0 + (g.back().count + 7) / 8;
}

#ifndef B70_SHARED_HOST_ONLY
namespace detail {
namespace mx = b70::dsv41_mxfp4;
struct Properties {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
};
inline void validate(int n_hits, int n_groups, int total_tiles, int E, int FF, int K, int M,
                     const void* groups, const int32_t* tok, const int32_t* expert, const float* weight) {
    mx::validate_shape(FF, K, M);
    if (M > 512 || FF % 32 || K % 32 || n_hits < 1 || n_hits > M * 64 || n_groups < 1 ||
        total_tiles < n_groups || E < 1 || !groups || !tok || !expert || !weight)
        throw std::invalid_argument("mxfp4_moe: invalid shape, hits, or null pointer");
}
inline Mxfp4MoeGroup find_group(const Mxfp4MoeGroup* gs, int ng, int tile) {
    int lo = 0, hi = ng - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if (gs[mid].tile0 <= tile) lo = mid; else hi = mid - 1;
    }
    return gs[lo];
}

template<int RC, bool Down>
struct LosslessKernel : Properties {
    const uint8_t *w0, *w1;
    size_t stride0, stride1;
    const float *x;
    float* out;
    const int32_t *tok, *unused_expert;
    const float* wt;
    const Mxfp4MoeGroup* groups;
    int n_hits, n_groups, FF, K, row_groups, total_tiles;
    float clamp_limit;
    void operator()(sycl::nd_item<1> it) const {
        const int wg = int(it.get_group(0));
        const int rg = wg % row_groups, mt = wg / row_groups;
        if (mt >= total_tiles) return;
        const auto gr = find_group(groups, n_groups, mt);
        const int row = mt - gr.tile0;
        const int hit0 = gr.start + row * RC;
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        const int n = rg * 8 + int(sg.get_group_linear_id());
        const int N = Down ? K : FF;
        const int NK = Down ? FF : K;
        if (n >= N) return;
        const size_t rb = mx::row_bytes(NK);
        const uint8_t* wr0 = w0 + size_t(gr.expert) * stride0 + size_t(n) * rb;
        const uint8_t* wr1 = Down ? nullptr : w1 + size_t(gr.expert) * stride1 + size_t(n) * rb;
        float a0[RC] = {}, a1[RC] = {};
        for (int b = 0; b < NK / 32; ++b) {
            const uint8_t* p0 = wr0 + size_t(b) * 17;
            const float d0 = mx::e8m0_to_fp32_half(p0[0]);
            const uint32_t q0 = p0[1 + lane];
            const float lo0 = float(mx::mxfp4_value(q0 & 15u)) * d0;
            const float hi0 = float(mx::mxfp4_value(q0 >> 4)) * d0;
            float lo1 = 0, hi1 = 0;
            if constexpr (!Down) {
                const uint8_t* p1 = wr1 + size_t(b) * 17;
                const float d1 = mx::e8m0_to_fp32_half(p1[0]);
                const uint32_t q1 = p1[1 + lane];
                lo1 = float(mx::mxfp4_value(q1 & 15u)) * d1;
                hi1 = float(mx::mxfp4_value(q1 >> 4)) * d1;
            }
#pragma unroll
            for (int r = 0; r < RC; ++r) {
                const int h = hit0 + r;
                if (r < gr.count - row * RC && h < n_hits) {
                    const size_t in_row = Down ? size_t(h) : size_t(tok[h]);
                    const float* xr = x + in_row * NK + size_t(b) * 32 + lane;
                    a0[r] = a0[r] + lo0 * xr[0];
                    a0[r] = a0[r] + hi0 * xr[16];
                    if constexpr (!Down) {
                        a1[r] = a1[r] + lo1 * xr[0];
                        a1[r] = a1[r] + hi1 * xr[16];
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < RC; ++r) {
            float v0 = a0[r], v1 = Down ? 0.0f : a1[r];
            for (unsigned off = 8; off; off >>= 1) {
                v0 = v0 + sycl::permute_group_by_xor(sg, v0, off);
                if constexpr (!Down) v1 = v1 + sycl::permute_group_by_xor(sg, v1, off);
            }
            const int h = hit0 + r;
            if (lane == 0 && r < gr.count - row * RC && h < n_hits) {
                if constexpr (Down) out[size_t(h) * K + n] = v0 * wt[h];
                else {
                    float gg = v0, uu = v1;
                    if (clamp_limit > 0.0f) {
                        gg = sycl::fmin(gg, clamp_limit);
                        uu = sycl::fmax(-clamp_limit, sycl::fmin(uu, clamp_limit));
                    }
                    out[size_t(h) * FF + n] = (gg / (1.0f + sycl::exp(-gg))) * uu;
                }
            }
        }
    }
};

#ifndef B70_XE_LPG
namespace es = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using hf = sycl::half;
template<int RC, bool Down>
ESIMD_INLINE void load_a(const float* x, const int32_t* tok, int hit0, int valid, int K, int k0,
                         es::simd<hf, RC * 16>& a0, es::simd<hf, RC * 16>& a1) SYCL_ESIMD_FUNCTION {
    a0 = hf(0); a1 = hf(0);
#pragma unroll
    for (int r = 0; r < RC; ++r) if (r < valid) {
        const size_t in_row = Down ? size_t(hit0 + r) : size_t(tok[hit0 + r]);
        es::simd<float, 32> f = es::block_load<float, 32>(x + in_row * K + k0);
        es::simd<hf, 32> h = es::simd<hf, 32>(es::min(es::max(f, -65504.0f), 65504.0f));
        a0.template select<16, 1>(r * 16) = h.template select<16, 1>(0);
        a1.template select<16, 1>(r * 16) = h.template select<16, 1>(16);
    }
}
// One 16-column VNNI B tile. q low supplies K 0..15, q high K 16..31.
ESIMD_INLINE void dequant_b(const uint8_t* rows, size_t rb, int b,
                            es::simd<hf, 256>& b0, es::simd<hf, 256>& b1) SYCL_ESIMD_FUNCTION {
    b0 = hf(0); b1 = hf(0);
#pragma unroll
    for (int n = 0; n < 16; ++n) {
        const uint8_t* p = rows + size_t(n) * rb + size_t(b) * 17;
        const float d = mx::e8m0_to_fp32_half(p[0]);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
#pragma unroll
            for (int v = 0; v < 2; ++v) {
                const uint32_t q = p[1 + 2 * k + v];
                b0[(k * 16 + n) * 2 + v] = hf(float(mx::mxfp4_value(q & 15u)) * d);
                b1[(k * 16 + n) * 2 + v] = hf(float(mx::mxfp4_value(q >> 4)) * d);
            }
        }
    }
}
template<bool Down>
struct DpasKernel {
    const uint8_t *w0, *w1;
    size_t stride0, stride1;
    const float *x;
    float* out;
    const int32_t *tok, *unused_expert;
    const float* wt;
    const Mxfp4MoeGroup* groups;
    int n_hits, n_groups, FF, K, total_tiles;
    float clamp_limit;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        constexpr int RC = 8;
        const int mt = int(it.get_group(0));
        if (mt >= total_tiles) return;
        const auto gr = find_group(groups, n_groups, mt);
        const int hit0 = gr.start + (mt - gr.tile0) * RC;
        const int valid = (RC < gr.count - (mt - gr.tile0) * RC) ? RC : gr.count - (mt - gr.tile0) * RC;
        const int N = Down ? K : FF, NK = Down ? FF : K;
        const int n0 = (int(it.get_group(1)) * 8 + int(it.get_local_id(1))) * 16;
        if (n0 >= N) return;
        const size_t rb = mx::row_bytes(NK);
        const uint8_t* p0 = w0 + size_t(gr.expert) * stride0 + size_t(n0) * rb;
        const uint8_t* p1 = Down ? nullptr : w1 + size_t(gr.expert) * stride1 + size_t(n0) * rb;
        es::simd<float, RC * 16> acc0 = 0.0f, acc1 = 0.0f;
        for (int b = 0; b < NK / 32; ++b) {
            es::simd<hf, RC * 16> a0, a1;
            load_a<RC, Down>(x, tok, hit0, valid, NK, b * 32, a0, a1);
            es::simd<hf, 256> b00, b01;
            dequant_b(p0, rb, b, b00, b01);
            acc0 = xmx::dpas<8, RC, float>(acc0, b00, a0);
            acc0 = xmx::dpas<8, RC, float>(acc0, b01, a1);
            if constexpr (!Down) {
                es::simd<hf, 256> b10, b11;
                dequant_b(p1, rb, b, b10, b11);
                acc1 = xmx::dpas<8, RC, float>(acc1, b10, a0);
                acc1 = xmx::dpas<8, RC, float>(acc1, b11, a1);
            }
        }
        for (int r = 0; r < RC; ++r) if (r < valid) {
            const int h = hit0 + r;
#pragma unroll
            for (int n = 0; n < 16; ++n) {
                const float v0 = acc0[r * 16 + n];
                if constexpr (Down) out[size_t(h) * K + n0 + n] = v0 * wt[h];
                else {
                    float gg = v0, uu = acc1[r * 16 + n];
                    if (clamp_limit > 0.0f) {
                        gg = (gg < clamp_limit) ? gg : clamp_limit;
                        uu = (uu < clamp_limit) ? uu : clamp_limit;
                        uu = (uu > -clamp_limit) ? uu : -clamp_limit;
                    }
                    out[size_t(h) * FF + n0 + n] = (gg / (1.0f + es::exp(-gg))) * uu;
                }
            }
        }
    }
};
#endif

template<bool Down, bool Dpas>
sycl::event launch(sycl::queue& q, const uint8_t* w0, size_t s0, const uint8_t* w1, size_t s1,
                   const float* x, float* out, const int32_t* tok, const int32_t* expert,
                   const float* wt, int n_hits, const Mxfp4MoeGroup* groups, int n_groups,
                   int total_tiles, int E, int FF, int K, int M, float clamp) {
    validate(n_hits, n_groups, total_tiles, E, FF, K, M, groups, tok, expert, wt);
    if (!(clamp >= 0.0f) || !std::isfinite(clamp) || !q.is_in_order() || !w0 || !x || !out || (!Down && !w1) ||
        s0 < size_t(Down ? K : FF) * mx::row_bytes(Down ? FF : K) ||
        (!Down && s1 < size_t(FF) * mx::row_bytes(K)))
        throw std::invalid_argument("mxfp4_moe: queue, pointers, clamp, or strides");
    const size_t N_out = Down ? size_t(K) : size_t(FF);
    const size_t in_rows = Down ? size_t(n_hits) : size_t(M);
    const size_t NK_in = Down ? size_t(FF) : size_t(K);
    if (mx::detail::ranges_disjoint(out, size_t(n_hits) * N_out * sizeof(float), x, in_rows * NK_in * sizeof(float)) == false ||
        !mx::detail::ranges_disjoint(out, size_t(n_hits) * N_out * sizeof(float), w0, size_t(E) * s0) ||
        (!Down && !mx::detail::ranges_disjoint(out, size_t(n_hits) * N_out * sizeof(float), w1, size_t(E) * s1)))
        throw std::invalid_argument("mxfp4_moe: output overlaps input or weights");
#ifndef B70_XE_LPG
    if constexpr (Dpas) {
        const int N = Down ? K : FF;
        const int nt = (N + 15) / 16;
        return q.parallel_for(sycl::nd_range<2>{{size_t(total_tiles), size_t(((nt + 7) / 8) * 8)}, {1, 8}},
            DpasKernel<Down>{w0,w1,s0,s1,x,out,tok,expert,wt,groups,n_hits,n_groups,FF,K,total_tiles,clamp});
    } else
#endif
    {
        constexpr int RC = 8;
        const int N = Down ? K : FF;
        const int rgs = (N + 7) / 8;
        return q.parallel_for(sycl::nd_range<1>{size_t(total_tiles) * rgs * 128, 128},
            LosslessKernel<RC, Down>{{},w0,w1,s0,s1,x,out,tok,expert,wt,groups,
                                     n_hits,n_groups,FF,K,rgs,total_tiles,clamp});
    }
}
} // namespace detail

inline sycl::event launch_mxfp4_moe_gate_up_lossless(
    sycl::queue& q, const uint8_t* wg, size_t sg, const uint8_t* wu, size_t su,
    const float* x, float* act, const int32_t* hit_tok, const int32_t* hit_expert,
    const float* hit_weight, int n_hits, const Mxfp4MoeGroup* groups, int n_groups,
    int total_tiles, int n_local_experts, int FF, int K, int M, float clamp_limit) {
    return detail::launch<false, false>(q,wg,sg,wu,su,x,act,hit_tok,hit_expert,hit_weight,n_hits,
        groups,n_groups,total_tiles,n_local_experts,FF,K,M,clamp_limit);
}
inline sycl::event launch_mxfp4_moe_down_lossless(
    sycl::queue& q, const uint8_t* wd, size_t sd, const float* act, float* out,
    const int32_t* hit_tok, const int32_t* hit_expert, const float* hit_weight, int n_hits,
    const Mxfp4MoeGroup* groups, int n_groups, int total_tiles, int n_local_experts,
    int K, int FF, int M) {
    return detail::launch<true, false>(q,wd,sd,nullptr,0,act,out,hit_tok,hit_expert,hit_weight,n_hits,
        groups,n_groups,total_tiles,n_local_experts,FF,K,M,0.0f);
}
inline sycl::event launch_mxfp4_moe_gate_up_dpas(
    sycl::queue& q, const uint8_t* wg, size_t sg, const uint8_t* wu, size_t su,
    const float* x, float* act, const int32_t* hit_tok, const int32_t* hit_expert,
    const float* hit_weight, int n_hits, const Mxfp4MoeGroup* groups, int n_groups,
    int total_tiles, int n_local_experts, int FF, int K, int M, float clamp_limit) {
    return detail::launch<false, true>(q,wg,sg,wu,su,x,act,hit_tok,hit_expert,hit_weight,n_hits,
        groups,n_groups,total_tiles,n_local_experts,FF,K,M,clamp_limit);
}
inline sycl::event launch_mxfp4_moe_down_dpas(
    sycl::queue& q, const uint8_t* wd, size_t sd, const float* act, float* out,
    const int32_t* hit_tok, const int32_t* hit_expert, const float* hit_weight, int n_hits,
    const Mxfp4MoeGroup* groups, int n_groups, int total_tiles, int n_local_experts,
    int K, int FF, int M) {
    return detail::launch<true, true>(q,wd,sd,nullptr,0,act,out,hit_tok,hit_expert,hit_weight,n_hits,
        groups,n_groups,total_tiles,n_local_experts,FF,K,M,0.0f);
}
#endif
} // namespace b70::dsv41_mxfp4_moe
