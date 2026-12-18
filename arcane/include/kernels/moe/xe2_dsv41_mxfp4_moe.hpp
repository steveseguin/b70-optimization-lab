#pragma once
// Grouped DeepSeek-V4.1 routed-MoE MXFP4 kernels. Lossless preserves the scalar
// GGML order; Balanced uses fixed K=32, RC=8 XMX tiles independent of M.
//
// Wave-22W Stage 3 (UD-Q3_K_XL): optional row maps let the graph keep its hits unsorted.
//   act_row_map (down only): the down input row of sorted hit h is act[act_row_map[h]] instead of act[h].
//   out_row_map: the output row of sorted hit h is out[out_row_map[h]] instead of out[h].
// Both maps hold values in [0, n_hits) (build_mxfp4_moe_sorted_plan's perm, a permutation). Gate/up always reads
// x[hit_tok[h]] and rejects an act_row_map. Each row's arithmetic is unchanged: a map moves bytes only.
//   MXFP4 gate/up/down: gate_up -> act[h] (no maps), down(act[h]) -> out[perm[h]] (out_row_map = perm).
//   I-quant / IQ2_S gate/up + MXFP4 down: gate_up writes act[orig_j]; down(act[perm[h]]) -> out[perm[h]].
#include "../quant/xe2_dsv41_mxfp4.hpp"
#ifndef B70_SHARED_HOST_ONLY
#include <sycl/ext/intel/esimd.hpp>
#endif
#include <algorithm>
#include <cmath>
#include <cstring>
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

// Wave-22W: unsorted routed hits -> expert-sorted launch arrays. Stable by (expert, original index): perm[h] is the
// original index of sorted hit h. Reuses the vectors' capacity (the graph keeps one plan per rank).
struct Mxfp4MoeSortedPlan {
    std::vector<int32_t> tok, expert, perm;
    std::vector<float> wt;
    std::vector<Mxfp4MoeGroup> groups;
    std::vector<int32_t> count;   // per-expert scratch for the counting sort
    int n_hits = 0, total_tiles = 0;
};

// n_hits unsorted hits of tokens [0, M) on experts [0, n_local): tok_of(j), expert_of(j), weight_of(j).
template <class TokOf, class ExpertOf, class WeightOf>
inline void build_mxfp4_moe_sorted_plan_by(int n_hits, int n_local, int M, Mxfp4MoeSortedPlan& p, TokOf tok_of,
                                           ExpertOf expert_of, WeightOf weight_of) {
    if (n_hits < 1 || M < 1 || M > 512 || n_hits > M * 64 || n_local < 1 || n_local > 4096)
        throw std::invalid_argument("mxfp4_moe: invalid unsorted hits");
    p.count.assign(size_t(n_local) + 1, 0);
    for (int j = 0; j < n_hits; ++j) {
        const int e = int(expert_of(j)), t = int(tok_of(j));
        if (e < 0 || e >= n_local || t < 0 || t >= M || !std::isfinite(float(weight_of(j))))
            throw std::invalid_argument("mxfp4_moe: hit outside the bank, the tokens, or not finite");
        ++p.count[size_t(e) + 1];
    }
    for (int e = 0; e < n_local; ++e) p.count[size_t(e) + 1] += p.count[size_t(e)];
    p.n_hits = n_hits;
    p.tok.resize(size_t(n_hits));
    p.expert.resize(size_t(n_hits));
    p.perm.resize(size_t(n_hits));
    p.wt.resize(size_t(n_hits));
    for (int j = 0; j < n_hits; ++j) {   // stable: increasing j inside each expert
        const int e = int(expert_of(j));
        const int h = p.count[size_t(e)]++;
        p.tok[size_t(h)] = int32_t(tok_of(j));
        p.expert[size_t(h)] = e;
        p.perm[size_t(h)] = j;
        p.wt[size_t(h)] = float(weight_of(j));
    }
    p.groups = build_mxfp4_moe_groups(p.expert.data(), n_hits);
    p.total_tiles = mxfp4_moe_group_tiles(p.groups);
}

inline void build_mxfp4_moe_sorted_plan(const int32_t* hit_tok, const int32_t* hit_expert, const float* hit_weight,
                                        int n_hits, int n_local, int M, Mxfp4MoeSortedPlan& p) {
    if (!hit_tok || !hit_expert || !hit_weight) throw std::invalid_argument("mxfp4_moe: null hit arrays");
    build_mxfp4_moe_sorted_plan_by(n_hits, n_local, M, p, [&](int j) { return hit_tok[j]; },
                                   [&](int j) { return hit_expert[j]; }, [&](int j) { return hit_weight[j]; });
}

// One device buffer holds a plan: [groups | tok | expert | perm | wt], each array 64-byte aligned.
struct Mxfp4MoeMetaLayout {
    size_t groups = 0, tok = 0, expert = 0, perm = 0, wt = 0, bytes = 0;
    static constexpr size_t align(size_t v) { return (v + 63) / 64 * 64; }
    static constexpr Mxfp4MoeMetaLayout for_hits(size_t cap_hits) {
        Mxfp4MoeMetaLayout l;
        l.tok = align(cap_hits * sizeof(Mxfp4MoeGroup));   // at most one group per hit
        l.expert = l.tok + align(cap_hits * sizeof(int32_t));
        l.perm = l.expert + align(cap_hits * sizeof(int32_t));
        l.wt = l.perm + align(cap_hits * sizeof(int32_t));
        l.bytes = l.wt + align(cap_hits * sizeof(float));
        return l;
    }
};
static_assert(sizeof(Mxfp4MoeGroup) == 16);

// Packs a plan into `stage` (>= for_hits(cap_hits).bytes) with the layout of for_hits(cap_hits).
inline size_t pack_mxfp4_moe_meta(const Mxfp4MoeSortedPlan& p, size_t cap_hits, uint8_t* stage, size_t stage_bytes) {
    const auto l = Mxfp4MoeMetaLayout::for_hits(cap_hits);
    if (p.n_hits < 1 || size_t(p.n_hits) > cap_hits || p.groups.size() > size_t(p.n_hits) || !stage ||
        stage_bytes < l.bytes)
        throw std::invalid_argument("mxfp4_moe: plan exceeds the metadata capacity");
    const size_t n = size_t(p.n_hits);
    std::memcpy(stage + l.groups, p.groups.data(), p.groups.size() * sizeof(Mxfp4MoeGroup));
    std::memcpy(stage + l.tok, p.tok.data(), n * sizeof(int32_t));
    std::memcpy(stage + l.expert, p.expert.data(), n * sizeof(int32_t));
    std::memcpy(stage + l.perm, p.perm.data(), n * sizeof(int32_t));
    std::memcpy(stage + l.wt, p.wt.data(), n * sizeof(float));
    return l.wt + n * sizeof(float);   // bytes to copy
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
    const int32_t *act_map, *out_map;   // Wave-22W: null = identity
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
                    const size_t in_row = Down ? size_t(act_map ? act_map[h] : h) : size_t(tok[h]);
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
                const size_t orow = out_map ? size_t(out_map[h]) : size_t(h);
                if constexpr (Down) out[orow * K + n] = v0 * wt[h];
                else {
                    float gg = v0, uu = v1;
                    if (clamp_limit > 0.0f) {
                        gg = sycl::fmin(gg, clamp_limit);
                        uu = sycl::fmax(-clamp_limit, sycl::fmin(uu, clamp_limit));
                    }
                    out[orow * FF + n] = (gg / (1.0f + sycl::exp(-gg))) * uu;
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
ESIMD_INLINE void load_a(const float* x, const int32_t* tok, const int32_t* act_map, int hit0, int valid, int K,
                         int k0, es::simd<hf, RC * 16>& a0, es::simd<hf, RC * 16>& a1) SYCL_ESIMD_FUNCTION {
    a0 = hf(0); a1 = hf(0);
#pragma unroll
    for (int r = 0; r < RC; ++r) if (r < valid) {
        const size_t in_row = Down ? size_t(act_map ? act_map[hit0 + r] : hit0 + r) : size_t(tok[hit0 + r]);
        es::simd<float, 32> f = es::block_load<float, 32>(x + in_row * K + k0);
        es::simd<hf, 32> h = es::simd<hf, 32>(es::min(es::max(f, -65504.0f), 65504.0f));
        a0.template select<16, 1>(r * 16) = h.template select<16, 1>(0);
        a1.template select<16, 1>(r * 16) = h.template select<16, 1>(16);
    }
}

// One producer per row publishes a 512-byte, two-half A tile. Padding rows are
// zeroed so every work-item follows the same barrier schedule, including N tails.
template<int RC, bool Down>
ESIMD_INLINE void stage_a_slm(const float* x, const int32_t* tok, const int32_t* act_map, int hit0, int valid,
                              int K, int k0, int tid) SYCL_ESIMD_FUNCTION {
    es::simd<hf, 16> r0 = hf(0), r1 = hf(0);
    if (tid < valid) {
        const size_t in_row = Down ? size_t(act_map ? act_map[hit0 + tid] : hit0 + tid) : size_t(tok[hit0 + tid]);
        const es::simd<float, 32> f = es::block_load<float, 32>(x + in_row * K + k0);
        es::simd<hf, 32> h = es::simd<hf, 32>(es::min(es::max(f, -65504.0f), 65504.0f));
        r0 = h.template select<16, 1>(0);
        r1 = h.template select<16, 1>(16);
    }
    es::slm_block_store<hf, 16>(uint32_t(tid * 32), r0);
    es::slm_block_store<hf, 16>(uint32_t(RC * 32 + tid * 32), r1);
}

// Scalar fallback for the final block and strides that do not preserve a
// uniform dword alignment across rows. q low supplies K 0..15, q high K 16..31.
ESIMD_INLINE void dequant_b_scalar(const uint8_t* rows, size_t rb, int b,
                                   es::simd<hf, 256>& b0, es::simd<hf, 256>& b1) SYCL_ESIMD_FUNCTION {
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

// SH is the byte shift from the aligned dword containing p[0] to p itself.
// Five aligned gathers cover 17 bytes. The caller excludes the final block, so
// even the fifth dword stays inside the following block of the same row.
ESIMD_INLINE es::simd<float, 16> e8m0_to_float(es::simd<uint32_t, 16> scale) SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, 16> bits = (scale - 1u) << 23;
    bits.merge(0x00200000u << (scale & 1u), scale < 2u);
    return bits.template bit_cast_view<float>();
}

template<int SH>
ESIMD_INLINE void dequant_b_fast(const uint32_t* aligned, size_t rb,
                                 es::simd<hf, 256>& b0, es::simd<hf, 256>& b1) SYCL_ESIMD_FUNCTION {
    static_assert(SH >= 0 && SH < 4);
    const es::simd<size_t, 16> offsets(size_t(0), rb);
    const es::simd<uint32_t, 16> w[5] = {
        es::gather<uint32_t, 16>(aligned + 0, offsets),
        es::gather<uint32_t, 16>(aligned + 1, offsets),
        es::gather<uint32_t, 16>(aligned + 2, offsets),
        es::gather<uint32_t, 16>(aligned + 3, offsets),
        es::gather<uint32_t, 16>(aligned + 4, offsets)
    };
    const es::simd<uint32_t, 16> scale = (w[0] >> (8 * SH)) & 255u;
    const es::simd<float, 16> d = e8m0_to_float(scale);
#pragma unroll
    for (int k = 0; k < 8; ++k) {
#pragma unroll
        for (int v = 0; v < 2; ++v) {
            const int pos = 1 + 2 * k + v + SH;
            const es::simd<uint32_t, 16> q = (w[pos / 4] >> (8 * (pos & 3))) & 255u;
            const es::simd<uint32_t, 16> mag0 = (0xC8643210u >> (4u * (q & 7u))) & 15u;
            const es::simd<uint32_t, 16> mag1 = (0xC8643210u >> (4u * ((q >> 4) & 7u))) & 15u;
            es::simd<int32_t, 16> lo = es::simd<int32_t, 16>(mag0);
            es::simd<int32_t, 16> hi = es::simd<int32_t, 16>(mag1);
            lo.merge(-lo, (q & 8u) != 0u);
            hi.merge(-hi, (q & 128u) != 0u);
            b0.template select<16, 2>(k * 32 + v) =
                es::simd<hf, 16>(es::simd<float, 16>(lo) * d);
            b1.template select<16, 2>(k * 32 + v) =
                es::simd<hf, 16>(es::simd<float, 16>(hi) * d);
        }
    }
}

// One 16-column VNNI B tile. Production row strides are dword multiples, so
// all rows share SH. Other strides and every final block take the bounded
// scalar path: no wide access can cross either a row's last byte or the USM end.
ESIMD_INLINE void dequant_b(const uint8_t* rows, size_t rb, int b, int nb,
                            es::simd<hf, 256>& b0, es::simd<hf, 256>& b1) SYCL_ESIMD_FUNCTION {
    if ((rb & 3u) != 0 || b + 1 >= nb || (b == 0 && (reinterpret_cast<uintptr_t>(rows) & 3u) != 0)) {
        dequant_b_scalar(rows, rb, b, b0, b1);
        return;
    }
    const uint8_t* p = rows + size_t(b) * 17;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    const auto* aligned = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
    switch (unsigned(addr & 3u)) {
    case 0: dequant_b_fast<0>(aligned, rb, b0, b1); break;
    case 1: dequant_b_fast<1>(aligned, rb, b0, b1); break;
    case 2: dequant_b_fast<2>(aligned, rb, b0, b1); break;
    default: dequant_b_fast<3>(aligned, rb, b0, b1); break;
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
    const int32_t *act_map, *out_map;   // Wave-22W: null = identity
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        constexpr int RC = 8;
        if constexpr (Down) es::slm_init<RC * 32 * sizeof(hf)>();
        const int mt = int(it.get_group(0));
        if (mt >= total_tiles) return;
        const auto gr = find_group(groups, n_groups, mt);
        const int hit0 = gr.start + (mt - gr.tile0) * RC;
        const int valid = (RC < gr.count - (mt - gr.tile0) * RC) ? RC : gr.count - (mt - gr.tile0) * RC;
        const int N = Down ? K : FF, NK = Down ? FF : K;
        const int tid = int(it.get_local_id(1));
        const int n0 = (int(it.get_group(1)) * 8 + tid) * 16;
        const bool active = n0 < N;
        if constexpr (!Down) if (!active) return;
        const int nb = NK / 32;
        const size_t rb = mx::row_bytes(NK);
        const uint8_t* p0 = active ? w0 + size_t(gr.expert) * stride0 + size_t(n0) * rb : w0;
        const uint8_t* p1 = Down ? nullptr : w1 + size_t(gr.expert) * stride1 + size_t(n0) * rb;
        es::simd<float, RC * 16> acc0 = 0.0f, acc1 = 0.0f;
        for (int b = 0; b < nb; ++b) {
            es::simd<hf, RC * 16> a0, a1;
            if constexpr (Down) {
                if (b > 0) es::barrier();  // all consumers finished the previous tile
                stage_a_slm<RC, Down>(x, tok, act_map, hit0, valid, NK, b * 32, tid);
                es::barrier();
            }
            if (active) {
                if constexpr (Down) {
                    a0 = es::slm_block_load<hf, RC * 16>(0);
                    a1 = es::slm_block_load<hf, RC * 16>(RC * 32);
                } else {
                    load_a<RC, Down>(x, tok, act_map, hit0, valid, NK, b * 32, a0, a1);
                }
                es::simd<hf, 256> b00, b01;
                dequant_b(p0, rb, b, nb, b00, b01);
                acc0 = xmx::dpas<8, RC, float>(acc0, b00, a0);
                acc0 = xmx::dpas<8, RC, float>(acc0, b01, a1);
                if constexpr (!Down) {
                    es::simd<hf, 256> b10, b11;
                    dequant_b(p1, rb, b, nb, b10, b11);
                    acc1 = xmx::dpas<8, RC, float>(acc1, b10, a0);
                    acc1 = xmx::dpas<8, RC, float>(acc1, b11, a1);
                }
            }
        }
        if (!active) return;
        for (int r = 0; r < RC; ++r) if (r < valid) {
            const int h = hit0 + r;
            const size_t orow = out_map ? size_t(out_map[h]) : size_t(h);
            es::simd<float, 16> values = acc0.template select<16, 1>(r * 16);
            if constexpr (Down) {
                values = values * wt[h];
            } else {
                es::simd<float, 16> gg = values;
                es::simd<float, 16> uu = acc1.template select<16, 1>(r * 16);
                if (clamp_limit > 0.0f) {
                    gg = es::min(gg, clamp_limit);
                    uu = es::max(-clamp_limit, es::min(uu, clamp_limit));
                }
                values = (gg / (1.0f + es::exp(-gg))) * uu;
            }
            float* dst = out + orow * (Down ? K : FF) + n0;
            if (n0 + 16 <= N && (reinterpret_cast<uintptr_t>(dst) & 15u) == 0) {
                es::block_store<float, 16>(dst, values, es::properties{es::alignment<16>});
            } else {
#pragma unroll
                for (int n = 0; n < 16; ++n) if (n0 + n < N) dst[n] = values[n];
            }
        }
    }
};
#endif

template<bool Down, bool Dpas>
sycl::event launch(sycl::queue& q, const uint8_t* w0, size_t s0, const uint8_t* w1, size_t s1,
                   const float* x, float* out, const int32_t* tok, const int32_t* expert,
                   const float* wt, int n_hits, const Mxfp4MoeGroup* groups, int n_groups,
                   int total_tiles, int E, int FF, int K, int M, float clamp,
                   const int32_t* act_map = nullptr, const int32_t* out_map = nullptr) {
    validate(n_hits, n_groups, total_tiles, E, FF, K, M, groups, tok, expert, wt);
    if (!Down && act_map)
        throw std::invalid_argument("mxfp4_moe: gate/up reads x[hit_tok[h]]; act_row_map must be null");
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
            DpasKernel<Down>{w0,w1,s0,s1,x,out,tok,expert,wt,groups,n_hits,n_groups,FF,K,total_tiles,clamp,
                             act_map,out_map});
    } else
#endif
    {
        constexpr int RC = 8;
        const int N = Down ? K : FF;
        const int rgs = (N + 7) / 8;
        return q.parallel_for(sycl::nd_range<1>{size_t(total_tiles) * rgs * 128, 128},
            LosslessKernel<RC, Down>{{},w0,w1,s0,s1,x,out,tok,expert,wt,groups,
                                     n_hits,n_groups,FF,K,rgs,total_tiles,clamp,act_map,out_map});
    }
}
} // namespace detail

inline sycl::event launch_mxfp4_moe_gate_up_lossless(
    sycl::queue& q, const uint8_t* wg, size_t sg, const uint8_t* wu, size_t su,
    const float* x, float* act, const int32_t* hit_tok, const int32_t* hit_expert,
    const float* hit_weight, int n_hits, const Mxfp4MoeGroup* groups, int n_groups,
    int total_tiles, int n_local_experts, int FF, int K, int M, float clamp_limit,
    const int32_t* act_row_map = nullptr, const int32_t* out_row_map = nullptr) {
    return detail::launch<false, false>(q,wg,sg,wu,su,x,act,hit_tok,hit_expert,hit_weight,n_hits,
        groups,n_groups,total_tiles,n_local_experts,FF,K,M,clamp_limit,act_row_map,out_row_map);
}
inline sycl::event launch_mxfp4_moe_down_lossless(
    sycl::queue& q, const uint8_t* wd, size_t sd, const float* act, float* out,
    const int32_t* hit_tok, const int32_t* hit_expert, const float* hit_weight, int n_hits,
    const Mxfp4MoeGroup* groups, int n_groups, int total_tiles, int n_local_experts,
    int K, int FF, int M, const int32_t* act_row_map = nullptr, const int32_t* out_row_map = nullptr) {
    return detail::launch<true, false>(q,wd,sd,nullptr,0,act,out,hit_tok,hit_expert,hit_weight,n_hits,
        groups,n_groups,total_tiles,n_local_experts,FF,K,M,0.0f,act_row_map,out_row_map);
}
inline sycl::event launch_mxfp4_moe_gate_up_dpas(
    sycl::queue& q, const uint8_t* wg, size_t sg, const uint8_t* wu, size_t su,
    const float* x, float* act, const int32_t* hit_tok, const int32_t* hit_expert,
    const float* hit_weight, int n_hits, const Mxfp4MoeGroup* groups, int n_groups,
    int total_tiles, int n_local_experts, int FF, int K, int M, float clamp_limit,
    const int32_t* act_row_map = nullptr, const int32_t* out_row_map = nullptr) {
    return detail::launch<false, true>(q,wg,sg,wu,su,x,act,hit_tok,hit_expert,hit_weight,n_hits,
        groups,n_groups,total_tiles,n_local_experts,FF,K,M,clamp_limit,act_row_map,out_row_map);
}
inline sycl::event launch_mxfp4_moe_down_dpas(
    sycl::queue& q, const uint8_t* wd, size_t sd, const float* act, float* out,
    const int32_t* hit_tok, const int32_t* hit_expert, const float* hit_weight, int n_hits,
    const Mxfp4MoeGroup* groups, int n_groups, int total_tiles, int n_local_experts,
    int K, int FF, int M, const int32_t* act_row_map = nullptr, const int32_t* out_row_map = nullptr) {
    return detail::launch<true, true>(q,wd,sd,nullptr,0,act,out,hit_tok,hit_expert,hit_weight,n_hits,
        groups,n_groups,total_tiles,n_local_experts,FF,K,M,0.0f,act_row_map,out_row_map);
}

// Wave-22W: device view of one uploaded Mxfp4MoeSortedPlan (Mxfp4MoeMetaLayout::for_hits(cap_hits) in d_meta).
struct Mxfp4MoeDevicePlan {
    const Mxfp4MoeGroup* groups = nullptr;
    const int32_t *tok = nullptr, *expert = nullptr, *perm = nullptr;
    const float* wt = nullptr;
    int n_hits = 0, n_groups = 0, total_tiles = 0;
};

// One pageable stage -> one device buffer. The queue is drained first (the previous plan's kernels have read d_meta
// and no earlier pageable copy is pending) and the copy is waited (NEO 26.44: every pageable copy gets its own wait),
// so `stage` is reusable on return.
inline Mxfp4MoeDevicePlan upload_mxfp4_moe_plan(sycl::queue& q, const Mxfp4MoeSortedPlan& p, size_t cap_hits,
                                                uint8_t* d_meta, size_t d_meta_bytes, uint8_t* stage,
                                                size_t stage_bytes) {
    const auto l = Mxfp4MoeMetaLayout::for_hits(cap_hits);
    if (!q.is_in_order() || !d_meta || d_meta_bytes < l.bytes)
        throw std::invalid_argument("mxfp4_moe: metadata buffer smaller than its capacity");
    const size_t n = pack_mxfp4_moe_meta(p, cap_hits, stage, stage_bytes);
    q.wait_and_throw();
    q.memcpy(d_meta, stage, n);
    q.wait_and_throw();
    Mxfp4MoeDevicePlan d;
    d.groups = reinterpret_cast<const Mxfp4MoeGroup*>(d_meta + l.groups);
    d.tok = reinterpret_cast<const int32_t*>(d_meta + l.tok);
    d.expert = reinterpret_cast<const int32_t*>(d_meta + l.expert);
    d.perm = reinterpret_cast<const int32_t*>(d_meta + l.perm);
    d.wt = reinterpret_cast<const float*>(d_meta + l.wt);
    d.n_hits = p.n_hits;
    d.n_groups = int(p.groups.size());
    d.total_tiles = p.total_tiles;
    return d;
}

// Wave-22W: one routed bank whose down is MXFP4, on unsorted hits. out row j (the caller's hit order) receives
// hit_weight[j] * down(act_j), exactly once in FP32, as the other banks' scale pass.
//   gate_up_mxfp4: MXFP4 gate / up from x (rows act[h], sorted order), then down -> out[perm[h]].
//   otherwise:     act already holds the clamped SwiGLU row of hit j at act[j * FF] (I-quant gate / up);
//                  down reads act[perm[h]] and writes out[perm[h]].
// dpas selects the Balanced XMX kernels (M-invariant), else the Lossless scalar GGML order.
inline void run_mxfp4_moe_bank(sycl::queue& q, bool dpas, bool gate_up_mxfp4, const uint8_t* wg, size_t sg,
                               const uint8_t* wu, size_t su, const uint8_t* wd, size_t sd, const float* x,
                               float* act, float* out, const Mxfp4MoeDevicePlan& d, int n_local, int FF, int K,
                               int M, float clamp_limit) {
    if (gate_up_mxfp4) {
        (dpas ? launch_mxfp4_moe_gate_up_dpas : launch_mxfp4_moe_gate_up_lossless)(
            q, wg, sg, wu, su, x, act, d.tok, d.expert, d.wt, d.n_hits, d.groups, d.n_groups, d.total_tiles,
            n_local, FF, K, M, clamp_limit, nullptr, nullptr);
    }
    (dpas ? launch_mxfp4_moe_down_dpas : launch_mxfp4_moe_down_lossless)(
        q, wd, sd, act, out, d.tok, d.expert, d.wt, d.n_hits, d.groups, d.n_groups, d.total_tiles, n_local, K, FF,
        M, gate_up_mxfp4 ? nullptr : d.perm, d.perm);
}
#endif
} // namespace b70::dsv41_mxfp4_moe
