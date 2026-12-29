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
#include "dsv41_prompt_tiles.hpp"
#include "dsv41_plan_types.hpp"
#ifndef B70_SHARED_HOST_ONLY
#include <sycl/ext/intel/esimd.hpp>
#endif
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

namespace b70::dsv41_mxfp4_moe {

// Preserve the existing plan limit even with more token rows.
inline constexpr int kMaxSortedHits = 32768;

struct Mxfp4MoeGroup {
    int32_t expert;
    int32_t start;
    int32_t count;
    int32_t tile0;
};

// Hits must be expert-sorted and each expert contiguous. Hit indices themselves
// remain arbitrary, so this is independent of EP=6 and its fixed plan size.
inline std::vector<Mxfp4MoeGroup> build_mxfp4_moe_groups(const int32_t* hit_expert, int n_hits) {
    if (n_hits < 1 || n_hits > kMaxSortedHits || !hit_expert)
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
    if (M < 1 || M > dsv41_prompt_tiles::kMaxRows || n_hits < 1 || n_hits > kMaxSortedHits ||
        n_hits > M * 64 || n_local < 1 || n_local > 4096)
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

// Wave-23F: small-decode hits travel in the kernel object, not device metadata.
// tok_or_act is an x token for gate/up and an act row for down. out_row is the
// destination row in act (gate/up) or out (down). The sorted plan supplies both
// mappings: MXFP4 down reads act[h], while down-only reads act[perm[h]]; both
// write out[perm[h]]. No queue operation is needed to publish this plan.
struct Mxfp4MoeInlineHit36 {
    int32_t tok_or_act;
    int32_t expert;
    int32_t out_row;
    float wt;
};
struct Mxfp4MoeInlinePlan36 {
    int32_t n_hits = 0, reserved0 = 0, reserved1 = 0, reserved2 = 0;
    uint64_t w0=0,w1=0,w2=0,w3=0,w4=0,w5=0,w6=0,w7=0,w8=0,w9=0,w10=0,w11=0;
    uint64_t w12=0,w13=0,w14=0,w15=0,w16=0,w17=0,w18=0,w19=0,w20=0,w21=0,w22=0,w23=0;
    uint64_t w24=0,w25=0,w26=0,w27=0,w28=0,w29=0,w30=0,w31=0,w32=0,w33=0,w34=0,w35=0;

    void set(int i, uint64_t v) {
        switch (i) {
        case 0:w0=v;break; case 1:w1=v;break; case 2:w2=v;break; case 3:w3=v;break;
        case 4:w4=v;break; case 5:w5=v;break; case 6:w6=v;break; case 7:w7=v;break;
        case 8:w8=v;break; case 9:w9=v;break; case 10:w10=v;break; case 11:w11=v;break;
        case 12:w12=v;break; case 13:w13=v;break; case 14:w14=v;break; case 15:w15=v;break;
        case 16:w16=v;break; case 17:w17=v;break; case 18:w18=v;break; case 19:w19=v;break;
        case 20:w20=v;break; case 21:w21=v;break; case 22:w22=v;break; case 23:w23=v;break;
        case 24:w24=v;break; case 25:w25=v;break; case 26:w26=v;break; case 27:w27=v;break;
        case 28:w28=v;break; case 29:w29=v;break; case 30:w30=v;break; case 31:w31=v;break;
        case 32:w32=v;break; case 33:w33=v;break; case 34:w34=v;break; case 35:w35=v;break;
        default:break;
        }
    }
    [[gnu::always_inline]] uint64_t word(int i) const {
        switch (i) {
        case 0:return w0; case 1:return w1; case 2:return w2; case 3:return w3;
        case 4:return w4; case 5:return w5; case 6:return w6; case 7:return w7;
        case 8:return w8; case 9:return w9; case 10:return w10; case 11:return w11;
        case 12:return w12; case 13:return w13; case 14:return w14; case 15:return w15;
        case 16:return w16; case 17:return w17; case 18:return w18; case 19:return w19;
        case 20:return w20; case 21:return w21; case 22:return w22; case 23:return w23;
        case 24:return w24; case 25:return w25; case 26:return w26; case 27:return w27;
        case 28:return w28; case 29:return w29; case 30:return w30; case 31:return w31;
        case 32:return w32; case 33:return w33; case 34:return w34; case 35:return w35;
        default:return 0;
        }
    }
    Mxfp4MoeInlineHit36 hit(int i) const {
        const uint64_t v = word(i);
        return {int32_t(v & 63u), int32_t((v >> 6) & 4095u), int32_t((v >> 18) & 63u),
                std::bit_cast<float>(uint32_t(v >> 24))};
    }
};
static_assert(sizeof(Mxfp4MoeInlineHit36) == 16);
static_assert(sizeof(Mxfp4MoeInlinePlan36) == 304);
static_assert(offsetof(Mxfp4MoeInlinePlan36, w0) == 16);

inline Mxfp4MoeInlinePlan36 build_mxfp4_moe_inline_plan36(const Mxfp4MoeSortedPlan& p, bool gate_up_mxfp4,
                                                           bool down) {
    if (p.n_hits < 1 || p.n_hits > 36 || p.tok.size() < size_t(p.n_hits) ||
        p.expert.size() < size_t(p.n_hits) || p.perm.size() < size_t(p.n_hits) || p.wt.size() < size_t(p.n_hits))
        throw std::invalid_argument("mxfp4_moe: inline decode needs 1..36 complete sorted hits");
    Mxfp4MoeInlinePlan36 d;
    d.n_hits = p.n_hits;
    for (int h = 0; h < p.n_hits; ++h) {
        const int32_t orig = p.perm[size_t(h)];
        if (p.tok[size_t(h)] < 0 || p.tok[size_t(h)] >= 64 || p.expert[size_t(h)] < 0 ||
            p.expert[size_t(h)] >= 4096 || orig < 0 || orig >= p.n_hits || !std::isfinite(p.wt[size_t(h)]))
            throw std::invalid_argument("mxfp4_moe: invalid inline hit");
        const int32_t in = down ? (gate_up_mxfp4 ? h : orig) : p.tok[size_t(h)];
        const int32_t out = down ? orig : h;
        const uint64_t packed = uint64_t(uint32_t(in)) | (uint64_t(uint32_t(p.expert[size_t(h)])) << 6) |
                                (uint64_t(uint32_t(out)) << 18) |
                                (uint64_t(std::bit_cast<uint32_t>(p.wt[size_t(h)])) << 24);
        d.set(h, packed);
    }
    for (const auto& g : p.groups) {
        for (int off = 0; off < g.count; off += 8) {
            const int h = g.start + off;
            const int len = std::min(8, g.count - off);
            d.set(h, d.word(h) | (uint64_t(uint32_t(len)) << 56));
            d.reserved0 = std::max(d.reserved0, len);
            d.reserved1 |= int32_t(1u << unsigned(len - 1));
        }
    }
    if (d.reserved0 < 1) throw std::invalid_argument("mxfp4_moe: inline groups missing");
    return d;
}

inline bool fast_mxfp4_dec_enabled(const Dsv41Plan& plan = Dsv41Plan{}) noexcept {
    return plan.mxfp4_fast_dec;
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

// Wave-25R: the striped layout, a byte permutation inside each tile of 16 rows (so a repack needs no VRAM scratch).
// Tile = nb / 4 groups of 1088 bytes: 4 blocks x [4 dwords x 16 rows], then 4 blocks x [16 E8M0 bytes]. A group is
// exactly 17 cache lines, so with a 64-byte aligned bank every load is aligned.
inline constexpr int kStripedGroupBytes = 1088;
inline constexpr int kStripedMaxTileBytes = 65536;   // SLM of one repack work-group

inline bool mxfp4_striped_enabled(const Dsv41Plan& plan = Dsv41Plan{}) noexcept {   // Balanced only; 0 keeps the raw GGML rows
    return plan.mxfp4_striped;
}
// N rows of K values, experts N * row_bytes(K) apart.
inline bool mxfp4_striped_eligible(const void* bank, int N, int K) {
    return (reinterpret_cast<uintptr_t>(bank) & 63u) == 0 && N >= 32 && N % 32 == 0 && K >= 128 && K % 128 == 0 &&
           K / 32 * 272 <= kStripedMaxTileBytes;
}
// Raw tile byte held by striped tile byte p, and the inverse. rb = K / 32 * 17.
constexpr int mxfp4_striped_to_raw(int p, int rb) {
    const int g = p / kStripedGroupBytes, o = p % kStripedGroupBytes;
    if (o >= 1024) return ((o - 1024) & 15) * rb + (g * 4 + ((o - 1024) >> 4)) * 17;
    return ((o & 63) >> 2) * rb + (g * 4 + (o >> 8)) * 17 + 1 + ((o & 255) >> 6) * 4 + (o & 3);
}
constexpr int mxfp4_raw_to_striped(int p, int rb) {
    const int row = p / rb, b = (p % rb) / 17, k = (p % rb) % 17;
    const int base = (b >> 2) * kStripedGroupBytes, j = b & 3;
    if (k == 0) return base + 1024 + j * 16 + row;
    return base + j * 256 + ((k - 1) >> 2) * 64 + row * 4 + ((k - 1) & 3);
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
    if (M > dsv41_prompt_tiles::kMaxRows || FF % 32 || K % 32 || n_hits < 1 || n_hits > kMaxSortedHits ||
        n_hits > M * 64 || n_groups < 1 ||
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

// Every subgroup owns one output row and one contiguous same-expert tile.
// RC=1 removes all padded-hit work; RC=2/4/8 reuse each dequantized weight for
// duplicate experts without changing any hit's block or butterfly order.
template<bool Down, int RC>
struct Mxfp4MoeInlineDecKernel : Properties {
    const uint8_t *w0, *w1;
    size_t stride0, stride1;
    const float* x;
    float* out;
    Mxfp4MoeInlinePlan36 plan;
    int FF, K, row_groups;
    float clamp_limit;

    void operator()(sycl::nd_item<1> it) const {
        const size_t wg = it.get_group(0);
        const int hit = int(wg / size_t(row_groups));
        if (hit >= plan.n_hits) return;
        const int valid = int(plan.word(hit) >> 56);
        constexpr int min_valid = RC == 1 ? 1 : RC / 2 + 1;
        if (valid < min_valid || valid > RC) return;  // another tile-size launch owns these hits
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        const int n = int(wg % size_t(row_groups)) * 8 + int(sg.get_group_linear_id());
        const int N = Down ? K : FF;
        const int NK = Down ? FF : K;
        if (n >= N) return;
        const int expert = int((plan.word(hit) >> 6) & 4095u);
        const size_t rb = mx::row_bytes(NK);
        const uint8_t* wr0 = w0 + size_t(expert) * stride0 + size_t(n) * rb;
        const uint8_t* wr1 = Down ? nullptr : w1 + size_t(expert) * stride1 + size_t(n) * rb;
        const float* xr[RC];
        int orow[RC];
        float weights[RC];
        float a0[RC] = {}, a1[RC] = {};
#pragma unroll
        for (int r = 0; r < RC; ++r) {
            if (r < valid) {
                const uint64_t packed = plan.word(hit + r);
                xr[r] = x + size_t(int(packed & 63u)) * NK + lane;
                orow[r] = int((packed >> 18) & 63u);
                weights[r] = std::bit_cast<float>(uint32_t(packed >> 24));
            } else {
                xr[r] = x; orow[r] = 0; weights[r] = 0.0f;
            }
        }
        for (int b = 0; b < NK / 32; ++b) {
            const uint8_t* p0 = wr0 + size_t(b) * 17;
            const float d0 = mx::e8m0_to_fp32_half(p0[0]);
            const uint32_t q0 = p0[1 + lane];
            const float lo0 = float(mx::mxfp4_value(q0 & 15u)) * d0;
            const float hi0 = float(mx::mxfp4_value(q0 >> 4)) * d0;
            float lo1 = 0.0f, hi1 = 0.0f;
            if constexpr (!Down) {
                const uint8_t* p1 = wr1 + size_t(b) * 17;
                const float d1 = mx::e8m0_to_fp32_half(p1[0]);
                const uint32_t q1 = p1[1 + lane];
                lo1 = float(mx::mxfp4_value(q1 & 15u)) * d1;
                hi1 = float(mx::mxfp4_value(q1 >> 4)) * d1;
            }
#pragma unroll
            for (int r = 0; r < RC; ++r) {
                if (r < valid) {
                    const float xlo = xr[r][size_t(b) * 32];
                    const float xhi = xr[r][size_t(b) * 32 + 16];
                    a0[r] = a0[r] + lo0 * xlo;
                    a0[r] = a0[r] + hi0 * xhi;
                    if constexpr (!Down) {
                        a1[r] = a1[r] + lo1 * xlo;
                        a1[r] = a1[r] + hi1 * xhi;
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < RC; ++r) {
            float v0 = a0[r], v1 = Down ? 0.0f : a1[r];
            v0 = v0 + sycl::permute_group_by_xor(sg, v0, 8u);
            v0 = v0 + sycl::permute_group_by_xor(sg, v0, 4u);
            v0 = v0 + sycl::permute_group_by_xor(sg, v0, 2u);
            v0 = v0 + sycl::permute_group_by_xor(sg, v0, 1u);
            if constexpr (!Down) {
                v1 = v1 + sycl::permute_group_by_xor(sg, v1, 8u);
                v1 = v1 + sycl::permute_group_by_xor(sg, v1, 4u);
                v1 = v1 + sycl::permute_group_by_xor(sg, v1, 2u);
                v1 = v1 + sycl::permute_group_by_xor(sg, v1, 1u);
            }
            if (lane == 0 && r < valid) {
                float* dst = out + size_t(orow[r]) * N + n;
                if constexpr (Down) {
                    *dst = v0 * weights[r];
                } else {
                    float gg = v0, uu = v1;
                    if (clamp_limit > 0.0f) {
                        gg = sycl::fmin(gg, clamp_limit);
                        uu = sycl::fmax(-clamp_limit, sycl::fmin(uu, clamp_limit));
                    }
                    *dst = (gg / (1.0f + sycl::exp(-gg))) * uu;
                }
            }
        }
    }
};

// One work-group per 16-row tile: copy the tile to SLM, barrier, write it back permuted.
template<bool Pack>
struct Mxfp4StripedRepackKernel : Properties {
    uint8_t* w;
    size_t stride;
    int N, rb;
    sycl::local_accessor<uint8_t, 1> slm;
    void operator()(sycl::nd_item<1> it) const {
        const int tiles = N / 16, bytes = 16 * rb, wg = int(it.get_group(0));
        uint8_t* t = w + size_t(wg / tiles) * stride + size_t(wg % tiles) * size_t(bytes);
        auto* words = reinterpret_cast<uint32_t*>(t);
        uint8_t* s = slm.get_multi_ptr<sycl::access::decorated::no>().get();
        const int id = int(it.get_local_id(0)), step = int(it.get_local_range(0)), n = bytes / 4;
        for (int i = id; i < n; i += step) reinterpret_cast<uint32_t*>(s)[i] = words[i];
        sycl::group_barrier(it.get_group());
        for (int i = id; i < n; i += step) {
            uint32_t v = 0;
#pragma unroll
            for (int c = 0; c < 4; ++c)
                v |= uint32_t(s[Pack ? mxfp4_striped_to_raw(i * 4 + c, rb) : mxfp4_raw_to_striped(i * 4 + c, rb)])
                     << (8 * c);
            words[i] = v;
        }
    }
};
template<bool Pack>
inline bool striped_repack(sycl::queue& q, uint8_t* w, int n_experts, int N, int K) {
    if (!w || n_experts < 1 || !q.is_in_order() || !mxfp4_striped_eligible(w, N, K)) return false;
    const int rb = int(mx::row_bytes(K));
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint8_t, 1> slm(sycl::range<1>(size_t(rb) * 16), h);
        h.parallel_for(sycl::nd_range<1>{size_t(n_experts) * size_t(N / 16) * 256, 256},
                       Mxfp4StripedRepackKernel<Pack>{{}, w, size_t(N) * size_t(rb), N, rb, slm});
    });
    return true;
}

#ifndef B70_XE_LPG
namespace es = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using hf = sycl::half;
// Wave-25Q: the weights reach XMX as raw E2M1 codes. FP16 (code & 7) << 9 | sign << 15 equals kValuesMxfp4[code] / 2^15
// exactly: magnitude 1 is the FP16 subnormal 0x0200, which Xe2 DPAS does not flush. Each block's dot is scaled by its
// E8M0 factor in FP32, and the common 2^15 is applied once after the last block. Folding it into the block factor
// (2^(e-113)) would overflow FP32 for e >= 241; e8m0_to_float is finite for all 256 codes, exactly like the CPU oracle.
inline constexpr float kE2m1Scale = 32768.0f;
inline constexpr int kGroupBlocks = 4;                   // 68 bytes = 17 dwords: block j starts j bytes in
inline constexpr int kPrefetchGroups = 2;
using Lanes = es::simd<uint32_t, 16>;

// One FP16 A row of a 32-K block. K 4i+1 and 4i+2 trade places in each half: a B dword pairs K values two apart,
// because equal nibbles of a weight dword's 16-bit halves are two bytes apart.
ESIMD_INLINE es::simd<hf, 32> load_a_row(const float* x) SYCL_ESIMD_FUNCTION {
    const es::simd<float, 32> f = es::block_load<float, 32>(x);
    es::simd<hf, 32> h = es::simd<hf, 32>(es::min(es::max(f, -65504.0f), 65504.0f));
    es::simd<hf, 32> a;
    a.template select<8, 4>(0) = h.template select<8, 4>(0);
    a.template select<8, 4>(1) = h.template select<8, 4>(2);
    a.template select<8, 4>(2) = h.template select<8, 4>(1);
    a.template select<8, 4>(3) = h.template select<8, 4>(3);
    return a;
}

template<int RC>
ESIMD_INLINE void load_a(const float* x, const int32_t* in_rows, int valid, int K,
                         int k0, es::simd<hf, RC * 16>& a0, es::simd<hf, RC * 16>& a1) SYCL_ESIMD_FUNCTION {
    a0 = hf(0); a1 = hf(0);
#pragma unroll
    for (int r = 0; r < RC; ++r) if (r < valid) {
        es::simd<hf, 32> h = load_a_row(x + size_t(in_rows[r]) * K + k0);
        a0.template select<16, 1>(r * 16) = h.template select<16, 1>(0);
        a1.template select<16, 1>(r * 16) = h.template select<16, 1>(16);
    }
}

// One producer per row publishes its two half rows of `count` blocks (RC * 64 bytes of SLM per block). Padding rows
// are zeroed so every work-item follows the same barrier schedule, including N tails. Unrolled so that the loads of a
// group overlap: with one valid row a single producer feeds the whole work-group.
template<int RC>
ESIMD_INLINE void stage_a_slm_rows(const float* x, int32_t my_in_row, int valid, int NK, int b, int count, int tid)
    SYCL_ESIMD_FUNCTION {
#pragma unroll
    for (int j = 0; j < kGroupBlocks; ++j) if (j < count) {
        es::simd<hf, 32> h = hf(0);
        if (tid < valid) h = load_a_row(x + size_t(my_in_row) * NK + (b + j) * 32);
        es::slm_block_store<hf, 16>(uint32_t(j * RC * 64 + tid * 32), h.template select<16, 1>(0));
        es::slm_block_store<hf, 16>(uint32_t(j * RC * 64 + RC * 32 + tid * 32), h.template select<16, 1>(16));
    }
}

ESIMD_INLINE es::simd<float, 16> e8m0_to_float(es::simd<uint32_t, 16> scale) SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, 16> bits = (scale - 1u) << 23;
    bits.merge(0x00200000u << (scale & 1u), scale < 2u);
    return bits.template bit_cast_view<float>();
}

// w holds 16-lane dwords; the block starts SH bytes into dword `at` and ends within dword at + 4.
// q = its 16 weight bytes as 4 dwords per lane (K 0..15 in the low nibbles, K 16..31 in the high ones).
template<int SH, int NW>
ESIMD_INLINE void split_block(es::simd<uint32_t, NW * 16>& w, int at, es::simd<uint32_t, 64>& q, Lanes& scale)
    SYCL_ESIMD_FUNCTION {
    static_assert(SH >= 0 && SH < 4);
    scale = (w.template select<16, 1>(at * 16) >> (8 * SH)) & 255u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if constexpr (SH == 3) {
            q.template select<16, 1>(i * 16) = w.template select<16, 1>((at + i + 1) * 16);
        } else {   // bfn, not |: LLVM turns the plain form into a funnel shift, which crashes ocloc for ESIMD (-11)
            const Lanes lo = w.template select<16, 1>((at + i) * 16) >> (8 * SH + 8);
            const Lanes hi = w.template select<16, 1>((at + i + 1) * 16) << (24 - 8 * SH);
            q.template select<16, 1>(i * 16) = es::bfn<es::bfn_t::x | es::bfn_t::y>(lo, hi, lo);
        }
    }
}

// Any layout: 16 rows rb bytes apart. Dword-aligned rows end on a dword, so the last block's fifth dword is still
// inside its row; other rows take byte gathers. No access leaves a row.
ESIMD_INLINE void load_block_gather(const uint8_t* rows, size_t rb, int b, es::simd<uint32_t, 64>& q, Lanes& scale)
    SYCL_ESIMD_FUNCTION {
    const uint8_t* p = rows + size_t(b) * 17;
    const es::simd<size_t, 16> offsets(size_t(0), rb);
    if ((rb & 3u) == 0 && (reinterpret_cast<uintptr_t>(rows) & 3u) == 0) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
        const auto* aligned = reinterpret_cast<const uint32_t*>(addr & ~uintptr_t(3));
        es::simd<uint32_t, 80> w;
#pragma unroll
        for (int i = 0; i < 5; ++i) w.template select<16, 1>(i * 16) = es::gather<uint32_t, 16>(aligned + i, offsets);
        switch (unsigned(addr & 3u)) {
        case 0: split_block<0, 5>(w, 0, q, scale); break;
        case 1: split_block<1, 5>(w, 0, q, scale); break;
        case 2: split_block<2, 5>(w, 0, q, scale); break;
        default: split_block<3, 5>(w, 0, q, scale); break;
        }
        return;
    }
    scale = es::convert<uint32_t>(es::gather<uint8_t, 16>(p, offsets));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        Lanes v = 0u;
#pragma unroll
        for (int c = 0; c < 4; ++c)
            v |= es::convert<uint32_t>(es::gather<uint8_t, 16>(p + 1 + 4 * i + c, offsets)) << (8 * c);
        q.template select<16, 1>(i * 16) = v;
    }
}

// The 17 dwords of a 4-block group for 16 rows, transposed by the load itself. base must be 64-byte aligned and
// pitch a multiple of 16 bytes: the hardware rounds other pitches up and reads past the bank (Card-4 CAT error).
ESIMD_INLINE void load_group_2d(const uint8_t* base, unsigned pitch, int x, es::simd<uint32_t, 272>& w)
    SYCL_ESIMD_FUNCTION {
    namespace esx = sycl::ext::intel::experimental::esimd;
    const auto* s = reinterpret_cast<const uint32_t*>(base);
    const unsigned p = pitch - 1;
    w.template select<128, 1>(0) = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(s, p, 15u, p, x, 0);
    w.template select<128, 1>(128) = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(s, p, 15u, p, x + 8, 0);
    w.template select<16, 1>(256) = esx::lsc_load_2d<uint32_t, 1, 16, 1, true, false>(s, p, 15u, p, x + 16, 0);
}
ESIMD_INLINE void prefetch_group_2d(const uint8_t* base, unsigned pitch, int x) SYCL_ESIMD_FUNCTION {
    namespace esx = sycl::ext::intel::experimental::esimd;
    esx::lsc_prefetch_2d<uint32_t, 16, 16, 1, esx::cache_hint::cached, esx::cache_hint::cached>(
        reinterpret_cast<const uint32_t*>(base), pitch - 1, 15u, pitch - 1, x, 0);
}

// Wave-25R: a striped group is 17 aligned cache lines: 4 blocks of 4 lines, then one line with their 4 x 16 scales.
ESIMD_INLINE Lanes load_striped_scales(const uint8_t* group) SYCL_ESIMD_FUNCTION {
    return es::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(group + 1024),
                                        es::properties{es::alignment<64>});
}
template<int J>
ESIMD_INLINE void load_striped_block(const uint8_t* group, Lanes& scales, es::simd<uint32_t, 64>& q, Lanes& scale)
    SYCL_ESIMD_FUNCTION {
    q = es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(group + J * 256),
                                     es::properties{es::alignment<64>});
    scale = es::convert<uint32_t>(es::simd<uint8_t, 16>(
        scales.template bit_cast_view<uint8_t>().template select<16, 1>(J * 16)));
}
ESIMD_INLINE void load_striped_group(const uint8_t* group, es::simd<uint32_t, 272>& w) SYCL_ESIMD_FUNCTION {
    const es::properties line{es::alignment<64>};
#pragma unroll
    for (int j = 0; j < 4; ++j)
        w.template select<64, 1>(j * 64) =
            es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t*>(group + j * 256), line);
    w.template select<16, 1>(256) = es::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(group + 1024), line);
}
template<int J>
ESIMD_INLINE void pick_striped_block(es::simd<uint32_t, 272>& w, es::simd<uint32_t, 64>& q, Lanes& scale)
    SYCL_ESIMD_FUNCTION {
    q = w.template select<64, 1>(J * 64);
    scale = es::convert<uint32_t>(es::simd<uint8_t, 16>(
        w.template bit_cast_view<uint8_t>().template select<16, 1>(1024 + J * 16)));
}

// acc += (A . raw E2M1 tile) * E8M0 for one block.
template<int RC>
ESIMD_INLINE es::simd<float, RC * 16> block_dot(es::simd<uint32_t, 64>& q, es::simd<hf, RC * 16>& a0,
                                                es::simd<hf, RC * 16>& a1) SYCL_ESIMD_FUNCTION {
    es::simd<hf, 256> b0, b1;
    auto d0 = b0.template bit_cast_view<uint32_t>();
    auto d1 = b1.template bit_cast_view<uint32_t>();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const Lanes v = q.template select<16, 1>(i * 16);
        d0.template select<16, 1>(i * 32) = ((v & 0x00070007u) << 9) | ((v << 12) & 0x80008000u);
        d1.template select<16, 1>(i * 32) = (((v >> 4) & 0x00070007u) << 9) | ((v << 8) & 0x80008000u);
        d0.template select<16, 1>(i * 32 + 16) = (((v >> 8) & 0x00070007u) << 9) | ((v << 4) & 0x80008000u);
        d1.template select<16, 1>(i * 32 + 16) = (((v >> 12) & 0x00070007u) << 9) | (v & 0x80008000u);
    }
    es::simd<float, RC * 16> dot = xmx::dpas<8, RC, float>(b0, a0);
    dot = xmx::dpas<8, RC, float>(dot, b1, a1);
    return dot;
}
template<int RC>
ESIMD_INLINE void dot_block(es::simd<uint32_t, 64>& q, Lanes scale, es::simd<hf, RC * 16>& a0,
                            es::simd<hf, RC * 16>& a1, es::simd<float, RC * 16>& acc) SYCL_ESIMD_FUNCTION {
    es::simd<float, RC * 16> dot = block_dot<RC>(q, a0, a1);
    const es::simd<float, 16> d = e8m0_to_float(scale);
#pragma unroll
    for (int r = 0; r < RC; ++r)
        acc.template select<16, 1>(r * 16) += dot.template select<16, 1>(r * 16) * d;
}

struct DpasDestination {
    size_t row;
    float wt;
};

// All blocks of one 16-output tile. The summation order depends on neither Wide nor the plan format, and both Wide
// variants follow the same barrier schedule. Down shares A through SLM; gate/up loads all valid rows per work-item.
// Few: launches of a few tiles wait on load latency, so weights are prefetched two groups ahead.
// Larger launches fill the card with threads, where the same prefetch evicts live lines (0.5x at 32 gate/up hits).
template<bool Down, bool Wide, bool Few, int RC, bool Striped, bool Lazy = false>
ESIMD_INLINE void dpas_blocks(const uint8_t* p0, const uint8_t* p1, size_t row_stride, int x0, bool active,
                              const float* x, int nb, int valid, int tid, const int32_t* in_rows, int32_t my_in_row,
                              es::simd<float, RC * 16>& acc0, es::simd<float, RC * 16>& acc1) SYCL_ESIMD_FUNCTION {
    const unsigned pitch = unsigned(row_stride);
    for (int b0 = 0; b0 < nb; b0 += kGroupBlocks) {
        const int count = Wide || nb - b0 >= kGroupBlocks ? kGroupBlocks : nb - b0;
        if constexpr (Down) {
            if (b0 > 0) es::barrier();  // all consumers finished the previous group
            stage_a_slm_rows<RC>(x, my_in_row, valid, nb * 32, b0, count, tid);
            es::barrier();
        }
        if (!active) continue;
        static_assert(!Lazy || (Striped && !Down));
        std::conditional_t<Lazy, Lanes, es::simd<uint32_t, 272>> w0, w1;   // Lazy: the group's 4 x 16 scales
        const size_t group = Striped ? size_t(b0 / kGroupBlocks) * kStripedGroupBytes : 0;
        if constexpr (Lazy) {
            w0 = load_striped_scales(p0 + group);
            w1 = load_striped_scales(p1 + group);
        } else if constexpr (Striped) {
            load_striped_group(p0 + group, w0);
            if constexpr (!Down) load_striped_group(p1 + group, w1);
        } else if constexpr (Wide) {
            const int xg = x0 + b0 / kGroupBlocks * 17;
            if constexpr (Few) {
                if (b0 + kPrefetchGroups * kGroupBlocks < nb) {
                    prefetch_group_2d(p0, pitch, xg + kPrefetchGroups * 17);
                    if constexpr (!Down) prefetch_group_2d(p1, pitch, xg + kPrefetchGroups * 17);
                }
            }
            load_group_2d(p0, pitch, xg, w0);
            if constexpr (!Down) load_group_2d(p1, pitch, xg, w1);
        }
        const auto block = [&]<int J>() SYCL_ESIMD_FUNCTION {
            if constexpr (!Wide) if (J >= count) return;
            es::simd<hf, RC * 16> a0, a1;
            if constexpr (Down) {
                a0 = es::slm_block_load<hf, RC * 16>(uint32_t(J * RC * 64));
                a1 = es::slm_block_load<hf, RC * 16>(uint32_t(J * RC * 64 + RC * 32));
            } else {
                load_a<RC>(x, in_rows, valid, nb * 32, (b0 + J) * 32, a0, a1);
            }
            es::simd<uint32_t, 64> q;
            Lanes scale;
            if constexpr (Lazy) load_striped_block<J>(p0 + group, w0, q, scale);
            else if constexpr (Striped) pick_striped_block<J>(w0, q, scale);
            else if constexpr (Wide) split_block<J, 17>(w0, 4 * J, q, scale);
            else load_block_gather(p0, row_stride, b0 + J, q, scale);
            dot_block<RC>(q, scale, a0, a1, acc0);
            if constexpr (!Down) {
                if constexpr (Lazy) load_striped_block<J>(p1 + group, w1, q, scale);
                else if constexpr (Striped) pick_striped_block<J>(w1, q, scale);
                else if constexpr (Wide) split_block<J, 17>(w1, 4 * J, q, scale);
                else load_block_gather(p1, row_stride, b0 + J, q, scale);
                dot_block<RC>(q, scale, a0, a1, acc1);
            }
        };
        block.template operator()<0>();
        block.template operator()<1>();
        block.template operator()<2>();
        block.template operator()<3>();
    }
}

// Applies 2^15, SwiGLU or the hit weight, and stores the tile's rows (every other output when `alternate`).
template<bool Down, int RC, class Kernel>
ESIMD_INLINE void store_tile(const Kernel& k, int hit0, int valid, int n0, bool alternate, int row0, int odd,
                             es::simd<float, RC * 16>& acc0, es::simd<float, RC * 16>& acc1) SYCL_ESIMD_FUNCTION {
    const int N = Down ? k.K : k.FF;
    const float clamp_limit = k.clamp_limit;
    for (int r = 0; r < RC; ++r) if (r < valid) {
        const auto dst_row = k.destination(hit0 + r);
        es::simd<float, 16> values = acc0.template select<16, 1>(r * 16) * kE2m1Scale;
        if constexpr (Down) {
            values = values * dst_row.wt;
        } else {
            // A sum past -FLT_MAX (only with corrupt scales) would make SwiGLU -inf / inf = NaN.
            es::simd<float, 16> gg = es::max(values, -(std::numeric_limits<float>::max)());
            es::simd<float, 16> uu = acc1.template select<16, 1>(r * 16) * kE2m1Scale;
            if (clamp_limit > 0.0f) {
                gg = es::min(gg, clamp_limit);
                uu = es::max(-clamp_limit, es::min(uu, clamp_limit));
            }
            values = (gg / (1.0f + es::exp(-gg))) * uu;
        }
        if (alternate) {
            const es::simd<uint32_t, 16> offsets(uint32_t(odd * 4), 8u);
            es::scatter<float, 16>(k.out + dst_row.row * N + row0, offsets, values);
            continue;
        }
        float* dst = k.out + dst_row.row * N + n0;
        if (n0 + 16 <= N && (reinterpret_cast<uintptr_t>(dst) & 15u) == 0) {
            es::block_store<float, 16>(dst, values, es::properties{es::alignment<16>});
        } else {
#pragma unroll
            for (int n = 0; n < 16; ++n) if (n0 + n < N) dst[n] = values[n];
        }
    }
}

// Both plan formats use the same K-block order, SLM barriers and epilogue. Raw GGML rows load as transposed 2D
// blocks when the layout allows it (both DeepSeek shapes do): 2720-byte gate/up rows directly, 1224-byte down rows by
// giving each lane every other row of a 32-row group, which makes the pitch 2448. Other layouts take gathers.
template<bool Down, int RC, bool Few, class Kernel>
ESIMD_INLINE void dpas_tile(const Kernel& k, int hit0, int valid, int expert, int tid, int n0,
                            const int32_t* in_rows, int32_t my_in_row) SYCL_ESIMD_FUNCTION {
    const int N = Down ? k.K : k.FF, NK = Down ? k.FF : k.K;
    const bool active = n0 < N;
    const int nb = NK / 32;
    const size_t rb = mx::row_bytes(NK);
    const uint8_t* e0 = k.w0 + size_t(expert) * k.stride0;
    const uint8_t* e1 = Down ? e0 : k.w1 + size_t(expert) * k.stride1;
    const bool wide = nb % 8 == 0 && ((reinterpret_cast<uintptr_t>(e0) | reinterpret_cast<uintptr_t>(e1)) & 63u) == 0;
    const bool alternate = wide && nb % 16 != 0;   // N is a multiple of 32
    const int row0 = alternate ? n0 & ~31 : n0, odd = alternate ? (n0 >> 4) & 1 : 0;
    const uint8_t* p0 = active ? e0 + size_t(row0) * rb : e0;
    const uint8_t* p1 = active ? e1 + size_t(row0) * rb : e1;
    es::simd<float, RC * 16> acc0 = 0.0f, acc1 = 0.0f;
    if (wide)
        dpas_blocks<Down, true, Few, RC, false>(p0, p1, alternate ? 2 * rb : rb, odd * int(rb / 4), active, k.x, nb,
                                              valid, tid, in_rows, my_in_row, acc0, acc1);
    else
        dpas_blocks<Down, false, false, RC, false>(p0, p1, rb, 0, active, k.x, nb, valid, tid, in_rows, my_in_row, acc0,
                                            acc1);
    if (!active) return;
    store_tile<Down, RC>(k, hit0, valid, n0, alternate, row0, odd, acc0, acc1);
}

// Wave-25R: the same tile from the striped layout (mxfp4_striped_eligible banks only). Lazy loads each block of a
// gate/up group at its use instead of both weights' groups ahead: 0.5x for a few tiles, 1.04x once the card is full.
template<bool Down, bool Lazy, int RC, class Kernel>
ESIMD_INLINE void dpas_tile_striped(const Kernel& k, int hit0, int valid, int expert, int tid, int n0,
                                    const int32_t* in_rows, int32_t my_in_row) SYCL_ESIMD_FUNCTION {
    const int N = Down ? k.K : k.FF, NK = Down ? k.FF : k.K;
    const bool active = n0 < N;
    const size_t off = active ? size_t(n0) * mx::row_bytes(NK) : 0;
    const uint8_t* p0 = k.w0 + size_t(expert) * k.stride0 + off;
    const uint8_t* p1 = Down ? p0 : k.w1 + size_t(expert) * k.stride1 + off;
    es::simd<float, RC * 16> acc0 = 0.0f, acc1 = 0.0f;
    dpas_blocks<Down, true, false, RC, true, Lazy>(p0, p1, 0, 0, active, k.x, NK / 32, valid, tid, in_rows, my_in_row,
                                             acc0, acc1);
    if (active) store_tile<Down, RC>(k, hit0, valid, n0, false, n0, 0, acc0, acc1);
}

// Wave-25R small launches: one thread per tile leaves the card idle on load latency, and K cannot be split between
// partial sums without changing the rounding. So kTermThreads threads compute the scaled block terms of one hit's
// tile into SLM, and one of them adds the terms in block order: the bits of dpas_tile for any hit count.
inline constexpr int kTermMaxBlocks = 160;   // K = 5120
// Card-4 ABBA limits. Hits that share an expert go to the 8-row tiles, which read its weights once.
template<bool Down> inline constexpr int kFewHits = Down ? 1 : 6;
inline constexpr int kEagerTiles = 32;
template<bool Down>
inline bool one_hit_launch(int n_hits, int total_tiles, int NK) {
    return n_hits <= kFewHits<Down> && (n_hits <= 2 || total_tiles == n_hits) && NK <= kTermMaxBlocks * 32;
}
inline constexpr int kTermThreads = 4;        // per weight tensor: 8 for gate + up, 4 for down
template<bool Down, class Kernel>
ESIMD_INLINE void one_hit_tile_striped(const Kernel& k, int hit, int expert, int32_t in_row, int tid, int n0)
    SYCL_ESIMD_FUNCTION {
    constexpr int kSides = Down ? 1 : 2, kPer = kTermThreads;
    const int NK = Down ? k.FF : k.K, groups = NK / 128, side = tid % kSides, part = tid / kSides;
    const uint8_t* w = side ? k.w1 + size_t(expert) * k.stride1 : k.w0 + size_t(expert) * k.stride0;
    w += size_t(n0) * mx::row_bytes(NK);
    const float* xr = k.x + size_t(in_row) * NK;
    const int g1 = groups * (part + 1) / kPer;
    const uint32_t slm = uint32_t(side * kTermMaxBlocks * 64);
#pragma nounroll
    for (int g = groups * part / kPer; g < g1; ++g) {
        es::simd<uint32_t, 272> wg;
        load_striped_group(w + size_t(g) * kStripedGroupBytes, wg);
        es::simd<float, 64> terms;
        const auto block = [&]<int J>() SYCL_ESIMD_FUNCTION {
            es::simd<hf, 32> a = load_a_row(xr + (g * 4 + J) * 32);
            es::simd<hf, 16> a0 = a.template select<16, 1>(0), a1 = a.template select<16, 1>(16);
            es::simd<uint32_t, 64> q;
            Lanes scale;
            pick_striped_block<J>(wg, q, scale);
            terms.template select<16, 1>(J * 16) = block_dot<1>(q, a0, a1) * e8m0_to_float(scale);
        };
        block.template operator()<0>();
        block.template operator()<1>();
        block.template operator()<2>();
        block.template operator()<3>();
        es::slm_block_store<float, 64>(slm + uint32_t(g) * 256, terms);
    }
    es::barrier();
    if (tid != 0) return;
    es::simd<float, 16> acc0 = 0.0f, acc1 = 0.0f;
#pragma nounroll
    for (int g = 0; g < groups; ++g) {
        es::simd<float, 64> t0 = es::slm_block_load<float, 64>(uint32_t(g) * 256);
        es::simd<float, 64> t1;
        if constexpr (!Down) t1 = es::slm_block_load<float, 64>(uint32_t(kTermMaxBlocks * 64 + g * 256));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc0 += t0.template select<16, 1>(j * 16);
            if constexpr (!Down) acc1 += t1.template select<16, 1>(j * 16);
        }
    }
    store_tile<Down, 1>(k, hit, 1, n0, false, n0, 0, acc0, acc1);
}

template<bool Down, bool Striped = false, bool Lazy = false>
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
    ESIMD_INLINE DpasDestination destination(int h) const SYCL_ESIMD_FUNCTION {
        return {out_map ? size_t(out_map[h]) : size_t(h), Down ? wt[h] : 0.0f};
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        constexpr int RC = 8;
        if constexpr (Down) es::slm_init<RC * 32 * sizeof(hf) * kGroupBlocks>();
        const int mt = int(it.get_group(0));
        if (mt >= total_tiles) return;
        const auto gr = find_group(groups, n_groups, mt);
        const int hit0 = gr.start + (mt - gr.tile0) * RC;
        const int valid = (RC < gr.count - (mt - gr.tile0) * RC) ? RC : gr.count - (mt - gr.tile0) * RC;
        const int tid = int(it.get_local_id(1));
        const int n0 = (int(it.get_group(1)) * 8 + tid) * 16;
        if constexpr (Down) {
            const int h = hit0 + tid;
            const int32_t my_in_row = tid < valid ? (act_map ? act_map[h] : h) : 0;
            if constexpr (Striped)
                dpas_tile_striped<Down, Lazy, RC>(*this, hit0, valid, gr.expert, tid, n0, nullptr, my_in_row);
            else dpas_tile<Down, RC, false>(*this, hit0, valid, gr.expert, tid, n0, nullptr, my_in_row);
        } else {
            if (n0 >= FF) return;
            int32_t in_rows[RC]{};   // read once: the K loop must not reload the plan
#pragma unroll
            for (int r = 0; r < RC; ++r)
                if (r < valid) in_rows[r] = tok[hit0 + r];
            if constexpr (Striped)
                dpas_tile_striped<Down, Lazy, RC>(*this, hit0, valid, gr.expert, tid, n0, in_rows, 0);
            else dpas_tile<Down, RC, false>(*this, hit0, valid, gr.expert, tid, n0, in_rows, 0);
        }
    }
};

template<bool Down, bool Striped = false>
struct Mxfp4MoeInlineDpasKernel {
    const uint8_t *w0, *w1;
    size_t stride0, stride1;
    const float* x;
    float* out;
    Mxfp4MoeInlinePlan36 plan;
    int FF, K;
    float clamp_limit;

    ESIMD_INLINE DpasDestination destination(int h) const SYCL_ESIMD_FUNCTION {
        const auto hit = plan.hit(h);
        return {size_t(hit.out_row), Down ? hit.wt : 0.0f};
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        constexpr int RC = 8;
        if constexpr (Down) es::slm_init<RC * 32 * sizeof(hf) * kGroupBlocks>();
        // Only tile starts carry a length. Both early exits are work-group uniform.
        const int hit0 = int(it.get_group(0));
        if (hit0 >= plan.n_hits) return;
        const int valid = int(plan.word(hit0) >> 56);
        if (valid == 0) return;
        const int expert = plan.hit(hit0).expert;
        const int tid = int(it.get_local_id(1));
        const int n0 = (int(it.get_group(1)) * 8 + tid) * 16;
        if constexpr (Down) {
            const int32_t my_in_row = tid < valid ? plan.hit(hit0 + tid).tok_or_act : 0;
            if constexpr (Striped)
                dpas_tile_striped<Down, false, RC>(*this, hit0, valid, expert, tid, n0, nullptr, my_in_row);
            else dpas_tile<Down, RC, true>(*this, hit0, valid, expert, tid, n0, nullptr, my_in_row);
        } else {
            if (n0 >= FF) return;
            int32_t in_rows[RC]{};
#pragma unroll
            for (int r = 0; r < RC; ++r)
                if (r < valid) in_rows[r] = plan.hit(hit0 + r).tok_or_act;
            if constexpr (Striped)
                dpas_tile_striped<Down, false, RC>(*this, hit0, valid, expert, tid, n0, in_rows, 0);
            else dpas_tile<Down, RC, true>(*this, hit0, valid, expert, tid, n0, in_rows, 0);
        }
    }
};

// Wave-25R: one work-group per (hit, 16-output tile) of a striped bank, for launches of which one_hit_launch() holds.
template<bool Down>
struct Mxfp4MoeStripedOneHitKernel {
    const uint8_t *w0, *w1;
    size_t stride0, stride1;
    const float* x;
    float* out;
    const int32_t *tok, *expert;
    const float* wt;
    int n_hits, FF, K;
    float clamp_limit;
    const int32_t *act_map, *out_map;
    ESIMD_INLINE DpasDestination destination(int h) const SYCL_ESIMD_FUNCTION {
        return {out_map ? size_t(out_map[h]) : size_t(h), Down ? wt[h] : 0.0f};
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<(Down ? 1 : 2) * kTermMaxBlocks * 64>();
        const int h = int(it.get_group(0));
        const int32_t in_row = Down ? (act_map ? act_map[h] : h) : tok[h];
        one_hit_tile_striped<Down>(*this, h, expert[h], in_row, int(it.get_local_id(1)), int(it.get_group(1)) * 16);
    }
};
template<bool Down>
struct Mxfp4MoeInlineStripedOneHitKernel {
    const uint8_t *w0, *w1;
    size_t stride0, stride1;
    const float* x;
    float* out;
    Mxfp4MoeInlinePlan36 plan;
    int FF, K;
    float clamp_limit;
    ESIMD_INLINE DpasDestination destination(int h) const SYCL_ESIMD_FUNCTION {
        const auto hit = plan.hit(h);
        return {size_t(hit.out_row), Down ? hit.wt : 0.0f};
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<(Down ? 1 : 2) * kTermMaxBlocks * 64>();
        const int h = int(it.get_group(0));
        const auto hit = plan.hit(h);
        one_hit_tile_striped<Down>(*this, h, hit.expert, hit.tok_or_act, int(it.get_local_id(1)),
                                   int(it.get_group(1)) * 16);
    }
};
inline void validate_striped(const uint8_t* w0, size_t s0, const uint8_t* w1, size_t s1, int N, int NK) {
    const size_t bytes = size_t(N) * mx::row_bytes(NK);
    if (!mxfp4_striped_eligible(w0, N, NK) || s0 != bytes ||
        (w1 && (!mxfp4_striped_eligible(w1, N, NK) || s1 != bytes)))
        throw std::invalid_argument("mxfp4_moe: bank cannot be in the striped layout");
}
#endif

template<bool Down, bool Dpas>
sycl::event launch(sycl::queue& q, const uint8_t* w0, size_t s0, const uint8_t* w1, size_t s1,
                   const float* x, float* out, const int32_t* tok, const int32_t* expert,
                   const float* wt, int n_hits, const Mxfp4MoeGroup* groups, int n_groups,
                   int total_tiles, int E, int FF, int K, int M, float clamp,
                   const int32_t* act_map = nullptr, const int32_t* out_map = nullptr, bool striped = false) {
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
        const sycl::nd_range<2> range{{size_t(total_tiles), size_t(((nt + 7) / 8) * 8)}, {1, 8}};
        if (striped) {
            validate_striped(w0, s0, w1, s1, N, Down ? FF : K);
            constexpr int T = kTermThreads * (Down ? 1 : 2);
            if (one_hit_launch<Down>(n_hits, total_tiles, Down ? FF : K))
                return q.parallel_for(sycl::nd_range<2>{{size_t(n_hits), size_t(nt * T)}, {1, size_t(T)}},
                    Mxfp4MoeStripedOneHitKernel<Down>{w0,w1,s0,s1,x,out,tok,expert,wt,n_hits,FF,K,clamp,act_map,
                                                      out_map});
            if constexpr (!Down)
                if (total_tiles > kEagerTiles)
                    return q.parallel_for(range,
                        DpasKernel<Down, true, true>{w0,w1,s0,s1,x,out,tok,expert,wt,groups,n_hits,n_groups,FF,K,
                                                     total_tiles,clamp,act_map,out_map});
            return q.parallel_for(range,
                DpasKernel<Down, true>{w0,w1,s0,s1,x,out,tok,expert,wt,groups,n_hits,n_groups,FF,K,total_tiles,clamp,
                                       act_map,out_map});
        }
        return q.parallel_for(range,
            DpasKernel<Down>{w0,w1,s0,s1,x,out,tok,expert,wt,groups,n_hits,n_groups,FF,K,total_tiles,clamp,
                             act_map,out_map});
    } else
#endif
    {
        if (striped) throw std::invalid_argument("mxfp4_moe: the scalar kernels read the raw GGML layout only");
        constexpr int RC = 8;
        const int N = Down ? K : FF;
        const int rgs = (N + 7) / 8;
        return q.parallel_for(sycl::nd_range<1>{size_t(total_tiles) * rgs * 128, 128},
            LosslessKernel<RC, Down>{{},w0,w1,s0,s1,x,out,tok,expert,wt,groups,
                                     n_hits,n_groups,FF,K,rgs,total_tiles,clamp,act_map,out_map});
    }
}

template<bool Down, bool Dpas>
sycl::event launch_inline(sycl::queue& q, const uint8_t* w0, size_t s0, const uint8_t* w1, size_t s1,
                          const float* x, float* out, const Mxfp4MoeInlinePlan36& plan, int E, int FF, int K,
                          int M, float clamp, bool striped = false) {
    mx::validate_shape(FF, K, M);
    const int n_hits = plan.n_hits;
    if (FF % 32 || n_hits < 1 || n_hits > 36 || n_hits > M * 64 || E < 1 || !(clamp >= 0.0f) || !std::isfinite(clamp) ||
        !q.is_in_order() || !w0 || !x || !out || (!Down && !w1))
        throw std::invalid_argument("mxfp4_moe: invalid inline decode shape, queue, pointers, or clamp");
    const int N = Down ? K : FF;
    const int NK = Down ? FF : K;
    const size_t rb = mx::row_bytes(NK);
    if (s0 < size_t(N) * rb || (!Down && s1 < size_t(FF) * rb))
        throw std::invalid_argument("mxfp4_moe: invalid inline expert stride");
    for (int h = 0; h < n_hits; ++h) {
        const auto hp = plan.hit(h);
        const int in_limit = Down ? n_hits : M;
        if (hp.tok_or_act < 0 || hp.tok_or_act >= in_limit || hp.expert < 0 || hp.expert >= E ||
            hp.out_row < 0 || hp.out_row >= n_hits || !std::isfinite(hp.wt))
            throw std::invalid_argument("mxfp4_moe: inline hit outside its input, output, or expert bank");
    }
    const size_t out_bytes = size_t(n_hits) * size_t(N) * sizeof(float);
    const size_t in_bytes = size_t(Down ? n_hits : M) * size_t(NK) * sizeof(float);
    if (!mx::detail::ranges_disjoint(out, out_bytes, x, in_bytes) ||
        !mx::detail::ranges_disjoint(out, out_bytes, w0, size_t(E) * s0) ||
        (!Down && !mx::detail::ranges_disjoint(out, out_bytes, w1, size_t(E) * s1)))
        throw std::invalid_argument("mxfp4_moe: inline output overlaps input or weights");
#ifndef B70_XE_LPG
    if constexpr (Dpas) {
        const int nt = (N + 15) / 16;
        const sycl::nd_range<2> range{{size_t(n_hits), size_t(((nt + 7) / 8) * 8)}, {1, 8}};
        if (striped) {
            validate_striped(w0, s0, w1, s1, N, NK);
            constexpr int T = kTermThreads * (Down ? 1 : 2);
            int tiles = 0;
            for (int h = 0; h < n_hits; ++h) tiles += (plan.word(h) >> 56) != 0;
            if (one_hit_launch<Down>(n_hits, tiles, NK))
                return q.parallel_for(sycl::nd_range<2>{{size_t(n_hits), size_t(nt * T)}, {1, size_t(T)}},
                    Mxfp4MoeInlineStripedOneHitKernel<Down>{w0,w1,s0,s1,x,out,plan,FF,K,clamp});
            return q.parallel_for(range, Mxfp4MoeInlineDpasKernel<Down, true>{w0,w1,s0,s1,x,out,plan,FF,K,clamp});
        }
        return q.parallel_for(range, Mxfp4MoeInlineDpasKernel<Down>{w0,w1,s0,s1,x,out,plan,FF,K,clamp});
    }
#endif
    if (striped) throw std::invalid_argument("mxfp4_moe: the scalar kernels read the raw GGML layout only");
    const int rgs = (N + 7) / 8;
    const auto range = sycl::nd_range<1>{size_t(n_hits) * size_t(rgs) * 128, 128};
    const auto launch_rc = [&]<int RC>() {
        return q.parallel_for(range, Mxfp4MoeInlineDecKernel<Down,RC>{{},w0,w1,s0,s1,x,out,plan,FF,K,rgs,clamp});
    };
    sycl::event last;
    if (plan.reserved1 & 0x01) last = launch_rc.template operator()<1>();
    if (plan.reserved1 & 0x02) last = launch_rc.template operator()<2>();
    if (plan.reserved1 & 0x0c) last = launch_rc.template operator()<4>();
    if (plan.reserved1 & 0xf0) last = launch_rc.template operator()<8>();
    return last;
}
} // namespace detail

// Wave-25R: raw GGML rows <-> striped tiles in place (experts N * row_bytes(K) apart, no VRAM scratch: a tile's
// permutation runs in SLM). Queued on q; false (nothing queued) when the bank is not mxfp4_striped_eligible.
inline bool repack_mxfp4_striped_inplace(sycl::queue& q, uint8_t* bank, int n_experts, int N, int K) {
    return detail::striped_repack<true>(q, bank, n_experts, N, K);
}
inline bool unpack_mxfp4_striped_inplace(sycl::queue& q, uint8_t* bank, int n_experts, int N, int K) {
    return detail::striped_repack<false>(q, bank, n_experts, N, K);
}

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
// striped: every MXFP4 bank passed here is in the striped layout (dpas only; 0-ULP vs the raw rows).
inline void run_mxfp4_moe_bank(sycl::queue& q, bool dpas, bool gate_up_mxfp4, const uint8_t* wg, size_t sg,
                               const uint8_t* wu, size_t su, const uint8_t* wd, size_t sd, const float* x,
                               float* act, float* out, const Mxfp4MoeDevicePlan& d, int n_local, int FF, int K,
                               int M, float clamp_limit, bool striped = false) {
    if (striped) {
        if (!dpas) throw std::invalid_argument("mxfp4_moe: the scalar kernels read the raw GGML layout only");
        if (gate_up_mxfp4)
            detail::launch<false, true>(q, wg, sg, wu, su, x, act, d.tok, d.expert, d.wt, d.n_hits, d.groups, d.n_groups,
                                        d.total_tiles, n_local, FF, K, M, clamp_limit, nullptr, nullptr, true);
        const int32_t* act_rows = gate_up_mxfp4 ? nullptr : d.perm;
        detail::launch<true, true>(q, wd, sd, nullptr, 0, act, out, d.tok, d.expert, d.wt, d.n_hits, d.groups,
                                   d.n_groups, d.total_tiles, n_local, FF, K, M, 0.0f, act_rows, d.perm, true);
        return;
    }
    if (gate_up_mxfp4) {
        (dpas ? launch_mxfp4_moe_gate_up_dpas : launch_mxfp4_moe_gate_up_lossless)(
            q, wg, sg, wu, su, x, act, d.tok, d.expert, d.wt, d.n_hits, d.groups, d.n_groups, d.total_tiles,
            n_local, FF, K, M, clamp_limit, nullptr, nullptr);
    }
    (dpas ? launch_mxfp4_moe_down_dpas : launch_mxfp4_moe_down_lossless)(
        q, wd, sd, act, out, d.tok, d.expert, d.wt, d.n_hits, d.groups, d.n_groups, d.total_tiles, n_local, K, FF,
        M, gate_up_mxfp4 ? nullptr : d.perm, d.perm);
}

// Zero-copy small-decode entry. The caller uses fast_mxfp4_dec_enabled() and
// falls back to run_mxfp4_moe_bank for disabled, M>=8, or >36-hit launches.
// dpas=true uses Mxfp4MoeInlineDpasKernel (0-ULP vs DpasKernel).
// dpas=false and Xe-LPG use Mxfp4MoeInlineDecKernel (0-ULP vs LosslessKernel).
inline void run_mxfp4_moe_bank_inline(sycl::queue& q, bool dpas, bool gate_up_mxfp4, const uint8_t* wg, size_t sg,
                                      const uint8_t* wu, size_t su, const uint8_t* wd, size_t sd, const float* x,
                                      float* act, float* out, const Mxfp4MoeSortedPlan& p, int n_local, int FF, int K,
                                      int M, float clamp_limit, bool striped = false,
                                      const Dsv41Plan& plan = Dsv41Plan{}) {
    if (!fast_mxfp4_dec_enabled(plan) || M < 1 || M >= 8 || p.n_hits < 1 || p.n_hits > 36)
        throw std::invalid_argument("mxfp4_moe: inline decode requires the fast switch, M=1..7, and 1..36 hits");
    if (gate_up_mxfp4) {
        const auto gu = build_mxfp4_moe_inline_plan36(p, true, false);
        (dpas ? detail::launch_inline<false, true> : detail::launch_inline<false, false>)(
            q, wg, sg, wu, su, x, act, gu, n_local, FF, K, M, clamp_limit, striped);
    }
    const auto down = build_mxfp4_moe_inline_plan36(p, gate_up_mxfp4, true);
    (dpas ? detail::launch_inline<true, true> : detail::launch_inline<true, false>)(
        q, wd, sd, nullptr, 0, act, out, down, n_local, FF, K, M, 0.0f, striped);
}
#endif
} // namespace b70::dsv41_mxfp4_moe
