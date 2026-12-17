#pragma once
// Wave-22C Track B: 0-ULP tree-masked DSV41 MLA verify (DSpark DDTree, M <= 8 nodes).
// Include after (or instead of) xe2_dsv41_attn.hpp; compile with -fp-model=precise -ffp-contract=off.
//
// Node m of the tree sits at pos = pos0 + depth[m]. Its window is, in strictly ascending position
// order, exactly what attend_and_update_window sees as the last row of a linear rollout of the
// branch root -> m: the older context from raw_cache.ring_f16 (positions < pos0), then the tree
// ancestors at depths 0..depth[m] (ending with m itself), then the k_sel compressed rows indexed by
// topk_sorted_dev[m * k_sel + ...] and clamped at visible(pos). The per-head arithmetic (SG16 dot,
// fmax, sum256, PV order, sink, de-RoPE) is the reference kernel's, so every node is 0-ULP against
// the reference on its branch. raw_cache.ring_f16 is never written during verify; once a branch is
// accepted, commit_window_tree_path writes exactly that branch's FP16 rows.
#include "xe2_dsv41_attn.hpp"

#include <cstdint>
#include <initializer_list>

namespace b70::dsv41_attn {

inline constexpr int kMaxTreeM = 8;

struct Dsv41TreeMask {
    int M = 0;
    int8_t parent_idx[kMaxTreeM] = {};
    uint8_t depth[kMaxTreeM] = {};
    uint8_t ancestor_mask[kMaxTreeM] = {}; // bit a set <=> a is m or an ancestor of m
};

// Index of the k-th (0-based) set bit of an 8-bit mask, or -1. Host and device.
constexpr int tree_nth_set_bit(uint32_t mask, int k) {
    for (int b = 0; b < kMaxTreeM; ++b) {
        if ((mask >> b) & 1u) {
            if (k == 0) return b;
            --k;
        }
    }
    return -1;
}

// Window of a node at depth d (pos = pos0 + d): positions [first, pos], len rows, the first ctx of
// them from the ring (positions < pos0), then the d + 1 path nodes. kSwa > kMaxTreeM keeps every
// ancestor inside the window.
struct TreeWindowPlan {
    int pos, len, ctx, first;
};
constexpr TreeWindowPlan tree_window_plan(int pos0, int d) {
    const int pos = pos0 + d;
    const int len = pos + 1 < kSwa ? pos + 1 : kSwa;
    return {pos, len, len - (d + 1), pos + 1 - len};
}
static_assert(kSwa > kMaxTreeM && (kSwa & (kSwa - 1)) == 0, "tree window assumes a power-of-two SWA > 8");

// Full invariant check: 1 <= M <= 8, parent_idx[0] = -1, 0 <= parent_idx[m] < m, depth from parents,
// ancestor_mask[m] = bit m | ancestor_mask[parent]. Entries past M must be zero.
inline bool tree_mask_valid(const Dsv41TreeMask& t) noexcept {
    if (t.M < 1 || t.M > kMaxTreeM) return false;
    for (int m = 0; m < kMaxTreeM; ++m) {
        if (m >= t.M) {
            if (t.parent_idx[m] || t.depth[m] || t.ancestor_mask[m]) return false;
            continue;
        }
        const int p = t.parent_idx[m];
        if (m == 0) {
            if (p != -1 || t.depth[0] != 0 || t.ancestor_mask[0] != 1u) return false;
            continue;
        }
        if (p < 0 || p >= m || t.depth[m] != t.depth[p] + 1 ||
            t.ancestor_mask[m] != uint8_t((1u << m) | t.ancestor_mask[p]))
            return false;
    }
    return true;
}

inline Dsv41TreeMask make_tree_mask(const int* parent_idx, int M) {
    detail::require(M >= 1 && M <= kMaxTreeM && parent_idx, "DSV41 tree M must be 1..8");
    Dsv41TreeMask t;
    t.M = M;
    for (int m = 0; m < M; ++m) {
        const int p = parent_idx[m];
        detail::require(m ? p >= 0 && p < m : p == -1, "DSV41 tree parent_idx must be -1 (root) or < m");
        t.parent_idx[m] = int8_t(p);
        t.depth[m] = m ? uint8_t(t.depth[p] + 1) : 0;
        t.ancestor_mask[m] = uint8_t((1u << m) | (m ? t.ancestor_mask[p] : 0u));
    }
    detail::require(tree_mask_valid(t), "DSV41 invalid tree");
    return t;
}
inline Dsv41TreeMask make_tree_mask(std::initializer_list<int> parent_idx) {
    return make_tree_mask(parent_idx.begin(), int(parent_idx.size()));
}
inline Dsv41TreeMask make_chain_tree(int M) {
    int parent[kMaxTreeM];
    for (int m = 0; m < kMaxTreeM; ++m) parent[m] = m - 1;
    return make_tree_mask(parent, M);
}

inline int tree_max_depth(const Dsv41TreeMask& t) {
    int d = 0;
    for (int m = 0; m < t.M; ++m) d = t.depth[m] > d ? t.depth[m] : d;
    return d;
}

// Root -> node path (ancestors in ascending index order are in ascending depth order). Returns depth + 1.
inline int tree_path(const Dsv41TreeMask& t, int node, int* out) {
    detail::require(tree_mask_valid(t) && node >= 0 && node < t.M && out, "DSV41 invalid tree path query");
    const int n = t.depth[node] + 1;
    for (int k = 0; k < n; ++k) out[k] = tree_nth_set_bit(t.ancestor_mask[node], k);
    return n;
}

// An accepted chain is a root-anchored path: nodes[0] = 0, parent(nodes[k]) = nodes[k - 1].
inline bool tree_path_valid(const Dsv41TreeMask& t, const int* nodes, int n_acc) noexcept {
    if (!tree_mask_valid(t) || n_acc < 1 || n_acc > t.M || !nodes || nodes[0] != 0) return false;
    for (int k = 1; k < n_acc; ++k)
        if (nodes[k] <= 0 || nodes[k] >= t.M || t.parent_idx[nodes[k]] != nodes[k - 1]) return false;
    return true;
}

// Kernel-argument packing: 8 bits of ancestor mask and 4 bits of depth per node (no indexed arrays
// in kernel arguments, so nothing lands in private memory).
inline uint64_t tree_pack_masks(const Dsv41TreeMask& t) {
    uint64_t v = 0;
    for (int m = 0; m < t.M; ++m) v |= uint64_t(t.ancestor_mask[m]) << (8 * m);
    return v;
}
inline uint32_t tree_pack_depths(const Dsv41TreeMask& t) {
    uint32_t v = 0;
    for (int m = 0; m < t.M; ++m) v |= uint32_t(t.depth[m]) << (4 * m);
    return v;
}
inline uint32_t tree_pack_path(const int* nodes, int n_acc) {
    uint32_t v = 0;
    for (int k = 0; k < n_acc; ++k) v |= uint32_t(nodes[k]) << (3 * k);
    return v;
}

// Tree verify fuses the inverse RoPE only up to this many nodes (decided by the Card-4 ABBA in
// arcane/tests/test_dsv41_w22c_tree_mla_gpu.py; both settings are 0-ULP).
inline constexpr int kTreeFuseDeropeMaxM = 5;

} // namespace b70::dsv41_attn

#ifndef B70_SHARED_HOST_ONLY
namespace b70::dsv41_attn {
namespace tree_detail {

inline auto tree_props() {
    return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                       sycl::ext::oneapi::experimental::sub_group_size<16>};
}

// Same RTE conversion as the reference staging. Row m = sycl::half(kv_rot[m]).
struct Dsv41TreeStageKernel {
    const float* kv_rot;
    sycl::half* dst;
    size_t n;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return tree_props(); }
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i < n) dst[i] = sycl::half(kv_rot[i]);
    }
};

// One work-group of 256 per (node, head): the reference kernel with a tree-mapped window.
template<bool Fused>
struct Dsv41TreeAttnKernel {
    const sycl::half* ring;
    const sycl::half* tree_rows;
    const float* q_rot;
    const float* sinks;
    const sycl::half* comp;
    const int32_t* topk;
    float* out;
    uint64_t masks;
    uint32_t depths;
    int pos0, ratio, selected;
    float scale;
    detail::Rope rope;
    detail::LocalFloats logits, partial;
    sycl::local_accessor<int32_t, 1> rows, path;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return tree_props(); }

    void operator()(sycl::nd_item<1> it) const {
        const size_t head = it.get_group(0);
        const int m = head / kHeads, lane = it.get_local_linear_id();
        const auto sg = it.get_sub_group();
        const int d = int((depths >> (4 * m)) & 15u);
        const uint32_t mask = uint32_t(masks >> (8 * m)) & 0xffu;
        const auto plan = tree_window_plan(pos0, d);
        const int pos = plan.pos, len = plan.len, ctx = plan.ctx, first = plan.first;
        const int visible = ratio ? (pos + 1) / ratio : 0;
        const int count = len + selected;
        const float* query = q_rot + head * kHeadDim;
        const float sink = sinks[head % kHeads];
        for (int j = lane; j < selected; j += 256) {
            const int id = topk[size_t(m) * selected + j];
            rows[j] = id >= 0 && id < visible ? id : -1;
        }
        if (lane <= d) path[lane] = tree_nth_set_bit(mask, lane);
        it.barrier(sycl::access::fence_space::local_space);
        const auto value = [&](int j) -> const sycl::half* {
            if (j < ctx) return ring + size_t((first + j) & (kSwa - 1)) * kHeadDim;
            if (j < len) return tree_rows + size_t(path[j - ctx]) * kHeadDim;
            const int id = rows[j - len];
            return id < 0 ? nullptr : comp + size_t(id) * kCompRowHalfs;
        };
        float mx = sink;
        for (int j = sg.get_group_linear_id(); j < count; j += 16) {
            const auto* v = value(j);
            float score = detail::neg_inf;
            if (v) {
                float dot = 0;
#pragma unroll 4
                for (int e = sg.get_local_linear_id(); e < kHeadDim; e += 16)
                    dot += query[e] * float(v[e]);
                score = detail::sum16(sg, dot) * scale;
            }
            if (sg.get_local_linear_id() == 0) logits[j] = score;
            mx = sycl::fmax(mx, score);
        }
        mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
        it.barrier(sycl::access::fence_space::local_space);
        float sum = 0;
        for (int j = lane; j < count; j += 256) {
            const float weight = sycl::exp(logits[j] - mx);
            logits[j] = weight;
            sum += weight;
        }
        const float inv = 1.0f / (detail::sum256(it, partial, sum) + sycl::exp(sink - mx));
        float lo = 0, hi = 0;
        for (int j = 0; j < count; ++j) {
            const auto* v = value(j);
            if (v) {
                lo += logits[j] * float(v[lane]);
                hi += logits[j] * float(v[lane + 256]);
            }
        }
        const float lo_norm = lo * inv;
        const float hi_norm = hi * inv;
        out[head * kHeadDim + lane] = lo_norm;
        float high = hi_norm;
        if constexpr (Fused) {
            const float mate_hi_norm = sycl::permute_group_by_xor(sg, hi_norm, 1u);
            if (lane >= 192) {
                const int pair = (lane - 192) / 2;
                const float theta = rope.angle(pos, pair);
                const float c = sycl::cos(theta) * rope.magnitude;
                const float s = -sycl::sin(theta) * rope.magnitude;
                high = (lane & 1) ? mate_hi_norm * s + hi_norm * c : hi_norm * c - mate_hi_norm * s;
            }
        }
        out[head * kHeadDim + lane + 256] = high;
    }
};

// Unfused inverse RoPE: the reference rope_last64_inplace_f32 element kernel at pos0 + depth[m].
struct Dsv41TreeDeropeKernel {
    float* out;
    uint32_t depths;
    int pos0;
    size_t n;
    detail::Rope rope;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return tree_props(); }
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i >= n) return;
        const int m = (i / 32) / kHeads;
        const int pos = pos0 + int((depths >> (4 * m)) & 15u);
        const float theta = rope.angle(pos, i % 32);
        const float c = sycl::cos(theta) * rope.magnitude, s = sycl::sin(theta) * rope.magnitude;
        detail::rotate(out + (i / 32) * kHeadDim + (kHeadDim - kRopeDim) + 2 * (i % 32), c, -s);
    }
};

struct Dsv41TreeCommitKernel {
    const sycl::half* src;
    sycl::half* ring;
    uint32_t nodes;
    int pos0;
    size_t n;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return tree_props(); }
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i >= n) return;
        const int step = i / kHeadDim;
        const int node = int((nodes >> (3 * step)) & 7u);
        ring[size_t((pos0 + step) % kSwa) * kHeadDim + i % kHeadDim] = src[size_t(node) * kHeadDim + i % kHeadDim];
    }
};

inline sycl::nd_range<1> flat_range(size_t n) {
    return sycl::nd_range<1>{((n - 1) / detail::kWG + 1) * detail::kWG, detail::kWG};
}

} // namespace tree_detail

// Tree verify. raw_cache.ring_f16 is read only. scratch_win_f16 receives tree.M FP16 rows
// (row m = sycl::half(kv_rot_dev[m])) and must be kept until commit_window_tree_path.
// q_rot_dev / attn_derope_out_dev: tree.M x kHeads x kHeadDim; kv_rot_dev: tree.M x kHeadDim;
// topk_sorted_dev: tree.M x k_sel (ratio > 0). Node m sits at pos0 + depth[m]. The inverse RoPE is
// fused into the attention kernel when M <= fuse_derope_max_m (0 = never, 8 = always).
inline void attend_window_tree(
    sycl::queue& q, const RawWindowCache& raw_cache, const float* q_rot_dev, const float* kv_rot_dev,
    const float* attn_sinks_dev, const sycl::half* comp_rows_f16, const int32_t* topk_sorted_dev, int k_sel,
    int pos0, const Dsv41TreeMask& tree, int ratio, sycl::half* scratch_win_f16, float* attn_derope_out_dev,
    int fuse_derope_max_m = kTreeFuseDeropeMaxM) {
    detail::ordered(q);
    detail::require(tree_mask_valid(tree), "DSV41 invalid tree mask");
    const int M = tree.M;
    const int end = detail::end_pos(pos0, tree_max_depth(tree) + 1);
    detail::require(ratio >= 0 && ratio <= 2 && k_sel >= 0 && k_sel <= kTopK, "DSV41 invalid attention arguments");
    const int selected = ratio ? k_sel : 0;
    const int n_comp = selected ? end / ratio : 0;
    const size_t n = size_t(M) * kHeads * kHeadDim;
    const sycl::half* ring = raw_cache.ring_f16;
    detail::require(ring && raw_cache.vram_bytes == size_t(kSwa) * kHeadDim * sizeof(sycl::half),
                    "DSV41 uninitialized window");
    detail::check_buffers({{scratch_win_f16, size_t(M) * kHeadDim}, {attn_derope_out_dev, n}},
                          {{ring, size_t(kSwa) * kHeadDim}, {q_rot_dev, n}, {kv_rot_dev, size_t(M) * kHeadDim},
                           {attn_sinks_dev, kHeads}, {comp_rows_f16, size_t(n_comp) * kCompRowHalfs},
                           {topk_sorted_dev, size_t(M) * selected}});
    const size_t staged = size_t(M) * kHeadDim;
    q.parallel_for(tree_detail::flat_range(staged), tree_detail::Dsv41TreeStageKernel{kv_rot_dev, scratch_win_f16, staged});
    const float scale = 1.0f / std::sqrt(float(kHeadDim));
    const bool fused = M <= fuse_derope_max_m;
    const uint64_t masks = tree_pack_masks(tree);
    const uint32_t depths = tree_pack_depths(tree);
    const auto rope = detail::resolve_rope(ratio);
    auto submit = [&]<bool Fused>() {
        q.submit([&](sycl::handler& h) {
            detail::LocalFloats logits(kSwa + selected, h), partial(16, h);
            sycl::local_accessor<int32_t, 1> rows(std::max(1, selected), h), path(kMaxTreeM, h);
            h.parallel_for(sycl::nd_range<1>{size_t(M) * kHeads * 256, 256},
                           tree_detail::Dsv41TreeAttnKernel<Fused>{
                               ring, scratch_win_f16, q_rot_dev, attn_sinks_dev, comp_rows_f16, topk_sorted_dev,
                               attn_derope_out_dev, masks, depths, pos0, ratio, selected, scale, rope, logits,
                               partial, rows, path});
        });
    };
    if (fused) submit.template operator()<true>();
    else       submit.template operator()<false>();
    if (!fused) {
        const size_t pairs = size_t(M) * kHeads * 32;
        q.parallel_for(tree_detail::flat_range(pairs),
                       tree_detail::Dsv41TreeDeropeKernel{attn_derope_out_dev, depths, pos0, pairs, rope});
    }
}

// After acceptance: write accepted_nodes[0..n_acc-1] (a root-anchored path of the verified tree)
// into ring slots (pos0 + step) % kSwa from the verify's FP16 rows. Nothing else is touched.
inline void commit_window_tree_path(sycl::queue& q, RawWindowCache& raw_cache, const sycl::half* scratch_win_f16,
                                    const Dsv41TreeMask& tree, const int* accepted_nodes, int n_acc, int pos0) {
    detail::ordered(q);
    detail::require(tree_path_valid(tree, accepted_nodes, n_acc), "DSV41 accepted nodes are not a tree path");
    detail::end_pos(pos0, n_acc);
    auto* ring = raw_cache.ring_f16;
    detail::require(ring && raw_cache.vram_bytes == size_t(kSwa) * kHeadDim * sizeof(sycl::half),
                    "DSV41 uninitialized window");
    detail::check_buffers({{ring, size_t(kSwa) * kHeadDim}}, {{scratch_win_f16, size_t(tree.M) * kHeadDim}});
    const size_t n = size_t(n_acc) * kHeadDim;
    q.parallel_for(tree_detail::flat_range(n),
                   tree_detail::Dsv41TreeCommitKernel{scratch_win_f16, ring, tree_pack_path(accepted_nodes, n_acc),
                                                      pos0, n});
}

} // namespace b70::dsv41_attn
#endif // B70_SHARED_HOST_ONLY
