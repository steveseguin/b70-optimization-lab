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
// FP4 (Wave-31): comp and tree_comp are planes of FP4 slabs.
template<bool Fused, bool FP4 = false>
struct Dsv41TreeAttnKernel {
    const sycl::half* ring;
    const sycl::half* tree_rows;
    const float* q_rot;
    const float* sinks;
    detail::CompSrc<FP4> comp;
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

    void operator()(sycl::nd_item<1> it) const { run<false>(it, {}, 0); }

    // TreeComp (Wave-22D): compressed row id >= base_comp is the tree-staged row of the ancestor at step
    // id * ratio + ratio - 1 - pos0 (<= depth, since id < visible), read from tree_comp.
    template<bool TreeComp>
    void run(sycl::nd_item<1> it, detail::CompSrc<FP4> tree_comp, int base_comp) const {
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
        const auto value = [&](int j) -> detail::ValueRow<FP4> {
            if (j < ctx) return ring + size_t((first + j) & (kSwa - 1)) * kHeadDim;
            if (j < len) return tree_rows + size_t(path[j - ctx]) * kHeadDim;
            const int id = rows[j - len];
            if (id < 0) return nullptr;
            if constexpr (TreeComp) {
                if (id >= base_comp)
                    return detail::comp_row(tree_comp, size_t(path[id * ratio + ratio - 1 - pos0]));
            }
            return detail::comp_row(comp, size_t(id));
        };
        float mx = sink;
        for (int j = sg.get_group_linear_id(); j < count; j += 16) {
            const auto v = value(j);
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
            const auto v = value(j);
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

// Wave-22D: the same kernel reading tree-staged compressed rows (stage_compressed_tree_source) past base_comp.
template<bool Fused, bool FP4 = false>
struct Dsv41TreeCompAttnKernel : Dsv41TreeAttnKernel<Fused, FP4> {
    detail::CompSrc<FP4> tree_comp;
    int base_comp;
    void operator()(sycl::nd_item<1> it) const { this->template run<true>(it, tree_comp, base_comp); }
};

// Node u's compressed row id (meaningful when it completes one): ratio 1 -> pos0 + d, ratio 2 -> (pos0 + d) / 2.
// The RoPE position is id * ratio, as commit_compressed_source uses.
struct Dsv41TreeCompPoolKernel {
    const float* state_kv;
    const float* state_gate;
    const float* pending_kv;
    const float* pending_gate;
    float* comp;
    int32_t* pos_out;
    uint64_t parents;   // int8 parent per node
    uint32_t depths;
    int pos0, ratio;
    size_t n;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return tree_props(); }
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i >= n) return;
        const int u = int(i / kHeadDim), d = int(i % kHeadDim);
        const int depth = int((depths >> (4 * u)) & 15u);
        const int pos = pos0 + depth;
        if (!d) pos_out[u] = pos / ratio * ratio;
        if (ratio == 1) {
            comp[i] = state_kv[i];
        } else {
            const int parent = int(int8_t(uint8_t((parents >> (8 * u)) & 0xffu)));
            const bool first = depth == 0;
            const float a = first ? pending_kv[d] : state_kv[size_t(parent) * kHeadDim + d];
            const float ga = first ? pending_gate[d] : state_gate[size_t(parent) * kHeadDim + d];
            comp[i] = detail::pool_pair(a, state_kv[i], ga, state_gate[i]);
        }
    }
};

struct Dsv41TreeCompPackKernel {
    const float* comp;
    const float* ik;
    sycl::half* dst;
    size_t n;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return tree_props(); }
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i >= n) return;
        const size_t row = i / kCompRowHalfs, d = i % kCompRowHalfs;
        const float v = d < kHeadDim ? comp[row * kHeadDim + d] : ik[row * kIdxDim + (d - kHeadDim)];
        dst[i] = sycl::half(v);
    }
};

// Copy the accepted path's completed rows: row b of the commit range comes from node nodes[3b..3b+2] (the accepted
// node at step (first_row + b) * ratio + ratio - 1 - pos0, resolved on the host).
struct Dsv41TreeCompCommitKernel {
    const sycl::half* src;
    sycl::half* dst;
    uint32_t nodes;
    size_t n;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return tree_props(); }
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i >= n) return;
        const int row = int(i / kCompRowHalfs);
        const int node = int((nodes >> (3 * row)) & 7u);
        dst[i] = src[size_t(node) * kCompRowHalfs + i % kCompRowHalfs];
    }
};

// The same between FP4 slabs: words 0..88 of each row (detail::fp4_word).
struct Dsv41TreeCompCommitFp4Kernel {
    const uint8_t* src;
    uint8_t* dst;
    dsv41_kv_fp4::Fp4SlabLayout src_layout, dst_layout;
    uint32_t nodes;
    size_t first, n;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return tree_props(); }
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i >= n) return;
        const size_t row = i / detail::kFp4RowWords, w = i % detail::kFp4RowWords;
        const size_t node = (nodes >> (3 * row)) & 7u;
        *detail::fp4_word(dst, dst_layout, first + row, w) = *detail::fp4_word(src, src_layout, node, w);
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

// Fill M device positions (pos0 + depth[m]) without a host pointer wait on the caller.
struct Dsv41TreeSetPosKernel {
    int32_t* dst;
    uint32_t depths;
    int pos0;
    size_t n;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return tree_props(); }
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i < n) dst[i] = pos0 + int((depths >> (4 * int(i))) & 15u);
    }
};

} // namespace tree_detail

inline void set_tree_positions(sycl::queue& q, int32_t* pos_dev, int pos0, const Dsv41TreeMask& tree) {
    detail::ordered(q);
    detail::require(tree_mask_valid(tree), "DSV41 invalid tree mask");
    detail::end_pos(pos0, tree_max_depth(tree) + 1);
    detail::check_buffers({{pos_dev, size_t(tree.M)}}, {});
    const size_t n = size_t(tree.M);
    q.parallel_for(tree_detail::flat_range(n),
                   tree_detail::Dsv41TreeSetPosKernel{pos_dev, tree_pack_depths(tree), pos0, n});
}

// Tree verify. raw_cache.ring_f16 is read only. scratch_win_f16 receives tree.M FP16 rows
// (row m = sycl::half(kv_rot_dev[m])) and must be kept until commit_window_tree_path.
// q_rot_dev / attn_derope_out_dev: tree.M x kHeads x kHeadDim; kv_rot_dev: tree.M x kHeadDim;
// topk_sorted_dev: tree.M x k_sel (ratio > 0). Node m sits at pos0 + depth[m]. The inverse RoPE is
// fused into the attention kernel when M <= fuse_derope_max_m (0 = never, 8 = always).
inline void attend_window_tree(
    sycl::queue& q, const RawWindowCache& raw_cache, const float* q_rot_dev, const float* kv_rot_dev,
    const float* attn_sinks_dev, const CompRows& comp_rows, const int32_t* topk_sorted_dev, int k_sel,
    int pos0, const Dsv41TreeMask& tree, int ratio, sycl::half* scratch_win_f16, float* attn_derope_out_dev,
    int fuse_derope_max_m = kTreeFuseDeropeMaxM, const CompRows& tree_comp_rows = {}) {
    detail::ordered(q);
    detail::require(tree_mask_valid(tree), "DSV41 invalid tree mask");
    const int M = tree.M;
    const int end = detail::end_pos(pos0, tree_max_depth(tree) + 1);
    detail::require(ratio >= 0 && ratio <= 2 && k_sel >= 0 && k_sel <= kTopK, "DSV41 invalid attention arguments");
    const int selected = ratio ? k_sel : 0;
    // tree_comp_rows (Wave-22D, M rows from stage_compressed_tree_source): rows >= pos0 / ratio come from
    // the node's own ancestor path; comp_rows then only needs the committed history rows. Both FP16, or both FP4.
    const bool fp4 = comp_rows.is_fp4() || tree_comp_rows.is_fp4();
    detail::require(!fp4 || (comp_rows.is_fp4() && !tree_comp_rows.f16), "DSV41 tree MLA mixes FP4 and FP16 compressed rows");
    const bool tree_comp = selected && tree_comp_rows;
    const int base_comp = selected ? pos0 / ratio : 0;
    const int n_comp = selected ? (tree_comp ? base_comp : end / ratio) : 0;
    const size_t n = size_t(M) * kHeads * kHeadDim;
    const sycl::half* ring = raw_cache.ring_f16;
    detail::require(ring && raw_cache.vram_bytes == size_t(kSwa) * kHeadDim * sizeof(sycl::half),
                    "DSV41 uninitialized window");
    detail::check_buffers({{scratch_win_f16, size_t(M) * kHeadDim}, {attn_derope_out_dev, n}},
                          {{ring, size_t(kSwa) * kHeadDim}, {q_rot_dev, n}, {kv_rot_dev, size_t(M) * kHeadDim},
                           {attn_sinks_dev, kHeads}, detail::comp_span(comp_rows, size_t(n_comp)),
                           {topk_sorted_dev, size_t(M) * selected},
                           detail::comp_span(tree_comp_rows, tree_comp ? size_t(M) : 0)});
    const size_t staged = size_t(M) * kHeadDim;
    q.parallel_for(tree_detail::flat_range(staged), tree_detail::Dsv41TreeStageKernel{kv_rot_dev, scratch_win_f16, staged});
    const float scale = 1.0f / std::sqrt(float(kHeadDim));
    const bool fused = M <= fuse_derope_max_m;
    const uint64_t masks = tree_pack_masks(tree);
    const uint32_t depths = tree_pack_depths(tree);
    const auto rope = detail::resolve_rope(ratio);
    auto submit = [&]<bool Fused, bool FP4>() {
        q.submit([&](sycl::handler& h) {
            detail::LocalFloats logits(kSwa + selected, h), partial(16, h);
            sycl::local_accessor<int32_t, 1> rows(std::max(1, selected), h), path(kMaxTreeM, h);
            const tree_detail::Dsv41TreeAttnKernel<Fused, FP4> k{
                ring, scratch_win_f16, q_rot_dev, attn_sinks_dev, detail::comp_src<FP4>(comp_rows), topk_sorted_dev,
                attn_derope_out_dev, masks, depths, pos0, ratio, selected, scale, rope, logits, partial, rows, path};
            const sycl::nd_range<1> range{size_t(M) * kHeads * 256, 256};
            if (tree_comp)
                h.parallel_for(range, tree_detail::Dsv41TreeCompAttnKernel<Fused, FP4>{
                    k, detail::comp_src<FP4>(tree_comp_rows), base_comp});
            else
                h.parallel_for(range, k);
        });
    };
    if (fp4) {
        if (fused) submit.template operator()<true, true>();
        else       submit.template operator()<false, true>();
    } else {
        if (fused) submit.template operator()<true, false>();
        else       submit.template operator()<false, false>();
    }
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

// ---- Wave-22D: exact tree compressed KV + Lightning top-k --------------------------------------------------------
// Pack int8 parents (8 bits per node) for the pool kernel.
inline uint64_t tree_pack_parents(const Dsv41TreeMask& t) {
    uint64_t p = 0;
    for (int m = 0; m < t.M; ++m) p |= uint64_t(uint8_t(t.parent_idx[m])) << (8 * m);
    return p;
}

// Stage one compressed row per tree node into tree_comp (M rows, in the format of the cache) without touching its rows or
// the pending pair. ratio 1: node u is row pos0 + depth[u] from state_kv[u]. ratio 2: node u completes row
// (pos0 + depth[u]) / 2 when pos0 + depth[u] is odd, pooling (depth 0 ? pending : its parent's state) with its own;
// rows of nodes that complete nothing are staged but never referenced. Same arithmetic as commit_compressed_source
// (pool, RMSNorm, idx-K projection, RMSNorm, RoPE at id * ratio, RTE to FP16), so every referenced row is 0-ULP
// against the linear rollout of its branch (FP4: has the codes that a commit would write) provided launch_idx_k is row-invariant. Scratch: M x (512, 128, 1).
// state_kv/state_gate rows stay live until commit_compressed_tree_path (its pending-pair source).
template<class LaunchIdxKFn>
inline void stage_compressed_tree_source(
    sycl::queue& q, const CompressedSourceCache& cache, const float* state_kv_dev, const float* state_gate_dev,
    const float* comp_norm_w, const float* idx_k_norm_w, int pos0, const Dsv41TreeMask& tree, float rms_eps,
    float* scratch_comp_dev, float* scratch_ik_dev, int32_t* scratch_pos_dev, LaunchIdxKFn&& launch_idx_k,
    const CompRowsOut& tree_comp) {
    detail::ordered(q);
    detail::require(tree_mask_valid(tree), "DSV41 invalid tree mask");
    const int ratio = cache.ratio, M = tree.M;
    detail::require((ratio == 1 || ratio == 2) && detail::valid_eps(rms_eps) &&
                    detail::ceil_div(detail::end_pos(pos0, tree_max_depth(tree) + 1), ratio) <= cache.max_rows &&
                    cache.is_fp4 == bool(tree_comp.fp4),
                    "DSV41 invalid tree compressed stage");
    const size_t n = size_t(M) * kHeadDim, pending = ratio == 2 ? kHeadDim : 0;
    detail::check_buffers({detail::comp_span(tree_comp, size_t(M)), {scratch_comp_dev, n},
                           {scratch_ik_dev, size_t(M) * kIdxDim}, {scratch_pos_dev, size_t(M)}},
                          {{state_kv_dev, n}, {state_gate_dev, ratio == 2 ? n : 0},
                           {cache.pending_kv, pending}, {cache.pending_gate, pending},
                           detail::comp_span(cache.view(), size_t(cache.max_rows)),
                           {comp_norm_w, kHeadDim}, {idx_k_norm_w, kIdxDim}});
    q.parallel_for(tree_detail::flat_range(n),
                   tree_detail::Dsv41TreeCompPoolKernel{state_kv_dev, state_gate_dev, cache.pending_kv,
                                                       cache.pending_gate, scratch_comp_dev, scratch_pos_dev,
                                                       tree_pack_parents(tree), tree_pack_depths(tree), pos0, ratio,
                                                       n});
    rms_norm_f32(q, scratch_comp_dev, comp_norm_w, scratch_comp_dev, M, kHeadDim, rms_eps);
    launch_idx_k(static_cast<const float*>(scratch_comp_dev), scratch_ik_dev, M);
    rms_norm_f32(q, scratch_ik_dev, idx_k_norm_w, scratch_ik_dev, M, kIdxDim, rms_eps);
    rope_last64_inplace_f32(q, scratch_comp_dev, 0, scratch_pos_dev, M, 1, kHeadDim, ratio, true);
    rope_last64_inplace_f32(q, scratch_ik_dev, 0, scratch_pos_dev, M, 1, kIdxDim, ratio, true);
    if (tree_comp.fp4) {
        quant_rows_fp4(q, scratch_comp_dev, scratch_ik_dev, tree_comp.fp4, tree_comp.rows, 0, M);
        return;
    }
    const size_t halfs = size_t(M) * kCompRowHalfs;
    q.parallel_for(tree_detail::flat_range(halfs),
                   tree_detail::Dsv41TreeCompPackKernel{scratch_comp_dev, scratch_ik_dev, tree_comp.f16, halfs});
}

// After acceptance of accepted_nodes[0..n_keep) (a root-anchored path): copy only that path's completed rows from
// tree_comp into the cache and, for ratio 2 with an odd end, set the pending pair from the last accepted
// node's state rows. Returns the committed row range (mirror it, e.g. source 20 on ranks 4 and 5).
inline CommitRange commit_compressed_tree_path(sycl::queue& q, CompressedSourceCache& cache,
                                               const CompRows& tree_comp, const float* state_kv_dev,
                                               const float* state_gate_dev, const Dsv41TreeMask& tree,
                                               const int* accepted_nodes, int n_keep, int pos0) {
    detail::ordered(q);
    detail::require(tree_path_valid(tree, accepted_nodes, n_keep), "DSV41 accepted nodes are not a tree path");
    const int ratio = cache.ratio;
    const auto range = detail::completed(pos0, n_keep, ratio);
    detail::require(detail::ceil_div(pos0 + n_keep, ratio) <= cache.max_rows && cache.is_fp4 == tree_comp.is_fp4(),
                    "DSV41 invalid tree commit range");
    const size_t pending = ratio == 2 ? kHeadDim : 0, n = size_t(tree.M) * kHeadDim;
    detail::check_buffers({detail::comp_span(cache.view(), size_t(cache.max_rows)),
                           {cache.pending_kv, pending}, {cache.pending_gate, pending}},
                          {detail::comp_span(tree_comp, size_t(tree.M)), {state_kv_dev, pending ? n : 0},
                           {state_gate_dev, pending ? n : 0}});
    uint32_t nodes = 0;
    for (int b = 0; b < range.num_rows; ++b) {
        const int step = (range.first_row + b) * ratio + ratio - 1 - pos0;
        detail::require(step >= 0 && step < n_keep, "DSV41 tree commit step");
        nodes |= uint32_t(accepted_nodes[step]) << (3 * b);
    }
    if (range.num_rows && cache.is_fp4) {
        const size_t words = size_t(range.num_rows) * detail::kFp4RowWords;
        q.parallel_for(tree_detail::flat_range(words),
                       tree_detail::Dsv41TreeCompCommitFp4Kernel{tree_comp.fp4, cache.fp4_slab, tree_comp.layout(),
                                                                 cache.fp4_layout, nodes, size_t(range.first_row), words});
    } else if (range.num_rows) {
        const size_t halfs = size_t(range.num_rows) * kCompRowHalfs;
        q.parallel_for(tree_detail::flat_range(halfs),
                       tree_detail::Dsv41TreeCompCommitKernel{
                           tree_comp.f16, cache.rows_f16 + size_t(range.first_row) * kCompRowHalfs, nodes, halfs});
    }
    if (ratio == 2 && (pos0 + n_keep) % 2) {
        const size_t last = size_t(accepted_nodes[n_keep - 1]) * kHeadDim;
        q.memcpy(cache.pending_kv, state_kv_dev + last, kHeadDim * sizeof(float));
        q.memcpy(cache.pending_gate, state_gate_dev + last, kHeadDim * sizeof(float));
    }
    return range;
}

// Lightning top-k for the tree's M queries (query m = node m at pos0 + depth[m]). Row id < pos0 / ratio is scored
// from comp_rows, id >= pos0 / ratio from the node's ancestor in tree_comp_rows (both FP16, or both FP4); visibility and the block bonus
// use vis_m = (pos0 + depth[m] + 1) / ratio. Scalar SG16 scorer and merge of select_lightning_topk (no XMX scorer),
// so each node's visible selection is identical to the last query of its branch's linear rollout. List extents
// (n_comp, kr, kb) follow the deepest node; entries at or past vis_m are masked as in the linear path.
inline void select_lightning_topk_tree(
    sycl::queue& q, const CompRows& comp_rows, const CompRows& tree_comp_rows, const float* iq_rot_dev,
    const float* iw_scaled_dev, int pos0, const Dsv41TreeMask& tree, int ratio, bool pick_cand_blocks,
    const int32_t* cand_blocks_in, int k_blk_in, int32_t* cand_blocks_out, int& k_blk_out,
    int32_t* topk_sorted_out, int& k_sel_out, float* scratch_scores_dev, size_t scratch_floats_cap,
    int32_t* scratch_idx_dev, size_t scratch_idx_cap, int top_k_rows = kTopK,
    int cand_block_size = kCandBlockSize, int cand_topk_blocks = kCandTopKBlocks) {
    detail::ordered(q);
    detail::require(tree_mask_valid(tree) && (ratio == 1 || ratio == 2), "DSV41 invalid tree Lightning arguments");
    const int M = tree.M;
    const int end = detail::end_pos(pos0, tree_max_depth(tree) + 1), bs = cand_block_size;
    const auto layout = detail::layout(top_k_rows, cand_topk_blocks);
    const size_t need = select_scratch_floats(M, end, ratio, top_k_rows, cand_topk_blocks);
    const int n_comp = end / ratio, base_comp = pos0 / ratio;
    detail::require(&k_blk_out != &k_sel_out && bs > 0 && bs <= detail::kTile,
                    "DSV41 invalid Lightning block size or output lengths");
    k_blk_out = k_sel_out = 0;
    if (!n_comp) return;
    const int blocks = detail::ceil_div(n_comp, bs);
    const int kb = pick_cand_blocks ? std::min(blocks, cand_topk_blocks) : 0;
    const int kr = std::min(n_comp, top_k_rows);
    const bool restricted = cand_blocks_in != nullptr;
    detail::require((restricted ? !pick_cand_blocks && k_blk_in > 0 && k_blk_in <= cand_topk_blocks
                                : k_blk_in == 0) &&
                    scratch_floats_cap >= need && scratch_idx_cap >= need,
                    "DSV41 invalid candidate list or insufficient selection scratch");
    detail::check_buffers({{scratch_scores_dev, need}, {scratch_idx_dev, need},
                           {cand_blocks_out, size_t(M) * kb}, {topk_sorted_out, size_t(M) * kr}},
                          {detail::comp_span(comp_rows, size_t(base_comp)),
                           detail::comp_span(tree_comp_rows, size_t(M)),
                           {iq_rot_dev, size_t(M) * kIdxHeads * kIdxDim},
                           {iw_scaled_dev, size_t(M) * kIdxHeads}, {cand_blocks_in, size_t(M) * k_blk_in}});
    k_blk_out = kb;
    k_sel_out = kr;
    const uint64_t masks = tree_pack_masks(tree);
    const uint32_t depths = tree_pack_depths(tree);
    const int tile = detail::kTile / bs * bs;
    const int total = restricted ? k_blk_in * bs : n_comp;
    const int stride = layout.stride();
    const bool fp4 = tree_comp_rows.is_fp4();
    detail::require(comp_rows.is_fp4() == fp4 || (!base_comp && !comp_rows),
                    "DSV41 tree top-k mixes FP4 and FP16 compressed rows");
    // M <= 8 < kQueries: one batch.
    if (restricted) {
        const int cap = detail::sort_size(k_blk_in);
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint32_t, 1> ids(cap, h);
            h.parallel_for(sycl::nd_range<1>{size_t(M) * 256, 256}, detail::Kernel{[=](sycl::nd_item<1> it) {
                const int t = it.get_group(0), lane = it.get_local_linear_id();
                const auto* src = cand_blocks_in + size_t(t) * k_blk_in;
                auto* dst = scratch_idx_dev + t * stride + layout.block_offset();
                detail::unique_blocks(src, dst, k_blk_in, blocks, ids, lane, 256,
                                      [&]() { it.barrier(sycl::access::fence_space::local_space); });
            }});
        });
    }
    for (int base = 0; base < total;) {
        const int count = std::min(total - base, tile);
        const bool last = base + count == total;
        const int tile_blocks = detail::ceil_div(count, bs);
        const auto score_rows = [&]<bool FP4>() {
        const auto comp_keys = detail::idx_src<FP4>(comp_rows), tree_keys = detail::idx_src<FP4>(tree_comp_rows);
        q.parallel_for(sycl::nd_range<1>{size_t(M) * count * 16, 16}, detail::Kernel{[=](sycl::nd_item<1> it) {
            const int m = it.get_group(0) / count, i = it.get_group(0) % count;
            const int lane = it.get_local_linear_id();
            const int off = m * stride;
            const int d = int((depths >> (4 * m)) & 15u);
            const uint32_t mask = uint32_t(masks >> (8 * m)) & 0xffu;
            const auto* list = restricted ? scratch_idx_dev + off + layout.block_offset() : nullptr;
            const int row = detail::candidate_row(list, base + i, bs, n_comp);
            float score = detail::neg_inf;
            if (row < (pos0 + d + 1) / ratio) {
                const auto k = row < base_comp
                    ? detail::idx_row(comp_keys, size_t(row))
                    : detail::idx_row(tree_keys, size_t(tree_nth_set_bit(mask, row * ratio + ratio - 1 - pos0)));
                const auto* iq = iq_rot_dev + size_t(m) * kIdxHeads * kIdxDim;
                score = 0;
#pragma unroll 1
                for (int h = 0; h < kIdxHeads; ++h) {
                    float dot = 0;
#pragma unroll
                    for (int e = 0; e < kIdxDim; e += 16)
                        dot += iq[h * kIdxDim + e + lane] * float(k[e + lane]);
                    dot = detail::sum16(it.get_sub_group(), dot);
                    score += sycl::fmax(dot, 0.0f) * iw_scaled_dev[size_t(m) * kIdxHeads + h];
                }
            }
            if (!lane) {
                scratch_scores_dev[off + i] = score;
                scratch_idx_dev[off + i] = row;
            }
        }});
        };
        if (fp4) score_rows.template operator()<true>();
        else score_rows.template operator()<false>();
        const int cap = detail::sort_size(std::max(count + kr, kb ? tile_blocks + kb : 0));
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint64_t, 1> keys(cap, h);
            const size_t groups = size_t(M) * (kb ? 2 : 1);
            h.parallel_for(sycl::nd_range<1>{groups * 256, 256}, detail::Kernel{[=](sycl::nd_item<1> it) {
                const int group = it.get_group(0), m = group % M;
                const bool pool = group >= M;
                const int d = int((depths >> (4 * m)) & 15u);
                const detail::Merge op{pool ? layout.block_offset() : detail::kTile,
                                       pool ? tile_blocks : count, pool ? kb : kr,
                                       pool ? blocks : n_comp, base, bs, (pos0 + d + 1) / ratio, pool, count};
                int32_t* dst = nullptr;
                if (last) dst = pool ? cand_blocks_out + size_t(m) * kb : topk_sorted_out + size_t(m) * kr;
                op.run(scratch_scores_dev + m * stride, scratch_idx_dev + m * stride, dst,
                       keys, it.get_local_linear_id(), 256,
                       [&](bool global = false) {
                           it.barrier(global ? sycl::access::fence_space::global_and_local
                                             : sycl::access::fence_space::local_space);
                       });
            }});
        });
        base += count;
    }
}

} // namespace b70::dsv41_attn
#endif // B70_SHARED_HOST_ONLY
