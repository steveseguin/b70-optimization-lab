#pragma once
// Muse Glimmer 1.5 verification. Logical time advances one step per ancestor,
// while the target writes one physical KV row per node in DFS order.
#ifndef B70_XE_LPG
#include "muse_glimmer_dflash_host.hpp"
#ifndef B70_SHARED_HOST_ONLY
#include "device.hpp"
#include "kernel_plan_config.hpp"
#include "xe2_gqa_splitk.hpp"
#endif
#include <algorithm>
#include <bit>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace b70::muse {

// auto | 1 | 0, on by default. env_flag() reads "auto" as 0. An unknown value keeps the default and is reported.
inline bool parse_auto_switch(const char* value, bool* unknown = nullptr) {
    if (unknown) *unknown = false;
    std::string v = value ? value : "";
    for (char& ch : v) ch = char(std::tolower(static_cast<unsigned char>(ch)));
    if (v == "0" || v == "off" || v == "false") return false;
    if (unknown) *unknown = !(v.empty() || v == "auto" || v == "1" || v == "on" || v == "true");
    return true;
}
inline bool env_auto_switch(const char* name) {
    const char* value = std::getenv(name);
    bool unknown = false;
    const bool on = parse_auto_switch(value, &unknown);
    if (unknown) std::fprintf(stderr, "[Muse] unknown %s=%s; using auto\n", name, value);
    return on;
}

// Muse-local dispatch policy predicates (extracted for direct regression testing).
inline bool fa2_128_policy_enabled(bool switch_on, bool lossless, bool q8_kv, bool verifying) noexcept {
    return switch_on && !lossless && !q8_kv && !verifying;
}
// B70_MUSE_FA2_128_Q8: the same for Q8_0 K/V.
inline bool fa2_128_q8_policy_enabled(bool switch_on, bool lossless, bool q8_kv, bool verifying) noexcept {
    return q8_kv && fa2_128_policy_enabled(switch_on, lossless, false, verifying);
}
// B70_MUSE_FA2_128_EXACT: prompt chunks with FP16 K/V, in every mode where the kernel above does not run. The same bits only where
// launch_gqa_attn_impl<false> takes GqaFlashAttnExtXmxKernel<false, 128, 4>: from 32 rows on, and with B70_FA_XMX and B70_FA_XMX_EXT,
// which are part of switch_on.
inline bool fa2_128_exact_policy_enabled(bool switch_on, bool q8_kv, bool verifying, int M, int head_dim) noexcept {
    return switch_on && !q8_kv && !verifying && M >= 32 && head_dim == 128;
}
inline bool gqa16_decode_policy_enabled(bool switch_on, bool has_tree, bool fused, bool verifying,
                                        bool single_verify_chunk) noexcept {
    return switch_on && (has_tree || (fused && verifying && single_verify_chunk));
}

struct TreeDeviceMeta {
    uint64_t depth_nibbles;
    uint64_t anc_nibbles[16];

    // Keep every access to the by-value kernel arguments at a fixed offset.
    // Variable subscripts here make IGC copy the whole functor to scratch.
    static_assert(std::endian::native == std::endian::little);
    int node_depth(int m) const {
        return int((depth_nibbles >> (4 * m)) & 15u);
    }
    uint64_t ancestors(int m) const {
        const uint64_t a0 = (m & 1) ? anc_nibbles[1] : anc_nibbles[0];
        const uint64_t a1 = (m & 1) ? anc_nibbles[3] : anc_nibbles[2];
        const uint64_t a2 = (m & 1) ? anc_nibbles[5] : anc_nibbles[4];
        const uint64_t a3 = (m & 1) ? anc_nibbles[7] : anc_nibbles[6];
        const uint64_t a4 = (m & 1) ? anc_nibbles[9] : anc_nibbles[8];
        const uint64_t a5 = (m & 1) ? anc_nibbles[11] : anc_nibbles[10];
        const uint64_t a6 = (m & 1) ? anc_nibbles[13] : anc_nibbles[12];
        const uint64_t a7 = (m & 1) ? anc_nibbles[15] : anc_nibbles[14];
        const uint64_t b0 = (m & 2) ? a1 : a0;
        const uint64_t b1 = (m & 2) ? a3 : a2;
        const uint64_t b2 = (m & 2) ? a5 : a4;
        const uint64_t b3 = (m & 2) ? a7 : a6;
        const uint64_t c0 = (m & 4) ? b1 : b0;
        const uint64_t c1 = (m & 4) ? b3 : b2;
        return (m & 8) ? c1 : c0;
    }
    static size_t physical(uint64_t ancestors, int kv_pos, int t) {
        return t < kv_pos ? size_t(t) : size_t(kv_pos + int((ancestors >> (4 * (t - kv_pos))) & 15u));
    }
};
// The depths alone of up to 32 rows, four bits each, with the fixed offsets of TreeDeviceMeta.
struct TreeWideDepth {
    uint64_t depth_lo, depth_hi;
    int node_depth(int m) const { return int((((m & 16) ? depth_hi : depth_lo) >> (4 * (m & 15))) & 15u); }
};
// A tree of more than 16 rows. Its rows do not fit the four-bit ancestors of TreeDeviceMeta, so only the XMX attention, which
// takes them as bits, can run it.
struct TreeWideMeta {
    TreeWideDepth depth;
    uint32_t see[df2::kVerifyTreeMaxRows];   // bit r: row r is an ancestor of this row, or the row itself
    int n;
};
// Rows that the depths of a kernel argument cover.
template <class Depth> inline constexpr int kDepthRows = df2::max_rows;
template <> inline constexpr int kDepthRows<TreeWideDepth> = df2::kVerifyTreeMaxRows;

// The rows of a path, eight bits each: 16 of them, from a tree of up to 32 rows.
struct TreePathRows {
    uint64_t lo, hi;
    int at(int j) const { return int((((j & 8) ? hi : lo) >> (8 * (j & 7))) & 255u); }
};
static_assert(sizeof(TreeDeviceMeta) == 136 && sizeof(TreeWideDepth) == 16 && sizeof(TreePathRows) == 16 && df2::max_rows == 16);

inline TreeDeviceMeta tree_device_meta(const df2::DdTreePlan& plan) {
    TreeDeviceMeta meta{};
    if (plan.n > df2::max_rows) throw std::logic_error("Muse DDTree: too many rows for TreeDeviceMeta");
    const int n = std::max<int>(plan.n, 0);
    for (int m = 0; m < n; ++m) {
        const int depth = plan.depth[m];
        if (depth < 0 || depth >= df2::max_rows)
            throw std::logic_error("Muse DDTree: node depth out of range");
        meta.depth_nibbles |= uint64_t(depth & 15u) << (4 * m);
        uint64_t anc = 0;
        for (int d = 0; d <= depth; ++d) {
            if (plan.anc_row[m][d] >= df2::max_rows)
                throw std::logic_error("Muse DDTree: ancestor row out of range");
            anc |= uint64_t(plan.anc_row[m][d]) << (4 * d);
        }
        meta.anc_nibbles[m] = anc;
    }
    return meta;
}

// A finalized plan: finalize_tree_plan keeps the depths below max_rows.
inline TreeWideMeta tree_wide_meta(const df2::DdTreePlan& plan) {
    if (plan.n < 1 || plan.n > df2::kVerifyTreeMaxRows) throw std::logic_error("Muse DDTree: invalid wide tree size");
    TreeWideMeta meta{};
    meta.n = plan.n;
    for (int m = 0; m < plan.n; ++m) {
        const int depth = plan.depth[m];
        if (depth < 0 || depth >= df2::max_rows || std::popcount(plan.anc_mask[m]) != depth + 1)
            throw std::logic_error("Muse DDTree: node depth out of range");
        (m < 16 ? meta.depth.depth_lo : meta.depth.depth_hi) |= uint64_t(depth) << (4 * (m & 15));
        meta.see[m] = plan.anc_mask[m];
    }
    return meta;
}

inline TreePathRows tree_path_rows(const int* rows, int count) {
    if (!rows || count < 1 || count > df2::max_rows || rows[0] != 0) throw std::invalid_argument("Muse: invalid tree path");
    TreePathRows path{};
    for (int j = 1; j < count; ++j) {
        if (rows[j] <= rows[j - 1] || rows[j] >= df2::kVerifyTreeMaxRows) throw std::invalid_argument("Muse: invalid tree row");
        (j < 8 ? path.lo : path.hi) |= uint64_t(rows[j]) << (8 * (j & 7));
    }
    return path;
}

#ifndef B70_SHARED_HOST_ONLY
struct MuseLayerKvDesc {
    sycl::half *k_f16, *v_f16;
    int8_t* k_q8;
    sycl::half* k_sc;
    int8_t* v_q8;
    sycl::half* v_sc;
    int window;
};

// Keep the normalization and rotation order of muse_glimmer_fused.hpp QkPrepKernel.
// One 16-lane subgroup per (row, head). Q heads come first, then KV heads.
// The KV-head subgroup also converts the matching V head.
// Meta: TreeDeviceMeta, or TreeWideDepth above 16 rows.
template <class Meta>
struct QkPrepTreeKernel {
    float* q;
    float* k;
    const float* v;
    const float* q_norm;
    const float* k_norm;
    sycl::half* keys;
    sycl::half* values;
    int M, h_local, kv_local, pos0, row0, cap;
    float eps, theta;
    bool rope;
    Meta meta;

    static constexpr int SG = 16, D = 128, PerLane = D / SG;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::sub_group_size<16>,
            sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int per_row = h_local + kv_local;
        // Uniform per subgroup, so the collectives below see whole subgroups.
        const int idx = static_cast<int>(it.get_group(0)) * (static_cast<int>(it.get_local_range(0)) / SG) +
                        static_cast<int>(sg.get_group_linear_id());
        if (idx >= M * per_row) return;
        const int m = idx / per_row, hh = idx % per_row;
        const bool is_q = hh < h_local;
        const int h = is_q ? hh : hh - h_local;
        float* hptr = is_q ? q + (static_cast<size_t>(m) * h_local + h) * D
                           : k + (static_cast<size_t>(m) * kv_local + h) * D;
        const float* weight = is_q ? q_norm : k_norm;
        // launch_head_rmsnorm: lane-strided sum of squares, then subgroup reduction.
        float val[PerLane];
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < PerLane; ++j) {
            const float t = hptr[lane + SG * j];
            val[j] = t;
            s += t * t;
        }
        s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
        const float inv = sycl::rsqrt(s / static_cast<float>(D) + eps);
#pragma unroll
        for (int j = 0; j < PerLane; ++j) {
            const float w = weight ? weight[lane + SG * j] : 1.0f;
            val[j] = val[j] * inv * w;
        }
        // launch_rope (non-NeoX, rope_dim == head_dim): pair (2i, 2i+1) sits in lanes (l, l^1).
        if (rope) {
            const int pos = pos0 + meta.node_depth(m);
#pragma unroll
            for (int j = 0; j < PerLane; ++j) {
                const int e = lane + SG * j;
                const int i = e >> 1;
                const float other = sycl::permute_group_by_xor(sg, val[j], 1);
                float freq = sycl::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(D));
                const float angle = static_cast<float>(pos) * freq;
                const float c = sycl::cos(angle);
                const float sn = sycl::sin(angle);
                const bool even = (e & 1) == 0;
                const float x0 = even ? val[j] : other;
                const float x1 = even ? other : val[j];
                val[j] = even ? (x0 * c - x1 * sn) : (x0 * sn + x1 * c);
            }
        }
#pragma unroll
        for (int j = 0; j < PerLane; ++j) hptr[lane + SG * j] = val[j];
        if (is_q) return;
        // launch_kv_write_f16, then the ring mirror copies the same 16-bit values.
        const int kv_dim = kv_local * D;
        const int r = row0 + m;
        const size_t dst = static_cast<size_t>(r) * kv_dim + static_cast<size_t>(h) * D;
        const size_t twin = cap ? static_cast<size_t>(r < cap ? r + cap : r - cap) * kv_dim + static_cast<size_t>(h) * D
                                : 0;
        const float* vptr = v + (static_cast<size_t>(m) * kv_local + h) * D;
#pragma unroll
        for (int j = 0; j < PerLane; ++j) {
            const int e = lane + SG * j;
            const sycl::half kh = static_cast<sycl::half>(val[j]);
            const sycl::half vh = static_cast<sycl::half>(vptr[e]);
            keys[dst + e] = kh;
            values[dst + e] = vh;
            if (cap) {
                keys[twin + e] = kh;
                values[twin + e] = vh;
            }
        }
    }
};

// rope: SWA layer (RoPE at logical positions pos0 + depth). row0: first
// physical KV row. cap: ring capacity for the twin copy, 0 for none.
template <class Meta>
inline sycl::event launch_qk_prep_tree(sycl::queue& q, float* qb, float* kb, const float* vb, const float* q_norm,
                                       const float* k_norm, sycl::half* keys, sycl::half* values, int M, int h_local,
                                       int kv_local, int head_dim, float eps, bool rope, int pos0, float theta, int row0,
                                       int cap, Meta meta) {
    using Kernel = QkPrepTreeKernel<Meta>;
    if (!q.is_in_order()) throw std::invalid_argument("Muse qk_prep_tree needs an in-order queue");
    if (head_dim != Kernel::D || M < 1 || M > kDepthRows<Meta> || h_local < 1 || kv_local < 1 || row0 < 0 || pos0 < 0 ||
        (cap && (row0 + M > 2 * cap || M > cap)))
        throw std::invalid_argument("Muse qk_prep_tree: unsupported shape");
    constexpr int WG = 8 * Kernel::SG;
    const size_t items = static_cast<size_t>(M) * (h_local + kv_local) * Kernel::SG;
    const size_t glob = (items + WG - 1) / WG * WG;
    return q.parallel_for(sycl::nd_range<1>(glob, WG),
                          Kernel{qb, kb, vb, q_norm, k_norm, keys, values, M, h_local, kv_local, pos0, row0,
                                 cap, eps, theta, rope, meta});
}

template <class Meta>
struct RopeTreeKernel {
    float* buf;
    int total, n_heads, head_dim, rope_dim, pos0;
    float theta;
    Meta meta;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::sub_group_size<16>,
            sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const int g = int(it.get_global_id(0));
        if (g >= total) return;
        const int i = g % (rope_dim / 2), head = g / (rope_dim / 2);
        const int pos = pos0 + meta.node_depth(head / n_heads);
        const float freq = sycl::pow(theta, -2.0f * float(i) / float(rope_dim));
        const float angle = float(pos) * freq;
        const float c = sycl::cos(angle), s = sycl::sin(angle);
        float* p = buf + size_t(head) * head_dim + 2 * i;
        const float x0 = p[0], x1 = p[1];
        p[0] = x0 * c - x1 * s;
        p[1] = x0 * s + x1 * c;
    }
};

template <class Meta>
inline void launch_rope_tree(sycl::queue& q, float* buf, int M, int n_heads, int head_dim, int rope_dim,
                             int pos0, float theta, Meta meta) {
    if (M < 1 || M > kDepthRows<Meta> || n_heads < 1 || rope_dim <= 0 || rope_dim > head_dim || (rope_dim & 1))
        throw std::invalid_argument("Muse: invalid tree RoPE geometry");
    const int total = M * n_heads * (rope_dim / 2);
    prof_emit(q.parallel_for(sycl::nd_range<1>((total + 255) / 256 * 256, 256),
                             RopeTreeKernel<Meta>{buf, total, n_heads, head_dim, rope_dim, pos0, theta, meta}));
}

struct MuseTreeAttention {
    const float* Q;
    const sycl::half *k_f16, *v_f16;
    const int8_t* k_q8;
    const sycl::half* k_sc;
    const int8_t* v_q8;
    const sycl::half* v_sc;
    int kv_pos, n_heads, n_kv_heads, gqa_ratio, swa_window;
    float scale;
    TreeDeviceMeta meta;
    int m_base = 0;

    int end(int m) const { return kv_pos + meta.node_depth(m) + 1; }
    int start(int m) const {
        const int len = end(m);
        return swa_window > 0 && len > swa_window ? len - swa_window : 0;
    }
};

// Same lane-local contiguous octets and online softmax as GqaSplitKPartKernel<...,128>.
// Padded partitions have zero mass, so the common merge skips them.
template<bool Q8_KV>
struct MuseGqaTreeSplitKPartKernel {
    static constexpr int NSG = detail::kGqaSplitkNsg;
    MuseTreeAttention a;
    float *part_o, *part_ms;
    int n_splits;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::sub_group_size<16>,
            sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const {
        using Vec = sycl::vec<std::conditional_t<Q8_KV, int8_t, sycl::half>, 8>;
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        const int wg = int(it.get_group(0));
        const int sp = wg % n_splits, tmp = wg / n_splits;
        const int groups = (a.n_heads + NSG - 1) / NSG;
        const int m_loc = tmp / groups, h = tmp % groups * NSG + int(sg.get_group_linear_id());
        if (h >= a.n_heads) return;
        const int m = a.m_base + m_loc;
        const int kvh = h / a.gqa_ratio;
        const size_t head = size_t(m_loc) * a.n_heads + h;
        const size_t idx = head * n_splits + sp;
        const int end = a.end(m), start = a.start(m), row_len = end - start;
        const int splits = detail::gqa_splitk_row_splits(row_len, a.n_heads, 128);
        const int block = splits ? (row_len + splits - 1) / splits : 0;
        const int k0 = start + sp * block;
        const int k1 = sp < splits ? std::min(end, k0 + block) : k0;
        float q_reg[8], acc[8]{};
#pragma unroll
        for (int e = 0; e < 8; ++e) q_reg[e] = a.Q[head * 128 + lane * 8 + e];
        constexpr float neg_inf = -std::numeric_limits<float>::infinity();
        float max_s = neg_inf, sum_e = 0.f;
        const uint64_t ancestors = a.meta.ancestors(m);
        for (int t = k0; t < k1; ++t) {
            const size_t kh = TreeDeviceMeta::physical(ancestors, a.kv_pos, t) * a.n_kv_heads + kvh;
            const size_t off = kh * 128 + lane * 8;
            float dot = 0.f;
            Vec v;
            float vs = 1.f;
            if constexpr (Q8_KV) {
                const size_t b = kh * 4 + (lane >> 2);
                const float ks = float(a.k_sc[b]);
                vs = float(a.v_sc[b]);
                const Vec k = *reinterpret_cast<const Vec*>(a.k_q8 + off);
                v = *reinterpret_cast<const Vec*>(a.v_q8 + off);
#pragma unroll
                for (int e = 0; e < 8; ++e) dot += q_reg[e] * (ks * float(k[e]));
            } else {
                const Vec k = *reinterpret_cast<const Vec*>(a.k_f16 + off);
                v = *reinterpret_cast<const Vec*>(a.v_f16 + off);
#pragma unroll
                for (int e = 0; e < 8; ++e) dot += q_reg[e] * float(k[e]);
            }
            const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * a.scale;
            const float new_max = std::max(score, max_s);
            const float alpha = sum_e > 0.f ? (max_s == new_max ? 1.f : sycl::exp(max_s - new_max)) : 0.f;
            const float beta = score == neg_inf ? 0.f : (score == new_max ? 1.f : sycl::exp(score - new_max));
            sum_e = sum_e * alpha + beta;
            max_s = new_max;
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float vv = Q8_KV ? vs * float(v[e]) : float(v[e]);
                acc[e] = beta > 0.f ? acc[e] * alpha + beta * vv : acc[e] * alpha;
            }
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) part_o[idx * 128 + lane * 8 + e] = acc[e];
        if (lane == 0) {
            part_ms[idx * 2] = k0 >= k1 ? -1e38f : max_s;
            part_ms[idx * 2 + 1] = sum_e;
        }
    }
};

// launch_gqa_attn_kernel<...,16,false> stripes dimensions by lane, and keys by subgroup.
template<bool Q8_KV>
struct MuseGqaTreeShortKernel {
    static constexpr int NSG = 16, SG = 16;
    MuseTreeAttention a;
    float* out;
    uint32_t short_mask;
    sycl::local_accessor<float, 1> smax, ssum, sout;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::sub_group_size<16>,
            sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const int head = int(it.get_group(0)), m = head / a.n_heads;
        if (!(short_mask & (1u << m))) return;
        const int kvh = head % a.n_heads / a.gqa_ratio;
        const auto sg = it.get_sub_group();
        const int sg_id = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
        float q_reg[8], acc[8]{};
#pragma unroll
        for (int j = 0; j < 8; ++j) q_reg[j] = a.Q[head * 128 + lane + j * SG];
        float max_s = -1e38f, sum_e = 0.f;
        const uint64_t ancestors = a.meta.ancestors(m);
        for (int t = a.start(m) + sg_id; t < a.end(m); t += NSG) {
            const size_t kh = TreeDeviceMeta::physical(ancestors, a.kv_pos, t) * a.n_kv_heads + kvh;
            float dot = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = lane + j * SG;
                const size_t off = kh * 128 + d;
                if constexpr (Q8_KV) dot += q_reg[j] * (float(a.k_sc[kh * 4 + (d >> 5)]) * float(a.k_q8[off]));
                else dot += q_reg[j] * float(a.k_f16[off]);
            }
            const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * a.scale;
            const float new_max = score > max_s ? score : max_s;
            const float alpha = sum_e > 0.f ? sycl::exp(max_s - new_max) : 0.f;
            const float beta = sycl::exp(score - new_max);
            sum_e = sum_e * alpha + beta;
            max_s = new_max;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = lane + j * SG;
                const size_t off = kh * 128 + d;
                float v;
                if constexpr (Q8_KV) v = float(a.v_sc[kh * 4 + (d >> 5)]) * float(a.v_q8[off]);
                else v = float(a.v_f16[off]);
                acc[j] = acc[j] * alpha + beta * v;
            }
        }
        if (!lane) {
            smax[sg_id] = max_s;
            ssum[sg_id] = sum_e;
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) sout[sg_id * 128 + lane + j * SG] = acc[j];
        it.barrier(sycl::access::fence_space::local_space);

        if (sg_id != 0) return;
        float g_max = -1e38f;
        for (int s = 0; s < NSG; ++s) if (ssum[s] > 0.f && smax[s] > g_max) g_max = smax[s];
        // Consume each weight immediately. The sum and all eight outputs
        // still accumulate in the original increasing subgroup order.
        float g_sum = 0.f, vals[8]{};
#pragma nounroll
        for (int s = 0; s < NSG; ++s) {
            const float weight = ssum[s] > 0.f ? sycl::exp(smax[s] - g_max) : 0.f;
            g_sum += ssum[s] * weight;
#pragma unroll
            for (int j = 0; j < 8; ++j) vals[j] += sout[s * 128 + lane + j * SG] * weight;
        }
        const float inv_sum = g_sum > 0.f ? 1.f / g_sum : 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) out[head * 128 + lane + j * SG] = vals[j] * inv_sum;
    }
};

// Rows of short_mask only: fewer than 128 keys, or split-K switched off.
template<bool Q8_KV>
inline void launch_muse_gqa_tree_short(sycl::queue& q, const MuseTreeAttention& a, float* out, int M, uint32_t short_mask) {
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smax(16, h), ssum(16, h), sout(16 * 128, h);
        h.parallel_for(sycl::nd_range<1>(size_t(M) * a.n_heads * 256, 256),
                       MuseGqaTreeShortKernel<Q8_KV>{a, out, short_mask, smax, ssum, sout});
    }));
}

template<bool Q8_KV>
inline void launch_muse_gqa_tree(
    sycl::queue& q, GqaSplitKWorkspace& splitk_ws, const float* Q, const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc, const int8_t* v_q8, const sycl::half* v_sc,
    float* out, int M, int kv_pos, int n_heads, int n_kv_heads, int head_dim, float scale,
    int swa_window, TreeDeviceMeta meta) {
    if (!q.is_in_order() || head_dim != 128 || M < 1 || M > df2::max_rows || n_kv_heads < 1 ||
        n_heads < 1 || n_heads % n_kv_heads || kv_pos < 0 || swa_window < 0)
        throw std::invalid_argument("Muse: invalid tree attention geometry");
    const MuseTreeAttention a{Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, kv_pos, n_heads, n_kv_heads,
                              n_heads / n_kv_heads, swa_window, scale, meta, 0};
    int splits = 0;
    uint32_t short_mask = 0;
    for (int m = 0; m < M; ++m) {
        const int s = detail::gqa_splitk_enabled()
                        ? detail::gqa_splitk_row_splits(a.end(m) - a.start(m), n_heads, 128) : 0;
        if (!s) short_mask |= 1u << m;
        splits = std::max(splits, s);
    }
    // The shared merge expects dense rows. On straddling trees its zero-mass
    // placeholders are replaced in order by the short kernel below.
    // Sub-batch rows whenever M * n_heads * splits * 130 exceeds the 8 MiB workspace
    // (e.g. 1x B70 n_heads=32, splits=32, M=16 splits into 15 + 1 with 0 B extra VRAM).
    if (splits) {
        const size_t per_row_floats = size_t(n_heads) * splits * 130;
        const int max_sub_m = int(detail::kGqaSplitkRowCapFloats / per_row_floats);
        if (max_sub_m < 1)
            throw std::invalid_argument("Muse: tree exceeds split-K scratch");
        constexpr int NSG = detail::kGqaSplitkNsg, WG = NSG * 16;
        const size_t row_items = size_t((n_heads + NSG - 1) / NSG) * WG;
        for (int m0 = 0; m0 < M; m0 += max_sub_m) {
            const int sub_m = std::min(max_sub_m, M - m0);
            const size_t parts = size_t(sub_m) * n_heads * splits;
            float* po = splitk_ws.ensure(q, parts * 130);
            float* ms = po + parts * 128;
            MuseTreeAttention sub = a;
            sub.Q = Q + size_t(m0) * n_heads * 128;
            sub.m_base = m0;
            float* sub_out = out + size_t(m0) * n_heads * 128;
            const size_t items = size_t(sub_m) * row_items;
            prof_emit(q.parallel_for(sycl::nd_range<1>(items * splits, WG),
                                     MuseGqaTreeSplitKPartKernel<Q8_KV>{sub, po, ms, splits}));
            prof_emit(q.parallel_for(sycl::nd_range<1>(items, WG),
                                     detail::GqaSplitKMergeKernel<128>{po, ms, sub_out, n_heads, splits}));
        }
    }
    if (short_mask) launch_muse_gqa_tree_short<Q8_KV>(q, a, out, M, short_mask);
}

// A lane owns eight consecutive dimensions at every row of this head.
// The first four lanes also own one Q8 scale block each. Path rows are
// strictly increasing with path.at(0) == 0, so path.at(j) >= j always and
// copying in ascending order is safe in-place with zero register pressure.
template<bool Q8_KV>
struct CompactMuseKvPathKernel {
    const MuseLayerKvDesc* descs;
    int kv_heads, pos, ring_pos, cap, count;
    TreePathRows path;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::sub_group_size<16>,
            sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const {
        using Vec = sycl::vec<std::conditional_t<Q8_KV, int8_t, sycl::half>, 8>;
        const int idx = int(it.get_group(0)), head = idx % kv_heads;
        const int lane = int(it.get_sub_group().get_local_linear_id());
        const auto& w = descs[idx / kv_heads];
        const int base = w.window > 0 ? ring_pos : pos;
        auto* k = Q8_KV ? reinterpret_cast<Vec*>(w.k_q8) : reinterpret_cast<Vec*>(w.k_f16);
        auto* v = Q8_KV ? reinterpret_cast<Vec*>(w.v_q8) : reinterpret_cast<Vec*>(w.v_f16);
        for (int j = 1; j < count; ++j) {
            const int r_off = path.at(j);
            const size_t src = size_t(base + r_off) * kv_heads + head;
            const Vec key = k[src * 16 + lane];
            const Vec val = v[src * 16 + lane];
            sycl::half ks = 0, vs = 0;
            if constexpr (Q8_KV) {
                if (lane < 4) {
                    ks = w.k_sc[src * 4 + lane];
                    vs = w.v_sc[src * 4 + lane];
                }
            }
            const int row = base + j;
            const size_t dst0 = size_t(row) * kv_heads + head;
            k[dst0 * 16 + lane] = key;
            v[dst0 * 16 + lane] = val;
            if constexpr (Q8_KV) {
                if (lane < 4) {
                    w.k_sc[dst0 * 4 + lane] = ks;
                    w.v_sc[dst0 * 4 + lane] = vs;
                }
            }
            if (w.window > 0) {
                const int twin = row < cap ? row + cap : row - cap;
                const size_t dst1 = size_t(twin) * kv_heads + head;
                k[dst1 * 16 + lane] = key;
                v[dst1 * 16 + lane] = val;
                if constexpr (Q8_KV) {
                    if (lane < 4) {
                        w.k_sc[dst1 * 4 + lane] = ks;
                        w.v_sc[dst1 * 4 + lane] = vs;
                    }
                }
            }
        }
    }
};

template<bool Q8_KV>
inline void launch_compact_muse_kv_path(sycl::queue& q, const MuseLayerKvDesc* descs, int n_layers, int kv_heads,
                                        int pos, int ring_pos, int cap, const int* path_rows, int count) {
    const auto path = tree_path_rows(path_rows, count);
    if (cap && (cap < count || ring_pos < 0 || size_t(ring_pos) + size_t(path.at(count - 1)) >= 2 * size_t(cap)))
        throw std::invalid_argument("Muse: ring capacity smaller than compacted path");
    if (count == 1) return;
    prof_emit(q.parallel_for(sycl::nd_range<1>(n_layers * kv_heads * 16, 16),
                             CompactMuseKvPathKernel<Q8_KV>{descs, kv_heads, pos, ring_pos, cap, count, path}));
}

// The buffers of one layer: all four of Q8_0 and none of FP16, or the other way round.
inline bool kv_desc_ok(const MuseLayerKvDesc& d, bool q8) noexcept {
    const bool all_q8 = d.k_q8 && d.v_q8 && d.k_sc && d.v_sc, any_q8 = d.k_q8 || d.v_q8 || d.k_sc || d.v_sc;
    return q8 ? all_q8 && !d.k_f16 && !d.v_f16 : d.k_f16 && d.v_f16 && !any_q8;
}
// B70_MUSE_HYBRID_KV: every layer in its own format, one per work-group. The host has checked the list with kv_desc_ok().
struct CompactMuseKvPathHybridKernel {
    const MuseLayerKvDesc* descs;
    int kv_heads, pos, ring_pos, cap, count;
    TreePathRows path;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::sub_group_size<16>,
            sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const bool q8 = descs[size_t(it.get_group(0)) / size_t(kv_heads)].k_q8 != nullptr;
        if (q8) CompactMuseKvPathKernel<true>{descs, kv_heads, pos, ring_pos, cap, count, path}(it);
        else CompactMuseKvPathKernel<false>{descs, kv_heads, pos, ring_pos, cap, count, path}(it);
    }
};

inline void launch_compact_muse_kv_path_hybrid(sycl::queue& q, const MuseLayerKvDesc* descs, int n_layers, int kv_heads,
                                               int pos, int ring_pos, int cap, const int* path_rows, int count) {
    if (!q.is_in_order() || !descs || n_layers < 1 || kv_heads < 1 || pos < 0)
        throw std::invalid_argument("Muse: invalid arguments to hybrid KV compaction");
    const size_t n_lh = size_t(n_layers);
    if (size_t(kv_heads) > std::numeric_limits<size_t>::max() / 16u / n_lh ||
        size_t(kv_heads) > size_t(std::numeric_limits<int>::max()) / n_lh)
        throw std::overflow_error("Muse: hybrid KV compaction grid overflow");
    const auto path = tree_path_rows(path_rows, count);
    if (cap && (cap < count || ring_pos < 0 || size_t(ring_pos) + size_t(path.at(count - 1)) >= 2 * size_t(cap)))
        throw std::invalid_argument("Muse: ring capacity smaller than compacted path");
    if (count == 1) return;
    prof_emit(q.parallel_for(sycl::nd_range<1>(n_lh * size_t(kv_heads) * 16u, 16u),
                             CompactMuseKvPathHybridKernel{descs, kv_heads, pos, ring_pos, cap, count, path}));
}

#endif // B70_SHARED_HOST_ONLY
} // namespace b70::muse
#endif // B70_XE_LPG
