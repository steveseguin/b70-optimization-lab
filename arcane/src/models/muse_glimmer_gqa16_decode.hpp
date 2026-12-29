#pragma once
// Muse Glimmer 1.5 decode and verification attention for 16:1 (TP=4: 8:1) GQA, up to 16 rows, linear or DDTree.
//
// GqaSplitKPartKernel and MuseGqaTreeSplitKPartKernel give every (row, query head, split) one subgroup, and each of them
// reads K and V itself: 16 times per K/V head. Here one work-group owns (row, K/V head, split). Its 16 subgroups are the 16
// query heads. They stage eight keys of K and V in SLM together, one 256-byte row per subgroup, and all read them there.
// Two buffers, so one barrier per eight keys and 8 KiB of SLM (Q8_0: 4.25 KiB) per work-group.
//
// The arithmetic is that of the kernels it replaces, statement by statement: the same lane-to-dimension map, ascending
// keys, subgroup sum and online softmax. Partitions go to the same scratch layout and the same GqaSplitKMergeKernel<128>.
//   Schedule::Serial  split count and boundaries of gqa_splitk_row_splits, a function of the row's history alone: the same
//                     bits as the replaced kernels, for every M. Rows are cut into several launches only where the 8 MiB
//                     scratch requires it (16 rows of 32 heads at 32 splits).
//   Schedule::Wide    one split count for all rows, chosen to fill the card and to fit the scratch in one launch. The FP32
//                     sums run in another order, so not for Lossless.
#if !defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)
#include "muse_glimmer_fa2_128.hpp"
#include "muse_glimmer_int8_fast.hpp"
#include "muse_glimmer_kq_int8.hpp"
#include "muse_glimmer_tree.hpp"
#include "xe2_gqa_splitk.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>

namespace b70::muse {

enum class Schedule { Serial, Wide };

inline constexpr size_t kGqa16RowSplitFloats = 128 + 2;   // per query head and split: partial output, maximum and sum
inline constexpr int kGqa16Tile = 8;
inline constexpr int kGqa16MinKeys = 16;                  // per split, Wide
static_assert(detail::kGqaSplitkRowCapFloats == 2097152);

// The most splits with which `rows` rows fit the scratch in one launch. 16 rows of 32 heads: 31.
inline constexpr int gqa16_max_splits(int rows, int n_heads) noexcept {
    return int(std::min<size_t>(detail::kGqaSplitkMaxSplits,
                                detail::kGqaSplitkRowCapFloats / (size_t(rows) * size_t(n_heads) * kGqa16RowSplitFloats)));
}

// Splits for Schedule::Wide, 0 when the scratch is too small. Work-groups run in waves of 2048 threads. The cost is in key
// steps of one subgroup: every wave takes the keys of one split and a start, and the merge takes a step per split. A split
// beyond a full wave only adds scratch traffic. The two constants are estimates; the test times other counts (--sweep).
inline constexpr int gqa16_wide_splits(int rows, int n_heads, int longest) noexcept {
    constexpr int kThreads = 2048, kStart = 12;
    const int most = std::min(gqa16_max_splits(rows, n_heads), std::max(1, longest / kGqa16MinKeys));
    int best = 0, best_cost = std::numeric_limits<int>::max();
    for (int s = 1; s <= most; ++s) {
        const int waves = (rows * n_heads * s + kThreads - 1) / kThreads;
        const int cost = waves * ((longest + s - 1) / s + kStart) + s;
        if (cost < best_cost) {
            best = s;
            best_cost = cost;
        }
    }
    return best;
}

template <bool Q8_KV, bool TREE, int NSG>
struct MuseGqa16PartKernel {
    static_assert(NSG == 16 || NSG == 8);
    static constexpr int kRows = 2 * kGqa16Tile;           // of one SLM buffer: K of eight keys, then V
    using Vec = sycl::vec<std::conditional_t<Q8_KV, int8_t, sycl::half>, 8>;
    static constexpr size_t kOctets = 2 * kRows * 16;      // two buffers
    static constexpr size_t kScales = Q8_KV ? 2 * kRows * 4 : 1;

    MuseTreeAttention a;                                   // linear: a.meta is unused
    float *part_o, *part_ms;
    int n_splits, wide_splits;                             // wide_splits 0: Schedule::Serial
    sycl::local_accessor<Vec, 1> kv_slm;                   // [buffer][row][lane]
    sycl::local_accessor<sycl::half, 1> sc_slm;            // [buffer][row][4]

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::sub_group_size<16>,
            sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id()), sg_id = int(sg.get_group_linear_id());
        const int wg = int(it.get_group(0));
        const int sp = wg % n_splits, tmp = wg / n_splits;
        const int m_loc = tmp / a.n_kv_heads, kvh = tmp % a.n_kv_heads;
        const int m = a.m_base + m_loc;
        const size_t head = size_t(m_loc) * a.n_heads + kvh * NSG + sg_id;
        const size_t idx = head * n_splits + sp;

        const int64_t end = int64_t(a.kv_pos) + (TREE ? a.meta.node_depth(m) : m) + 1;
        const int64_t start = a.swa_window > 0 && end > a.swa_window ? end - a.swa_window : 0;
        const int64_t row_len = end - start;
        // Rows below 128 keys belong to the short kernel. Their partitions here have no mass.
        const int splits = row_len < 128 ? 0 : wide_splits ? wide_splits
                                             : detail::gqa_splitk_row_splits(int(row_len), a.n_heads, 128);
        const int64_t block = splits ? (row_len + splits - 1) / splits : 0;
        const int k0 = int(start + int64_t(sp) * block);
        const int k1 = sp < splits ? int(std::min<int64_t>(end, int64_t(k0) + block)) : k0;
        const uint64_t ancestors = TREE ? a.meta.ancestors(m) : 0;

        float q_reg[8], acc[8]{};
#pragma unroll
        for (int e = 0; e < 8; ++e) q_reg[e] = a.Q[head * 128 + lane * 8 + e];
        constexpr float neg_inf = -std::numeric_limits<float>::infinity();
        float max_s = neg_inf, sum_e = 0.f;

        // Keys t0 .. t0 + 7 below k1 go to one buffer. With 16 subgroups each work-item copies one octet.
        const auto stage = [&](int t0, int buf) {
#pragma unroll
            for (int row = sg_id; row < kRows; row += NSG) {
                const int t = t0 + (row & (kGqa16Tile - 1));
                if (t >= k1) continue;
                const bool is_v = row >= kGqa16Tile;
                const size_t kh = (TREE ? TreeDeviceMeta::physical(ancestors, a.kv_pos, t) : size_t(t)) * a.n_kv_heads + kvh;
                const int slot = buf * kRows + row;
                if constexpr (Q8_KV) {
                    const int8_t* src = is_v ? a.v_q8 : a.k_q8;
                    const sycl::half* scales = is_v ? a.v_sc : a.k_sc;
                    Vec tmp;
                    std::memcpy(&tmp, __builtin_assume_aligned(src + kh * 128 + lane * 8, alignof(Vec)), sizeof(Vec));
                    kv_slm[slot * 16 + lane] = tmp;
                    if (lane < 4) sc_slm[slot * 4 + lane] = scales[kh * 4 + lane];
                } else {
                    const sycl::half* src = is_v ? a.v_f16 : a.k_f16;
                    Vec tmp;
                    std::memcpy(&tmp, __builtin_assume_aligned(src + kh * 128 + lane * 8, alignof(Vec)), sizeof(Vec));
                    kv_slm[slot * 16 + lane] = tmp;
                }
            }
        };

        // Each pass stages the keys of the next one, then uses its own. The barrier behind a pass publishes the former and
        // ends every read of the buffer that the next pass overwrites. All subgroups share k0 and k1, so they meet in it.
        int buf = 1;
#pragma nounroll
        for (int t0 = k0 - kGqa16Tile; t0 < k1; t0 += kGqa16Tile, buf ^= 1) {
            const int next = t0 + kGqa16Tile;
            if (next < k1) stage(next, buf ^ 1);
            const int count = t0 < k0 ? 0 : std::min(kGqa16Tile, k1 - t0);
#pragma nounroll
            for (int i = 0; i < count; ++i) {
                const int k_slot = buf * kRows + i, v_slot = k_slot + kGqa16Tile;
                float dot = 0.f;
                const Vec k = kv_slm[k_slot * 16 + lane];
                const Vec v = kv_slm[v_slot * 16 + lane];
                float vs = 1.f;
                if constexpr (Q8_KV) {
                    const float ks = float(sc_slm[k_slot * 4 + (lane >> 2)]);
                    vs = float(sc_slm[v_slot * 4 + (lane >> 2)]);
#pragma unroll
                    for (int e = 0; e < 8; ++e) dot += q_reg[e] * (ks * float(k[e]));
                } else {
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
            if (next < k1) it.barrier(sycl::access::fence_space::local_space);
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) part_o[idx * 128 + lane * 8 + e] = acc[e];
        if (lane == 0) {
            part_ms[idx * 2] = k0 >= k1 ? -1e38f : max_s;
            part_ms[idx * 2 + 1] = sum_e;
        }
    }
};

template <bool Q8_KV, bool TREE, int NSG>
inline void submit_gqa16(sycl::queue& q, GqaSplitKWorkspace& splitk_ws, const MuseTreeAttention& a, float* out, int rows, int splits, int wide_splits) {
    const size_t heads = size_t(rows) * a.n_heads, parts = heads * splits;
    float* po = splitk_ws.ensure(q, parts * kGqa16RowSplitFloats);
    float* ms = po + parts * 128;
    using Part = MuseGqa16PartKernel<Q8_KV, TREE, NSG>;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<typename Part::Vec, 1> kv_slm(Part::kOctets, h);
        sycl::local_accessor<sycl::half, 1> sc_slm(Part::kScales, h);
        h.parallel_for(sycl::nd_range<1>(size_t(rows) * a.n_kv_heads * splits * NSG * 16, NSG * 16),
                       Part{a, po, ms, splits, wide_splits, kv_slm, sc_slm});
    }));
    constexpr int kMerge = detail::kGqaSplitkNsg;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(size_t(rows) * ((a.n_heads + kMerge - 1) / kMerge) * kMerge * 16, kMerge * 16),
        detail::GqaSplitKMergeKernel<128>{po, ms, out, a.n_heads, splits}));
}

// Takes the place of launch_muse_gqa_tree (meta set) and of launch_gqa_splitk_if_applicable (meta null, row m at kv_pos + m).
// False: nothing was submitted, take the old path. That is so for other shapes, for linear rows that do not all see 128 keys,
// and for trees in which none does. force_splits > 0 replaces the count of Schedule::Wide, for measurements.
template <bool Q8_KV>
[[nodiscard]] inline bool try_launch_muse_gqa16(
    sycl::queue& q, GqaSplitKWorkspace& splitk_ws, const float* Q, const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc, const int8_t* v_q8, const sycl::half* v_sc,
    float* out, int M, int kv_pos, int n_heads, int n_kv_heads, int head_dim, float scale,
    int swa_window, const TreeDeviceMeta* meta, Schedule schedule, int force_splits = 0) {
    if (!detail::gqa_splitk_enabled() || !q.is_in_order() || !Q || !out || head_dim != 128 || M < 1 || M > df2::max_rows ||
        kv_pos < 0 || kv_pos > std::numeric_limits<int>::max() - 64 || swa_window < 0 || n_kv_heads < 1 || n_heads < 1 ||
        n_heads > 1024 || n_kv_heads > n_heads || (n_heads % n_kv_heads) != 0 ||
        ((n_heads / n_kv_heads) != 16 && (n_heads / n_kv_heads) != 8))
        return false;
    const auto aligned = [](const void* p, uintptr_t n) { return p && reinterpret_cast<uintptr_t>(p) % n == 0; };
    if (Q8_KV ? !aligned(k_q8, 8) || !aligned(v_q8, 8) || !aligned(k_sc, 2) || !aligned(v_sc, 2)
              : !aligned(k_f16, 16) || !aligned(v_f16, 16))
        return false;

    MuseTreeAttention a{Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, kv_pos, n_heads, n_kv_heads, n_heads / n_kv_heads,
                        swa_window, scale, meta ? *meta : TreeDeviceMeta{}, 0};
    uint32_t short_mask = 0;
    int serial = 0, longest = 0;
    for (int m = 0; m < M; ++m) {
        const int end = kv_pos + (meta ? meta->node_depth(m) : m) + 1;
        const int len = swa_window > 0 ? std::min(end, swa_window) : end;
        const int s = detail::gqa_splitk_row_splits(len, n_heads, 128);
        if (!s) short_mask |= 1u << m;
        serial = std::max(serial, s);
        longest = std::max(longest, len);
    }
    if (!serial || (short_mask && !meta)) return false;

    int splits = serial, wide = 0;
    if (schedule == Schedule::Wide) {
        splits = wide = force_splits > 0 ? std::min(force_splits, gqa16_max_splits(M, n_heads))
                                         : gqa16_wide_splits(M, n_heads, longest);
    }
    if (splits < 1) return false;
    const int step = int(detail::kGqaSplitkRowCapFloats / (size_t(n_heads) * splits * kGqa16RowSplitFloats));
    if (step < 1) return false;
    for (int m0 = 0; m0 < M; m0 += step) {
        const int rows = std::min(step, M - m0);
        MuseTreeAttention sub = a;
        sub.Q = Q + size_t(m0) * n_heads * 128;
        sub.m_base = m0;
        float* const sub_out = out + size_t(m0) * n_heads * 128;
        const auto submit = [&]<bool TREE>() {
            if (a.gqa_ratio == 16) submit_gqa16<Q8_KV, TREE, 16>(q, splitk_ws, sub, sub_out, rows, splits, wide);
            else submit_gqa16<Q8_KV, TREE, 8>(q, splitk_ws, sub, sub_out, rows, splits, wide);
        };
        if (meta) submit.template operator()<true>();
        else submit.template operator()<false>();
    }
    if (short_mask) launch_muse_gqa_tree_short<Q8_KV>(q, a, out, M, short_mask);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// The same attention on the XMX units, for Balanced and Speed with FP16 K/V: 32 heads of 128 on two K/V heads.
//
// The kernel above reads K and V once per row. Here a thread owns up to eight rows of one head, as in muse_glimmer_fa2_128.hpp,
// and one part of the keys, as above. The keys of a call are cut into tiles of 16:
//   prefix  [lo, kv_pos)            the history. The physical row is the key: a ring keeps the window of a call in one piece.
//   tail    [kv_pos, kv_pos + M)    the rows of this call, one tile. A row sees its ancestors and itself: 16 bits per row.
//                                   WIDE, for 17 .. 32 rows: two tiles, and 32 bits per row.
// So no key goes through TreeDeviceMeta::physical(), and only tiles at an edge of the window need a mask. A thread takes a run
// of tiles. The partitions have the layout of the scratch above and go through the same GqaSplitKMergeKernel<128>.
//
// Lossy like FA2: Q and P are rounded to FP16, and the sums run in another order. Never for Lossless.
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr int kXmxRows = 8, kXmxKeys = 16, kXmxHeads = 32, kXmxKvHeads = 2;

// auto | 1 | 0 is B70_MUSE_GQA16_XMX. Prompt chunks of 16 rows and more belong to FA2.
// max_rows: of a verification step, more than 16 only for a wide tree.
inline bool gqa16_xmx_policy_enabled(bool switch_on, bool lossless, bool q8_kv, bool verifying, int M, int max_rows = df2::max_rows) noexcept {
    return switch_on && !lossless && !q8_kv && M >= 1 && (verifying ? M <= max_rows : M < kFa2MinRows);
}

struct GqaXmxArgs {
    const float* Q;              // [M, 32, 128]
    const sycl::half *K, *V;     // [position, 2, 128]
    float *out, *ms;             // splits > 1: partial outputs, and their maxima and sums. 1: the output, and null
    int M, kv_pos, splits;
    int lo, prefix;              // first key of the call, and tiles of the prefix
    int window;                  // key 0 of the window of a row at depth 0; negative before the window is full
    float scale;
    uint64_t depth;              // four bits per row
    uint64_t see0, see1, see2, see3;   // 16 bits per row: which rows of the tail it sees. No array, it would go to private memory
};

// 17 .. 32 rows. Flat POD (no inheritance, no array) so IGC scalarizes all 5 pointers as is_ptr:true with 0 spills and tb=False.
// A tree is at most 15 deep, so four bits per row still do; `depth` holds rows 0 .. 15, `depth_hi` rows 16 .. 31.
// Rows 0 .. 15 pack 16 bits/row into see0..see3 (identical to GqaXmxArgs); rows 16 .. 31 pack 32 bits/row into wsee0..wsee7.
struct GqaXmxWideArgs {
    const float* Q;              // [M, 32, 128]
    const sycl::half *K, *V;     // [position, 2, 128]
    float *out, *ms;             // splits > 1: partial outputs, and their maxima and sums. 1: the output, and null
    int M, kv_pos, splits;
    int lo, prefix;              // first key of the call, and tiles of the prefix
    int window;                  // key 0 of the window of a row at depth 0; negative before the window is full
    float scale;
    uint64_t depth;              // rows 0 .. 15, four bits per row
    uint64_t depth_hi;           // rows 16 .. 31, four bits per row
    uint32_t deep;               // added to the depth of rows 16 .. 31: 16 for a linear call, 0 for a tree
    uint32_t pad0;
    uint64_t see0, see1, see2, see3;
    uint64_t wsee0, wsee1, wsee2, wsee3, wsee4, wsee5, wsee6, wsee7;
};
template <bool WIDE> using GqaXmxArgsOf = std::conditional_t<WIDE, GqaXmxWideArgs, GqaXmxArgs>;
// Tiles of the tail.
template <bool WIDE> inline constexpr int gqa16_tail_tiles(int M) noexcept { return WIDE ? (M + kXmxKeys - 1) / kXmxKeys : 1; }

// Fills the geometry of a call. False if `meta` is not a tree in DFS order whose rows list their ancestors and themselves.
inline bool gqa16_xmx_geometry(GqaXmxArgs& a, int swa_window, const TreeDeviceMeta* meta) noexcept {
    uint16_t path[df2::max_rows]{}, see[df2::max_rows]{};
    int lo_min = a.kv_pos;
    a.depth = 0;
    a.window = swa_window > 0 ? a.kv_pos + 1 - swa_window : -df2::max_rows;
    for (int m = 0; m < a.M; ++m) {
        const int d = meta ? meta->node_depth(m) : m;
        if (d > m || (m && !d)) return false;
        const uint64_t anc = meta ? meta->ancestors(m) : 0xfedcba9876543210ull;
        const int lo = std::max(0, a.window + d);
        int last = -1;
        for (int j = 0; j <= d; ++j) {
            const int row = int((anc >> (4 * j)) & 15u);
            if (row <= last || row > m) return false;
            last = row;
            path[m] |= uint16_t(1u << row);
            if (a.kv_pos + j >= lo) see[m] |= uint16_t(1u << row);   // a window below 16 also cuts the tail
        }
        if (last != m) return false;
        if (m) {
            const int parent = int((anc >> (4 * (d - 1))) & 15u);
            if (!(path[m - 1] & uint16_t(1u << parent))) return false;
            if (path[m] != (path[parent] | uint16_t(1u << m))) return false;
        }
        a.depth |= uint64_t(d) << (4 * m);
        lo_min = std::min(lo_min, lo);
    }
    const auto four = [&](int m) { return uint64_t(see[m]) | uint64_t(see[m + 1]) << 16 | uint64_t(see[m + 2]) << 32 | uint64_t(see[m + 3]) << 48; };
    a.see0 = four(0), a.see1 = four(4), a.see2 = four(8), a.see3 = four(12);
    a.lo = lo_min;
    a.prefix = (a.kv_pos - lo_min + kXmxKeys - 1) / kXmxKeys;
    return true;
}

// The same for 17 .. 32 rows; meta null: linear.
inline bool gqa16_xmx_geometry(GqaXmxWideArgs& a, int swa_window, const TreeWideMeta* meta) noexcept {
    if (meta && meta->n != a.M) return false;
    int lo_min = a.kv_pos;
    a.depth = a.depth_hi = 0;
    a.deep = meta ? 0 : 16;
    a.pad0 = 0;
    a.see0 = a.see1 = a.see2 = a.see3 = 0;
    a.wsee0 = a.wsee1 = a.wsee2 = a.wsee3 = a.wsee4 = a.wsee5 = a.wsee6 = a.wsee7 = 0;
    a.window = swa_window > 0 ? a.kv_pos + 1 - swa_window : -df2::kVerifyTreeMaxRows;
    uint32_t path[df2::kVerifyTreeMaxRows]{}, see[df2::kVerifyTreeMaxRows]{};
    int depth[df2::kVerifyTreeMaxRows]{};
    for (int m = 0; m < a.M; ++m) {
        const uint32_t self = 1u << m;
        path[m] = meta ? meta->see[m] : self | (self - 1u);
        const int d = depth[m] = meta ? meta->depth.node_depth(m) : m;
        const uint32_t above = path[m] & (self - 1u);
        if (path[m] != (above | self) || std::popcount(path[m]) != d + 1) return false;
        if (m) {
            if (!above) return false;
            const int parent = 31 - std::countl_zero(above);
            if (!(path[m - 1] & (1u << parent)) || above != path[parent]) return false;
        }
        const int lo = std::max(0, a.window + d);
        for (int r = 0; r <= m; ++r)   // a window below 16 also cuts the tail
            if ((path[m] >> r & 1u) && a.kv_pos + depth[r] >= lo) see[m] |= 1u << r;
        (m < 16 ? a.depth : a.depth_hi) |= uint64_t(d & 15) << (4 * (m & 15));
        lo_min = std::min(lo_min, lo);
    }
    const auto pack16 = [&](int i) {
        uint64_t w = 0;
        for (int j = 0; j < 4; ++j) w |= uint64_t(see[i + j] & 0xffffu) << (16 * j);
        return w;
    };
    const auto pack32 = [&](int i) {
        return uint64_t(see[i]) | (uint64_t(see[i + 1]) << 32);
    };
    a.see0 = pack16(0), a.see1 = pack16(4), a.see2 = pack16(8), a.see3 = pack16(12);
    a.wsee0 = pack32(16), a.wsee1 = pack32(18), a.wsee2 = pack32(20), a.wsee3 = pack32(22);
    a.wsee4 = pack32(24), a.wsee5 = pack32(26), a.wsee6 = pack32(28), a.wsee7 = pack32(30);
    a.lo = lo_min;
    a.prefix = (a.kv_pos - lo_min + kXmxKeys - 1) / kXmxKeys;
    return true;
}

// H_WG heads of one K/V head by T_WG tiles of rows share a work-group, which puts them on one Xe core and its L1. A thread waits
// for DRAM most of the time, so the heads fetch the tile AHEAD of the current one into that L1 together, an eighth each.
// There is no barrier: a thread that comes early loads the rest itself. The graph runs <16, 1, 2, 1>, measured fastest on card 0
// without a spill or thread buffer; four loads in flight need one. test_muse_1x_w1f_gpu.cpp times the others.
// WIDE: two tiles of tail instead of one, everything else is the same.
template <int H_WG, int T_WG, int IN_FLIGHT, int AHEAD = 0, bool WIDE = false>
struct EsimdGqa16SplitK {
    static constexpr int BQ = kXmxRows, BK = kXmxKeys, HD = 128, DT = HD / 16;
    static_assert((H_WG == 8 || H_WG == 16) && (T_WG == 1 || T_WG == 2) && DT % IN_FLIGHT == 0);
    GqaXmxArgsOf<WIDE> a;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        using hf = sycl::half;
        constexpr float kNone = -1.0e38f;

        const int rt = int(it.get_global_id(0)), sp = int(it.get_group(1)), qh = int(it.get_global_id(2));
        const int m0 = rt * BQ, kvh = qh / (kXmxHeads / kXmxKvHeads);
        if (m0 >= a.M) return;

        const unsigned q_pitch = unsigned(kXmxHeads * HD * sizeof(float)) - 1u;
        const unsigned kv_pitch = unsigned(kXmxKvHeads * HD * sizeof(hf)) - 1u;
        const unsigned kv_rows = unsigned(a.kv_pos + a.M) - 1u;
        // Rows outside a surface read as zero.
        es::simd<hf, BQ * 16> q[DT];
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt)
            q[dt] = es::convert<hf>(es::simd<float, BQ * 16>(esx::lsc_load_2d<float, 16, BQ>(
                a.Q + size_t(qh) * HD, q_pitch, unsigned(a.M) - 1u, q_pitch, dt * 16, m0)));
        const auto* k_base = reinterpret_cast<const uint32_t*>(a.K + size_t(kvh) * HD);
        const hf* v_base = a.V + size_t(kvh) * HD;
        const int tiles = a.prefix + gqa16_tail_tiles<WIDE>(a.M), begin = sp * tiles / a.splits, end = (sp + 1) * tiles / a.splits;
        const auto first_key = [&](int i) SYCL_ESIMD_FUNCTION {
            if constexpr (WIDE) return i >= a.prefix ? a.kv_pos + (i - a.prefix) * BK : a.lo + i * BK;
            else return i == a.prefix ? a.kv_pos : a.lo + i * BK;
        };
        // Eight threads bring K and V of one tile to their L1 together, 1 KB each.
        const auto fetch = [&](int i) SYCL_ESIMD_FUNCTION {
            if (i >= end) return;
            const int k0 = first_key(i);
            const auto* base = (qh & 4) ? reinterpret_cast<const uint32_t*>(v_base) : k_base;
            esx::lsc_prefetch_2d<uint32_t, 16, 16, 1, esx::cache_hint::cached, esx::cache_hint::cached>(
                base, kv_pitch, kv_rows, kv_pitch, (qh & 3) * 16, k0);
        };
        #pragma unroll
        for (int i = 0; i < AHEAD; ++i) fetch(begin + i);

        es::simd<int32_t, BQ> lo;       // first key of each row
        es::simd<uint32_t, BQ> tail;    // rows of the call that it sees
        {
            const es::simd<uint32_t, BQ> nibble(0u, 4u);
            uint32_t nibbles;
            if constexpr (WIDE) nibbles = uint32_t(((rt & 2) ? a.depth_hi : a.depth) >> ((rt & 1) * 32));
            else nibbles = uint32_t(a.depth >> (rt * 32));
            es::simd<uint32_t, BQ> d = es::simd<uint32_t, BQ>(nibbles) >> nibble;
            d &= 15u;
            if constexpr (WIDE) d += (rt & 2) ? a.deep : 0u;
            lo = es::max<int32_t>(es::simd<int32_t, BQ>(es::simd<int32_t, BQ>(d) + a.window), es::simd<int32_t, BQ>(0));
            if constexpr (WIDE) {
                if ((rt & 2) == 0) {
                    es::simd<uint64_t, 2> w;
                    w[0] = (rt & 1) ? a.see2 : a.see0;
                    w[1] = (rt & 1) ? a.see3 : a.see1;
                    tail = w.template bit_cast_view<uint16_t>();
                } else {
                    es::simd<uint64_t, 4> w;
                    w[0] = (rt & 1) ? a.wsee4 : a.wsee0;
                    w[1] = (rt & 1) ? a.wsee5 : a.wsee1;
                    w[2] = (rt & 1) ? a.wsee6 : a.wsee2;
                    w[3] = (rt & 1) ? a.wsee7 : a.wsee3;
                    tail = w.template bit_cast_view<uint32_t>();
                }
            } else {
                es::simd<uint64_t, 2> w;
                w[0] = rt ? a.see2 : a.see0;
                w[1] = rt ? a.see3 : a.see1;
                tail = w.template bit_cast_view<uint16_t>();
            }
        }
        const int lo_last = es::hmax<int32_t>(lo);

        es::simd<float, BQ * 16> acc[DT];
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) acc[dt] = 0.0f;
        es::simd<float, BQ> top = kNone, sum = 0.0f;   // the maximum in units of ln 2
        const float scale = a.scale * kLog2e;

        #pragma unroll 1
        for (int i = begin; i < end; ++i) {
            if constexpr (AHEAD > 0) fetch(i + AHEAD);
            const bool is_tail = WIDE ? i >= a.prefix : i == a.prefix;
            const int k0 = first_key(i);
            es::simd<float, BQ * 16> s = 0.0f;
            #pragma unroll
            for (int d0 = 0; d0 < DT; d0 += IN_FLIGHT) {
                es::simd<hf, 256> b[IN_FLIGHT];
                #pragma unroll
                for (int j = 0; j < IN_FLIGHT; ++j) {
                    es::simd<uint32_t, 128> w = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                        k_base, kv_pitch, kv_rows, kv_pitch, (d0 + j) * 8, k0);
                    b[j] = w.template bit_cast_view<hf>();
                }
                #pragma unroll
                for (int j = 0; j < IN_FLIGHT; ++j) s = xmx::dpas<8, BQ, float>(s, b[j], q[d0 + j]);
            }

            s *= scale;
            const bool whole = !is_tail && k0 >= lo_last && k0 + BK <= a.kv_pos;
            es::simd<uint32_t, BQ> see;
            if (!whole) {   // one bit per key
                if (is_tail) {
                    if constexpr (WIDE) see = (tail >> uint32_t((i - a.prefix) * BK)) & 0xffffu;
                    else see = tail;
                } else {
                    es::simd<int32_t, BQ> skip = lo - k0;
                    skip = es::min<int32_t>(es::max<int32_t>(skip, es::simd<int32_t, BQ>(0)), es::simd<int32_t, BQ>(BK));
                    see = es::simd<uint32_t, BQ>(0xffffu) << es::simd<uint32_t, BQ>(skip);
                    see &= (1u << std::min(BK, a.kv_pos - k0)) - 1u;
                }
                #pragma unroll
                for (int r = 0; r < BQ; ++r)
                    s.template select<16, 1>(r * 16).merge(kNone, es::unpack_mask<16>(~uint32_t(see[r])));
            }
            // Online softmax. A row without a key in this tile keeps its maximum and sum, and P is zero there.
            es::simd<float, BQ> new_top, mass;
            #pragma unroll
            for (int r = 0; r < BQ; ++r) {
                const float t = std::max(float(top[r]), es::hmax<float>(es::simd<float, 16>(s.template select<16, 1>(r * 16))));
                s.template select<16, 1>(r * 16) -= t;
                new_top[r] = t;
            }
            s = es::exp2(s);
            if (!whole) {
                #pragma unroll
                for (int r = 0; r < BQ; ++r)
                    s.template select<16, 1>(r * 16).merge(0.0f, es::unpack_mask<16>(~uint32_t(see[r])));
            }
            #pragma unroll
            for (int r = 0; r < BQ; ++r)
                mass[r] = es::reduce<float>(es::simd<float, 16>(s.template select<16, 1>(r * 16)), std::plus<>{});
            const es::simd<hf, BQ * 16> p = es::convert<hf>(s);
            const es::simd<float, BQ> alpha = es::exp2(es::simd<float, BQ>(top - new_top));
            sum = sum * alpha + mass;
            top = new_top;
            if ((alpha != 1.0f).any()) {   // rare once the largest score is found
                #pragma unroll
                for (int r = 0; r < BQ; ++r) {
                    const float f = alpha[r];
                    #pragma unroll
                    for (int dt = 0; dt < DT; ++dt) acc[dt].template select<16, 1>(r * 16) *= f;
                }
            }

            #pragma unroll
            for (int d0 = 0; d0 < DT; d0 += IN_FLIGHT) {
                es::simd<hf, 256> b[IN_FLIGHT];
                #pragma unroll
                for (int j = 0; j < IN_FLIGHT; ++j)
                    b[j] = esx::lsc_load_2d<hf, 16, 16, 1, false, true>(v_base, kv_pitch, kv_rows, kv_pitch, (d0 + j) * 16, k0);
                bool bad_v = false;
                if (!whole) {
                    #pragma unroll
                    for (int j = 0; j < IN_FLIGHT; ++j) {
                        const es::simd<uint16_t, 256> bits = b[j].template bit_cast_view<uint16_t>();
                        bad_v = bad_v || ((bits & uint16_t(0x7C00u)) == uint16_t(0x7C00u)).any();
                    }
                }
                if (!bad_v) [[likely]] {
                    #pragma unroll
                    for (int j = 0; j < IN_FLIGHT; ++j) acc[d0 + j] = xmx::dpas<8, BQ, float>(acc[d0 + j], b[j], p);
                } else {
                    const size_t v_stride = (size_t(kv_pitch) + 1u) / sizeof(hf);
                    es::simd<hf, BQ * 16> ps = p;
                    for (int k = 0; k < 16; ++k) {
                        if (k0 + k <= int(kv_rows)) {
                            #pragma unroll
                            for (int j = 0; j < IN_FLIGHT; ++j) {
                                const size_t row_off = size_t(k0 + k) * v_stride + size_t((d0 + j) * 16);
                                const es::simd<float, 16> vf = es::convert<float>(es::block_load<hf, 16>(v_base + row_off));
                                #pragma unroll
                                for (int r = 0; r < BQ; ++r) {
                                    if ((uint32_t(see[r]) >> k) & 1u)
                                        acc[d0 + j].template select<16, 1>(r * 16) += float(hf(ps[r * 16])) * vf;
                                }
                            }
                        }
                        #pragma unroll
                        for (int r = 0; r < BQ; ++r)
                            ps.template select<15, 1>(r * 16) = ps.template select<15, 1>(r * 16 + 1);
                    }
                }
            }
        }

        if (a.splits == 1) {
            #pragma unroll
            for (int r = 0; r < BQ; ++r) {
                const float v = sum[r], f = (v != v) ? v : (v > 0.0f ? 1.0f / v : 0.0f);
                #pragma unroll
                for (int dt = 0; dt < DT; ++dt) acc[dt].template select<16, 1>(r * 16) *= f;
            }
        }
        // [row][head][split][128], and [row][head][split][2]. Rows from M on lie outside the surface: nothing is written.
        const unsigned o_pitch = unsigned(kXmxHeads * HD * sizeof(float)) * unsigned(a.splits) - 1u;
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt)
            esx::lsc_store_2d<float, 16, BQ>(a.out + size_t(qh * a.splits + sp) * HD, o_pitch, unsigned(a.M) - 1u, o_pitch, dt * 16, m0, acc[dt]);
        if (a.splits > 1) {
            es::simd<float, BQ * 2> v;
            v.template select<BQ, 2>(0) = top * kLn2;
            v.template select<BQ, 2>(1) = sum;
            const unsigned pitch = unsigned(kXmxHeads * 2 * sizeof(float)) * unsigned(a.splits) - 1u;
            esx::lsc_store_2d<float, 2, BQ>(a.ms, pitch, unsigned(a.M) - 1u, pitch, (qh * a.splits + sp) * 2, m0, v);
        }
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Wave 1H: GqaSplitKMergeKernel<128>, then AttnGateQuantKernel, in one launch with their bits. A thread owns one row and 256 columns,
// that is two heads: it merges their parts, multiplies by sigmoid(gate) and writes the int8 records that `wo` reads. The attention
// output itself is nowhere. Wave 2E: or the rounded rows of kq::launch_quant, for a `wo` of muse::kq or muse::q8p.
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr int kMergeHeads = 2, kMergeCols = kMergeHeads * 128;
static_assert(detail::kGqaSplitkMaxSplits <= 32);

// The parts of a call: [row][head][split][128], and a maximum and a sum for each at [row][head][split] * step.
struct SplitParts {
    const float *out, *top, *sum;
    int splits, step;
};
// Heads h0 and h0 + 1, counted over all rows, statement by statement as GqaSplitKMergeKernel<128>. zero: 0, but the compiler must
// not know it. It fuses a product into the sum behind it even under -ffp-contract=off; the SIMT kernel does not.
template <bool NAN_MASS = false>
ESIMD_INLINE sycl::ext::intel::esimd::simd<float, kMergeCols> merge_two_heads(const SplitParts& a, size_t h0, uint32_t zero) SYCL_ESIMD_FUNCTION {
    namespace es = sycl::ext::intel::esimd;
    namespace esx = sycl::ext::intel::experimental::esimd;
    constexpr auto al = es::properties{es::alignment<64>};
    constexpr float neg_inf = -std::numeric_limits<float>::infinity();
    es::simd<float, 32> w[kMergeHeads];
    uint32_t live[kMergeHeads];
    float inv[kMergeHeads];
    #pragma unroll
    for (int h = 0; h < kMergeHeads; ++h) {
        const es::simd<uint32_t, 32> lane(0u, 1u), at = lane * uint32_t(a.step * 4);
        const es::simd_mask<32> on = lane < uint32_t(a.splits);
        const size_t first = (h0 + size_t(h)) * size_t(a.splits) * size_t(a.step);
        const es::simd<float, 32> none = 0.0f;
        const es::simd<float, 32> top = es::gather<float, 32>(a.top + first, at, on, none);
        const es::simd<float, 32> sum = es::gather<float, 32>(a.sum + first, at, on, none);
        if constexpr (NAN_MASS) {
            if ((on & (sum != sum)).any()) {
                inv[h] = std::numeric_limits<float>::quiet_NaN();
                live[h] = 0u;
                continue;
            }
        }
        const es::simd_mask<32> mass = sum > 0.0f;
        es::simd<float, 32> t = top;
        t.merge(neg_inf, !mass | (top != top));   // std::max(g_max, x) keeps g_max for a NaN
        const float g_max = es::hmax<float>(t);
        w[h] = i8fast::exp_simt<32>(es::simd<float, 32>(top - g_max));
        w[h].merge(1.0f, top == g_max);
        es::simd<float, 32> part = sum * w[h];
        es::simd<uint32_t, 32> bits = part.template bit_cast_view<uint32_t>();
        bits ^= zero;
        part = bits.template bit_cast_view<float>();
        part.merge(0.0f, !mass);
        float g_sum = 0.0f;
        #pragma unroll 1
        for (int s = 0; s < a.splits; ++s) g_sum += float(part[s]);
        live[h] = es::pack_mask(mass);
        const float r = es::div_ieee(es::simd<float, 1>(1.0f), es::simd<float, 1>(g_sum))[0];
        inv[h] = g_sum != g_sum ? g_sum : g_sum > 0.0f ? r : 0.0f;
    }
    es::simd<float, kMergeCols> acc = 0.0f;
    const float* const parts = a.out + h0 * size_t(a.splits) * 128;
    #pragma unroll 1
    for (int s = 0; s < a.splits; ++s) {
        const float* const p = parts + size_t(s) * 128;
        const float* const p2 = p + size_t(a.splits) * 128;
        if (s + 2 < a.splits) {
            esx::lsc_prefetch<uint64_t, 64, esx::lsc_data_size::default_size, esx::cache_hint::cached, esx::cache_hint::cached>(reinterpret_cast<const uint64_t*>(p + 256));
            esx::lsc_prefetch<uint64_t, 64, esx::lsc_data_size::default_size, esx::cache_hint::cached, esx::cache_hint::cached>(reinterpret_cast<const uint64_t*>(p2 + 256));
        }
        const bool l0 = (live[0] >> s) & 1u, l1 = (live[1] >> s) & 1u;
        es::simd<float, kMergeCols> v;
        if (l0) v.template select<128, 1>(0) = es::block_load<float, 128>(p, al);
        if (l1) v.template select<128, 1>(128) = es::block_load<float, 128>(p2, al);
        const auto add = [&](int h) SYCL_ESIMD_FUNCTION {
            es::simd<float, 128> x = v.template select<128, 1>(h * 128);
            x *= float(w[h][s]);
            es::simd<uint32_t, 128> bits = x.template bit_cast_view<uint32_t>();
            bits ^= zero;
            acc.template select<128, 1>(h * 128) += bits.template bit_cast_view<float>();
        };
        if (l0) add(0);
        if (l1) add(1);
    }
    acc.template select<128, 1>(0) *= inv[0];
    acc.template select<128, 1>(128) *= inv[1];
    return acc;
}

template <class Sink>            // i8fast::RowRecords<MO>, kq::ToScratch or kq::ToScratch32
struct EsimdGqa16MergeGateQuantKernel : i8fast::Props {
    SplitParts parts;
    const float* gate;           // [M, 4096]
    Sink sink;
    int M;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<64>};
        const int b = int(it.get_global_id(0)), m = int(it.get_global_id(1));
        es::simd<float, kMergeCols> v = merge_two_heads(parts, size_t(m) * kXmxHeads + size_t(b) * kMergeHeads, uint32_t(M) >> 31);
        const float* const g = gate + size_t(m) * kXmxHeads * 128 + size_t(b) * kMergeCols;
        #pragma unroll
        for (int i = 0; i < kMergeCols; i += 64) {   // AttnGateQuantKernel::gated
            const es::simd<float, 64> gv = es::block_load<float, 64>(g + i, al);
            const es::simd<float, 64> den = 1.0f + i8fast::exp_simt<64>(es::simd<float, 64>(-gv));
            v.template select<64, 1>(i) *= es::div_ieee(es::simd<float, 64>(1.0f), den);
        }
        sink(v, m, b, M);
    }
};

// Where the gate and the records of `wo` are. rec null: the caller wants the attention output. kq_layout: rec takes the rounded
// rows of kq::launch_quant instead, or with kq_p32 those of kq::launch_quant_p32, and `mode` is not used.
struct GqaGateQuant {
    const float* gate = nullptr;
    void* rec = nullptr;
    size_t cap = 0;
    i8fast::Mode mode = i8fast::Mode::p32;
    bool kq_layout = false;
    bool kq_p32 = false;
};
inline bool gqa16_merge_gate_quant_ok(const float* part_o, const float* part_ms, int M, int splits, const GqaGateQuant& g) noexcept {
    constexpr int K = kXmxHeads * 128;
    if (g.kq_layout || M < i8fast::kMinRows || M > df2::kVerifyTreeMaxRows || !i8fast::full_tiles(M) || splits < 2 || splits > detail::kGqaSplitkMaxSplits ||
        !i8fast::quant_ok(g.gate, g.rec, g.cap, M, K, g.mode, false)) return false;
    const size_t parts = size_t(M) * kXmxHeads * size_t(splits);
    return i8fast::spans_ok({i8fast::Span{g.rec, i8fast::scratch_bytes(M, K, g.mode)}, i8fast::Span{part_o, parts * 128 * sizeof(float)},
                             i8fast::Span{part_ms, parts * 2 * sizeof(float)}}, 1);
}
template <class Sink>
inline void submit_merge_gate(sycl::queue& q, const float* part_o, const float* part_ms, int M, int splits, const float* gate, const Sink& sink) {
    prof_emit(q.parallel_for(sycl::nd_range<2>({size_t(kXmxHeads / kMergeHeads), size_t(M)}, {1, 1}),
                             EsimdGqa16MergeGateQuantKernel<Sink>{{}, {part_o, part_ms, part_ms + 1, splits, 2}, gate, sink, M}));
}
// False: nothing was submitted, take GqaSplitKMergeKernel<128> and try_attn_gate_quant.
[[nodiscard]] inline bool try_gqa16_merge_gate_quant(sycl::queue& q, const float* part_o, const float* part_ms, int M, int splits,
                                                     const GqaGateQuant& g) {
    if (!q.is_in_order() || !gqa16_merge_gate_quant_ok(part_o, part_ms, M, splits, g)) return false;
    auto* const rec = static_cast<uint8_t*>(g.rec);
    const int mtiles = i8fast::pad_rows(M) / 8;
    if (g.mode == i8fast::Mode::p32) submit_merge_gate(q, part_o, part_ms, M, splits, g.gate, i8fast::RowRecords<i8fast::Mode::p32>{rec, mtiles});
    else submit_merge_gate(q, part_o, part_ms, M, splits, g.gate, i8fast::RowRecords<i8fast::Mode::p256>{rec, mtiles});
    return true;
}

// The same for muse::kq and muse::q8p: the rounded rows of launch_mul_sigmoid_gate and kq::launch_quant. Only the scales of a ragged
// tile need clearing here, so any number of rows pays. p32: the rows of kq::launch_quant_p32.
inline bool gqa16_merge_gate_kq_quant_ok(const float* part_o, const float* part_ms, int M, int splits, const float* gate,
                                         const void* scratch, size_t cap, bool p32 = false) noexcept {
    constexpr int K = kXmxHeads * 128;
    if (M < 2 || M > df2::kVerifyTreeMaxRows || splits < 2 || splits > detail::kGqaSplitkMaxSplits ||
        !(p32 ? kq::p32_shape_ok(M, K) : kq::int8_shape_ok(M, K))) return false;
    const size_t need = p32 ? kq::p32_scratch_bytes(M, K) : kq::scratch_bytes(M, K);
    if (cap < need) return false;
    const size_t parts = size_t(M) * kXmxHeads * size_t(splits);
    return i8fast::spans_ok({i8fast::Span{scratch, need}, i8fast::Span{part_o, parts * 128 * sizeof(float)},
                             i8fast::Span{part_ms, parts * 2 * sizeof(float)}, i8fast::Span{gate, i8fast::row_floats(M, K)}}, 1);
}
// False: nothing was submitted, take GqaSplitKMergeKernel<128> and try_attn_gate_kq_quant.
[[nodiscard]] inline bool try_gqa16_merge_gate_kq_quant(sycl::queue& q, const float* part_o, const float* part_ms, int M, int splits,
                                                        const float* gate, void* scratch, size_t cap, bool p32 = false) {
    if (!q.is_in_order() || !gqa16_merge_gate_kq_quant_ok(part_o, part_ms, M, splits, gate, scratch, cap, p32)) return false;
    if (p32) submit_merge_gate(q, part_o, part_ms, M, splits, gate, kq::to_scratch_p32(scratch, M, kXmxHeads * 128));
    else submit_merge_gate(q, part_o, part_ms, M, splits, gate, kq::to_scratch(scratch, M, kXmxHeads * 128));
    return true;
}

// launch_mul_sigmoid_gate and kq::launch_quant in one launch, a thread per row and 256 K. x keeps its ungated values: only for a
// caller that reads the scratch alone afterwards.
template <class Sink>            // kq::ToScratch or kq::ToScratch32
struct AttnGateKqQuantKernel : i8fast::Props {
    const float *x, *gate;
    Sink out;
    int M;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int row = int(it.get_global_id(0)), b = int(it.get_global_id(1));
        const i8fast::AttnGateQuantKernel<i8fast::Mode::p256, true> in{{}, x, gate, nullptr, M, out.K, 0};
        sycl::ext::intel::esimd::simd<float, 256> v = in.gated(row, b);
        out(v, row, b, M);
    }
};
inline bool attn_gate_kq_quant_ok(const float* x, const float* gate, const void* scratch, size_t cap, int M, int K, bool p32 = false) noexcept {
    if (!(p32 ? kq::p32_shape_ok(M, K) : kq::int8_shape_ok(M, K))) return false;
    const size_t need = p32 ? kq::p32_scratch_bytes(M, K) : kq::scratch_bytes(M, K);
    if (cap < need) return false;
    const size_t rows = i8fast::row_floats(M, K);
    return i8fast::spans_ok({i8fast::Span{scratch, need}, i8fast::Span{x, rows}, i8fast::Span{gate, rows}}, 1);
}
[[nodiscard]] inline bool try_attn_gate_kq_quant(sycl::queue& q, const float* x, const float* gate, void* scratch, size_t cap, int M, int K,
                                                 bool p32 = false) {
    if (!q.is_in_order() || !attn_gate_kq_quant_ok(x, gate, scratch, cap, M, K, p32)) return false;
    const sycl::nd_range<2> range({size_t(M), size_t(K / 256)}, {1, 1});
    if (p32) prof_emit(q.parallel_for(range, AttnGateKqQuantKernel<kq::ToScratch32>{{}, x, gate, kq::to_scratch_p32(scratch, M, K), M}));
    else prof_emit(q.parallel_for(range, AttnGateKqQuantKernel<kq::ToScratch>{{}, x, gate, kq::to_scratch(scratch, M, K), M}));
    return true;
}

// True: the records in `gq` took the place of `out`, which was not written.
template <int H_WG, int T_WG, int IN_FLIGHT, int AHEAD = 0, bool WIDE = false>
inline bool submit_gqa16_xmx(sycl::queue& q, GqaXmxArgsOf<WIDE> a, float* out, GqaSplitKWorkspace& splitk_ws, const GqaGateQuant& gq = {}) {
    const size_t rows = size_t(a.M), parts = rows * kXmxHeads * size_t(a.splits), tiles = (rows + kXmxRows - 1) / kXmxRows;
    a.out = out;
    a.ms = nullptr;
    if (a.splits > 1) {
        a.out = splitk_ws.ensure(q, parts * kGqa16RowSplitFloats);
        a.ms = a.out + parts * 128;
    }
    const size_t t_wg = (tiles % size_t(T_WG) == 0) ? size_t(T_WG) : 1;
    prof_emit(q.parallel_for(sycl::nd_range<3>({tiles, size_t(a.splits), size_t(kXmxHeads)}, {t_wg, 1, size_t(H_WG)}),
                             EsimdGqa16SplitK<H_WG, T_WG, IN_FLIGHT, AHEAD, WIDE>{a}));
    if (a.splits > 1) {
        if (gq.rec && (gq.kq_layout ? try_gqa16_merge_gate_kq_quant(q, a.out, a.ms, a.M, a.splits, gq.gate, gq.rec, gq.cap, gq.kq_p32)
                                    : try_gqa16_merge_gate_quant(q, a.out, a.ms, a.M, a.splits, gq))) return true;
        constexpr int kMerge = detail::kGqaSplitkNsg;
        prof_emit(q.parallel_for(sycl::nd_range<1>(rows * kXmxHeads * 16, kMerge * 16),
                                 detail::GqaSplitKMergeKernel<128>{a.out, a.ms, out, kXmxHeads, a.splits}));
    }
    return false;
}

// Splits for `tiles` tiles of keys. More splits shorten the run of tiles of a thread and lengthen that of the merge, so the best
// count grows with the square root: floor(sqrt(2 tiles)) met the fastest of 1 .. 32 splits or came within 2% at 20, 65 and 129 tiles.
inline constexpr int gqa16_xmx_splits(int M, int tiles) noexcept {
    const int most = std::min(tiles, gqa16_max_splits(M, kXmxHeads));
    int s = 1;
    while (s < most && (s + 1) * (s + 1) <= 2 * tiles) ++s;
    return s;
}

// The shape of Muse on one card, or false. Rows below 128 keys and calls at kv_pos 0 are as good as any other. force_splits > 0
// replaces the count of gqa16_xmx_splits; one that does not fit the scratch or leaves a split without a tile is refused.
// WIDE: 17 .. 32 rows.
template <bool WIDE, class Meta>
[[nodiscard]] inline bool gqa16_xmx_prepare_as(GqaXmxArgsOf<WIDE>& a, const float* Q, const sycl::half* K, const sycl::half* V, const float* out,
                                            int M, int kv_pos, int n_heads, int n_kv_heads, int head_dim, float scale, int swa_window,
                                            const Meta* meta, int force_splits) noexcept {
    constexpr int kLeast = WIDE ? df2::max_rows + 1 : 1, kMost = WIDE ? df2::kVerifyTreeMaxRows : df2::max_rows;
    // 2D blocks: 64-byte bases, and at most 2^24 rows.
    const auto aligned = [](const void* p) { return p && (reinterpret_cast<uintptr_t>(p) & 63u) == 0; };
    if (!aligned(Q) || !aligned(K) || !aligned(V) || !aligned(out) || M < kLeast || M > kMost || kv_pos < 0 ||
        kv_pos > (1 << 24) - 64 || swa_window < 0 || n_heads != kXmxHeads || n_kv_heads != kXmxKvHeads || head_dim != 128 || force_splits < 0)
        return false;
    a = {};
    a.Q = Q, a.K = K, a.V = V;
    a.M = M, a.kv_pos = kv_pos, a.scale = scale;
    if (!gqa16_xmx_geometry(a, swa_window, meta)) return false;
    const int tiles = a.prefix + gqa16_tail_tiles<WIDE>(M);
    a.splits = force_splits ? force_splits : gqa16_xmx_splits(M, tiles);
    return a.splits <= gqa16_max_splits(M, kXmxHeads) && a.splits <= tiles;
}
[[nodiscard]] inline bool gqa16_xmx_prepare(GqaXmxArgs& a, const float* Q, const sycl::half* K, const sycl::half* V, const float* out,
                                            int M, int kv_pos, int n_heads, int n_kv_heads, int head_dim, float scale, int swa_window,
                                            const TreeDeviceMeta* meta, int force_splits = 0) noexcept {
    return gqa16_xmx_prepare_as<false>(a, Q, K, V, out, M, kv_pos, n_heads, n_kv_heads, head_dim, scale, swa_window, meta, force_splits);
}
[[nodiscard]] inline bool gqa16_xmx_prepare(GqaXmxWideArgs& a, const float* Q, const sycl::half* K, const sycl::half* V, const float* out,
                                            int M, int kv_pos, int n_heads, int n_kv_heads, int head_dim, float scale, int swa_window,
                                            const TreeWideMeta* meta, int force_splits = 0) noexcept {
    return gqa16_xmx_prepare_as<true>(a, Q, K, V, out, M, kv_pos, n_heads, n_kv_heads, head_dim, scale, swa_window, meta, force_splits);
}

// False: nothing was submitted, take try_launch_muse_gqa16 or what lies behind it. With gq the launch may write the records of
// out * sigmoid(gate) instead of `out`; *merged then becomes true.
template <bool WIDE, class Meta>
[[nodiscard]] inline bool try_launch_gqa16_xmx_as(sycl::queue& q, GqaSplitKWorkspace& splitk_ws, const float* Q, const sycl::half* K, const sycl::half* V, float* out,
                                                    int M, int kv_pos, int n_heads, int n_kv_heads, int head_dim, float scale,
                                                    int swa_window, const Meta* meta, const GqaGateQuant& gq, bool* merged) {
    GqaXmxArgsOf<WIDE> a;
    if (!detail::gqa_splitk_enabled() || !q.is_in_order() ||
        !gqa16_xmx_prepare(a, Q, K, V, out, M, kv_pos, n_heads, n_kv_heads, head_dim, scale, swa_window, meta))
        return false;
    float* scratch = nullptr;
    if (a.splits > 1) {
        const size_t parts = size_t(a.M) * kXmxHeads * size_t(a.splits);
        scratch = splitk_ws.ensure(q, parts * kGqa16RowSplitFloats);
        if (!scratch || (reinterpret_cast<uintptr_t>(scratch) & 63u) != 0) return false;
    }
    const bool records = submit_gqa16_xmx<16, 1, 2, 1, WIDE>(q, a, out, splitk_ws, merged ? gq : GqaGateQuant{});
    if (merged) *merged = records;
    return true;
}
[[nodiscard]] inline bool try_launch_muse_gqa16_xmx(sycl::queue& q, GqaSplitKWorkspace& splitk_ws, const float* Q, const sycl::half* K, const sycl::half* V, float* out,
                                                    int M, int kv_pos, int n_heads, int n_kv_heads, int head_dim, float scale,
                                                    int swa_window, const TreeDeviceMeta* meta, const GqaGateQuant& gq = {},
                                                    bool* merged = nullptr) {
    return try_launch_gqa16_xmx_as<false>(q, splitk_ws, Q, K, V, out, M, kv_pos, n_heads, n_kv_heads, head_dim, scale, swa_window, meta, gq, merged);
}
// 17 .. 32 rows. There is no other path for them: the caller must treat a refusal as an error. meta null: linear.
[[nodiscard]] inline bool try_launch_muse_gqa16_xmx_wide(sycl::queue& q, GqaSplitKWorkspace& splitk_ws, const float* Q, const sycl::half* K, const sycl::half* V, float* out,
                                                         int M, int kv_pos, int n_heads, int n_kv_heads, int head_dim, float scale,
                                                         int swa_window, const TreeWideMeta* meta, const GqaGateQuant& gq = {},
                                                         bool* merged = nullptr) {
    return try_launch_gqa16_xmx_as<true>(q, splitk_ws, Q, K, V, out, M, kv_pos, n_heads, n_kv_heads, head_dim, scale, swa_window, meta, gq, merged);
}

// ---------------------------------------------------------------------------------------------------------------------
// Wave 2K: EsimdGqa16SplitK on a Q8_0 cache, for 16 query heads per K/V head: 32 on two, or 16 on one. K, V and their scales are read
// and multiplied as in EsimdFa2Attn128Q8Kernel. The geometry of a call and the layout of the partitions are those of the FP16 kernel,
// so the merge and the gate behind it are the same launches.
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr int kXmxRatio = 16;

// B70_MUSE_GQA16_XMX_Q8. The rows are those of gqa16_xmx_policy_enabled.
inline bool gqa16_xmx_q8_policy_enabled(bool switch_on, bool lossless, bool q8_kv, bool verifying, int M, int max_rows = df2::max_rows) noexcept {
    return q8_kv && gqa16_xmx_policy_enabled(switch_on, lossless, false, verifying, M, max_rows);
}

// Both flat, without inheritance or an array: IGC then sees every pointer as one. The fields are those of the FP16 arguments.
struct GqaXmxQ8Args {
    const float* Q;                  // [M, n_heads, 128]
    const int8_t *K, *V;             // [position, n_kv_heads, 128]
    const sycl::half *Ksc, *Vsc;     // [position, n_kv_heads, 4]
    float *out, *ms;
    int M, kv_pos, splits;
    int lo, prefix, window;
    int n_heads, n_kv_heads;
    float scale;
    uint64_t depth;
    uint64_t see0, see1, see2, see3;
};
struct GqaXmxQ8WideArgs {
    const float* Q;
    const int8_t *K, *V;
    const sycl::half *Ksc, *Vsc;
    float *out, *ms;
    int M, kv_pos, splits;
    int lo, prefix, window;
    int n_heads, n_kv_heads;
    float scale;
    uint64_t depth, depth_hi;
    uint32_t deep, pad0;
    uint64_t see0, see1, see2, see3;
    uint64_t wsee0, wsee1, wsee2, wsee3, wsee4, wsee5, wsee6, wsee7;
};
template <bool WIDE> using GqaXmxQ8ArgsOf = std::conditional_t<WIDE, GqaXmxQ8WideArgs, GqaXmxQ8Args>;

template <int H_WG, int GRF, int AHEAD = 1, bool WIDE = false>
struct EsimdGqa16SplitKQ8 {
    static constexpr int BQ = kXmxRows, BK = kXmxKeys, HD = 128, DT = HD / 16;
    static_assert((H_WG == 8 || H_WG == 16) && GRF == 128 && BQ == 8 && BK == 16);
    GqaXmxQ8ArgsOf<WIDE> a;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        using hf = sycl::half;
        constexpr float kNone = -1.0e38f;

        const int rt = int(it.get_global_id(0)), sp = int(it.get_group(1)), qh = int(it.get_global_id(2));
        const int m0 = rt * BQ, kvh = qh / kXmxRatio;
        if (m0 >= a.M) return;

        const unsigned q_pitch = unsigned(a.n_heads * HD) * unsigned(sizeof(float)) - 1u;
        const unsigned kv_pitch = unsigned(a.n_kv_heads * HD) - 1u;
        const uint32_t sc_row = uint32_t(a.n_kv_heads) * 8u;
        const int last_key = a.kv_pos + a.M - 1;
        const unsigned kv_rows = unsigned(last_key);
        // Rows outside a surface read as zero.
        es::simd<hf, BQ * 16> q[DT];
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt)
            q[dt] = es::convert<hf>(es::simd<float, BQ * 16>(esx::lsc_load_2d<float, 16, BQ>(
                a.Q + size_t(qh) * HD, q_pitch, unsigned(a.M) - 1u, q_pitch, dt * 16, m0)));
        const auto* k_base = reinterpret_cast<const uint32_t*>(a.K + size_t(kvh) * HD);
        const int8_t* v_base = a.V + size_t(kvh) * HD;
        const hf *ks_base = a.Ksc + size_t(kvh) * 4, *vs_base = a.Vsc + size_t(kvh) * 4;
        const int tiles = a.prefix + gqa16_tail_tiles<WIDE>(a.M), begin = sp * tiles / a.splits, end = (sp + 1) * tiles / a.splits;
        const auto first_key = [&](int i) SYCL_ESIMD_FUNCTION {
            if constexpr (WIDE) return i >= a.prefix ? a.kv_pos + (i - a.prefix) * BK : a.lo + i * BK;
            else return i == a.prefix ? a.kv_pos : a.lo + i * BK;
        };
        // Of eight threads four bring K and V of one tile to their L1, 1 KB each. With the scales as well the kernel spills.
        const auto fetch = [&](int i) SYCL_ESIMD_FUNCTION {
            const int job = qh & 7;
            if (i >= end || job > 3) return;
            const auto* base = (job & 2) ? reinterpret_cast<const uint32_t*>(v_base) : k_base;
            esx::lsc_prefetch_2d<uint32_t, 16, 16, 1, esx::cache_hint::cached, esx::cache_hint::cached>(
                base, kv_pitch, kv_rows, kv_pitch, (job & 1) * 16, first_key(i));
        };
        #pragma unroll
        for (int i = 0; i < AHEAD; ++i) fetch(begin + i);

        es::simd<int32_t, BQ> lo;       // first key of each row
        es::simd<uint32_t, BQ> tail;    // rows of the call that it sees
        {
            const es::simd<uint32_t, BQ> nibble(0u, 4u);
            uint32_t nibbles;
            if constexpr (WIDE) nibbles = uint32_t(((rt & 2) ? a.depth_hi : a.depth) >> ((rt & 1) * 32));
            else nibbles = uint32_t(a.depth >> (rt * 32));
            es::simd<uint32_t, BQ> d = es::simd<uint32_t, BQ>(nibbles) >> nibble;
            d &= 15u;
            if constexpr (WIDE) d += (rt & 2) ? a.deep : 0u;
            lo = es::max<int32_t>(es::simd<int32_t, BQ>(es::simd<int32_t, BQ>(d) + a.window), es::simd<int32_t, BQ>(0));
            if constexpr (WIDE) {
                if ((rt & 2) == 0) {
                    es::simd<uint64_t, 2> w;
                    w[0] = (rt & 1) ? a.see2 : a.see0;
                    w[1] = (rt & 1) ? a.see3 : a.see1;
                    tail = w.template bit_cast_view<uint16_t>();
                } else {
                    es::simd<uint64_t, 4> w;
                    w[0] = (rt & 1) ? a.wsee4 : a.wsee0;
                    w[1] = (rt & 1) ? a.wsee5 : a.wsee1;
                    w[2] = (rt & 1) ? a.wsee6 : a.wsee2;
                    w[3] = (rt & 1) ? a.wsee7 : a.wsee3;
                    tail = w.template bit_cast_view<uint32_t>();
                }
            } else {
                es::simd<uint64_t, 2> w;
                w[0] = rt ? a.see2 : a.see0;
                w[1] = rt ? a.see3 : a.see1;
                tail = w.template bit_cast_view<uint16_t>();
            }
        }
        const int lo_last = es::hmax<int32_t>(lo);

        es::simd<float, BQ * 16> acc[DT];
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) acc[dt] = 0.0f;
        es::simd<float, BQ> top = kNone, sum = 0.0f;   // the maximum in units of ln 2
        const float scale = a.scale * kLog2e;

        #pragma unroll 1
        for (int i = begin; i < end; ++i) {
            if constexpr (AHEAD > 0) fetch(i + AHEAD);
            const bool is_tail = WIDE ? i >= a.prefix : i == a.prefix;
            const int k0 = first_key(i);
            es::simd<float, BQ * 16> s = 0.0f;
            {
                es::simd<hf, 64> sc = q8kv::scales(ks_base, sc_row, k0, last_key);
                if (!q8kv::needs_fp32(sc)) [[likely]] {
                    #pragma unroll
                    for (int dt = 0; dt < DT; ++dt)
                        s = xmx::dpas<8, BQ, float>(s, q8kv::k_tile(k_base, kv_pitch, kv_rows, k0, dt, sc.template select<16, 4>(dt >> 1)), q[dt]);
                } else {
                    q8kv::k_cold(s, q, reinterpret_cast<const int8_t*>(k_base), kv_pitch, ks_base, sc_row, last_key, k0);
                }
            }

            s *= scale;
            const bool whole = !is_tail && k0 >= lo_last && k0 + BK <= a.kv_pos;
            es::simd<uint32_t, BQ> see = 0xffffu;
            if (!whole) {   // one bit per key
                if (is_tail) {
                    if constexpr (WIDE) see = (tail >> uint32_t((i - a.prefix) * BK)) & 0xffffu;
                    else see = tail;
                } else {
                    es::simd<int32_t, BQ> skip = lo - k0;
                    skip = es::min<int32_t>(es::max<int32_t>(skip, es::simd<int32_t, BQ>(0)), es::simd<int32_t, BQ>(BK));
                    see = es::simd<uint32_t, BQ>(0xffffu) << es::simd<uint32_t, BQ>(skip);
                    see &= (1u << std::min(BK, a.kv_pos - k0)) - 1u;
                }
                #pragma unroll
                for (int r = 0; r < BQ; ++r)
                    s.template select<16, 1>(r * 16).merge(kNone, es::unpack_mask<16>(~uint32_t(see[r])));
            }
            // Online softmax. A row without a key in this tile keeps its maximum and sum, and P is zero there.
            es::simd<float, BQ> new_top, mass;
            #pragma unroll
            for (int r = 0; r < BQ; ++r) {
                const float t = std::max(float(top[r]), es::hmax<float>(es::simd<float, 16>(s.template select<16, 1>(r * 16))));
                s.template select<16, 1>(r * 16) -= t;
                new_top[r] = t;
            }
            s = es::exp2(s);
            if (!whole) {
                #pragma unroll
                for (int r = 0; r < BQ; ++r)
                    s.template select<16, 1>(r * 16).merge(0.0f, es::unpack_mask<16>(~uint32_t(see[r])));
            }
            #pragma unroll
            for (int r = 0; r < BQ; ++r)
                mass[r] = es::reduce<float>(es::simd<float, 16>(s.template select<16, 1>(r * 16)), std::plus<>{});
            es::simd<hf, BQ * 16> p = es::convert<hf>(s);
            const es::simd<float, BQ> alpha = es::exp2(es::simd<float, BQ>(top - new_top));
            sum = sum * alpha + mass;
            top = new_top;
            if ((alpha != 1.0f).any()) {   // rare once the largest score is found
                #pragma unroll
                for (int r = 0; r < BQ; ++r) {
                    const float f = alpha[r];
                    #pragma unroll
                    for (int dt = 0; dt < DT; ++dt) acc[dt].template select<16, 1>(r * 16) *= f;
                }
            }

            es::simd<hf, 64> sc = q8kv::scales(vs_base, sc_row, k0, last_key);
            if (!q8kv::needs_fp32(sc)) [[likely]] {
                #pragma unroll
                for (int dt = 0; dt < DT; ++dt)
                    acc[dt] = xmx::dpas<8, BQ, float>(acc[dt], q8kv::v_tile(v_base, kv_pitch, kv_rows, k0, dt, sc.template select<16, 4>(dt >> 1)), p);
            } else {
                q8kv::v_cold(acc, p, see, v_base, kv_pitch, vs_base, sc_row, last_key, k0);
            }
        }

        if (a.splits == 1) {
            #pragma unroll
            for (int r = 0; r < BQ; ++r) {
                const float v = sum[r], f = (v != v) ? v : (v > 0.0f ? 1.0f / v : 0.0f);
                #pragma unroll
                for (int dt = 0; dt < DT; ++dt) acc[dt].template select<16, 1>(r * 16) *= f;
            }
        }
        // GqaSplitKMergeKernel drops sum==NaN partitions (NaN > 0 is false): propagate visible NaN via top=+Inf, sum=1, acc=qNaN.
        // Scoped to WIDE=true so uniform Q4_K Meta's narrow Q8 KV fallback specialization remains untouched.
        es::simd<float, BQ> top_out = top * kLn2;
        es::simd<float, BQ> sum_out = sum;
        if constexpr (WIDE) {
            if (a.splits > 1) {
                const es::simd_mask<BQ> bad_sum = sum != sum;
                if (bad_sum.any()) [[unlikely]] {
                    const float qnan = std::numeric_limits<float>::quiet_NaN();
                    top_out.merge(std::numeric_limits<float>::infinity(), bad_sum);
                    sum_out.merge(1.0f, bad_sum);
                    #pragma unroll
                    for (int r = 0; r < BQ; ++r)
                        if (bad_sum[r])
                            #pragma unroll
                            for (int dt = 0; dt < DT; ++dt) acc[dt].template select<16, 1>(r * 16) = qnan;
                }
            }
        }
        // As the FP16 kernel. Rows from M on lie outside the surface: nothing is written.
        const unsigned o_pitch = unsigned(a.n_heads * HD) * unsigned(sizeof(float)) * unsigned(a.splits) - 1u;
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt)
            esx::lsc_store_2d<float, 16, BQ>(a.out + size_t(qh * a.splits + sp) * HD, o_pitch, unsigned(a.M) - 1u, o_pitch, dt * 16, m0, acc[dt]);
        if (a.splits > 1) {
            es::simd<float, BQ * 2> v;
            v.template select<BQ, 2>(0) = top_out;
            v.template select<BQ, 2>(1) = sum_out;
            const unsigned pitch = unsigned(a.n_heads * 2) * unsigned(sizeof(float)) * unsigned(a.splits) - 1u;
            esx::lsc_store_2d<float, 2, BQ>(a.ms, pitch, unsigned(a.M) - 1u, pitch, (qh * a.splits + sp) * 2, m0, v);
        }
    }
};

// Wave 2P: EsimdGqa16SplitKQ8 on q8s8::tile. Splits, partitions and merge are the same. Two tiles of 16 keys that follow each other in the
// cache make one of 32; the last one before kv_pos, or of a split, may be alone, and then no row sees the upper half.
template <int H_WG, int GRF, int AHEAD = 1, bool WIDE = false>
struct EsimdGqa16SplitKQ8S8 {
    static constexpr int BQ = kXmxRows, BK = kXmxKeys, HD = 128, DT = HD / 16;
    static_assert((H_WG == 8 || H_WG == 16) && GRF == 128 && BQ == 8 && BK * 2 == q8s8::kKeys && (AHEAD == 0 || AHEAD == 1));
    GqaXmxQ8ArgsOf<WIDE> a;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        es::slm_init<H_WG * q8s8::kThreadSlm>();

        const int rt = int(it.get_global_id(0)), sp = int(it.get_group(1)), qh = int(it.get_global_id(2));
        const int m0 = rt * BQ, kvh = qh / kXmxRatio;
        const uint32_t slm = uint32_t(it.get_local_id(2)) * q8s8::kThreadSlm;
        if (m0 >= a.M) return;

        const unsigned q_pitch = unsigned(a.n_heads * HD) * unsigned(sizeof(float)) - 1u;
        const q8s8::Cache c{reinterpret_cast<const uint32_t*>(a.K + size_t(kvh) * HD), a.V + size_t(kvh) * HD, a.Ksc + size_t(kvh) * 4,
                            a.Vsc + size_t(kvh) * 4, unsigned(a.n_kv_heads * HD) - 1u, uint32_t(a.n_kv_heads) * 8u, a.kv_pos + a.M - 1};
        const int tiles = a.prefix + gqa16_tail_tiles<WIDE>(a.M), begin = sp * tiles / a.splits, end = (sp + 1) * tiles / a.splits;
        const auto first_key = [&](int i) SYCL_ESIMD_FUNCTION { return i >= a.prefix ? a.kv_pos + (i - a.prefix) * BK : a.lo + i * BK; };
        // Of the threads of a group, which read the same K and V, four bring them to their L1: 64 bytes of 32 keys each.
        const auto fetch = [&](int i) SYCL_ESIMD_FUNCTION {
            const int job = qh & (H_WG - 1);
            if (i >= end || job > 3) return;
            const auto* base = (job & 2) ? reinterpret_cast<const uint32_t*>(c.v) : c.k;
            esx::lsc_prefetch_2d<uint32_t, 16, 2 * BK, 1, esx::cache_hint::cached, esx::cache_hint::cached>(
                base, c.pitch, unsigned(c.last), c.pitch, (job & 1) * 16, first_key(i));
        };
        if constexpr (AHEAD > 0) fetch(begin);
        const q8s8::QSteps q_step = q8s8::store_q(a.Q + size_t(qh) * HD, q_pitch, unsigned(a.M) - 1u, m0, slm, a.scale * kLog2e);

        es::simd<int32_t, BQ> lo;       // first key of each row
        es::simd<uint32_t, BQ> tail;    // rows of the call that it sees
        {
            const es::simd<uint32_t, BQ> nibble(0u, 4u);
            uint32_t nibbles;
            if constexpr (WIDE) nibbles = uint32_t(((rt & 2) ? a.depth_hi : a.depth) >> ((rt & 1) * 32));
            else nibbles = uint32_t(a.depth >> (rt * 32));
            es::simd<uint32_t, BQ> d = es::simd<uint32_t, BQ>(nibbles) >> nibble;
            d &= 15u;
            if constexpr (WIDE) d += (rt & 2) ? a.deep : 0u;
            lo = es::max<int32_t>(es::simd<int32_t, BQ>(es::simd<int32_t, BQ>(d) + a.window), es::simd<int32_t, BQ>(0));
            if constexpr (WIDE) {
                if ((rt & 2) == 0) {
                    es::simd<uint64_t, 2> w;
                    w[0] = (rt & 1) ? a.see2 : a.see0;
                    w[1] = (rt & 1) ? a.see3 : a.see1;
                    tail = w.template bit_cast_view<uint16_t>();
                } else {
                    es::simd<uint64_t, 4> w;
                    w[0] = (rt & 1) ? a.wsee4 : a.wsee0;
                    w[1] = (rt & 1) ? a.wsee5 : a.wsee1;
                    w[2] = (rt & 1) ? a.wsee6 : a.wsee2;
                    w[3] = (rt & 1) ? a.wsee7 : a.wsee3;
                    tail = w.template bit_cast_view<uint32_t>();
                }
            } else {
                es::simd<uint64_t, 2> w;
                w[0] = rt ? a.see2 : a.see0;
                w[1] = rt ? a.see3 : a.see1;
                tail = w.template bit_cast_view<uint16_t>();
            }
        }

        q8s8::Run run;
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) run.acc[dt] = 0.0f;
        run.top = q8s8::kNone, run.sum = 0.0f;

        #pragma unroll 1
        for (int i = begin; i < end;) {
            const bool is_tail = i >= a.prefix;
            const bool pair = i + 1 < end && (is_tail || i + 1 < a.prefix);
            const int k0 = first_key(i);
            es::simd<uint32_t, BQ> see;
            if (is_tail) see = tail >> uint32_t((i - a.prefix) * BK);
            else see = q8s8::keys_between(es::simd<int32_t, BQ>(lo - k0), es::simd<int32_t, BQ>(a.kv_pos - k0));
            if (!pair) see &= 0xffffu;
            i += pair ? 2 : 1;
            if constexpr (AHEAD > 0) fetch(i);
            q8s8::tile(run, q_step, slm, c, see, k0);
        }

        if (a.splits == 1) q8s8::normalize(run);
        // GqaSplitKMergeKernel drops sum==NaN partitions (NaN > 0 is false): propagate visible NaN via top=+Inf, sum=1, acc=qNaN.
        es::simd<float, BQ> top_out = run.top * kLn2;
        es::simd<float, BQ> sum_out = run.sum;
        if (a.splits > 1) {
            const es::simd_mask<BQ> bad_sum = run.sum != run.sum;
            if (bad_sum.any()) [[unlikely]] {
                const float qnan = std::numeric_limits<float>::quiet_NaN();
                top_out.merge(std::numeric_limits<float>::infinity(), bad_sum);
                sum_out.merge(1.0f, bad_sum);
                #pragma unroll
                for (int r = 0; r < BQ; ++r)
                    if (bad_sum[r])
                        #pragma unroll
                        for (int dt = 0; dt < DT; ++dt) run.acc[dt].template select<16, 1>(r * 16) = qnan;
            }
        }
        // As the FP16 kernel. Rows from M on lie outside the surface: nothing is written.
        const unsigned o_pitch = unsigned(a.n_heads * HD) * unsigned(sizeof(float)) * unsigned(a.splits) - 1u;
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt)
            esx::lsc_store_2d<float, 16, BQ>(a.out + size_t(qh * a.splits + sp) * HD, o_pitch, unsigned(a.M) - 1u, o_pitch, dt * 16, m0, run.acc[dt]);
        if (a.splits > 1) {
            es::simd<float, BQ * 2> v;
            v.template select<BQ, 2>(0) = top_out;
            v.template select<BQ, 2>(1) = sum_out;
            const unsigned pitch = unsigned(a.n_heads * 2) * unsigned(sizeof(float)) * unsigned(a.splits) - 1u;
            esx::lsc_store_2d<float, 2, BQ>(a.ms, pitch, unsigned(a.M) - 1u, pitch, (qh * a.splits + sp) * 2, m0, v);
        }
    }
};

// Wave 2U Track B1: EsimdGqa16SplitKQ8S8 on q8s8v2::tile<ROW, 0> (Wave 2T, bit for bit as q8s8::tile).
// ROW = 16 uses the 16-byte scale row of n_kv_heads == 2 (and prefetches Ksc/Vsc on jobs 4 and 5); ROW = 0 is the general stride.
template <int H_WG, int GRF, int AHEAD = 1, bool WIDE = false, int ROW = 0>
struct EsimdGqa16SplitKQ8S8V2 {
    static constexpr int BQ = kXmxRows, BK = kXmxKeys, HD = 128, DT = HD / 16;
    static_assert((H_WG == 8 || H_WG == 16) && GRF == 128 && BQ == 8 && BK * 2 == q8s8::kKeys && (AHEAD == 0 || AHEAD == 1));
    static_assert(ROW == 0 || ROW == 16);
    GqaXmxQ8ArgsOf<WIDE> a;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        es::slm_init<H_WG * q8s8::kThreadSlm>();

        const int rt = int(it.get_global_id(0)), sp = int(it.get_group(1)), qh = int(it.get_global_id(2));
        const int m0 = rt * BQ, kvh = qh / kXmxRatio;
        const uint32_t slm = uint32_t(it.get_local_id(2)) * q8s8::kThreadSlm;
        if (m0 >= a.M) return;
        if constexpr (ROW != 0) {
            if (a.n_kv_heads != 2) return;                   // ROW == 16 scale stride requires n_kv_heads == 2
        }

        const unsigned q_pitch = unsigned(a.n_heads * HD) * unsigned(sizeof(float)) - 1u;
        const uint32_t sc_row = ROW ? uint32_t(ROW) : uint32_t(a.n_kv_heads) * 8u;
        const q8s8::Cache c{reinterpret_cast<const uint32_t*>(a.K + size_t(kvh) * HD), a.V + size_t(kvh) * HD, a.Ksc + size_t(kvh) * 4,
                            a.Vsc + size_t(kvh) * 4, unsigned(a.n_kv_heads * HD) - 1u, sc_row, a.kv_pos + a.M - 1};
        const int tiles = a.prefix + gqa16_tail_tiles<WIDE>(a.M), begin = sp * tiles / a.splits, end = (sp + 1) * tiles / a.splits;
        const auto first_key = [&](int i) SYCL_ESIMD_FUNCTION { return i >= a.prefix ? a.kv_pos + (i - a.prefix) * BK : a.lo + i * BK; };
        // Jobs 0..3 bring K/V to L1 (64 bytes of 32 keys each); for ROW == 16 jobs 4 and 5 bring Ksc/Vsc (512 bytes of 32 keys).
        const auto fetch = [&](int i) SYCL_ESIMD_FUNCTION {
            const int job = qh & (H_WG - 1);
            if (i >= end || job > 5) return;
            if (job > 3) {
                if constexpr (ROW == 16) {
                    const int fk = first_key(i);
                    if (fk + 2 * BK > c.last) return;
                    const auto* p = reinterpret_cast<const uint8_t*>(job == 4 ? c.k_sc : c.v_sc) + size_t(fk) * 16u;
                    es::prefetch(reinterpret_cast<const uint32_t*>(p), es::simd<uint32_t, 8>(0u, 64u),
                                 es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>});
                }
                return;
            }
            const auto* base = (job & 2) ? reinterpret_cast<const uint32_t*>(c.v) : c.k;
            esx::lsc_prefetch_2d<uint32_t, 16, 2 * BK, 1, esx::cache_hint::cached, esx::cache_hint::cached>(
                base, c.pitch, unsigned(c.last), c.pitch, (job & 1) * 16, first_key(i));
        };
        if constexpr (AHEAD > 0) fetch(begin);
        const q8s8::QSteps q_step = q8s8::store_q(a.Q + size_t(qh) * HD, q_pitch, unsigned(a.M) - 1u, m0, slm, a.scale * kLog2e);

        es::simd<int32_t, BQ> lo;       // first key of each row
        es::simd<uint32_t, BQ> tail;    // rows of the call that it sees
        {
            const es::simd<uint32_t, BQ> nibble(0u, 4u);
            uint32_t nibbles;
            if constexpr (WIDE) nibbles = uint32_t(((rt & 2) ? a.depth_hi : a.depth) >> ((rt & 1) * 32));
            else nibbles = uint32_t(a.depth >> (rt * 32));
            es::simd<uint32_t, BQ> d = es::simd<uint32_t, BQ>(nibbles) >> nibble;
            d &= 15u;
            if constexpr (WIDE) d += (rt & 2) ? a.deep : 0u;
            lo = es::max<int32_t>(es::simd<int32_t, BQ>(es::simd<int32_t, BQ>(d) + a.window), es::simd<int32_t, BQ>(0));
            if constexpr (WIDE) {
                if ((rt & 2) == 0) {
                    es::simd<uint64_t, 2> w;
                    w[0] = (rt & 1) ? a.see2 : a.see0;
                    w[1] = (rt & 1) ? a.see3 : a.see1;
                    tail = w.template bit_cast_view<uint16_t>();
                } else {
                    es::simd<uint64_t, 4> w;
                    w[0] = (rt & 1) ? a.wsee4 : a.wsee0;
                    w[1] = (rt & 1) ? a.wsee5 : a.wsee1;
                    w[2] = (rt & 1) ? a.wsee6 : a.wsee2;
                    w[3] = (rt & 1) ? a.wsee7 : a.wsee3;
                    tail = w.template bit_cast_view<uint32_t>();
                }
            } else {
                es::simd<uint64_t, 2> w;
                w[0] = rt ? a.see2 : a.see0;
                w[1] = rt ? a.see3 : a.see1;
                tail = w.template bit_cast_view<uint16_t>();
            }
        }

        q8s8::Run run;
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) run.acc[dt] = 0.0f;
        run.top = q8s8::kNone, run.sum = 0.0f;

        #pragma unroll 1
        for (int i = begin; i < end;) {
            const bool is_tail = i >= a.prefix;
            const bool pair = i + 1 < end && (is_tail || i + 1 < a.prefix);
            const int k0 = first_key(i);
            es::simd<uint32_t, BQ> see;
            if (is_tail) see = tail >> uint32_t((i - a.prefix) * BK);
            else see = q8s8::keys_between(es::simd<int32_t, BQ>(lo - k0), es::simd<int32_t, BQ>(a.kv_pos - k0));
            if (!pair) see &= 0xffffu;
            i += pair ? 2 : 1;
            if constexpr (AHEAD > 0) fetch(i);
            q8s8v2::tile<ROW, 0>(run, q_step, slm, c, see, k0);
        }

        if (a.splits == 1) q8s8::normalize(run);
        // GqaSplitKMergeKernel drops sum==NaN partitions (NaN > 0 is false): propagate visible NaN via top=+Inf, sum=1, acc=qNaN.
        es::simd<float, BQ> top_out = run.top * kLn2;
        es::simd<float, BQ> sum_out = run.sum;
        if (a.splits > 1) {
            const es::simd_mask<BQ> bad_sum = run.sum != run.sum;
            if (bad_sum.any()) [[unlikely]] {
                const float qnan = std::numeric_limits<float>::quiet_NaN();
                top_out.merge(std::numeric_limits<float>::infinity(), bad_sum);
                sum_out.merge(1.0f, bad_sum);
                #pragma unroll
                for (int r = 0; r < BQ; ++r)
                    if (bad_sum[r])
                        #pragma unroll
                        for (int dt = 0; dt < DT; ++dt) run.acc[dt].template select<16, 1>(r * 16) = qnan;
            }
        }
        const unsigned o_pitch = unsigned(a.n_heads * HD) * unsigned(sizeof(float)) * unsigned(a.splits) - 1u;
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt)
            esx::lsc_store_2d<float, 16, BQ>(a.out + size_t(qh * a.splits + sp) * HD, o_pitch, unsigned(a.M) - 1u, o_pitch, dt * 16, m0, run.acc[dt]);
        if (a.splits > 1) {
            es::simd<float, BQ * 2> v;
            v.template select<BQ, 2>(0) = top_out;
            v.template select<BQ, 2>(1) = sum_out;
            const unsigned pitch = unsigned(a.n_heads * 2) * unsigned(sizeof(float)) * unsigned(a.splits) - 1u;
            esx::lsc_store_2d<float, 2, BQ>(a.ms, pitch, unsigned(a.M) - 1u, pitch, (qh * a.splits + sp) * 2, m0, v);
        }
    }
};

// Wave 2X Track B: the 16 heads of one K/V head cooperate on one 16-key tile. Thread tid dequantizes key tid of K and V once,
// directly into the two Xe2 VNNI layouts, and a work-group barrier publishes them to every head. Q and the accumulators stay in
// registers; unlike the S8 path there is no Q quantization, P quantization, or V quantization.
// Two 8 KiB K/V buffers plus their poison flags take 16.125 KiB (T_WG=1, 16 flag words) or 16.25 KiB (T_WG>=2, 32 flag words) of SLM.
// Wave 2Y adds T_WG row tiles to the same work-group. All T_WG * 16 threads share one staged tile; for T_WG==1 the 16 threads keep
// Wave-2X's pair-interleaved VNNI stores, while for T_WG>=2 threads 0..31 each stage 1 key (0..15 V, 16..31 K) via scatter stores.
// AHEAD=2 hides two GDDR6 tile reads. Inactive row tiles participate in staging and every barrier, but skip Q, the arithmetic and output traffic.
// T_WG=1/AHEAD=1 is the exact Wave-2X rollback.
template <int H_WG, int GRF, int AHEAD = 1, bool WIDE = false, int T_WG = 1>
struct EsimdGqa16SplitKQ8Slm {
    static constexpr int BQ = kXmxRows, BK = kXmxKeys, HD = 128, DT = HD / 16;
    static_assert(H_WG == 16 && GRF == 128 && BQ == 8 && BK == 16 && T_WG >= 1 && T_WG <= 4 && (T_WG & (T_WG - 1)) == 0);
    static_assert((T_WG == 1 && AHEAD == 1) || (AHEAD == 2));
    static constexpr uint32_t kKvBytes = 2 * BK * HD * sizeof(sycl::half);
    static constexpr uint32_t kFlagWords = (T_WG == 1) ? uint32_t(H_WG) : 32u;
    static constexpr uint32_t kFlagBytes = kFlagWords * sizeof(uint32_t);
    static constexpr uint32_t kBufBytes = kKvBytes + kFlagBytes;
    static constexpr uint32_t kVOffset = BK * HD * sizeof(sycl::half);
    static constexpr uint32_t kFlagsOffset = kKvBytes;
    GqaXmxQ8ArgsOf<WIDE> a;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<GRF>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        using hf = sycl::half;
        constexpr float kNone = -1.0e38f;
        constexpr auto a64 = es::properties{es::alignment<64>};
        constexpr auto a8 = es::properties{es::alignment<8>};
        es::slm_init<2 * kBufBytes>();

        // One split and K/V head per group. T_WG consecutive row tiles share the tile staged in this group's SLM.
        const int rt = int(it.get_global_id(0)), sp = int(it.get_group(1)), qh = int(it.get_global_id(2));
        const int tid = int(it.get_local_id(2)), ltid = tid + int(it.get_local_id(0)) * H_WG;
        const int m0 = rt * BQ, kvh = qh / kXmxRatio;
        if constexpr (T_WG == 1) {
            if (m0 >= a.M) return;                     // the whole work-group returns together; it reaches no barrier
        }
        const bool active = m0 < a.M;

        const int last_key = a.kv_pos + a.M - 1;
        const unsigned q_pitch = unsigned(a.n_heads * HD) * unsigned(sizeof(float)) - 1u;
        const unsigned kv_pitch = unsigned(a.n_kv_heads * HD) - 1u;
        const uint32_t sc_row = uint32_t(a.n_kv_heads) * 8u;
        const int tiles = a.prefix + gqa16_tail_tiles<WIDE>(a.M), begin = sp * tiles / a.splits, end = (sp + 1) * tiles / a.splits;
        const auto first_key = [&](int i) SYCL_ESIMD_FUNCTION { return i >= a.prefix ? a.kv_pos + (i - a.prefix) * BK : a.lo + i * BK; };

        es::simd<hf, BQ * 16> q[DT];
        if constexpr (T_WG == 1) {
            #pragma unroll
            for (int dt = 0; dt < DT; ++dt)
                q[dt] = es::convert<hf>(es::simd<float, BQ * 16>(esx::lsc_load_2d<float, 16, BQ>(
                    a.Q + size_t(qh) * HD, q_pitch, unsigned(a.M) - 1u, q_pitch, dt * 16, m0)));
        } else {
            #pragma unroll
            for (int dt = 0; dt < DT; ++dt) {
                if (active)
                    q[dt] = es::convert<hf>(es::simd<float, BQ * 16>(esx::lsc_load_2d<float, 16, BQ>(
                        a.Q + size_t(qh) * HD, q_pitch, unsigned(a.M) - 1u, q_pitch, dt * 16, m0)));
                else
                    q[dt] = hf(0.0f);
            }
        }

        // The first 16 threads stage K/V pairs directly in the exact Xe2 VNNI layouts. Additional row tiles share those reads.
        // Two-bit per-key poison flags stay pre-shifted and disjoint for the std::plus<> reduction below.
        const auto dequant_key = [&](const int8_t* src, const hf* scales, int key, es::simd<hf, HD>& y) SYCL_ESIMD_FUNCTION -> uint32_t {
            const bool valid = key >= 0 && key <= last_key;
            es::simd<int8_t, HD> x = 0;
            es::simd<hf, 4> sc = hf(0.0f);
            if (valid) {
                const size_t row = size_t(key) * size_t(a.n_kv_heads) + size_t(kvh);
                x = es::block_load<int8_t, HD>(src + row * HD, a64);
                sc = es::block_load<hf, 4>(scales + row * 4, a8);
            }
            const es::simd<uint16_t, 4> sbits = sc.template bit_cast_view<uint16_t>();
            const uint32_t bad = ((sbits & uint16_t(0x7fffu)) >= uint16_t(0x6000u)).any(); // 512, Inf, or NaN
            if (bad) [[unlikely]] {
                y = hf(0.0f);
                return 1u;
            }
            #pragma unroll
            for (int b = 0; b < 4; ++b)
                y.template select<32, 1>(b * 32) =
                    es::convert<hf>(es::simd<int8_t, 32>(x.template select<32, 1>(b * 32))) * hf(sc[b]);
            return 0u;
        };
        const auto prefetch_tile = [&](int i) SYCL_ESIMD_FUNCTION {
            if constexpr (AHEAD > 0) {
                constexpr auto hint = es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>};
                const es::simd<uint32_t, 2> lines(0u, 64u);
                if constexpr (T_WG == 1) {
                    const bool is_k = tid >= 8;
                    const int pair = tid & 7, k0 = first_key(i) + pair * 2;
                    const int8_t* src = is_k ? a.K : a.V;
                    const hf* scales = is_k ? a.Ksc : a.Vsc;
                    #pragma unroll
                    for (int e = 0; e < 2; ++e) {
                        const int key = k0 + e;
                        if (key >= 0 && key <= last_key) {
                            const size_t row = size_t(key) * size_t(a.n_kv_heads) + size_t(kvh);
                            es::prefetch(reinterpret_cast<const uint32_t*>(src + row * HD), lines, hint);
                            es::prefetch(reinterpret_cast<const uint32_t*>(scales + row * 4), es::simd<uint32_t, 1>(0u), hint);
                        }
                    }
                } else {
                    if (ltid >= 32) return;
                    const bool is_k = ltid >= 16;
                    const int key_idx = ltid & 15, key = first_key(i) + key_idx;
                    if (key >= 0 && key <= last_key) {
                        const int8_t* src = is_k ? a.K : a.V;
                        const hf* scales = is_k ? a.Ksc : a.Vsc;
                        const size_t row = size_t(key) * size_t(a.n_kv_heads) + size_t(kvh);
                        es::prefetch(reinterpret_cast<const uint32_t*>(src + row * HD), lines, hint);
                        es::prefetch(reinterpret_cast<const uint32_t*>(scales + row * 4), es::simd<uint32_t, 1>(0u), hint);
                    }
                }
            }
        };
        const auto stage = [&](int i, int buf) SYCL_ESIMD_FUNCTION {
            const uint32_t base = uint32_t(buf) * kBufBytes;
            if constexpr (T_WG == 1) {
                const bool is_k = tid >= 8;
                const int pair = tid & 7, k0 = first_key(i) + pair * 2;
                const int8_t* src = is_k ? a.K : a.V;
                const hf* scales = is_k ? a.Ksc : a.Vsc;
                es::simd<hf, HD> y0, y1;
                const uint32_t b0 = dequant_key(src, scales, k0, y0);
                const uint32_t b1 = dequant_key(src, scales, k0 + 1, y1);
                const uint32_t bad_bits = (b0 | (b1 << 1)) << uint32_t(pair * 2);
                es::slm_scalar_store<uint32_t>(base + kFlagsOffset + uint32_t(is_k ? pair : 8 + pair) * 4u, bad_bits);
                if (is_k) {
                    const es::simd<uint32_t, 8> k_stride(0u, 64u);
                    auto w0 = y0.template bit_cast_view<uint32_t>();
                    auto w1 = y1.template bit_cast_view<uint32_t>();
                    #pragma unroll
                    for (int dt = 0; dt < DT; ++dt) {
                        es::simd<uint32_t, 16> p32;
                        p32.template select<8, 2>(0) = w0.template select<8, 1>(dt * 8);
                        p32.template select<8, 2>(1) = w1.template select<8, 1>(dt * 8);
                        es::slm_scatter<uint64_t, 8>(base + uint32_t(dt) * 512u + uint32_t(pair) * 8u + k_stride,
                                                     p32.template bit_cast_view<uint64_t>());
                    }
                } else {
                    #pragma unroll
                    for (int dt = 0; dt < DT; ++dt) {
                        es::simd<hf, 32> vnni;
                        vnni.template select<16, 2>(0) = y0.template select<16, 1>(dt * 16);
                        vnni.template select<16, 2>(1) = y1.template select<16, 1>(dt * 16);
                        es::slm_block_store<hf, 32>(base + kVOffset + uint32_t(dt) * 512u + uint32_t(pair) * 64u, vnni, a64);
                    }
                }
            } else {
                if (ltid >= 32) return;
                const bool is_k = ltid >= 16;
                const int key_idx = ltid & 15, key = first_key(i) + key_idx;
                const int8_t* src = is_k ? a.K : a.V;
                const hf* scales = is_k ? a.Ksc : a.Vsc;
                es::simd<hf, HD> y;
                const uint32_t bad = dequant_key(src, scales, key, y);
                es::slm_scalar_store<uint32_t>(base + kFlagsOffset + uint32_t(is_k ? key_idx : 16 + key_idx) * 4u, bad << uint32_t(key_idx));
                if (is_k) {
                    const es::simd<uint32_t, 8> k_stride(0u, 64u);
                    auto w = y.template bit_cast_view<uint32_t>();
                    #pragma unroll
                    for (int dt = 0; dt < DT; ++dt)
                        es::slm_scatter<uint32_t, 8>(base + uint32_t(dt) * 512u + uint32_t(key_idx) * 4u + k_stride,
                                                     es::simd<uint32_t, 8>(w.template select<8, 1>(dt * 8)));
                } else {
                    const es::simd<uint32_t, 16> v_stride(0u, 4u);
                    auto v16 = y.template bit_cast_view<uint16_t>();
                    #pragma unroll
                    for (int dt = 0; dt < DT; ++dt)
                        es::slm_scatter<uint16_t, 16>(base + kVOffset + uint32_t(dt) * 512u + uint32_t(key_idx >> 1) * 64u +
                                                          uint32_t(key_idx & 1) * 2u + v_stride,
                                                      es::simd<uint16_t, 16>(v16.template select<16, 1>(dt * 16)));
                }
            }
        };

        es::simd<int32_t, BQ> lo;
        es::simd<uint32_t, BQ> tail;
        {
            const es::simd<uint32_t, BQ> nibble(0u, 4u);
            uint32_t nibbles;
            if constexpr (WIDE) nibbles = uint32_t(((rt & 2) ? a.depth_hi : a.depth) >> ((rt & 1) * 32));
            else nibbles = active ? uint32_t(a.depth >> (rt * 32)) : 0u;
            es::simd<uint32_t, BQ> d = es::simd<uint32_t, BQ>(nibbles) >> nibble;
            d &= 15u;
            if constexpr (WIDE) d += (rt & 2) ? a.deep : 0u;
            lo = es::max<int32_t>(es::simd<int32_t, BQ>(es::simd<int32_t, BQ>(d) + a.window), es::simd<int32_t, BQ>(0));
            if constexpr (WIDE) {
                if ((rt & 2) == 0) {
                    es::simd<uint64_t, 2> w;
                    w[0] = (rt & 1) ? a.see2 : a.see0;
                    w[1] = (rt & 1) ? a.see3 : a.see1;
                    tail = w.template bit_cast_view<uint16_t>();
                } else {
                    es::simd<uint64_t, 4> w;
                    w[0] = (rt & 1) ? a.wsee4 : a.wsee0;
                    w[1] = (rt & 1) ? a.wsee5 : a.wsee1;
                    w[2] = (rt & 1) ? a.wsee6 : a.wsee2;
                    w[3] = (rt & 1) ? a.wsee7 : a.wsee3;
                    tail = w.template bit_cast_view<uint32_t>();
                }
            } else {
                es::simd<uint64_t, 2> w;
                w[0] = rt ? a.see2 : a.see0;
                w[1] = rt ? a.see3 : a.see1;
                tail = w.template bit_cast_view<uint16_t>();
            }
        }
        const int lo_last = es::hmax<int32_t>(lo);

        es::simd<float, BQ * 16> acc[DT];
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) acc[dt] = 0.0f;
        es::simd<float, BQ> top = kNone, sum = 0.0f;
        const float scale = a.scale * kLog2e;
        const int8_t* k_base = a.K + size_t(kvh) * HD;
        const int8_t* v_base = a.V + size_t(kvh) * HD;
        const hf* ks_base = a.Ksc + size_t(kvh) * 4;
        const hf* vs_base = a.Vsc + size_t(kvh) * 4;

        if (begin < end) {
            stage(begin, 0);
            #pragma unroll
            for (int j = 1; j <= AHEAD; ++j)
                if (begin + j < end) prefetch_tile(begin + j);
            es::barrier();
            int buf = 0;
            #pragma unroll 1
            for (int i = begin; i < end; ++i, buf ^= 1) {
                if (active) {   // constant true for T_WG=1; the staging and the barrier below are for every thread
                const uint32_t base = uint32_t(buf) * kBufBytes;
                auto flags = es::slm_block_load<uint32_t, kFlagWords>(base + kFlagsOffset, a64);
                const uint32_t bad_k_mask =
                    es::reduce<uint32_t>(es::simd<uint32_t, kFlagWords / 2>(flags.template select<kFlagWords / 2, 1>(0)), std::plus<>{});
                const uint32_t bad_v_mask =
                    es::reduce<uint32_t>(es::simd<uint32_t, kFlagWords / 2>(flags.template select<kFlagWords / 2, 1>(kFlagWords / 2)), std::plus<>{});
                const bool is_tail = WIDE ? i >= a.prefix : i == a.prefix;
                const int k0 = first_key(i);
                es::simd<float, BQ * 16> s = 0.0f;
                #pragma unroll
                for (int dt = 0; dt < DT; ++dt) {
                    const es::simd<hf, 256> b = es::slm_block_load<hf, 256>(base + uint32_t(dt) * 512u);
                    s = xmx::dpas<8, BQ, float>(s, b, q[dt]);
                }

                const bool whole = !is_tail && k0 >= lo_last && k0 + BK <= a.kv_pos;
                es::simd<uint32_t, BQ> see = 0xffffu;
                if (!whole) {
                    if (is_tail) {
                        if constexpr (WIDE) see = (tail >> uint32_t((i - a.prefix) * BK)) & 0xffffu;
                        else see = tail;
                    } else {
                        es::simd<int32_t, BQ> skip = lo - k0;
                        skip = es::min<int32_t>(es::max<int32_t>(skip, es::simd<int32_t, BQ>(0)), es::simd<int32_t, BQ>(BK));
                        see = es::simd<uint32_t, BQ>(0xffffu) << es::simd<uint32_t, BQ>(skip);
                        see &= (1u << std::min(BK, a.kv_pos - k0)) - 1u;
                    }
                }
                if (bad_k_mask != 0u) [[unlikely]] {
                    const es::simd_mask<BQ> victim_k = (see & bad_k_mask) != 0u;
                    if (victim_k.any()) {
                        #pragma unroll 1
                        for (int k = 0; k < BK && k0 + k <= last_key; ++k) {
                            if (((bad_k_mask >> k) & 1u) == 0u) continue;
                            const size_t at = size_t(k0 + k);
                            es::simd<hf, 4> sc = es::block_load<hf, 4>(ks_base + at * (sc_row / 2), a8);
                            const es::simd<uint16_t, 4> sbits = sc.template bit_cast_view<uint16_t>();
                            es::simd<int8_t, HD> x = es::block_load<int8_t, HD>(k_base + at * (size_t(kv_pitch) + 1u), a64);
                            es::simd<float, BQ> dot = 0.0f;
                            #pragma unroll
                            for (int dt = 0; dt < DT; ++dt) {
                                const hf sh = hf(sc[dt >> 1]);
                                const bool safe = (uint16_t(sbits[dt >> 1]) & uint16_t(0x7fffu)) < uint16_t(0x6000u);
                                const es::simd<int8_t, 16> xi = x.template select<16, 1>(dt * 16);
                                const es::simd<float, 16> y = safe ? es::convert<float>(es::simd<hf, 16>(es::convert<hf>(xi) * sh))
                                                                   : es::convert<float>(xi) * float(sh);
                                #pragma unroll
                                for (int r = 0; r < BQ; ++r) {
                                    const es::simd<float, 16> z = es::convert<float>(es::simd<hf, 16>(q[dt].template select<16, 1>(r * 16))) * y;
                                    dot[r] += es::reduce<float>(z, std::plus<>{});
                                }
                            }
                            const es::simd_mask<16> here = es::simd<int32_t, 16>(0, 1) == k;
                            #pragma unroll
                            for (int r = 0; r < BQ; ++r)
                                if ((uint32_t(see[r]) >> k) & 1u)
                                    s.template select<16, 1>(r * 16).merge(es::simd<float, 16>(float(dot[r])), here);
                        }
                    }
                }

                s *= scale;
                if (!whole) {
                    #pragma unroll
                    for (int r = 0; r < BQ; ++r)
                        s.template select<16, 1>(r * 16).merge(kNone, es::unpack_mask<16>(~uint32_t(see[r])));
                }

                es::simd<float, BQ> new_top, mass;
                #pragma unroll
                for (int r = 0; r < BQ; ++r) {
                    const float t = std::max(float(top[r]), es::hmax<float>(es::simd<float, 16>(s.template select<16, 1>(r * 16))));
                    s.template select<16, 1>(r * 16) -= t;
                    new_top[r] = t;
                }
                s = es::exp2(s);
                if (!whole) {
                    #pragma unroll
                    for (int r = 0; r < BQ; ++r)
                        s.template select<16, 1>(r * 16).merge(0.0f, es::unpack_mask<16>(~uint32_t(see[r])));
                }
                #pragma unroll
                for (int r = 0; r < BQ; ++r)
                    mass[r] = es::reduce<float>(es::simd<float, 16>(s.template select<16, 1>(r * 16)), std::plus<>{});
                es::simd<hf, BQ * 16> p = es::convert<hf>(s);
                const es::simd<float, BQ> alpha = es::exp2(es::simd<float, BQ>(top - new_top));
                sum = sum * alpha + mass;
                top = new_top;
                if ((alpha != 1.0f).any()) {
                    #pragma unroll
                    for (int r = 0; r < BQ; ++r) {
                        const float f = alpha[r];
                        #pragma unroll
                        for (int dt = 0; dt < DT; ++dt) acc[dt].template select<16, 1>(r * 16) *= f;
                    }
                }

                #pragma unroll
                for (int dt = 0; dt < DT; ++dt) {
                    const es::simd<hf, 256> b = es::slm_block_load<hf, 256>(base + kVOffset + uint32_t(dt) * 512u);
                    acc[dt] = xmx::dpas<8, BQ, float>(acc[dt], b, p);
                }
                if (bad_v_mask != 0u) [[unlikely]] {
                    const es::simd_mask<BQ> victim_v = (see & bad_v_mask) != 0u;
                    if (victim_v.any()) {
                        #pragma unroll 1
                        for (int k = 0; k < BK && k0 + k <= last_key; ++k) {
                            if ((bad_v_mask >> k) & 1u) {
                                const size_t at = size_t(k0 + k);
                                es::simd<hf, 4> sc = es::block_load<hf, 4>(vs_base + at * (sc_row / 2), a8);
                                const es::simd<uint16_t, 4> sbits = sc.template bit_cast_view<uint16_t>();
                                es::simd<int8_t, HD> x = es::block_load<int8_t, HD>(v_base + at * (size_t(kv_pitch) + 1u), a64);
                                #pragma unroll
                                for (int r = 0; r < BQ; ++r) {
                                    if ((uint32_t(see[r]) >> k) & 1u) {
                                        const float w = float(hf(p[r * 16]));
                                        #pragma unroll
                                        for (int dt = 0; dt < DT; ++dt) {
                                            const hf sh = hf(sc[dt >> 1]);
                                            const bool safe = (uint16_t(sbits[dt >> 1]) & uint16_t(0x7fffu)) < uint16_t(0x6000u);
                                            const es::simd<int8_t, 16> xi = x.template select<16, 1>(dt * 16);
                                            const es::simd<float, 16> y = safe ? es::convert<float>(es::simd<hf, 16>(es::convert<hf>(xi) * sh))
                                                                               : es::convert<float>(xi) * float(sh);
                                            acc[dt].template select<16, 1>(r * 16) += y * w;
                                        }
                                    }
                                }
                            }
                            #pragma unroll
                            for (int r = 0; r < BQ; ++r)
                                p.template select<15, 1>(r * 16) = es::simd<hf, 15>(p.template select<15, 1>(r * 16 + 1));
                        }
                    }
                }
                }
                if (i + 1 < end) {
                    stage(i + 1, buf ^ 1);
                    if (i + 1 + AHEAD < end) prefetch_tile(i + 1 + AHEAD);
                    es::barrier();
                }
            }
        }

        if (a.splits == 1) {
            #pragma unroll
            for (int r = 0; r < BQ; ++r) {
                const float v = sum[r], f = (v != v) ? v : (v > 0.0f ? 1.0f / v : 0.0f);
                #pragma unroll
                for (int dt = 0; dt < DT; ++dt) acc[dt].template select<16, 1>(r * 16) *= f;
            }
        }
        // Exact GqaSplitKMergeKernel NaN propagation: a NaN-mass partition must not disappear through mass > 0.
        es::simd<float, BQ> top_out = top * kLn2;
        es::simd<float, BQ> sum_out = sum;
        if (a.splits > 1) {
            es::simd_mask<BQ> bad_sum = sum != sum;
            if ((sum == 0.0f).any()) [[unlikely]] {
                #pragma unroll
                for (int r = 0; r < BQ; ++r) {
                    if (sum[r] == 0.0f) {
                        bool nan_acc = false;
                        #pragma unroll
                        for (int dt = 0; dt < DT; ++dt)
                            nan_acc = nan_acc || (acc[dt].template select<16, 1>(r * 16) != acc[dt].template select<16, 1>(r * 16)).any();
                        if (nan_acc) bad_sum[r] = 1;
                    }
                }
            }
            if (bad_sum.any()) [[unlikely]] {
                const float qnan = std::numeric_limits<float>::quiet_NaN();
                top_out.merge(std::numeric_limits<float>::infinity(), bad_sum);
                sum_out.merge(1.0f, bad_sum);
                #pragma unroll
                for (int r = 0; r < BQ; ++r)
                    if (bad_sum[r])
                        #pragma unroll
                        for (int dt = 0; dt < DT; ++dt) acc[dt].template select<16, 1>(r * 16) = qnan;
            }
        }
        if constexpr (T_WG > 1) {
            if (!active) return;                       // all barriers are complete; only Q and output traffic were optional
        }
        const unsigned o_pitch = unsigned(a.n_heads * HD) * unsigned(sizeof(float)) * unsigned(a.splits) - 1u;
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt)
            esx::lsc_store_2d<float, 16, BQ>(a.out + size_t(qh * a.splits + sp) * HD, o_pitch, unsigned(a.M) - 1u, o_pitch, dt * 16, m0, acc[dt]);
        if (a.splits > 1) {
            es::simd<float, BQ * 2> v;
            v.template select<BQ, 2>(0) = top_out;
            v.template select<BQ, 2>(1) = sum_out;
            const unsigned pitch = unsigned(a.n_heads * 2) * unsigned(sizeof(float)) * unsigned(a.splits) - 1u;
            esx::lsc_store_2d<float, 2, BQ>(a.ms, pitch, unsigned(a.M) - 1u, pitch, (qh * a.splits + sp) * 2, m0, v);
        }
    }
};

// Wave 2Z: the same arithmetic with 16 rows per thread. Wave 2Y is bound by SLM reads: each thread reads 8 KiB of K and V per tile for
// eight rows. Sixteen rows of Q, S and the accumulators do not fit one thread, so the 64 threads of a work-group (one Xe core) take roles:
//   0      16 K threads, one per head: S = Q K for 16 rows, the online softmax, and P and alpha to SLM
//   1, 2   32 V threads, two per head: 64 columns of the accumulators each
//   3      16 stagers: eight K pairs and eight V pairs of a tile, dequantized into the VNNI layouts of Wave 2X
// That reads 4.5 KiB per 8 rows, head and tile instead of 8. The roles form a pipeline with one barrier per tile: while K works on tile t,
// V works on t - 1 and the stagers fill t + 1. At equal splits every sum runs in the order of Wave 2Y: the same bits.
// The role is the slow local index: as the fast one it puts equal roles on one vector engine, 0.55x. Measured on card 0 without effect
// or slower: two tiles per barrier, SLM-only fences, three K loads in flight, a longer prefetch distance. Four K loads spill.
template <bool WIDE = false, int AHEAD = 2, int K_LOADS = 2, int V_LOADS = 4>
struct EsimdGqa16SplitKQ8Roles {
    static constexpr int H_WG = 16, kRoles = 4, BR = 16, BQ = kXmxRows, BK = kXmxKeys, HD = 128, DT = HD / 16, VT = DT / 2;
    static constexpr uint32_t kTile = BK * HD * sizeof(sycl::half), kPart = kTile + 64;     // K or V of one tile, and its flags
    static constexpr uint32_t kMsg = BR * BK * sizeof(sycl::half) + 64;                      // P and alpha of one head
    static constexpr uint32_t kKAt = 0, kVAt = 2 * kPart, kPAt = kVAt + 4 * kPart, kEndAt = kPAt + 2 * H_WG * kMsg;
    static constexpr uint32_t kEndMsg = 128;   // per head: the mass of each row; then NaN rows of either half, and the rows to spoil
    static constexpr uint32_t kSlm = kEndAt + H_WG * kEndMsg;
    static_assert(kSlm <= 128 * 1024 && kTile == 4096);
    static_assert(AHEAD >= 0 && K_LOADS >= 1 && K_LOADS <= DT && V_LOADS >= 1 && VT % V_LOADS == 0);
    GqaXmxQ8ArgsOf<WIDE> a;

    // A group fills a core, so 32 of them fill the card. More splits only add a second wave and partitions to merge: at most 16 up to
    // 16 rows and 8 above. Where that cuts the count of gqa16_xmx_splits the partitions, and so the last bits, differ from Wave 2Y.
    static int fit_splits(const GqaXmxQ8ArgsOf<WIDE>& a) noexcept { return std::min(a.splits, a.M > BR ? 8 : 16); }
    static sycl::nd_range<3> range(const GqaXmxQ8ArgsOf<WIDE>& a) {
        const size_t groups = (size_t(a.M) + BR - 1) / BR;
        return {{groups * kRoles, size_t(a.splits), size_t(a.n_heads)}, {kRoles, 1, H_WG}};
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        using hf = sycl::half;
        constexpr float kNone = -1.0e38f;
        constexpr auto a64 = es::properties{es::alignment<64>};
        constexpr auto a8 = es::properties{es::alignment<8>};
        constexpr auto a4 = es::properties{es::alignment<4>};
        es::slm_init<kSlm>();

        const int rt = int(it.get_group(0)), sp = int(it.get_group(1)), kvh = int(it.get_group(2));
        const int role = int(it.get_local_id(0)), tid = int(it.get_local_id(2));
        const int qh = kvh * H_WG + tid, m0 = rt * BR;
        const bool upper = m0 + BQ < a.M;              // rows 8 .. 15 of the group exist
        const int last_key = a.kv_pos + a.M - 1;
        const size_t kv_row = size_t(a.n_kv_heads);
        const int tiles = a.prefix + gqa16_tail_tiles<WIDE>(a.M), begin = sp * tiles / a.splits, end = (sp + 1) * tiles / a.splits;
        const int n = end - begin;
        const auto first_key = [&](int i) SYCL_ESIMD_FUNCTION { return i >= a.prefix ? a.kv_pos + (i - a.prefix) * BK : a.lo + i * BK; };
        const auto k_buf = [](int t) SYCL_ESIMD_FUNCTION { return kKAt + uint32_t(t & 1) * kPart; };
        const auto v_buf = [](int t) SYCL_ESIMD_FUNCTION { return kVAt + uint32_t(t & 3) * kPart; };
        const auto p_buf = [&](int t) SYCL_ESIMD_FUNCTION { return kPAt + (uint32_t(t & 1) * H_WG + uint32_t(tid)) * kMsg; };
        const uint32_t end_at = kEndAt + uint32_t(tid) * kEndMsg;

        // es::barrier() in divergent control flow is undefined (ESIMD memory.hpp), so the roles branch between the barriers and all 64 threads
        // meet at the same n + 3 of them. The loop is then common too, and what one role keeps over it is live for all: the 4 KiB of Q
        // (role 0) and of the accumulators (roles 1, 2) would not fit side by side. They share `state`:
        //   role 0      state[dt]: columns dt * 16 .. of Q in FP16, rows 0 .. 7, then rows 8 .. 15
        //   role 1, 2   state[dt], state[VT + dt]: columns dt * 16 .. of the half in FP32, rows 0 .. 7 and rows 8 .. 15
        es::simd<float, BQ * 16> state[DT];
        static_assert(DT == 2 * VT);
        es::simd<int32_t, BR> lo;       // roles 0 .. 2: first key of each row
        es::simd<uint32_t, BR> tail;    // rows of the call that it sees
        int lo_last = 0;
        es::simd<float, BR> top, sum;   // role 0: the maximum in units of ln 2, and the mass

        // Roles 0 .. 2
        const auto load_rows = [&]() SYCL_ESIMD_FUNCTION {
            const es::simd<uint32_t, BQ> nibble(0u, 4u);
            uint64_t nibbles = a.depth;
            if constexpr (WIDE) nibbles = rt ? a.depth_hi : a.depth;
            es::simd<uint32_t, BR> d;
            d.template select<BQ, 1>(0) = es::simd<uint32_t, BQ>(uint32_t(nibbles)) >> nibble;
            d.template select<BQ, 1>(BQ) = es::simd<uint32_t, BQ>(uint32_t(nibbles >> 32)) >> nibble;
            d &= 15u;
            if constexpr (WIDE) d += rt ? a.deep : 0u;
            lo = es::max<int32_t>(es::simd<int32_t, BR>(es::simd<int32_t, BR>(d) + a.window), es::simd<int32_t, BR>(0));
            const auto narrow = [&]() SYCL_ESIMD_FUNCTION {
                es::simd<uint64_t, 4> w;
                w[0] = a.see0, w[1] = a.see1, w[2] = a.see2, w[3] = a.see3;
                tail = w.template bit_cast_view<uint16_t>();
            };
            if constexpr (WIDE) {
                if (rt == 0) narrow();
                else {
                    es::simd<uint64_t, 8> w;
                    w[0] = a.wsee0, w[1] = a.wsee1, w[2] = a.wsee2, w[3] = a.wsee3;
                    w[4] = a.wsee4, w[5] = a.wsee5, w[6] = a.wsee6, w[7] = a.wsee7;
                    tail = w.template bit_cast_view<uint32_t>();
                }
            } else narrow();
            lo_last = es::hmax<int32_t>(lo);
        };
        const auto is_whole = [&](int i, int k0) SYCL_ESIMD_FUNCTION { return i < a.prefix && k0 >= lo_last && k0 + BK <= a.kv_pos; };
        const auto see_of = [&](int i, int k0) SYCL_ESIMD_FUNCTION -> es::simd<uint32_t, BR> {   // one bit per key
            if (i >= a.prefix) return (tail >> uint32_t((i - a.prefix) * BK)) & 0xffffu;
            es::simd<int32_t, BR> skip = lo - k0;
            skip = es::min<int32_t>(es::max<int32_t>(skip, es::simd<int32_t, BR>(0)), es::simd<int32_t, BR>(BK));
            es::simd<uint32_t, BR> see = es::simd<uint32_t, BR>(0xffffu) << es::simd<uint32_t, BR>(skip);
            see &= (1u << std::min(BK, a.kv_pos - k0)) - 1u;
            return see;
        };
        const auto bad_keys = [](uint32_t at) SYCL_ESIMD_FUNCTION -> uint32_t {
            return es::reduce<uint32_t>(es::slm_block_load<uint32_t, 8>(at + kTile, es::properties{es::alignment<64>}), std::plus<>{});
        };

        // Role 3
        const bool is_k = tid >= 8;
        const int pair = tid & 7;
        const int8_t* const src = (is_k ? a.K : a.V) + size_t(kvh) * HD;
        const hf* const scales = (is_k ? a.Ksc : a.Vsc) + size_t(kvh) * 4;
        const auto prefetch = [&](int t) SYCL_ESIMD_FUNCTION {
            if (t >= n) return;
            constexpr auto hint = es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>};
            const es::simd<uint32_t, 2> lines(0u, 64u);
            const int k0 = first_key(begin + t) + pair * 2;
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                if (k0 + e < 0 || k0 + e > last_key) continue;
                const size_t row = size_t(k0 + e) * kv_row;
                es::prefetch(reinterpret_cast<const uint32_t*>(src + row * HD), lines, hint);
                es::prefetch(reinterpret_cast<const uint32_t*>(scales + row * 4), es::simd<uint32_t, 1>(0u), hint);
            }
        };
        const auto dequant = [&](int key, es::simd<hf, HD>& y) SYCL_ESIMD_FUNCTION -> uint32_t {
            y = hf(0.0f);
            if (key < 0 || key > last_key) return 0u;
            const size_t row = size_t(key) * kv_row;
            es::simd<int8_t, HD> x = es::block_load<int8_t, HD>(src + row * HD, a64);
            es::simd<hf, 4> sc = es::block_load<hf, 4>(scales + row * 4, a8);
            const es::simd<uint16_t, 4> sbits = sc.template bit_cast_view<uint16_t>();
            if (((sbits & uint16_t(0x7fffu)) >= uint16_t(0x6000u)).any()) [[unlikely]] return 1u;   // 512, Inf, or NaN
            #pragma unroll
            for (int b = 0; b < 4; ++b)
                y.template select<32, 1>(b * 32) =
                    es::convert<hf>(es::simd<int8_t, 32>(x.template select<32, 1>(b * 32))) * hf(sc[b]);
            return 0u;
        };
        const auto stage = [&](int t) SYCL_ESIMD_FUNCTION {
            if (t >= n) return;
            const int k0 = first_key(begin + t) + pair * 2;
            es::simd<hf, HD> y0, y1;
            const uint32_t b0 = dequant(k0, y0), b1 = dequant(k0 + 1, y1);
            const uint32_t to = is_k ? k_buf(t) : v_buf(t);
            // Two bits per pair, shifted to their keys: disjoint, so the readers may add them.
            es::slm_scalar_store<uint32_t>(to + kTile + uint32_t(pair) * 4u, (b0 | (b1 << 1)) << uint32_t(pair * 2));
            if (is_k) {
                const es::simd<uint32_t, 8> k_stride(0u, 64u);
                auto w0 = y0.template bit_cast_view<uint32_t>();
                auto w1 = y1.template bit_cast_view<uint32_t>();
                #pragma unroll
                for (int dt = 0; dt < DT; ++dt) {
                    es::simd<uint32_t, 16> p32;
                    p32.template select<8, 2>(0) = w0.template select<8, 1>(dt * 8);
                    p32.template select<8, 2>(1) = w1.template select<8, 1>(dt * 8);
                    es::slm_scatter<uint64_t, 8>(to + uint32_t(dt) * 512u + uint32_t(pair) * 8u + k_stride, p32.template bit_cast_view<uint64_t>());
                }
            } else {
                #pragma unroll
                for (int dt = 0; dt < DT; ++dt) {
                    es::simd<hf, 32> vnni;
                    vnni.template select<16, 2>(0) = y0.template select<16, 1>(dt * 16);
                    vnni.template select<16, 2>(1) = y1.template select<16, 1>(dt * 16);
                    es::slm_block_store<hf, 32>(to + uint32_t(dt) * 512u + uint32_t(pair) * 64u, vnni, a64);
                }
            }
        };

        // Role 0
        const auto q_rows = [&](int dt, int upper_rows) SYCL_ESIMD_FUNCTION -> es::simd<hf, BQ * 16> {
            return state[dt].template bit_cast_view<hf>().template select<BQ * 16, 1>(upper_rows * BQ * 16);
        };
        const auto load_q = [&]() SYCL_ESIMD_FUNCTION {
            const unsigned q_pitch = unsigned(a.n_heads * HD) * unsigned(sizeof(float)) - 1u;
            #pragma unroll
            for (int dt = 0; dt < DT; ++dt) {
                es::simd<hf, BR * 16> x = hf(0.0f);
                x.template select<BQ * 16, 1>(0) = es::convert<hf>(es::simd<float, BQ * 16>(esx::lsc_load_2d<float, 16, BQ>(
                    a.Q + size_t(qh) * HD, q_pitch, unsigned(a.M) - 1u, q_pitch, dt * 16, m0)));
                if (upper)
                    x.template select<BQ * 16, 1>(BQ * 16) = es::convert<hf>(es::simd<float, BQ * 16>(esx::lsc_load_2d<float, 16, BQ>(
                        a.Q + size_t(qh) * HD, q_pitch, unsigned(a.M) - 1u, q_pitch, dt * 16, m0 + BQ)));
                state[dt] = x.template bit_cast_view<float>();
            }
        };
        const auto qk_step = [&](int t) SYCL_ESIMD_FUNCTION {
            const int i = begin + t, k0 = first_key(i);
            const uint32_t from = k_buf(t);
            es::simd<float, BR * 16> s;
            {
                es::simd<float, BQ * 16> s0 = 0.0f, s1 = 0.0f;
                es::simd<hf, 256> b[K_LOADS];           // a window of loads in flight
                #pragma unroll
                for (int dt = 0; dt < K_LOADS - 1; ++dt) b[dt] = es::slm_block_load<hf, 256>(from + uint32_t(dt) * 512u);
                #pragma unroll
                for (int dt = 0; dt < DT; ++dt) {
                    if (dt + K_LOADS - 1 < DT)
                        b[(dt + K_LOADS - 1) % K_LOADS] = es::slm_block_load<hf, 256>(from + uint32_t(dt + K_LOADS - 1) * 512u);
                    s0 = xmx::dpas<8, BQ, float>(s0, b[dt % K_LOADS], q_rows(dt, 0));
                    if (upper) s1 = xmx::dpas<8, BQ, float>(s1, b[dt % K_LOADS], q_rows(dt, 1));
                }
                s.template select<BQ * 16, 1>(0) = s0;
                s.template select<BQ * 16, 1>(BQ * 16) = s1;
            }
            const uint32_t bad_k = bad_keys(from);
            const bool whole = is_whole(i, k0);
            es::simd<uint32_t, BR> see = 0xffffu;
            if (!whole) see = see_of(i, k0);
            if (bad_k != 0u) [[unlikely]] {
                if (((see & bad_k) != 0u).any()) {
                    #pragma unroll 1
                    for (int k = 0; k < BK && k0 + k <= last_key; ++k) {
                        if (((bad_k >> k) & 1u) == 0u) continue;
                        const size_t row = size_t(k0 + k) * kv_row + size_t(kvh);
                        es::simd<hf, 4> sc = es::block_load<hf, 4>(a.Ksc + row * 4, a8);
                        es::simd<int8_t, HD> x = es::block_load<int8_t, HD>(a.K + row * HD, a64);
                        es::simd<float, BR> dot = 0.0f;
                        #pragma unroll
                        for (int dt = 0; dt < DT; ++dt) {
                            const es::simd<float, 16> y = fp32_row(es::simd<int8_t, 16>(x.template select<16, 1>(dt * 16)), hf(sc[dt >> 1]));
                            es::simd<hf, BQ * 16> q0 = q_rows(dt, 0);
                            #pragma unroll
                            for (int r = 0; r < BQ; ++r) {
                                const es::simd<float, 16> z0 = es::convert<float>(es::simd<hf, 16>(q0.template select<16, 1>(r * 16))) * y;
                                dot[r] += es::reduce<float>(z0, std::plus<>{});
                            }
                            if (upper) {
                                es::simd<hf, BQ * 16> q1 = q_rows(dt, 1);
                                #pragma unroll
                                for (int r = 0; r < BQ; ++r) {
                                    const es::simd<float, 16> z1 = es::convert<float>(es::simd<hf, 16>(q1.template select<16, 1>(r * 16))) * y;
                                    dot[BQ + r] += es::reduce<float>(z1, std::plus<>{});
                                }
                            }
                        }
                        const es::simd_mask<16> here = es::simd<int32_t, 16>(0, 1) == k;
                        #pragma unroll
                        for (int r = 0; r < BR; ++r) {
                            if (r >= BQ && !upper) break;
                            if ((uint32_t(see[r]) >> k) & 1u)
                                s.template select<16, 1>(r * 16).merge(es::simd<float, 16>(float(dot[r])), here);
                        }
                    }
                }
            }

            // Online softmax, 8 rows at a time: rows 8 .. 15 run only when `upper` (0 arithmetic change when upper == true).
            const auto softmax_half = [&]<int R0>(es::simd<float, BQ * 16> sh, std::integral_constant<int, R0>) SYCL_ESIMD_FUNCTION {
                const uint32_t msg = p_buf(t);
                const es::simd<uint32_t, BQ> see_h = see.template select<BQ, 1>(R0);
                sh *= a.scale * kLog2e;
                if (!whole) {
                    #pragma unroll
                    for (int r = 0; r < BQ; ++r)
                        sh.template select<16, 1>(r * 16).merge(kNone, es::unpack_mask<16>(~uint32_t(see_h[r])));
                }
                // A row without a key in this tile keeps its maximum and sum, and P is zero there.
                // std::max(top, x) keeps top for a NaN.
                es::simd<float, BQ> top_h = top.template select<BQ, 1>(R0), sum_h = sum.template select<BQ, 1>(R0);
                es::simd<float, BQ> new_top = fold_rows_half<true>(sh);
                new_top.merge(top_h, !(top_h < new_top));
                #pragma unroll
                for (int r = 0; r < BQ; ++r) sh.template select<16, 1>(r * 16) -= float(new_top[r]);
                sh = es::exp2(sh);
                if (!whole) {
                    #pragma unroll
                    for (int r = 0; r < BQ; ++r)
                        sh.template select<16, 1>(r * 16).merge(0.0f, es::unpack_mask<16>(~uint32_t(see_h[r])));
                }
                const es::simd<float, BQ> mass = fold_rows_half<false>(sh);
                const es::simd<float, BQ> alpha_h = es::exp2(top_h - new_top);
                sum_h = sum_h * alpha_h + mass;
                top.template select<BQ, 1>(R0) = new_top;
                sum.template select<BQ, 1>(R0) = sum_h;
                es::slm_block_store<hf, BQ * 16>(msg + uint32_t(R0) * BK * uint32_t(sizeof(hf)), es::simd<hf, BQ * 16>(es::convert<hf>(sh)), a64);
                es::slm_block_store<float, BQ>(msg + BR * BK * uint32_t(sizeof(hf)) + uint32_t(R0) * uint32_t(sizeof(float)), alpha_h, a4);
                if (t + 1 == n)
                    es::slm_block_store<float, BQ>(end_at + uint32_t(R0) * uint32_t(sizeof(float)), sum_h, a4);
            };
            softmax_half(s.template select<BQ * 16, 1>(0), std::integral_constant<int, 0>{});
            if (upper) softmax_half(s.template select<BQ * 16, 1>(BQ * 16), std::integral_constant<int, BQ>{});
        };

        // Roles 1 and 2
        const int half = role - 1;                      // columns 0 .. 63 or 64 .. 127
        const auto scale_rows = [&](es::simd<float, BR> f) SYCL_ESIMD_FUNCTION {
            #pragma unroll
            for (int r = 0; r < BQ; ++r) {
                const float f0 = f[r];
                #pragma unroll
                for (int dt = 0; dt < VT; ++dt) state[dt].template select<16, 1>(r * 16) *= f0;
            }
            if (upper) {
                #pragma unroll
                for (int r = 0; r < BQ; ++r) {
                    const float f1 = f[BQ + r];
                    #pragma unroll
                    for (int dt = 0; dt < VT; ++dt) state[VT + dt].template select<16, 1>(r * 16) *= f1;
                }
            }
        };
        const auto pv_step = [&](int t) SYCL_ESIMD_FUNCTION {
            const uint32_t from = v_buf(t), msg = p_buf(t);
            es::simd<hf, BR * 16> p = hf(0.0f);
            p.template select<BQ * 16, 1>(0) = es::slm_block_load<hf, BQ * 16>(msg, a64);
            if (upper) p.template select<BQ * 16, 1>(BQ * 16) = es::slm_block_load<hf, BQ * 16>(msg + BQ * BK * uint32_t(sizeof(hf)), a64);
            es::simd<float, BR> alpha = 1.0f;
            alpha.template select<BQ, 1>(0) = es::slm_block_load<float, BQ>(msg + BR * BK * uint32_t(sizeof(hf)), a64);
            if (upper)
                alpha.template select<BQ, 1>(BQ) = es::slm_block_load<float, BQ>(msg + BR * BK * uint32_t(sizeof(hf)) + BQ * uint32_t(sizeof(float)), a4);
            if ((alpha != 1.0f).any()) scale_rows(alpha);   // rare once the largest score is found
            {
                const es::simd<hf, BQ * 16> p0 = p.template select<BQ * 16, 1>(0);
                es::simd<hf, BQ * 16> p1 = hf(0.0f);
                if (upper) p1 = p.template select<BQ * 16, 1>(BQ * 16);
                #pragma unroll
                for (int d0 = 0; d0 < VT; d0 += V_LOADS) {
                    es::simd<hf, 256> b[V_LOADS];
                    #pragma unroll
                    for (int j = 0; j < V_LOADS; ++j) b[j] = es::slm_block_load<hf, 256>(from + uint32_t(half * VT + d0 + j) * 512u);
                    #pragma unroll
                    for (int j = 0; j < V_LOADS; ++j) {
                        state[d0 + j] = xmx::dpas<8, BQ, float>(state[d0 + j], b[j], p0);
                        if (upper) state[VT + d0 + j] = xmx::dpas<8, BQ, float>(state[VT + d0 + j], b[j], p1);
                    }
                }
            }
            const uint32_t bad_v = bad_keys(from);
            if (bad_v != 0u) [[unlikely]] {
                const int i = begin + t, k0 = first_key(i);
                es::simd<uint32_t, BR> see = 0xffffu;
                if (!is_whole(i, k0)) see = see_of(i, k0);
                if (((see & bad_v) != 0u).any()) {
                    #pragma unroll 1
                    for (int k = 0; k < BK && k0 + k <= last_key; ++k) {
                        if ((bad_v >> k) & 1u) {
                            const size_t row = size_t(k0 + k) * kv_row + size_t(kvh);
                            es::simd<hf, 2> sc = es::block_load<hf, 2>(a.Vsc + row * 4 + half * 2, a4);
                            es::simd<int8_t, HD / 2> x = es::block_load<int8_t, HD / 2>(a.V + row * HD + half * (HD / 2), a64);
                            #pragma unroll
                            for (int dt = 0; dt < VT; ++dt) {
                                const es::simd<float, 16> y = fp32_row(es::simd<int8_t, 16>(x.template select<16, 1>(dt * 16)), hf(sc[dt >> 1]));
                                #pragma unroll
                                for (int r = 0; r < BQ; ++r) {
                                    if ((uint32_t(see[r]) >> k) & 1u) state[dt].template select<16, 1>(r * 16) += y * float(hf(p[r * 16]));
                                    if (upper && (uint32_t(see[BQ + r]) >> k) & 1u) state[VT + dt].template select<16, 1>(r * 16) += y * float(hf(p[(BQ + r) * 16]));
                                }
                            }
                        }
                        #pragma unroll
                        for (int r = 0; r < BR; ++r)
                            p.template select<15, 1>(r * 16) = es::simd<hf, 15>(p.template select<15, 1>(r * 16 + 1));
                    }
                }
            }
        };

        if (role == 3) {
            #pragma unroll
            for (int j = 1; j <= AHEAD; ++j) prefetch(j);
            stage(0);
        } else {
            load_rows();
            if (role == 0) {
                load_q();
                top = kNone, sum = 0.0f;
            } else {
                #pragma unroll
                for (int dt = 0; dt < DT; ++dt) state[dt] = 0.0f;
            }
        }
        es::barrier();                                  // 0: the first tile is staged

        #pragma unroll 1
        for (int t = 0; t < n; ++t) {
            // SLM rings: the stagers write K and V of t + 1, K reads K of t and writes P of t, V reads V and P of t - 1. Two slots of K and P
            // and four of V keep them apart.
            if (role == 3) {
                prefetch(t + 1 + AHEAD);
                stage(t + 1);
            } else if (role == 0) {
                qk_step(t);
            } else if (t > 0) {
                pv_step(t - 1);
            }
            es::barrier();                              // 1 .. n
        }

        if (role == 1 || role == 2) {                   // the last tile, and the rows with a NaN
            if (n > 0) pv_step(n - 1);
            if (a.splits == 1) {
                if (n > 0) {
                    es::simd<float, BR> mass = 0.0f;
                    mass.template select<BQ, 1>(0) = es::slm_block_load<float, BQ>(end_at, a64);
                    if (upper) mass.template select<BQ, 1>(BQ) = es::slm_block_load<float, BQ>(end_at + BQ * uint32_t(sizeof(float)), a4);
                    es::simd<float, BR> f = 0.0f;
                    #pragma unroll
                    for (int r = 0; r < BR; ++r) {
                        const float v = mass[r];
                        f[r] = (v != v) ? v : (v > 0.0f ? 1.0f / v : 0.0f);
                    }
                    scale_rows(f);
                }
            } else {
                uint32_t nan_rows = 0u;
                #pragma unroll
                for (int r = 0; r < BQ; ++r) {
                    es::simd_mask<16> nan0 = 0, nan1 = 0;
                    #pragma unroll
                    for (int dt = 0; dt < VT; ++dt) {
                        const es::simd<float, 16> x0 = state[dt].template select<16, 1>(r * 16);
                        nan0 |= x0 != x0;
                    }
                    if (upper) {
                        #pragma unroll
                        for (int dt = 0; dt < VT; ++dt) {
                            const es::simd<float, 16> x1 = state[VT + dt].template select<16, 1>(r * 16);
                            nan1 |= x1 != x1;
                        }
                    }
                    nan_rows |= uint32_t(nan0.any() ? 1u : 0u) << r | uint32_t(nan1.any() ? 1u : 0u) << (BQ + r);
                }
                es::slm_scalar_store<uint32_t>(end_at + 64u + uint32_t(half) * 4u, nan_rows);
            }
        }
        es::barrier();                                  // n + 1: V has added the last tile and reports its NaN rows

        if (role == 0) {
            // GqaSplitKMergeKernel drops a partition without mass: a NaN must leave through a mass of 1 at +Inf, in both halves.
            uint32_t spoil = 0u;
            top *= kLn2;
            if (a.splits > 1) {
                const es::simd<uint32_t, 2> nans = es::slm_block_load<uint32_t, 2>(end_at + 64u, a8);
                const uint32_t nan_acc = uint32_t(nans[0]) | uint32_t(nans[1]);
                spoil = es::pack_mask(es::simd_mask<BR>(sum != sum)) | (es::pack_mask(es::simd_mask<BR>(sum == 0.0f)) & nan_acc);
                if (spoil) [[unlikely]] {
                    const es::simd_mask<BR> rows = es::unpack_mask<BR>(spoil);
                    top.merge(std::numeric_limits<float>::infinity(), rows);
                    sum.merge(1.0f, rows);
                }
            }
            es::slm_scalar_store<uint32_t>(end_at + 72u, spoil);
        }
        es::barrier();                                  // n + 2: the rows to spoil are known

        if (role == 0) {
            if (a.splits > 1) {
                es::simd<float, BR * 2> v;
                v.template select<BR, 2>(0) = top;
                v.template select<BR, 2>(1) = sum;
                const unsigned pitch = unsigned(a.n_heads * 2) * unsigned(sizeof(float)) * unsigned(a.splits) - 1u;
                const es::simd<float, BQ * 2> v0 = v.template select<BQ * 2, 1>(0), v1 = v.template select<BQ * 2, 1>(BQ * 2);
                esx::lsc_store_2d<float, 2, BQ>(a.ms, pitch, unsigned(a.M) - 1u, pitch, (qh * a.splits + sp) * 2, m0, v0);
                if (upper) esx::lsc_store_2d<float, 2, BQ>(a.ms, pitch, unsigned(a.M) - 1u, pitch, (qh * a.splits + sp) * 2, m0 + BQ, v1);
            }
        } else if (role != 3) {
            const uint32_t spoil = es::slm_scalar_load<uint32_t>(end_at + 72u);
            if (spoil) [[unlikely]] {
                const float qnan = std::numeric_limits<float>::quiet_NaN();
                #pragma unroll
                for (int r = 0; r < BQ; ++r) {
                    if ((spoil >> r) & 1u)
                        #pragma unroll
                        for (int dt = 0; dt < VT; ++dt) state[dt].template select<16, 1>(r * 16) = qnan;
                    if (upper && ((spoil >> (BQ + r)) & 1u))
                        #pragma unroll
                        for (int dt = 0; dt < VT; ++dt) state[VT + dt].template select<16, 1>(r * 16) = qnan;
                }
            }
            // As the FP16 kernel. Rows from M on lie outside the surface: nothing is written.
            const unsigned o_pitch = unsigned(a.n_heads * HD) * unsigned(sizeof(float)) * unsigned(a.splits) - 1u;
            float* const o = a.out + size_t(qh * a.splits + sp) * HD + half * (HD / 2);
            #pragma unroll
            for (int dt = 0; dt < VT; ++dt) {
                esx::lsc_store_2d<float, 16, BQ>(o, o_pitch, unsigned(a.M) - 1u, o_pitch, dt * 16, m0, state[dt]);
                if (upper) esx::lsc_store_2d<float, 16, BQ>(o, o_pitch, unsigned(a.M) - 1u, o_pitch, dt * 16, m0 + BQ, state[VT + dt]);
            }
        }
    }

private:
    // hmax or reduce of every row at once: the upper half of a row onto the lower, as they do it, but without 16 chains of latency.
    template <bool MAX>
    static ESIMD_INLINE sycl::ext::intel::esimd::simd<float, BR> fold_rows(sycl::ext::intel::esimd::simd<float, BR * 16> s) SYCL_ESIMD_FUNCTION {
        namespace es = sycl::ext::intel::esimd;
        const auto join = []<int N>(es::simd<float, N> x, es::simd<float, N> y) SYCL_ESIMD_FUNCTION -> es::simd<float, N> {
            if constexpr (MAX) return es::max<float>(x, y);
            else return x + y;
        };
        auto m = s.template bit_cast_view<float, BR, 16>();
        es::simd<float, BR * 8> h8 = join(es::simd<float, BR * 8>(m.template select<BR, 1, 8, 1>(0, 0)), es::simd<float, BR * 8>(m.template select<BR, 1, 8, 1>(0, 8)));
        auto m8 = h8.template bit_cast_view<float, BR, 8>();
        es::simd<float, BR * 4> h4 = join(es::simd<float, BR * 4>(m8.template select<BR, 1, 4, 1>(0, 0)), es::simd<float, BR * 4>(m8.template select<BR, 1, 4, 1>(0, 4)));
        auto m4 = h4.template bit_cast_view<float, BR, 4>();
        es::simd<float, BR * 2> h2 = join(es::simd<float, BR * 2>(m4.template select<BR, 1, 2, 1>(0, 0)), es::simd<float, BR * 2>(m4.template select<BR, 1, 2, 1>(0, 2)));
        return join(es::simd<float, BR>(h2.template select<BR, 2>(0)), es::simd<float, BR>(h2.template select<BR, 2>(1)));
    }
    // The same fold on one 8-row half (BQ rows of 16 keys); row reduction order is identical to fold_rows.
    template <bool MAX>
    static ESIMD_INLINE sycl::ext::intel::esimd::simd<float, BQ> fold_rows_half(sycl::ext::intel::esimd::simd<float, BQ * 16> s) SYCL_ESIMD_FUNCTION {
        namespace es = sycl::ext::intel::esimd;
        const auto join = []<int N>(es::simd<float, N> x, es::simd<float, N> y) SYCL_ESIMD_FUNCTION -> es::simd<float, N> {
            if constexpr (MAX) return es::max<float>(x, y);
            else return x + y;
        };
        auto m = s.template bit_cast_view<float, BQ, 16>();
        es::simd<float, BQ * 8> h8 = join(es::simd<float, BQ * 8>(m.template select<BQ, 1, 8, 1>(0, 0)), es::simd<float, BQ * 8>(m.template select<BQ, 1, 8, 1>(0, 8)));
        auto m8 = h8.template bit_cast_view<float, BQ, 8>();
        es::simd<float, BQ * 4> h4 = join(es::simd<float, BQ * 4>(m8.template select<BQ, 1, 4, 1>(0, 0)), es::simd<float, BQ * 4>(m8.template select<BQ, 1, 4, 1>(0, 4)));
        auto m4 = h4.template bit_cast_view<float, BQ, 4>();
        es::simd<float, BQ * 2> h2 = join(es::simd<float, BQ * 2>(m4.template select<BQ, 1, 2, 1>(0, 0)), es::simd<float, BQ * 2>(m4.template select<BQ, 1, 2, 1>(0, 2)));
        return join(es::simd<float, BQ>(h2.template select<BQ, 2>(0)), es::simd<float, BQ>(h2.template select<BQ, 2>(1)));
    }
    // One block of a key as q8kv does it: FP16 products below a scale of 512, FP32 from there on.
    static ESIMD_INLINE sycl::ext::intel::esimd::simd<float, 16> fp32_row(sycl::ext::intel::esimd::simd<int8_t, 16> x, sycl::half scale) SYCL_ESIMD_FUNCTION {
        namespace es = sycl::ext::intel::esimd;
        const bool safe = (sycl::bit_cast<uint16_t>(scale) & uint16_t(0x7fffu)) < uint16_t(0x6000u);
        if (safe) return es::convert<float>(es::simd<sycl::half, 16>(es::convert<sycl::half>(x) * scale));
        return es::convert<float>(x) * float(scale);
    }
};

// The kernel the graph runs, by test_muse_2k_q8_kv_xmx_gpu.cpp.
inline constexpr int kGqa16Q8Grf = 128, kGqa16Q8Ahead = 1;

// B70_MUSE_GQA16_Q8_S8_V2=0 rolls back to Wave 2P q8s8::tile. Default on.
inline bool gqa16_q8_s8_v2_enabled() noexcept {
    static const bool on = [] {
        const char* const v = std::getenv("B70_MUSE_GQA16_Q8_S8_V2");
        return !v || std::strcmp(v, "0") != 0;
    }();
    return on;
}

// B70_MUSE_GQA16_Q8_SLM=1 (default) selects cooperative FP16 SLM dequant on the Muse H=32, KV=2 shape when V2 is enabled. =0 is the Wave-2U V2 path.
// Setting B70_MUSE_GQA16_Q8_S8_V2=0 overrides SLM and rolls back to Wave-2P q8s8::tile.
inline bool gqa16_q8_slm_enabled() noexcept {
    static const bool on = [] {
        const char* const v = std::getenv("B70_MUSE_GQA16_Q8_SLM");
        return !v || std::strcmp(v, "0") != 0;
    }();
    return on;
}

// B70_MUSE_GQA16_Q8_SLM_TWG=1 (default) shares one AHEAD=2 tile across two row tiles at M=9..32 (T_WG=2 beat T_WG=4 by ~3% at M=32).
// =0 restores Wave-2X T_WG=1/AHEAD=1; B70_MUSE_GQA16_Q8_SLM=0 still bypasses both SLM variants.
inline bool gqa16_q8_slm_twg_enabled() noexcept {
    static const bool on = [] {
        const char* const v = std::getenv("B70_MUSE_GQA16_Q8_SLM_TWG");
        return !v || std::strcmp(v, "0") != 0;
    }();
    return on;
}

// B70_MUSE_GQA16_Q8_SLM_V2=1 (default) runs EsimdGqa16SplitKQ8Roles at M=1..32. =0 restores the kernels of Wave 2Y: T_WG=1 up to 8 rows, 2 above.
// The older switches (S8_V2=0, SLM=0, SLM_TWG=0) keep their meaning and override this one.
inline bool gqa16_q8_slm_v2_enabled() noexcept {
    static const bool on = [] {
        const char* const v = std::getenv("B70_MUSE_GQA16_Q8_SLM_V2");
        return !v || std::strcmp(v, "0") != 0;
    }();
    return on;
}

// True: the records in `gq` took the place of `out`, which was not written.
template <int H_WG, int GRF, int AHEAD = 1, bool WIDE = false>
inline bool submit_gqa16_xmx_q8(sycl::queue& q, GqaXmxQ8ArgsOf<WIDE> a, float* out, GqaSplitKWorkspace& splitk_ws, const GqaGateQuant& gq = {}) {
    const size_t rows = size_t(a.M), heads = size_t(a.n_heads), parts = rows * heads * size_t(a.splits);
    a.out = out;
    a.ms = nullptr;
    if (a.splits > 1) {
        a.out = splitk_ws.ensure(q, parts * kGqa16RowSplitFloats);
        a.ms = a.out + parts * 128;
    }
    prof_emit(q.parallel_for(sycl::nd_range<3>({(rows + kXmxRows - 1) / kXmxRows, size_t(a.splits), heads}, {1, 1, size_t(H_WG)}),
                             EsimdGqa16SplitKQ8<H_WG, GRF, AHEAD, WIDE>{a}));
    if (a.splits > 1) {
        // The merge that gates and rounds knows 32 heads only.
        if (gq.rec && a.n_heads == kXmxHeads &&
            (gq.kq_layout ? try_gqa16_merge_gate_kq_quant(q, a.out, a.ms, a.M, a.splits, gq.gate, gq.rec, gq.cap, gq.kq_p32)
                          : try_gqa16_merge_gate_quant(q, a.out, a.ms, a.M, a.splits, gq))) return true;
        constexpr int kMerge = detail::kGqaSplitkNsg;
        prof_emit(q.parallel_for(sycl::nd_range<1>(rows * heads * 16, kMerge * 16),
                                 detail::GqaSplitKMergeKernel<128>{a.out, a.ms, out, a.n_heads, a.splits}));
    }
    return false;
}
// The same with the S8 kernels: Wave 2T V2 by default (v2=true), or Wave 2P when v2=false / B70_MUSE_GQA16_Q8_S8_V2=0.
template <int H_WG, int GRF, int AHEAD = 1, bool WIDE = false>
inline bool submit_gqa16_xmx_q8_s8(sycl::queue& q, GqaXmxQ8ArgsOf<WIDE> a, float* out, GqaSplitKWorkspace& splitk_ws,
                                   const GqaGateQuant& gq = {}, bool v2 = gqa16_q8_s8_v2_enabled(), bool slm = false) {
    using Roles = EsimdGqa16SplitKQ8Roles<WIDE>;
    const bool roles = v2 && slm && a.n_kv_heads == 2 && gqa16_q8_slm_twg_enabled() && gqa16_q8_slm_v2_enabled();
    if constexpr (H_WG == 16 && GRF == 128 && AHEAD == 1) {
        if (roles) a.splits = Roles::fit_splits(a);   // before the partitions are laid out; the caller's scratch is large enough
    }
    const size_t rows = size_t(a.M), heads = size_t(a.n_heads), parts = rows * heads * size_t(a.splits);
    a.out = out;
    a.ms = nullptr;
    if (a.splits > 1) {
        a.out = splitk_ws.ensure(q, parts * kGqa16RowSplitFloats);
        a.ms = a.out + parts * 128;
    }
    const sycl::nd_range<3> range({(rows + kXmxRows - 1) / kXmxRows, size_t(a.splits), heads}, {1, 1, size_t(H_WG)});
    const auto launch_s8 = [&] {
        if (v2) {
            if (a.n_kv_heads == 2)
                prof_emit(q.parallel_for(range, EsimdGqa16SplitKQ8S8V2<H_WG, GRF, AHEAD, WIDE, 16>{a}));
            else
                prof_emit(q.parallel_for(range, EsimdGqa16SplitKQ8S8V2<H_WG, GRF, AHEAD, WIDE, 0>{a}));
        } else {
            prof_emit(q.parallel_for(range, EsimdGqa16SplitKQ8S8<H_WG, GRF, AHEAD, WIDE>{a}));
        }
    };
    if (v2 && slm && a.n_kv_heads == 2) {
        if constexpr (H_WG == 16 && GRF == 128 && AHEAD == 1) {
            if (!gqa16_q8_slm_twg_enabled()) {
                prof_emit(q.parallel_for(range, EsimdGqa16SplitKQ8Slm<H_WG, GRF, AHEAD, WIDE>{a}));
            } else if (roles) {
                prof_emit(q.parallel_for(Roles::range(a), Roles{a}));
            } else if (a.M <= 8) {
                prof_emit(q.parallel_for(range, EsimdGqa16SplitKQ8Slm<H_WG, GRF, 2, WIDE, 1>{a}));
            } else {
                const size_t row_tiles = (rows + kXmxRows - 1) / kXmxRows;
                const sycl::nd_range<3> shared({((row_tiles + 1) / 2) * 2, size_t(a.splits), heads}, {2, 1, size_t(H_WG)});
                prof_emit(q.parallel_for(shared, EsimdGqa16SplitKQ8Slm<H_WG, GRF, 2, WIDE, 2>{a}));
            }
        } else {
            launch_s8();
        }
    } else {
        launch_s8();
    }
    if (a.splits > 1) {
        // The merge that gates and rounds knows 32 heads only.
        if (gq.rec && a.n_heads == kXmxHeads &&
            (gq.kq_layout ? try_gqa16_merge_gate_kq_quant(q, a.out, a.ms, a.M, a.splits, gq.gate, gq.rec, gq.cap, gq.kq_p32)
                          : try_gqa16_merge_gate_quant(q, a.out, a.ms, a.M, a.splits, gq))) return true;
        constexpr int kMerge = detail::kGqaSplitkNsg;
        prof_emit(q.parallel_for(sycl::nd_range<1>(rows * heads * 16, kMerge * 16),
                                 detail::GqaSplitKMergeKernel<128>{a.out, a.ms, out, a.n_heads, a.splits}));
    }
    return false;
}

struct GqaQ8Cache {
    const int8_t* k;
    const sycl::half* k_sc;
    const int8_t* v;
    const sycl::half* v_sc;
};
// Host checks: gqa16_xmx_prepare for this cache. The scales are read as 8 bytes per key and head.
inline bool gqa16_xmx_q8_ok(const float* Q, const GqaQ8Cache& c, const float* out, int M, int kv_pos, int n_heads, int n_kv_heads,
                            int head_dim, int swa_window) noexcept {
    const auto aligned = [](const void* p, uintptr_t n) { return p && reinterpret_cast<uintptr_t>(p) % n == 0; };
    return aligned(Q, 64) && aligned(c.k, 64) && aligned(c.v, 64) && aligned(out, 64) && aligned(c.k_sc, 8) && aligned(c.v_sc, 8) &&
           M >= 1 && M <= df2::kVerifyTreeMaxRows && kv_pos >= 0 && kv_pos <= (1 << 24) - 64 - M && swa_window >= 0 && head_dim == 128 &&
           (n_kv_heads == 1 || n_kv_heads == 2) && n_heads == n_kv_heads * kXmxRatio;
}
// meta: TreeDeviceMeta up to 16 rows, TreeWideMeta (WIDE) for 17 .. 32; null: linear.
template <bool WIDE, class Meta>
[[nodiscard]] inline bool gqa16_xmx_q8_prepare(GqaXmxQ8ArgsOf<WIDE>& a, const float* Q, const GqaQ8Cache& c, const float* out, int M, int kv_pos,
                                               int n_heads, int n_kv_heads, int head_dim, float scale, int swa_window, const Meta* meta,
                                               int force_splits = 0) noexcept {
    if (!gqa16_xmx_q8_ok(Q, c, out, M, kv_pos, n_heads, n_kv_heads, head_dim, swa_window) || (M > df2::max_rows) != WIDE || force_splits < 0)
        return false;
    GqaXmxArgsOf<WIDE> g{};
    g.M = M, g.kv_pos = kv_pos;
    if (!gqa16_xmx_geometry(g, swa_window, meta)) return false;
    a = {};
    a.Q = Q, a.K = c.k, a.V = c.v, a.Ksc = c.k_sc, a.Vsc = c.v_sc;
    a.M = M, a.kv_pos = kv_pos, a.n_heads = n_heads, a.n_kv_heads = n_kv_heads, a.scale = scale;
    a.lo = g.lo, a.prefix = g.prefix, a.window = g.window, a.depth = g.depth;
    a.see0 = g.see0, a.see1 = g.see1, a.see2 = g.see2, a.see3 = g.see3;
    if constexpr (WIDE) {
        a.depth_hi = g.depth_hi, a.deep = g.deep;
        a.wsee0 = g.wsee0, a.wsee1 = g.wsee1, a.wsee2 = g.wsee2, a.wsee3 = g.wsee3;
        a.wsee4 = g.wsee4, a.wsee5 = g.wsee5, a.wsee6 = g.wsee6, a.wsee7 = g.wsee7;
    }
    const int tiles = a.prefix + gqa16_tail_tiles<WIDE>(M);
    a.splits = force_splits ? force_splits : gqa16_xmx_splits(M, tiles);
    return a.splits <= gqa16_max_splits(M, n_heads) && a.splits <= tiles;
}

// ---------------------------------------------------------------------------------------------------------------------
// Wave 2AO: one row (M = 1) on the S8 path. EsimdGqa16SplitKQ8Roles leaves 15 of its 16 rows empty then. Here the eight rows of a
// DPAS are eight query heads of one K/V head, which read the same keys, so no row is wasted and K and V are read twice per K/V head
// instead of being staged in SLM. No barrier; SLM holds the codes of Q alone, 2 KiB per thread.
//
// A partition is (split, head group). Its partial output and its maximum and sum have the layout of the other kernels:
//   out [head * splits + split][128], ms [head * splits + split][2] = {maximum in natural units, sum}
// and GqaSplitKMergeKernel<128> joins them. A split without a tile has a sum of 0, which the merge skips.
// ---------------------------------------------------------------------------------------------------------------------

// Splits for a history of `keys` keys, a power of two: four to eight tiles of 32 keys each up to 64 splits (65536 keys), then
// 32 to 64 tiles each up to 128 splits (Card-0 ABBA Wave-2AO: 128 beats 256 by 1.56x at 131K and 1.45x at 262K).
// kGqa16M1MaxSplits stays 256 for explicit force_splits sweeps (half of the 8 MiB scratch).
inline constexpr int kGqa16M1MaxSplits = 256;
inline constexpr int gqa16_m1_auto_splits(int keys) noexcept {
    const int tiles = std::max(1, (keys + q8s8::kKeys - 1) / q8s8::kKeys);
    // Card-0 ABBA (Wave-2AO): 128 splits beats 256 by 1.56x at 131K (259.7 vs 403.7 us) and 1.45x at 262K (465.7 vs 676.7 us).
    const int want = std::max(std::min(tiles / 4, 64), std::min(tiles / 32, 128));
    return int(std::bit_floor(unsigned(std::max(1, want))));
}
static_assert(gqa16_m1_auto_splits(1) == 1 && gqa16_m1_auto_splits(2048) == 16 && gqa16_m1_auto_splits(65536) == 64 &&
              gqa16_m1_auto_splits(131072) == 128 && gqa16_m1_auto_splits(262144) == 128 && gqa16_m1_auto_splits(1 << 20) == 128);
static_assert(size_t(kGqa16M1MaxSplits) * kXmxHeads * kGqa16RowSplitFloats <= detail::kGqaSplitkRowCapFloats);

// One partition of one row for eight query heads. q8: their row of Q, 8 x 128. out, ms: the slot of the first of them; the next head
// is `splits` slots on. ms null: the only partition, `out` gets the result itself. fetch(k0) prefetches the tile that starts at k0 or
// does nothing beyond the partition's end; tile(run, q_step, slm, see, k0) adds one.
template <int AHEAD, class Fetch, class Tile>
ESIMD_INLINE void gqa16_m1_partition(const float* q8, float* out, float* ms, int splits, int sp, int lo, int kv_pos, float scale, uint32_t slm,
                                     const Fetch& fetch, const Tile& tile) SYCL_ESIMD_FUNCTION {
    namespace es = sycl::ext::intel::esimd;
    namespace esx = sycl::ext::intel::experimental::esimd;
    constexpr int HD = 128, BQ = 8, BK = q8s8::kKeys, DT = HD / 16;
    const int tiles = (kv_pos + 1 - lo + BK - 1) / BK;
    const int begin = int(int64_t(sp) * tiles / splits), end = int(int64_t(sp + 1) * tiles / splits);

    q8s8::Run run;
    #pragma unroll
    for (int dt = 0; dt < DT; ++dt) run.acc[dt] = 0.0f;
    run.top = q8s8::kNone, run.sum = 0.0f;
    if (begin < end) {
        #pragma unroll
        for (int i = 0; i < AHEAD; ++i)
            if (begin + i < end) fetch(lo + (begin + i) * BK);
        const q8s8::QSteps q_step = q8s8::store_q(q8, unsigned(HD * sizeof(float)) - 1u, unsigned(BQ) - 1u, 0, slm, scale * kLog2e);
        #pragma unroll 1
        for (int i = begin; i < end; ++i) {
            if (AHEAD > 0 && i + AHEAD < end) fetch(lo + (i + AHEAD) * BK);
            const int k0 = lo + i * BK, left = kv_pos + 1 - k0;    // all rows see the same keys, and all of them but for the last tile
            const es::simd<uint32_t, BQ> see = left >= BK ? 0xffffffffu : (1u << left) - 1u;
            tile(run, q_step, slm, see, k0);
        }
    }

    const unsigned o_pitch = unsigned(HD * sizeof(float)) * unsigned(splits) - 1u;
    if (!ms) q8s8::normalize(run);
    else {
        // As in EsimdGqa16SplitKQ8S8V2: the merge drops a sum that is NaN, so the row leaves with a sum of 1 at +Inf.
        const es::simd_mask<BQ> bad = run.sum != run.sum;
        es::simd<float, BQ> top = run.top * kLn2;
        if (bad.any()) [[unlikely]] {
            top.merge(std::numeric_limits<float>::infinity(), bad);
            run.sum.merge(1.0f, bad);
            #pragma unroll
            for (int r = 0; r < BQ; ++r)
                if (bad[r])
                    #pragma unroll
                    for (int dt = 0; dt < DT; ++dt) run.acc[dt].template select<16, 1>(r * 16) = std::numeric_limits<float>::quiet_NaN();
        }
        // Rows of ms are 8 * splits bytes apart, too few for a 2D block at small counts.
        es::simd<float, BQ * 2> v;
        v.template select<BQ, 1>(0) = top;
        v.template select<BQ, 1>(BQ) = run.sum;
        const es::simd<uint32_t, BQ> at(0u, uint32_t(splits) * uint32_t(2 * sizeof(float)));
        es::scatter<float, BQ * 2, 2>(ms, at, v);
    }
    #pragma unroll
    for (int dt = 0; dt < DT; ++dt)
        esx::lsc_store_2d<float, 16, BQ>(out, o_pitch, unsigned(BQ) - 1u, o_pitch, dt * 16, 0, run.acc[dt]);
}

// M = 1, two K/V heads of 16 query heads, no tree. Arguments as gqa16_xmx_q8_prepare<false> fills them, with any `splits` whose
// partitions fit the scratch (kGqa16M1MaxSplits, or more tiles than splits: the rest are empty). `lo`, `prefix`, `depth` and `see*` are
// not read: the keys are max(0, window) .. kv_pos. splits == 1: `out` is the output and `ms` null.
// Work-group: eight threads, four splits of two head groups; 16 KiB of SLM. The two threads of a split share its keys in the L1.
template <int AHEAD = 1>
struct EsimdGqa16M1S8Kernel {
    static constexpr int kWg = 8, kWgSplits = 4, kHeadGroups = 2, BQ = 8, BK = q8s8::kKeys, HD = 128;
    static constexpr uint32_t kSlm = kWg * q8s8::kThreadSlm;
    static_assert(kSlm <= 32768 && AHEAD >= 0 && AHEAD <= 4 && kXmxRatio == kHeadGroups * BQ);
    GqaXmxQ8Args a;

    static sycl::nd_range<3> range(const GqaXmxQ8Args& a) {
        return {{size_t(a.n_kv_heads), size_t((a.splits + kWgSplits - 1) / kWgSplits), size_t(kWg)}, {1, 1, size_t(kWg)}};
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        es::slm_init<kSlm>();
        const int kvh = int(it.get_group(0)), tid = int(it.get_local_id(2)), hg = tid & 1;
        const int sp = int(it.get_group(1)) * kWgSplits + (tid >> 1);
        if (sp >= a.splits || a.n_kv_heads != 2) return;
        const size_t h0 = size_t(kvh * kXmxRatio + hg * BQ), slot = h0 * size_t(a.splits) + size_t(sp);

        const q8s8::Cache c{reinterpret_cast<const uint32_t*>(a.K + size_t(kvh) * HD), a.V + size_t(kvh) * HD, a.Ksc + size_t(kvh) * 4,
                            a.Vsc + size_t(kvh) * 4, unsigned(2 * HD) - 1u, 16u, a.kv_pos};
        // One thread of a pair brings K and its scales, the other V and its scales.
        const auto fetch = [&](int k0) __attribute__((always_inline)) SYCL_ESIMD_FUNCTION {
            const auto* base = hg ? reinterpret_cast<const uint32_t*>(c.v) : c.k;
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                esx::lsc_prefetch_2d<uint32_t, 16, BK, 1, esx::cache_hint::cached, esx::cache_hint::cached>(
                    base, c.pitch, unsigned(c.last), c.pitch, j * 16, k0);
            if (k0 + BK > c.last) return;                      // else 512 bytes of scales, whose last line may run past the cache
            const auto* p = reinterpret_cast<const uint8_t*>(hg ? c.v_sc : c.k_sc) + size_t(k0) * 16u;
            es::prefetch(reinterpret_cast<const uint32_t*>(p), es::simd<uint32_t, 8>(0u, 64u),
                         es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>});
        };
        const auto tile = [&](q8s8::Run& run, const q8s8::QSteps& q_step, uint32_t slm, const es::simd<uint32_t, BQ>& see, int k0)
                              __attribute__((always_inline)) SYCL_ESIMD_FUNCTION {
            q8s8v2::tile<16, q8s8v2::kFold>(run, q_step, slm, c, see, k0);
        };
        gqa16_m1_partition<AHEAD>(a.Q + h0 * HD, a.out + slot * HD, a.ms ? a.ms + slot * 2 : nullptr, a.splits, sp, std::max(0, a.window),
                                  a.kv_pos, a.scale, uint32_t(tid) * q8s8::kThreadSlm, fetch, tile);
    }
};

// B70_MUSE_GQA16_M1_FAST=1 (default) runs one-row Q8_0 steps on EsimdGqa16M1S8Kernel. =0: EsimdGqa16SplitKQ8Roles, as before Wave 2AO.
inline bool gqa16_m1_fast_enabled() noexcept {
    static const bool on = [] {
        const char* const v = std::getenv("B70_MUSE_GQA16_M1_FAST");
        return !v || !*v || std::strcmp(v, "0") != 0;
    }();
    return on;
}

// One-row Q8_0 attention, linear history: Q [n_heads, 128], out [n_heads, 128], both 64-byte aligned like c.k and c.v; the scales 8.
// The keys are 0 .. kv_pos, or the last swa_window of them. Needs an in-order queue, n_kv_heads == 2, n_heads == 32, head_dim == 128.
// force_splits: 0 takes gqa16_m1_auto_splits, else 1 .. kGqa16M1MaxSplits (more than there are tiles of 32 keys leaves some empty).
// Up to two launches (the partitions and GqaSplitKMergeKernel<128>), not waited for. False: nothing was submitted.
// Reads no environment: the callers decide by gqa16_m1_fast_enabled().
[[nodiscard]] inline bool try_launch_gqa16_m1_s8(sycl::queue& q, GqaSplitKWorkspace& splitk_ws, const float* Q, const GqaQ8Cache& c, float* out, int kv_pos, int n_heads,
                                                 int n_kv_heads, int head_dim, float scale, int swa_window, int force_splits = 0) {
    GqaXmxQ8Args a;
    if (!q.is_in_order() || n_kv_heads != 2 || force_splits < 0 || force_splits > kGqa16M1MaxSplits ||
        !gqa16_xmx_q8_prepare<false>(a, Q, c, out, 1, kv_pos, n_heads, n_kv_heads, head_dim, scale, swa_window,
                                     static_cast<const TreeDeviceMeta*>(nullptr)))
        return false;
    a.splits = force_splits ? force_splits : gqa16_m1_auto_splits(kv_pos + 1 - std::max(0, a.window));
    a.out = out, a.ms = nullptr;
    const size_t parts = size_t(n_heads) * size_t(a.splits);
    if (a.splits > 1) {
        a.out = splitk_ws.ensure(q, parts * kGqa16RowSplitFloats);
        if (!a.out || (reinterpret_cast<uintptr_t>(a.out) & 63u) != 0) return false;
        a.ms = a.out + parts * 128;
    }
    using Kernel = EsimdGqa16M1S8Kernel<>;
    prof_emit(q.parallel_for(Kernel::range(a), Kernel{a}));
    if (a.splits > 1)
        prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(n_heads) * 16, size_t(detail::kGqaSplitkNsg) * 16),
                                 detail::GqaSplitKMergeKernel<128>{a.out, a.ms, out, n_heads, a.splits}));
    return true;
}

// False: nothing was submitted, take try_launch_muse_gqa16<true>. Above 16 rows there is no other path. gq and merged as above.
// use_s8_dpas: the S8 kernel (V2 of Wave 2U by default, B70_MUSE_GQA16_Q8_S8_V2=0 for Wave 2P), else that of Wave 2K.
// m1_fast: one linear row takes try_launch_gqa16_m1_s8 where EsimdGqa16SplitKQ8Roles would run. The older switches still win.
template <bool WIDE, class Meta>
[[nodiscard]] inline bool try_launch_gqa16_xmx_q8_as(sycl::queue& q, GqaSplitKWorkspace& splitk_ws, const float* Q, const GqaQ8Cache& c, float* out, int M, int kv_pos,
                                                     int n_heads, int n_kv_heads, int head_dim, float scale, int swa_window, const Meta* meta,
                                                     const GqaGateQuant& gq, bool* merged, bool use_s8_dpas = false, bool m1_fast = false) {
    if constexpr (!WIDE) {
        if (m1_fast && use_s8_dpas && M == 1 && !meta && n_kv_heads == 2 && detail::gqa_splitk_enabled() && gqa16_q8_s8_v2_enabled() &&
            gqa16_q8_slm_enabled() && gqa16_q8_slm_twg_enabled() && gqa16_q8_slm_v2_enabled() &&
            try_launch_gqa16_m1_s8(q, splitk_ws, Q, c, out, kv_pos, n_heads, n_kv_heads, head_dim, scale, swa_window)) {
            if (merged) *merged = false;                       // the merge that gates takes two rows or more
            return true;
        }
    }
    GqaXmxQ8ArgsOf<WIDE> a;
    if (!detail::gqa_splitk_enabled() || !q.is_in_order() ||
        !gqa16_xmx_q8_prepare<WIDE>(a, Q, c, out, M, kv_pos, n_heads, n_kv_heads, head_dim, scale, swa_window, meta))
        return false;
    float* scratch = nullptr;
    if (a.splits > 1) {
        scratch = splitk_ws.ensure(q, size_t(M) * size_t(n_heads) * size_t(a.splits) * kGqa16RowSplitFloats);
        if (!scratch || (reinterpret_cast<uintptr_t>(scratch) & 63u) != 0) return false;
    }
    const GqaGateQuant records_to = merged ? gq : GqaGateQuant{};
    const bool records = use_s8_dpas ? submit_gqa16_xmx_q8_s8<16, kGqa16Q8Grf, kGqa16Q8Ahead, WIDE>(
                                           q, a, out, splitk_ws, records_to, gqa16_q8_s8_v2_enabled(), gqa16_q8_slm_enabled())
                                     : submit_gqa16_xmx_q8<16, kGqa16Q8Grf, kGqa16Q8Ahead, WIDE>(q, a, out, splitk_ws, records_to);
    if (merged) *merged = records;
    return true;
}
[[nodiscard]] inline bool try_launch_muse_gqa16_xmx_q8(sycl::queue& q, GqaSplitKWorkspace& splitk_ws, const float* Q, const GqaQ8Cache& c, float* out, int M, int kv_pos,
                                                       int n_heads, int n_kv_heads, int head_dim, float scale, int swa_window,
                                                       const TreeDeviceMeta* meta, const GqaGateQuant& gq = {}, bool* merged = nullptr,
                                                       bool use_s8_dpas = false, bool m1_fast = false) {
    return try_launch_gqa16_xmx_q8_as<false>(q, splitk_ws, Q, c, out, M, kv_pos, n_heads, n_kv_heads, head_dim, scale, swa_window, meta, gq, merged, use_s8_dpas,
                                             m1_fast);
}
// 17 .. 32 rows; meta null: linear.
[[nodiscard]] inline bool try_launch_muse_gqa16_xmx_q8_wide(sycl::queue& q, GqaSplitKWorkspace& splitk_ws, const float* Q, const GqaQ8Cache& c, float* out, int M, int kv_pos,
                                                            int n_heads, int n_kv_heads, int head_dim, float scale, int swa_window,
                                                            const TreeWideMeta* meta, const GqaGateQuant& gq = {}, bool* merged = nullptr,
                                                            bool use_s8_dpas = false) {
    return try_launch_gqa16_xmx_q8_as<true>(q, splitk_ws, Q, c, out, M, kv_pos, n_heads, n_kv_heads, head_dim, scale, swa_window, meta, gq, merged, use_s8_dpas);
}

} // namespace b70::muse
#endif
