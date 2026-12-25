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
#include "muse_glimmer_tree.hpp"
#include "xe2_gqa_splitk.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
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
inline void submit_gqa16(sycl::queue& q, const MuseTreeAttention& a, float* out, int rows, int splits, int wide_splits) {
    const size_t heads = size_t(rows) * a.n_heads, parts = heads * splits;
    float* po = detail::gqa_splitk_scratch_pool().acquire(q, parts * kGqa16RowSplitFloats);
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
    sycl::queue& q, const float* Q, const sycl::half* k_f16, const sycl::half* v_f16,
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
            if (a.gqa_ratio == 16) submit_gqa16<Q8_KV, TREE, 16>(q, sub, sub_out, rows, splits, wide);
            else submit_gqa16<Q8_KV, TREE, 8>(q, sub, sub_out, rows, splits, wide);
        };
        if (meta) submit.template operator()<true>();
        else submit.template operator()<false>();
    }
    if (short_mask) launch_muse_gqa_tree_short<Q8_KV>(q, a, out, M, short_mask);
    return true;
}

} // namespace b70::muse
#endif
