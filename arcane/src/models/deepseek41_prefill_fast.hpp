#pragma once
// DeepSeek-V4.1-Flash model-local prefill & exact decode helpers (Wave-20H).
// Included ONLY from deepseek41_graph.hpp (mla_moe_tu.cpp).

#include "dsv41_ep.hpp"
#ifndef B70_SHARED_HOST_ONLY
#include "deepseek41_moe_hits.hpp"
#include "device.hpp"
#include "dispatch_m.hpp"
#include "xe2_dsv41_attn.hpp"
#include "xe2_gemv.hpp"
#endif

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace b70::dsv41_fast {

inline constexpr int kMaxGlobalHits = 256 * 6;
inline constexpr int kMaxGlobalLocalExperts = 64;
inline constexpr int kMaxGlobalSlices = 128;  // ceil(1536 / 36) = 43, extra room for bucket transitions
inline constexpr int kSliceHitCap = 36;       // matches kDsv41HitPackMax

struct Dsv41GlobalSlice {
    int n_hits = 0;
    uint16_t token_idx[kSliceHitCap]{};
    uint16_t local_expert[kSliceHitCap]{};
    float weight[kSliceHitCap]{};
    uint16_t out_slots[kSliceHitCap]{};

#ifndef B70_SHARED_HOST_ONLY
    Dsv41HitPack36 to_hit_pack() const {
        Dsv41HitPack36 p{};
        for (int i = 0; i < n_hits; ++i) {
            p.token_idx[i] = token_idx[i];
            p.local_expert[i] = local_expert[i];
            p.weight[i] = weight[i];
        }
        return p;
    }
#endif
};

struct Dsv41GlobalGroupedPlan {
    int total_hits = 0;
    int n_slices = 0;
    std::array<Dsv41GlobalSlice, kMaxGlobalSlices> slices{};
};

// Group all routed hits across a rank's chunk by local_expert into homogeneous length-[4,3,2,1]
// slices of <= 36 hits without splitting any group. Preserves each hit's original global out_slot
// so routed-MoE outputs remain bit-identical to sequential M=1 dot accumulation.
inline bool build_global_grouped_moe_plan(
    const dsv41_ep::EpRankHit* hits,
    int n_hits,
    int M,
    int n_local_experts,
    Dsv41GlobalGroupedPlan& plan
) {
    if (!hits || n_hits < 1 || n_hits > kMaxGlobalHits || M < 1 ||
        M > int(std::numeric_limits<uint16_t>::max()) || n_local_experts < 1 ||
        n_local_experts > kMaxGlobalLocalExperts) {
        return false;
    }

    std::array<int, kMaxGlobalLocalExperts> exp_head{};
    std::array<int, kMaxGlobalHits> exp_next{};
    exp_head.fill(-1);
    for (int j = n_hits - 1; j >= 0; --j) {
        const auto& h = hits[j];
        if (h.local_expert < 0 || h.local_expert >= n_local_experts || h.token_idx < 0 || h.token_idx >= M) {
            return false;
        }
        exp_next[size_t(j)] = exp_head[size_t(h.local_expert)];
        exp_head[size_t(h.local_expert)] = j;
    }

    struct GroupDesc {
        uint16_t local_expert;
        uint8_t len;
        std::array<int32_t, 4> orig_slots;
    };
    std::array<GroupDesc, kMaxGlobalHits> groups{};
    std::array<int, 5> bucket_head{};
    std::array<int, 5> bucket_tail{};
    std::array<int, kMaxGlobalHits> bucket_next{};
    bucket_head.fill(-1);
    bucket_tail.fill(-1);
    bucket_next.fill(-1);

    int n_groups = 0;
    for (int le = 0; le < n_local_experts; ++le) {
        int j = exp_head[size_t(le)];
        while (j != -1) {
            GroupDesc g{};
            g.local_expert = uint16_t(le);
            int cnt = 0;
            while (j != -1 && cnt < 4) {
                g.orig_slots[size_t(cnt++)] = j;
                j = exp_next[size_t(j)];
            }
            g.len = uint8_t(cnt);
            const int gid = n_groups++;
            groups[size_t(gid)] = g;
            if (bucket_head[size_t(cnt)] == -1) {
                bucket_head[size_t(cnt)] = gid;
                bucket_tail[size_t(cnt)] = gid;
            } else {
                bucket_next[size_t(bucket_tail[size_t(cnt)])] = gid;
                bucket_tail[size_t(cnt)] = gid;
            }
        }
    }

    auto pop_fitting = [&](int max_len) -> int {
        for (int l = std::min(4, max_len); l >= 1; --l) {
            const int gid = bucket_head[size_t(l)];
            if (gid != -1) {
                bucket_head[size_t(l)] = bucket_next[size_t(gid)];
                if (bucket_head[size_t(l)] == -1) bucket_tail[size_t(l)] = -1;
                return gid;
            }
        }
        return -1;
    };

    plan.total_hits = n_hits;
    plan.n_slices = 0;
    int placed = 0;
    while (placed < n_hits) {
        if (plan.n_slices >= kMaxGlobalSlices) return false;
        Dsv41GlobalSlice& sl = plan.slices[size_t(plan.n_slices++)];
        sl.n_hits = 0;
        while (sl.n_hits < kSliceHitCap) {
            const int rem = kSliceHitCap - sl.n_hits;
            const int gid = pop_fitting(rem);
            if (gid < 0) break;
            const GroupDesc& g = groups[size_t(gid)];
            for (int c = 0; c < int(g.len); ++c) {
                const int j = g.orig_slots[size_t(c)];
                const auto& h = hits[j];
                const int sidx = sl.n_hits++;
                sl.token_idx[sidx] = uint16_t(h.token_idx);
                sl.local_expert[sidx] = uint16_t(h.local_expert);
                sl.weight[sidx] = h.weight;
                sl.out_slots[sidx] = uint16_t(j);
                ++placed;
            }
        }
        if (sl.n_hits == 0) return false;
    }
    return placed == n_hits;
}

#ifndef B70_SHARED_HOST_ONLY

struct Dsv41DeinterleaveWoAInKernel {
    const float* src;
    float* dst;
    int M;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        constexpr size_t kGroupInVec4 = dsv41_attn::kHeads * dsv41_attn::kHeadDim / dsv41_attn::kOGroups / 4; // 1024
        constexpr size_t kRowVec4 = size_t(dsv41_attn::kOGroups) * kGroupInVec4;                           // 8192
        const size_t tid = it.get_global_linear_id();
        const size_t total = size_t(M) * kRowVec4;
        if (tid >= total) return;
        const size_t m = tid / kRowVec4;
        const size_t rem = tid % kRowVec4;
        const size_t g = rem / kGroupInVec4;
        const size_t d4 = rem % kGroupInVec4;
        const size_t dst_idx = (g * size_t(M) + m) * kGroupInVec4 + d4;
        *reinterpret_cast<sycl::float4*>(dst + dst_idx * 4u) = *reinterpret_cast<const sycl::float4*>(src + tid * 4u);
    }
};

struct Dsv41InterleaveWoAOutKernel {
    const float* src;
    float* dst;
    int M;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        constexpr size_t kOLoraVec4 = dsv41_attn::kOLora / 4;                  // 256
        constexpr size_t kGroups = dsv41_attn::kOGroups;                        // 8
        const size_t group_stride = size_t(M) * kOLoraVec4;
        const size_t total = kGroups * group_stride;
        const size_t tid = it.get_global_linear_id();
        if (tid >= total) return;
        const size_t g = tid / group_stride;
        const size_t rem = tid % group_stride;
        const size_t m = rem / kOLoraVec4;
        const size_t d4 = rem % kOLoraVec4;
        const size_t dst_idx = (m * kGroups + g) * kOLoraVec4 + d4;
        *reinterpret_cast<sycl::float4*>(dst + dst_idx * 4u) = *reinterpret_cast<const sycl::float4*>(src + tid * 4u);
    }
};

inline void check_wo_a_buffers(sycl::queue& q, const float* a, const float* b, size_t floats) {
    if (!q.is_in_order()) throw std::invalid_argument("DSV41 wo_a layout requires an in-order queue");
    if (!a || !b || ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)) & 15u) != 0)
        throw std::invalid_argument("DSV41 wo_a layout requires 16-byte aligned non-null pointers");
    const size_t bytes = floats * sizeof(float);
    const uintptr_t pa = reinterpret_cast<uintptr_t>(a);
    const uintptr_t pb = reinterpret_cast<uintptr_t>(b);
    if (pa < pb + bytes && pb < pa + bytes)
        throw std::invalid_argument("DSV41 wo_a layout buffers overlap");
}

inline void launch_dsv41_deinterleave_wo_a_in(sycl::queue& q, const float* attn, float* out_groups, int M) {
    if (M < 1) throw std::invalid_argument("DSV41 invalid M for wo_a deinterleave");
    constexpr size_t kRowFloats = dsv41_attn::kHeads * dsv41_attn::kHeadDim; // 32768
    const size_t floats = size_t(M) * kRowFloats;
    check_wo_a_buffers(q, attn, out_groups, floats);
    const size_t total_vec = floats / 4u;
    constexpr size_t wg = 256u;
    const size_t glob = ((total_vec + wg - 1u) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), Dsv41DeinterleaveWoAInKernel{attn, out_groups, M}));
}

inline void launch_dsv41_interleave_wo_a_out(sycl::queue& q, const float* in_groups, float* cat, int M) {
    if (M < 1) throw std::invalid_argument("DSV41 invalid M for wo_a interleave");
    constexpr size_t kCatFloats = dsv41_attn::kOGroups * dsv41_attn::kOLora; // 8192
    const size_t floats = size_t(M) * kCatFloats;
    check_wo_a_buffers(q, in_groups, cat, floats);
    const size_t total_vec = floats / 4u;
    constexpr size_t wg = 256u;
    const size_t glob = ((total_vec + wg - 1u) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), Dsv41InterleaveWoAOutKernel{in_groups, cat, M}));
}

// 0-ULP row-invariant multi-row Q8_0 / Q5_K K-parallel projection (up to 32 rows per weight pass).
// Every row accumulates identically to M=1 launch_gemv_kpar_typed<WT, 8, 1>.
inline bool launch_lossless_q8_0_m32_exact(
    sycl::queue& q,
    uint32_t wtype,
    const uint8_t* W,
    const float* X,
    float* Y,
    int N,
    int K,
    int M
) {
#ifdef B70_XE_LPG
    (void)q; (void)wtype; (void)W; (void)X; (void)Y; (void)N; (void)K; (void)M;
    return false;
#else
    if (::b70::verify_mode_on() || ::b70::verify_chunk_width() < ::b70::kVerifyChunkMax ||
        !q.is_in_order() || M <= 8 || N <= 0 || K <= 0 || (K % 32) != 0 || !W || !X || !Y ||
        (reinterpret_cast<uintptr_t>(W) & 1u) != 0u ||
        ((reinterpret_cast<uintptr_t>(X) | reinterpret_cast<uintptr_t>(Y)) & 15u) != 0) {
        return false;
    }
    if (wtype != GGML_Q8_0) return false;
    const size_t max_int_threads = size_t(std::numeric_limits<int>::max());
    if (size_t(N) > max_int_threads / 256u) return false;
    const size_t m_sz = size_t(M);
    const size_t k_sz = size_t(K);
    const size_t n_sz = size_t(N);
    if (m_sz > std::numeric_limits<size_t>::max() / (std::max(k_sz, n_sz) * sizeof(float))) return false;
    const size_t x_bytes = m_sz * k_sz * sizeof(float);
    const size_t y_bytes = m_sz * n_sz * sizeof(float);
    const uintptr_t px = reinterpret_cast<uintptr_t>(X);
    const uintptr_t py = reinterpret_cast<uintptr_t>(Y);
    if (px <= std::numeric_limits<uintptr_t>::max() - x_bytes &&
        py <= std::numeric_limits<uintptr_t>::max() - y_bytes &&
        px < py + y_bytes && py < px + x_bytes) {
        return false;
    }
    const bool use_kpar = (N <= 512 && K >= 512);
    int off = 0;
    while (off < M) {
        const int rem = M - off;
        const int chunk = (rem >= 32) ? 32 : ((rem >= 16) ? 16 : ((rem >= 8) ? 8 : rem));
        const float* xc = X + size_t(off) * size_t(K);
        float* yc = Y + size_t(off) * size_t(N);
        if (use_kpar) {
            auto run_kpar = [&](auto sg_tag) {
                constexpr int SG = decltype(sg_tag)::value;
                if (chunk == 32)      launch_gemv_kpar_typed<GGML_Q8_0, SG, 32>(q, W, xc, yc, N, K, nullptr, false);
                else if (chunk == 16) launch_gemv_kpar_typed<GGML_Q8_0, SG, 16>(q, W, xc, yc, N, K, nullptr, false);
                else if (chunk == 8)  launch_gemv_kpar_typed<GGML_Q8_0, SG, 8>(q, W, xc, yc, N, K, nullptr, false);
                else if (chunk == 7)  launch_gemv_kpar_typed<GGML_Q8_0, SG, 7>(q, W, xc, yc, N, K, nullptr, false);
                else if (chunk == 6)  launch_gemv_kpar_typed<GGML_Q8_0, SG, 6>(q, W, xc, yc, N, K, nullptr, false);
                else if (chunk == 5)  launch_gemv_kpar_typed<GGML_Q8_0, SG, 5>(q, W, xc, yc, N, K, nullptr, false);
                else if (chunk == 4)  launch_gemv_kpar_typed<GGML_Q8_0, SG, 4>(q, W, xc, yc, N, K, nullptr, false);
                else if (chunk == 3)  launch_gemv_kpar_typed<GGML_Q8_0, SG, 3>(q, W, xc, yc, N, K, nullptr, false);
                else if (chunk == 2)  launch_gemv_kpar_typed<GGML_Q8_0, SG, 2>(q, W, xc, yc, N, K, nullptr, false);
                else                  launch_gemv_kpar_typed<GGML_Q8_0, SG, 1>(q, W, xc, yc, N, K, nullptr, false);
            };
            if (N <= 128) run_kpar(std::integral_constant<int, 16>{});
            else          run_kpar(std::integral_constant<int, 8>{});
        } else {
            if (chunk == 32)      dispatch_gemv_mr<GGML_Q8_0, 32>(q, W, xc, yc, N, K, nullptr, false);
            else if (chunk == 16) dispatch_gemv_mr<GGML_Q8_0, 16>(q, W, xc, yc, N, K, nullptr, false);
            else if (chunk == 8)  dispatch_gemv_mr<GGML_Q8_0, 8>(q, W, xc, yc, N, K, nullptr, false);
            else if (chunk == 7)  dispatch_gemv_mr<GGML_Q8_0, 7>(q, W, xc, yc, N, K, nullptr, false);
            else if (chunk == 6)  dispatch_gemv_mr<GGML_Q8_0, 6>(q, W, xc, yc, N, K, nullptr, false);
            else if (chunk == 5)  dispatch_gemv_mr<GGML_Q8_0, 5>(q, W, xc, yc, N, K, nullptr, false);
            else if (chunk == 4)  dispatch_gemv_mr<GGML_Q8_0, 4>(q, W, xc, yc, N, K, nullptr, false);
            else if (chunk == 3)  dispatch_gemv_mr<GGML_Q8_0, 3>(q, W, xc, yc, N, K, nullptr, false);
            else if (chunk == 2)  dispatch_gemv_mr<GGML_Q8_0, 2>(q, W, xc, yc, N, K, nullptr, false);
            else                  dispatch_gemv_mr<GGML_Q8_0, 1>(q, W, xc, yc, N, K, nullptr, false);
        }
        off += chunk;
    }
    return true;
#endif
}

#endif // B70_SHARED_HOST_ONLY

} // namespace b70::dsv41_fast
