#pragma once
// DeepSeek-V4.1-Flash model-local prefill & exact decode helpers (Wave-20H).
// Included ONLY from deepseek41_graph.hpp (mla_moe_tu.cpp).

#include "dsv41_ep.hpp"
#include "dispatch_m.hpp"
#include "gguf.hpp"
#ifndef B70_DSV41_Q5K_PREFILL_LIGHT
#include "xe2_dsv41_attn.hpp"
#endif
#ifndef B70_SHARED_HOST_ONLY
#include "device.hpp"
#include "kernel_plan_config.hpp"
#include "gemv_plan_runtime.hpp"
#include "xe2_dense_kquant_iq4xs_dpas_m8.hpp"
#ifndef B70_DSV41_Q5K_PREFILL_LIGHT
#include "deepseek41_moe_hits.hpp"
#include "xe2_gemv.hpp"
#ifndef B70_XE_LPG
#include "xe2_q8p_dpas_m8.hpp"
// Both Qwen4 headers are self-contained and keep their kernels in b70::qwen4_{hc,q8p}.
#include "qwen4_q8p_prefill_fast.hpp"
#endif
#endif
#endif

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

#ifndef B70_DSV41_Q5K_PREFILL_LIGHT
namespace b70::dsv41_fast {

// Wave-22U: widened for N-rank EP (1..8 cards). One rank may own up to all 384
// experts (single card) and a 512-row chunk routes 512 * kTopK = 3072 hits.
inline constexpr int kMaxGlobalHits = 512 * 6;
inline constexpr int kMaxGlobalLocalExperts = 384;
inline constexpr int kMaxGlobalSlices = 256;  // ceil(3072 / 36) = 86, extra room for bucket transitions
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

// Wave-20J. A narrowing store can race another work-item's float load even
// when the two pointers are equal. Always use distinct storage (including sh_a).
inline bool valid_half_pack(const float* src, const void* dst, size_t count) {
    return src && dst && count && count <= SIZE_MAX / sizeof(float) &&
           !(reinterpret_cast<uintptr_t>(src) & 3u) && !(reinterpret_cast<uintptr_t>(dst) & 1u) &&
           !dsv41_ep::ranges_overlap_bytes(src, count * sizeof(float), dst, count * 2);
}

inline bool valid_q8p_gemm(const uint8_t* W, const void* P, const void* Y, int N, int K, int M,
                            int p_pitch, int y_pitch, bool half_out, int groups = 1) {
    constexpr size_t kMax2d = size_t(1) << 24;
    if (!W || !P || !Y || M < 1 || N < 16 || K < 256 || N % 16 || K % 256 ||
        (groups != 1 && groups != 8) || K > p_pitch / groups || N > y_pitch / groups ||
        p_pitch % 32 || y_pitch % (half_out ? 32 : 16)) return false;
    if (size_t(M) > kMax2d || size_t(K) > kMax2d || size_t(N) > kMax2d ||
        size_t(p_pitch) > kMax2d / 2u || size_t(y_pitch) > kMax2d / (half_out ? 2u : 4u))
        return false;
    if (groups == 8 && (p_pitch != 8 * K || y_pitch != 8 * N || (half_out && (N % 32) != 0)))
        return false;
    if (size_t(N) > SIZE_MAX / size_t(K)) return false;
    const size_t plane = size_t(N) * size_t(K);
    const size_t group_w = plane + plane / 16u;
    if (plane / 16u > SIZE_MAX - plane || group_w > SIZE_MAX / size_t(groups) ||
        size_t(M) > SIZE_MAX / size_t(p_pitch) / 2u ||
        size_t(M) > SIZE_MAX / size_t(y_pitch) / (half_out ? 2u : 4u))
        return false;
    const auto w = reinterpret_cast<uintptr_t>(W);
    if ((w | (w + plane) | reinterpret_cast<uintptr_t>(P) | reinterpret_cast<uintptr_t>(Y)) & 63u)
        return false;
    const size_t wb = group_w * size_t(groups);
    const size_t pb = size_t(M) * size_t(p_pitch) * 2u;
    const size_t yb = size_t(M) * size_t(y_pitch) * (half_out ? 2u : 4u);
    return !dsv41_ep::ranges_overlap_bytes(P, pb, Y, yb) &&
           !dsv41_ep::ranges_overlap_bytes(W, wb, Y, yb);
}

// Wave-20K. Only Balanced can change the K reduction from the M8 geometry.
namespace kquant {
inline constexpr int groups = dsv41_attn::kOGroups;
inline constexpr int x_pitch = dsv41_attn::kHeads * dsv41_attn::kHeadDim;
inline constexpr int group_k = x_pitch / groups, group_n = dsv41_attn::kOLora;
inline constexpr int y_pitch = groups * group_n;

// Byte offsets in a packed 16-column tile. Each 4-byte field in a GGUF
// block becomes 64 bytes. A 32-value subgroup consumes two 16-value halves.
struct Subgroup {
    int s; // 0..7 in K order
    constexpr int q5_low(int j) const { return 768 + (s / 2) * 512 + j * 256; }
    constexpr int q5_high(int j) const { return 256 + j * 256; }
    constexpr int q6_low(int j) const { return (s / 4) * 1024 + (s % 2) * 512 + j * 256; }
    constexpr int q6_high(int j) const { return 2048 + (s / 4) * 512 + j * 256; }
    constexpr int q6_scales() const { return 3072 + (s / 2) * 64; }
};

// A packed band is 16 rows of unpadded GGUF blocks, permuted in place.
// Both dense kernels mask the second N tile, including staging and stores.
inline bool valid(uint32_t type, const uint8_t* W, const float* X, float* Y,
                  int N, int K, int M, int x_stride, int y_stride, int ng = 1) {
    if (M < 16 || ::b70::verify_mode_on() || (type != GGML_Q5_K && type != GGML_Q6_K) ||
        !X || !Y || (uintptr_t(X) & 63u) || (uintptr_t(Y) & 15u)) return false;
    if (ng == 1) {
        if (x_stride != K || y_stride != N) return false;
    } else if (ng != groups || K != group_k || N != group_n || x_stride != x_pitch || y_stride != y_pitch) {
        return false;
    }
#ifdef B70_SHARED_HOST_ONLY
    // Mirror is_dense_dpas_eligible without including SYCL in the host gate.
    if (!W || (uintptr_t(W) & 15u) || N < 16 || N % 16 || K < 256 || K % 256 ||
        K > int((1u << 24) / sizeof(float))) return false;
#else
    if (!dense_kquant_iq4xs_dpas::is_dense_dpas_eligible(type, W, N, K)) return false;
#endif
    using dsv41_ep::ranges_overlap_bytes; // Also rejects wrapping addresses.
    auto mul = [](size_t a, size_t b) { return dsv41_ep::checked_mul(a, b, "DSV41 K-quant byte overflow"); };
    try {
        const size_t wb = mul(size_t(y_stride), ggml_row_bytes(type, K));
        const size_t xb = mul(mul(size_t(M), size_t(x_stride)), sizeof(float));
        const size_t yb = mul(mul(size_t(M), size_t(y_stride)), sizeof(float));
        return !ranges_overlap_bytes(W, wb, X, xb) && !ranges_overlap_bytes(W, wb, Y, yb) &&
               !ranges_overlap_bytes(X, xb, Y, yb);
    } catch (const std::invalid_argument&) {
        return false;
    }
}

// Shapes where overriding M8 select_cfg with {2, 1, 4} (MT_M=4) beat M8 on B70:
// - Q5_K ffn_down_shexp (5120x2304): 1.66x-2.01x for M >= 16 (avoids Q5_K K=1280 -24% loss).
// - Q6_K attn_q_b (32768x1280): +13.8-19.5% for M >= 64 (M8 already picks MT_M=4 for K >= 2048).
inline constexpr bool mt_wins(uint32_t type, int N, int K, int M) {
    return (type == GGML_Q5_K && N >= 4096 && K >= 2048 && K <= 4096 && M >= 16) ||
           (type == GGML_Q6_K && N >= 4096 && K < 2048 && M >= 64);
}

// Match the dense multi-panel schedule even for shapes whose usual M8
// configuration has a different K split. Return the first unscheduled row.
template<class Submit>
inline int panels(int M, Submit submit) {
    const int row = M / 32 * 32;
    if (row) submit.template operator()<4, false>(0, row);
    const int rem = M - row;
    if (rem >= 24) {
        submit.template operator()<3, false>(row, 24);
        return row + 24;
    }
    if (rem >= 17) {
        submit.template operator()<3, true>(row, rem);
        return M;
    }
    if (rem == 16) {
        submit.template operator()<2, false>(row, 16);
        return M;
    }
    return row;
}
} // namespace kquant

#ifndef B70_SHARED_HOST_ONLY

inline bool launch_dsv41_kquant_prefill_mt(sycl::queue& q, uint32_t wtype, const uint8_t* W,
                                            const float* X, float* Y, int N, int K, int M) {
    namespace dp = dense_kquant_iq4xs_dpas;
    if (!q.is_in_order() || !kquant::valid(wtype, W, X, Y, N, K, M, K, N)) return false;
    const int row = kquant::panels(M, [&]<int MT_M, bool BOUNDED>(int first, int count) {
        static_assert(dp::DenseLayout<GGML_Q5_K, 8, 2, 1, 4, MT_M>::BYTES <= 64 * 1024u);
        static_assert(dp::DenseLayout<GGML_Q6_K, 8, 2, 1, 4, MT_M>::BYTES <= 64 * 1024u);
        prof_emit(dp::launch_dense_dpas_slice<8, 2, 1, 4, MT_M, BOUNDED>(
            q, wtype, W, X + size_t(first) * K, Y + size_t(first) * N, N, K, count, nullptr, false));
    });
    return row == M || dp::launch_dense_dpas_m8(q, wtype, W, X + size_t(row) * K, Y + size_t(row) * N,
                                               N, K, M - row, nullptr, false, nullptr, N,
                                               ::b70::kernel_plan::dense_dpas_plan(M - row), ::b70::prof_emit);
}

// Each work-group stages two 16-column tiles for four 8-row panels.
// Keep just 32 activations per row live while decoding both output tiles.
template<uint32_t WType>
struct EsimdDsv41KQuantGroupedWoAKernel {
    static_assert(WType == GGML_Q5_K || WType == GGML_Q6_K);
    using Layout = dense_kquant_iq4xs_dpas::DenseLayout<WType, 8, 2, 1, 4, 4>;
    static_assert(Layout::BYTES == (WType == GGML_Q5_K ? 38912u : 43264u));
    static constexpr int tiles = kquant::group_n / (16 * Layout::TILES);
    const uint8_t* W;
    const float* X;
    float* Y;
    int M;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace dp = dense_kquant_iq4xs_dpas;
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        using hf = sycl::half;
        constexpr int N = kquant::group_n, K = kquant::group_k, nb = K / 256;
        constexpr size_t group_bytes = (N / 16) * nb * dp::xmx_tile_bytes(WType);
        constexpr unsigned width = K * sizeof(float) - 1u, pitch = kquant::x_pitch * sizeof(float) - 1u;
        static_assert(group_bytes == (WType == GGML_Q5_K ? 2883584u : 3440640u));
        static_assert(pitch < (1u << 24));
        es::slm_init<Layout::BYTES>();
        const int gn = int(it.get_group(0)), g = gn / tiles;
        const Layout l{int(it.get_local_id(0)), int(it.get_local_id(1)), gn % tiles, int(it.get_group(1))};
        const int rows = std::max(0, std::min(8, M - l.row()));
        // Empty panels still stage weights and participate in every barrier.
        // Keep their pointers in range and give the epilogue zero store tasks.
        const size_t row = rows ? size_t(l.row()) : 0;
        const float* xp = X + row * kquant::x_pitch + g * K;
        float* yp = Y + row * kquant::y_pitch + g * N;
        es::simd<float, 128> acc[2];
        acc[0] = 0.0f;
        acc[1] = 0.0f;
        dp::dense_blocks(l, W + size_t(g) * group_bytes, N, nb, [&](int b) SYCL_ESIMD_FUNCTION {
            if (!rows) return;
            const unsigned height = static_cast<unsigned>(rows - 1);
            #pragma nounroll
            for (int s = 0; s < 8; ++s) {
                const kquant::Subgroup sg{s};
                const int k = b * 256 + s * 32;
                const auto x0 = esx::lsc_load_2d<float, 16, 8, 1, false, false>(xp, width, height, pitch, k, 0);
                const auto x1 = esx::lsc_load_2d<float, 16, 8, 1, false, false>(xp, width, height, pitch, k + 16, 0);
                const es::simd<hf, 128> a0 = es::min(es::max(x0, -65504.0f), 65504.0f);
                const es::simd<hf, 128> a1 = es::min(es::max(x1, -65504.0f), 65504.0f);
                es::simd<float, 8> sx;
                if constexpr (WType == GGML_Q5_K) {
                    // Same FP32 tree as load_x_pair_hf_sum, before half rounding.
                    es::simd<float, 128> v = x0 + x1;
                    es::simd<float, 64> v8 = v.select<64, 2>(0) + v.select<64, 2>(1);
                    es::simd<float, 32> v4 = v8.select<32, 2>(0) + v8.select<32, 2>(1);
                    es::simd<float, 16> v2 = v4.select<16, 2>(0) + v4.select<16, 2>(1);
                    sx = v2.select<8, 2>(0) + v2.select<8, 2>(1);
                }
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const uint32_t slot = l.slot(nt);
                    es::simd<float, 128> sum = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int lo = WType == GGML_Q5_K ? sg.q5_low(j) : sg.q6_low(j);
                        const int hi = WType == GGML_Q5_K ? sg.q5_high(j) : sg.q6_high(j);
                        auto ql = dp::load_local<uint32_t, 64>(slot + lo);
                        auto qh = dp::load_local<uint32_t, 64>(slot + hi);
                        es::simd<hf, 256> bw;
                        if constexpr (WType == GGML_Q5_K) {
                            dp::unpack_k45_vnni_16<true>(
                                ql.select<16, 1>(0), ql.select<16, 1>(16), ql.select<16, 1>(32), ql.select<16, 1>(48),
                                qh.select<16, 1>(0), qh.select<16, 1>(16), qh.select<16, 1>(32), qh.select<16, 1>(48),
                                (s & 1) * 4, s, bw);
                            sum = es::xmx::dpas<8, 8, float>(sum, bw, j ? a1 : a0);
                        } else {
                            dp::unpack_q6k_vnni_16(
                                ql.select<16, 1>(0), ql.select<16, 1>(16), ql.select<16, 1>(32), ql.select<16, 1>(48),
                                qh.select<16, 1>(0), qh.select<16, 1>(16), qh.select<16, 1>(32), qh.select<16, 1>(48),
                                ((s >> 1) & 1) * 4, (s & 3) * 2, bw);
                            auto dot = es::xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, j ? a1 : a0);
                            auto sc = dp::load_local<uint32_t, 16>(slot + sg.q6_scales());
                            es::simd<int8_t, 64> scales = sc.bit_cast_view<int8_t>();
                            auto du = dp::load_local<uint16_t, 16>(slot + 3328u);
                            const es::simd<float, 16> d = es::simd<float, 16>(du.bit_cast_view<hf>());
                            dp::scale_acc_rc<8>(acc[nt], dot,
                                es::simd<float, 16>(scales.select<16, 4>(2 * (s & 1) + j)) * d);
                        }
                    }
                    if constexpr (WType == GGML_Q5_K) {
                        es::simd<float, 16> d0, dm0, d1, dm1;
                        dp::decode_k45_scales_16(dp::load_local<uint32_t, 64>(slot), s / 2, d0, dm0, d1, dm1);
                        dp::scale_bias_acc_rc<8>(acc[nt], sum, (s & 1) ? d1 : d0, (s & 1) ? dm1 : dm0, sx);
                    }
                }
            }
        });
        dp::epilogue_reduce_store<8, 2, 4, 0>(l.lane, l.tid, l.tile0() * 16, kquant::y_pitch,
                                              rows, acc, yp, nullptr, false);
    }
};

inline bool launch_dsv41_kquant_grouped_wo_a(sycl::queue& q, uint32_t wtype, const uint8_t* W,
                                              const float* X, float* Y, int M) {
    if (!q.is_in_order() || !kquant::valid(wtype, W, X, Y, kquant::group_n, kquant::group_k, M,
                                          kquant::x_pitch, kquant::y_pitch, kquant::groups)) return false;
    auto launch = [&]<uint32_t WT>() {
        using Kernel = EsimdDsv41KQuantGroupedWoAKernel<WT>;
        const sycl::nd_range<2> grid({kquant::groups * Kernel::tiles * 4, ((size_t(M) + 31) / 32) * 4}, {4, 4});
        prof_emit(q.parallel_for(grid, Kernel{W, X, Y, M}));
    };
    if (wtype == GGML_Q5_K) launch.template operator()<GGML_Q5_K>();
    else launch.template operator()<GGML_Q6_K>();
    return true;
}

struct PackF32ToFp16Kernel {
    const float* src;
    sycl::half* dst;
    size_t count;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        // Eight coalesced float4 loads per item. vec::load/store accept
        // scalar alignment, including a short final vector.
        const size_t first = it.get_group(0) * 128 * 32 + it.get_local_id(0) * 4;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const size_t i = first + j * 128 * 4;
            if (i + 4 <= count) {
                sycl::float4 x;
                x.load(0, src + i);
                sycl::clamp(x, -65504.0f, 65504.0f).convert<sycl::half, sycl::rounding_mode::rte>().store(0, dst + i);
            } else {
                for (size_t k = i; k < count; ++k) {
                    const sycl::vec<float, 1> sv(sycl::clamp(src[k], -65504.0f, 65504.0f));
                    dst[k] = sv.convert<sycl::half, sycl::rounding_mode::rte>()[0];
                }
            }
        }
    }
};

inline void launch_dsv41_pack_f32_to_fp16(sycl::queue& q, const float* src, sycl::half* dst, size_t n) {
    if (!q.is_in_order() || !valid_half_pack(src, dst, n))
        throw std::invalid_argument("DSV41 invalid FP16 pack");
    prof_emit(q.parallel_for(sycl::nd_range<1>(((n + 4095) / 4096) * 128, 128),
                             PackF32ToFp16Kernel{src, dst, n}));
}

struct SwiGluClampF16Kernel {
    const float *gate, *up;
    sycl::half* dst;
    size_t count;
    float limit;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i >= count) return;
        const float g = sycl::fmin(gate[i], limit);
        const float u = sycl::fmax(-limit, sycl::fmin(up[i], limit));
        const sycl::vec<float, 1> val(sycl::clamp((g / (1.0f + sycl::exp(-g))) * u, -65504.0f, 65504.0f));
        dst[i] = val.convert<sycl::half, sycl::rounding_mode::rte>()[0];
    }
};

inline void launch_dsv41_swiglu_clamp_f16(sycl::queue& q, const float* gate, const float* up,
                                           sycl::half* dst, size_t n, float limit) {
    if (!q.is_in_order() || !valid_half_pack(gate, dst, n) || !valid_half_pack(up, dst, n) ||
        !(limit > 0 && limit <= std::numeric_limits<float>::max()))
        throw std::invalid_argument("DSV41 invalid FP16 SwiGLU");
    prof_emit(q.parallel_for(sycl::nd_range<1>(((n + 255) / 256) * 256, 256),
                             SwiGluClampF16Kernel{gate, up, dst, n, limit}));
}

template<int MT = 4, int WG_N = 8, int NT = 1>
struct EsimdDsv41Q8PFp16GroupedWoAKernel {
    static_assert(MT == 4 && WG_N == 8 && (NT == 1 || NT == 2));
    const uint8_t* W;
    const sycl::half* P;
    sycl::half* Y;
    int M;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        using hf = sycl::half;
        constexpr int N = 1024, K = 4096, tiles = N / (WG_N * NT * 16);
        const int gn_all = int(it.get_group(0)), g = gn_all / tiles, gn = gn_all % tiles;
        const int lane = int(it.get_local_id(0));
        const int n0 = (gn * WG_N + lane) * (16 * NT);
        const int m0 = int(it.get_group(1)) * (MT * 8);

        // Repacking creates eight independent [bytes | half scales] pairs.
        const uint8_t* Wg = W + size_t(g) * N * (K / 32 * 34);
        const hf* Pg = P + g * K;
        hf* Yg = Y + g * N;
        const auto* W32 = reinterpret_cast<const uint32_t*>(Wg);
        const auto* D32 = reinterpret_cast<const uint32_t*>(Wg + size_t(N) * K);
        const unsigned ww = K - 1, dw = K / 16 - 1, height = N - 1;
        const unsigned pw = unsigned(K * sizeof(hf)) - 1u;
        const unsigned ppitch = unsigned(8 * K * sizeof(hf)) - 1u;
        const unsigned mh = unsigned(M) - 1u;

        es::simd<float, 128> acc[NT][MT];
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) acc[t][mi] = 0.0f;
        }
        for (int b0 = 0; b0 < K / 32; b0 += 8) {
            es::simd<uint32_t, 64> scales[NT];
            #pragma unroll
            for (int t = 0; t < NT; ++t) {
                scales[t] = esx::lsc_load_2d<uint32_t, 4, 16, 1, true, false>(
                    D32, dw, height, dw, b0 / 2, n0 + t * 16);
            }
            for (int bj = 0; bj < 8; ++bj) {
                const int b = b0 + bj;
                es::simd<uint32_t, 128> w[NT];
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    w[t] = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                        W32, ww, height, ww, b * 8, n0 + t * 16);
                }
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    es::simd<hf, 128> a[MT];
                    #pragma unroll
                    for (int mi = 0; mi < MT; ++mi) {
                        a[mi] = 0;
                        if (m0 + mi * 8 < M) {
                            a[mi] = esx::lsc_load_2d<hf, 16, 8, 1, false, false>(
                                Pg, pw, mh, ppitch, unsigned(b * 32 + h * 16), unsigned(m0 + mi * 8));
                        }
                    }
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const es::simd<uint32_t, 16> dp = scales[t].template select<16, 1>((bj / 2) * 16);
                        es::simd<uint16_t, 16> d = (bj & 1) ? (dp >> 16) : (dp & 0xffffu);
                        const es::simd<hf, 16> dh = d.template bit_cast_view<hf>();
                        es::simd<hf, 256> vnni;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const es::simd<uint32_t, 16> u = w[t].template select<16, 1>(h * 64 + j * 16);
                            #pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                const es::simd<int8_t, 16> code = (u >> (8 * c)) & 255u;
                                vnni.template select<16, 2>(j * 64 + (c / 2) * 32 + c % 2) =
                                    es::simd<hf, 16>(code) * dh;
                            }
                        }
                        #pragma unroll
                        for (int mi = 0; mi < MT; ++mi) {
                            acc[t][mi] = es::xmx::dpas<8, 8, float>(acc[t][mi], vnni, a[mi]);
                        }
                    }
                }
            }
        }
        const unsigned yw = unsigned(N * sizeof(hf)) - 1u;
        const unsigned ypitch = unsigned(8 * N * sizeof(hf)) - 1u;
        #pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int n = n0 + t * 16;
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                const int row = m0 + mi * 8;
                if (row >= M) continue;
                if (row + 7 < M) {
                    es::simd<hf, 128> v = es::min(es::max(acc[t][mi], -65504.0f), 65504.0f);
                    esx::lsc_store_2d<hf, 16, 8>(Yg, yw, mh, ypitch, unsigned(n), unsigned(row), v);
                } else {
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        if (row + r >= M) continue;
                        es::simd<float, 16> v = acc[t][mi].template select<16, 1>(r * 16);
                        es::block_store<hf, 16>(Yg + size_t(row + r) * (8 * N) + n,
                                                es::simd<hf, 16>(es::min(es::max(v, -65504.0f), 65504.0f)));
                    }
                }
            }
        }
    }
};

inline bool q8p_slm_pf_enabled() noexcept {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG) || defined(B70_NO_FMA) || defined(INK_NO_FMA)
    return false;
#else
    static const bool on = [] {
        const char* s = std::getenv("B70_DSV41_Q8P_SLM_PF");
        return !(s && s[0] == '0' && s[1] == '\0');
    }();
    static const bool xmx = env_flag("B70_ESIMD_XMX", true);
    return on && xmx;
#endif
}

inline bool launch_dsv41_q8p_fp16_prepacked(sycl::queue& q, const uint8_t* W, const sycl::half* P,
                                            float* Y, int N, int K, int M) {
    if (!q.is_in_order() || !valid_q8p_gemm(W, P, Y, N, K, M, K, N, false)) return false;
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
    if (q8p_slm_pf_enabled() && qwen4_q8p::shape_ok(N, K, M) &&
        qwen4_q8p::aligned(W) && qwen4_q8p::aligned(P) && qwen4_q8p::aligned(Y)) {
        prof_emit(qwen4_q8p::launch_f16(q, W, P, Y, N, K, M));
        return true;
    }
#endif
    const auto* p_bf = reinterpret_cast<const sycl::ext::oneapi::bfloat16*>(P);
    const GemvPlan gplan = kernel_plan::gemv_runtime_plan();
    if (N < 1024) {
        const int Mpad = ((M + 15) / 16) * 16;
        return try_launch_esimd_xmx_q8p_fp16<GGML_Q8_0_P, 2, 4, false, true>(
            q, W, p_bf, Y, nullptr, N, K, M, Mpad, false, 1, gplan);
    }
    const int Mpad = ((M + 31) / 32) * 32;
    return try_launch_esimd_xmx_q8p_fp16<GGML_Q8_0_P, 4, 8, false, true>(
        q, W, p_bf, Y, nullptr, N, K, M, Mpad, false, 1, gplan);
}

inline void launch_dsv41_q8p_fp16_grouped_wo_a(sycl::queue& q, const uint8_t* W, const sycl::half* P,
                                                sycl::half* Y, int M) {
    if (!q.is_in_order() || !valid_q8p_gemm(W, P, Y, 1024, 4096, M, 32768, 8192, true, 8))
        throw std::invalid_argument("DSV41 invalid grouped wo_a");
    prof_emit(q.parallel_for(sycl::nd_range<2>({8 * 8 * 8, (size_t(M) + 31) / 32}, {8, 1}),
                             EsimdDsv41Q8PFp16GroupedWoAKernel<>{W, P, Y, M}));
}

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
    const size_t bytes = dsv41_ep::checked_mul(floats, sizeof(float), "DSV41 wo_a layout byte overflow");
    if (dsv41_ep::ranges_overlap_bytes(a, bytes, b, bytes))
        throw std::invalid_argument("DSV41 wo_a layout buffers overlap");
}

inline void launch_dsv41_deinterleave_wo_a_in(sycl::queue& q, const float* attn, float* out_groups, int M) {
    if (M < 1) throw std::invalid_argument("DSV41 invalid M for wo_a deinterleave");
    constexpr size_t kRowFloats = dsv41_attn::kHeads * dsv41_attn::kHeadDim; // 32768
    const size_t floats = dsv41_ep::checked_mul(size_t(M), kRowFloats, "DSV41 wo_a deinterleave overflow");
    check_wo_a_buffers(q, attn, out_groups, floats);
    const size_t total_vec = floats / 4u;
    constexpr size_t wg = 256u;
    const size_t glob = ((total_vec + wg - 1u) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg), Dsv41DeinterleaveWoAInKernel{attn, out_groups, M}));
}

inline void launch_dsv41_interleave_wo_a_out(sycl::queue& q, const float* in_groups, float* cat, int M) {
    if (M < 1) throw std::invalid_argument("DSV41 invalid M for wo_a interleave");
    constexpr size_t kCatFloats = dsv41_attn::kOGroups * dsv41_attn::kOLora; // 8192
    const size_t floats = dsv41_ep::checked_mul(size_t(M), kCatFloats, "DSV41 wo_a interleave overflow");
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
            const GemvPlan gplan = kernel_plan::gemv_runtime_plan();
            const bool drafter = drafter_mode_on();
            if (chunk == 32)      dispatch_gemv_mr<GGML_Q8_0, 32>(q, W, xc, yc, N, K, nullptr, false, gplan, drafter);
            else if (chunk == 16) dispatch_gemv_mr<GGML_Q8_0, 16>(q, W, xc, yc, N, K, nullptr, false, gplan, drafter);
            else if (chunk == 8)  dispatch_gemv_mr<GGML_Q8_0, 8>(q, W, xc, yc, N, K, nullptr, false, gplan, drafter);
            else if (chunk == 7)  dispatch_gemv_mr<GGML_Q8_0, 7>(q, W, xc, yc, N, K, nullptr, false, gplan, drafter);
            else if (chunk == 6)  dispatch_gemv_mr<GGML_Q8_0, 6>(q, W, xc, yc, N, K, nullptr, false, gplan, drafter);
            else if (chunk == 5)  dispatch_gemv_mr<GGML_Q8_0, 5>(q, W, xc, yc, N, K, nullptr, false, gplan, drafter);
            else if (chunk == 4)  dispatch_gemv_mr<GGML_Q8_0, 4>(q, W, xc, yc, N, K, nullptr, false, gplan, drafter);
            else if (chunk == 3)  dispatch_gemv_mr<GGML_Q8_0, 3>(q, W, xc, yc, N, K, nullptr, false, gplan, drafter);
            else if (chunk == 2)  dispatch_gemv_mr<GGML_Q8_0, 2>(q, W, xc, yc, N, K, nullptr, false, gplan, drafter);
            else                  dispatch_gemv_mr<GGML_Q8_0, 1>(q, W, xc, yc, N, K, nullptr, false, gplan, drafter);
        }
        off += chunk;
    }
    return true;
#endif
}

#endif // B70_SHARED_HOST_ONLY

} // namespace b70::dsv41_fast
#endif  // B70_DSV41_Q5K_PREFILL_LIGHT

// Wave-20M. Q5_K prefill on prepacked (FP16 X, FP32 sx) with one K worker.
// sx is the same FP32 tree as load_x_pair_hf_sum, taken before half rounding,
// so every per-block term equals Wave-20K's; only the K-block order changes.
namespace b70::dsv41_prefill_fast {

inline constexpr uint32_t kQ5KTileBytes = 16u * 176u;  // one packed 16-column Q5_K band block
inline constexpr int kWoaGroups = 8, kWoaK = 4096, kWoaN = 1024;
inline constexpr int kWoaXPitch = kWoaGroups * kWoaK, kWoaYPitch = kWoaGroups * kWoaN;
inline constexpr size_t kMax2dBytes = size_t(1) << 24;

// Host mirror of the device per-32 sum (load_x_pair_hf_sum order).
inline float host_block_sum32(const float* x) noexcept {
    float v[16];
    for (int i = 0; i < 16; ++i) v[i] = x[i] + x[i + 16];
    for (int n = 8; n >= 1; n /= 2)
        for (int i = 0; i < n; ++i) v[i] = v[2 * i] + v[2 * i + 1];
    return v[0];
}

// Card-5 ABBA (test_dsv41_w20m_q5k_prefill_gpu, 2026-12-14): WG_K=1 lacks
// parallelism below 64 rows (20-80 work-groups for 32 Xe-cores) and loses to
// Wave-20K there. Grouped wo_a wins from M = 16 (1.3-1.7x); dense shapes win
// from M = 64 when N >= 2048 or N * M >= 1280 * 128 (wkv 512x5120 only at 512).
inline constexpr bool q5k_wins(int N, int K, int M, bool grouped = false) noexcept {
    (void)K;
    if (grouped) return M >= 16;
    return M >= 64 && (N >= 2048 || int64_t(N) * M >= 1280 * 128);
}

// Rows per thread: 16 (RP = 2) halves the weight unpack per row; keep 8 when
// that would leave fewer than 64 work-groups. Both give identical bits.
inline constexpr int q5k_rows_per_thread(int N, int M) noexcept {
    return int64_t(N / 64) * ((M + 63) / 64) < 64 ? 1 : 2;
}

// Packing (M, K) floats into FP16 + per-32 FP32 sums. All bases 64-byte aligned
// (2D block loads), K % 32 == 0, no overlap between any of the three buffers.
inline bool valid_pack_f16_sum(const void* src_a, const void* src_b, const void* dst_hf,
                               const void* dst_sx, int M, int K) noexcept {
    if (!src_a || !dst_hf || !dst_sx || M < 1 || K < 32 || K % 32) return false;
    if (((uintptr_t(src_a) | uintptr_t(dst_hf) | uintptr_t(dst_sx) | uintptr_t(src_b)) & 63u)) return false;
    if (size_t(M) > SIZE_MAX / size_t(K) / sizeof(float)) return false;
    const size_t n = size_t(M) * size_t(K);
    const size_t fb = n * sizeof(float), hb = n * 2u, sb = n / 32u * sizeof(float);
    using dsv41_ep::ranges_overlap_bytes;
    if (ranges_overlap_bytes(src_a, fb, dst_hf, hb) || ranges_overlap_bytes(src_a, fb, dst_sx, sb) ||
        ranges_overlap_bytes(dst_hf, hb, dst_sx, sb))
        return false;
    if (src_b && (ranges_overlap_bytes(src_b, fb, dst_hf, hb) || ranges_overlap_bytes(src_b, fb, dst_sx, sb)))
        return false;
    // Wrap checks (ranges_overlap_bytes reports wrap only against a non-empty peer).
    for (auto [p, b] : {std::pair<const void*, size_t>{src_a, fb}, {src_b, fb}, {dst_hf, hb}, {dst_sx, sb}})
        if (p && b > UINTPTR_MAX - uintptr_t(p)) return false;
    return true;
}

inline bool valid_rms_norm_pack_f16_sum(const void* x, const void* w, const void* y,
                                        const void* y_hf, const void* sx, int M, int dim,
                                        float eps) noexcept {
    if (!x || !w || !y || !y_hf || !sx || M < 1 || dim < 32 || dim % 32 ||
        !(eps > 0.0f) || !std::isfinite(eps) ||
        ((uintptr_t(x) | uintptr_t(w) | uintptr_t(y) | uintptr_t(y_hf) | uintptr_t(sx)) & 63u) ||
        size_t(M) > SIZE_MAX / size_t(dim) / sizeof(float))
        return false;
    const size_t n = size_t(M) * size_t(dim);
    const std::pair<const void*, size_t> spans[] = {
        {x, n * 4u}, {w, size_t(dim) * 4u}, {y, n * 4u}, {y_hf, n * 2u}, {sx, n / 32u * 4u}};
    for (const auto& [p, bytes] : spans)
        if (bytes > UINTPTR_MAX - uintptr_t(p)) return false;
    using dsv41_ep::ranges_overlap_bytes;
    if (x != y && ranges_overlap_bytes(x, n * 4u, y, n * 4u)) return false;
    for (int i = 0; i < 2; ++i)
        for (int j = 2; j < 5; ++j) {
            if (i == 0 && j == 2) continue;  // x == y is the supported in-place case; partial overlap was rejected above.
            if (ranges_overlap_bytes(spans[i].first, spans[i].second, spans[j].first, spans[j].second))
                return false;
        }
    return !ranges_overlap_bytes(y, n * 4u, y_hf, n * 2u) &&
           !ranges_overlap_bytes(y, n * 4u, sx, n / 32u * 4u) &&
           !ranges_overlap_bytes(y_hf, n * 2u, sx, n / 32u * 4u);
}

// Structural eligibility only (no speed gate).
inline bool q5k_shape_ok(int type, const void* ptr, int M, int N, int K) noexcept {
#ifdef B70_XE_LPG
    (void)type; (void)ptr; (void)M; (void)N; (void)K;
    return false;
#else
    // K >= 512 keeps the [M, K/32] sx surface at the 64-byte 2D minimum width.
    if (type != int(GGML_Q5_K) || !ptr || (uintptr_t(ptr) & 63u) || M < 16 || N < 16 || N % 16 ||
        K < 512 || K % 256 || size_t(M) > kMax2dBytes || size_t(K) * 2u > kMax2dBytes ||
        size_t(N) * 4u > kMax2dBytes || ::b70::verify_mode_on())
        return false;
    const size_t wb = size_t(N / 16) * size_t(K / 256) * kQ5KTileBytes;
    return wb <= UINTPTR_MAX - uintptr_t(ptr);
#endif
}

inline bool can_dsv41_q5k_prefill_fp16(int type, const void* ptr, int M, int N, int K) noexcept {
    return q5k_shape_ok(type, ptr, M, N, K) && q5k_wins(N, K, M);
}

// I/O for one projection. x_pitch/sx_pitch/y_pitch are elements; col offsets
// are already applied by the caller (grouped: K, K/32 and N per group).
inline bool valid_q5k_io(const void* W, size_t w_bytes, const void* x_hf, const void* sx, const void* y,
                         int M, int x_pitch, int y_pitch, const void* y_hf = nullptr,
                         const void* y_sx = nullptr) noexcept {
    // Wave-20P: y == nullptr (skip the FP32 store) only when the FP16 + sum outputs are live.
    if (!W || !x_hf || !sx || (!y && !(y_hf && y_sx)) || M < 1 || x_pitch < 512 || x_pitch % 256 || y_pitch < 16 || y_pitch % 16 ||
        (y_hf && y_pitch % 32) ||
        ((uintptr_t(x_hf) | uintptr_t(sx) | uintptr_t(y) | uintptr_t(y_hf) | uintptr_t(y_sx)) & 63u) ||
        size_t(x_pitch) * 2u > kMax2dBytes || size_t(y_pitch) * 4u > kMax2dBytes || size_t(M) > kMax2dBytes ||
        bool(y_hf) != bool(y_sx))
        return false;
    const size_t xb = size_t(M) * size_t(x_pitch) * 2u, sb = size_t(M) * size_t(x_pitch / 32) * 4u;
    const size_t yb = size_t(M) * size_t(y_pitch) * 4u, hb = yb / 2u, ysb = size_t(M) * size_t(y_pitch / 32) * 4u;
    using dsv41_ep::ranges_overlap_bytes;
    for (auto [p, b] : {std::pair<const void*, size_t>{W, w_bytes}, {x_hf, xb}, {sx, sb}, {y, yb},
                        {y_hf, hb}, {y_sx, ysb}})
        if (p && b > UINTPTR_MAX - uintptr_t(p)) return false;
    const std::pair<const void*, size_t> outs[] = {{y, yb}, {y_hf, hb}, {y_sx, ysb}};
    const std::pair<const void*, size_t> all[] = {{W, w_bytes}, {x_hf, xb}, {sx, sb}, {y, yb}, {y_hf, hb}, {y_sx, ysb}};
    for (int o = 0; o < 3; ++o)
        for (int a = 0; a < 6; ++a)
            if (a != o + 3 && ranges_overlap_bytes(outs[o].first, outs[o].second, all[a].first, all[a].second))
                return false;
    return true;
}

// ---------------------------------------------------------------------------
// Wave-20O. Small-M (M = 1..8) Q5_K decode/verify on the Wave-15M in-place
// packed weights. Per-row arithmetic is EsimdDenseK45DpasKernel's (N_TILES=1,
// MT_M=1): X rows never mix in DPAS, and one (WG_N, WG_K) per (N, K) serves
// RC = 4 (M <= 4) and RC = 8 (M 5..8), so row m of any M equals M = 1 bit for
// bit. A WG_K different from select_cfg changes only the K-group FP32
// summation order relative to launch_dense_dpas_m8.
struct Q5KDecodeCfg {
    int wg_n, wg_k;  // 0, 0 = not handled (caller keeps launch_dense_dpas_m8)
};

// Card 4 ABBA winners only (test_dsv41_w20o_q5k_fast_gpu, 2026-12-14, M = 1 / M = 6 vs
// launch_dense_dpas_m8). exact_order = true keeps select_cfg's WG_K, so the output is
// 0-ULP to Wave-20N (the gain is one N tile per worker: 2x the work-groups):
//   wo_b 2.00/1.72x, wq_b 1.02/1.03x, sh_gate/up 1.95/1.82x, sh_down 1.04/1.06x,
//   wq_a 1.96/1.85x, wkv 1.97/1.86x.
// exact_order = false reorders only the K-group FP32 sum (cosine 1.0, max_abs <= 6.1e-5):
//   wo_b 2.16/1.95x, wq_b 1.07/1.08x, sh_gate/up 3.76/3.49x, sh_down 2.11/2.15x,
//   wq_a 4.35/4.12x, wkv 4.49/4.27x.
inline constexpr Q5KDecodeCfg q5k_decode_cfg(int N, int K, bool exact_order = true) noexcept {
    // Wave-20Q Card 4 ABBA, M=1/5/6. The head's exact split is for VerifyScope.
    if (N == 129280 && K == 5120) return exact_order ? Q5KDecodeCfg{1, 5} : Q5KDecodeCfg{1, 4};
    if (N == 25600 && K == 6144) return exact_order ? Q5KDecodeCfg{1, 4} : Q5KDecodeCfg{1, 8};
    if (N == 5120 && K == 8192) return exact_order ? Q5KDecodeCfg{2, 4} : Q5KDecodeCfg{1, 5};   // wo_b
    if (N == 32768 && K == 1280) return exact_order ? Q5KDecodeCfg{8, 2} : Q5KDecodeCfg{1, 5};  // wq_b
    if (N == 2304 && K == 5120) return exact_order ? Q5KDecodeCfg{1, 4} : Q5KDecodeCfg{1, 10};  // sh_gate/up
    if (N == 5120 && K == 2304) return exact_order ? Q5KDecodeCfg{4, 2} : Q5KDecodeCfg{1, 5};   // sh_down
    if (N == 1280 && K == 5120) return exact_order ? Q5KDecodeCfg{1, 4} : Q5KDecodeCfg{1, 10};  // wq_a
    if (N == 512 && K == 5120) return exact_order ? Q5KDecodeCfg{2, 4} : Q5KDecodeCfg{1, 10};   // wkv
    return {0, 0};
}

// Grouped wo_a decode: one launch for 8 groups x 64 N tiles. WG_K = 16 is
// select_cfg's split for [1024 x 4096], so the result is 0-ULP to the
// deinterleave + 8 x launch_dense_dpas_m8 + interleave path (Card 4: 1.81x M=1,
// 1.78x M=6). exact_order = false: (WG_N, WG_K) = (2, 8), 1.91x / 1.89x.
inline constexpr int kWoaDecodeWgK = 16;

// Structural eligibility for the decode kernels (no speed gate). x/y pitches in
// elements; the 2D X load needs a 64-byte base and a pitch below 2^24 bytes.
inline bool valid_q5k_decode_io(const void* W, size_t w_bytes, const void* x, const void* y, int M, int N,
                                int K, int x_pitch, int y_pitch, int groups = 1) noexcept {
    if (!W || !x || !y || groups < 1 || M < 1 || M > 8 || N < 16 || N % 16 || K < 256 || K % 256 ||
        size_t(groups) > SIZE_MAX / size_t(N) || size_t(groups) > SIZE_MAX / size_t(K) ||
        size_t(x_pitch) < size_t(groups) * size_t(K) || size_t(y_pitch) < size_t(groups) * size_t(N) ||
        x_pitch % 16 || y_pitch % 4 || (uintptr_t(W) & 15u) || (uintptr_t(x) & 63u) ||
        (uintptr_t(y) & 63u) || size_t(x_pitch) * 4u > kMax2dBytes)
        return false;
    const size_t min_wb = size_t(groups) * size_t(N / 16) * size_t(K / 256) * kQ5KTileBytes;
    if (w_bytes < min_wb) return false;
    const size_t xb = size_t(M) * size_t(x_pitch) * 4u, yb = size_t(M) * size_t(y_pitch) * 4u;
    for (auto [p, b] : {std::pair<const void*, size_t>{W, w_bytes}, {x, xb}, {y, yb}})
        if (b > UINTPTR_MAX - uintptr_t(p)) return false;
    using dsv41_ep::ranges_overlap_bytes;
    return !ranges_overlap_bytes(y, yb, W, w_bytes) && !ranges_overlap_bytes(y, yb, x, xb);
}

// Wave-20S Track C. X is FP16, SX holds the original FP32 sum of each
// 32-element block. Both 2D surfaces need a 64-byte base for every group.
// K >= 512 keeps SX >= 64 B wide; x_pitch % 128 keeps SX row pitch >= 16 B aligned.
inline bool valid_q5k_decode_hf_io(const void* W, size_t w_bytes, const void* x_hf, const void* sx, const void* y,
                                   int M, int N, int K, int x_pitch, int y_pitch, int groups = 1) noexcept {
    if (!W || !x_hf || !sx || !y || (uintptr_t(W) & 15u) ||
        ((uintptr_t(x_hf) | uintptr_t(sx) | uintptr_t(y)) & 63u) ||
        M < 1 || M > 8 || N < 16 || N % 16 || K < 512 || K % 256 || groups < 1 ||
        (groups > 1 && K % 512) || groups > x_pitch / K || groups > y_pitch / N ||
        x_pitch % 128 || y_pitch % 4 || size_t(x_pitch) > kMax2dBytes / 2u ||
        size_t(y_pitch) > SIZE_MAX / sizeof(float) / size_t(M))
        return false;
    // The pitch checks bound groups * N and M * x_pitch. Divide before
    // comparing the weight extent so a large shape cannot wrap the product.
    if (w_bytes / kQ5KTileBytes / size_t(K / 256) < size_t(groups) * size_t(N / 16)) return false;
    const size_t xe = size_t(M) * size_t(x_pitch);
    const std::pair<const void*, size_t> spans[] = {
        {W, w_bytes}, {x_hf, xe * 2u}, {sx, xe / 32u * sizeof(float)}, {y, size_t(M) * y_pitch * sizeof(float)}};
    for (int i = 0; i < 4; ++i) {
        const auto [p, bytes] = spans[i];
        if (bytes > UINTPTR_MAX - uintptr_t(p)) return false;
        for (int j = 0; j < i; ++j)
            if (dsv41_ep::ranges_overlap_bytes(p, bytes, spans[j].first, spans[j].second)) return false;
    }
    return true;
}

// Card 5 pack + kernel ABBA: sh_down wins at small M, wo_b clears 1.08x
// at M=4 but misses at M=1. Keep wq_b and unmeasured projections on FP32 X.
inline bool can_dsv41_q5k_decode_hf(int type, const void* W, int M, int N, int K, bool exact_order = true) noexcept {
    (void)exact_order;
#ifdef B70_XE_LPG
    (void)type; (void)W; (void)M; (void)N; (void)K;
    return false;
#else
    return type == int(GGML_Q5_K) && W && !(uintptr_t(W) & 15u) && M >= 1 && M <= 8 && N == 5120 &&
           (K == 2304 || (K == 8192 && M >= 4));
#endif
}

inline bool can_dsv41_q5k_grouped_woa_decode_hf(int type, const void* w_woa_q5k, int M) noexcept {
#ifdef B70_XE_LPG
    (void)type; (void)w_woa_q5k; (void)M;
    return false;
#else
    return type == int(GGML_Q5_K) && w_woa_q5k && !(uintptr_t(w_woa_q5k) & 15u) && M >= 1 && M <= 8;
#endif
}

inline bool can_dsv41_q5k_decode(int type, const void* W, int M, int N, int K, bool exact_order = true) noexcept {
#ifdef B70_XE_LPG
    (void)type; (void)W; (void)M; (void)N; (void)K; (void)exact_order;
    return false;
#else
    // Outside verification the reference uses an eight-way split for this head at M>4.
    if (exact_order && N == 129280 && K == 5120 && M > 4 && !verify_mode_on()) return false;
    // Card 4 ABBA: the exact engram split lost at M=1 (247.533 vs 245.014 us).
    if (exact_order && N == 25600 && K == 6144 && M == 1) return false;
    return type == int(GGML_Q5_K) && M >= 1 && M <= 8 && q5k_decode_cfg(N, K, exact_order).wg_n > 0 && W &&
           !(uintptr_t(W) & 15u);
#endif
}

// ---------------------------------------------------------------------------
// Wave-20P. Prefill v2 selection (Card 4 ABBA, test_dsv41_w20p_q5k_v2_gpu).
// Strictly Card 4 ABBA winners for V2 (MT_M = 4, WG_N = 2, RP = 4); 0 = keep Wave-20M. Bits are identical.
inline constexpr int q5k_v2_dense_rp(int N, int M) noexcept {
    if ((N == 5120 || N == 1280) && M >= 512) return 4;
    if (N >= 32768 && M >= 256) return 4;
    if (N == 2304 && M >= 256 && M < 512) return 4;
    return 0;
}
// Grouped wo_a v2 rows per thread: RP = 2 strictly wins for M >= 64 (1.55x-1.62x).
inline constexpr int q5k_v2_woa_rp(int M) noexcept {
    if (M == 512) return 4;
    return M >= 64 ? 2 : 1;
}

// Wave-20R (Z140) prefill v3: the WG_N weight tiles of a K block are unpacked to VNNI FP16 in SLM
// once per work-group (one 64-wide K group per thread) instead of once per MT_M panel; panels
// read ready-to-DPAS bw from SLM. Same DPAS operands and order as V2, so identical bits.
// Card 5 ABBA vs the shipped V2/Wave-20M dispatch (test_dsv41_w20r_q5k_v3_lossless_woa_gpu);
// only >= 1.05x winners. Encoding: 0 = keep V2/Wave-20M; 42 -> <4, 2, 4>, 46 -> <4, 2, 6>, 84 -> <8, 2, 4>
// (`MT_M * 10 + RP` with `WG_N = 2` for `MT_M in {4, 8}`, `RP in {4, 6}`).
// Wave-20T (#444) Card 5 ABBA added M=64..512 partial chunks (and real kQLora=1280) on 2026-12-15,
// all 0-ULP. MT2/WN2/RP4 never won a bucket and stays uninstantiated in production. Grouped CAT_HF
// RP6 needs 24 KiB SLM and is not a candidate. Exceptions at M=192 use RP6 for N=5120/32768;
// wq_b (32768x1280) prefers RP6 at 192/512; wq_a (1280x5120) enables V3 at M>=255 (1.10x-1.57x).
inline constexpr int q5k_v3_dense_cfg(int N, int M) noexcept {
    if (N == 2304 && M >= 512) return 46;
    if (N == 2304 && (M >= 255 || (M >= 96 && M <= 128))) return 42;
    if (N == 32768 && M >= 64) return M == 192 || M == 512 ? 46 : 42;
    if (N == 5120 && M >= 96) return M == 192 ? 46 : 42;
    if (N == 1280 && M >= 255) return 42;
    if (N == 512 && M >= 512) return 42;
    return 0;
}
inline constexpr int q5k_v3_woa_cfg(int M) noexcept { return M >= 96 ? 42 : 0; }

// Wave-20Z V4. Encoding: 424 = <MT4,WG2,RP4,staged scales>, 824 = <MT8,WG2,RP4,staged scales>,
// 444 = <MT4,WG4,RP4,register-decoded scales>. Zero keeps the V3/V2 dispatch. These tables are
// populated only from Card-5 ABBA buckets meeting the 1.04x promotion threshold.
inline constexpr int q5k_v4_dense_cfg(int N, int M) noexcept {
    // N=5120 is shared by wo_b and shexp_down: promote only buckets where the same candidate
    // clears 1.04x for both shapes. Other rows are exact-M Card-5 ABBA winners.
    if (N == 5120 && M == 257) return 444;
    if (N == 5120 && M == 512) return 824;
    if (N == 32768 && M == 256) return 824;
    if (N == 32768 && M == 257) return 444;
    if (N == 32768 && M == 512) return 824;
    if (N == 1280 && (M == 128 || M == 512)) return 824;
    if (N == 512 && M == 512) return 824;
    return 0;
}
inline constexpr int q5k_v4_woa_cfg(int M) noexcept {
    return M == 256 || M == 257 || M == 512 ? 824 : 0;
}

// Wave-21D V5 candidate encoding: 1 = next-K prefetch, 2 = NT2/RP4, 3 = NT2/RP2.
// Zero preserves the complete V4/V3/V2 dispatch. Final nonzero rows are Card-5 ABBA winners only.
inline constexpr int q5k_v5_dense_cfg(int N, int K, int M) noexcept {
    return N == 1280 && K == 5120 && (M == 256 || M == 512) ? 3 : 0;
}
inline constexpr int q5k_v5_woa_cfg(int M) noexcept { (void)M; return 0; }

// Wave-20R (Z140) issue #440 lossless wo_a (raw GGUF Q5_K, M = 2..8): one deinterleave, eight
// raw project_rows-style launch_gemm calls on contiguous [M, 4096] group slices, one interleave.
// The raw GEMV calls see the same (W, X rows, M, N, K) as extract + launch_gemm + insert, so the
// result is 0-ULP by construction; the gain is 2 copy launches instead of 16.
inline constexpr int kWoaRawRowBytes = kWoaK / 256 * 176;  // 2816 B per raw Q5_K row
inline bool valid_lossless_woa_io(const void* W, const void* attn, const void* cat, const void* sin,
                                  const void* sout, int M) noexcept {
    if (!W || !attn || !cat || !sin || !sout || M < 2 || M > 8 || (uintptr_t(W) & 15u) ||
        ((uintptr_t(attn) | uintptr_t(cat) | uintptr_t(sin) | uintptr_t(sout)) & 63u))
        return false;
    const size_t wb = size_t(kWoaGroups) * kWoaN * kWoaRawRowBytes;
    const size_t xb = size_t(M) * kWoaXPitch * 4u, yb = size_t(M) * kWoaYPitch * 4u;
    const std::pair<const void*, size_t> all[] = {{W, wb}, {attn, xb}, {cat, yb}, {sin, xb}, {sout, yb}};
    for (auto [p, b] : all)
        if (b > UINTPTR_MAX - uintptr_t(p)) return false;
    using dsv41_ep::ranges_overlap_bytes;
    for (int o = 2; o < 5; ++o)  // cat, scratch_in, scratch_out are written
        for (int a = 0; a < 5; ++a)
            if (a != o && ranges_overlap_bytes(all[o].first, all[o].second, all[a].first, all[a].second))
                return false;
    return true;
}

// Wave-20U fused wq_a + wkv decode. Both projections consume the same
// [M,5120] FP32 input and write independent FP32 outputs.
inline bool valid_q5k_dual_qkv_io(const void* wq, const void* wkv, const void* x_f32,
                                  const void* yq, const void* ykv, int M) noexcept {
    constexpr int K = 5120, NQ = 1280, NKV = 512;
    constexpr size_t WQB = size_t(NQ / 16) * size_t(K / 256) * kQ5KTileBytes;
    constexpr size_t WKVB = size_t(NKV / 16) * size_t(K / 256) * kQ5KTileBytes;
    if (M < 1 || M > 8 || !wq || !wkv || !x_f32 || !yq || !ykv ||
        ((uintptr_t(wq) | uintptr_t(wkv)) & 15u) ||
        ((uintptr_t(x_f32) | uintptr_t(yq) | uintptr_t(ykv)) & 63u))
        return false;
    const size_t xb = size_t(M) * K * 4u;
    const size_t qb = size_t(M) * NQ * 4u, kvb = size_t(M) * NKV * 4u;
    const std::pair<const void*, size_t> spans[] = {
        {wq, WQB}, {wkv, WKVB}, {x_f32, xb}, {yq, qb}, {ykv, kvb}};
    for (const auto& [p, bytes] : spans)
        if (bytes > UINTPTR_MAX - uintptr_t(p)) return false;
    using dsv41_ep::ranges_overlap_bytes;
    for (int o = 3; o < 5; ++o)
        for (int a = 0; a < 5; ++a)
            if (a != o && ranges_overlap_bytes(spans[o].first, spans[o].second,
                                               spans[a].first, spans[a].second)) return false;
    return true;
}

// Wave-20P fused shared-expert gate+up+clamped SwiGLU decode (M = 1..8).
// Work-group (WG_N, WG_K) as EsimdDsv41Q5KDecodeKernel.
struct Q5KDualCfg {
    int wg_n, wg_k;
};
inline constexpr Q5KDualCfg q5k_dual_shexp_cfg(int FF, int E, bool exact_order) noexcept {
    // exact_order keeps q5k_decode_cfg's WG_K for FF = 2304, E = 5120 so gate/up sums match Wave-20O 0-ULP.
    (void)FF; (void)E;
    return exact_order ? Q5KDualCfg{1, 4} : Q5KDualCfg{1, 10};
}

inline bool valid_q5k_dual_shexp_io(const void* wg, const void* wu, const void* x, const void* act, float clamp_exp,
                                    int M, int FF, int E) noexcept {
    if (!wg || !wu || !x || !act || M < 1 || M > 8 || FF < 16 || FF % 16 || E < 256 || E % 256 ||
        !(clamp_exp > 0.0f) || !(clamp_exp <= std::numeric_limits<float>::max()) ||
        ((uintptr_t(wg) | uintptr_t(wu)) & 15u) || ((uintptr_t(x) | uintptr_t(act)) & 63u) ||
        size_t(E) * 4u > kMax2dBytes || size_t(FF) > SIZE_MAX / 16u / size_t(E))
        return false;
    const size_t wb = size_t(FF / 16) * size_t(E / 256) * kQ5KTileBytes;
    const size_t xb = size_t(M) * size_t(E) * 4u, ab = size_t(M) * size_t(FF) * 4u;
    for (auto [p, b] : {std::pair<const void*, size_t>{wg, wb}, {wu, wb}, {x, xb}, {act, ab}})
        if (b > UINTPTR_MAX - uintptr_t(p)) return false;
    using dsv41_ep::ranges_overlap_bytes;
    return !ranges_overlap_bytes(act, ab, wg, wb) && !ranges_overlap_bytes(act, ab, wu, wb) &&
           !ranges_overlap_bytes(act, ab, x, xb);
}

// Wave-20V fused V3 shared-expert prefill. All six surfaces are disjoint;
// pitches are the fixed dense [M,5120] and [M,2304] layouts.
inline bool valid_q5k_dual_shexp_pf_io(const void* wg, const void* wu, const void* x_hf, const void* sx,
                                       const void* act_hf, const void* act_sx, float clamp_exp,
                                       int M, int FF, int E) noexcept {
    if (!wg || !wu || !x_hf || !sx || !act_hf || !act_sx || M < 64 || M > 512 || FF != 2304 || E != 5120 ||
        !(clamp_exp > 0.0f) || !(clamp_exp <= std::numeric_limits<float>::max()) ||
        ((uintptr_t(wg) | uintptr_t(wu)) & 15u) ||
        ((uintptr_t(x_hf) | uintptr_t(sx) | uintptr_t(act_hf) | uintptr_t(act_sx)) & 63u))
        return false;
    constexpr size_t wb = size_t(2304 / 16) * size_t(5120 / 256) * kQ5KTileBytes;
    const size_t xb = size_t(M) * 5120u * 2u, sb = size_t(M) * 160u * 4u;
    const size_t hb = size_t(M) * 2304u * 2u, ab = size_t(M) * 72u * 4u;
    const std::pair<const void*, size_t> spans[] = {
        {wg, wb}, {wu, wb}, {x_hf, xb}, {sx, sb}, {act_hf, hb}, {act_sx, ab}};
    for (int i = 0; i < 6; ++i) {
        if (spans[i].second > UINTPTR_MAX - uintptr_t(spans[i].first)) return false;
        for (int j = 0; j < i; ++j)
            if (dsv41_ep::ranges_overlap_bytes(spans[i].first, spans[i].second,
                                               spans[j].first, spans[j].second)) return false;
    }
    return true;
}

#ifndef B70_SHARED_HOST_ONLY
#ifndef B70_XE_LPG

// 16 lanes per 32-value block: lane l owns k = l and l + 16; the shifts
// rebuild load_x_pair_hf_sum's pairwise tree exactly (lane 0 holds the sum).
template<bool SWIGLU>
struct PackF16SumKernel {
    const float* a;   // X or gate
    const float* b;   // up (SwiGLU only)
    sycl::half* y;
    float* sx;
    size_t blocks;
    float limit;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    float value(size_t i) const {
        if constexpr (SWIGLU) {
            // Same formula as SwiGluClampF16Kernel (gate clamped above only).
            const float g = sycl::fmin(a[i], limit);
            const float u = sycl::fmax(-limit, sycl::fmin(b[i], limit));
            return (g / (1.0f + sycl::exp(-g))) * u;
        } else {
            return a[i];
        }
    }

    void operator()(sycl::nd_item<1> it) const {
        const size_t blk = it.get_global_linear_id() / 16;
        if (blk >= blocks) return;  // uniform per sub-group
        const auto sg = it.get_sub_group();
        const size_t l = sg.get_local_linear_id();
        const size_t i = blk * 32 + l;
        const float lo = value(i), hi = value(i + 16);
        const sycl::vec<float, 1> vlo(sycl::clamp(lo, -65504.0f, 65504.0f));
        const sycl::vec<float, 1> vhi(sycl::clamp(hi, -65504.0f, 65504.0f));
        y[i] = vlo.convert<sycl::half, sycl::rounding_mode::rte>()[0];
        y[i + 16] = vhi.convert<sycl::half, sycl::rounding_mode::rte>()[0];
        float v = lo + hi;
        #pragma unroll
        for (int d = 1; d < 16; d *= 2) {
            const float o = sycl::shift_group_left(sg, v, d);
            v = v + o;
        }
        if (l == 0) sx[blk] = v;
    }
};

// Wave-21B: one work-group per row. The first reduction is rms_norm_f32's
// sum256; each subgroup then packs whole 32-value blocks with PackF16SumKernel's
// conversion and shift_group_left reduction order.
struct RmsNormPackF16SumKernel {
    const float* x;
    const float* w;
    float* y;
    sycl::half* y_hf;
    float* sx;
    int dim;
    float eps;
    sycl::local_accessor<float, 1> partial;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    static float sum16(sycl::sub_group sg, float v) {
        v += sycl::permute_group_by_xor(sg, v, 8);
        v += sycl::permute_group_by_xor(sg, v, 4);
        v += sycl::permute_group_by_xor(sg, v, 2);
        v += sycl::permute_group_by_xor(sg, v, 1);
        return v;
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        const int local = int(it.get_local_linear_id());
        const size_t off = size_t(it.get_group(0)) * size_t(dim);
        float ss = 0.0f;
        for (int i = local; i < dim; i += 256) ss += x[off + i] * x[off + i];
        float v = sum16(sg, ss);
        if (lane == 0) partial[sg.get_group_linear_id()] = v;
        it.barrier(sycl::access::fence_space::local_space);
        const float sum = sum16(sg, partial[lane]);
        const float r = 1.0f / sycl::sqrt(sum / dim + eps);
        for (int blk = int(sg.get_group_linear_id()); blk < dim / 32; blk += 16) {
            const int col = blk * 32 + lane;
            const size_t i = off + size_t(col);
            const float lo = (x[i] * r) * w[col];
            const float hi = (x[i + 16] * r) * w[col + 16];
            y[i] = lo;
            y[i + 16] = hi;
            const sycl::vec<float, 1> vlo(sycl::clamp(lo, -65504.0f, 65504.0f));
            const sycl::vec<float, 1> vhi(sycl::clamp(hi, -65504.0f, 65504.0f));
            y_hf[i] = vlo.convert<sycl::half, sycl::rounding_mode::rte>()[0];
            y_hf[i + 16] = vhi.convert<sycl::half, sycl::rounding_mode::rte>()[0];
            float sum32 = lo + hi;
            #pragma unroll
            for (int d = 1; d < 16; d *= 2) {
                const float other = sycl::shift_group_left(sg, sum32, d);
                sum32 = sum32 + other;
            }
            if (lane == 0) sx[off / 32 + blk] = sum32;
        }
    }
};

// One work-group: WG_N 16-column tiles x MT_M panels of RP*8 rows. Each tile is
// staged once into SLM per K block and shared by the MT_M panels. WG_K = 1, so
// there is no reduction SLM and every K worker is busy for any nb.
// Wave-20P: Y may be null when CAT_HF (no FP32 store). V2 = one bw register
// block reused for the low/high half: all RP rows take the low-half DPAS into
// s[r] before the high half is unpacked (same two DPAS per row, same order, so
// identical bits); this frees 8 GRFs and allows RP = 3/4.
template<int MT_M, int WG_N, int RP, bool GROUPED, bool CAT_HF, bool V2 = false>
struct EsimdDsv41Q5KPrefillKernel {
    static_assert(MT_M >= 1 && MT_M <= 8 && WG_N >= 1 && RP >= 1 && RP <= 4 && (V2 || RP <= 2));
    static_assert(!CAT_HF || (GROUPED && WG_N % 2 == 0));
    static constexpr uint32_t STAGE = WG_N * kQ5KTileBytes;
    static constexpr uint32_t XCHG = CAT_HF ? WG_N * MT_M * RP * 512u : 0u;
    static constexpr uint32_t SLM = STAGE > XCHG ? STAGE : XCHG;
    static_assert(SLM <= 16u * 1024u, "Wave-20M keeps SLM <= 16 KiB for >= 3 WGs per Xe-core");

    const uint8_t* W;
    const sycl::half* X;
    const float* SX;
    float* Y;
    sycl::half* YH;
    float* YS;
    int M, N, K, x_pitch, y_pitch;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace dp = dense_kquant_iq4xs_dpas;
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        using hf = sycl::half;
        es::slm_init<SLM>();
        const int lane = int(it.get_local_id(0)), ln = lane % WG_N, panel = lane / WG_N;
        const int ntiles = N / 16, n_wg = (ntiles + WG_N - 1) / WG_N, nb = K / 256;
        int gn = int(it.get_group(0)), g = 0;
        if constexpr (GROUPED) {
            g = gn / n_wg;
            gn %= n_wg;
        }
        const int tile = gn * WG_N + ln;
        const bool live = tile < ntiles;
        const int row0 = (int(it.get_group(1)) * MT_M + panel) * RP * 8;
        const uint8_t* Wg = W + size_t(g) * size_t(ntiles) * size_t(nb) * kQ5KTileBytes;
        const hf* xp = X + size_t(g) * K;
        const float* sp = SX + size_t(g) * (K / 32);
        const unsigned mh = unsigned(M - 1);
        const unsigned xw = unsigned(K * 2 - 1), xpitch = unsigned(x_pitch * 2 - 1);
        const unsigned sw = unsigned(K / 32 * 4 - 1), spitch = unsigned(x_pitch / 32 * 4 - 1);
        const uint32_t slot = uint32_t(ln) * kQ5KTileBytes;

        bool rows_live[RP];
        es::simd<float, 128> acc[RP];
        #pragma unroll
        for (int r = 0; r < RP; ++r) {
            acc[r] = 0.0f;
            rows_live[r] = live && row0 + r * 8 < M;
        }
        #pragma nounroll
        for (int b = 0; b < nb; ++b) {
            if (b) es::barrier();
            if (live) {
                const uint8_t* src = Wg + (size_t(tile) * nb + b) * kQ5KTileBytes;
                for (uint32_t off = uint32_t(panel) * 256u; off < kQ5KTileBytes; off += MT_M * 256u)
                    es::slm_block_store<uint32_t, 64>(slot + off,
                        dp::load_stream_cached<uint32_t, 64>(reinterpret_cast<const uint32_t*>(src + off)));
            }
            es::barrier();
            if (!rows_live[0]) continue;
            auto hdr = dp::load_local<uint32_t, 64>(slot);
            auto qh = dp::load_local<uint32_t, 128>(slot + 256u);
            es::simd<float, 64> sxv[RP];
            #pragma unroll
            for (int r = 0; r < RP; ++r) {
                if (rows_live[r])
                    sxv[r] = esx::lsc_load_2d<float, 8, 8, 1, false, false>(
                        sp, sw, mh, spitch, b * 8, row0 + r * 8);
            }
            #pragma nounroll
            for (int grp = 0; grp < 4; ++grp) {
                auto qw = dp::load_local<uint32_t, 128>(slot + 768u + uint32_t(grp) * 512u);
                es::simd<float, 16> d1, dm1, d2, dm2;
                dp::decode_k45_scales_16(hdr, grp, d1, dm1, d2, dm2);
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int sb = grp * 2 + sub, k = b * 256 + sb * 32;
                    if constexpr (V2) {
                    es::simd<hf, 256> bw;
                    es::simd<float, 128> s[RP];
                    dp::unpack_k45_vnni_16<true>(
                        qw.template select<16, 1>(0), qw.template select<16, 1>(16),
                        qw.template select<16, 1>(32), qw.template select<16, 1>(48),
                        qh.template select<16, 1>(0), qh.template select<16, 1>(16),
                        qh.template select<16, 1>(32), qh.template select<16, 1>(48), sub * 4, sb, bw);
                    #pragma unroll
                    for (int r = 0; r < RP; ++r) {
                        if (!rows_live[r]) continue;
                        es::simd<hf, 128> a0 = esx::lsc_load_2d<hf, 16, 8, 1, false, false>(
                            xp, xw, mh, xpitch, unsigned(k), unsigned(row0 + r * 8));
                        s[r] = es::xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a0);
                    }
                    dp::unpack_k45_vnni_16<true>(
                        qw.template select<16, 1>(64), qw.template select<16, 1>(80),
                        qw.template select<16, 1>(96), qw.template select<16, 1>(112),
                        qh.template select<16, 1>(64), qh.template select<16, 1>(80),
                        qh.template select<16, 1>(96), qh.template select<16, 1>(112), sub * 4, sb, bw);
                    #pragma unroll
                    for (int r = 0; r < RP; ++r) {
                        if (!rows_live[r]) continue;
                        es::simd<hf, 128> a1 = esx::lsc_load_2d<hf, 16, 8, 1, false, false>(
                            xp, xw, mh, xpitch, unsigned(k + 16), unsigned(row0 + r * 8));
                        s[r] = es::xmx::dpas<8, 8, float>(s[r], bw, a1);
                        es::simd<float, 8> sx = sxv[r].template select<8, 8>(sb);
                        dp::scale_bias_acc_rc<8>(acc[r], s[r], sub ? d2 : d1, sub ? dm2 : dm1, sx);
                    }
                    } else {
                    es::simd<hf, 256> bw0, bw1;
                    dp::unpack_k45_vnni_16<true>(
                        qw.template select<16, 1>(0), qw.template select<16, 1>(16),
                        qw.template select<16, 1>(32), qw.template select<16, 1>(48),
                        qh.template select<16, 1>(0), qh.template select<16, 1>(16),
                        qh.template select<16, 1>(32), qh.template select<16, 1>(48), sub * 4, sb, bw0);
                    dp::unpack_k45_vnni_16<true>(
                        qw.template select<16, 1>(64), qw.template select<16, 1>(80),
                        qw.template select<16, 1>(96), qw.template select<16, 1>(112),
                        qh.template select<16, 1>(64), qh.template select<16, 1>(80),
                        qh.template select<16, 1>(96), qh.template select<16, 1>(112), sub * 4, sb, bw1);
                    #pragma unroll
                    for (int r = 0; r < RP; ++r) {
                        if (!rows_live[r]) continue;
                        const unsigned y0 = unsigned(row0 + r * 8);
                        es::simd<hf, 128> a0 =
                            esx::lsc_load_2d<hf, 16, 8, 1, false, false>(xp, xw, mh, xpitch, unsigned(k), y0);
                        es::simd<hf, 128> a1 =
                            esx::lsc_load_2d<hf, 16, 8, 1, false, false>(xp, xw, mh, xpitch, unsigned(k + 16), y0);
                        es::simd<float, 128> s = es::xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw0, a0);
                        s = es::xmx::dpas<8, 8, float>(s, bw1, a1);
                        es::simd<float, 8> sx = sxv[r].template select<8, 8>(sb);
                        dp::scale_bias_acc_rc<8>(acc[r], s, sub ? d2 : d1, sub ? dm2 : dm1, sx);
                    }
                    }
                }
            }
        }

        const int n0 = tile * 16;
        float* yp = Y ? Y + size_t(g) * N : nullptr;  // unused when Y == nullptr (CAT_HF)
        const unsigned yw = unsigned(N * 4 - 1), ypitch = unsigned(y_pitch * 4 - 1);
        #pragma unroll
        for (int r = 0; r < RP; ++r) {
            if (!rows_live[r] || !Y) continue;
            const int row = row0 + r * 8;
            if (row + 8 <= M) {
                esx::lsc_store_2d<float, 16, 8>(yp, yw, mh, ypitch, unsigned(n0), unsigned(row), acc[r]);
            } else {
                for (int i = 0; i < M - row; ++i)
                    es::block_store<float, 16>(yp + size_t(row + i) * y_pitch + n0,
                                               acc[r].template select<16, 1>(i * 16));
            }
        }
        if constexpr (CAT_HF) {
            // Exchange tiles through the (now idle) staging SLM. Lane pair
            // (2j, 2j+1) covers one 32-column block; the even lane sums it.
            es::barrier();
            #pragma unroll
            for (int r = 0; r < RP; ++r) {
                const uint32_t off = uint32_t(lane * RP + r) * 512u;
                es::slm_block_store<float, 64>(off, acc[r].template select<64, 1>(0));
                es::slm_block_store<float, 64>(off + 256u, acc[r].template select<64, 1>(64));
            }
            es::barrier();
            hf* hp = YH + size_t(g) * N;
            float* sxo = YS + size_t(g) * (N / 32);
            const unsigned hw = unsigned(N * 2 - 1), hpitch = unsigned(y_pitch * 2 - 1);
            #pragma unroll
            for (int r = 0; r < RP; ++r) {
                if (!rows_live[r]) continue;
                const int row = row0 + r * 8;
                es::simd<hf, 128> h = es::min(es::max(acc[r], -65504.0f), 65504.0f);
                if (row + 8 <= M) {
                    esx::lsc_store_2d<hf, 16, 8>(hp, hw, mh, hpitch, unsigned(n0), unsigned(row), h);
                } else {
                    for (int i = 0; i < M - row; ++i)
                        es::block_store<hf, 16>(hp + size_t(row + i) * y_pitch + n0,
                                                h.template select<16, 1>(i * 16));
                }
                if (ln % 2) continue;
                auto hi = dp::load_local<float, 128>(uint32_t((lane + 1) * RP + r) * 512u);
                es::simd<float, 128> v = acc[r] + hi;
                es::simd<float, 64> v8 = v.template select<64, 2>(0) + v.template select<64, 2>(1);
                es::simd<float, 32> v4 = v8.template select<32, 2>(0) + v8.template select<32, 2>(1);
                es::simd<float, 16> v2 = v4.template select<16, 2>(0) + v4.template select<16, 2>(1);
                es::simd<float, 8> sx = v2.template select<8, 2>(0) + v2.template select<8, 2>(1);
                const es::simd<uint32_t, 8> idx(0u, 1u);
                const es::simd<uint32_t, 8> offs = idx * uint32_t(y_pitch / 32 * 4);
                const es::simd_mask<8> mask = es::simd<int, 8>(idx) < (M - row);
                es::scatter<float, 8>(sxo + size_t(row) * (y_pitch / 32) + tile / 2, offs, sx, mask);
            }
        }
    }
};

template<int MT_M = 4, int WG_N = 4, int RP = 1, bool GROUPED = false, bool CAT_HF = false, bool V2 = false>
inline void launch_dsv41_q5k_wg1(sycl::queue& q, const uint8_t* W, const sycl::half* X, const float* SX,
                                 float* Y, sycl::half* YH, float* YS, int M, int N, int K, int G,
                                 int x_pitch, int y_pitch) {
    using Kernel = EsimdDsv41Q5KPrefillKernel<MT_M, WG_N, RP, GROUPED, CAT_HF, V2>;
    const size_t n_wg = size_t((N / 16 + WG_N - 1) / WG_N) * size_t(G);
    const size_t m_wg = (size_t(M) + MT_M * RP * 8 - 1) / (MT_M * RP * 8);
    const sycl::nd_range<2> grid({n_wg * WG_N * MT_M, m_wg}, {size_t(WG_N * MT_M), 1});
    prof_emit(q.parallel_for(grid, Kernel{W, X, SX, Y, YH, YS, M, N, K, x_pitch, y_pitch}));
}

// Wave-20R V3: cooperative SLM-unpacked bw. Per K block: every thread unpacks (tile, 64-wide K
// group) items straight from global into SLM as VNNI FP16 (WG_N * 8 KiB), barrier, then each
// panel runs V2's per-row sequence (dpas(0, bw_lo, a0), dpas(s, bw_hi, a1), scale_bias_acc_rc)
// with bw read from SLM, so the bits equal V2/Wave-20M. bw no longer lives across rows, which
// frees the s[RP] block and allows RP up to 6.
template<int MT_M, int WG_N, int RP, bool GROUPED, bool CAT_HF>
struct EsimdDsv41Q5KPrefillV3Kernel {
    static_assert(MT_M >= 1 && MT_M <= 8 && WG_N >= 1 && RP >= 1 && RP <= 6);
    static_assert(!CAT_HF || (GROUPED && WG_N % 2 == 0));
    static constexpr uint32_t BW_TILE = 16u * 256u * 2u;  // 16 columns x 256 K x FP16
    static constexpr uint32_t STAGE = WG_N * BW_TILE;
    static constexpr uint32_t XCHG = CAT_HF ? WG_N * MT_M * RP * 512u : 0u;
    static constexpr uint32_t SLM = STAGE > XCHG ? STAGE : XCHG;
    static_assert(SLM <= (WG_N == 4 && !CAT_HF ? 32u * 1024u : 16u * 1024u),
                  "V3 dense WG_N=4 allows 32 KiB; WG_N=2 and CAT_HF keep 16 KiB");

    const uint8_t* W;
    const sycl::half* X;
    const float* SX;
    float* Y;
    sycl::half* YH;
    float* YS;
    int M, N, K, x_pitch, y_pitch;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace dp = dense_kquant_iq4xs_dpas;
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        using hf = sycl::half;
        es::slm_init<SLM>();
        const int lane = int(it.get_local_id(0)), ln = lane % WG_N, panel = lane / WG_N;
        const int ntiles = N / 16, n_wg = (ntiles + WG_N - 1) / WG_N, nb = K / 256;
        int gn = int(it.get_group(0)), g = 0;
        if constexpr (GROUPED) {
            g = gn / n_wg;
            gn %= n_wg;
        }
        const int tile = gn * WG_N + ln;
        const bool live = tile < ntiles;
        const int row0 = (int(it.get_group(1)) * MT_M + panel) * RP * 8;
        const uint8_t* Wg = W + size_t(g) * size_t(ntiles) * size_t(nb) * kQ5KTileBytes;
        const hf* xp = X + size_t(g) * K;
        const float* sp = SX + size_t(g) * (K / 32);
        const unsigned mh = unsigned(M - 1);
        const unsigned xw = unsigned(K * 2 - 1), xpitch = unsigned(x_pitch * 2 - 1);
        const unsigned sw = unsigned(K / 32 * 4 - 1), spitch = unsigned(x_pitch / 32 * 4 - 1);
        const uint32_t slot = uint32_t(ln) * BW_TILE;

        bool rows_live[RP];
        es::simd<float, 128> acc[RP];
        #pragma unroll
        for (int r = 0; r < RP; ++r) {
            acc[r] = 0.0f;
            rows_live[r] = live && row0 + r * 8 < M;
        }
        #pragma nounroll
        for (int b = 0; b < nb; ++b) {
            if (b) es::barrier();
            #pragma nounroll
            for (int item = lane; item < WG_N * 4; item += WG_N * MT_M) {
                const int t = item / 4, grp = item % 4, ut = gn * WG_N + t;
                if (ut >= ntiles) continue;
                const uint32_t* src =
                    reinterpret_cast<const uint32_t*>(Wg + (size_t(ut) * nb + b) * kQ5KTileBytes);
                auto qh = dp::load_stream_cached<uint32_t, 128>(src + 64);
                auto qw = dp::load_stream_cached<uint32_t, 128>(src + 192 + grp * 128);
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int sb = grp * 2 + sub;
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        es::simd<hf, 256> bw;
                        dp::unpack_k45_vnni_16<true>(
                            qw.template select<16, 1>(h * 64), qw.template select<16, 1>(h * 64 + 16),
                            qw.template select<16, 1>(h * 64 + 32), qw.template select<16, 1>(h * 64 + 48),
                            qh.template select<16, 1>(h * 64), qh.template select<16, 1>(h * 64 + 16),
                            qh.template select<16, 1>(h * 64 + 32), qh.template select<16, 1>(h * 64 + 48),
                            sub * 4, sb, bw);
                        es::simd<uint32_t, 128> u = bw.template bit_cast_view<uint32_t>();
                        const uint32_t off = uint32_t(t) * BW_TILE + uint32_t(sb * 2 + h) * 512u;
                        es::slm_block_store<uint32_t, 64>(off, u.template select<64, 1>(0));
                        es::slm_block_store<uint32_t, 64>(off + 256u, u.template select<64, 1>(64));
                    }
                }
            }
            es::barrier();
            if (!rows_live[0]) continue;
            const auto hdr = dp::load_stream_cached<uint32_t, 64>(
                reinterpret_cast<const uint32_t*>(Wg + (size_t(tile) * nb + b) * kQ5KTileBytes));
            es::simd<float, 64> sxv[RP];
            #pragma unroll
            for (int r = 0; r < RP; ++r) {
                if (rows_live[r])
                    sxv[r] = esx::lsc_load_2d<float, 8, 8, 1, false, false>(
                        sp, sw, mh, spitch, b * 8, row0 + r * 8);
            }
            #pragma nounroll
            for (int grp = 0; grp < 4; ++grp) {
                es::simd<float, 16> d1, dm1, d2, dm2;
                dp::decode_k45_scales_16(hdr, grp, d1, dm1, d2, dm2);
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int sb = grp * 2 + sub, k = b * 256 + sb * 32;
                    const uint32_t off = slot + uint32_t(sb * 2) * 512u;
                    es::simd<uint32_t, 128> u0 = dp::load_local<uint32_t, 128>(off);
                    es::simd<uint32_t, 128> u1 = dp::load_local<uint32_t, 128>(off + 512u);
                    const es::simd<hf, 256> bw0 = u0.template bit_cast_view<hf>();
                    const es::simd<hf, 256> bw1 = u1.template bit_cast_view<hf>();
                    #pragma unroll
                    for (int r = 0; r < RP; ++r) {
                        if (!rows_live[r]) continue;
                        const unsigned y0 = unsigned(row0 + r * 8);
                        es::simd<hf, 128> a0 =
                            esx::lsc_load_2d<hf, 16, 8, 1, false, false>(xp, xw, mh, xpitch, unsigned(k), y0);
                        es::simd<float, 128> s = es::xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw0, a0);
                        es::simd<hf, 128> a1 =
                            esx::lsc_load_2d<hf, 16, 8, 1, false, false>(xp, xw, mh, xpitch, unsigned(k + 16), y0);
                        s = es::xmx::dpas<8, 8, float>(s, bw1, a1);
                        es::simd<float, 8> sx = sxv[r].template select<8, 8>(sb);
                        dp::scale_bias_acc_rc<8>(acc[r], s, sub ? d2 : d1, sub ? dm2 : dm1, sx);
                    }
                }
            }
        }

        const int n0 = tile * 16;
        float* yp = Y ? Y + size_t(g) * N : nullptr;
        const unsigned yw = unsigned(N * 4 - 1), ypitch = unsigned(y_pitch * 4 - 1);
        #pragma unroll
        for (int r = 0; r < RP; ++r) {
            if (!rows_live[r] || !Y) continue;
            const int row = row0 + r * 8;
            if (row + 8 <= M) {
                esx::lsc_store_2d<float, 16, 8>(yp, yw, mh, ypitch, unsigned(n0), unsigned(row), acc[r]);
            } else {
                for (int i = 0; i < M - row; ++i)
                    es::block_store<float, 16>(yp + size_t(row + i) * y_pitch + n0,
                                               acc[r].template select<16, 1>(i * 16));
            }
        }
        if constexpr (CAT_HF) {
            // Same exchange as the V2 kernel (the bw SLM is idle after this barrier).
            es::barrier();
            #pragma unroll
            for (int r = 0; r < RP; ++r) {
                const uint32_t off = uint32_t(lane * RP + r) * 512u;
                es::slm_block_store<float, 64>(off, acc[r].template select<64, 1>(0));
                es::slm_block_store<float, 64>(off + 256u, acc[r].template select<64, 1>(64));
            }
            es::barrier();
            hf* hp = YH + size_t(g) * N;
            float* sxo = YS + size_t(g) * (N / 32);
            const unsigned hw = unsigned(N * 2 - 1), hpitch = unsigned(y_pitch * 2 - 1);
            #pragma unroll
            for (int r = 0; r < RP; ++r) {
                if (!rows_live[r]) continue;
                const int row = row0 + r * 8;
                es::simd<hf, 128> h = es::min(es::max(acc[r], -65504.0f), 65504.0f);
                if (row + 8 <= M) {
                    esx::lsc_store_2d<hf, 16, 8>(hp, hw, mh, hpitch, unsigned(n0), unsigned(row), h);
                } else {
                    for (int i = 0; i < M - row; ++i)
                        es::block_store<hf, 16>(hp + size_t(row + i) * y_pitch + n0,
                                                h.template select<16, 1>(i * 16));
                }
                if (ln % 2) continue;
                auto hi = dp::load_local<float, 128>(uint32_t((lane + 1) * RP + r) * 512u);
                es::simd<float, 128> v = acc[r] + hi;
                es::simd<float, 64> v8 = v.template select<64, 2>(0) + v.template select<64, 2>(1);
                es::simd<float, 32> v4 = v8.template select<32, 2>(0) + v8.template select<32, 2>(1);
                es::simd<float, 16> v2 = v4.template select<16, 2>(0) + v4.template select<16, 2>(1);
                es::simd<float, 8> sx = v2.template select<8, 2>(0) + v2.template select<8, 2>(1);
                const es::simd<uint32_t, 8> idx(0u, 1u);
                const es::simd<uint32_t, 8> offs = idx * uint32_t(y_pitch / 32 * 4);
                const es::simd_mask<8> mask = es::simd<int, 8>(idx) < (M - row);
                es::scatter<float, 8>(sxo + size_t(row) * (y_pitch / 32) + tile / 2, offs, sx, mask);
            }
        }
    }
};

template<int MT_M, int WG_N, int RP, bool GROUPED = false, bool CAT_HF = false>
inline void launch_dsv41_q5k_v3(sycl::queue& q, const uint8_t* W, const sycl::half* X, const float* SX,
                                float* Y, sycl::half* YH, float* YS, int M, int N, int K, int G,
                                int x_pitch, int y_pitch) {
    using Kernel = EsimdDsv41Q5KPrefillV3Kernel<MT_M, WG_N, RP, GROUPED, CAT_HF>;
    const size_t n_wg = size_t((N / 16 + WG_N - 1) / WG_N) * size_t(G);
    const size_t m_wg = (size_t(M) + MT_M * RP * 8 - 1) / (MT_M * RP * 8);
    const sycl::nd_range<2> grid({n_wg * WG_N * MT_M, m_wg}, {size_t(WG_N * MT_M), 1});
    prof_emit(q.parallel_for(grid, Kernel{W, X, SX, Y, YH, YS, M, N, K, x_pitch, y_pitch}));
}

// Wave-20Z V4: V3's arithmetic and traversal with two bounded changes. A single two-block LSC
// load supplies a0/a1, and STAGE_SCALES lets each unpacker decode one (tile, grp) header into SLM
// instead of repeating that decode in every M panel. DPAS and scale_bias_acc_rc order is unchanged.
template<int MT_M, int WG_N, int RP, bool GROUPED, bool CAT_HF, bool STAGE_SCALES>
struct EsimdDsv41Q5KPrefillV4Kernel {
    static_assert(MT_M >= 1 && MT_M <= 8 && WG_N >= 1 && RP >= 1 && RP <= 6);
    static_assert(!CAT_HF || (GROUPED && WG_N % 2 == 0));
    static_assert(WG_N == 2 || !STAGE_SCALES, "WG4 uses its full 32 KiB for unpacked weights");
    static constexpr uint32_t BW_TILE = 16u * 256u * 2u;
    static constexpr uint32_t STAGE = WG_N * BW_TILE;
    static constexpr uint32_t SCALE_TILE = 4u * 4u * 16u * sizeof(float);
    static constexpr uint32_t SCALES = STAGE_SCALES ? WG_N * SCALE_TILE : 0u;
    static constexpr uint32_t XCHG = CAT_HF ? WG_N * MT_M * RP * 512u : 0u;
    static constexpr uint32_t SLM = STAGE + SCALES > XCHG ? STAGE + SCALES : XCHG;
    static_assert(SLM <= 32u * 1024u, "V4 stays within 32 KiB SLM");

    const uint8_t* W;
    const sycl::half* X;
    const float* SX;
    float* Y;
    sycl::half* YH;
    float* YS;
    int M, N, K, x_pitch, y_pitch;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace dp = dense_kquant_iq4xs_dpas;
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        using hf = sycl::half;
        es::slm_init<SLM>();
        const int lane = int(it.get_local_id(0)), ln = lane % WG_N, panel = lane / WG_N;
        const int ntiles = N / 16, n_wg = (ntiles + WG_N - 1) / WG_N, nb = K / 256;
        int gn = int(it.get_group(0)), g = 0;
        if constexpr (GROUPED) {
            g = gn / n_wg;
            gn %= n_wg;
        }
        const int tile = gn * WG_N + ln;
        const bool live = tile < ntiles;
        const int row0 = (int(it.get_group(1)) * MT_M + panel) * RP * 8;
        const uint8_t* Wg = W + size_t(g) * size_t(ntiles) * size_t(nb) * kQ5KTileBytes;
        const hf* xp = X + size_t(g) * K;
        const float* sp = SX + size_t(g) * (K / 32);
        const unsigned mh = unsigned(M - 1);
        const unsigned xw = unsigned(K * 2 - 1), xpitch = unsigned(x_pitch * 2 - 1);
        const unsigned sw = unsigned(K / 32 * 4 - 1), spitch = unsigned(x_pitch / 32 * 4 - 1);
        const uint32_t slot = uint32_t(ln) * BW_TILE;

        bool rows_live[RP];
        es::simd<float, 128> acc[RP];
        #pragma unroll
        for (int r = 0; r < RP; ++r) {
            acc[r] = 0.0f;
            rows_live[r] = live && row0 + r * 8 < M;
        }
        #pragma nounroll
        for (int b = 0; b < nb; ++b) {
            if (b) es::barrier();
            #pragma nounroll
            for (int item = lane; item < WG_N * 4; item += WG_N * MT_M) {
                const int t = item / 4, grp = item % 4, ut = gn * WG_N + t;
                if (ut >= ntiles) continue;
                const uint32_t* src =
                    reinterpret_cast<const uint32_t*>(Wg + (size_t(ut) * nb + b) * kQ5KTileBytes);
                auto qh = dp::load_stream_cached<uint32_t, 128>(src + 64);
                auto qw = dp::load_stream_cached<uint32_t, 128>(src + 192 + grp * 128);
                if constexpr (STAGE_SCALES) {
                    const auto hdr = dp::load_stream_cached<uint32_t, 64>(src);
                    es::simd<float, 16> d1, dm1, d2, dm2;
                    dp::decode_k45_scales_16(hdr, grp, d1, dm1, d2, dm2);
                    const uint32_t off = STAGE + uint32_t(t) * SCALE_TILE + uint32_t(grp) * 256u;
                    es::slm_block_store<float, 16>(off, d1);
                    es::slm_block_store<float, 16>(off + 64u, dm1);
                    es::slm_block_store<float, 16>(off + 128u, d2);
                    es::slm_block_store<float, 16>(off + 192u, dm2);
                }
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int sb = grp * 2 + sub;
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        es::simd<hf, 256> bw;
                        dp::unpack_k45_vnni_16<true>(
                            qw.template select<16, 1>(h * 64), qw.template select<16, 1>(h * 64 + 16),
                            qw.template select<16, 1>(h * 64 + 32), qw.template select<16, 1>(h * 64 + 48),
                            qh.template select<16, 1>(h * 64), qh.template select<16, 1>(h * 64 + 16),
                            qh.template select<16, 1>(h * 64 + 32), qh.template select<16, 1>(h * 64 + 48),
                            sub * 4, sb, bw);
                        es::simd<uint32_t, 128> u = bw.template bit_cast_view<uint32_t>();
                        const uint32_t off = uint32_t(t) * BW_TILE + uint32_t(sb * 2 + h) * 512u;
                        es::slm_block_store<uint32_t, 64>(off, u.template select<64, 1>(0));
                        es::slm_block_store<uint32_t, 64>(off + 256u, u.template select<64, 1>(64));
                    }
                }
            }
            es::barrier();
            if (!rows_live[0]) continue;
            es::simd<uint32_t, 64> hdr;
            if constexpr (!STAGE_SCALES) {
                hdr = dp::load_stream_cached<uint32_t, 64>(
                    reinterpret_cast<const uint32_t*>(Wg + (size_t(tile) * nb + b) * kQ5KTileBytes));
            }
            es::simd<float, 64> sxv[RP];
            #pragma unroll
            for (int r = 0; r < RP; ++r) {
                if (rows_live[r])
                    sxv[r] = esx::lsc_load_2d<float, 8, 8, 1, false, false>(
                        sp, sw, mh, spitch, b * 8, row0 + r * 8);
            }
            #pragma nounroll
            for (int grp = 0; grp < 4; ++grp) {
                es::simd<float, 16> d1, dm1, d2, dm2;
                if constexpr (STAGE_SCALES) {
                    const uint32_t off = STAGE + uint32_t(ln) * SCALE_TILE + uint32_t(grp) * 256u;
                    d1 = dp::load_local<float, 16>(off);
                    dm1 = dp::load_local<float, 16>(off + 64u);
                    d2 = dp::load_local<float, 16>(off + 128u);
                    dm2 = dp::load_local<float, 16>(off + 192u);
                } else {
                    dp::decode_k45_scales_16(hdr, grp, d1, dm1, d2, dm2);
                }
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int sb = grp * 2 + sub, k = b * 256 + sb * 32;
                    const uint32_t off = slot + uint32_t(sb * 2) * 512u;
                    es::simd<uint32_t, 128> u0 = dp::load_local<uint32_t, 128>(off);
                    es::simd<uint32_t, 128> u1 = dp::load_local<uint32_t, 128>(off + 512u);
                    const es::simd<hf, 256> bw0 = u0.template bit_cast_view<hf>();
                    const es::simd<hf, 256> bw1 = u1.template bit_cast_view<hf>();
                    #pragma unroll
                    for (int r = 0; r < RP; ++r) {
                        if (!rows_live[r]) continue;
                        const unsigned y0 = unsigned(row0 + r * 8);
                        es::simd<hf, 256> av =
                            esx::lsc_load_2d<hf, 16, 8, 2, false, false>(xp, xw, mh, xpitch, unsigned(k), y0);
                        const es::simd<hf, 128> a0 = av.template select<128, 1>(0);
                        const es::simd<hf, 128> a1 = av.template select<128, 1>(128);
                        es::simd<float, 128> s = es::xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw0, a0);
                        s = es::xmx::dpas<8, 8, float>(s, bw1, a1);
                        es::simd<float, 8> sx = sxv[r].template select<8, 8>(sb);
                        dp::scale_bias_acc_rc<8>(acc[r], s, sub ? d2 : d1, sub ? dm2 : dm1, sx);
                    }
                }
            }
        }

        const int n0 = tile * 16;
        float* yp = Y ? Y + size_t(g) * N : nullptr;
        const unsigned yw = unsigned(N * 4 - 1), ypitch = unsigned(y_pitch * 4 - 1);
        #pragma unroll
        for (int r = 0; r < RP; ++r) {
            if (!rows_live[r] || !Y) continue;
            const int row = row0 + r * 8;
            if (row + 8 <= M) {
                esx::lsc_store_2d<float, 16, 8>(yp, yw, mh, ypitch, unsigned(n0), unsigned(row), acc[r]);
            } else {
                for (int i = 0; i < M - row; ++i)
                    es::block_store<float, 16>(yp + size_t(row + i) * y_pitch + n0,
                                               acc[r].template select<16, 1>(i * 16));
            }
        }
        if constexpr (CAT_HF) {
            es::barrier();
            #pragma unroll
            for (int r = 0; r < RP; ++r) {
                const uint32_t off = uint32_t(lane * RP + r) * 512u;
                es::slm_block_store<float, 64>(off, acc[r].template select<64, 1>(0));
                es::slm_block_store<float, 64>(off + 256u, acc[r].template select<64, 1>(64));
            }
            es::barrier();
            hf* hp = YH + size_t(g) * N;
            float* sxo = YS + size_t(g) * (N / 32);
            const unsigned hw = unsigned(N * 2 - 1), hpitch = unsigned(y_pitch * 2 - 1);
            #pragma unroll
            for (int r = 0; r < RP; ++r) {
                if (!rows_live[r]) continue;
                const int row = row0 + r * 8;
                es::simd<hf, 128> h = es::min(es::max(acc[r], -65504.0f), 65504.0f);
                if (row + 8 <= M) {
                    esx::lsc_store_2d<hf, 16, 8>(hp, hw, mh, hpitch, unsigned(n0), unsigned(row), h);
                } else {
                    for (int i = 0; i < M - row; ++i)
                        es::block_store<hf, 16>(hp + size_t(row + i) * y_pitch + n0,
                                                h.template select<16, 1>(i * 16));
                }
                if (ln % 2) continue;
                auto hi = dp::load_local<float, 128>(uint32_t((lane + 1) * RP + r) * 512u);
                es::simd<float, 128> v = acc[r] + hi;
                es::simd<float, 64> v8 = v.template select<64, 2>(0) + v.template select<64, 2>(1);
                es::simd<float, 32> v4 = v8.template select<32, 2>(0) + v8.template select<32, 2>(1);
                es::simd<float, 16> v2 = v4.template select<16, 2>(0) + v4.template select<16, 2>(1);
                es::simd<float, 8> sx = v2.template select<8, 2>(0) + v2.template select<8, 2>(1);
                const es::simd<uint32_t, 8> idx(0u, 1u);
                const es::simd<uint32_t, 8> offs = idx * uint32_t(y_pitch / 32 * 4);
                const es::simd_mask<8> mask = es::simd<int, 8>(idx) < (M - row);
                es::scatter<float, 8>(sxo + size_t(row) * (y_pitch / 32) + tile / 2, offs, sx, mask);
            }
        }
    }
};

// Wave-21D V5 candidates. NT=2 shares each two-block activation load between adjacent N tiles;
// PREFETCH brings the next K block's header/qh/ql into cache before the current unpack. DPAS and
// scale_bias_acc_rc order remain V4's, so every variant is bit-identical by construction.
template<int MT_M, int RP, bool GROUPED, bool CAT_HF, int N_TILES, bool PREFETCH>
struct EsimdDsv41Q5KPrefillV5Kernel {
    static constexpr int WG_N = 2;
    static_assert(MT_M == 8 && (RP == 2 || RP == 4) && (N_TILES == 1 || N_TILES == 2));
    static_assert(!PREFETCH || N_TILES == 1);
    static_assert(!CAT_HF || GROUPED);
    static constexpr uint32_t BW_TILE = 16u * 256u * 2u;
    static constexpr uint32_t STAGE = WG_N * N_TILES * BW_TILE;
    static constexpr uint32_t SCALE_TILE = 4u * 4u * 16u * sizeof(float);
    static constexpr uint32_t SCALES = WG_N * N_TILES * SCALE_TILE;
    static constexpr uint32_t XCHG = CAT_HF && N_TILES == 1 ? WG_N * MT_M * RP * 512u : 0u;
    static constexpr uint32_t SLM = STAGE + SCALES > XCHG ? STAGE + SCALES : XCHG;
    static_assert(SLM <= 40u * 1024u);

    const uint8_t* W;
    const sycl::half* X;
    const float* SX;
    float* Y;
    sycl::half* YH;
    float* YS;
    int M, N, K, x_pitch, y_pitch;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace dp = dense_kquant_iq4xs_dpas;
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        using hf = sycl::half;
        es::slm_init<SLM>();
        const int lane = int(it.get_local_id(0)), ln = lane % WG_N, panel = lane / WG_N;
        const int ntiles = N / 16, n_wg = (ntiles + WG_N * N_TILES - 1) / (WG_N * N_TILES), nb = K / 256;
        int gn = int(it.get_group(0)), g = 0;
        if constexpr (GROUPED) {
            g = gn / n_wg;
            gn %= n_wg;
        }
        const int tile = (gn * WG_N + ln) * N_TILES;
        const bool live = tile < ntiles;
        const int row0 = (int(it.get_group(1)) * MT_M + panel) * RP * 8;
        const uint8_t* Wg = W + size_t(g) * size_t(ntiles) * size_t(nb) * kQ5KTileBytes;
        const hf* xp = X + size_t(g) * K;
        const float* sp = SX + size_t(g) * (K / 32);
        const unsigned mh = unsigned(M - 1);
        const unsigned xw = unsigned(K * 2 - 1), xpitch = unsigned(x_pitch * 2 - 1);
        const unsigned sw = unsigned(K / 32 * 4 - 1), spitch = unsigned(x_pitch / 32 * 4 - 1);

        bool rows_live[RP];
        es::simd<float, 128> acc[N_TILES][RP];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt)
            #pragma unroll
            for (int r = 0; r < RP; ++r) {
                acc[nt][r] = 0.0f;
                if (nt == 0) rows_live[r] = live && row0 + r * 8 < M;
            }
        #pragma nounroll
        for (int b = 0; b < nb; ++b) {
            if (b) es::barrier();
            #pragma nounroll
            for (int item = lane; item < WG_N * N_TILES * 4; item += WG_N * MT_M) {
                const int t = item / 4, grp = item % 4, ut = gn * WG_N * N_TILES + t;
                if (ut >= ntiles) continue;
                const uint32_t* src =
                    reinterpret_cast<const uint32_t*>(Wg + (size_t(ut) * nb + b) * kQ5KTileBytes);
                if constexpr (PREFETCH) {
                    if (b + 1 < nb) {
                        const uint32_t* next = src + (kQ5KTileBytes / 4);
                        constexpr auto cc = esx::cache_hint::cached;
                        esx::lsc_prefetch<uint32_t, 64, esx::lsc_data_size::default_size, cc, cc>(next);
                        esx::lsc_prefetch<uint32_t, 64, esx::lsc_data_size::default_size, cc, cc>(next + 64);
                        esx::lsc_prefetch<uint32_t, 64, esx::lsc_data_size::default_size, cc, cc>(next + 128);
                        esx::lsc_prefetch<uint32_t, 64, esx::lsc_data_size::default_size, cc, cc>(
                            next + 192 + grp * 128);
                        esx::lsc_prefetch<uint32_t, 64, esx::lsc_data_size::default_size, cc, cc>(
                            next + 256 + grp * 128);
                    }
                }
                auto qh = dp::load_stream_cached<uint32_t, 128>(src + 64);
                auto qw = dp::load_stream_cached<uint32_t, 128>(src + 192 + grp * 128);
                const auto hdr = dp::load_stream_cached<uint32_t, 64>(src);
                es::simd<float, 16> d1, dm1, d2, dm2;
                dp::decode_k45_scales_16(hdr, grp, d1, dm1, d2, dm2);
                const uint32_t soff = STAGE + uint32_t(t) * SCALE_TILE + uint32_t(grp) * 256u;
                es::slm_block_store<float, 16>(soff, d1);
                es::slm_block_store<float, 16>(soff + 64u, dm1);
                es::slm_block_store<float, 16>(soff + 128u, d2);
                es::slm_block_store<float, 16>(soff + 192u, dm2);
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int sb = grp * 2 + sub;
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        es::simd<hf, 256> bw;
                        dp::unpack_k45_vnni_16<true>(
                            qw.template select<16, 1>(h * 64), qw.template select<16, 1>(h * 64 + 16),
                            qw.template select<16, 1>(h * 64 + 32), qw.template select<16, 1>(h * 64 + 48),
                            qh.template select<16, 1>(h * 64), qh.template select<16, 1>(h * 64 + 16),
                            qh.template select<16, 1>(h * 64 + 32), qh.template select<16, 1>(h * 64 + 48),
                            sub * 4, sb, bw);
                        es::simd<uint32_t, 128> u = bw.template bit_cast_view<uint32_t>();
                        const uint32_t off = uint32_t(t) * BW_TILE + uint32_t(sb * 2 + h) * 512u;
                        es::slm_block_store<uint32_t, 64>(off, u.template select<64, 1>(0));
                        es::slm_block_store<uint32_t, 64>(off + 256u, u.template select<64, 1>(64));
                    }
                }
            }
            es::barrier();
            if (!rows_live[0]) continue;
            es::simd<float, 64> sxv[RP];
            #pragma unroll
            for (int r = 0; r < RP; ++r)
                if (rows_live[r])
                    sxv[r] = esx::lsc_load_2d<float, 8, 8, 1, false, false>(
                        sp, sw, mh, spitch, b * 8, row0 + r * 8);
            #pragma nounroll
            for (int grp = 0; grp < 4; ++grp) {
                es::simd<float, 16> d1[N_TILES], dm1[N_TILES], d2[N_TILES], dm2[N_TILES];
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const uint32_t off = STAGE + uint32_t(ln * N_TILES + nt) * SCALE_TILE + uint32_t(grp) * 256u;
                    d1[nt] = dp::load_local<float, 16>(off);
                    dm1[nt] = dp::load_local<float, 16>(off + 64u);
                    d2[nt] = dp::load_local<float, 16>(off + 128u);
                    dm2[nt] = dp::load_local<float, 16>(off + 192u);
                }
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int sb = grp * 2 + sub, k = b * 256 + sb * 32;
                    es::simd<uint32_t, 128> u0[N_TILES], u1[N_TILES];
                    #pragma unroll
                    for (int nt = 0; nt < N_TILES; ++nt) {
                        const uint32_t off = uint32_t(ln * N_TILES + nt) * BW_TILE + uint32_t(sb * 2) * 512u;
                        u0[nt] = dp::load_local<uint32_t, 128>(off);
                        u1[nt] = dp::load_local<uint32_t, 128>(off + 512u);
                    }
                    #pragma unroll
                    for (int r = 0; r < RP; ++r) {
                        if (!rows_live[r]) continue;
                        const unsigned y0 = unsigned(row0 + r * 8);
                        es::simd<hf, 256> av =
                            esx::lsc_load_2d<hf, 16, 8, 2, false, false>(xp, xw, mh, xpitch, unsigned(k), y0);
                        const es::simd<hf, 128> a0 = av.template select<128, 1>(0);
                        const es::simd<hf, 128> a1 = av.template select<128, 1>(128);
                        #pragma unroll
                        for (int nt = 0; nt < N_TILES; ++nt) {
                            const es::simd<hf, 256> bw0 = u0[nt].template bit_cast_view<hf>();
                            const es::simd<hf, 256> bw1 = u1[nt].template bit_cast_view<hf>();
                            es::simd<float, 128> s = es::xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw0, a0);
                            s = es::xmx::dpas<8, 8, float>(s, bw1, a1);
                            es::simd<float, 8> sx = sxv[r].template select<8, 8>(sb);
                            dp::scale_bias_acc_rc<8>(acc[nt][r], s, sub ? d2[nt] : d1[nt],
                                                    sub ? dm2[nt] : dm1[nt], sx);
                        }
                    }
                }
            }
        }

        float* yp = Y ? Y + size_t(g) * N : nullptr;
        const unsigned yw = unsigned(N * 4 - 1), ypitch = unsigned(y_pitch * 4 - 1);
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int n0 = (tile + nt) * 16;
            #pragma unroll
            for (int r = 0; r < RP; ++r) {
                if (!rows_live[r] || !Y) continue;
                const int row = row0 + r * 8;
                if (row + 8 <= M)
                    esx::lsc_store_2d<float, 16, 8>(yp, yw, mh, ypitch, unsigned(n0), unsigned(row), acc[nt][r]);
                else
                    for (int i = 0; i < M - row; ++i)
                        es::block_store<float, 16>(yp + size_t(row + i) * y_pitch + n0,
                                                   acc[nt][r].template select<16, 1>(i * 16));
            }
        }
        if constexpr (CAT_HF && N_TILES == 1) {
            es::barrier();
            #pragma unroll
            for (int r = 0; r < RP; ++r) {
                const uint32_t off = uint32_t(lane * RP + r) * 512u;
                es::slm_block_store<float, 64>(off, acc[0][r].template select<64, 1>(0));
                es::slm_block_store<float, 64>(off + 256u, acc[0][r].template select<64, 1>(64));
            }
            es::barrier();
        }
        if constexpr (CAT_HF) {
            hf* hp = YH + size_t(g) * N;
            float* sxo = YS + size_t(g) * (N / 32);
            const unsigned hw = unsigned(N * 2 - 1), hpitch = unsigned(y_pitch * 2 - 1);
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int n0 = (tile + nt) * 16;
                #pragma unroll
                for (int r = 0; r < RP; ++r) {
                    if (!rows_live[r]) continue;
                    const int row = row0 + r * 8;
                    es::simd<hf, 128> h = es::min(es::max(acc[nt][r], -65504.0f), 65504.0f);
                    if (row + 8 <= M)
                        esx::lsc_store_2d<hf, 16, 8>(hp, hw, mh, hpitch, unsigned(n0), unsigned(row), h);
                    else
                        for (int i = 0; i < M - row; ++i)
                            es::block_store<hf, 16>(hp + size_t(row + i) * y_pitch + n0,
                                                    h.template select<16, 1>(i * 16));
                }
            }
            #pragma unroll
            for (int r = 0; r < RP; ++r) {
                if constexpr (N_TILES == 1) {
                    if (ln % 2) continue;
                }
                if (!rows_live[r]) continue;
                const int row = row0 + r * 8;
                es::simd<float, 128> hi;
                if constexpr (N_TILES == 1)
                    hi = dp::load_local<float, 128>(uint32_t((lane + 1) * RP + r) * 512u);
                else
                    hi = acc[1][r];
                es::simd<float, 128> v = acc[0][r] + hi;
                es::simd<float, 64> v8 = v.template select<64, 2>(0) + v.template select<64, 2>(1);
                es::simd<float, 32> v4 = v8.template select<32, 2>(0) + v8.template select<32, 2>(1);
                es::simd<float, 16> v2 = v4.template select<16, 2>(0) + v4.template select<16, 2>(1);
                es::simd<float, 8> sx = v2.template select<8, 2>(0) + v2.template select<8, 2>(1);
                const es::simd<uint32_t, 8> idx(0u, 1u);
                const es::simd<uint32_t, 8> offs = idx * uint32_t(y_pitch / 32 * 4);
                const es::simd_mask<8> mask = es::simd<int, 8>(idx) < (M - row);
                es::scatter<float, 8>(sxo + size_t(row) * (y_pitch / 32) + tile / 2, offs, sx, mask);
            }
        }
    }
};

template<int MT_M, int RP, bool GROUPED = false, bool CAT_HF = false, int N_TILES = 1, bool PREFETCH = false>
inline void launch_dsv41_q5k_v5(sycl::queue& q, const uint8_t* W, const sycl::half* X, const float* SX,
                                float* Y, sycl::half* YH, float* YS, int M, int N, int K, int G,
                                int x_pitch, int y_pitch) {
    using Kernel = EsimdDsv41Q5KPrefillV5Kernel<MT_M, RP, GROUPED, CAT_HF, N_TILES, PREFETCH>;
    if (N <= 0 || N % (16 * N_TILES) != 0 || K <= 0 || K % 256 != 0 || M <= 0)
        throw std::invalid_argument("DSV41 Q5_K V5 invalid shape");
    constexpr int WG_N = 2;
    const size_t n_wg = size_t((N / 16 + WG_N * N_TILES - 1) / (WG_N * N_TILES)) * size_t(G);
    const size_t m_wg = (size_t(M) + MT_M * RP * 8 - 1) / (MT_M * RP * 8);
    const sycl::nd_range<2> grid({n_wg * WG_N * MT_M, m_wg}, {size_t(WG_N * MT_M), 1});
    prof_emit(q.parallel_for(grid, Kernel{W, X, SX, Y, YH, YS, M, N, K, x_pitch, y_pitch}));
}

inline void launch_dsv41_q5k_v5_candidate(int candidate, sycl::queue& q, const uint8_t* W,
                                          const sycl::half* X, const float* SX, float* Y, sycl::half* YH,
                                          float* YS, int M, int N, int K, int G, int x_pitch, int y_pitch) {
    const bool grouped = G == 8;
    if (candidate == 1) {
        if (grouped)
            launch_dsv41_q5k_v5<8, 4, true, true, 1, true>(q, W, X, SX, Y, YH, YS, M, N, K, G, x_pitch, y_pitch);
        else
            throw std::invalid_argument("DSV41 dense Q5_K next-K prefetch rejected on Card 5");
    } else if (candidate == 3) {
        if (grouped)
            launch_dsv41_q5k_v5<8, 2, true, true, 2, false>(q, W, X, SX, Y, YH, YS, M, N, K, G, x_pitch, y_pitch);
        else
            launch_dsv41_q5k_v5<8, 2, false, false, 2, false>(q, W, X, SX, Y, YH, YS, M, N, K, G, x_pitch, y_pitch);
    } else {
        throw std::invalid_argument("DSV41 Q5_K V5 candidate");
    }
}

template<int MT_M, int WG_N, int RP, bool GROUPED = false, bool CAT_HF = false, bool STAGE_SCALES = true>
inline void launch_dsv41_q5k_v4(sycl::queue& q, const uint8_t* W, const sycl::half* X, const float* SX,
                                float* Y, sycl::half* YH, float* YS, int M, int N, int K, int G,
                                int x_pitch, int y_pitch) {
    using Kernel = EsimdDsv41Q5KPrefillV4Kernel<MT_M, WG_N, RP, GROUPED, CAT_HF, STAGE_SCALES>;
    const size_t n_wg = size_t((N / 16 + WG_N - 1) / WG_N) * size_t(G);
    const size_t m_wg = (size_t(M) + MT_M * RP * 8 - 1) / (MT_M * RP * 8);
    const sycl::nd_range<2> grid({n_wg * WG_N * MT_M, m_wg}, {size_t(WG_N * MT_M), 1});
    prof_emit(q.parallel_for(grid, Kernel{W, X, SX, Y, YH, YS, M, N, K, x_pitch, y_pitch}));
}

// Wave-20Q. A work-item owns both halves of a 32-column activation block.
// Each 8x64 X panel feeds four projections (gate/up on each half). No SLM,
// cross-thread exchange, or intermediate FP32 gate/up surfaces.
template<int MT_M, int WG_N, int RP>
struct EsimdDsv41Q5KDualShexpPrefillKernel {
    static_assert(MT_M > 0 && WG_N > 0 && RP == 2); // RP adjacent 16-column tiles
    const uint32_t* gate;
    const uint32_t* up;
    const sycl::half* X;
    const float* SX;
    sycl::half* act_hf;
    float* act_sx;
    float limit;
    int M, FF, E;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace dp = dense_kquant_iq4xs_dpas;
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        using hf = sycl::half;
        const int block = int(it.get_global_id(0)), row = int(it.get_global_id(1)) * 8;
        if (block >= FF / 32 || row >= M) return;
        const unsigned mh = M - 1, xw = E * 2 - 1, sw = E / 32 * 4 - 1, hw = FF * 2 - 1;
        const int nb = E / 256;
        es::simd<float, 128> acc[2 * RP];
        #pragma unroll
        for (int w = 0; w < 2 * RP; ++w) acc[w] = 0.0f;
        #pragma nounroll
        for (int b = 0; b < nb; ++b) {
            auto sums = esx::lsc_load_2d<float, 8, 8, 1, false, false>(SX, sw, mh, sw, b * 8, row);
            #pragma nounroll
            for (int grp = 0; grp < 4; ++grp) {
                es::simd<hf, 128> a0[2], a1[2];
                es::simd<float, 8> sx[2];
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int sb = grp * 2 + sub, k = b * 256 + sb * 32;
                    a0[sub] = esx::lsc_load_2d<hf, 16, 8, 1, false, false>(X, xw, mh, xw, k, row);
                    a1[sub] = esx::lsc_load_2d<hf, 16, 8, 1, false, false>(X, xw, mh, xw, k + 16, row);
                    sx[sub] = sums.template select<8, 8>(sb);
                }
                // Keep just one projection's weights live. Static accumulator
                // indices avoid an indirect register array or a rotating copy.
                #pragma nounroll
                for (int w = 0; w < 2 * RP; ++w) {
                    const size_t tile = size_t(block * RP + w / 2) * nb + b;
                    const auto* p = ((w & 1) ? up : gate) + tile * (kQ5KTileBytes / 4);
                    auto hdr = dp::load_stream_cached<uint32_t, 64>(p);
                    auto qh = dp::load_stream_cached<uint32_t, 128>(p + 64);
                    auto qw = dp::load_stream_cached<uint32_t, 128>(p + 192 + grp * 128);
                    es::simd<float, 16> d1, dm1, d2, dm2;
                    dp::decode_k45_scales_16(hdr, grp, d1, dm1, d2, dm2);
                    #pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int sb = grp * 2 + sub;
                        es::simd<hf, 256> bw;
                        dp::unpack_k45_vnni_16<true>(
                            qw.template select<16, 1>(0), qw.template select<16, 1>(16),
                            qw.template select<16, 1>(32), qw.template select<16, 1>(48),
                            qh.template select<16, 1>(0), qh.template select<16, 1>(16),
                            qh.template select<16, 1>(32), qh.template select<16, 1>(48), sub * 4, sb, bw);
                        auto s = es::xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f), bw, a0[sub]);
                        dp::unpack_k45_vnni_16<true>(
                            qw.template select<16, 1>(64), qw.template select<16, 1>(80),
                            qw.template select<16, 1>(96), qw.template select<16, 1>(112),
                            qh.template select<16, 1>(64), qh.template select<16, 1>(80),
                            qh.template select<16, 1>(96), qh.template select<16, 1>(112), sub * 4, sb, bw);
                        s = es::xmx::dpas<8, 8, float>(s, bw, a1[sub]);
                        const auto d = sub ? d2 : d1, dm = sub ? dm2 : dm1;
                        if (w == 0) dp::scale_bias_acc_rc<8>(acc[0], s, d, dm, sx[sub]);
                        else if (w == 1) dp::scale_bias_acc_rc<8>(acc[1], s, d, dm, sx[sub]);
                        else if (w == 2) dp::scale_bias_acc_rc<8>(acc[2], s, d, dm, sx[sub]);
                        else dp::scale_bias_acc_rc<8>(acc[3], s, d, dm, sx[sub]);
                    }
                }
            }
        }

        es::simd<float, 128> pair;
        #pragma unroll
        for (int t = 0; t < RP; ++t) {
            const auto g = es::min(acc[2 * t], limit);
            const auto u = es::max(es::min(acc[2 * t + 1], limit), -limit);
            es::simd<float, 128> a = (g / (1.0f + es::exp(-g))) * u;
            es::simd<hf, 128> h = es::min(es::max(a, -65504.0f), 65504.0f);
            const int col = block * 32 + t * 16;
            if (row + 8 <= M)
                esx::lsc_store_2d<hf, 16, 8>(act_hf, hw, mh, hw, col, row, h);
            else
                for (int r = 0; r < M - row; ++r)
                    es::block_store<hf, 16>(act_hf + size_t(row + r) * FF + col, h.template select<16, 1>(r * 16));
            if (t == 0) pair = a;
            else pair += a;
        }
        // PackF16SumKernel sums the FP32 activations before saturation/rounding.
        es::simd<float, 64> v8 = pair.template select<64, 2>(0) + pair.template select<64, 2>(1);
        es::simd<float, 32> v4 = v8.template select<32, 2>(0) + v8.template select<32, 2>(1);
        es::simd<float, 16> v2 = v4.template select<16, 2>(0) + v4.template select<16, 2>(1);
        es::simd<float, 8> sum = v2.template select<8, 2>(0) + v2.template select<8, 2>(1);
        const es::simd<uint32_t, 8> idx(0u, 1u);
        const es::simd<uint32_t, 8> offs = idx * uint32_t(FF / 32 * 4);
        const es::simd_mask<8> mask = es::simd<int, 8>(idx) < M - row;
        es::scatter<float, 8>(act_sx + size_t(row) * (FF / 32) + block, offs, sum, mask);
    }
};

// Wave-20V: one work-group owns one 32-column block. Its four gate/up VNNI
// tiles are unpacked once per K block into 32 KiB SLM. Lane pairs own the two
// column halves; X/SX are shared by gate and up, with a small SLM epilogue
// exchange and no intermediate G/U surface.
template<int MT_M, int RP>
struct EsimdDsv41Q5KPrefillV3DualShexpKernel {
    static_assert((MT_M == 4 || MT_M == 8) && RP == 2);
    static constexpr uint32_t BW_TILE = 16u * 256u * 2u;
    static constexpr uint32_t SLM = 4u * BW_TILE;
    static_assert(SLM == 32u * 1024u);

    const uint8_t* gate;
    const uint8_t* up;
    const sycl::half* X;
    const float* SX;
    sycl::half* act_hf;
    float* act_sx;
    float limit;
    int M;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace dp = dense_kquant_iq4xs_dpas;
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        using hf = sycl::half;
        constexpr int N = 2304, K = 5120;
        es::slm_init<SLM>();
        const int lane = int(it.get_local_id(0)), ln = lane % 2, panel = lane / 2;
        const int block = int(it.get_group(0));
        const int row0 = (int(it.get_group(1)) * MT_M + panel) * RP * 8;
        constexpr int nb = K / 256;
        const unsigned mh = unsigned(M - 1);
        const unsigned xw = unsigned(K * 2 - 1), xpitch = xw;
        const unsigned sw = unsigned(K / 32 * 4 - 1), spitch = sw;

        bool rows_live[RP];
        es::simd<float, 128> acc[2][RP];
        #pragma unroll
        for (int w = 0; w < 2; ++w)
            #pragma unroll
            for (int r = 0; r < RP; ++r) acc[w][r] = 0.0f;
        #pragma unroll
        for (int r = 0; r < RP; ++r) rows_live[r] = row0 + r * 8 < M;

        #pragma nounroll
        for (int b = 0; b < nb; ++b) {
            if (b) es::barrier();
            #pragma nounroll
            for (int item = lane; item < 16; item += 2 * MT_M) {
                const int w = item / 4, grp = item % 4;
                const int tile = block * 2 + w / 2;
                const uint8_t* weights = (w & 1) ? up : gate;
                const auto* src = reinterpret_cast<const uint32_t*>(
                    weights + (size_t(tile) * nb + b) * kQ5KTileBytes);
                auto qh = dp::load_stream_cached<uint32_t, 128>(src + 64);
                auto qw = dp::load_stream_cached<uint32_t, 128>(src + 192 + grp * 128);
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int sb = grp * 2 + sub;
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        es::simd<hf, 256> bw;
                        dp::unpack_k45_vnni_16<true>(
                            qw.template select<16, 1>(h * 64), qw.template select<16, 1>(h * 64 + 16),
                            qw.template select<16, 1>(h * 64 + 32), qw.template select<16, 1>(h * 64 + 48),
                            qh.template select<16, 1>(h * 64), qh.template select<16, 1>(h * 64 + 16),
                            qh.template select<16, 1>(h * 64 + 32), qh.template select<16, 1>(h * 64 + 48),
                            sub * 4, sb, bw);
                        es::simd<uint32_t, 128> u = bw.template bit_cast_view<uint32_t>();
                        const uint32_t off = uint32_t(w) * BW_TILE + uint32_t(sb * 2 + h) * 512u;
                        es::slm_block_store<uint32_t, 64>(off, u.template select<64, 1>(0));
                        es::slm_block_store<uint32_t, 64>(off + 256u, u.template select<64, 1>(64));
                    }
                }
            }
            es::barrier();
            if (!rows_live[0]) continue;
            const int my_tile = block * 2 + ln;
            const auto hdr0 = dp::load_stream_cached<uint32_t, 64>(
                reinterpret_cast<const uint32_t*>(gate + (size_t(my_tile) * nb + b) * kQ5KTileBytes));
            const auto hdr1 = dp::load_stream_cached<uint32_t, 64>(
                reinterpret_cast<const uint32_t*>(up + (size_t(my_tile) * nb + b) * kQ5KTileBytes));
            es::simd<float, 64> sxv[RP];
            #pragma unroll
            for (int r = 0; r < RP; ++r)
                if (rows_live[r])
                    sxv[r] = esx::lsc_load_2d<float, 8, 8, 1, false, false>(
                        SX, sw, mh, spitch, b * 8, row0 + r * 8);
            #pragma nounroll
            for (int grp = 0; grp < 4; ++grp) {
                es::simd<float, 16> d1[2], dm1[2], d2[2], dm2[2];
                dp::decode_k45_scales_16(hdr0, grp, d1[0], dm1[0], d2[0], dm2[0]);
                dp::decode_k45_scales_16(hdr1, grp, d1[1], dm1[1], d2[1], dm2[1]);
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int sb = grp * 2 + sub, k = b * 256 + sb * 32;
                    es::simd<hf, 128> a0[RP], a1[RP];
                    #pragma unroll
                    for (int r = 0; r < RP; ++r) {
                        if (!rows_live[r]) continue;
                        const unsigned y0 = unsigned(row0 + r * 8);
                        a0[r] = esx::lsc_load_2d<hf, 16, 8, 1, false, false>(
                            X, xw, mh, xpitch, unsigned(k), y0);
                        a1[r] = esx::lsc_load_2d<hf, 16, 8, 1, false, false>(
                            X, xw, mh, xpitch, unsigned(k + 16), y0);
                    }
                    #pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        const uint32_t off = uint32_t(ln * 2 + w) * BW_TILE + uint32_t(sb * 2) * 512u;
                        auto u0 = dp::load_local<uint32_t, 128>(off);
                        auto u1 = dp::load_local<uint32_t, 128>(off + 512u);
                        const es::simd<hf, 256> bw0 = u0.template bit_cast_view<hf>();
                        const es::simd<hf, 256> bw1 = u1.template bit_cast_view<hf>();
                        const es::simd<float, 16> dw = sub ? d2[w] : d1[w];
                        const es::simd<float, 16> dmw = sub ? dm2[w] : dm1[w];
                        #pragma unroll
                        for (int r = 0; r < RP; ++r) {
                            if (!rows_live[r]) continue;
                            es::simd<float, 128> s = es::xmx::dpas<8, 8, float>(
                                es::simd<float, 128>(0.0f), bw0, a0[r]);
                            s = es::xmx::dpas<8, 8, float>(s, bw1, a1[r]);
                            dp::scale_bias_acc_rc<8>(acc[w][r], s, dw, dmw, sxv[r].template select<8, 8>(sb));
                        }
                    }
                }
            }
        }

        const unsigned hw = unsigned(N * 2 - 1);
        es::barrier();
        #pragma unroll
        for (int r = 0; r < RP; ++r) {
            if (!rows_live[r]) continue;
            const int row = row0 + r * 8;
            const auto g = es::min(acc[0][r], limit);
            const auto u = es::max(es::min(acc[1][r], limit), -limit);
            es::simd<float, 128> a = (g / (1.0f + es::exp(-g))) * u;
            es::simd<hf, 128> h = es::min(es::max(a, -65504.0f), 65504.0f);
            const int col = block * 32 + ln * 16;
            if (row + 8 <= M)
                esx::lsc_store_2d<hf, 16, 8>(act_hf, hw, mh, hw, unsigned(col), unsigned(row), h);
            else
                for (int i = 0; i < M - row; ++i)
                    es::block_store<hf, 16>(act_hf + size_t(row + i) * N + col,
                                            h.template select<16, 1>(i * 16));
            const uint32_t off = uint32_t(lane * RP + r) * 512u;
            es::slm_block_store<float, 64>(off, a.template select<64, 1>(0));
            es::slm_block_store<float, 64>(off + 256u, a.template select<64, 1>(64));
        }
        es::barrier();
        if (ln) return;
        #pragma unroll
        for (int r = 0; r < RP; ++r) {
            if (!rows_live[r]) continue;
            const int row = row0 + r * 8;
            auto lo = dp::load_local<float, 128>(uint32_t(lane * RP + r) * 512u);
            auto hi = dp::load_local<float, 128>(uint32_t((lane + 1) * RP + r) * 512u);
            es::simd<float, 128> pair = lo + hi;
            es::simd<float, 64> v8 = pair.template select<64, 2>(0) + pair.template select<64, 2>(1);
            es::simd<float, 32> v4 = v8.template select<32, 2>(0) + v8.template select<32, 2>(1);
            es::simd<float, 16> v2 = v4.template select<16, 2>(0) + v4.template select<16, 2>(1);
            es::simd<float, 8> sum = v2.template select<8, 2>(0) + v2.template select<8, 2>(1);
            const es::simd<uint32_t, 8> idx(0u, 1u);
            const es::simd<uint32_t, 8> offs = idx * uint32_t(N / 32 * 4);
            const es::simd_mask<8> mask = es::simd<int, 8>(idx) < (M - row);
            es::scatter<float, 8>(act_sx + size_t(row) * (N / 32) + block, offs, sum, mask);
        }
    }
};

template<int MT_M, int RP = 2>
inline void launch_dsv41_q5k_dual_shexp_prefill_v3(
    sycl::queue& q, const void* w_gate, const void* w_up, const sycl::half* x_hf, const float* sx,
    sycl::half* act_hf, float* act_sx, float limit, int M) {
    const size_t m_wg = (size_t(M) + MT_M * RP * 8 - 1) / (MT_M * RP * 8);
    const sycl::nd_range<2> grid({size_t(2304 / 32) * 2 * MT_M, m_wg}, {size_t(2 * MT_M), 1});
    prof_emit(q.parallel_for(grid, EsimdDsv41Q5KPrefillV3DualShexpKernel<MT_M, RP>{
        static_cast<const uint8_t*>(w_gate), static_cast<const uint8_t*>(w_up), x_hf, sx, act_hf, act_sx, limit, M}));
}

// Wave-21B: V4 DualShexp keeps V3's DPAS/activation order, loads each 32-value
// X panel with one two-block LSC operation, and converts each header's d/dmin
// bases once per K block instead of once per group.
ESIMD_INLINE void decode_k45_scales_16_predecoded(
    sycl::ext::intel::esimd::simd<uint32_t, 64> hdr, int grp,
    sycl::ext::intel::esimd::simd<float, 16> d,
    sycl::ext::intel::esimd::simd<float, 16> dmin,
    sycl::ext::intel::esimd::simd<float, 16>& d1,
    sycl::ext::intel::esimd::simd<float, 16>& dm1,
    sycl::ext::intel::esimd::simd<float, 16>& d2,
    sycl::ext::intel::esimd::simd<float, 16>& dm2) SYCL_ESIMD_FUNCTION {
    namespace es = sycl::ext::intel::esimd;
    es::simd<uint32_t, 16> s0 = hdr.template select<16, 1>(16);
    es::simd<uint32_t, 16> s1 = hdr.template select<16, 1>(32);
    es::simd<uint32_t, 16> s2 = hdr.template select<16, 1>(48);
    es::simd<uint32_t, 16> sc0, mn0, sc1, mn1;
    if (grp < 2) {
        const uint32_t sh = static_cast<uint32_t>(grp * 16);
        sc0 = (s0 >> sh) & 63u;         mn0 = (s1 >> sh) & 63u;
        sc1 = (s0 >> (sh + 8u)) & 63u;  mn1 = (s1 >> (sh + 8u)) & 63u;
    } else {
        const uint32_t sh = static_cast<uint32_t>((grp - 2) * 16);
        es::simd<uint32_t, 16> b0 = (s2 >> sh) & 0xFFu;
        es::simd<uint32_t, 16> b1 = (s2 >> (sh + 8u)) & 0xFFu;
        sc0 = (b0 & 0x0Fu) | (((s0 >> sh) & 0xC0u) >> 2u);
        mn0 = (b0 >> 4u)   | (((s1 >> sh) & 0xC0u) >> 2u);
        sc1 = (b1 & 0x0Fu) | (((s0 >> (sh + 8u)) & 0xC0u) >> 2u);
        mn1 = (b1 >> 4u)   | (((s1 >> (sh + 8u)) & 0xC0u) >> 2u);
    }
    d1 = d * es::simd<float, 16>(sc0); dm1 = dmin * es::simd<float, 16>(mn0);
    d2 = d * es::simd<float, 16>(sc1); dm2 = dmin * es::simd<float, 16>(mn1);
}

template<int MT_M, int RP>
struct EsimdDsv41Q5KPrefillV4DualShexpKernel {
    static_assert((MT_M == 4 || MT_M == 8) && RP == 2);
    static constexpr uint32_t BW_TILE = 16u * 256u * 2u;
    static constexpr uint32_t SLM = 4u * BW_TILE;
    static_assert(SLM <= 32u * 1024u);

    const uint8_t* gate;
    const uint8_t* up;
    const sycl::half* X;
    const float* SX;
    sycl::half* act_hf;
    float* act_sx;
    float limit;
    int M;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace dp = dense_kquant_iq4xs_dpas;
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        using hf = sycl::half;
        constexpr int N = 2304, K = 5120;
        es::slm_init<SLM>();
        const int lane = int(it.get_local_id(0)), ln = lane % 2, panel = lane / 2;
        const int block = int(it.get_group(0));
        const int row0 = (int(it.get_group(1)) * MT_M + panel) * RP * 8;
        constexpr int nb = K / 256;
        const unsigned mh = unsigned(M - 1);
        const unsigned xw = unsigned(K * 2 - 1), xpitch = xw;
        const unsigned sw = unsigned(K / 32 * 4 - 1), spitch = sw;

        bool rows_live[RP];
        es::simd<float, 128> acc[2][RP];
        #pragma unroll
        for (int w = 0; w < 2; ++w)
            #pragma unroll
            for (int r = 0; r < RP; ++r) acc[w][r] = 0.0f;
        #pragma unroll
        for (int r = 0; r < RP; ++r) rows_live[r] = row0 + r * 8 < M;

        #pragma nounroll
        for (int b = 0; b < nb; ++b) {
            if (b) es::barrier();
            #pragma nounroll
            for (int item = lane; item < 16; item += 2 * MT_M) {
                const int w = item / 4, grp = item % 4;
                const int tile = block * 2 + w / 2;
                const uint8_t* weights = (w & 1) ? up : gate;
                const auto* src = reinterpret_cast<const uint32_t*>(
                    weights + (size_t(tile) * nb + b) * kQ5KTileBytes);
                auto qh = dp::load_stream_cached<uint32_t, 128>(src + 64);
                auto qw = dp::load_stream_cached<uint32_t, 128>(src + 192 + grp * 128);
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int sb = grp * 2 + sub;
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        es::simd<hf, 256> bw;
                        dp::unpack_k45_vnni_16<true>(
                            qw.template select<16, 1>(h * 64), qw.template select<16, 1>(h * 64 + 16),
                            qw.template select<16, 1>(h * 64 + 32), qw.template select<16, 1>(h * 64 + 48),
                            qh.template select<16, 1>(h * 64), qh.template select<16, 1>(h * 64 + 16),
                            qh.template select<16, 1>(h * 64 + 32), qh.template select<16, 1>(h * 64 + 48),
                            sub * 4, sb, bw);
                        es::simd<uint32_t, 128> u = bw.template bit_cast_view<uint32_t>();
                        const uint32_t off = uint32_t(w) * BW_TILE + uint32_t(sb * 2 + h) * 512u;
                        es::slm_block_store<uint32_t, 64>(off, u.template select<64, 1>(0));
                        es::slm_block_store<uint32_t, 64>(off + 256u, u.template select<64, 1>(64));
                    }
                }
            }
            es::barrier();
            if (!rows_live[0]) continue;
            const int my_tile = block * 2 + ln;
            const auto hdr0 = dp::load_stream_cached<uint32_t, 64>(
                reinterpret_cast<const uint32_t*>(gate + (size_t(my_tile) * nb + b) * kQ5KTileBytes));
            const auto hdr1 = dp::load_stream_cached<uint32_t, 64>(
                reinterpret_cast<const uint32_t*>(up + (size_t(my_tile) * nb + b) * kQ5KTileBytes));
            es::simd<float, 16> base_d[2], base_dm[2];
            #pragma unroll
            for (int w = 0; w < 2; ++w) {
                auto h = w ? hdr1 : hdr0;
                es::simd<uint16_t, 16> du = h.template select<16, 1>(0) & 0xFFFFu;
                es::simd<uint16_t, 16> dmu = h.template select<16, 1>(0) >> 16u;
                base_d[w] = es::simd<float, 16>(du.template bit_cast_view<hf>());
                base_dm[w] = es::simd<float, 16>(dmu.template bit_cast_view<hf>());
            }
            es::simd<float, 64> sxv[RP];
            #pragma unroll
            for (int r = 0; r < RP; ++r)
                if (rows_live[r])
                    sxv[r] = esx::lsc_load_2d<float, 8, 8, 1, false, false>(
                        SX, sw, mh, spitch, b * 8, row0 + r * 8);
            #pragma nounroll
            for (int grp = 0; grp < 4; ++grp) {
                es::simd<float, 16> d1[2], dm1[2], d2[2], dm2[2];
                decode_k45_scales_16_predecoded(hdr0, grp, base_d[0], base_dm[0],
                                                d1[0], dm1[0], d2[0], dm2[0]);
                decode_k45_scales_16_predecoded(hdr1, grp, base_d[1], base_dm[1],
                                                d1[1], dm1[1], d2[1], dm2[1]);
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int sb = grp * 2 + sub, k = b * 256 + sb * 32;
                    es::simd<hf, 256> av[RP];
                    #pragma unroll
                    for (int r = 0; r < RP; ++r) {
                        if (!rows_live[r]) continue;
                        av[r] = esx::lsc_load_2d<hf, 16, 8, 2, false, false>(
                            X, xw, mh, xpitch, unsigned(k), unsigned(row0 + r * 8));
                    }
                    #pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        const uint32_t off = uint32_t(ln * 2 + w) * BW_TILE + uint32_t(sb * 2) * 512u;
                        auto u0 = dp::load_local<uint32_t, 128>(off);
                        auto u1 = dp::load_local<uint32_t, 128>(off + 512u);
                        const es::simd<hf, 256> bw0 = u0.template bit_cast_view<hf>();
                        const es::simd<hf, 256> bw1 = u1.template bit_cast_view<hf>();
                        const es::simd<float, 16> dw = sub ? d2[w] : d1[w];
                        const es::simd<float, 16> dmw = sub ? dm2[w] : dm1[w];
                        #pragma unroll
                        for (int r = 0; r < RP; ++r) {
                            if (!rows_live[r]) continue;
                            const es::simd<hf, 128> a0 = av[r].template select<128, 1>(0);
                            const es::simd<hf, 128> a1 = av[r].template select<128, 1>(128);
                            es::simd<float, 128> s = es::xmx::dpas<8, 8, float>(
                                es::simd<float, 128>(0.0f), bw0, a0);
                            s = es::xmx::dpas<8, 8, float>(s, bw1, a1);
                            dp::scale_bias_acc_rc<8>(acc[w][r], s, dw, dmw, sxv[r].template select<8, 8>(sb));
                        }
                    }
                }
            }
        }

        const unsigned hw = unsigned(N * 2 - 1);
        es::barrier();
        #pragma unroll
        for (int r = 0; r < RP; ++r) {
            if (!rows_live[r]) continue;
            const int row = row0 + r * 8;
            const auto g = es::min(acc[0][r], limit);
            const auto u = es::max(es::min(acc[1][r], limit), -limit);
            es::simd<float, 128> a = (g / (1.0f + es::exp(-g))) * u;
            es::simd<hf, 128> h = es::min(es::max(a, -65504.0f), 65504.0f);
            const int col = block * 32 + ln * 16;
            if (row + 8 <= M)
                esx::lsc_store_2d<hf, 16, 8>(act_hf, hw, mh, hw, unsigned(col), unsigned(row), h);
            else
                for (int i = 0; i < M - row; ++i)
                    es::block_store<hf, 16>(act_hf + size_t(row + i) * N + col,
                                            h.template select<16, 1>(i * 16));
            const uint32_t off = uint32_t(lane * RP + r) * 512u;
            es::slm_block_store<float, 64>(off, a.template select<64, 1>(0));
            es::slm_block_store<float, 64>(off + 256u, a.template select<64, 1>(64));
        }
        es::barrier();
        if (ln) return;
        #pragma unroll
        for (int r = 0; r < RP; ++r) {
            if (!rows_live[r]) continue;
            const int row = row0 + r * 8;
            auto lo = dp::load_local<float, 128>(uint32_t(lane * RP + r) * 512u);
            auto hi = dp::load_local<float, 128>(uint32_t((lane + 1) * RP + r) * 512u);
            es::simd<float, 128> pair = lo + hi;
            es::simd<float, 64> v8 = pair.template select<64, 2>(0) + pair.template select<64, 2>(1);
            es::simd<float, 32> v4 = v8.template select<32, 2>(0) + v8.template select<32, 2>(1);
            es::simd<float, 16> v2 = v4.template select<16, 2>(0) + v4.template select<16, 2>(1);
            es::simd<float, 8> sum = v2.template select<8, 2>(0) + v2.template select<8, 2>(1);
            const es::simd<uint32_t, 8> idx(0u, 1u);
            const es::simd<uint32_t, 8> offs = idx * uint32_t(N / 32 * 4);
            const es::simd_mask<8> mask = es::simd<int, 8>(idx) < (M - row);
            es::scatter<float, 8>(act_sx + size_t(row) * (N / 32) + block, offs, sum, mask);
        }
    }
};

template<int MT_M, int RP = 2>
inline void launch_dsv41_q5k_dual_shexp_prefill_v4(
    sycl::queue& q, const void* w_gate, const void* w_up, const sycl::half* x_hf, const float* sx,
    sycl::half* act_hf, float* act_sx, float limit, int M) {
    const size_t m_wg = (size_t(M) + MT_M * RP * 8 - 1) / (MT_M * RP * 8);
    const sycl::nd_range<2> grid({size_t(2304 / 32) * 2 * MT_M, m_wg}, {size_t(2 * MT_M), 1});
    prof_emit(q.parallel_for(grid, EsimdDsv41Q5KPrefillV4DualShexpKernel<MT_M, RP>{
        static_cast<const uint8_t*>(w_gate), static_cast<const uint8_t*>(w_up), x_hf, sx, act_hf, act_sx, limit, M}));
}

// One subgroup per BF16 block. Use the stored half scale to quantize, including
// when a very small block rounds to zero. wo_a calls this once per group.
#ifndef B70_DSV41_Q5K_PREFILL_LIGHT
struct QuantizeBf16ToQ80PlanarKernel {
    const uint16_t* src;
    int8_t* qs;
    sycl::half* scales;
    size_t blocks;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const size_t b = it.get_global_linear_id() / 16;
        if (b >= blocks) return;
        const size_t i = b * 32 + sg.get_local_linear_id();
        const float x = sycl::bit_cast<float>(uint32_t(src[i]) << 16);
        const float y = sycl::bit_cast<float>(uint32_t(src[i + 16]) << 16);
        float a = sycl::fmax(sycl::fabs(x), sycl::fabs(y));
        #pragma unroll
        for (unsigned step = 8; step; step >>= 1)
            a = sycl::fmax(a, sycl::permute_group_by_xor(sg, a, step));
        const auto d = sycl::vec<float, 1>(a / 127.0f).convert<sycl::half, sycl::rounding_mode::rte>();
        if (sg.leader()) scales[b] = d[0];
        // IGC can fold a float -> half -> float round trip back to the
        // unrounded quotient. Widen the actual positive half bits instead.
        const uint32_t bits = sycl::bit_cast<uint16_t>(sycl::half(d[0]));
        const float scale = bits < 1024u ? float(bits) * 0x1p-24f
                                         : sycl::bit_cast<float>((bits + (112u << 10)) << 13);
        const float inv = bits && bits < 0x7c00u ? 1.0f / scale : 0.0f;
        const auto rounded = (sycl::float2{x, y} * inv).convert<int, sycl::rounding_mode::rte>();
        qs[i] = int8_t(sycl::clamp(int(rounded[0]), -127, 127));
        qs[i + 16] = int8_t(sycl::clamp(int(rounded[1]), -127, 127));
    }
};

inline void launch_bf16_to_q8p(sycl::queue& q, const void* src, uint8_t* dst, int N, int K) {
    if (!src || !dst || N <= 0 || K <= 0 || K % 32 || !q.is_in_order() ||
        size_t(N) > (std::numeric_limits<size_t>::max() / 2) / size_t(K))
        throw std::invalid_argument("DSpark invalid BF16 to Q8P conversion");
    const size_t n = size_t(N) * size_t(K);
    if (((uintptr_t(src) | uintptr_t(dst)) & 1) ||
        dsv41_ep::ranges_overlap_bytes(src, n * 2, dst, n + n / 16))
        throw std::invalid_argument("DSpark invalid BF16 to Q8P conversion");
    prof_emit(q.parallel_for(sycl::nd_range<1>{((n / 32 + 7) / 8) * 128, 128},
        QuantizeBf16ToQ80PlanarKernel{static_cast<const uint16_t*>(src), reinterpret_cast<int8_t*>(dst),
                                     reinterpret_cast<sycl::half*>(dst + n), n / 32}));
}

// Same pair traversal, block scaling and ordered 16-way SLM sum as the
// separate Q8P launches. Address X and Y on the full concatenated surfaces.
template<int RC, int WG_N, int WG_K>
struct EsimdDsv41Q8PGroupedWoADecodeKernel {
    static_assert(WG_N == 1 && WG_K == 16);
    const uint8_t* W;
    const float* X;
    float* Y;
    int M;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        namespace dp = q8p_dpas;
        using hf = sycl::half;
        constexpr int K = kWoaK, N = kWoaN, xw = kWoaXPitch * 4 - 1, sw = K / 16 - 1;
        es::slm_init<WG_K * RC * 64>();
        const int n = int(it.get_group(0)) * 16, tid = int(it.get_local_id(1));
        const int g = n / N, row = n % N;
        const auto* w = W + size_t(g) * size_t(N) * size_t(K + K / 16);
        const auto* scales = reinterpret_cast<const uint32_t*>(w + N * K);
        es::simd<float, RC * 16> acc[1];
        acc[0] = 0.0f;
        #pragma nounroll
        for (int p = tid; p < K / 64; p += WG_K) {
            auto d = esx::lsc_load_2d<uint32_t, 1, 16, 1, true, false>(scales, sw, N-1, sw, p, row);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int k = p * 64 + i * 32;
                auto a0 = dp::load_x_tile_hf<RC>(X, xw, M - 1, g*K + k);
                auto a1 = dp::load_x_tile_hf<RC>(X, xw, M - 1, g*K + k + 16);
                auto q = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                    reinterpret_cast<const uint32_t*>(w), K-1, N-1, K-1, k/4, row);
                es::simd<hf, 256> bw;
                dp::unpack_q8_vnni_16(q.template select<64, 1>(0), bw);
                auto s = es::xmx::dpas<8, RC, float>(es::simd<float, RC * 16>(0.0f), bw, a0);
                dp::unpack_q8_vnni_16(q.template select<64, 1>(64), bw);
                s = es::xmx::dpas<8, RC, float>(s, bw, a1);
                es::simd<uint16_t, 16> bits = (d >> (i * 16)) & 0xffffu;
                dp::scale_acc_rc<RC>(acc[0], s, es::simd<float, 16>(bits.template bit_cast_view<hf>()));
            }
        }
        dp::epilogue_reduce_store<RC, 1, WG_K, false>(tid, n, kWoaYPitch, M, acc, Y, nullptr, false);
    }
};

inline bool try_launch_q8p_grouped_wo_a(sycl::queue& q, const void* W, const float* X, float* Y, int M) {
    constexpr size_t wb = kWoaYPitch * (kWoaK + kWoaK / 16);
    if (M < 1 || M > 8 || !W || !X || !Y || !q.is_in_order() ||
        ((uintptr_t(W) | uintptr_t(X) | uintptr_t(Y)) & 63u) ||
        dsv41_ep::ranges_overlap_bytes(Y, M*kWoaYPitch*4, X, M*kWoaXPitch*4) ||
        dsv41_ep::ranges_overlap_bytes(Y, M*kWoaYPitch*4, W, wb))
        return false;
    const sycl::nd_range<2> grid({kWoaYPitch / 16, 16}, {1, 16});
    const auto* w = static_cast<const uint8_t*>(W);
    if (M <= 4) prof_emit(q.parallel_for(grid, EsimdDsv41Q8PGroupedWoADecodeKernel<4, 1, 16>{w, X, Y, M}));
    else prof_emit(q.parallel_for(grid, EsimdDsv41Q8PGroupedWoADecodeKernel<8, 1, 16>{w, X, Y, M}));
    return true;
}
#endif  // B70_DSV41_Q5K_PREFILL_LIGHT

// Wave-20O small-M decode. Work-group (WG_N, WG_K): lane = N tile, tid = K
// worker taking blocks tid, tid + WG_K, ...; partial sums are reduced in
// ascending tid order exactly as epilogue_reduce_store. GROUPED = wo_a: group
// g = work-group / n_wg reads X + g*K and writes Y + g*N with the given pitches.
template<int RC, int WG_N, int WG_K, bool GROUPED>
struct EsimdDsv41Q5KDecodeKernel {
    static_assert((RC == 4 || RC == 8) && WG_N >= 1 && WG_K >= 1 && WG_K <= 16);
    static constexpr uint32_t RED = WG_K > 1 ? uint32_t(WG_N * WG_K) * RC * 64u : 0u;
    static_assert(RED <= 16u * 1024u, "Wave-20O keeps SLM <= 16 KiB");

    const uint32_t* W;
    const float* X;
    float* Y;
    int M, N, K, x_pitch, y_pitch;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace dp = dense_kquant_iq4xs_dpas;
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        using hf = sycl::half;
        if constexpr (RED > 0) es::slm_init<RED>();
        const int lane = int(it.get_local_id(0)), tid = int(it.get_local_id(1));
        const int ntiles = N / 16, n_wg = (ntiles + WG_N - 1) / WG_N, nb = K / 256;
        int gn = int(it.get_group(0)), g = 0;
        if constexpr (GROUPED) {
            g = gn / n_wg;
            gn %= n_wg;
        }
        const int tile = gn * WG_N + lane;
        const uint32_t* Wg = W + size_t(g) * size_t(ntiles) * size_t(nb) * (kQ5KTileBytes / 4u);
        const float* xp = X + size_t(g) * K;
        const unsigned xw = unsigned(K * 4 - 1), xh = unsigned(M - 1), xpitch = unsigned(x_pitch * 4 - 1);

        es::simd<float, RC * 16> acc = 0.0f;
        #pragma nounroll
        for (int base = 0; base < nb; base += WG_K) {
            const int b = base + tid;
            if (b >= nb || tile >= ntiles) continue;
            const uint32_t* tp = Wg + (size_t(tile) * nb + b) * (kQ5KTileBytes / 4u);
            auto hdr = dp::load_stream_cached<uint32_t, 64>(tp);
            auto qh = dp::load_stream_cached<uint32_t, 128>(tp + 64u);
            #pragma nounroll
            for (int grp = 0; grp < 4; ++grp) {
                es::simd<hf, RC * 16> a0[2], a1[2];
                es::simd<float, RC> sx[2];
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    // load_x_pair_hf_sum with an explicit row pitch (same ops).
                    const int k0 = b * 256 + grp * 64 + sub * 32;
                    const es::simd<float, RC * 16> xf0 =
                        esx::lsc_load_2d<float, 16, RC, 1, false, false>(xp, xw, xh, xpitch, k0, 0);
                    const es::simd<float, RC * 16> xf1 =
                        esx::lsc_load_2d<float, 16, RC, 1, false, false>(xp, xw, xh, xpitch, k0 + 16, 0);
                    a0[sub] = es::simd<hf, RC * 16>(es::min(es::max(xf0, -65504.0f), 65504.0f));
                    a1[sub] = es::simd<hf, RC * 16>(es::min(es::max(xf1, -65504.0f), 65504.0f));
                    es::simd<float, RC * 16> s16 = xf0 + xf1;
                    es::simd<float, RC * 8> s8 = s16.template select<RC * 8, 2>(0) + s16.template select<RC * 8, 2>(1);
                    es::simd<float, RC * 4> s4 = s8.template select<RC * 4, 2>(0) + s8.template select<RC * 4, 2>(1);
                    es::simd<float, RC * 2> s2 = s4.template select<RC * 2, 2>(0) + s4.template select<RC * 2, 2>(1);
                    sx[sub] = s2.template select<RC, 2>(0) + s2.template select<RC, 2>(1);
                }
                auto qw = dp::load_stream_cached<uint32_t, 128>(tp + 192u + uint32_t(grp) * 128u);
                es::simd<float, 16> d1, dm1, d2, dm2;
                dp::decode_k45_scales_16(hdr, grp, d1, dm1, d2, dm2);
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int sb = grp * 2 + sub, nsh = sub * 4;
                    es::simd<hf, 256> bw;
                    dp::unpack_k45_vnni_16<true>(
                        qw.template select<16, 1>(0), qw.template select<16, 1>(16),
                        qw.template select<16, 1>(32), qw.template select<16, 1>(48),
                        qh.template select<16, 1>(0), qh.template select<16, 1>(16),
                        qh.template select<16, 1>(32), qh.template select<16, 1>(48), nsh, sb, bw);
                    es::simd<float, RC * 16> s = es::xmx::dpas<8, RC, float>(es::simd<float, RC * 16>(0.0f), bw, a0[sub]);
                    dp::unpack_k45_vnni_16<true>(
                        qw.template select<16, 1>(64), qw.template select<16, 1>(80),
                        qw.template select<16, 1>(96), qw.template select<16, 1>(112),
                        qh.template select<16, 1>(64), qh.template select<16, 1>(80),
                        qh.template select<16, 1>(96), qh.template select<16, 1>(112), nsh, sb, bw);
                    s = es::xmx::dpas<8, RC, float>(s, bw, a1[sub]);
                    dp::scale_bias_acc_rc<RC>(acc, s, sub ? d2 : d1, sub ? dm2 : dm1, sx[sub]);
                }
            }
        }

        const int n0 = tile * 16;
        float* yp = Y + size_t(g) * N;
        if constexpr (WG_K == 1) {
            if (tile < ntiles)
                for (int m = 0; m < M; ++m)
                    es::block_store<float, 16>(yp + size_t(m) * y_pitch + n0, acc.template select<16, 1>(m * 16));
        } else {
            constexpr uint32_t STRIDE = RC * 64u;
            const uint32_t slice = uint32_t(lane * WG_K) * STRIDE;
            es::slm_block_store<float, 64>(slice + uint32_t(tid) * STRIDE, acc.template select<64, 1>(0));
            if constexpr (RC == 8)
                es::slm_block_store<float, 64>(slice + uint32_t(tid) * STRIDE + 256u, acc.template select<64, 1>(64));
            es::barrier();
            if (tile >= ntiles) return;
            for (int m = tid; m < M; m += WG_K) {
                es::simd<float, 16> sum = es::slm_block_load<float, 16>(slice + uint32_t(m) * 64u);
                #pragma unroll
                for (int t = 1; t < WG_K; ++t)
                    sum += es::slm_block_load<float, 16>(slice + uint32_t(t) * STRIDE + uint32_t(m) * 64u);
                es::block_store<float, 16>(yp + size_t(m) * y_pitch + n0, sum);
            }
        }
    }
};

template<int WG_N, int WG_K, bool GROUPED = false>
inline void launch_dsv41_q5k_decode_cfg(sycl::queue& q, const uint8_t* W, const float* X, float* Y, int M,
                                        int N, int K, int G, int x_pitch, int y_pitch) {
    if (!q.is_in_order() || M < 1 || M > 8 || N < 16 || N % 16 || K < 256 || K % 256 ||
        (GROUPED ? G < 1 : G != 1) ||
        !valid_q5k_decode_io(W, size_t(G) * size_t(N / 16) * size_t(K / 256) * kQ5KTileBytes,
                             X, Y, M, N, K, x_pitch, y_pitch, G)) {
        throw std::invalid_argument("DSV41 invalid Q5_K decode launch arguments");
    }
    const size_t n_wg = size_t((N / 16 + WG_N - 1) / WG_N) * size_t(G);
    const sycl::nd_range<2> grid({n_wg * WG_N, WG_K}, {size_t(WG_N), size_t(WG_K)});
    const auto* w = reinterpret_cast<const uint32_t*>(W);
    if (M <= 4)
        prof_emit(q.parallel_for(grid, EsimdDsv41Q5KDecodeKernel<4, WG_N, WG_K, GROUPED>{
            w, X, Y, M, N, K, x_pitch, y_pitch}));
    else
        prof_emit(q.parallel_for(grid, EsimdDsv41Q5KDecodeKernel<8, WG_N, WG_K, GROUPED>{
            w, X, Y, M, N, K, x_pitch, y_pitch}));
}

// Prepacked small-M Q5_K decode. Arithmetic and ascending-tid reduction match
// EsimdDsv41Q5KDecodeKernel; only X conversion and per-32 sums are hoisted.
template<int RC, int WG_N, int WG_K, bool GROUPED>
struct EsimdDsv41Q5KDecodeHfKernel {
    static_assert((RC == 4 || RC == 8) && WG_N >= 1 && WG_K >= 1 && WG_K <= 16);
    static constexpr uint32_t RED = WG_K > 1 ? uint32_t(WG_N * WG_K) * RC * 64u : 0u;
    static_assert(RED <= 16u * 1024u);

    using hf = sycl::half;
    const uint32_t* W;
    const hf* X;
    const float* SX;
    float* Y;
    int M, N, K, x_pitch, y_pitch;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace dp = dense_kquant_iq4xs_dpas;
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        if constexpr (RED > 0) es::slm_init<RED>();
        const int lane = int(it.get_local_id(0)), tid = int(it.get_local_id(1));
        const int ntiles = N / 16, n_wg = (ntiles + WG_N - 1) / WG_N, nb = K / 256;
        int gn = int(it.get_group(0)), g = 0;
        if constexpr (GROUPED) {
            g = gn / n_wg;
            gn %= n_wg;
        }
        const int tile = gn * WG_N + lane;
        const uint32_t* Wg = W + size_t(g) * size_t(ntiles) * size_t(nb) * (kQ5KTileBytes / 4u);
        const hf* xp = X + size_t(g) * K;
        const float* sp = SX + size_t(g) * (K / 32);
        const unsigned mh = unsigned(M - 1);
        const unsigned xw = unsigned(K * 2 - 1), xpitch = unsigned(x_pitch * 2 - 1);
        const unsigned sw = unsigned(K / 32 * 4 - 1), spitch = unsigned(x_pitch / 32 * 4 - 1);

        es::simd<float, RC * 16> acc = 0.0f;
        #pragma nounroll
        for (int base = 0; base < nb; base += WG_K) {
            const int b = base + tid;
            if (b >= nb || tile >= ntiles) continue;
            const uint32_t* tp = Wg + (size_t(tile) * nb + b) * (kQ5KTileBytes / 4u);
            auto hdr = dp::load_stream_cached<uint32_t, 64>(tp);
            auto qh = dp::load_stream_cached<uint32_t, 128>(tp + 64u);
            es::simd<float, RC * 8> sxv =
                esx::lsc_load_2d<float, 8, RC, 1, false, false>(sp, sw, mh, spitch, b * 8, 0);
            #pragma nounroll
            for (int grp = 0; grp < 4; ++grp) {
                es::simd<hf, RC * 16> a0[2], a1[2];
                es::simd<float, RC> sx[2];
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int k0 = b * 256 + grp * 64 + sub * 32;
                    a0[sub] = esx::lsc_load_2d<hf, 16, RC, 1, false, false>(xp, xw, mh, xpitch, k0, 0);
                    a1[sub] = esx::lsc_load_2d<hf, 16, RC, 1, false, false>(xp, xw, mh, xpitch, k0 + 16, 0);
                    sx[sub] = sxv.template select<RC, 8>(grp * 2 + sub);
                }
                auto qw = dp::load_stream_cached<uint32_t, 128>(tp + 192u + uint32_t(grp) * 128u);
                es::simd<float, 16> d1, dm1, d2, dm2;
                dp::decode_k45_scales_16(hdr, grp, d1, dm1, d2, dm2);
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int sb = grp * 2 + sub, nsh = sub * 4;
                    es::simd<hf, 256> bw;
                    dp::unpack_k45_vnni_16<true>(
                        qw.template select<16, 1>(0), qw.template select<16, 1>(16),
                        qw.template select<16, 1>(32), qw.template select<16, 1>(48),
                        qh.template select<16, 1>(0), qh.template select<16, 1>(16),
                        qh.template select<16, 1>(32), qh.template select<16, 1>(48), nsh, sb, bw);
                    es::simd<float, RC * 16> s = es::xmx::dpas<8, RC, float>(es::simd<float, RC * 16>(0.0f), bw, a0[sub]);
                    dp::unpack_k45_vnni_16<true>(
                        qw.template select<16, 1>(64), qw.template select<16, 1>(80),
                        qw.template select<16, 1>(96), qw.template select<16, 1>(112),
                        qh.template select<16, 1>(64), qh.template select<16, 1>(80),
                        qh.template select<16, 1>(96), qh.template select<16, 1>(112), nsh, sb, bw);
                    s = es::xmx::dpas<8, RC, float>(s, bw, a1[sub]);
                    dp::scale_bias_acc_rc<RC>(acc, s, sub ? d2 : d1, sub ? dm2 : dm1, sx[sub]);
                }
            }
        }

        const int n0 = tile * 16;
        float* yp = Y + size_t(g) * N;
        if constexpr (WG_K == 1) {
            if (tile < ntiles)
                for (int m = 0; m < M; ++m)
                    es::block_store<float, 16>(yp + size_t(m) * y_pitch + n0, acc.template select<16, 1>(m * 16));
        } else {
            constexpr uint32_t STRIDE = RC * 64u;
            const uint32_t slice = uint32_t(lane * WG_K) * STRIDE;
            es::slm_block_store<float, 64>(slice + uint32_t(tid) * STRIDE, acc.template select<64, 1>(0));
            if constexpr (RC == 8)
                es::slm_block_store<float, 64>(slice + uint32_t(tid) * STRIDE + 256u, acc.template select<64, 1>(64));
            es::barrier();
            if (tile >= ntiles) return;
            for (int m = tid; m < M; m += WG_K) {
                es::simd<float, 16> sum = es::slm_block_load<float, 16>(slice + uint32_t(m) * 64u);
                #pragma unroll
                for (int t = 1; t < WG_K; ++t)
                    sum += es::slm_block_load<float, 16>(slice + uint32_t(t) * STRIDE + uint32_t(m) * 64u);
                es::block_store<float, 16>(yp + size_t(m) * y_pitch + n0, sum);
            }
        }
    }
};

template<int WG_N, int WG_K, bool GROUPED = false>
inline bool launch_dsv41_q5k_decode_hf_cfg(sycl::queue& q, const uint8_t* W, const sycl::half* X,
                                           const float* SX, float* Y, int M, int N, int K, int G,
                                           int x_pitch, int y_pitch) {
    if (!q.is_in_order() || (GROUPED ? G < 1 : G != 1) || N < 16 || K < 512 ||
        !valid_q5k_decode_hf_io(W, size_t(G) * size_t(N / 16) * size_t(K / 256) * kQ5KTileBytes,
                                X, SX, Y, M, N, K, x_pitch, y_pitch, G))
        return false;
    const size_t n_wg = size_t((N / 16 + WG_N - 1) / WG_N) * size_t(G);
    const sycl::nd_range<2> grid({n_wg * WG_N, WG_K}, {size_t(WG_N), size_t(WG_K)});
    const auto* w = reinterpret_cast<const uint32_t*>(W);
    if (M <= 4)
        prof_emit(q.parallel_for(grid, EsimdDsv41Q5KDecodeHfKernel<4, WG_N, WG_K, GROUPED>{
            w, X, SX, Y, M, N, K, x_pitch, y_pitch}));
    else
        prof_emit(q.parallel_for(grid, EsimdDsv41Q5KDecodeHfKernel<8, WG_N, WG_K, GROUPED>{
            w, X, SX, Y, M, N, K, x_pitch, y_pitch}));
    return true;
}

// Wave-20U fused wq_a + wkv decode directly from FP32 X. UNIFORM=false is
// Layout A (80 WGs: tiles 0..31 compute both projections); UNIFORM=true is
// Layout B (112 WGs: tiles 0..79 compute wq_a, 80..111 compute wkv). FP16
// conversion, per-32 sums, DPAS and ascending-tid reduction match
// EsimdDsv41Q5KDecodeKernel for the same WG_K bit for bit.
template<int RC, int WG_N, int WG_K, bool UNIFORM>
struct EsimdDsv41Q5KDualQkvDecodeKernel {
    static_assert((RC == 4 || RC == 8) && WG_N >= 1 && WG_K >= 1 && WG_K <= 16);
    static constexpr int NQ = 1280, NKV = 512, K = 5120;
    static constexpr uint32_t STRIDE = RC * 64u;
    static constexpr uint32_t RED = WG_K > 1 ? uint32_t(WG_N * WG_K) * STRIDE * (UNIFORM ? 1u : 2u) : 0u;
    static_assert(RED <= 16u * 1024u, "Wave-20U keeps dual-QKV SLM <= 16 KiB");

    const uint32_t* WQ;
    const uint32_t* WKV;
    const float* X;
    float* YQ;
    float* YKV;
    int M;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace dp = dense_kquant_iq4xs_dpas;
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        using hf = sycl::half;
        if constexpr (RED > 0) es::slm_init<RED>();
        const int lane = int(it.get_local_id(0)), tid = int(it.get_local_id(1));
        const int tile = int(it.get_group(0)) * WG_N + lane;
        constexpr int max_tiles = UNIFORM ? (NQ + NKV) / 16 : NQ / 16;
        const bool do_kv = UNIFORM ? tile >= NQ / 16 : tile < NKV / 16;
        const int kv_tile = UNIFORM ? tile - NQ / 16 : tile;
        constexpr int nb = K / 256;
        const unsigned mh = unsigned(M - 1);
        const unsigned xw = unsigned(K * 4 - 1), xpitch = xw;

        es::simd<float, RC * 16> acc_q = 0.0f, acc_kv = 0.0f;
        #pragma nounroll
        for (int base = 0; base < nb; base += WG_K) {
            const int b = base + tid;
            if (b >= nb || tile >= max_tiles) continue;
            const int qt = UNIFORM && do_kv ? 0 : tile;
            const int kt = do_kv ? kv_tile : 0;
            const uint32_t* tq = WQ + (size_t(qt) * nb + b) * (kQ5KTileBytes / 4u);
            const uint32_t* tk = WKV + (size_t(kt) * nb + b) * (kQ5KTileBytes / 4u);
            auto hdr_q = dp::load_stream_cached<uint32_t, 64>(UNIFORM && do_kv ? tk : tq);
            auto hdr_kv = hdr_q;
            if constexpr (!UNIFORM)
                if (do_kv) hdr_kv = dp::load_stream_cached<uint32_t, 64>(tk);
            #pragma nounroll
            for (int grp = 0; grp < 4; ++grp) {
                es::simd<hf, RC * 16> a0[2], a1[2];
                es::simd<float, RC> sx[2];
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int k0 = b * 256 + grp * 64 + sub * 32;
                    const es::simd<float, RC * 16> xf0 =
                        esx::lsc_load_2d<float, 16, RC, 1, false, false>(X, xw, mh, xpitch, k0, 0);
                    const es::simd<float, RC * 16> xf1 =
                        esx::lsc_load_2d<float, 16, RC, 1, false, false>(X, xw, mh, xpitch, k0 + 16, 0);
                    a0[sub] = es::simd<hf, RC * 16>(es::min(es::max(xf0, -65504.0f), 65504.0f));
                    a1[sub] = es::simd<hf, RC * 16>(es::min(es::max(xf1, -65504.0f), 65504.0f));
                    es::simd<float, RC * 16> s16 = xf0 + xf1;
                    es::simd<float, RC * 8> s8 = s16.template select<RC * 8, 2>(0) + s16.template select<RC * 8, 2>(1);
                    es::simd<float, RC * 4> s4 = s8.template select<RC * 4, 2>(0) + s8.template select<RC * 4, 2>(1);
                    es::simd<float, RC * 2> s2 = s4.template select<RC * 2, 2>(0) + s4.template select<RC * 2, 2>(1);
                    sx[sub] = s2.template select<RC, 2>(0) + s2.template select<RC, 2>(1);
                }
                #pragma unroll
                for (int w = 0; w < (UNIFORM ? 1 : 2); ++w) {
                    if (!UNIFORM && w && !do_kv) continue;
                    const bool active_kv = UNIFORM ? do_kv : w != 0;
                    const uint32_t* tp = active_kv ? tk : tq;
                    auto qh = dp::load_stream_cached<uint32_t, 128>(tp + 64u);
                    auto qw = dp::load_stream_cached<uint32_t, 128>(tp + 192u + uint32_t(grp) * 128u);
                    es::simd<float, 16> d1, dm1, d2, dm2;
                    dp::decode_k45_scales_16(UNIFORM ? hdr_q : (active_kv ? hdr_kv : hdr_q),
                                             grp, d1, dm1, d2, dm2);
                    #pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int sb = grp * 2 + sub, nsh = sub * 4;
                        es::simd<hf, 256> bw;
                        dp::unpack_k45_vnni_16<true>(
                            qw.template select<16, 1>(0), qw.template select<16, 1>(16),
                            qw.template select<16, 1>(32), qw.template select<16, 1>(48),
                            qh.template select<16, 1>(0), qh.template select<16, 1>(16),
                            qh.template select<16, 1>(32), qh.template select<16, 1>(48), nsh, sb, bw);
                        es::simd<float, RC * 16> s =
                            es::xmx::dpas<8, RC, float>(es::simd<float, RC * 16>(0.0f), bw, a0[sub]);
                        dp::unpack_k45_vnni_16<true>(
                            qw.template select<16, 1>(64), qw.template select<16, 1>(80),
                            qw.template select<16, 1>(96), qw.template select<16, 1>(112),
                            qh.template select<16, 1>(64), qh.template select<16, 1>(80),
                            qh.template select<16, 1>(96), qh.template select<16, 1>(112), nsh, sb, bw);
                        s = es::xmx::dpas<8, RC, float>(s, bw, a1[sub]);
                        if constexpr (UNIFORM) {
                            dp::scale_bias_acc_rc<RC>(acc_q, s, sub ? d2 : d1, sub ? dm2 : dm1, sx[sub]);
                        } else {
                            if (w)
                                dp::scale_bias_acc_rc<RC>(acc_kv, s, sub ? d2 : d1, sub ? dm2 : dm1, sx[sub]);
                            else
                                dp::scale_bias_acc_rc<RC>(acc_q, s, sub ? d2 : d1, sub ? dm2 : dm1, sx[sub]);
                        }
                    }
                }
            }
        }

        const int out_tile = UNIFORM && do_kv ? kv_tile : tile;
        const int n0 = out_tile * 16;
        if constexpr (WG_K == 1) {
            if constexpr (UNIFORM) {
                if (tile < max_tiles) {
                    float* y = do_kv ? YKV : YQ;
                    const int n = do_kv ? NKV : NQ;
                    for (int m = 0; m < M; ++m)
                        es::block_store<float, 16>(y + size_t(m) * n + n0,
                                                   acc_q.template select<16, 1>(m * 16));
                }
            } else {
                if (tile < NQ / 16)
                    for (int m = 0; m < M; ++m)
                        es::block_store<float, 16>(YQ + size_t(m) * NQ + n0,
                                                   acc_q.template select<16, 1>(m * 16));
                if (do_kv)
                    for (int m = 0; m < M; ++m)
                        es::block_store<float, 16>(YKV + size_t(m) * NKV + n0,
                                                   acc_kv.template select<16, 1>(m * 16));
            }
        } else {
            constexpr uint32_t KVOFF = uint32_t(WG_N * WG_K) * STRIDE;
            const uint32_t slice = uint32_t(lane * WG_K) * STRIDE;
            es::slm_block_store<float, 64>(slice + uint32_t(tid) * STRIDE, acc_q.template select<64, 1>(0));
            if constexpr (!UNIFORM)
                es::slm_block_store<float, 64>(KVOFF + slice + uint32_t(tid) * STRIDE,
                                               acc_kv.template select<64, 1>(0));
            if constexpr (RC == 8) {
                es::slm_block_store<float, 64>(slice + uint32_t(tid) * STRIDE + 256u,
                                               acc_q.template select<64, 1>(64));
                if constexpr (!UNIFORM)
                    es::slm_block_store<float, 64>(KVOFF + slice + uint32_t(tid) * STRIDE + 256u,
                                                   acc_kv.template select<64, 1>(64));
            }
            es::barrier();
            if (tile >= max_tiles) return;
            for (int m = tid; m < M; m += WG_K) {
                es::simd<float, 16> sq = es::slm_block_load<float, 16>(slice + uint32_t(m) * 64u);
                es::simd<float, 16> skv;
                if constexpr (!UNIFORM)
                    skv = es::slm_block_load<float, 16>(KVOFF + slice + uint32_t(m) * 64u);
                #pragma unroll
                for (int t = 1; t < WG_K; ++t) {
                    sq += es::slm_block_load<float, 16>(slice + uint32_t(t) * STRIDE + uint32_t(m) * 64u);
                    if constexpr (!UNIFORM)
                        skv += es::slm_block_load<float, 16>(KVOFF + slice + uint32_t(t) * STRIDE + uint32_t(m) * 64u);
                }
                if constexpr (UNIFORM) {
                    float* y = do_kv ? YKV : YQ;
                    const int n = do_kv ? NKV : NQ;
                    es::block_store<float, 16>(y + size_t(m) * n + n0, sq);
                } else {
                    es::block_store<float, 16>(YQ + size_t(m) * NQ + n0, sq);
                    if (do_kv) es::block_store<float, 16>(YKV + size_t(m) * NKV + n0, skv);
                }
            }
        }
    }
};

// Wave-20P: X loaded and FP16-converted once per (K block, grp, sub) and fed to
// both the gate and the up tiles. Each projection's per-tile arithmetic and the
// ascending-tid reduction are EsimdDsv41Q5KDecodeKernel's, so sum_g / sum_u equal
// try_launch_dsv41_q5k_decode with the same WG_K bit for bit; the SwiGLU uses
// es::exp (not sycl::exp), see the test for the measured difference.
template<int RC, int WG_N, int WG_K>
struct EsimdDsv41Q5KDualShexpDecodeKernel {
    static_assert((RC == 4 || RC == 8) && WG_N >= 1 && WG_K >= 1 && WG_K <= 16);
    static constexpr uint32_t STRIDE = RC * 64u;
    static constexpr uint32_t RED = WG_K > 1 ? uint32_t(WG_N * WG_K) * STRIDE * 2u : 0u;
    static_assert(RED <= 16u * 1024u, "Wave-20P keeps SLM <= 16 KiB");

    const uint32_t* WGt;
    const uint32_t* WUp;
    const float* X;
    float* A;
    float limit;
    int M, N, K;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    // Dsv41 SwiGLU clamp (launch_dsv41_swiglu_clamp formula; es::exp instead of sycl::exp).
    static sycl::ext::intel::esimd::simd<float, 16> act(sycl::ext::intel::esimd::simd<float, 16> sg,
                                                        sycl::ext::intel::esimd::simd<float, 16> su,
                                                        float lim) SYCL_ESIMD_FUNCTION {
        namespace es = sycl::ext::intel::esimd;
        const es::simd<float, 16> g = es::min(sg, lim);
        const es::simd<float, 16> u = es::max(es::min(su, lim), -lim);
        return (g / (1.0f + es::exp(-g))) * u;
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace dp = dense_kquant_iq4xs_dpas;
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        using hf = sycl::half;
        if constexpr (RED > 0) es::slm_init<RED>();
        const int lane = int(it.get_local_id(0)), tid = int(it.get_local_id(1));
        const int ntiles = N / 16, nb = K / 256;
        const int tile = int(it.get_group(0)) * WG_N + lane;
        const unsigned xw = unsigned(K * 4 - 1), xh = unsigned(M - 1), xpitch = unsigned(K * 4 - 1);

        es::simd<float, RC * 16> acc_g = 0.0f, acc_u = 0.0f;
        #pragma nounroll
        for (int base = 0; base < nb; base += WG_K) {
            const int b = base + tid;
            if (b >= nb || tile >= ntiles) continue;
            const size_t toff = (size_t(tile) * nb + b) * (kQ5KTileBytes / 4u);
            const uint32_t* tg = WGt + toff;
            const uint32_t* tu = WUp + toff;
            auto hdr_g = dp::load_stream_cached<uint32_t, 64>(tg);
            auto hdr_u = dp::load_stream_cached<uint32_t, 64>(tu);
            #pragma nounroll
            for (int grp = 0; grp < 4; ++grp) {
                es::simd<hf, RC * 16> a0[2], a1[2];
                es::simd<float, RC> sx[2];
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int k0 = b * 256 + grp * 64 + sub * 32;
                    const es::simd<float, RC * 16> xf0 =
                        esx::lsc_load_2d<float, 16, RC, 1, false, false>(X, xw, xh, xpitch, k0, 0);
                    const es::simd<float, RC * 16> xf1 =
                        esx::lsc_load_2d<float, 16, RC, 1, false, false>(X, xw, xh, xpitch, k0 + 16, 0);
                    a0[sub] = es::simd<hf, RC * 16>(es::min(es::max(xf0, -65504.0f), 65504.0f));
                    a1[sub] = es::simd<hf, RC * 16>(es::min(es::max(xf1, -65504.0f), 65504.0f));
                    es::simd<float, RC * 16> s16 = xf0 + xf1;
                    es::simd<float, RC * 8> s8 = s16.template select<RC * 8, 2>(0) + s16.template select<RC * 8, 2>(1);
                    es::simd<float, RC * 4> s4 = s8.template select<RC * 4, 2>(0) + s8.template select<RC * 4, 2>(1);
                    es::simd<float, RC * 2> s2 = s4.template select<RC * 2, 2>(0) + s4.template select<RC * 2, 2>(1);
                    sx[sub] = s2.template select<RC, 2>(0) + s2.template select<RC, 2>(1);
                }
                #pragma unroll
                for (int w = 0; w < 2; ++w) {
                    const uint32_t* tp = w ? tu : tg;
                    auto qh = dp::load_stream_cached<uint32_t, 128>(tp + 64u);
                    auto qw = dp::load_stream_cached<uint32_t, 128>(tp + 192u + uint32_t(grp) * 128u);
                    es::simd<float, 16> d1, dm1, d2, dm2;
                    dp::decode_k45_scales_16(w ? hdr_u : hdr_g, grp, d1, dm1, d2, dm2);
                    #pragma unroll
                    for (int sub = 0; sub < 2; ++sub) {
                        const int sb = grp * 2 + sub, nsh = sub * 4;
                        es::simd<hf, 256> bw;
                        dp::unpack_k45_vnni_16<true>(
                            qw.template select<16, 1>(0), qw.template select<16, 1>(16),
                            qw.template select<16, 1>(32), qw.template select<16, 1>(48),
                            qh.template select<16, 1>(0), qh.template select<16, 1>(16),
                            qh.template select<16, 1>(32), qh.template select<16, 1>(48), nsh, sb, bw);
                        es::simd<float, RC * 16> s =
                            es::xmx::dpas<8, RC, float>(es::simd<float, RC * 16>(0.0f), bw, a0[sub]);
                        dp::unpack_k45_vnni_16<true>(
                            qw.template select<16, 1>(64), qw.template select<16, 1>(80),
                            qw.template select<16, 1>(96), qw.template select<16, 1>(112),
                            qh.template select<16, 1>(64), qh.template select<16, 1>(80),
                            qh.template select<16, 1>(96), qh.template select<16, 1>(112), nsh, sb, bw);
                        s = es::xmx::dpas<8, RC, float>(s, bw, a1[sub]);
                        if (w)
                            dp::scale_bias_acc_rc<RC>(acc_u, s, sub ? d2 : d1, sub ? dm2 : dm1, sx[sub]);
                        else
                            dp::scale_bias_acc_rc<RC>(acc_g, s, sub ? d2 : d1, sub ? dm2 : dm1, sx[sub]);
                    }
                }
            }
        }

        const int n0 = tile * 16;
        if constexpr (WG_K == 1) {
            if (tile < ntiles)
                for (int m = 0; m < M; ++m)
                    es::block_store<float, 16>(A + size_t(m) * N + n0,
                                               act(acc_g.template select<16, 1>(m * 16),
                                                   acc_u.template select<16, 1>(m * 16), limit));
        } else {
            constexpr uint32_t UOFF = uint32_t(WG_N * WG_K) * STRIDE;
            const uint32_t slice = uint32_t(lane * WG_K) * STRIDE;
            es::slm_block_store<float, 64>(slice + uint32_t(tid) * STRIDE, acc_g.template select<64, 1>(0));
            es::slm_block_store<float, 64>(UOFF + slice + uint32_t(tid) * STRIDE, acc_u.template select<64, 1>(0));
            if constexpr (RC == 8) {
                es::slm_block_store<float, 64>(slice + uint32_t(tid) * STRIDE + 256u, acc_g.template select<64, 1>(64));
                es::slm_block_store<float, 64>(UOFF + slice + uint32_t(tid) * STRIDE + 256u,
                                               acc_u.template select<64, 1>(64));
            }
            es::barrier();
            if (tile >= ntiles) return;
            for (int m = tid; m < M; m += WG_K) {
                es::simd<float, 16> sg = es::slm_block_load<float, 16>(slice + uint32_t(m) * 64u);
                es::simd<float, 16> su = es::slm_block_load<float, 16>(UOFF + slice + uint32_t(m) * 64u);
                #pragma unroll
                for (int t = 1; t < WG_K; ++t) {
                    sg += es::slm_block_load<float, 16>(slice + uint32_t(t) * STRIDE + uint32_t(m) * 64u);
                    su += es::slm_block_load<float, 16>(UOFF + slice + uint32_t(t) * STRIDE + uint32_t(m) * 64u);
                }
                es::block_store<float, 16>(A + size_t(m) * N + n0, act(sg, su, limit));
            }
        }
    }
};

template<int WG_N, int WG_K>
inline void launch_dsv41_q5k_dual_shexp_cfg(sycl::queue& q, const uint8_t* WG, const uint8_t* WU, const float* X,
                                            float* A, float limit, int M, int N, int K) {
    if (!q.is_in_order() || !valid_q5k_dual_shexp_io(WG, WU, X, A, limit, M, N, K))
        throw std::invalid_argument("DSV41 invalid Q5_K dual shexp launch arguments");
    const size_t n_wg = size_t((N / 16 + WG_N - 1) / WG_N);
    const sycl::nd_range<2> grid({n_wg * WG_N, WG_K}, {size_t(WG_N), size_t(WG_K)});
    const auto* g = reinterpret_cast<const uint32_t*>(WG);
    const auto* u = reinterpret_cast<const uint32_t*>(WU);
    if (M <= 4)
        prof_emit(q.parallel_for(grid, EsimdDsv41Q5KDualShexpDecodeKernel<4, WG_N, WG_K>{g, u, X, A, limit, M, N, K}));
    else
        prof_emit(q.parallel_for(grid, EsimdDsv41Q5KDualShexpDecodeKernel<8, WG_N, WG_K>{g, u, X, A, limit, M, N, K}));
}

#endif // !B70_XE_LPG

inline bool try_launch_dsv41_q5k_dual_shexp_prefill_fp16(
    sycl::queue& q, const void* w_gate_q5k, const void* w_up_q5k, const sycl::half* x_hf, const float* sx_f32,
    sycl::half* act_hf, float* act_sx, float clamp_exp, int M, int FF, int E) {
#ifdef B70_XE_LPG
    (void)q; (void)w_gate_q5k; (void)w_up_q5k; (void)x_hf; (void)sx_f32; (void)act_hf; (void)act_sx;
    (void)clamp_exp; (void)M; (void)FF; (void)E;
    return false;
#else
    if (!q.is_in_order() || FF != 2304 || E != 5120 || !(clamp_exp > 0 && clamp_exp <= std::numeric_limits<float>::max()))
        return false;
    const size_t wb = size_t(FF / 16) * (E / 256) * kQ5KTileBytes;
    for (const auto* w : {w_gate_q5k, w_up_q5k})
        if (!q5k_shape_ok(GGML_Q5_K, w, M, FF, E) ||
            !valid_q5k_io(w, wb, x_hf, sx_f32, nullptr, M, E, FF, act_hf, act_sx))
            return false;
    constexpr size_t MT_M = 4, WG_N = 2;
    using Kernel = EsimdDsv41Q5KDualShexpPrefillKernel<MT_M, WG_N, 2>;
    const size_t rows = ((size_t(M) + 8 * MT_M - 1) / (8 * MT_M)) * MT_M;
    const sycl::nd_range<2> grid({size_t(FF / 32), rows}, {WG_N, MT_M});
    prof_emit(q.parallel_for(grid, Kernel{static_cast<const uint32_t*>(w_gate_q5k),
                                         static_cast<const uint32_t*>(w_up_q5k), x_hf, sx_f32, act_hf, act_sx,
                                         clamp_exp, M, FF, E}));
    return true;
#endif
}

inline bool try_launch_dsv41_q5k_dual_shexp_prefill_v3(
    sycl::queue& q, const void* w_gate_q5k, const void* w_up_q5k, const sycl::half* x_hf, const float* sx_f32,
    sycl::half* act_hf, float* act_sx, float clamp_exp, int M, int FF, int E) {
#ifdef B70_XE_LPG
    (void)q; (void)w_gate_q5k; (void)w_up_q5k; (void)x_hf; (void)sx_f32; (void)act_hf; (void)act_sx;
    (void)clamp_exp; (void)M; (void)FF; (void)E;
    return false;
#else
    if (!q.is_in_order() ||
        !q5k_shape_ok(GGML_Q5_K, w_gate_q5k, M, FF, E) ||
        !q5k_shape_ok(GGML_Q5_K, w_up_q5k, M, FF, E) ||
        !valid_q5k_dual_shexp_pf_io(w_gate_q5k, w_up_q5k, x_hf, sx_f32, act_hf, act_sx,
                                    clamp_exp, M, FF, E))
        return false;
    launch_dsv41_q5k_dual_shexp_prefill_v3<8>(q, w_gate_q5k, w_up_q5k, x_hf, sx_f32,
                                               act_hf, act_sx, clamp_exp, M);
    return true;
#endif
}

inline bool try_launch_dsv41_q5k_dual_shexp_prefill_v4(
    sycl::queue& q, const void* w_gate_q5k, const void* w_up_q5k, const sycl::half* x_hf, const float* sx_f32,
    sycl::half* act_hf, float* act_sx, float clamp_exp, int M, int FF, int E) {
#ifdef B70_XE_LPG
    (void)q; (void)w_gate_q5k; (void)w_up_q5k; (void)x_hf; (void)sx_f32; (void)act_hf; (void)act_sx;
    (void)clamp_exp; (void)M; (void)FF; (void)E;
    return false;
#else
    if (!q.is_in_order() ||
        !q5k_shape_ok(GGML_Q5_K, w_gate_q5k, M, FF, E) ||
        !q5k_shape_ok(GGML_Q5_K, w_up_q5k, M, FF, E) ||
        !valid_q5k_dual_shexp_pf_io(w_gate_q5k, w_up_q5k, x_hf, sx_f32, act_hf, act_sx,
                                    clamp_exp, M, FF, E))
        return false;
    launch_dsv41_q5k_dual_shexp_prefill_v4<8>(q, w_gate_q5k, w_up_q5k, x_hf, sx_f32,
                                               act_hf, act_sx, clamp_exp, M);
    return true;
#endif
}

inline void launch_pack_f32_to_fp16_sum(sycl::queue& q, const float* x_f32, sycl::half* x_hf, float* sx_f32,
                                        int M, int K) {
#ifdef B70_XE_LPG
    (void)q; (void)x_f32; (void)x_hf; (void)sx_f32; (void)M; (void)K;
    throw std::runtime_error("DSV41 FP16 pack+sum requires Xe2");
#else
    if (!q.is_in_order() || !valid_pack_f16_sum(x_f32, nullptr, x_hf, sx_f32, M, K))
        throw std::invalid_argument("DSV41 invalid FP16 pack+sum");
    const size_t blocks = size_t(M) * size_t(K / 32);
    prof_emit(q.parallel_for(sycl::nd_range<1>((blocks + 15) / 16 * 256, 256),
                             PackF16SumKernel<false>{x_f32, nullptr, x_hf, sx_f32, blocks, 0.0f}));
#endif
}

inline void launch_rms_norm_pack_f16_sum(sycl::queue& q, const float* x, const float* w, float* y_f32,
                                         sycl::half* y_hf, float* y_sx, int M, int dim, float eps = 1e-20f) {
#ifdef B70_XE_LPG
    (void)q; (void)x; (void)w; (void)y_f32; (void)y_hf; (void)y_sx; (void)M; (void)dim; (void)eps;
    throw std::runtime_error("DSV41 RMSNorm+FP16 pack+sum requires Xe2");
#else
    if (!q.is_in_order() || !valid_rms_norm_pack_f16_sum(x, w, y_f32, y_hf, y_sx, M, dim, eps))
        throw std::invalid_argument("DSV41 invalid RMSNorm+FP16 pack+sum");
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> partial(16, h);
        h.parallel_for(sycl::nd_range<1>{size_t(M) * 256, 256},
                       RmsNormPackF16SumKernel{x, w, y_f32, y_hf, y_sx, dim, eps, partial});
    }));
#endif
}

inline void launch_swiglu_clamp_f16_sum(sycl::queue& q, const float* g_f32, const float* u_f32, float clamp_exp,
                                        sycl::half* a_hf, float* sx_f32, int M, int FF) {
#ifdef B70_XE_LPG
    (void)q; (void)g_f32; (void)u_f32; (void)clamp_exp; (void)a_hf; (void)sx_f32; (void)M; (void)FF;
    throw std::runtime_error("DSV41 FP16 SwiGLU+sum requires Xe2");
#else
    if (!q.is_in_order() || !u_f32 || !valid_pack_f16_sum(g_f32, u_f32, a_hf, sx_f32, M, FF) ||
        !(clamp_exp > 0 && clamp_exp <= std::numeric_limits<float>::max()))
        throw std::invalid_argument("DSV41 invalid FP16 SwiGLU+sum");
    const size_t blocks = size_t(M) * size_t(FF / 32);
    prof_emit(q.parallel_for(sycl::nd_range<1>((blocks + 15) / 16 * 256, 256),
                             PackF16SumKernel<true>{g_f32, u_f32, a_hf, sx_f32, blocks, clamp_exp}));
#endif
}

inline bool try_launch_dsv41_q5k_prefill_fp16(sycl::queue& q, const void* w_q5k, const sycl::half* x_hf,
                                              const float* sx_f32, float* out_f32, int M, int N, int K,
                                              bool allow_v2 = true, bool allow_v3 = true, bool allow_v4 = true,
                                              bool allow_v5 = false) {
#ifdef B70_XE_LPG
    (void)q; (void)w_q5k; (void)x_hf; (void)sx_f32; (void)out_f32; (void)M; (void)N; (void)K; (void)allow_v2;
    (void)allow_v3; (void)allow_v4; (void)allow_v5;
    return false;
#else
    if (!q.is_in_order() || !out_f32 || !can_dsv41_q5k_prefill_fp16(GGML_Q5_K, w_q5k, M, N, K) ||
        !valid_q5k_io(w_q5k, size_t(N / 16) * size_t(K / 256) * kQ5KTileBytes, x_hf, sx_f32, out_f32, M, K, N))
        return false;
    const auto* W = static_cast<const uint8_t*>(w_q5k);
    const int v5 = allow_v5 && N % 32 == 0 ? q5k_v5_dense_cfg(N, K, M) : 0;
    if (v5 == 3) {
        launch_dsv41_q5k_v5<8, 2, false, false, 2, false>(q, W, x_hf, sx_f32, out_f32, nullptr, nullptr, M, N, K, 1, K, N);
        return true;
    }
    const int v4 = allow_v4 ? q5k_v4_dense_cfg(N, M) : 0;
    const int v3 = allow_v3 ? q5k_v3_dense_cfg(N, M) : 0;
    const int v2 = allow_v2 ? q5k_v2_dense_rp(N, M) : 0;
    if (v4 == 424)
        launch_dsv41_q5k_v4<4, 2, 4, false, false, true>(q, W, x_hf, sx_f32, out_f32, nullptr, nullptr,
                                                         M, N, K, 1, K, N);
    else if (v4 == 824)
        launch_dsv41_q5k_v4<8, 2, 4, false, false, true>(q, W, x_hf, sx_f32, out_f32, nullptr, nullptr,
                                                         M, N, K, 1, K, N);
    else if (v4 == 444)
        launch_dsv41_q5k_v4<4, 4, 4, false, false, false>(q, W, x_hf, sx_f32, out_f32, nullptr, nullptr,
                                                          M, N, K, 1, K, N);
    else if (v3 == 42)
        launch_dsv41_q5k_v3<4, 2, 4>(q, W, x_hf, sx_f32, out_f32, nullptr, nullptr, M, N, K, 1, K, N);
    else if (v3 == 46)
        launch_dsv41_q5k_v3<4, 2, 6>(q, W, x_hf, sx_f32, out_f32, nullptr, nullptr, M, N, K, 1, K, N);
    else if (v3 == 84)
        launch_dsv41_q5k_v3<8, 2, 4>(q, W, x_hf, sx_f32, out_f32, nullptr, nullptr, M, N, K, 1, K, N);
    else if (v2 == 4)
        launch_dsv41_q5k_wg1<4, 2, 4, false, false, true>(q, W, x_hf, sx_f32, out_f32, nullptr, nullptr, M, N, K, 1, K, N);
    else if (q5k_rows_per_thread(N, M) == 2)
        launch_dsv41_q5k_wg1<4, 4, 2>(q, W, x_hf, sx_f32, out_f32, nullptr, nullptr, M, N, K, 1, K, N);
    else
        launch_dsv41_q5k_wg1<4, 4, 1>(q, W, x_hf, sx_f32, out_f32, nullptr, nullptr, M, N, K, 1, K, N);
    return true;
#endif
}

inline bool try_launch_dsv41_q5k_grouped_woa_fp16(sycl::queue& q, const void* w_woa_q5k, const sycl::half* attn_hf,
                                                  const float* attn_sx, float* cat_f32, sycl::half* cat_hf_opt,
                                                  float* cat_sx_opt, int M, bool allow_v2 = true,
                                                  bool allow_v3 = true, bool allow_v4 = true, bool allow_v5 = false) {
#ifdef B70_XE_LPG
    (void)q; (void)w_woa_q5k; (void)attn_hf; (void)attn_sx; (void)cat_f32; (void)cat_hf_opt; (void)cat_sx_opt; (void)M;
    (void)allow_v2; (void)allow_v3; (void)allow_v4; (void)allow_v5;
    return false;
#else
    const size_t wb = size_t(kWoaGroups) * (kWoaN / 16) * (kWoaK / 256) * kQ5KTileBytes;
    if (!q.is_in_order() || !q5k_shape_ok(GGML_Q5_K, w_woa_q5k, M, kWoaN, kWoaK) ||
        !q5k_wins(kWoaN, kWoaK, M, true) || bool(cat_hf_opt) != bool(cat_sx_opt) ||
        !valid_q5k_io(w_woa_q5k, wb, attn_hf, attn_sx, cat_f32, M, kWoaXPitch, kWoaYPitch, cat_hf_opt, cat_sx_opt))
        return false;
    const auto* W = static_cast<const uint8_t*>(w_woa_q5k);
    // cat_f32 may be null only with cat_hf_opt (valid_q5k_io); the kernel then skips the FP32 store.
    (void)allow_v5;
    const int v4 = cat_hf_opt && allow_v4 ? q5k_v4_woa_cfg(M) : 0;
    if (v4 == 424)
        launch_dsv41_q5k_v4<4, 2, 4, true, true, true>(q, W, attn_hf, attn_sx, cat_f32, cat_hf_opt, cat_sx_opt,
                                                        M, kWoaN, kWoaK, kWoaGroups, kWoaXPitch, kWoaYPitch);
    else if (v4 == 824)
        launch_dsv41_q5k_v4<8, 2, 4, true, true, true>(q, W, attn_hf, attn_sx, cat_f32, cat_hf_opt, cat_sx_opt,
                                                        M, kWoaN, kWoaK, kWoaGroups, kWoaXPitch, kWoaYPitch);
    else if (cat_hf_opt && allow_v3 && q5k_v3_woa_cfg(M) == 42)
        launch_dsv41_q5k_v3<4, 2, 4, true, true>(q, W, attn_hf, attn_sx, cat_f32, cat_hf_opt, cat_sx_opt,
                                                 M, kWoaN, kWoaK, kWoaGroups, kWoaXPitch, kWoaYPitch);
    else if (cat_hf_opt && allow_v2 && q5k_v2_woa_rp(M) == 4)
        launch_dsv41_q5k_wg1<4, 2, 4, true, true, true>(q, W, attn_hf, attn_sx, cat_f32, cat_hf_opt, cat_sx_opt,
                                                        M, kWoaN, kWoaK, kWoaGroups, kWoaXPitch, kWoaYPitch);
    else if (cat_hf_opt && allow_v2 && q5k_v2_woa_rp(M) == 2)
        launch_dsv41_q5k_wg1<4, 4, 2, true, true>(q, W, attn_hf, attn_sx, cat_f32, cat_hf_opt, cat_sx_opt,
                                                  M, kWoaN, kWoaK, kWoaGroups, kWoaXPitch, kWoaYPitch);
    else if (cat_hf_opt)
        launch_dsv41_q5k_wg1<4, 4, 1, true, true>(q, W, attn_hf, attn_sx, cat_f32, cat_hf_opt, cat_sx_opt,
                                                  M, kWoaN, kWoaK, kWoaGroups, kWoaXPitch, kWoaYPitch);
    else
        launch_dsv41_q5k_wg1<4, 4, 1, true, false>(q, W, attn_hf, attn_sx, cat_f32, nullptr, nullptr,
                                                   M, kWoaN, kWoaK, kWoaGroups, kWoaXPitch, kWoaYPitch);
    return true;
#endif
}

// Wave-20O dense small-M Q5_K decode for DSV41 shapes that won Card 4 ABBA.
// Returns false (caller keeps launch_dense_dpas_m8) for every other shape.
inline bool try_launch_dsv41_q5k_decode(sycl::queue& q, const void* w_q5k, const float* x_f32, float* out_f32,
                                        int M, int N, int K, bool exact_order = true) {
#ifdef B70_XE_LPG
    (void)q; (void)w_q5k; (void)x_f32; (void)out_f32; (void)M; (void)N; (void)K; (void)exact_order;
    return false;
#else
    const Q5KDecodeCfg c = q5k_decode_cfg(N, K, exact_order);
    if (!q.is_in_order() || !can_dsv41_q5k_decode(GGML_Q5_K, w_q5k, M, N, K, exact_order) ||
        !valid_q5k_decode_io(w_q5k, size_t(N / 16) * size_t(K / 256) * kQ5KTileBytes, x_f32, out_f32, M, N, K,
                             K, N))
        return false;
    const auto* W = static_cast<const uint8_t*>(w_q5k);
    auto run = [&]<int WN, int WK>() {
        launch_dsv41_q5k_decode_cfg<WN, WK>(q, W, x_f32, out_f32, M, N, K, 1, K, N);
        return true;
    };
    if (c.wg_n == 2 && c.wg_k == 4) return run.template operator()<2, 4>();
    if (c.wg_n == 8 && c.wg_k == 2) return run.template operator()<8, 2>();
    if (c.wg_n == 1 && c.wg_k == 4) return run.template operator()<1, 4>();
    if (c.wg_n == 4 && c.wg_k == 2) return run.template operator()<4, 2>();
    if (c.wg_n == 1 && c.wg_k == 5) return run.template operator()<1, 5>();
    if (c.wg_n == 1 && c.wg_k == 8) return run.template operator()<1, 8>();
    if (c.wg_n == 1 && c.wg_k == 10) return run.template operator()<1, 10>();
    return false;
#endif
}

// Wave-20O grouped wo_a decode: attn [M, 32768] -> cat [M, 8192] in one launch.
inline bool try_launch_dsv41_q5k_grouped_woa_decode(sycl::queue& q, const void* w_woa_q5k, const float* attn_f32,
                                                    float* cat_f32, int M, bool exact_order = true) {
#ifdef B70_XE_LPG
    (void)q; (void)w_woa_q5k; (void)attn_f32; (void)cat_f32; (void)M; (void)exact_order;
    return false;
#else
    const size_t wb = size_t(kWoaGroups) * (kWoaN / 16) * (kWoaK / 256) * kQ5KTileBytes;
    if (!q.is_in_order() || M < 1 || M > 8 || !w_woa_q5k || (uintptr_t(w_woa_q5k) & 15u) ||
        !valid_q5k_decode_io(w_woa_q5k, wb, attn_f32, cat_f32, M, kWoaN, kWoaK, kWoaXPitch, kWoaYPitch, kWoaGroups))
        return false;
    const auto* W = static_cast<const uint8_t*>(w_woa_q5k);
    if (exact_order)
        launch_dsv41_q5k_decode_cfg<1, kWoaDecodeWgK, true>(q, W, attn_f32, cat_f32, M, kWoaN, kWoaK, kWoaGroups,
                                                            kWoaXPitch, kWoaYPitch);
    else
        launch_dsv41_q5k_decode_cfg<2, 8, true>(q, W, attn_f32, cat_f32, M, kWoaN, kWoaK, kWoaGroups, kWoaXPitch,
                                                kWoaYPitch);
    return true;
#endif
}

// Wave-20S. Match the existing decode split for each order so the K-block
// reduction (including the balanced split) stays bit-exact across M.
inline bool try_launch_dsv41_q5k_decode_hf(sycl::queue& q, const void* w_q5k, const sycl::half* x_hf,
                                           const float* sx_f32, float* out_f32, int M, int N, int K,
                                           bool exact_order = true) {
#ifdef B70_XE_LPG
    (void)q; (void)w_q5k; (void)x_hf; (void)sx_f32; (void)out_f32; (void)M; (void)N; (void)K; (void)exact_order;
    return false;
#else
    if (!can_dsv41_q5k_decode_hf(GGML_Q5_K, w_q5k, M, N, K, exact_order)) return false;
    const Q5KDecodeCfg c = q5k_decode_cfg(N, K, exact_order);
    const auto* W = static_cast<const uint8_t*>(w_q5k);
    auto run = [&]<int WN, int WK>() {
        return launch_dsv41_q5k_decode_hf_cfg<WN, WK>(q, W, x_hf, sx_f32, out_f32, M, N, K, 1, K, N);
    };
    if (c.wg_n == 4 && c.wg_k == 2) return run.template operator()<4, 2>();
    if (c.wg_n == 2 && c.wg_k == 4) return run.template operator()<2, 4>();
    if (c.wg_n == 1 && c.wg_k == 5) return run.template operator()<1, 5>();
    return false;
#endif
}

inline bool try_launch_dsv41_q5k_grouped_woa_decode_hf(sycl::queue& q, const void* w_woa_q5k,
                                                       const sycl::half* attn_hf, const float* attn_sx,
                                                       float* cat_f32, int M, bool exact_order = true) {
#ifdef B70_XE_LPG
    (void)q; (void)w_woa_q5k; (void)attn_hf; (void)attn_sx; (void)cat_f32; (void)M; (void)exact_order;
    return false;
#else
    if (!can_dsv41_q5k_grouped_woa_decode_hf(GGML_Q5_K, w_woa_q5k, M)) return false;
    const auto* W = static_cast<const uint8_t*>(w_woa_q5k);
    if (exact_order)
        return launch_dsv41_q5k_decode_hf_cfg<1, kWoaDecodeWgK, true>(
            q, W, attn_hf, attn_sx, cat_f32, M, kWoaN, kWoaK, kWoaGroups, kWoaXPitch, kWoaYPitch);
    return launch_dsv41_q5k_decode_hf_cfg<2, 8, true>(
        q, W, attn_hf, attn_sx, cat_f32, M, kWoaN, kWoaK, kWoaGroups, kWoaXPitch, kWoaYPitch);
#endif
}

// Wave-20R (Z140) issue #440: lossless raw-Q5_K wo_a for M = 2..8 (see valid_lossless_woa_io).
#ifndef B70_DSV41_Q5K_PREFILL_LIGHT
// w_woa_q5k is the raw GGUF [8 * 1024, 4096] Q5_K tensor; scratch_in holds M * 32768 floats and
// scratch_out M * 8192. Each group runs exactly project_rows' launch_gemm sequence. Returns false
// (caller keeps extract + project + insert) for M = 1, where both views are already contiguous.
inline bool try_launch_dsv41_lossless_strided_woa_q5k(sycl::queue& q, const void* w_woa_q5k, const float* attn_f32,
                                                      float* cat_f32, int M, float* scratch_in,
                                                      float* scratch_out) {
#ifdef B70_XE_LPG
    (void)q; (void)w_woa_q5k; (void)attn_f32; (void)cat_f32; (void)M; (void)scratch_in; (void)scratch_out;
    return false;
#else
    if (!q.is_in_order() || !valid_lossless_woa_io(w_woa_q5k, attn_f32, cat_f32, scratch_in, scratch_out, M))
        return false;
    const auto* W = static_cast<const uint8_t*>(w_woa_q5k);
    ::b70::dsv41_fast::launch_dsv41_deinterleave_wo_a_in(q, attn_f32, scratch_in, M);
    for (int g = 0; g < kWoaGroups; ++g) {
        const uint8_t* wg = W + size_t(g) * kWoaN * kWoaRawRowBytes;
        const float* x = scratch_in + size_t(g) * size_t(M) * kWoaK;
        float* y = scratch_out + size_t(g) * size_t(M) * kWoaN;
        for (int off = 0; off < M;) {  // project_rows
            const int n = verify_chunk_cap(M - off, kVerifyChunkMax);
            launch_gemm(q, GGML_Q5_K, wg, x + size_t(off) * kWoaK, y + size_t(off) * kWoaN, kWoaN, kWoaK, n,
                        nullptr, false, false, false, false,
                        kernel_plan::gemv_runtime_plan(), drafter_mode_on());
            off += n;
        }
    }
    ::b70::dsv41_fast::launch_dsv41_interleave_wo_a_out(q, scratch_out, cat_f32, M);
    return true;
#endif
}
#endif  // B70_DSV41_Q5K_PREFILL_LIGHT

// Wave-20U: one-launch wq_a [1280,5120] + wkv [512,5120] directly from FP32 X.
#ifndef B70_XE_LPG
template<int WG_N, int WG_K, bool UNIFORM>
inline void launch_dsv41_q5k_dual_qkv_decode_cfg(sycl::queue& q, const uint8_t* WQ, const uint8_t* WKV,
                                                 const float* X, float* YQ, float* YKV, int M) {
    if (!q.is_in_order() || !valid_q5k_dual_qkv_io(WQ, WKV, X, YQ, YKV, M))
        throw std::invalid_argument("DSV41 invalid dual Q5_K QKV launch arguments");
    constexpr int NQ = 1280, NKV = 512;
    const size_t total_tiles = size_t(NQ / 16 + (UNIFORM ? NKV / 16 : 0));
    const size_t n_wg = (total_tiles + WG_N - 1) / WG_N;
    const sycl::nd_range<2> grid({n_wg * WG_N, size_t(WG_K)}, {size_t(WG_N), size_t(WG_K)});
    const auto* wq = reinterpret_cast<const uint32_t*>(WQ);
    const auto* wkv = reinterpret_cast<const uint32_t*>(WKV);
    if (M <= 4)
        prof_emit(q.parallel_for(grid, EsimdDsv41Q5KDualQkvDecodeKernel<4, WG_N, WG_K, UNIFORM>{
            wq, wkv, X, YQ, YKV, M}));
    else
        prof_emit(q.parallel_for(grid, EsimdDsv41Q5KDualQkvDecodeKernel<8, WG_N, WG_K, UNIFORM>{
            wq, wkv, X, YQ, YKV, M}));
}
#endif

// Default to uniform Layout B; Layout A remains available through the cfg helper for calibration.
inline bool try_launch_dsv41_q5k_dual_qkv_decode(sycl::queue& q, const void* wq_a_q5k, const void* wkv_q5k,
                                                 const float* x_f32, float* y_q_f32, float* y_kv_f32, int M,
                                                 bool exact_order = false) {
#ifdef B70_XE_LPG
    (void)q; (void)wq_a_q5k; (void)wkv_q5k; (void)x_f32; (void)y_q_f32; (void)y_kv_f32; (void)M;
    (void)exact_order;
    return false;
#else
    if (!q.is_in_order() || !valid_q5k_dual_qkv_io(wq_a_q5k, wkv_q5k, x_f32, y_q_f32, y_kv_f32, M))
        return false;
    const auto* wq = static_cast<const uint8_t*>(wq_a_q5k);
    const auto* wkv = static_cast<const uint8_t*>(wkv_q5k);
    if (exact_order)
        launch_dsv41_q5k_dual_qkv_decode_cfg<1, 4, true>(q, wq, wkv, x_f32, y_q_f32, y_kv_f32, M);
    else
        launch_dsv41_q5k_dual_qkv_decode_cfg<1, 10, true>(q, wq, wkv, x_f32, y_q_f32, y_kv_f32, M);
    return true;
#endif
}

// Wave-20P: sh_gate + sh_up + clamped SwiGLU in one launch for M = 1..8.
// act_out = SwiGLU(min(g, c), clamp(u, -c, c)); g/u sums 0-ULP to Wave-20O with the same WG_K.
inline bool try_launch_dsv41_q5k_dual_shexp_decode(sycl::queue& q, const void* w_gate_q5k, const void* w_up_q5k,
                                                   const float* x_f32, float* act_out_f32, float clamp_exp, int M,
                                                   int FF, int E, bool exact_order = false) {
#ifdef B70_XE_LPG
    (void)q; (void)w_gate_q5k; (void)w_up_q5k; (void)x_f32; (void)act_out_f32; (void)clamp_exp; (void)M; (void)FF;
    (void)E; (void)exact_order;
    return false;
#else
    if (!q.is_in_order() ||
        !valid_q5k_dual_shexp_io(w_gate_q5k, w_up_q5k, x_f32, act_out_f32, clamp_exp, M, FF, E))
        return false;
    const auto* G = static_cast<const uint8_t*>(w_gate_q5k);
    const auto* U = static_cast<const uint8_t*>(w_up_q5k);
    const Q5KDualCfg c = q5k_dual_shexp_cfg(FF, E, exact_order);
    if (c.wg_n == 1 && c.wg_k == 4)
        launch_dsv41_q5k_dual_shexp_cfg<1, 4>(q, G, U, x_f32, act_out_f32, clamp_exp, M, FF, E);
    else if (c.wg_n == 1 && c.wg_k == 10)
        launch_dsv41_q5k_dual_shexp_cfg<1, 10>(q, G, U, x_f32, act_out_f32, clamp_exp, M, FF, E);
    else
        return false;
    return true;
#endif
}

#endif // B70_SHARED_HOST_ONLY

} // namespace b70::dsv41_prefill_fast
