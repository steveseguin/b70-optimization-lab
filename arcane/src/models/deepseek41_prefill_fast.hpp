#pragma once
// DeepSeek-V4.1-Flash model-local prefill & exact decode helpers (Wave-20H).
// Included ONLY from deepseek41_graph.hpp (mla_moe_tu.cpp).

#include "dsv41_ep.hpp"
#include "dispatch_m.hpp"
#include "gguf.hpp"
#include "xe2_dsv41_attn.hpp"
#ifndef B70_SHARED_HOST_ONLY
#include "deepseek41_moe_hits.hpp"
#include "device.hpp"
#include "xe2_dense_kquant_iq4xs_dpas_m8.hpp"
#include "xe2_gemv.hpp"
#endif

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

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
                                               N, K, M - row, nullptr, false, nullptr, N);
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

inline bool launch_dsv41_q8p_fp16_prepacked(sycl::queue& q, const uint8_t* W, const sycl::half* P,
                                            float* Y, int N, int K, int M) {
    if (!q.is_in_order() || !valid_q8p_gemm(W, P, Y, N, K, M, K, N, false)) return false;
    const auto* p_bf = reinterpret_cast<const sycl::ext::oneapi::bfloat16*>(P);
    if (N < 1024) {
        const int Mpad = ((M + 15) / 16) * 16;
        return try_launch_esimd_xmx_q8p_fp16<GGML_Q8_0_P, 2, 4, false, true>(
            q, W, p_bf, Y, nullptr, N, K, M, Mpad, false, 1);
    }
    const int Mpad = ((M + 31) / 32) * 32;
    return try_launch_esimd_xmx_q8p_fp16<GGML_Q8_0_P, 4, 8, false, true>(
        q, W, p_bf, Y, nullptr, N, K, M, Mpad, false, 1);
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
