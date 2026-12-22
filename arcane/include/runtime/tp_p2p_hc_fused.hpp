#pragma once
// Wave-8N Track A: direct P2P reduce fused with HC post-combine and grouped RMSNorm.
// One work-group owns one token row and all four HC streams. Each source element is read once,
// summed with the exact TP tree, and kept in registers across the four stream updates.

#include "tp_allreduce.hpp"

namespace b70 {

inline bool tp_p2p_hc_fused_enabled() noexcept {
    static const bool on = env_flag("B70_TP_P2P_HC_FUSED", true);
    return on;
}

inline bool tp_p2p_hc_per_stream_enabled() noexcept {
    static const bool on = env_flag("B70_TP_P2P_HC_PER_STREAM", false);
    return on;
}

// Wave-25X: run the FP32 peer rendezvous inside the fused reduce kernel. 0 restores the separate mailbox launch.
inline bool tp_p2p_fused_barrier_enabled() noexcept {
    static const bool on = env_flag("B70_TP_P2P_FUSED_BARRIER", true);
    return on;
}

namespace detail {

inline sycl::float4 ld_f4(const float* base, size_t idx4) noexcept {
    const float* p = base + idx4 * 4u;
    return sycl::float4(p[0], p[1], p[2], p[3]);
}

inline void st_f4(float* base, size_t idx4, sycl::float4 v) noexcept {
    float* p = base + idx4 * 4u;
    p[0] = v.x(); p[1] = v.y(); p[2] = v.z(); p[3] = v.w();
}

inline void st_h4(sycl::half* base, size_t idx4, sycl::float4 y) noexcept {
    sycl::half* p = base + idx4 * 4u;
    p[0] = static_cast<sycl::half>(y.x());
    p[1] = static_cast<sycl::half>(y.y());
    p[2] = static_cast<sycl::half>(y.z());
    p[3] = static_cast<sycl::half>(y.w());
}

inline void st_bf4(sycl::ext::oneapi::bfloat16* base, size_t idx4, sycl::uint2 packed) noexcept {
    uint32_t words[2] = {packed.x(), packed.y()};
    std::memcpy(base + idx4 * 4u, words, sizeof(words));
}

inline sycl::float4 ld_f4(const uint16_t* base, size_t idx4) noexcept {
    return tp_p2p_load_bf16x4(base, idx4);
}

template <int TP, class Wire>
inline sycl::float4 tp_p2p_hc_sum4(
    const Wire* s0, const Wire* s1, const Wire* s2, const Wire* s3, size_t i
) noexcept {
    static_assert(TP == 2 || TP == 4, "Qwen4 P2P requires TP=2 or 4");
    sycl::float4 v[TP];
    v[0] = ld_f4(s0, i);
    v[1] = ld_f4(s1, i);
    if constexpr (TP == 4) {
        v[2] = ld_f4(s2, i);
        v[3] = ld_f4(s3, i);
    }
    return tp_p2p_tree_sum<TP>(v);
}

inline void tp_p2p_hc_pack_bf4(sycl::float4 v, sycl::uint2& p0, sycl::uint2& p1) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    uint16_t a0, b0, a1, b1, a2, b2, a3, b3;
    bf16_split2(v.x(), a0, b0);
    bf16_split2(v.y(), a1, b1);
    bf16_split2(v.z(), a2, b2);
    bf16_split2(v.w(), a3, b3);
    p0 = sycl::uint2(static_cast<uint32_t>(a0) | (static_cast<uint32_t>(a1) << 16u),
                     static_cast<uint32_t>(a2) | (static_cast<uint32_t>(a3) << 16u));
    p1 = sycl::uint2(static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16u),
                     static_cast<uint32_t>(b2) | (static_cast<uint32_t>(b3) << 16u));
}

template <class Wire>
inline bool tp_p2p_hc_common_can_launch(
    int tp, const Wire* const* srcs, float* res_hc, const float* inject, int M, int hc, int E
) {
    if (tp == 3) throw std::invalid_argument("Qwen4 P2P requires TP=2 or 4");
    static_assert(std::is_same_v<Wire, float> || std::is_same_v<Wire, uint16_t>);
    constexpr size_t src_align = 4u * sizeof(Wire);
    if (!tp_p2p_hc_fused_enabled() || tp < 2 || tp > 4 || !srcs || !res_hc || !inject ||
        M < 1 || hc != 4 || E != 2048 || (reinterpret_cast<uintptr_t>(res_hc) & 15u) != 0u) {
        return false;
    }
    for (int k = 0; k < tp; ++k) {
        if (!srcs[k] || (reinterpret_cast<uintptr_t>(srcs[k]) & (src_align - 1u)) != 0u) return false;
    }
    return true;
}

} // namespace detail

// The last rank owns the partial 32-row tile, including when M is not divisible by TP.
inline int tp_hc_row_boundary(int M, int tp, int rank) noexcept {
    return rank == tp ? M : ((M / 32) * rank / tp) * 32;
}

template <int TP>
struct TpP2pAllGatherF32Kernel {
    const sycl::float4* s0 = nullptr;
    const sycl::float4* s1 = nullptr;
    const sycl::float4* s2 = nullptr;
    const sycl::float4* s3 = nullptr;
    size_t b1 = 0;
    size_t b2 = 0;
    size_t b3 = 0;
    sycl::float4* dst = nullptr;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        const sycl::float4* owner = (i >= b1) ? s1 : s0;
        if constexpr (TP == 4) {
            if (i >= b2) owner = s2;
            if (i >= b3) owner = s3;
        }
        dst[i] = owner[i];
    }
};

// All phase pointers and dst start at row 'first' of this gather window.
// Both supported row widths (2048 and 8192 floats) contain whole groups of 256 float4s.
inline sycl::event launch_tp_p2p_hc_allgather(sycl::queue& q, int tp, const float* const* srcs,
                                              float* dst, int M, int first, int rows, int width) {
    auto bound4 = [&](int k) -> size_t {
        const int boundary = std::clamp(tp_hc_row_boundary(M, tp, k) - first, 0, rows);
        return static_cast<size_t>(boundary) * static_cast<size_t>(width / 4);
    };
    auto launch = [&]<int TP>() {
        TpP2pAllGatherF32Kernel<TP> kernel{};
        kernel.dst = reinterpret_cast<sycl::float4*>(dst);
        kernel.s0  = reinterpret_cast<const sycl::float4*>(srcs[0]);
        kernel.s1  = reinterpret_cast<const sycl::float4*>(srcs[1]);
        kernel.b1  = bound4(1);
        if constexpr (TP == 4) {
            kernel.s2 = reinterpret_cast<const sycl::float4*>(srcs[2]);
            kernel.b2 = bound4(2);
            kernel.s3 = reinterpret_cast<const sycl::float4*>(srcs[3]);
            kernel.b3 = bound4(3);
        }
        return q.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * static_cast<size_t>(width / 4), 256), kernel);
    };
    if (tp == 2) return launch.template operator()<2>();
    if (tp == 4) return launch.template operator()<4>();
    throw std::invalid_argument("Qwen4: unsupported HC allgather topology");
}

// Each peer stages only its owned rows at their offsets within this strip.
template <int TP>
struct TpP2pQsaAllGatherU4Kernel {
    const sycl::uint4* s0;
    const sycl::uint4* s1;
    const sycl::uint4* s2;
    const sycl::uint4* s3;
    size_t b1, b2, b3;
    sycl::uint4* dst;
    size_t count4;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i >= count4) return;
        const sycl::uint4* owner = (i >= b1) ? s1 : s0;
        if constexpr (TP == 4) {
            if (i >= b2) owner = s2;
            if (i >= b3) owner = s3;
        }
        dst[i] = owner[i];
    }
};

inline sycl::event launch_tp_p2p_qsa_allgather(sycl::queue& q, int tp, const float* const* srcs,
                                               int32_t* dst, int first_row, int rows, int n_top_pool, int M) {
    if (!q.is_in_order() || n_top_pool <= 0 || n_top_pool % 4 || first_row < 0 || rows <= 0 ||
        rows > M || first_row > M - rows)
        throw std::logic_error("Qwen4: invalid QSA P2P allgather strip or queue");
    const size_t width4 = static_cast<size_t>(n_top_pool / 4);
    const size_t count4 = static_cast<size_t>(rows) * width4;
    auto bound4 = [&](int r) {
        return static_cast<size_t>(std::clamp(r * (M / tp) + std::min(r, M % tp) - first_row, 0, rows)) * width4;
    };
    auto launch = [&]<int TP>() {
        TpP2pQsaAllGatherU4Kernel<TP> kernel{};
        kernel.s0 = reinterpret_cast<const sycl::uint4*>(srcs[0]);
        kernel.s1 = reinterpret_cast<const sycl::uint4*>(srcs[1]);
        kernel.b1 = bound4(1);
        if constexpr (TP == 4) {
            kernel.s2 = reinterpret_cast<const sycl::uint4*>(srcs[2]);
            kernel.b2 = bound4(2);
            kernel.s3 = reinterpret_cast<const sycl::uint4*>(srcs[3]);
            kernel.b3 = bound4(3);
        }
        kernel.dst = reinterpret_cast<sycl::uint4*>(dst);
        kernel.count4 = count4;
        constexpr size_t wg = 256;
        return q.parallel_for(sycl::nd_range<1>(((count4 + wg - 1) / wg) * wg, wg), kernel);
    };
    if (tp == 2) return launch.template operator()<2>();
    if (tp == 4) return launch.template operator()<4>();
    throw std::invalid_argument("Qwen4: unsupported QSA allgather topology");
}

template <int TP, bool P2P_BF16 = false>
struct TpP2pHcCombineNorm2048Kernel {
    static constexpr int SG = 16;
    static constexpr int NSG = 16;
    static constexpr int WG = NSG * SG;

    using Wire = std::conditional_t<P2P_BF16, uint16_t, float>;
    const Wire* s0;
    const Wire* s1;
    const Wire* s2;
    const Wire* s3;
    float* res_hc;
    const float* inject;
    const float* next_w_norm;
    float* next_xn;
    sycl::half* next_xn_fp16;
    sycl::ext::oneapi::bfloat16* next_xn_bf16;
    size_t next_xn_bf16_plane;
    float eps;
    sycl::local_accessor<float, 1> ssum;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const size_t m = it.get_group(0);
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int tid = sg_id * SG + lane;
        const size_t row4 = m * 512u;

        const sycl::float4 bv0 = detail::tp_p2p_hc_sum4<TP>(s0, s1, s2, s3, row4 + tid);
        const sycl::float4 bv1 = detail::tp_p2p_hc_sum4<TP>(s0, s1, s2, s3, row4 + tid + 256);

#pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            const size_t ms = m * 4u + static_cast<unsigned>(s);
            const float w_inj = 2.0f / (1.0f + sycl::exp(-inject[ms]));
            float* rb = res_hc + ms * 2048u;
            const float* wb = next_w_norm + static_cast<size_t>(s) * 2048u;
            float* ob = next_xn + ms * 2048u;

            const sycl::float4 rv0 = detail::ld_f4(rb, tid);
            const sycl::float4 rv1 = detail::ld_f4(rb, tid + 256);
            const sycl::float4 v0(rv0.x() + bv0.x() * w_inj, rv0.y() + bv0.y() * w_inj,
                                  rv0.z() + bv0.z() * w_inj, rv0.w() + bv0.w() * w_inj);
            const sycl::float4 v1(rv1.x() + bv1.x() * w_inj, rv1.y() + bv1.y() * w_inj,
                                  rv1.z() + bv1.z() * w_inj, rv1.w() + bv1.w() * w_inj);
            detail::st_f4(rb, tid, v0);
            detail::st_f4(rb, tid + 256, v1);

            const float acc = v0.x() * v0.x() + v0.y() * v0.y() + v0.z() * v0.z() + v0.w() * v0.w()
                            + v1.x() * v1.x() + v1.y() * v1.y() + v1.z() * v1.z() + v1.w() * v1.w();
            const float sg_s = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (s != 0) it.barrier(sycl::access::fence_space::local_space);
            if (lane == 0) ssum[sg_id] = sg_s;
            it.barrier(sycl::access::fence_space::local_space);
            const float tot = sycl::reduce_over_group(sg, ssum[lane], sycl::plus<float>());
            const float inv = sycl::rsqrt(tot * (1.0f / 2048.0f) + eps);

            const sycl::float4 wv0 = detail::ld_f4(wb, tid);
            const sycl::float4 wv1 = detail::ld_f4(wb, tid + 256);
            const sycl::float4 y0(v0.x() * inv * wv0.x(), v0.y() * inv * wv0.y(),
                                  v0.z() * inv * wv0.z(), v0.w() * inv * wv0.w());
            const sycl::float4 y1(v1.x() * inv * wv1.x(), v1.y() * inv * wv1.y(),
                                  v1.z() * inv * wv1.z(), v1.w() * inv * wv1.w());
            detail::st_f4(ob, tid, y0);
            detail::st_f4(ob, tid + 256, y1);
            if (next_xn_fp16) {
                sycl::half* hb = next_xn_fp16 + ms * 2048u;
                detail::st_h4(hb, tid, y0);
                detail::st_h4(hb, tid + 256, y1);
            } else if (next_xn_bf16) {
                sycl::uint2 p0a, p1a, p0b, p1b;
                detail::tp_p2p_hc_pack_bf4(y0, p0a, p1a);
                detail::tp_p2p_hc_pack_bf4(y1, p0b, p1b);
                sycl::ext::oneapi::bfloat16* qb0 = next_xn_bf16 + ms * 2048u;
                sycl::ext::oneapi::bfloat16* qb1 = next_xn_bf16 + next_xn_bf16_plane + ms * 2048u;
                detail::st_bf4(qb0, tid, p0a);
                detail::st_bf4(qb0, tid + 256, p0b);
                detail::st_bf4(qb1, tid, p1a);
                detail::st_bf4(qb1, tid + 256, p1b);
            }
        }
    }
};

template <int TP, bool P2P_BF16 = false>
struct TpP2pHcCombine2048Kernel {
    static constexpr int SG = 16;
    static constexpr int NSG = 16;
    static constexpr int WG = NSG * SG;

    using Wire = std::conditional_t<P2P_BF16, uint16_t, float>;
    const Wire* s0;
    const Wire* s1;
    const Wire* s2;
    const Wire* s3;
    float* res_hc;
    const float* inject;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        const size_t m = it.get_group(0);
        const int tid = static_cast<int>(it.get_local_id(0));
        const size_t row4 = m * 512u;
        const sycl::float4 bv0 = detail::tp_p2p_hc_sum4<TP>(s0, s1, s2, s3, row4 + tid);
        const sycl::float4 bv1 = detail::tp_p2p_hc_sum4<TP>(s0, s1, s2, s3, row4 + tid + 256);

#pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            const size_t ms = m * 4u + static_cast<unsigned>(s);
            const float w_inj = 2.0f / (1.0f + sycl::exp(-inject[ms]));
            float* rb = res_hc + ms * 2048u;
            const sycl::float4 rv0 = detail::ld_f4(rb, tid);
            const sycl::float4 rv1 = detail::ld_f4(rb, tid + 256);
            detail::st_f4(rb, tid, sycl::float4(rv0.x() + bv0.x() * w_inj, rv0.y() + bv0.y() * w_inj,
                                                rv0.z() + bv0.z() * w_inj, rv0.w() + bv0.w() * w_inj));
            detail::st_f4(rb, tid + 256, sycl::float4(rv1.x() + bv1.x() * w_inj, rv1.y() + bv1.y() * w_inj,
                                                      rv1.z() + bv1.z() * w_inj, rv1.w() + bv1.w() * w_inj));
        }
    }
};

template <int TP, bool P2P_BF16 = false>
struct TpP2pHcCombineNormStream2048Kernel {
    static constexpr int SG = 16;
    static constexpr int NSG = 16;
    static constexpr int WG = NSG * SG;

    using Wire = std::conditional_t<P2P_BF16, uint16_t, float>;
    const Wire* s0;
    const Wire* s1;
    const Wire* s2;
    const Wire* s3;
    float* res_hc;
    const float* inject;
    const float* next_w_norm;
    float* next_xn;
    sycl::half* next_xn_fp16;
    sycl::ext::oneapi::bfloat16* next_xn_bf16;
    size_t next_xn_bf16_plane;
    float eps;
    sycl::local_accessor<float, 1> ssum;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const size_t ms = it.get_group(0);
        const size_t m = ms >> 2u;
        const size_t s = ms & 3u;
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int tid = sg_id * SG + lane;
        const size_t row4 = m * 512u;

        const float w_inj = 2.0f / (1.0f + sycl::exp(-inject[ms]));
        const sycl::float4 bv0 = detail::tp_p2p_hc_sum4<TP>(s0, s1, s2, s3, row4 + tid);
        const sycl::float4 bv1 = detail::tp_p2p_hc_sum4<TP>(s0, s1, s2, s3, row4 + tid + 256);

        float* rb = res_hc + ms * 2048u;
        const float* wb = next_w_norm + s * 2048u;
        float* ob = next_xn + ms * 2048u;

        const sycl::float4 rv0 = detail::ld_f4(rb, tid);
        const sycl::float4 rv1 = detail::ld_f4(rb, tid + 256);
        const sycl::float4 v0(rv0.x() + bv0.x() * w_inj, rv0.y() + bv0.y() * w_inj,
                              rv0.z() + bv0.z() * w_inj, rv0.w() + bv0.w() * w_inj);
        const sycl::float4 v1(rv1.x() + bv1.x() * w_inj, rv1.y() + bv1.y() * w_inj,
                              rv1.z() + bv1.z() * w_inj, rv1.w() + bv1.w() * w_inj);
        detail::st_f4(rb, tid, v0);
        detail::st_f4(rb, tid + 256, v1);

        const float acc = v0.x() * v0.x() + v0.y() * v0.y() + v0.z() * v0.z() + v0.w() * v0.w()
                        + v1.x() * v1.x() + v1.y() * v1.y() + v1.z() * v1.z() + v1.w() * v1.w();
        const float sg_s = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) ssum[sg_id] = sg_s;
        it.barrier(sycl::access::fence_space::local_space);
        const float tot = sycl::reduce_over_group(sg, ssum[lane], sycl::plus<float>());
        const float inv = sycl::rsqrt(tot * (1.0f / 2048.0f) + eps);

        const sycl::float4 wv0 = detail::ld_f4(wb, tid);
        const sycl::float4 wv1 = detail::ld_f4(wb, tid + 256);
        const sycl::float4 y0(v0.x() * inv * wv0.x(), v0.y() * inv * wv0.y(),
                              v0.z() * inv * wv0.z(), v0.w() * inv * wv0.w());
        const sycl::float4 y1(v1.x() * inv * wv1.x(), v1.y() * inv * wv1.y(),
                              v1.z() * inv * wv1.z(), v1.w() * inv * wv1.w());
        detail::st_f4(ob, tid, y0);
        detail::st_f4(ob, tid + 256, y1);
        if (next_xn_fp16) {
            sycl::half* hb = next_xn_fp16 + ms * 2048u;
            detail::st_h4(hb, tid, y0);
            detail::st_h4(hb, tid + 256, y1);
        } else if (next_xn_bf16) {
            sycl::uint2 p0a, p1a, p0b, p1b;
            detail::tp_p2p_hc_pack_bf4(y0, p0a, p1a);
            detail::tp_p2p_hc_pack_bf4(y1, p0b, p1b);
            sycl::ext::oneapi::bfloat16* qb0 = next_xn_bf16 + ms * 2048u;
            sycl::ext::oneapi::bfloat16* qb1 = next_xn_bf16 + next_xn_bf16_plane + ms * 2048u;
            detail::st_bf4(qb0, tid, p0a);
            detail::st_bf4(qb0, tid + 256, p0b);
            detail::st_bf4(qb1, tid, p1a);
            detail::st_bf4(qb1, tid + 256, p1b);
        }
    }
};

// Wave-25X: the TpP2pGpuBarrier rendezvous, run by each work-group ahead of its peer reads.
// This rank's payload was written by earlier kernels on the in-order queue, so it is complete before any
// group starts and whichever group arrives first may publish it.
// No deadlock, for any group count or dispatch order: a group waits only for the peers' signals. On each
// peer that signal comes from the first group to run, which sends it before it waits for anything. No
// group ever waits for another group on its own GPU. A missing peer ends at TpP2pGpuBarrier::poll_limit.
// Peers overwrite the phase read here only after the next collective's signal from this rank, and the
// in-order queue sends that after this kernel has finished.
struct TpP2pInlineBarrier {
    TpP2pGpuBarrier mailbox;

    // Call from one work item per group, then cross a group barrier before reading peer memory.
    void arrive(bool many_groups) const {
        constexpr auto system = sycl::memory_scope::system;
        using Slot = sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, system,
                                      sycl::access::address_space::global_space>;
        using Claim = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                       sycl::access::address_space::global_space>;
        constexpr unsigned stride = TpP2pGpuBarrier::stride;
        const uint32_t seq = mailbox.seq;
        Slot timeout(mailbox.own[TpP2pGpuBarrier::timeout_slot]);
        const uint32_t failed = timeout.load(sycl::memory_order::relaxed);
        if (failed) return;
        // Peers never write this rank's own slot, so it holds the last claimed sequence.
        // Always update it (even for !many_groups) to prevent a 2^32 - 1 wrap match on the next many_groups call.
        Claim own_claim(mailbox.own[mailbox.rank * stride]);
        const bool first = !many_groups ? (own_claim.store(seq), true) : (own_claim.exchange(seq) != seq);
        if (first) {
            sycl::atomic_fence(sycl::memory_order::release, system);
#pragma unroll
            for (int k = 0; k < TP_MAX_RANKS; ++k) {
                if (k < mailbox.world && k != mailbox.rank)
                    Slot(mailbox.boxes[k][mailbox.rank * stride]).store(seq, sycl::memory_order::relaxed);
            }
        }
        unsigned polls = 0;
        for (int k = 0; k < mailbox.world; ++k) {
            if (k == mailbox.rank) continue;
            Slot slot(mailbox.own[k * stride]);
            while (static_cast<int32_t>(slot.load(sycl::memory_order::acquire) - seq) < 0) {
                if (++polls == TpP2pGpuBarrier::poll_limit) {
                    timeout.store(seq, sycl::memory_order::relaxed);
                    return;
                }
            }
        }
        sycl::atomic_fence(sycl::memory_order::acquire, system);
    }
};

template <class Kernel>
struct TpP2pWithBarrier {
    Kernel body;
    TpP2pInlineBarrier rendezvous;

    auto get(sycl::ext::oneapi::experimental::properties_tag tag) const { return body.get(tag); }

    void operator()(sycl::nd_item<1> it) const {
        if (it.get_local_linear_id() == 0) rendezvous.arrive(it.get_group_range(0) > 1);
        // Formally emit CrossWorkgroupMemory so peer loads in body(it) cannot hoist across the barrier.
        it.barrier(sycl::access::fence_space::global_space);
        body(it);
    }
};

// TpP2pPackBf16GpuBarrier with the same arrival counting (only the last group signals and waits), but a
// work-group fence per thread instead of a system one: the group shares an L1, and the last group's
// leader acquires every other group's writes before its system-scope release.
struct TpP2pPackBf16InlineBarrier {
    TpP2pInlineBarrier rendezvous;
    const float* src;
    uint16_t* packed;
    size_t n4;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        for (size_t i = it.get_global_linear_id(); i < n4; i += it.get_global_range(0)) {
            const auto v = reinterpret_cast<const sycl::float4*>(src)[i];
            reinterpret_cast<sycl::ushort4*>(packed)[i] = tp_p2p_pack_bf16x4(v);
        }
        sycl::group_barrier(it.get_group(), sycl::memory_scope::system);
        if (it.get_local_linear_id() != 0) return;
        const uint32_t groups = static_cast<uint32_t>(it.get_group_range(0));
        if (groups > 1) {
            using Arrivals = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                              sycl::access::address_space::global_space>;
            Arrivals arrived(rendezvous.mailbox.own[TpP2pGpuBarrier::pack_arrivals_slot]);
            if (arrived.fetch_add(1u, sycl::memory_order::acq_rel) + 1u != groups) return;
            arrived.store(0u);
        }
        rendezvous.arrive(false);
    }
};

namespace detail {
template <class Kernel>
inline void tp_p2p_hc_parallel_for(sycl::handler& h, const sycl::nd_range<1>& nr, const Kernel& kernel,
                                   const TpP2pGpuBarrier* mailbox) {
    if constexpr (std::is_same_v<typename Kernel::Wire, float>) {
        if (mailbox) {
            h.parallel_for(nr, TpP2pWithBarrier<Kernel>{kernel, {*mailbox}});
            return;
        }
    } else if (mailbox) {
        throw std::logic_error("Qwen4: the in-kernel P2P barrier needs an FP32 payload");
    }
    h.parallel_for(nr, kernel);
}
} // namespace detail

// The GPU-mailbox branch of TPAllReduce::allreduce_p2p_rank_custom, with the mailbox handed to the reduce
// kernel (FP32) or run at the end of the pack kernel (BF16). Call only when tp_p2p_fused_barrier_would_run()
// holds. launch(srcs, dst) submits one reduce kernel, which must run the rendezvous when handed_over is set
// (it is, during an FP32 launch only). All ranks take the same branch in the same order.
// Row limits are where the saving stops being clear: FP32 is a tie at 16 rows, BF16 still gains there.
inline constexpr size_t TP_P2P_FUSED_BARRIER_MAX_F32 = 8u * 2048u;
inline constexpr size_t TP_P2P_FUSED_BARRIER_MAX_BF16 = 16u * 2048u;

inline bool tp_p2p_fused_barrier_would_run(const TPAllReduce& ar, size_t count, const sycl::queue& q, bool bf16) {
    return tp_p2p_fused_barrier_enabled() && tp_p2p_hc_fused_enabled() && (ar.tp == 2 || ar.tp == 4) &&
           count <= (bf16 ? TP_P2P_FUSED_BARRIER_MAX_BF16 : TP_P2P_FUSED_BARRIER_MAX_F32) && (count & 3u) == 0u &&
           (bf16 ? ar.p2p_bf16_would_run(count, q) : ar.p2p_gpu_barrier_would_run(count, q));
}

// For a caller whose fused kernel refused the launch after the mailbox was handed over.
inline void launch_tp_p2p_mailbox(sycl::queue& q, const TpP2pGpuBarrier& box) {
    if (!q.is_in_order()) throw std::logic_error("Qwen4: P2P mailbox needs an in-order queue");
    const TpP2pGpuBarrier mailbox = box;
    q.single_task(mailbox);
}

template <class PreWaitFn, class LaunchFn>
inline float* allreduce_p2p_rank_fused_barrier(TPAllReduce& ar, int r, sycl::queue& q, uint32_t in_phase, size_t count,
                                               bool bf16, PreWaitFn&& while_inflight, LaunchFn&& launch,
                                               const TpP2pGpuBarrier*& handed_over,
                                               sycl::event* out_mark = nullptr, sycl::event* out_reduce = nullptr) {
    if (!ar.p2p_ready || (ar.tp != 2 && ar.tp != 4) || ar.diag_on || r < 0 || r >= ar.tp ||
        count > ar.p2p_cap || count > ar.p2p_gpu_max_elems || (count & 3u) != 0u ||
        (bf16 && !ar.p2p_bf16_storage) || !q.is_in_order())
        throw std::logic_error("Qwen4: fused P2P barrier called outside its contract");
    while_inflight();
    const uint32_t ph = in_phase & 1u;
    const float* srcs[TP_MAX_RANKS]{};
    for (int k = 0; k < ar.tp; ++k) srcs[k] = ar.p2p_src[r][k][ph];
    if (out_mark) {
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif
        const bool discard = q.has_property<sycl::ext::oneapi::property::queue::discard_events>();
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
        if (discard) throw std::invalid_argument("Qwen4: fused P2P barrier requested events on a discard_events queue");
        *out_mark = q.ext_oneapi_submit_barrier();
    }
    // Same host rendezvous while kernels load as the separate mailbox: module creation must not use up
    // a peer's poll budget.
    const size_t warm_bkt = ::b70::verify_mode_on() ? 3u : (count <= 8192u ? 0u : (count <= 32768u ? 1u : 2u));
    if (ar.p2p_gpu_warm_cnt[warm_bkt][r] < TPAllReduce::kP2pGpuWarmCollectives) {
        q.wait_and_throw();
        ar.barrier.arrive("Qwen4: peer aborted during fused P2P barrier warmup");
        ++ar.p2p_gpu_warm_cnt[warm_bkt][r];
    }
    if (ar.p2p_gpu_seq[r] == UINT32_MAX) ar.p2p_gpu_seq[r] = 0;
    const uint32_t seq = ++ar.p2p_gpu_seq[r];
    ar.p2p_gpu_pending[r] = true;
    const TpP2pGpuBarrier mailbox{ar.p2p_inbox[r], ar.p2p_inbox[r][r], r, ar.tp, seq};
    float* dst = ar.p2p_own[r][ph ^ 1u];
    sycl::event ev;
    if (bf16) {
        const uint16_t* peers[TP_MAX_RANKS]{};
        for (int k = 0; k < ar.tp; ++k) peers[k] = ar.p2p_bf16_phase(r, k, ph);
        const size_t groups = std::clamp((count + 1023u) / 1024u, size_t{1}, size_t{16});
        q.parallel_for(sycl::nd_range<1>(groups * TP_P2P_REDUCE_WG, TP_P2P_REDUCE_WG),
                       TpP2pPackBf16InlineBarrier{{mailbox}, srcs[r], ar.p2p_bf16_phase(r, r, ph), count / 4u});
        ev = launch(peers, dst);
    } else {
        struct ResetHandover {
            const TpP2pGpuBarrier*& ref;
            ~ResetHandover() { ref = nullptr; }
        } reset{handed_over};
        handed_over = &mailbox;
        ev = launch(srcs, dst);
    }
    if (out_reduce) *out_reduce = std::move(ev);
    return dst;
}

// Returns false when disabled or when the fixed HC=4, E=2048/alignment contract is not met.
// No event dependencies are created; safe on discard-events queues.
inline bool can_launch_tp_p2p_hc_combine_and_norm(
    int tp, float* res_hc, const float* inject, const float* next_w_norm, float* next_xn,
    int M, int hc, int E,
    sycl::half* next_xn_fp16 = nullptr,
    sycl::ext::oneapi::bfloat16* next_xn_bf16 = nullptr,
    size_t next_xn_bf16_plane = 0
) noexcept {
    return tp_p2p_hc_fused_enabled() && (tp == 2 || tp == 4) &&
           res_hc && inject && next_w_norm && next_xn &&
           M >= 1 && hc == 4 && E == 2048 &&
           (reinterpret_cast<uintptr_t>(res_hc) & 15u) == 0u &&
           (reinterpret_cast<uintptr_t>(next_w_norm) & 15u) == 0u &&
           (reinterpret_cast<uintptr_t>(next_xn) & 15u) == 0u &&
           (!next_xn_fp16 || (reinterpret_cast<uintptr_t>(next_xn_fp16) & 7u) == 0u) &&
           (!next_xn_bf16 || ((reinterpret_cast<uintptr_t>(next_xn_bf16) & 7u) == 0u &&
                              (next_xn_bf16_plane & 3u) == 0u &&
                              next_xn_bf16_plane >= static_cast<size_t>(M) * 4u * 2048u));
}

inline bool can_launch_tp_p2p_hc_combine(
    int tp, float* res_hc, const float* inject, int M, int hc, int E
) noexcept {
    return tp_p2p_hc_fused_enabled() && (tp == 2 || tp == 4) &&
           res_hc && inject && M >= 1 && hc == 4 && E == 2048 &&
           (reinterpret_cast<uintptr_t>(res_hc) & 15u) == 0u;
}

template <class Wire>
inline bool launch_tp_p2p_hc_combine_and_norm(
    sycl::queue& q, int tp, const Wire* const* srcs,
    float* res_hc, const float* inject, const float* next_w_norm, float* next_xn,
    int M, int hc, int E, float eps,
    sycl::half* next_xn_fp16 = nullptr,
    sycl::ext::oneapi::bfloat16* next_xn_bf16 = nullptr,
    size_t next_xn_bf16_plane = 0,
    sycl::event* out_ev = nullptr,
    const TpP2pGpuBarrier* mailbox = nullptr
) {
    if (!detail::tp_p2p_hc_common_can_launch(tp, srcs, res_hc, inject, M, hc, E) ||
        !can_launch_tp_p2p_hc_combine_and_norm(tp, res_hc, inject, next_w_norm, next_xn, M, hc, E,
                                               next_xn_fp16, next_xn_bf16, next_xn_bf16_plane)) {
        return false;
    }

    constexpr bool P2P_BF16 = std::is_same_v<Wire, uint16_t>;
    const Wire* s2 = tp == 4 ? srcs[2] : nullptr;
    const Wire* s3 = tp == 4 ? srcs[3] : nullptr;
    sycl::event ev;
    if (tp_p2p_hc_per_stream_enabled()) {
        const sycl::nd_range<1> nr(static_cast<size_t>(M) * 4u * TpP2pHcCombineNormStream2048Kernel<2>::WG,
                                   TpP2pHcCombineNormStream2048Kernel<2>::WG);
        ev = q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> ssum(TpP2pHcCombineNormStream2048Kernel<2>::NSG, h);
            if (tp == 2) {
                detail::tp_p2p_hc_parallel_for(h, nr, TpP2pHcCombineNormStream2048Kernel<2, P2P_BF16>{
                    srcs[0], srcs[1], s2, s3, res_hc, inject, next_w_norm, next_xn,
                    next_xn_fp16, next_xn_bf16, next_xn_bf16_plane, eps, ssum}, mailbox);
            } else {
                detail::tp_p2p_hc_parallel_for(h, nr, TpP2pHcCombineNormStream2048Kernel<4, P2P_BF16>{
                    srcs[0], srcs[1], s2, s3, res_hc, inject, next_w_norm, next_xn,
                    next_xn_fp16, next_xn_bf16, next_xn_bf16_plane, eps, ssum}, mailbox);
            }
        });
    } else {
        const sycl::nd_range<1> nr(static_cast<size_t>(M) * TpP2pHcCombineNorm2048Kernel<2>::WG,
                                   TpP2pHcCombineNorm2048Kernel<2>::WG);
        ev = q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> ssum(TpP2pHcCombineNorm2048Kernel<2>::NSG, h);
            if (tp == 2) {
                detail::tp_p2p_hc_parallel_for(h, nr, TpP2pHcCombineNorm2048Kernel<2, P2P_BF16>{
                    srcs[0], srcs[1], s2, s3, res_hc, inject, next_w_norm, next_xn,
                    next_xn_fp16, next_xn_bf16, next_xn_bf16_plane, eps, ssum}, mailbox);
            } else {
                detail::tp_p2p_hc_parallel_for(h, nr, TpP2pHcCombineNorm2048Kernel<4, P2P_BF16>{
                    srcs[0], srcs[1], s2, s3, res_hc, inject, next_w_norm, next_xn,
                    next_xn_fp16, next_xn_bf16, next_xn_bf16_plane, eps, ssum}, mailbox);
            }
        });
    }
    if (out_ev) *out_ev = std::move(ev);
    return true;
}

template <class Wire>
inline bool launch_tp_p2p_hc_combine(
    sycl::queue& q, int tp, const Wire* const* srcs,
    float* res_hc, const float* inject, int M, int hc, int E,
    sycl::event* out_ev = nullptr, const TpP2pGpuBarrier* mailbox = nullptr
) {
    if (!detail::tp_p2p_hc_common_can_launch(tp, srcs, res_hc, inject, M, hc, E)) return false;
    constexpr bool P2P_BF16 = std::is_same_v<Wire, uint16_t>;
    const Wire* s2 = tp == 4 ? srcs[2] : nullptr;
    const Wire* s3 = tp == 4 ? srcs[3] : nullptr;
    const sycl::nd_range<1> nr(static_cast<size_t>(M) * TpP2pHcCombine2048Kernel<2>::WG,
                               TpP2pHcCombine2048Kernel<2>::WG);
    sycl::event ev = q.submit([&](sycl::handler& h) {
        if (tp == 2) {
            detail::tp_p2p_hc_parallel_for(h, nr, TpP2pHcCombine2048Kernel<2, P2P_BF16>{srcs[0], srcs[1], s2, s3, res_hc, inject}, mailbox);
        } else {
            detail::tp_p2p_hc_parallel_for(h, nr, TpP2pHcCombine2048Kernel<4, P2P_BF16>{srcs[0], srcs[1], s2, s3, res_hc, inject}, mailbox);
        }
    });
    if (out_ev) *out_ev = std::move(ev);
    return true;
}

} // namespace b70
