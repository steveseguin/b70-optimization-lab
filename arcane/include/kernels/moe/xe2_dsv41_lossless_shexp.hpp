#pragma once
// Wave-21K Z159. Raw GGUF Q5_K sh_gate + sh_up + clamped SwiGLU.
// Match GemvMRKernel's explicit mac calls with -fp-model=precise -ffp-contract=off.
//
// Wave-21Z: the M > 8 single-launch prefill (try_launch_dsv41_lossless_prefill_dual_shexp_q5k)
// shares the Q5_K prefill kernel of xe2_dsv41_lossless_q5k.hpp. With
// -DB70_DSV41_KQUANT_PF_STANDALONE (fast standalone kernel tests only) xe2_gemv.hpp is
// dropped and the decode kernel takes the same shape and properties from local stand-ins.
#include "dsv41_plan_types.hpp"
#include "ggml_types.hpp"
#include "xe2_dsv41_lossless_q5k.hpp"
#ifndef B70_SHARED_HOST_ONLY
#ifndef B70_DSV41_KQUANT_PF_STANDALONE
#include "xe2_gemv.hpp"
#endif
#endif

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace b70::dsv41_lossless_shexp {
namespace detail {

// Pin the graph shape. Small N (e.g. 257) selects K-parallel GEMV instead.
inline constexpr int ff = 2304, k = 5120, blocks = k / 256;
inline constexpr size_t row_bytes = blocks * 176, weight_bytes = ff * row_bytes;

inline bool valid_io(bool in_order, const void* gate, const void* up, const void* x, const void* out,
                     float limit, int M, int FF, int K) noexcept {
    if (!in_order || M < 1 || M > 8 || FF != ff || K != k ||
        !(limit > 0.0f) || !std::isfinite(limit)) return false;
    const uintptr_t p[] = {uintptr_t(gate), uintptr_t(up), uintptr_t(x), uintptr_t(out)};
    const size_t n[] = {weight_bytes, weight_bytes, size_t(M) * k * sizeof(float), size_t(M) * ff * sizeof(float)};
    for (int i = 0; i < 4; ++i) {
        if (!p[i] || (p[i] & (i < 2 ? 15u : 63u)) || n[i] > UINTPTR_MAX - p[i]) return false;
        for (int j = 0; j < i; ++j)
            if (p[i] < p[j] + n[j] && p[j] < p[i] + n[i]) return false;
    }
    return true;
}

#ifdef B70_SHARED_HOST_ONLY
using U4 = std::array<uint32_t, 4>;
using F4 = std::array<float, 4>;
#else
using U4 = sycl::uint4;
using F4 = sycl::float4;
#endif

template<class T>
inline T load(const void* p) {
#ifdef B70_SHARED_HOST_ONLY
    T value;
    std::memcpy(&value, p, sizeof(T));
    return value;
#else
    return *static_cast<const T*>(p);
#endif
}

struct Quartet {
    float scale, minimum, w0, w1, w2, w3;

    inline float update(float acc, const F4& x, float sum) const {
        const float dot = mac(mac(mac(w0 * x[0], w1, x[1]), w2, x[2]), w3, x[3]);
        return mac(mac(acc, scale, dot), -minimum, sum);
    }
};

// A lane owns four consecutive bytes in each of two 64-element pairs.
// Align its scale/min bytes and high bits once for the whole superblock.
struct LaneBlock {
    float d, dmin;
    uint32_t s0, s1, s2, high, q0, q1;

    static inline LaneBlock read(const uint8_t* p, int lane) {
        const U4 h = load<U4>(p);
        const int group = lane >> 3, shift = 16 * group;
        return {f16_bits_to_f32(uint16_t(h[0])), f16_bits_to_f32(uint16_t(h[0] >> 16)),
                h[1] >> shift, h[2] >> shift, h[3] >> shift,
                load<uint32_t>(p + 16 + 4 * (lane & 7)) >> (2 * group),
                load<uint32_t>(p + 48 + 4 * lane), load<uint32_t>(p + 112 + 4 * lane)};
    }

    template<int J>
    inline Quartet unpack() const {
        constexpr int half = J / 2, side = J % 2, shift = 8 * side;
        const uint32_t a = s0 >> shift, b = s1 >> shift, c = s2 >> shift;
        const uint32_t sc = half ? (c & 15u) | ((a & 0xc0u) >> 2) : a & 63u;
        const uint32_t mn = half ? ((c >> 4) & 15u) | ((b & 0xc0u) >> 2) : b & 63u;
        const uint32_t low = ((half ? q1 : q0) >> (4 * side)) & 0x0f0f0f0fu;
        const uint32_t q = low | (((high >> (4 * half + side)) & 0x01010101u) << 4);
        return {d * float(sc), dmin * float(mn), float(q & 255u), float((q >> 8) & 255u),
                float((q >> 16) & 255u), float(q >> 24)};
    }
};

template<int M>
inline void accumulate_lane(const uint8_t* gate, const uint8_t* up, const float* x, int lane,
                            float (&g)[M], float (&u)[M]) {
    const int offset = (lane >> 3) * 64 + (lane & 7) * 4;
#ifdef __SYCL_DEVICE_ONLY__
#pragma nounroll
#endif
    for (int b = 0; b < blocks; ++b) {
        const auto gb = LaneBlock::read(gate + b * 176, lane);
        const auto ub = LaneBlock::read(up + b * 176, lane);
        // Keep one quartet per projection live. Each X vector and its
        // left-to-right sum serve both projections, including at M=1.
        auto step = [&]<int J>() {
            const auto gw = gb.unpack<J>(), uw = ub.unpack<J>();
            const int base = b * 256 + offset + (J / 2) * 128 + (J % 2) * 32;
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
            for (int m = 0; m < M; ++m) {
                const F4 v = load<F4>(x + m * k + base);
                const float sum = v[0] + v[1] + v[2] + v[3];
                g[m] = gw.update(g[m], v, sum);
                u[m] = uw.update(u[m], v, sum);
            }
        };
        step.template operator()<0>();
        step.template operator()<1>();
        step.template operator()<2>();
        step.template operator()<3>();
    }
}

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
inline constexpr int shexp_sg = dsv41_lossless_q5k::detail::q5k_sg;
template<int M> using RawGemv = dsv41_lossless_q5k::detail::RawGemv<M>;  // GemvMRKernel<GGML_Q5_K, M, 1>

template<int M>
struct Dsv41LosslessDualShexpKernel {
    using Raw = RawGemv<M>;
    static_assert(shexp_sg == 16 && Raw::WG_SG == 8 && Raw::WG_ROWS == 8 && Raw::GRF == 128);
    static_assert(ff % Raw::WG_ROWS == 0);
    const uint8_t* gate;
    const uint8_t* up;
    const float* x;
    float* out;
    float limit;

    auto get(sycl::ext::oneapi::experimental::properties_tag tag) const {
        return Raw{}.get(tag); // grf_size<128>, sub_group_size<16>
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id();
        const size_t row = it.get_group(0) * Raw::WG_ROWS + sg.get_group_linear_id();
        float g[M]{}, u[M]{};
        accumulate_lane(gate + row * row_bytes, up + row * row_bytes, x, lane, g, u);
#pragma unroll
        for (int m = 0; m < M; ++m) {
            // Preserve the null-bias addition, including its effect on -0.
            const float gv = sycl::reduce_over_group(sg, g[m], sycl::plus<float>()) + 0.0f;
            const float uv = sycl::reduce_over_group(sg, u[m], sycl::plus<float>()) + 0.0f;
            if (lane == 0) {
                const float gg = sycl::fmin(gv, limit);
                const float uu = sycl::fmax(-limit, sycl::fmin(uv, limit));
                out[m * ff + row] = (gg / (1.0f + sycl::exp(-gg))) * uu;
            }
        }
    }
};

template<int M, int R, int WG_SG>
struct Dsv41LosslessShexpSlmDecodeKernel {
    static_assert(shexp_sg == 16 && M >= 1 && M <= 8);
    static_assert(R == 1 || R == 2 || R == 4);
    static_assert(WG_SG == 16 || WG_SG == 32);
    static_assert(ff % (WG_SG * R) == 0 && M * 256 * sizeof(float) <= 8192);
    static constexpr int WG = WG_SG * shexp_sg;
    static constexpr int STAGE_F4 = M * 64;
    const uint8_t *gate, *up;
    const float* x;
    float* out;
    float limit;
    sycl::local_accessor<sycl::float4, 1> slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag tag) const { return RawGemv<M>{}.get(tag); }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id();
        const int lid = it.get_local_linear_id();
        const int row0 = (it.get_group(0) * WG_SG + sg.get_group_linear_id()) * R;
        const uint8_t* rows[2][R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            rows[0][r] = gate + size_t(row0 + r) * row_bytes;
            rows[1][r] = up + size_t(row0 + r) * row_bytes;
        }
        float acc[2][R][M]{};
        const int lsel = (lane >> 3) * 16 + (lane & 7);
#pragma nounroll
        for (int b = 0; b < blocks; ++b) {
#pragma unroll
            for (int e = lid; e < STAGE_F4; e += WG) {
                const int m = e >> 6, c = e & 63;
                slm[e] = load<F4>(x + size_t(m) * k + size_t(b * 256 + c * 4));
            }
            it.barrier(sycl::access::fence_space::local_space);
            LaneBlock lb[2][R];
#pragma unroll
            for (int n = 0; n < 2; ++n)
#pragma unroll
                for (int r = 0; r < R; ++r) lb[n][r] = LaneBlock::read(rows[n][r] + b * 176, lane);
            auto step = [&]<int J>() {
                Quartet qw[2][R];
#pragma unroll
                for (int n = 0; n < 2; ++n)
#pragma unroll
                    for (int r = 0; r < R; ++r) qw[n][r] = lb[n][r].template unpack<J>();
                const int sbase = (J / 2) * 32 + (J % 2) * 8 + lsel;
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const F4 v = load<F4>(&slm[m * 64 + sbase]);
                    const float sum = v[0] + v[1] + v[2] + v[3];
#pragma unroll
                    for (int n = 0; n < 2; ++n)
#pragma unroll
                        for (int r = 0; r < R; ++r) acc[n][r][m] = qw[n][r].update(acc[n][r][m], v, sum);
                }
            };
            step.template operator()<0>(); step.template operator()<1>();
            step.template operator()<2>(); step.template operator()<3>();
            if (b + 1 < blocks) it.barrier(sycl::access::fence_space::local_space);
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float gv = 0.0f, uv = 0.0f;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float g = sycl::reduce_over_group(sg, acc[0][r][m], sycl::plus<float>()) + 0.0f;
                const float u = sycl::reduce_over_group(sg, acc[1][r][m], sycl::plus<float>()) + 0.0f;
                gv = lane == r ? g : gv;
                uv = lane == r ? u : uv;
            }
            if (lane < R) {
                const float gg = sycl::fmin(gv, limit);
                const float uu = sycl::fmax(-limit, sycl::fmin(uv, limit));
                out[size_t(m) * ff + row0 + lane] = (gg / (1.0f + sycl::exp(-gg))) * uu;
            }
        }
    }
};

template<int M, int R, int WG_SG>
inline void submit_w22l_shexp(sycl::queue& q, const uint8_t* gate, const uint8_t* up,
                              const float* x, float* out, float limit) {
    using Kernel = Dsv41LosslessShexpSlmDecodeKernel<M, R, WG_SG>;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::float4, 1> slm(size_t(Kernel::STAGE_F4), h);
        h.parallel_for(sycl::nd_range<1>(size_t(ff / R) * shexp_sg, size_t(Kernel::WG)),
                       Kernel{gate, up, x, out, limit, slm});
    }));
}
#endif
} // namespace detail

#ifndef B70_SHARED_HOST_ONLY
// False leaves the queue untouched. Outside the lossless graph's VerifyScope
// launch_gemm can select four-way XMX K-split for M=8 even with fp16 disabled.
[[nodiscard]] inline bool try_launch_dsv41_lossless_dual_shexp(
    sycl::queue& q, const void* w_gate_q5k, const void* w_up_q5k, const float* x, float* act_out,
    float clamp_limit, int M, int FF, int K, const Dsv41Plan& plan = Dsv41Plan{}) {
    if (!detail::valid_io(q.is_in_order(), w_gate_q5k, w_up_q5k, x, act_out, clamp_limit, M, FF, K))
        return false;
#ifdef B70_XE_LPG
    (void)plan;
    return false;
#else
    if (plan.family_rows(M) == 8 && plan.xmx_prefill) return false;
    dsv41_lossless_q5k::detail::with_m_1to8(M, [&](auto rows) {
        using Kernel = detail::Dsv41LosslessDualShexpKernel<decltype(rows)::value>;
        constexpr size_t local = Kernel::Raw::WG_SG * detail::shexp_sg;
        prof_emit(q.parallel_for(sycl::nd_range<1>(detail::ff * detail::shexp_sg, local),
                                 Kernel{static_cast<const uint8_t*>(w_gate_q5k),
                                        static_cast<const uint8_t*>(w_up_q5k), x, act_out, clamp_limit}));
    });
    return true;
#endif
}
#endif

// ---------------------------------------------------------------------------
// Wave-21Z Track A. Single-launch M > 8 prefill of sh_gate + sh_up + clamped SwiGLU.
// Each (row, token) keeps the M = 1 chain above for both projections (see the Q5_K
// prefill notes in xe2_dsv41_lossless_q5k.hpp), then reduce + 0.0f and the same
// fmin / fmax / exp epilogue.
// ---------------------------------------------------------------------------
namespace detail {
namespace q5pf = dsv41_lossless_q5k::pf;
namespace q5d = dsv41_lossless_q5k::detail;
static_assert(q5d::ff == ff && q5d::kqkv == k && q5d::row_bytes(k) == row_bytes);

inline bool valid_pf_io(bool in_order, const void* gate, const void* up, const void* x, const void* out,
                        float limit, int M, int FF, int K) noexcept {
    if (!q5d::pf_m_ok(in_order, M) || FF != ff || K != k || !(limit > 0.0f) || !std::isfinite(limit))
        return false;
    const q5d::PfBuf b[] = {{gate, weight_bytes, 16}, {up, weight_bytes, 16},
                            {x, q5d::pf_rows_bytes(M, k), 64}, {out, q5d::pf_rows_bytes(M, ff), 64}};
    return q5d::pf_valid_bufs(b);
}
} // namespace detail

#ifndef B70_SHARED_HOST_ONLY
// M = 9 .. 512 only; a false return means nothing was submitted.
[[nodiscard]] inline bool try_launch_dsv41_lossless_prefill_dual_shexp_q5k(
    sycl::queue& q, const void* gate, const void* up, const float* x, float* out, float limit,
    int M, int FF, int K, const Dsv41Plan& plan = Dsv41Plan{}) {
    if (!detail::valid_pf_io(q.is_in_order(), gate, up, x, out, limit, M, FF, K) ||
        !detail::q5d::pf_geometry_ok(detail::q5pf::shexp, FF, K, detail::q5d::pf_cfg(detail::q5pf::shexp)))
        return false;
#ifdef B70_XE_LPG
    (void)plan;
    return false;
#else
    detail::q5d::submit_prefill_default<detail::q5pf::shexp>(
        q, {static_cast<const uint8_t*>(gate), static_cast<const uint8_t*>(up), x, out, M, detail::ff, detail::k,
            limit}, plan);
    return true;
#endif
}
#endif
} // namespace b70::dsv41_lossless_shexp
