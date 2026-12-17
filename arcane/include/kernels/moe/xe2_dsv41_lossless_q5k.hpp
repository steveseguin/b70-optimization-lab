#pragma once
// Wave-21L Z160. Exact-order raw GGUF Q5_K dual-QKV and multi-row decode.
// Every output row keeps GemvMRKernel<GGML_Q5_K, M, 1>'s accumulation order.
//
// Wave-21Z: -DB70_DSV41_KQUANT_PF_STANDALONE (fast standalone kernel tests only) drops
// xe2_gemv.hpp; the decode kernels then take the same work-group shape and kernel
// properties from the local stand-ins below. Engine TUs are unchanged.
#include "dispatch_m.hpp"
#include "gguf.hpp"
#ifndef B70_SHARED_HOST_ONLY
#ifdef B70_DSV41_KQUANT_PF_STANDALONE
#include "device.hpp"  // prof_emit
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#else
#include "xe2_gemv.hpp"
#endif
#endif

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace b70::dsv41_lossless_q5k {
namespace detail {

inline constexpr int nq = 1280, nkv = 512, kqkv = 5120;
inline constexpr int nq_b = 32768, kq_b = 1280;
inline constexpr int no_b = 5120, ko_b = 8192;
inline constexpr int nsh = 5120, ksh = 2304;

inline constexpr size_t row_bytes(int K) noexcept { return size_t(K / 256) * 176; }
inline constexpr size_t weight_bytes(int N, int K) noexcept { return size_t(N) * row_bytes(K); }
inline constexpr bool supported_shape(int N, int K) noexcept {
    return (N == nq_b && K == kq_b) || (N == no_b && K == ko_b) || (N == nsh && K == ksh);
}

inline bool disjoint(uintptr_t p, size_t pn, uintptr_t q, size_t qn) noexcept {
    return p + pn <= q || q + qn <= p;
}

inline bool valid_multi_io(bool in_order, const void* w, const void* x, const void* out,
                           int M, int N, int K, int R) noexcept {
    if (!in_order || M < 1 || M > 8 || !supported_shape(N, K) ||
        (R != 2 && R != 4) || (R == 4 && M > 6) || N % (8 * R) != 0) return false;
    const uintptr_t p[] = {uintptr_t(w), uintptr_t(x), uintptr_t(out)};
    const size_t n[] = {weight_bytes(N, K), size_t(M) * K * sizeof(float),
                        size_t(M) * N * sizeof(float)};
    for (int i = 0; i < 3; ++i) {
        if (!p[i] || (p[i] & (i == 0 ? 15u : 63u)) || n[i] > UINTPTR_MAX - p[i]) return false;
        for (int j = 0; j < i; ++j) if (!disjoint(p[i], n[i], p[j], n[j])) return false;
    }
    return true;
}

inline bool valid_dual_io(bool in_order, const void* wq, const void* wkv, const void* x,
                          const void* out_q, const void* out_kv, int M, int N1, int N2,
                          int K, int R) noexcept {
    if (!in_order || M < 1 || M > 8 || N1 != nq || N2 != nkv || K != kqkv ||
        (R != 1 && R != 2) || (N1 + N2) % (8 * R) != 0) return false;
    const uintptr_t p[] = {uintptr_t(wq), uintptr_t(wkv), uintptr_t(x), uintptr_t(out_q), uintptr_t(out_kv)};
    const size_t n[] = {weight_bytes(N1, K), weight_bytes(N2, K), size_t(M) * K * sizeof(float),
                        size_t(M) * N1 * sizeof(float), size_t(M) * N2 * sizeof(float)};
    for (int i = 0; i < 5; ++i) {
        if (!p[i] || (p[i] & (i < 2 ? 15u : 63u)) || n[i] > UINTPTR_MAX - p[i]) return false;
        for (int j = 0; j < i; ++j) if (!disjoint(p[i], n[i], p[j], n[j])) return false;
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

    // read() with only superblock half H's low nibbles loaded (prefill stages).
    template<int H>
    static inline LaneBlock read_half(const uint8_t* p, int lane) {
        const U4 h = load<U4>(p);
        const int group = lane >> 3, shift = 16 * group;
        const uint32_t q = load<uint32_t>(p + (H ? 112 : 48) + 4 * lane);
        return {f16_bits_to_f32(uint16_t(h[0])), f16_bits_to_f32(uint16_t(h[0] >> 16)),
                h[1] >> shift, h[2] >> shift, h[3] >> shift,
                load<uint32_t>(p + 16 + 4 * (lane & 7)) >> (2 * group), H ? 0u : q, H ? q : 0u};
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

// X is loaded once per (row-group, M, quartet), then used by all R rows.
// Loop order across independent rows does not alter any row's FP32 operations.
template<int M, int R>
inline void accumulate_rows(const uint8_t* const (&w)[R], const float* x, int K, int lane,
                            float (&acc)[R][M]) {
    const int blocks = K / 256;
    const int offset = (lane >> 3) * 64 + (lane & 7) * 4;
#ifdef __SYCL_DEVICE_ONLY__
#pragma nounroll
#endif
    for (int b = 0; b < blocks; ++b) {
        LaneBlock lane_block[R];
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
        for (int r = 0; r < R; ++r) lane_block[r] = LaneBlock::read(w[r] + b * 176, lane);
        auto step = [&]<int J>() {
            Quartet qw[R];
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
            for (int r = 0; r < R; ++r) qw[r] = lane_block[r].template unpack<J>();
            const int base = b * 256 + offset + (J / 2) * 128 + (J % 2) * 32;
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
            for (int m = 0; m < M; ++m) {
                const F4 v = load<F4>(x + size_t(m) * K + base);
                const float sum = v[0] + v[1] + v[2] + v[3];
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
                for (int r = 0; r < R; ++r) acc[r][m] = qw[r].update(acc[r][m], v, sum);
            }
        };
        step.template operator()<0>();
        step.template operator()<1>();
        step.template operator()<2>();
        step.template operator()<3>();
    }
}

struct W22lDecCfg { int wg_sg; int r; };
inline bool w22l_env_enabled() noexcept {
    static const bool on = [] {
        const char* s = std::getenv("B70_DSV41_LOSSLESS_Q5K_W22L");
        return !(s && s[0] == '0' && s[1] == '\0');
    }();
    return on;
}
// Filled only by cells passing both fresh Card-5 cold-DRAM ABBA processes.
inline constexpr W22lDecCfg q5k_w22l_multi_cfg(int N, int K, int M, bool enabled = true) noexcept {
    if (enabled && M == 8 && ((N == no_b && K == ko_b) || (N == nsh && K == ksh)))
        return {32, 2};  // wo_b 1.3642x/1.3597x; sh_down 1.0845x/1.0704x on Card 5.
    return {0, 0};
}
inline constexpr W22lDecCfg q5k_w22l_dual_cfg(int M, bool enabled = true) noexcept {
    (void)M; (void)enabled;
    return {0, 0};
}
inline constexpr W22lDecCfg q5k_w22l_shexp_cfg(int M, bool enabled = true) noexcept {
    (void)M; (void)enabled;
    return {0, 0};
}

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
inline auto kernel_properties(sycl::ext::oneapi::experimental::properties_tag) {
    namespace oneapi = sycl::ext::oneapi::experimental;
    return oneapi::properties{sycl::ext::intel::experimental::grf_size<128>, oneapi::sub_group_size<16>};
}

#ifdef B70_DSV41_KQUANT_PF_STANDALONE
inline constexpr int q5k_sg = 16;
// GemvMRKernel<GGML_Q5_K, M, 1>'s work-group shape and properties (grf 128, sub-group 16).
template<int M>
struct RawShape {
    static constexpr int WG_SG = 8, WG_ROWS = 8, GRF = 128;
    auto get(sycl::ext::oneapi::experimental::properties_tag tag) const { return kernel_properties(tag); }
};
template<int M> using RawGemv = RawShape<M>;
template<class F>
inline void with_m_1to8(int rows, F&& f) {
    switch (rows) {
        case 1: f(std::integral_constant<int, 1>{}); break;
        case 2: f(std::integral_constant<int, 2>{}); break;
        case 3: f(std::integral_constant<int, 3>{}); break;
        case 4: f(std::integral_constant<int, 4>{}); break;
        case 5: f(std::integral_constant<int, 5>{}); break;
        case 6: f(std::integral_constant<int, 6>{}); break;
        case 7: f(std::integral_constant<int, 7>{}); break;
        default: f(std::integral_constant<int, 8>{}); break;
    }
}
#else
inline constexpr int q5k_sg = B70_SG;
template<int M> using RawGemv = GemvMRKernel<GGML_Q5_K, M, 1>;
template<class F>
inline void with_m_1to8(int rows, F&& f) { with_rows_1to8(rows, static_cast<F&&>(f)); }
#endif

template<int M, int R>
struct Dsv41LosslessQ5KMultiRowKernel {
    using Raw = RawGemv<M>;
    static_assert(q5k_sg == 16 && Raw::WG_SG == 8 && Raw::GRF == 128);
    static_assert(R == 2 || R == 4);
    const uint8_t* w;
    const float* x;
    float* out;
    int N, K;

    auto get(sycl::ext::oneapi::experimental::properties_tag tag) const { return Raw{}.get(tag); }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id();
        const int row0 = (it.get_group(0) * Raw::WG_SG + sg.get_group_linear_id()) * R;
        const int active = sycl::min(R, N - row0);
        const size_t rb = row_bytes(K);
        const uint8_t* rows[R];
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
        for (int r = 0; r < R; ++r) rows[r] = w + size_t(row0 + (r < active ? r : 0)) * rb;
        float acc[R][M]{};
        accumulate_rows(rows, x, K, lane, acc);
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
        for (int r = 0; r < R; ++r) {
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
            for (int m = 0; m < M; ++m) {
                const float total = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>()) + 0.0f;
                if (lane == 0 && r < active) out[size_t(m) * N + row0 + r] = total;
            }
        }
    }
};

template<int M, int R = 1>
struct Dsv41LosslessDualQkvKernel {
    using Raw = RawGemv<M>;
    static_assert(q5k_sg == 16 && Raw::WG_SG == 8 && Raw::GRF == 128);
    static_assert(R == 1 || R == 2);
    const uint8_t* wq;
    const uint8_t* wkv;
    const float* x;
    float* out_q;
    float* out_kv;

    auto get(sycl::ext::oneapi::experimental::properties_tag tag) const { return Raw{}.get(tag); }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id();
        const int row0 = (it.get_group(0) * Raw::WG_SG + sg.get_group_linear_id()) * R;
        constexpr size_t rb = row_bytes(kqkv);
        const uint8_t* rows[R];
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            rows[r] = row < nq ? wq + size_t(row) * rb : wkv + size_t(row - nq) * rb;
        }
        float acc[R][M]{};
        accumulate_rows(rows, x, kqkv, lane, acc);
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
            for (int m = 0; m < M; ++m) {
                const float total = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>()) + 0.0f;
                if (lane == 0) {
                    if (row < nq) out_q[size_t(m) * nq + row] = total;
                    else out_kv[size_t(m) * nkv + row - nq] = total;
                }
            }
        }
    }
};
struct W22lSlmArgs {
    const uint8_t *w0, *w1;
    const float* x;
    float *y0, *y1;
    int N, K, y_pitch;
    float limit;
};

// FAM: 0 = multi-row, 1 = dual_qkv. One 256-float/token superblock is staged
// cooperatively; Quartet::update and the subgroup reduction are untouched.
template<int FAM, int M, int R, int WG_SG>
struct Dsv41LosslessQ5kSlmDecodeKernel {
    static_assert(q5k_sg == 16 && M >= 1 && M <= 8);
    static_assert(R == 1 || R == 2 || R == 4);
    static_assert(WG_SG == 16 || WG_SG == 32);
    static_assert(FAM == 0 || FAM == 1);
    static_assert(FAM != 1 || (nq % (WG_SG * R) == 0 && nkv % (WG_SG * R) == 0));
    static_assert(M * 256 * sizeof(float) <= 8192);
    static constexpr int WG = WG_SG * q5k_sg;
    static constexpr int STAGE_F4 = M * 64;

    W22lSlmArgs a;
    sycl::local_accessor<sycl::float4, 1> slm;
    auto get(sycl::ext::oneapi::experimental::properties_tag tag) const { return kernel_properties(tag); }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id();
        const int lid = it.get_local_linear_id();
        const int row0 = (it.get_group(0) * WG_SG + sg.get_group_linear_id()) * R;
        const size_t rb = row_bytes(a.K);
        const uint8_t* rows[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            if constexpr (FAM == 1)
                rows[r] = row < nq ? a.w0 + size_t(row) * rb : a.w1 + size_t(row - nq) * rb;
            else rows[r] = a.w0 + size_t(row) * rb;
        }
        float acc[R][M]{};
        const int lsel = (lane >> 3) * 16 + (lane & 7);
        const int blocks = a.K / 256;
#pragma nounroll
        for (int b = 0; b < blocks; ++b) {
#pragma unroll
            for (int e = lid; e < STAGE_F4; e += WG) {
                const int m = e >> 6, c = e & 63;
                slm[e] = load<F4>(a.x + size_t(m) * a.K + size_t(b * 256 + c * 4));
            }
            it.barrier(sycl::access::fence_space::local_space);
            LaneBlock lb[R];
#pragma unroll
            for (int r = 0; r < R; ++r) lb[r] = LaneBlock::read(rows[r] + b * 176, lane);
            auto step = [&]<int J>() {
                Quartet qw[R];
#pragma unroll
                for (int r = 0; r < R; ++r) qw[r] = lb[r].template unpack<J>();
                const int sbase = (J / 2) * 32 + (J % 2) * 8 + lsel;
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const sycl::float4 v = slm[m * 64 + sbase];
                    const float sum = v[0] + v[1] + v[2] + v[3];
#pragma unroll
                    for (int r = 0; r < R; ++r) acc[r][m] = qw[r].update(acc[r][m], v, sum);
                }
            };
            step.template operator()<0>(); step.template operator()<1>();
            step.template operator()<2>(); step.template operator()<3>();
            if (b + 1 < blocks) it.barrier(sycl::access::fence_space::local_space);
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
            float mine = 0.0f;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float total = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>()) + 0.0f;
                mine = lane == r ? total : mine;
            }
            if (lane < R) {
                const int row = row0 + lane;
                if constexpr (FAM == 1) {
                    if (row < nq) a.y0[size_t(m) * nq + row] = mine;
                    else a.y1[size_t(m) * nkv + row - nq] = mine;
                } else a.y0[size_t(m) * size_t(a.y_pitch) + row] = mine;
            }
        }
    }
};

template<int FAM, int M, int R, int WG_SG>
inline void submit_w22l_slm(sycl::queue& q, const W22lSlmArgs& a) {
    using Kernel = Dsv41LosslessQ5kSlmDecodeKernel<FAM, M, R, WG_SG>;
    const int rows = FAM == 1 ? nq + nkv : a.N;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::float4, 1> slm(size_t(Kernel::STAGE_F4), h);
        h.parallel_for(sycl::nd_range<1>(size_t(rows / R) * q5k_sg, size_t(Kernel::WG)), Kernel{a, slm});
    }));
}
#endif
} // namespace detail

#ifndef B70_SHARED_HOST_ONLY
[[nodiscard]] inline bool try_launch_dsv41_lossless_q5k_multi_row(
    sycl::queue& q, const void* w, const float* x, float* out, int M, int N, int K, int R = 0) {
    // Measured Card-5 defaults: R=2 everywhere except sh_down M=1 (R=4).
    if (R == 0) {
        const auto c = detail::q5k_w22l_multi_cfg(N, K, M, detail::w22l_env_enabled());
        if (c.r != 0 && N % (c.wg_sg * c.r) == 0 &&
            detail::valid_multi_io(q.is_in_order(), w, x, out, M, N, K, c.r)) {
#ifdef B70_XE_LPG
            return false;
#else
            if (M == 8 && ((N == detail::no_b && K == detail::ko_b) ||
                           (N == detail::nsh && K == detail::ksh))) {
                detail::submit_w22l_slm<0, 8, 2, 32>(
                    q, {static_cast<const uint8_t*>(w), nullptr, x, out, nullptr, N, K, N, 0.0f});
                return true;
            }
#endif
        }
        R = (M == 1 && N == detail::nsh && K == detail::ksh) ? 4 : 2;
    }
    if (!detail::valid_multi_io(q.is_in_order(), w, x, out, M, N, K, R)) return false;
#ifdef B70_XE_LPG
    return false;
#else
    detail::with_m_1to8(M, [&](auto rows) {
        constexpr int m = decltype(rows)::value;
        auto launch = [&]<int r>() {
            using Kernel = detail::Dsv41LosslessQ5KMultiRowKernel<m, r>;
            prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(N / r) * detail::q5k_sg,
                                                       Kernel::Raw::WG_SG * detail::q5k_sg),
                Kernel{static_cast<const uint8_t*>(w), x, out, N, K}));
        };
        if constexpr (m <= 6) {
            if (R == 4) launch.template operator()<4>();
            else launch.template operator()<2>();
        } else {
            launch.template operator()<2>();
        }
    });
    return true;
#endif
}

[[nodiscard]] inline bool try_launch_dsv41_lossless_dual_qkv(
    sycl::queue& q, const void* wq, const void* wkv, const float* x, float* out_q, float* out_kv,
    int M, int N1 = detail::nq, int N2 = detail::nkv, int K = detail::kqkv, int R = 1) {
    if (!detail::valid_dual_io(q.is_in_order(), wq, wkv, x, out_q, out_kv, M, N1, N2, K, R))
        return false;
#ifdef B70_XE_LPG
    return false;
#else
    detail::with_m_1to8(M, [&](auto rows) {
        constexpr int m = decltype(rows)::value;
        auto launch = [&]<int r>() {
            using Kernel = detail::Dsv41LosslessDualQkvKernel<m, r>;
            constexpr int total = detail::nq + detail::nkv;
            prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(total / r) * detail::q5k_sg,
                                                       Kernel::Raw::WG_SG * detail::q5k_sg),
                Kernel{static_cast<const uint8_t*>(wq), static_cast<const uint8_t*>(wkv), x, out_q, out_kv}));
        };
        if (R == 1) launch.template operator()<1>();
        else launch.template operator()<2>();
    });
    return true;
#endif
}
#endif

// ---------------------------------------------------------------------------
// Wave-21Z Track A. Single-launch M > 8 prefill for the Q5_K families: multi-row
// (sh_down 5120 x 2304, wo_b 5120 x 8192, wq_b 32768 x 1280) and, through
// xe2_dsv41_lossless_shexp.hpp, the dual gate/up shared expert with its clamped SwiGLU.
//
// Every (row, token) output keeps the M = 1 arithmetic above exactly: for every
// superblock b and quartet J = 0 .. 3 (in that order) lane l reads the float4 at
// 256 b + 128 (J / 2) + 64 (l >> 3) + 32 (J % 2) + 4 (l & 7), sums it left to right and
// does acc = Quartet::update(acc, v, sum); then one sub-group reduce + 0.0f. Quartets
// J = 2 h, 2 h + 1 read only superblock half h, so each 128-float half is one
// double-buffered SLM stage of MT token rows (16 KiB at MT = 16). A work-group owns
// wg_sg * R rows x MT tokens; the next stage is loaded into registers before the
// current one is used (one barrier per half). Work-groups are swizzled in bands of
// `band` row blocks so a band's weights are re-read from L3, not DRAM. Tokens >= M
// are zero-staged and never stored.
// ---------------------------------------------------------------------------
namespace pf {
inline constexpr int max_m = 512;  // DeepSeek41Graph kMaxChunk
inline constexpr int kc = 128;     // floats per stage = one Q5_K superblock half
inline constexpr int multi = 0, shexp = 2;
} // namespace pf

namespace detail {
inline constexpr int wg_sg = 8, pf_sg = 16;
inline constexpr int ff = 2304;  // shared-expert width of the shexp family (K = kqkv)

struct PfBuf {
    const void* ptr;
    size_t bytes;
    unsigned align;
};

// Non-null, aligned, no address overflow, and every pair disjoint (read/read too).
template<size_t Count>
inline bool pf_valid_bufs(const PfBuf (&b)[Count]) noexcept {
    for (size_t i = 0; i < Count; ++i) {
        const uintptr_t p = uintptr_t(b[i].ptr);
        if (!p || !b[i].bytes || (p % b[i].align) || b[i].bytes > UINTPTR_MAX - p) return false;
        for (size_t j = 0; j < i; ++j)
            if (!disjoint(p, b[i].bytes, uintptr_t(b[j].ptr), b[j].bytes)) return false;
    }
    return true;
}

inline bool pf_m_ok(bool in_order, int M) noexcept { return in_order && M > 8 && M <= pf::max_m; }
inline size_t pf_rows_bytes(int M, int pitch) noexcept { return size_t(M) * size_t(pitch) * sizeof(float); }

inline bool valid_pf_multi_io(bool in_order, const void* w, const void* x, const void* out,
                              int M, int N, int K) noexcept {
    if (!pf_m_ok(in_order, M) || !supported_shape(N, K)) return false;
    const PfBuf b[] = {{w, weight_bytes(N, K), 16}, {x, pf_rows_bytes(M, K), 64}, {out, pf_rows_bytes(M, N), 64}};
    return pf_valid_bufs(b);
}

// Launch geometry shared by the launchers and the host tests (measured on Card 4,
// test_dsv41_w21z_lossless_kquant_prefill_gpu).
struct PfCfg {
    int mt, r, band;
};
inline constexpr PfCfg pf_cfg(int family) noexcept {
    // MT = 16, R = 2 spills for multi and MT = 16, R = 1 spills for shexp (IGC 2.43.9);
    // MT = 8 keeps both at zero spill under grf_size<128>.
    return family == pf::shexp ? PfCfg{8, 1, 16} : PfCfg{8, 2, 16};
}
inline constexpr bool pf_geometry_ok(int family, int N, int K, PfCfg c, int wgsg = wg_sg) noexcept {
    const int rows = family == pf::shexp ? ff : N;
    return (wgsg == 8 || wgsg == 16) && c.mt > 0 && c.r > 0 && c.band > 0 && K > 0 && K % 256 == 0 &&
           rows % (wgsg * c.r) == 0 &&
           (family != pf::shexp || K == kqkv) && (c.mt * pf::kc / 4) % (wgsg * pf_sg) == 0 &&
           2 * c.mt * pf::kc * sizeof(float) <= 16384;
}
inline bool pf_wg16_env_enabled() noexcept {
    static const bool on = [] {
        const char* s = std::getenv("B70_DSV41_LOSSLESS_KQUANT_WG16");
        return !(s && s[0] == '0' && s[1] == '\0');
    }();
    return on;
}
// Wave-22I: selective WG_SG=16 only on verified >=1.05x Q5_K cell (shexp M=128); multi/wo_b/sh_down stay WG_SG=8.
inline constexpr bool pf_use_wg16(int family, int N, int K, int M, int mt, int r) noexcept {
    (void)N;
    return mt == 8 && M == 128 && family == pf::shexp && K == kqkv && r == 1;
}
static_assert(pf_geometry_ok(pf::multi, nsh, ksh, pf_cfg(pf::multi)));
static_assert(pf_geometry_ok(pf::multi, no_b, ko_b, pf_cfg(pf::multi)));
static_assert(pf_geometry_ok(pf::multi, nq_b, kq_b, pf_cfg(pf::multi)));
static_assert(pf_geometry_ok(pf::shexp, ff, kqkv, pf_cfg(pf::shexp)));
static_assert(pf_geometry_ok(pf::multi, nq_b, kq_b, pf_cfg(pf::multi), 16));
static_assert(pf_geometry_ok(pf::shexp, ff, kqkv, pf_cfg(pf::shexp), 16));

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
struct PfArgs {
    const uint8_t* w0;  // multi W or gate
    const uint8_t* w1;  // up (else null)
    const float* x;
    float* y;           // out or sh_a
    int M, N, K;
    float limit;
};

template<int FAM, int MT, int R, int WG_SG = wg_sg>
struct Dsv41LosslessQ5kPrefillKernel {
    static constexpr int NA = FAM == pf::shexp ? 2 : 1;  // accumulators per (row, token)
    static constexpr int KC = pf::kc;
    static constexpr int WG = WG_SG * pf_sg;
    static constexpr int WG_ROWS = WG_SG * R;
    static constexpr int ROW_F4 = KC / 4;  // float4 per token row of a stage
    static constexpr int STAGE_F4 = MT * ROW_F4;
    static constexpr int PER = STAGE_F4 / WG;
    static_assert(pf_sg == 16 && (WG_SG == 8 || WG_SG == 16) && R >= 1 && R <= 4 && MT >= 1 &&
                  PER >= 1 && PER * WG == STAGE_F4 && 2 * STAGE_F4 * sizeof(sycl::float4) <= 16384);

    PfArgs a;
    uint32_t mtiles, band, rbs;
    sycl::local_accessor<sycl::float4, 1> slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag tag) const { return kernel_properties(tag); }

    void load_stage(int lid, int m0, int k0, sycl::float4 (&v)[PER]) const {
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            const int e = lid + i * WG;
            if (e >= STAGE_F4) break;
            const int t = e / ROW_F4, c4 = e % ROW_F4;
            v[i] = m0 + t < a.M
                ? *reinterpret_cast<const sycl::float4*>(a.x + size_t(m0 + t) * size_t(a.K) + size_t(k0 + c4 * 4))
                : sycl::float4(0.0f);
        }
    }

    void store_stage(int lid, int buf, const sycl::float4 (&v)[PER]) const {
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            const int e = lid + i * WG;
            if (e >= STAGE_F4) break;
            slm[buf * STAGE_F4 + e] = v[i];
        }
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id();
        const int lid = it.get_local_linear_id();
        const uint32_t g = it.get_group(0), span = band * mtiles, grp = g / span;
        const uint32_t first = grp * band, width = sycl::min(band, rbs - first), within = g - grp * span;
        const int m0 = int(within / width) * MT;
        const int row0 = int(first + within % width) * WG_ROWS + int(sg.get_group_linear_id()) * R;
        const size_t rb = row_bytes(a.K);
        const uint8_t* rows[NA][R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            rows[0][r] = a.w0 + size_t(row0 + r) * rb;
            if constexpr (NA == 2) rows[NA - 1][r] = a.w1 + size_t(row0 + r) * rb;
        }
        float acc[NA][R][MT];
#pragma unroll
        for (int n = 0; n < NA; ++n)
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int m = 0; m < MT; ++m) acc[n][r][m] = 0.0f;

        // Stage float4 index of quartet side 0 (side 1 is + 8).
        const int lsel = (lane >> 3) * 16 + (lane & 7);
        const int blocks = a.K / 256;
        sycl::float4 pre[PER];
        load_stage(lid, m0, 0, pre);
        store_stage(lid, 0, pre);
        it.barrier(sycl::access::fence_space::local_space);
#pragma nounroll
        for (int b = 0; b < blocks; ++b) {
            const size_t boff = size_t(b) * 176;
            // Stage c = 2 b + H lives in SLM buffer H.
            auto stage = [&]<int H>() {
                const bool more = H == 0 || b + 1 < blocks;
                if (more) load_stage(lid, m0, (2 * b + H + 1) * KC, pre);
                LaneBlock lb[NA][R];
#pragma unroll
                for (int n = 0; n < NA; ++n)
#pragma unroll
                    for (int r = 0; r < R; ++r) lb[n][r] = LaneBlock::template read_half<H>(rows[n][r] + boff, lane);
                auto step = [&]<int J>() {
                    Quartet qw[NA][R];
#pragma unroll
                    for (int n = 0; n < NA; ++n)
#pragma unroll
                        for (int r = 0; r < R; ++r) qw[n][r] = lb[n][r].template unpack<J>();
                    const int sbase = H * STAGE_F4 + lsel + (J % 2) * 8;
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        const sycl::float4 v = slm[sbase + m * ROW_F4];
                        const float sum = v[0] + v[1] + v[2] + v[3];
#pragma unroll
                        for (int n = 0; n < NA; ++n)
#pragma unroll
                            for (int r = 0; r < R; ++r) acc[n][r][m] = qw[n][r].update(acc[n][r][m], v, sum);
                    }
                };
                step.template operator()<2 * H>();
                step.template operator()<2 * H + 1>();
                if (more) store_stage(lid, H ^ 1, pre);
                it.barrier(sycl::access::fence_space::local_space);
            };
            stage.template operator()<0>();
            stage.template operator()<1>();
        }

        // Lane r stores row0 + r: R adjacent floats per token, one store per token.
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            float mine[NA];
#pragma unroll
            for (int n = 0; n < NA; ++n) {
                mine[n] = 0.0f;
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float total = sycl::reduce_over_group(sg, acc[n][r][m], sycl::plus<float>()) + 0.0f;
                    mine[n] = lane == r ? total : mine[n];
                }
            }
            float v = mine[0];
            if constexpr (FAM == pf::shexp) {
                const float gg = sycl::fmin(mine[0], a.limit);
                const float uu = sycl::fmax(-a.limit, sycl::fmin(mine[NA - 1], a.limit));
                v = (gg / (1.0f + sycl::exp(-gg))) * uu;
            }
            const int tok = m0 + m;
            if (lane < R && tok < a.M) a.y[size_t(tok) * size_t(a.N) + row0 + lane] = v;
        }
    }
};

template<int FAM, int MT, int R, int WG_SG = wg_sg>
inline void submit_prefill(sycl::queue& q, const PfArgs& a, int band) {
    using Kernel = Dsv41LosslessQ5kPrefillKernel<FAM, MT, R, WG_SG>;
    const uint32_t rbs = uint32_t(a.N / Kernel::WG_ROWS);
    const uint32_t mtiles = uint32_t((a.M + MT - 1) / MT);
    const uint32_t bnd = uint32_t(band < 1 ? 1 : band) > rbs ? rbs : uint32_t(band < 1 ? 1 : band);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::float4, 1> slm(size_t(2 * Kernel::STAGE_F4), h);
        h.parallel_for(sycl::nd_range<1>(size_t(rbs) * mtiles * Kernel::WG, Kernel::WG),
                       Kernel{a, mtiles, bnd, rbs, slm});
    });
}

template<int FAM>
inline void submit_prefill_default(sycl::queue& q, const PfArgs& a) {
    constexpr PfCfg c = pf_cfg(FAM);
    if (pf_wg16_env_enabled() && pf_use_wg16(FAM, a.N, a.K, a.M, c.mt, c.r) &&
        pf_geometry_ok(FAM, a.N, a.K, c, 16)) {
        submit_prefill<FAM, c.mt, c.r, 16>(q, a, c.band);
        return;
    }
    submit_prefill<FAM, c.mt, c.r, wg_sg>(q, a, c.band);
}
#endif
} // namespace detail

#ifndef B70_SHARED_HOST_ONLY
// M = 9 .. 512 only; a false return means nothing was submitted.
[[nodiscard]] inline bool try_launch_dsv41_lossless_prefill_multirow_q5k(
    sycl::queue& q, const void* w, const float* x, float* out, int M, int N, int K) {
    if (!detail::valid_pf_multi_io(q.is_in_order(), w, x, out, M, N, K) ||
        !detail::pf_geometry_ok(pf::multi, N, K, detail::pf_cfg(pf::multi))) return false;
#ifdef B70_XE_LPG
    return false;
#else
    detail::submit_prefill_default<pf::multi>(q, {static_cast<const uint8_t*>(w), nullptr, x, out, M, N, K, 0.0f});
    return true;
#endif
}
#endif
} // namespace b70::dsv41_lossless_q5k
