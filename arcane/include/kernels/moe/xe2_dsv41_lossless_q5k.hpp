#pragma once
// Wave-21L Z160. Exact-order raw GGUF Q5_K dual-QKV and multi-row decode.
// Every output row keeps GemvMRKernel<GGML_Q5_K, M, 1>'s accumulation order.
#include "dispatch_m.hpp"
#include "gguf.hpp"
#ifndef B70_SHARED_HOST_ONLY
#include "xe2_gemv.hpp"
#endif

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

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

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
template<int M, int R>
struct Dsv41LosslessQ5KMultiRowKernel {
    using Raw = GemvMRKernel<GGML_Q5_K, M, 1>;
    static_assert(B70_SG == 16 && Raw::WG_SG == 8 && Raw::GRF == 128);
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
    using Raw = GemvMRKernel<GGML_Q5_K, M, 1>;
    static_assert(B70_SG == 16 && Raw::WG_SG == 8 && Raw::GRF == 128);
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
#endif
} // namespace detail

#ifndef B70_SHARED_HOST_ONLY
[[nodiscard]] inline bool try_launch_dsv41_lossless_q5k_multi_row(
    sycl::queue& q, const void* w, const float* x, float* out, int M, int N, int K, int R = 0) {
    // Measured Card-5 defaults: R=2 everywhere except sh_down M=1 (R=4).
    if (R == 0) R = (M == 1 && N == detail::nsh && K == detail::ksh) ? 4 : 2;
    if (!detail::valid_multi_io(q.is_in_order(), w, x, out, M, N, K, R)) return false;
#ifdef B70_XE_LPG
    return false;
#else
    with_rows_1to8(M, [&](auto rows) {
        constexpr int m = decltype(rows)::value;
        auto launch = [&]<int r>() {
            using Kernel = detail::Dsv41LosslessQ5KMultiRowKernel<m, r>;
            prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(N / r) * B70_SG,
                                                       Kernel::Raw::WG_SG * B70_SG),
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
    with_rows_1to8(M, [&](auto rows) {
        constexpr int m = decltype(rows)::value;
        auto launch = [&]<int r>() {
            using Kernel = detail::Dsv41LosslessDualQkvKernel<m, r>;
            constexpr int total = detail::nq + detail::nkv;
            prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(total / r) * B70_SG,
                                                       Kernel::Raw::WG_SG * B70_SG),
                Kernel{static_cast<const uint8_t*>(wq), static_cast<const uint8_t*>(wkv), x, out_q, out_kv}));
        };
        if (R == 1) launch.template operator()<1>();
        else launch.template operator()<2>();
    });
    return true;
#endif
}
#endif
} // namespace b70::dsv41_lossless_q5k
