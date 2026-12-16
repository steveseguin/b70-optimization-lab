#pragma once
// Wave-21T. Exact-order raw GGUF Q8_0 fused decode for DeepSeek V4.1.
// Every row retains GemvMRKernel<GGML_Q8_0>'s block/lane FP32 operation order.
#include "dispatch_m.hpp"
#include "gguf.hpp"
#ifndef B70_SHARED_HOST_ONLY
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace b70::dsv41_lossless_q8_0 {
inline constexpr int q8_sg = 16;
namespace detail {

template<class F>
inline void with_rows(int M, F&& f) {
    switch (M) {
        case 1: f(std::integral_constant<int, 1>{}); break;
        case 2: f(std::integral_constant<int, 2>{}); break;
        case 3: f(std::integral_constant<int, 3>{}); break;
        case 4: f(std::integral_constant<int, 4>{}); break;
        case 5: f(std::integral_constant<int, 5>{}); break;
        case 6: f(std::integral_constant<int, 6>{}); break;
        case 7: f(std::integral_constant<int, 7>{}); break;
        case 8: f(std::integral_constant<int, 8>{}); break;
    }
}

inline constexpr int nq = 1280, nkv = 512, kqkv = 5120;
inline constexpr int nq_b = 32768, kq_b = 1280;
inline constexpr int no_b = 5120, ko_b = 8192;
inline constexpr int nsh = 5120, ksh = 2304;
inline constexpr int ff = 2304;
inline constexpr int groups = 8, woa_n = 1024, woa_k = 4096;
inline constexpr int woa_x_pitch = groups * woa_k, woa_y_pitch = groups * woa_n;
inline constexpr int wg_sg = 8;

inline constexpr size_t row_bytes(int K) noexcept { return size_t(K / 32) * 34; }
inline constexpr size_t weight_bytes(int N, int K) noexcept { return size_t(N) * row_bytes(K); }
inline constexpr bool supported_shape(int N, int K) noexcept {
    return (N == nq_b && K == kq_b) || (N == no_b && K == ko_b) || (N == nsh && K == ksh);
}
inline bool disjoint(uintptr_t p, size_t pn, uintptr_t q, size_t qn) noexcept {
    return p + pn <= q || q + qn <= p;
}

inline constexpr int q8_mr_cfg(int N, int K, int M) noexcept {
    if (M < 1 || M > 8 || !supported_shape(N, K)) return 0;
    return N == nq_b && M <= 4 ? 4 : 2;
}
inline constexpr int q8_dual_cfg(int M) noexcept { return M >= 1 && M <= 8 ? 1 : 0; }

inline bool valid_multi_io(bool in_order, const void* w, const void* x, const void* out,
                           int M, int N, int K, int R) noexcept {
    if (!in_order || M < 1 || M > 8 || !supported_shape(N, K) ||
        (R != 1 && R != 2 && R != 4) || N % (wg_sg * R) != 0) return false;
    const uintptr_t p[] = {uintptr_t(w), uintptr_t(x), uintptr_t(out)};
    const size_t n[] = {weight_bytes(N, K), size_t(M) * K * sizeof(float),
                        size_t(M) * N * sizeof(float)};
    for (int i = 0; i < 3; ++i) {
        if (!p[i] || (p[i] & (i == 0 ? 1u : 63u)) || n[i] > UINTPTR_MAX - p[i]) return false;
        for (int j = 0; j < i; ++j) if (!disjoint(p[i], n[i], p[j], n[j])) return false;
    }
    return true;
}

inline bool valid_dual_io(bool in_order, const void* wq, const void* wkv, const void* x,
                          const void* out_q, const void* out_kv, int M, int R) noexcept {
    if (!in_order || M < 1 || M > 8 || (R != 1 && R != 2) ||
        (nq + nkv) % (wg_sg * R) != 0) return false;
    const uintptr_t p[] = {uintptr_t(wq), uintptr_t(wkv), uintptr_t(x),
                           uintptr_t(out_q), uintptr_t(out_kv)};
    const size_t n[] = {weight_bytes(nq, kqkv), weight_bytes(nkv, kqkv),
                        size_t(M) * kqkv * sizeof(float), size_t(M) * nq * sizeof(float),
                        size_t(M) * nkv * sizeof(float)};
    for (int i = 0; i < 5; ++i) {
        if (!p[i] || (p[i] & (i < 2 ? 1u : 63u)) || n[i] > UINTPTR_MAX - p[i]) return false;
        for (int j = 0; j < i; ++j) if (!disjoint(p[i], n[i], p[j], n[j])) return false;
    }
    return true;
}

inline bool valid_shexp_io(bool in_order, const void* gate, const void* up, const void* x,
                           const void* out, float limit, int M, int FF, int K) noexcept {
    if (!in_order || M < 1 || M > 8 || FF != ff || K != kqkv ||
        !(limit > 0.0f) || !std::isfinite(limit)) return false;
    const uintptr_t p[] = {uintptr_t(gate), uintptr_t(up), uintptr_t(x), uintptr_t(out)};
    const size_t n[] = {weight_bytes(ff, kqkv), weight_bytes(ff, kqkv),
                        size_t(M) * kqkv * sizeof(float), size_t(M) * ff * sizeof(float)};
    for (int i = 0; i < 4; ++i) {
        if (!p[i] || (p[i] & (i < 2 ? 1u : 63u)) || n[i] > UINTPTR_MAX - p[i]) return false;
        for (int j = 0; j < i; ++j) if (!disjoint(p[i], n[i], p[j], n[j])) return false;
    }
    return true;
}

inline bool valid_woa_io(bool in_order, const void* weights, const void* attn,
                         const void* cat, int M) noexcept {
    if (!in_order || M < 1 || M > 8) return false;
    const uintptr_t w = uintptr_t(weights), x = uintptr_t(attn), y = uintptr_t(cat);
    constexpr size_t wb = size_t(woa_y_pitch) * row_bytes(woa_k);
    const size_t xb = size_t(M) * woa_x_pitch * sizeof(float);
    const size_t yb = size_t(M) * woa_y_pitch * sizeof(float);
    if (!w || !x || !y || (w & 1u) || ((x | y) & 63u) ||
        wb > UINTPTR_MAX - w || xb > UINTPTR_MAX - x || yb > UINTPTR_MAX - y) return false;
    return disjoint(y, yb, x, xb) && disjoint(y, yb, w, wb);
}

inline uint16_t rd_u16(const uint8_t* p) {
#ifdef B70_SHARED_HOST_ONLY
    uint16_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
#else
    return *reinterpret_cast<const uint16_t*>(p);
#endif
}

#ifdef B70_SHARED_HOST_ONLY
using F2 = std::array<float, 2>;
#else
using F2 = sycl::float2;
#endif

template<class T>
inline T load(const void* p) {
#ifdef B70_SHARED_HOST_ONLY
    T v;
    std::memcpy(&v, p, sizeof(v));
    return v;
#else
    return *static_cast<const T*>(p);
#endif
}

template<int M, int R>
inline void accumulate_rows(const uint8_t* const (&w)[R], const float* x, int K, int lane,
                            float (&acc)[R][M], int x_stride = 0) {
    const int stride = x_stride ? x_stride : K;
    for (int b = 0; b < K / 32; ++b) {
        const int k0 = b * 32 + lane * 2;
        const size_t boff = size_t(b) * 34;
        F2 xv[M];
#ifdef __SYCL_DEVICE_ONLY
#pragma unroll
#endif
        for (int m = 0; m < M; ++m) xv[m] = load<F2>(x + size_t(m) * stride + k0);
#ifdef __SYCL_DEVICE_ONLY
#pragma unroll
#endif
        for (int r = 0; r < R; ++r) {
            const uint8_t* blk = w[r] + boff;
            const float d = f16_bits_to_f32(rd_u16(blk));
            const uint16_t qpair = rd_u16(blk + 2 + lane * 2);
            const float w0 = static_cast<float>(static_cast<int8_t>(qpair & 0xffu));
            const float w1 = static_cast<float>(static_cast<int8_t>(qpair >> 8));
#ifdef __SYCL_DEVICE_ONLY
#pragma unroll
#endif
            for (int m = 0; m < M; ++m)
                acc[r][m] = mac(acc[r][m], d, w0 * xv[m][0] + w1 * xv[m][1]);
        }
    }
}

template<int M>
inline void accumulate_pair(const uint8_t* gate, const uint8_t* up, const float* x, int K, int lane,
                            float (&g)[M], float (&u)[M]) {
    for (int b = 0; b < K / 32; ++b) {
        const int k0 = b * 32 + lane * 2;
        const size_t boff = size_t(b) * 34;
        const uint8_t* gb = gate + boff;
        const uint8_t* ub = up + boff;
        const float gd = f16_bits_to_f32(rd_u16(gb));
        const float ud = f16_bits_to_f32(rd_u16(ub));
        const uint16_t gq = rd_u16(gb + 2 + lane * 2);
        const uint16_t uq = rd_u16(ub + 2 + lane * 2);
        const float gw0 = static_cast<float>(static_cast<int8_t>(gq & 0xffu));
        const float gw1 = static_cast<float>(static_cast<int8_t>(gq >> 8));
        const float uw0 = static_cast<float>(static_cast<int8_t>(uq & 0xffu));
        const float uw1 = static_cast<float>(static_cast<int8_t>(uq >> 8));
#ifdef __SYCL_DEVICE_ONLY
#pragma unroll
#endif
        for (int m = 0; m < M; ++m) {
            const F2 xv = load<F2>(x + size_t(m) * K + k0);
            g[m] = mac(g[m], gd, gw0 * xv[0] + gw1 * xv[1]);
            u[m] = mac(u[m], ud, uw0 * xv[0] + uw1 * xv[1]);
        }
    }
}

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
inline auto kernel_properties(sycl::ext::oneapi::experimental::properties_tag) {
    namespace oneapi = sycl::ext::oneapi::experimental;
    return oneapi::properties{sycl::ext::intel::experimental::grf_size<128>, oneapi::sub_group_size<16>};
}

template<int M, int R>
struct Dsv41LosslessQ8MultiRowKernel {
    static_assert(q8_sg == 16 && (R == 1 || R == 2 || R == 4));
    const uint8_t* w;
    const float* x;
    float* out;
    int N, K;

    auto get(sycl::ext::oneapi::experimental::properties_tag tag) const { return kernel_properties(tag); }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id();
        const int row0 = (it.get_group(0) * wg_sg + sg.get_group_linear_id()) * R;
        const size_t rb = row_bytes(K);
        const uint8_t* rows[R];
#ifdef __SYCL_DEVICE_ONLY
#pragma unroll
#endif
        for (int r = 0; r < R; ++r) rows[r] = w + size_t(row0 + r) * rb;
        float acc[R][M]{};
        accumulate_rows(rows, x, K, lane, acc);
#ifdef __SYCL_DEVICE_ONLY
#pragma unroll
#endif
        for (int r = 0; r < R; ++r) {
#ifdef __SYCL_DEVICE_ONLY
#pragma unroll
#endif
            for (int m = 0; m < M; ++m) {
                const float total = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>()) + 0.0f;
                if (lane == 0) out[size_t(m) * N + row0 + r] = total;
            }
        }
    }
};

template<int M, int R>
struct Dsv41LosslessQ8DualQkvKernel {
    static_assert(q8_sg == 16 && (R == 1 || R == 2));
    const uint8_t *wq, *wkv;
    const float* x;
    float *out_q, *out_kv;

    auto get(sycl::ext::oneapi::experimental::properties_tag tag) const { return kernel_properties(tag); }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id();
        const int row0 = (it.get_group(0) * wg_sg + sg.get_group_linear_id()) * R;
        constexpr size_t rb = row_bytes(kqkv);
        const uint8_t* rows[R];
#ifdef __SYCL_DEVICE_ONLY
#pragma unroll
#endif
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            rows[r] = row < nq ? wq + size_t(row) * rb : wkv + size_t(row - nq) * rb;
        }
        float acc[R][M]{};
        accumulate_rows(rows, x, kqkv, lane, acc);
#ifdef __SYCL_DEVICE_ONLY
#pragma unroll
#endif
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
#ifdef __SYCL_DEVICE_ONLY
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

template<int M>
struct Dsv41LosslessQ8DualShexpKernel {
    static_assert(q8_sg == 16 && ff % wg_sg == 0);
    const uint8_t *gate, *up;
    const float* x;
    float* out;
    float limit;

    auto get(sycl::ext::oneapi::experimental::properties_tag tag) const { return kernel_properties(tag); }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id();
        const int row = it.get_group(0) * wg_sg + sg.get_group_linear_id();
        constexpr size_t rb = row_bytes(kqkv);
        float g[M]{}, u[M]{};
        accumulate_pair(gate + size_t(row) * rb, up + size_t(row) * rb, x, kqkv, lane, g, u);
#ifdef __SYCL_DEVICE_ONLY
#pragma unroll
#endif
        for (int m = 0; m < M; ++m) {
            const float gv = sycl::reduce_over_group(sg, g[m], sycl::plus<float>()) + 0.0f;
            const float uv = sycl::reduce_over_group(sg, u[m], sycl::plus<float>()) + 0.0f;
            if (lane == 0) {
                const float gg = sycl::fmin(gv, limit);
                const float uu = sycl::fmax(-limit, sycl::fmin(uv, limit));
                out[size_t(m) * ff + row] = (gg / (1.0f + sycl::exp(-gg))) * uu;
            }
        }
    }
};

template<int M>
struct Dsv41LosslessQ8WoA1LaunchKernel {
    static_assert(q8_sg == 16);
    static constexpr int R = 2;
    const uint8_t* weights;
    const float* attn;
    float* cat;

    auto get(sycl::ext::oneapi::experimental::properties_tag tag) const { return kernel_properties(tag); }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id();
        const int row0 = (it.get_group(0) * wg_sg + sg.get_group_linear_id()) * R;
        const int group = row0 / woa_n;
        const uint8_t* rows[R];
#ifdef __SYCL_DEVICE_ONLY
#pragma unroll
#endif
        for (int r = 0; r < R; ++r) rows[r] = weights + size_t(row0 + r) * row_bytes(woa_k);
        float acc[R][M]{};
        accumulate_rows(rows, attn + size_t(group) * woa_k, woa_k, lane, acc, woa_x_pitch);
#ifdef __SYCL_DEVICE_ONLY
#pragma unroll
#endif
        for (int r = 0; r < R; ++r) {
#ifdef __SYCL_DEVICE_ONLY
#pragma unroll
#endif
            for (int m = 0; m < M; ++m) {
                const float total = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>()) + 0.0f;
                if (lane == 0) cat[size_t(m) * woa_y_pitch + row0 + r] = total;
            }
        }
    }
};
#endif
} // namespace detail

#ifndef B70_SHARED_HOST_ONLY
[[nodiscard]] inline bool try_launch_dsv41_lossless_multirow_q8_0(
    sycl::queue& q, const void* w, const float* x, float* out, int M, int N, int K, int R = 0) {
    if (R == 0) R = detail::q8_mr_cfg(N, K, M);
    if (R == 0 || !detail::valid_multi_io(q.is_in_order(), w, x, out, M, N, K, R)) return false;
#ifdef B70_XE_LPG
    return false;
#else
    detail::with_rows(M, [&](auto rows) {
        constexpr int m = decltype(rows)::value;
        auto launch = [&]<int r>() {
            using Kernel = detail::Dsv41LosslessQ8MultiRowKernel<m, r>;
            q.parallel_for(sycl::nd_range<1>(size_t(N / r) * q8_sg, detail::wg_sg * q8_sg),
                Kernel{static_cast<const uint8_t*>(w), x, out, N, K});
        };
        if (R == 4) launch.template operator()<4>();
        else if (R == 2) launch.template operator()<2>();
        else launch.template operator()<1>();
    });
    return true;
#endif
}

[[nodiscard]] inline bool try_launch_dsv41_lossless_dual_qkv_q8_0(
    sycl::queue& q, const void* wq_a, const void* wkv, const float* x,
    float* out_qa, float* out_kv, int M, int R = 0) {
    if (R == 0) R = detail::q8_dual_cfg(M);
    if (!detail::valid_dual_io(q.is_in_order(), wq_a, wkv, x, out_qa, out_kv, M, R)) return false;
#ifdef B70_XE_LPG
    return false;
#else
    detail::with_rows(M, [&](auto rows) {
        constexpr int m = decltype(rows)::value;
        auto launch = [&]<int r>() {
            using Kernel = detail::Dsv41LosslessQ8DualQkvKernel<m, r>;
            q.parallel_for(sycl::nd_range<1>(size_t((detail::nq + detail::nkv) / r) * q8_sg,
                                               detail::wg_sg * q8_sg),
                Kernel{static_cast<const uint8_t*>(wq_a), static_cast<const uint8_t*>(wkv), x, out_qa, out_kv});
        };
        if (R == 2) launch.template operator()<2>();
        else launch.template operator()<1>();
    });
    return true;
#endif
}

[[nodiscard]] inline bool try_launch_dsv41_lossless_dual_shexp_q8_0(
    sycl::queue& q, const void* gate, const void* up, const float* x, float* out,
    float clamp_limit, int M, int FF, int K) {
    if (!detail::valid_shexp_io(q.is_in_order(), gate, up, x, out, clamp_limit, M, FF, K)) return false;
#ifdef B70_XE_LPG
    return false;
#else
    detail::with_rows(M, [&](auto rows) {
        constexpr int m = decltype(rows)::value;
        using Kernel = detail::Dsv41LosslessQ8DualShexpKernel<m>;
        q.parallel_for(sycl::nd_range<1>(size_t(FF) * q8_sg, detail::wg_sg * q8_sg),
            Kernel{static_cast<const uint8_t*>(gate), static_cast<const uint8_t*>(up), x, out, clamp_limit});
    });
    return true;
#endif
}

[[nodiscard]] inline bool launch_dsv41_lossless_strided_woa_1launch_q8_0(
    sycl::queue& q, const void* weights, const float* attn, float* cat, int M) {
    if (!detail::valid_woa_io(q.is_in_order(), weights, attn, cat, M)) return false;
#ifdef B70_XE_LPG
    return false;
#else
    detail::with_rows(M, [&](auto rows) {
        constexpr int m = decltype(rows)::value;
        using Kernel = detail::Dsv41LosslessQ8WoA1LaunchKernel<m>;
        q.parallel_for(sycl::nd_range<1>(size_t(detail::woa_y_pitch / Kernel::R) * q8_sg,
                                           detail::wg_sg * q8_sg),
            Kernel{static_cast<const uint8_t*>(weights), attn, cat});
    });
    return true;
#endif
}
#endif
} // namespace b70::dsv41_lossless_q8_0
