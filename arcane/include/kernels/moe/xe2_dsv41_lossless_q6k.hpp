#pragma once
// Wave-21R. Exact-order raw GGUF Q6_K fused decode for DeepSeek V4.1.
// Deliberately independent of xe2_gemv.hpp: every row retains its R=1 chain.
#include "dispatch_m.hpp"
#include "gguf.hpp"
#ifndef B70_SHARED_HOST_ONLY
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace b70::dsv41_lossless_q6k {
inline constexpr int q6k_sg = 16;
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
inline constexpr int no_head = 129280, ko_head = 5120;
inline constexpr int groups = 8, woa_n = 1024, woa_k = 4096;
inline constexpr int woa_x_pitch = groups * woa_k, woa_y_pitch = groups * woa_n;
inline constexpr int wg_sg = 8;

inline constexpr size_t row_bytes(int K) noexcept { return size_t(K / 256) * 210; }
inline constexpr size_t weight_bytes(int N, int K) noexcept { return size_t(N) * row_bytes(K); }
inline constexpr bool supported_shape(int N, int K) noexcept {
    return (N == nq_b && K == kq_b) || (N == no_b && K == ko_b) ||
           (N == no_head && K == ko_head);
}
inline bool disjoint(uintptr_t p, size_t pn, uintptr_t q, size_t qn) noexcept {
    return p + pn <= q || q + qn <= p;
}

// Zero retains the existing R=1 implementation. These entries are replaced
// only by configurations that pass both independent Card-5 ABBA processes.
inline constexpr int q6k_mr_cfg(int N, int K, int M) noexcept {
    if (M < 1 || M > 8 || !supported_shape(N, K)) return 0;
    if (N == nq_b && K == kq_b) return (M >= 5 && M <= 8) ? 2 : 0;
    if (N == no_b && K == ko_b) return (M >= 1 && M <= 4) ? 4 : 0;
    if (N == no_head && K == ko_head) return (M >= 5 && M <= 7) ? 2 : 0;
    return 0;
}
inline constexpr int q6k_dual_cfg(int M) noexcept { return M >= 1 && M <= 8 ? 1 : 0; }

inline bool valid_multi_io(bool in_order, const void* w, const void* x, const void* out,
                           int M, int N, int K, int R) noexcept {
    if (!in_order || M < 1 || M > 8 || !supported_shape(N, K) ||
        (R != 2 && R != 4) || N % (wg_sg * R) != 0) return false;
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
                          const void* out_q, const void* out_kv, int M, int R) noexcept {
    if (!in_order || M < 1 || M > 8 || (R != 1 && R != 2) ||
        (nq + nkv) % (wg_sg * R) != 0) return false;
    const uintptr_t p[] = {uintptr_t(wq), uintptr_t(wkv), uintptr_t(x),
                           uintptr_t(out_q), uintptr_t(out_kv)};
    const size_t n[] = {weight_bytes(nq, kqkv), weight_bytes(nkv, kqkv),
                        size_t(M) * kqkv * sizeof(float), size_t(M) * nq * sizeof(float),
                        size_t(M) * nkv * sizeof(float)};
    for (int i = 0; i < 5; ++i) {
        if (!p[i] || (p[i] & (i < 2 ? 15u : 63u)) || n[i] > UINTPTR_MAX - p[i]) return false;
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
    if (!w || !x || !y || (w & 15u) || ((x | y) & 63u) ||
        wb > UINTPTR_MAX - w || xb > UINTPTR_MAX - x || yb > UINTPTR_MAX - y) return false;
    return disjoint(y, yb, x, xb) && disjoint(y, yb, w, wb);
}

// Exact-order transcription of GemvMRKernel<GGML_Q6_K> (xe2_gemv.hpp:968-1048).
// Uses b70::mac (sycl::fma on device, std::fma on host) and b70::f16_bits_to_f32 (gguf.hpp).
inline uint16_t rd_u16_a2(const uint8_t* ptr) {
#ifdef B70_SHARED_HOST_ONLY
    uint16_t v;
    std::memcpy(&v, ptr, sizeof(v));
    return v;
#else
    return *reinterpret_cast<const uint16_t*>(ptr);
#endif
}

inline uint32_t rd_u32_a2(const uint8_t* ptr) {
#ifdef B70_SHARED_HOST_ONLY
    uint32_t v;
    std::memcpy(&v, ptr, sizeof(v));
    return v;
#else
    uintptr_t a = reinterpret_cast<uintptr_t>(ptr);
    const uint32_t* p4 = reinterpret_cast<const uint32_t*>(a & ~uintptr_t(3));
    if ((a & 2u) == 0u) return p4[0];
    return (p4[0] >> 16) | (p4[1] << 16);
#endif
}

inline void ld_f4(const float* ptr, float (&out)[4]) {
#ifdef B70_SHARED_HOST_ONLY
    std::memcpy(out, ptr, sizeof(out));
#else
    const sycl::float4 v = *reinterpret_cast<const sycl::float4*>(ptr);
    out[0] = v.x(); out[1] = v.y(); out[2] = v.z(); out[3] = v.w();
#endif
}

// X is loaded once per (half_i, M), then reused across all R rows with identical per-row FMA order.
template<int M, int R>
inline void accumulate_rows(const uint8_t* const (&w)[R], const float* x, int K, int lane,
                            float (&acc)[R][M], int x_stride = 0) {
    const int blocks = K / 256;
    const int stride = x_stride ? x_stride : K;
    const int q_sel = lane >> 3;
    const int l4 = (lane & 7) * 4;
    const int is = (lane >> 2) & 1;
    const int qh_sh_lo = q_sel * 2;
    const int qh_sh_hi = 4 + q_sel * 2;
    const int sc_idx_lo = q_sel * 2 + is;
    const int sc_idx_hi = 4 + q_sel * 2 + is;
    for (int b = 0; b < blocks; ++b) {
        const size_t boff = static_cast<size_t>(b) * 210u;
        const int k_base = b * 256;
        float d_r[R];
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
        for (int r = 0; r < R; ++r) {
            d_r[r] = f16_bits_to_f32(rd_u16_a2(w[r] + boff + 208));
        }
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
        for (int half_i = 0; half_i < 2; ++half_i) {
            const int x_off = k_base + half_i * 128 + q_sel * 32 + l4;
            float xl[M][4], xh[M][4];
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
            for (int m = 0; m < M; ++m) {
                const float* xm = x + static_cast<size_t>(m) * stride + x_off;
                ld_f4(xm, xl[m]);
                ld_f4(xm + 64, xh[m]);
            }
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
            for (int r = 0; r < R; ++r) {
                const uint8_t* blk = w[r] + boff;
                const int8_t* sc_h = reinterpret_cast<const int8_t*>(blk + 192 + half_i * 8);
                const float sc_lo = d_r[r] * static_cast<float>(sc_h[sc_idx_lo]);
                const float sc_hi = d_r[r] * static_cast<float>(sc_h[sc_idx_hi]);
                const uint32_t qlv = rd_u32_a2(blk + half_i * 64 + lane * 4);
                const uint32_t qhv = rd_u32_a2(blk + 128 + half_i * 32 + l4);
                const float wl0 = static_cast<float>(static_cast<int>(((qlv >>  0) & 0xFu) | (((qhv >> ( 0 + qh_sh_lo)) & 3u) << 4)) - 32);
                const float wh0 = static_cast<float>(static_cast<int>(((qlv >>  4) & 0xFu) | (((qhv >> ( 0 + qh_sh_hi)) & 3u) << 4)) - 32);
                const float wl1 = static_cast<float>(static_cast<int>(((qlv >>  8) & 0xFu) | (((qhv >> ( 8 + qh_sh_lo)) & 3u) << 4)) - 32);
                const float wh1 = static_cast<float>(static_cast<int>(((qlv >> 12) & 0xFu) | (((qhv >> ( 8 + qh_sh_hi)) & 3u) << 4)) - 32);
                const float wl2 = static_cast<float>(static_cast<int>(((qlv >> 16) & 0xFu) | (((qhv >> (16 + qh_sh_lo)) & 3u) << 4)) - 32);
                const float wh2 = static_cast<float>(static_cast<int>(((qlv >> 20) & 0xFu) | (((qhv >> (16 + qh_sh_hi)) & 3u) << 4)) - 32);
                const float wl3 = static_cast<float>(static_cast<int>(((qlv >> 24) & 0xFu) | (((qhv >> (24 + qh_sh_lo)) & 3u) << 4)) - 32);
                const float wh3 = static_cast<float>(static_cast<int>(((qlv >> 28) & 0xFu) | (((qhv >> (24 + qh_sh_hi)) & 3u) << 4)) - 32);
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
                for (int m = 0; m < M; ++m) {
                    const float dl = mac(mac(mac(wl0 * xl[m][0], wl1, xl[m][1]), wl2, xl[m][2]), wl3, xl[m][3]);
                    const float dh = mac(mac(mac(wh0 * xh[m][0], wh1, xh[m][1]), wh2, xh[m][2]), wh3, xh[m][3]);
                    acc[r][m] = mac(mac(acc[r][m], sc_lo, dl), sc_hi, dh);
                }
            }
        }
    }
}

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
inline auto kernel_properties(sycl::ext::oneapi::experimental::properties_tag) {
    namespace oneapi = sycl::ext::oneapi::experimental;
    return oneapi::properties{sycl::ext::intel::experimental::grf_size<128>, oneapi::sub_group_size<16>};
}

template<int M, int R>
struct Dsv41LosslessQ6kMultiRowKernel {
    static_assert(q6k_sg == 16 && (R == 2 || R == 4));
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
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
        for (int r = 0; r < R; ++r) rows[r] = w + size_t(row0 + r) * rb;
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
                if (lane == 0) out[size_t(m) * N + row0 + r] = total;
            }
        }
    }
};

template<int M, int R>
struct Dsv41LosslessQ6kDualQkvKernel {
    static_assert(q6k_sg == 16 && (R == 1 || R == 2));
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

template<int M>
struct Dsv41LosslessQ6kWoA1LaunchKernel {
    static_assert(q6k_sg == 16);
    static constexpr int R = M == 5 ? 4 : 1;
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
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
        for (int r = 0; r < R; ++r) rows[r] = weights + size_t(row0 + r) * row_bytes(woa_k);
        float acc[R][M]{};
        accumulate_rows(rows, attn + size_t(group) * woa_k, woa_k, lane, acc, woa_x_pitch);
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
        for (int r = 0; r < R; ++r) {
#ifdef __SYCL_DEVICE_ONLY__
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
[[nodiscard]] inline bool try_launch_dsv41_lossless_multirow_q6k(
    sycl::queue& q, const void* w, const float* x, float* out, int M, int N, int K, int R = 0) {
    if (R == 0) R = detail::q6k_mr_cfg(N, K, M);
    if (R == 0 || !detail::valid_multi_io(q.is_in_order(), w, x, out, M, N, K, R)) return false;
#ifdef B70_XE_LPG
    return false;
#else
    detail::with_rows(M, [&](auto rows) {
        constexpr int m = decltype(rows)::value;
        auto launch = [&]<int r>() {
            using Kernel = detail::Dsv41LosslessQ6kMultiRowKernel<m, r>;
            q.parallel_for(sycl::nd_range<1>(size_t(N / r) * q6k_sg, detail::wg_sg * q6k_sg),
                Kernel{static_cast<const uint8_t*>(w), x, out, N, K});
        };
        if (R == 4) launch.template operator()<4>();
        else launch.template operator()<2>();
    });
    return true;
#endif
}

[[nodiscard]] inline bool try_launch_dsv41_lossless_dual_qkv_q6k(
    sycl::queue& q, const void* wq_a, const void* wkv, const float* x,
    float* out_qa, float* out_kv, int M, int R = 0) {
    if (R == 0) R = detail::q6k_dual_cfg(M);
    if (!detail::valid_dual_io(q.is_in_order(), wq_a, wkv, x, out_qa, out_kv, M, R)) return false;
#ifdef B70_XE_LPG
    return false;
#else
    detail::with_rows(M, [&](auto rows) {
        constexpr int m = decltype(rows)::value;
        auto launch = [&]<int r>() {
            using Kernel = detail::Dsv41LosslessQ6kDualQkvKernel<m, r>;
            constexpr int total = detail::nq + detail::nkv;
            q.parallel_for(sycl::nd_range<1>(size_t(total / r) * q6k_sg, detail::wg_sg * q6k_sg),
                Kernel{static_cast<const uint8_t*>(wq_a), static_cast<const uint8_t*>(wkv),
                       x, out_qa, out_kv});
        };
        if (R == 2) launch.template operator()<2>();
        else launch.template operator()<1>();
    });
    return true;
#endif
}

[[nodiscard]] inline bool launch_dsv41_lossless_strided_woa_1launch_q6k(
    sycl::queue& q, const void* weights, const float* attn, float* cat, int M) {
    if (!detail::valid_woa_io(q.is_in_order(), weights, attn, cat, M)) return false;
#ifdef B70_XE_LPG
    return false;
#else
    detail::with_rows(M, [&](auto rows) {
        using Kernel = detail::Dsv41LosslessQ6kWoA1LaunchKernel<decltype(rows)::value>;
        q.parallel_for(sycl::nd_range<1>(size_t(detail::woa_y_pitch / Kernel::R) * q6k_sg,
                                         detail::wg_sg * q6k_sg),
            Kernel{static_cast<const uint8_t*>(weights), attn, cat});
    });
    return true;
#endif
}
#endif
} // namespace b70::dsv41_lossless_q6k
