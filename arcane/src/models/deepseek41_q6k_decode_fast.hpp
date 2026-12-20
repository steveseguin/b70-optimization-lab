#pragma once
// Wave-21S Track B: Balanced raw-GGUF Q6_K decode with FP16 activations.
// Independent of xe2_gemv.hpp. Weights and FP32 accumulation keep the shipped
// Q6_K order; only X is rounded to FP16. R=0 keeps the shipped projection.
#include "xe2_dsv41_lossless_q6k.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace b70::dsv41_q6k_decode {
inline constexpr int q6k_sg = 16;
inline constexpr int wg_sg = 8;
namespace detail {

inline constexpr int n_out = 129280, k_out = 5120;
inline constexpr int n_woa = 1024, k_woa = 4096, g_woa = 8;
inline constexpr int n_wob = 5120, k_wob = 8192;
inline constexpr int n_wqb = 32768, k_wqb = 1280;
inline constexpr int n_wqa = 1280, n_wkv = 512, k_qkv = 5120;
inline constexpr int n_shexp = 2304, k_shexp = 5120;

inline constexpr bool supported_shape(int N, int K, int G) noexcept {
    if (G == g_woa) return N == n_woa && K == k_woa;
    if (G != 1) return false;
    return (N == n_out && K == k_out) || (N == n_wob && K == k_wob) ||
           (N == n_wqb && K == k_wqb) || (N == n_wqa && K == k_qkv) ||
           (N == n_wkv && K == k_qkv) || (N == n_shexp && K == k_shexp);
}
inline constexpr bool supported_pair(int n0, int n1, int K) noexcept {
    return (n0 == n_wqa && n1 == n_wkv && K == k_qkv) ||
           (n0 == n_shexp && n1 == n_shexp && K == k_shexp);
}

// Promoted only after both fresh Card-5 processes clear 1.10x. Zero is the
// fail-closed shipped-project_dense fallback. Explicit R remains available to
// the gate so every candidate is screened without enabling it in the graph.
inline constexpr int q6k_decode_cfg(int N, int K, int G, int M) noexcept {
    if (M < 1 || M > 8 || !supported_shape(N, K, G)) return 0;
    if (G == g_woa) {
        if (M == 1 || M == 6) return 2;
        return 4;  // M=2..5,7,8
    }
    if (N == n_wob && K == k_wob) return M <= 4 ? 4 : 0;
    if (N == n_wqb && K == k_wqb) return M == 5 ? 4 : 0;
    return 0;
}
inline constexpr int q6k_pair_cfg(int n0, int n1, int K, int M) noexcept {
    if (M < 1 || M > 8 || !supported_pair(n0, n1, K)) return 0;
    if (n0 == n_wqa) return M <= 6 ? 2 : 0;
    return M <= 5 ? 4 : 0;
}

inline bool disjoint(uintptr_t p, size_t pn, uintptr_t q, size_t qn) noexcept {
    return p + pn <= q || q + qn <= p;
}
inline bool valid_ptrs(const void* const* p, const size_t* n, int count) noexcept {
    for (int i = 0; i < count; ++i) {
        const uintptr_t a = uintptr_t(p[i]);
        if (!a || (a & 63u) || n[i] > UINTPTR_MAX - a) return false;
        for (int j = 0; j < i; ++j)
            if (!disjoint(a, n[i], uintptr_t(p[j]), n[j])) return false;
    }
    return true;
}
inline bool valid_dense_io(bool ordered, const void* w, const void* x, const void* y,
                           int M, int N, int K, int G, int R, int x_pitch, int y_pitch) noexcept {
    if (!ordered || M < 1 || M > 8 || (R != 2 && R != 4) || !supported_shape(N, K, G) ||
        N % (wg_sg * R) || x_pitch < G * K || y_pitch < G * N || (x_pitch & 7) || (y_pitch & 15)) return false;
    const void* p[] = {w, x, y};
    const size_t n[] = {b70::dsv41_lossless_q6k::detail::weight_bytes(G * N, K),
                        size_t(M) * size_t(x_pitch) * 2u, size_t(M) * size_t(y_pitch) * 4u};
    return valid_ptrs(p, n, 3);
}
inline bool valid_pair_io(bool ordered, const void* w0, const void* w1, const void* x,
                          const void* y0, const void* y1, int M, int n0, int n1, int K, int R) noexcept {
    if (!ordered || M < 1 || M > 8 || (R != 2 && R != 4) || !supported_pair(n0, n1, K) ||
        n0 % R || n1 % R || (n0 + n1) % (wg_sg * R)) return false;
    const void* p[] = {w0, w1, x, y0, y1};
    const size_t n[] = {b70::dsv41_lossless_q6k::detail::weight_bytes(n0, K),
                        b70::dsv41_lossless_q6k::detail::weight_bytes(n1, K),
                        size_t(M) * size_t(K) * 2u, size_t(M) * size_t(n0) * 4u,
                        size_t(M) * size_t(n1) * 4u};
    return valid_ptrs(p, n, 5);
}
inline bool valid_pack_io(bool ordered, const void* src, const void* dst, size_t count) noexcept {
    if (!ordered || !count || count > SIZE_MAX / 4u) return false;
    const void* p[] = {src, dst};
    const size_t n[] = {count * 4u, count * 2u};
    return valid_ptrs(p, n, 2);
}

template<class X>
inline void load_half4(const X* src, float (&v)[4]) {
#ifdef B70_SHARED_HOST_ONLY
    static_assert(std::is_same_v<X, uint16_t>);
    for (int j = 0; j < 4; ++j) v[j] = f16_bits_to_f32(src[j]);
#else
    static_assert(std::is_same_v<X, sycl::half>);
    const sycl::half4 h = *reinterpret_cast<const sycl::half4*>(src);
    v[0] = float(h.x()); v[1] = float(h.y()); v[2] = float(h.z()); v[3] = float(h.w());
#endif
}

// Same per-row FMA chain as the lossless kernel, but X is already FP16. The
// M dimension shares each load across R rows; reduction remains SG16 FP32.
template<class X, int M, int R>
inline void accumulate_half_rows(const uint8_t* const (&w)[R], const X* x, int K, int lane,
                                 float (&acc)[R][M], int x_pitch = 0) {
    namespace raw = b70::dsv41_lossless_q6k::detail;
    const int blocks = K / 256, stride = x_pitch ? x_pitch : K;
    const int q_sel = lane >> 3, l4 = (lane & 7) * 4, is = (lane >> 2) & 1;
    const int qh_sh_lo = q_sel * 2, qh_sh_hi = 4 + q_sel * 2;
    const int sc_idx_lo = q_sel * 2 + is, sc_idx_hi = 4 + q_sel * 2 + is;
    for (int b = 0; b < blocks; ++b) {
        const size_t boff = size_t(b) * 210u;
        const int k_base = b * 256;
        float d_r[R];
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
        for (int r = 0; r < R; ++r) d_r[r] = f16_bits_to_f32(raw::rd_u16_a2(w[r] + boff + 208));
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
                const X* xm = x + size_t(m) * stride + x_off;
                load_half4(xm, xl[m]);
                load_half4(xm + 64, xh[m]);
            }
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
            for (int r = 0; r < R; ++r) {
                const uint8_t* blk = w[r] + boff;
                const int8_t* sc_h = reinterpret_cast<const int8_t*>(blk + 192 + half_i * 8);
                const float sc_lo = d_r[r] * float(sc_h[sc_idx_lo]);
                const float sc_hi = d_r[r] * float(sc_h[sc_idx_hi]);
                const uint32_t qlv = raw::rd_u32_a2(blk + half_i * 64 + lane * 4);
                const uint32_t qhv = raw::rd_u32_a2(blk + 128 + half_i * 32 + l4);
                const float wl0 = float(int(((qlv >> 0) & 15u) | (((qhv >> (qh_sh_lo + 0)) & 3u) << 4)) - 32);
                const float wh0 = float(int(((qlv >> 4) & 15u) | (((qhv >> (qh_sh_hi + 0)) & 3u) << 4)) - 32);
                const float wl1 = float(int(((qlv >> 8) & 15u) | (((qhv >> (qh_sh_lo + 8)) & 3u) << 4)) - 32);
                const float wh1 = float(int(((qlv >> 12) & 15u) | (((qhv >> (qh_sh_hi + 8)) & 3u) << 4)) - 32);
                const float wl2 = float(int(((qlv >> 16) & 15u) | (((qhv >> (qh_sh_lo + 16)) & 3u) << 4)) - 32);
                const float wh2 = float(int(((qlv >> 20) & 15u) | (((qhv >> (qh_sh_hi + 16)) & 3u) << 4)) - 32);
                const float wl3 = float(int(((qlv >> 24) & 15u) | (((qhv >> (qh_sh_lo + 24)) & 3u) << 4)) - 32);
                const float wh3 = float(int(((qlv >> 28) & 15u) | (((qhv >> (qh_sh_hi + 24)) & 3u) << 4)) - 32);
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

// Keep the R=4 launch and row order, but finish and store two rows at a time
// for the three high-pressure shapes. Each pass rereads X, keeping only 2*M
// accumulators live while still decoding each weight row just once.
template<int M, int R>
struct Dsv41Q6KDecodeKernel {
    static_assert(R == 2 || R == 4);
    static constexpr int tile_r = (M == 8 && R == 4) ? 2 : R;
    const uint8_t* w;
    const sycl::half* x;
    float* y;
    int N, K, G, x_pitch, y_pitch;
    auto get(sycl::ext::oneapi::experimental::properties_tag tag) const { return kernel_properties(tag); }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int row0 = (it.get_group(0) * wg_sg + sg.get_group_linear_id()) * R;
        const int group = row0 / N;
#ifdef __SYCL_DEVICE_ONLY__
#pragma nounroll
#endif
        for (int r = 0; r < R; r += tile_r)
            compute_rows(sg, row0 + r, group);
    }
    void compute_rows(sycl::sub_group sg, int row0, int group) const {
        const int lane = sg.get_local_linear_id();
        const size_t rb = b70::dsv41_lossless_q6k::detail::row_bytes(K);
        const uint8_t* rows[tile_r];
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
        for (int r = 0; r < tile_r; ++r) rows[r] = w + size_t(row0 + r) * rb;
        float acc[tile_r][M]{};
        accumulate_half_rows(rows, x + size_t(group) * K, K, lane, acc, x_pitch);
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
        for (int r = 0; r < tile_r; ++r)
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
            for (int m = 0; m < M; ++m) {
                const float total = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>()) + 0.0f;
                if (lane == 0) y[size_t(m) * y_pitch + row0 + r] = total;
            }
    }
};

template<int M, int R>
struct Dsv41Q6KPairKernel {
    static_assert(R == 2 || R == 4);
    static constexpr int tile_r = ((M == 7 || M == 8) && R == 4) ? 2 : R;
    const uint8_t *w0, *w1;
    const sycl::half* x;
    float *y0, *y1;
    int n0, n1, K;
    auto get(sycl::ext::oneapi::experimental::properties_tag tag) const { return kernel_properties(tag); }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int row0 = (it.get_group(0) * wg_sg + sg.get_group_linear_id()) * R;
#ifdef __SYCL_DEVICE_ONLY__
#pragma nounroll
#endif
        for (int r = 0; r < R; r += tile_r)
            compute_rows(sg, row0 + r);
    }
    void compute_rows(sycl::sub_group sg, int row0) const {
        const int lane = sg.get_local_linear_id();
        const size_t rb = b70::dsv41_lossless_q6k::detail::row_bytes(K);
        const uint8_t* rows[tile_r];
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
        for (int r = 0; r < tile_r; ++r) {
            const int row = row0 + r;
            rows[r] = row < n0 ? w0 + size_t(row) * rb : w1 + size_t(row - n0) * rb;
        }
        float acc[tile_r][M]{};
        accumulate_half_rows(rows, x, K, lane, acc);
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
        for (int r = 0; r < tile_r; ++r) {
            const int row = row0 + r;
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
            for (int m = 0; m < M; ++m) {
                const float total = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>()) + 0.0f;
                if (lane == 0) {
                    if (row < n0) y0[size_t(m) * n0 + row] = total;
                    else y1[size_t(m) * n1 + row - n0] = total;
                }
            }
        }
    }
};

struct Dsv41PackF32ToF16Kernel {
    const float* src;
    sycl::half* dst;
    size_t count;
    auto get(sycl::ext::oneapi::experimental::properties_tag tag) const { return kernel_properties(tag); }
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = size_t(it.get_global_linear_id()) * 4u;
        if (i + 4u <= count) {
            sycl::float4 v;
            v.load(0, src + i);
            sycl::clamp(v, -65504.0f, 65504.0f).convert<sycl::half, sycl::rounding_mode::rte>().store(0, dst + i);
        } else {
            for (size_t j = i; j < count; ++j) {
                const sycl::vec<float, 1> v(sycl::clamp(src[j], -65504.0f, 65504.0f));
                dst[j] = v.convert<sycl::half, sycl::rounding_mode::rte>()[0];
            }
        }
    }
};
#endif
} // namespace detail

#ifndef B70_SHARED_HOST_ONLY
inline void launch_dsv41_q6k_pack_f32_to_f16(sycl::queue& q, const float* src, sycl::half* dst, size_t count) {
    if (!detail::valid_pack_io(q.is_in_order(), src, dst, count))
        throw std::invalid_argument("DSV41 Q6_K invalid FP16 pack");
#ifdef B70_XE_LPG
    throw std::invalid_argument("DSV41 Q6_K FP16 pack unavailable on Xe-LPG");
#else
    const size_t items = (count + 3u) / 4u;
    q.parallel_for(sycl::nd_range<1>(((items + 127u) / 128u) * 128u, 128u),
                   detail::Dsv41PackF32ToF16Kernel{src, dst, count});
#endif
}

[[nodiscard]] inline bool try_launch_dsv41_q6k_decode(
    sycl::queue& q, const void* w, const sycl::half* x, float* y, int M, int N, int K,
    int G = 1, int x_pitch = 0, int y_pitch = 0, int R = 0) {
    if (!x_pitch) x_pitch = G * K;
    if (!y_pitch) y_pitch = G * N;
    if (!R) R = detail::q6k_decode_cfg(N, K, G, M);
    if (!R || !detail::valid_dense_io(q.is_in_order(), w, x, y, M, N, K, G, R, x_pitch, y_pitch)) return false;
#ifdef B70_XE_LPG
    return false;
#else
    b70::dsv41_lossless_q6k::detail::with_rows(M, [&](auto rows) {
        constexpr int m = decltype(rows)::value;
        auto launch = [&]<int r>() {
            using Kernel = detail::Dsv41Q6KDecodeKernel<m, r>;
            q.parallel_for(sycl::nd_range<1>(size_t(G * N / r) * q6k_sg, wg_sg * q6k_sg),
                Kernel{static_cast<const uint8_t*>(w), x, y, N, K, G, x_pitch, y_pitch});
        };
        if (R == 4) launch.template operator()<4>();
        else launch.template operator()<2>();
    });
    return true;
#endif
}

[[nodiscard]] inline bool try_launch_dsv41_q6k_pair(
    sycl::queue& q, const void* w0, const void* w1, const sycl::half* x, float* y0, float* y1,
    int M, int n0, int n1, int K, int R = 0) {
    if (!R) R = detail::q6k_pair_cfg(n0, n1, K, M);
    if (!R || !detail::valid_pair_io(q.is_in_order(), w0, w1, x, y0, y1, M, n0, n1, K, R)) return false;
#ifdef B70_XE_LPG
    return false;
#else
    b70::dsv41_lossless_q6k::detail::with_rows(M, [&](auto rows) {
        constexpr int m = decltype(rows)::value;
        auto launch = [&]<int r>() {
            using Kernel = detail::Dsv41Q6KPairKernel<m, r>;
            q.parallel_for(sycl::nd_range<1>(size_t((n0 + n1) / r) * q6k_sg, wg_sg * q6k_sg),
                Kernel{static_cast<const uint8_t*>(w0), static_cast<const uint8_t*>(w1), x, y0, y1, n0, n1, K});
        };
        if (R == 4) launch.template operator()<4>();
        else launch.template operator()<2>();
    });
    return true;
#endif
}
#endif
} // namespace b70::dsv41_q6k_decode
