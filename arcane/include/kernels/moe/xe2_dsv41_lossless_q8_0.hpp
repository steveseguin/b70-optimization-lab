#pragma once
// Wave-21T. Exact-order raw GGUF Q8_0 fused decode for DeepSeek V4.1.
// Every row retains GemvMRKernel<GGML_Q8_0>'s block/lane FP32 operation order, except
// the dual QKV wkv rows (Wave-22F): M = 1 runs wkv (N = 512 <= 512) on
// launch_gemv_kpar_typed<GGML_Q8_0, 8, M>, so those rows keep its order instead
// (lane l owns k = 32 b + l, + 16; eight chains b = s, s + 8, ...; each chain
// sub-group reduced, the eight partials plus eight +0.0f lanes reduced, + 0.0f).
#include "ggml_types.hpp"
#include "dsv41_plan_types.hpp"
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
inline constexpr int nfc = 5120, kfc = 15360;  // DSpark fc: GemvMRKernel order, as N > 512. wkv (N = 512) must
// stay out of supported_shape: launch_gemm runs N <= 512 in launch_gemv_kpar_typed's order, not the multi-row one.
inline constexpr int ff = 2304;
inline constexpr int groups = 8, woa_n = 1024, woa_k = 4096;
inline constexpr int woa_x_pitch = groups * woa_k, woa_y_pitch = groups * woa_n;
inline constexpr int wg_sg = 8;
inline constexpr int kpar_sg = 8;  // launch_gemv_kpar_typed WG_SG for N = 512 (> 128)
static_assert((kqkv / 32) % kpar_sg == 0);

inline constexpr size_t row_bytes(int K) noexcept { return size_t(K / 32) * 34; }
inline constexpr size_t weight_bytes(int N, int K) noexcept { return size_t(N) * row_bytes(K); }
inline constexpr bool supported_shape(int N, int K) noexcept {
    return (N == nq_b && K == kq_b) || (N == no_b && K == ko_b) || (N == nsh && K == ksh) || (N == nfc && K == kfc);
}
inline bool disjoint(uintptr_t p, size_t pn, uintptr_t q, size_t qn) noexcept {
    return p + pn <= q || q + qn <= p;
}

inline constexpr int q8_mr_cfg(int N, int K, int M) noexcept {
    if (M < 1 || M > 8 || !supported_shape(N, K)) return 0;
    return N == nq_b && M <= 4 ? 4 : 2;
}
inline constexpr int q8_dual_cfg(int M) noexcept { return M >= 1 && M <= 8 ? 1 : 0; }

// Wave-22K: only cells that pass two independent Card-5 cold-DRAM ABBA runs at
// min(run1, run2) >= 1.05x are promoted here. Zero retains the Wave-22H kernel.
struct W22kDecCfg {
    int wg_sg;
    int r;
};
inline constexpr W22kDecCfg q8_w22k_multi_cfg(int N, int K, int M, bool enabled = true) noexcept {
    if (enabled && N == no_b && K == ko_b && (M == 2 || M == 4 || M == 6))
        return {16, 2};  // Card 5: 1.4870x/1.4931x, 1.2468x/1.2425x, 1.1215x/1.1196x.
    if (enabled && N == no_b && K == ko_b && M == 5) return {32, 2};  // Wave-30F, Card 4: 1.195x/1.192x.
    // Wave-30F, Card 4, M = 1..4: 1.206x/1.223x, 1.130x/1.134x, 1.069x/1.064x, 1.082x/1.095x.
    if (enabled && N == nfc && K == kfc && M >= 1 && M <= 4) return {16, 2};
    return {0, 0};
}
inline constexpr W22kDecCfg q8_w22k_dual_cfg(int M, bool enabled = true) noexcept {
    if (enabled && M == 8) return {32, 1};  // Card 5: 1.2214x/1.2242x.
    return {0, 0};
}
inline constexpr W22kDecCfg q8_w22k_shexp_cfg(int M, bool enabled = true) noexcept {
    (void)M; (void)enabled;
    return {0, 0};  // 0.7880x..0.8837x / 0.7898x..0.8804x; retain Wave-22H.
}
inline constexpr W22kDecCfg q8_w22k_woa_cfg(int M, bool enabled = true) noexcept {
    if (!enabled) return {0, 0};
    if (M == 5) return {32, 4};  // Wave-30F, Card 4: 1.076x/1.062x.
    if (M == 6) return {32, 4};  // Card 5: 1.0713x/1.0744x.
    if (M == 8) return {32, 2};  // Card 5: 1.2031x/1.1976x.
    return {0, 0};
}
inline bool w22k_env_enabled(const Dsv41Plan& plan = Dsv41Plan{}) noexcept {
    return plan.lossless_q8_w22k;
}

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
        nq % (wg_sg * R) != 0 || nkv % wg_sg != 0) return false;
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
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
        for (int m = 0; m < M; ++m) xv[m] = load<F2>(x + size_t(m) * stride + k0);
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
        for (int r = 0; r < R; ++r) {
            const uint8_t* blk = w[r] + boff;
            const float d = f16_bits_to_f32(rd_u16(blk));
            const uint16_t qpair = rd_u16(blk + 2 + lane * 2);
            const float w0 = static_cast<float>(static_cast<int8_t>(qpair & 0xffu));
            const float w1 = static_cast<float>(static_cast<int8_t>(qpair >> 8));
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
            for (int m = 0; m < M; ++m)
                acc[r][m] = mac(acc[r][m], d, w0 * xv[m][0] + w1 * xv[m][1]);
        }
    }
}

// launch_gemv_kpar_typed<GGML_Q8_0, 8, M> (gemv_kpar_accum_row_q8_0) for one row, all eight
// sub-group chains at once: acc[s] is sub-group s's accumulator (blocks b = s, s + 8, ...).
template<int M>
inline void accumulate_kpar_chains(const uint8_t* w, const float* x, int K, int lane,
                                   float (&acc)[kpar_sg][M]) {
    for (int b0 = 0; b0 < K / 32; b0 += kpar_sg) {
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
        for (int s = 0; s < kpar_sg; ++s) {
            const int b = b0 + s;
            const uint8_t* blk = w + size_t(b) * 34;
            const float d = f16_bits_to_f32(rd_u16(blk));
            const float w0 = static_cast<float>(static_cast<int8_t>(blk[2 + lane]));
            const float w1 = static_cast<float>(static_cast<int8_t>(blk[2 + lane + 16]));
            const int k0 = b * 32 + lane;
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
            for (int m = 0; m < M; ++m) {
                const float* xm = x + size_t(m) * K + k0;
                acc[s][m] = mac(acc[s][m], d, w0 * xm[0] + w1 * xm[16]);
            }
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
#ifdef __SYCL_DEVICE_ONLY__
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

// The eight kpar partials of one (row, token): lane s < 8 holds chain s, lanes 8..15 +0.0f,
// exactly the vector gemv_kpar's sub-group 0 reduces; Y = tot + bias with bias == nullptr.
template<class SG>
inline float kpar_finish(const SG& sg, float v) {
    return sycl::reduce_over_group(sg, v, sycl::plus<float>()) + 0.0f;
}

// Work-groups [0, q_groups) run wq_a on GemvMRKernel<GGML_Q8_0, M, 1>'s chain (R rows per
// sub-group); the next nkv / wg_sg run wkv on launch_gemv_kpar_typed<GGML_Q8_0, 8, M>'s
// chain, one row per sub-group with the eight chains in registers (no SLM, no barrier).
template<int M, int R>
struct Dsv41LosslessQ8DualQkvKernel {
    static_assert(q8_sg == 16 && (R == 1 || R == 2) && nq % (wg_sg * R) == 0 && nkv % wg_sg == 0);
    static constexpr int q_groups = nq / (wg_sg * R);
    static constexpr int groups = q_groups + nkv / wg_sg;
    const uint8_t *wq, *wkv;
    const float* x;
    float *out_q, *out_kv;

    auto get(sycl::ext::oneapi::experimental::properties_tag tag) const { return kernel_properties(tag); }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id();
        const int g = int(it.get_group(0));
        constexpr size_t rb = row_bytes(kqkv);
        if (g >= q_groups) {
            const int row = (g - q_groups) * wg_sg + int(sg.get_group_linear_id());
            float acc[kpar_sg][M]{};
            accumulate_kpar_chains(wkv + size_t(row) * rb, x, kqkv, lane, acc);
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
            for (int m = 0; m < M; ++m) {
                float v = 0.0f;
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
                for (int s = 0; s < kpar_sg; ++s) {
                    const float p = sycl::reduce_over_group(sg, acc[s][m], sycl::plus<float>());
                    v = lane == s ? p : v;
                }
                const float total = kpar_finish(sg, v);
                if (lane == 0) out_kv[size_t(m) * nkv + row] = total;
            }
            return;
        }
        const int row0 = (g * wg_sg + int(sg.get_group_linear_id())) * R;
        const uint8_t* rows[R];
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
        for (int r = 0; r < R; ++r) rows[r] = wq + size_t(row0 + r) * rb;
        float acc[R][M]{};
        accumulate_rows(rows, x, kqkv, lane, acc);
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
        for (int r = 0; r < R; ++r) {
#ifdef __SYCL_DEVICE_ONLY__
#pragma unroll
#endif
            for (int m = 0; m < M; ++m) {
                const float total = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>()) + 0.0f;
                if (lane == 0) out_q[size_t(m) * nq + row0 + r] = total;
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
#ifdef __SYCL_DEVICE_ONLY__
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

struct W22kSlmArgs {
    const uint8_t* w0;
    const uint8_t* w1;
    const float* x;
    float* y0;
    float* y1;
    int N, K, x_stride, y_pitch;
    float limit;
};

// FAM: 0 = multi, 1 = dual_qkv, 2 = dual_shexp, 3 = strided woa.
// A 256-float/token SLM stage shares eight ordinary Q8_0 blocks across all
// rows in the work-group. No arithmetic is reordered: ordinary rows walk
// b = 0..K/32-1, while dual_qkv wkv rows walk chain s then b = s, s+8, ...
// (the final four-block chain stage is zero-padded without being accumulated).
template<int FAM, int M, int R, int WG_SG>
struct Dsv41LosslessQ8SlmDecodeKernel {
    static_assert(q8_sg == 16 && M >= 1 && M <= 8);
    static_assert(R == 1 || R == 2 || R == 4);
    static_assert(WG_SG == 8 || WG_SG == 16 || WG_SG == 32);
    static_assert(FAM >= 0 && FAM <= 3);
    static_assert(FAM != 1 || (nq % (WG_SG * R) == 0 && nkv % (WG_SG * R) == 0));
    static_assert(FAM != 3 || woa_n % (WG_SG * R) == 0);
    static_assert(M * 256 * sizeof(float) <= 16384);
    static constexpr int WG = WG_SG * q8_sg;
    static constexpr int CHUNK_BLOCKS = 8;
    static constexpr int CHUNK_F2 = CHUNK_BLOCKS * q8_sg;
    static constexpr int STAGE_F2 = M * CHUNK_F2;
    static constexpr int NA = FAM == 2 ? 2 : 1;
    static constexpr int Q_BLOCKS = nq / (WG_SG * R);

    W22kSlmArgs a;
    sycl::local_accessor<sycl::float2, 1> slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag tag) const { return kernel_properties(tag); }

    template<bool KPAR>
    void stage(sycl::nd_item<1> it, const float* xb, int b0) const {
        const int lid = it.get_local_linear_id();
#pragma unroll
        for (int e = lid; e < STAGE_F2; e += WG) {
            const int m = e / CHUNK_F2, ce = e % CHUNK_F2;
            const int cb = ce / q8_sg, lane = ce % q8_sg;
            const bool live = !KPAR || b0 / kpar_sg + cb < (kqkv / 32 / kpar_sg);
            if constexpr (KPAR) {
                if (!live) {
                    slm[e] = sycl::float2(0.0f);
                } else {
                    const int b = b0 + cb * kpar_sg;
                    const float* p = xb + size_t(m) * size_t(a.x_stride) + size_t(b * 32);
                    slm[e] = sycl::float2(p[lane], p[lane + 16]);
                }
            } else {
                const float* p = xb + size_t(m) * size_t(a.x_stride) + size_t((b0 + cb) * 32);
                slm[e] = load<F2>(p + lane * 2);
            }
        }
        it.barrier(sycl::access::fence_space::local_space);
    }

    void run_kpar(sycl::nd_item<1> it, int block) const {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id();
        const int row0 = (block * WG_SG + int(sg.get_group_linear_id())) * R;
        constexpr size_t rb = row_bytes(kqkv);
        const uint8_t* rows[R];
#pragma unroll
        for (int r = 0; r < R; ++r) rows[r] = a.w1 + size_t(row0 + r) * rb;
        float acc[R][M], part[R][M];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int m = 0; m < M; ++m) acc[r][m] = part[r][m] = 0.0f;
        constexpr int blocks = kqkv / 32;
        constexpr int chain_blocks = blocks / kpar_sg;
        for (int s = 0; s < kpar_sg; ++s) {
            for (int j0 = 0; j0 < chain_blocks; j0 += CHUNK_BLOCKS) {
                stage<true>(it, a.x, s + j0 * kpar_sg);
                for (int cb = 0; cb < CHUNK_BLOCKS && j0 + cb < chain_blocks; ++cb) {
                    const int b = s + (j0 + cb) * kpar_sg;
                    float d[R], w0[R], w1[R];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint8_t* blk = rows[r] + size_t(b) * 34;
                        d[r] = f16_bits_to_f32(rd_u16(blk));
                        w0[r] = static_cast<float>(static_cast<int8_t>(blk[2 + lane]));
                        w1[r] = static_cast<float>(static_cast<int8_t>(blk[2 + lane + 16]));
                    }
#pragma unroll
                    for (int m = 0; m < M; ++m) {
                        const sycl::float2 xv = slm[m * CHUNK_F2 + cb * q8_sg + lane];
#pragma unroll
                        for (int r = 0; r < R; ++r)
                            acc[r][m] = mac(acc[r][m], d[r], w0[r] * xv[0] + w1[r] * xv[1]);
                    }
                }
                if (s + 1 < kpar_sg || j0 + CHUNK_BLOCKS < chain_blocks)
                    it.barrier(sycl::access::fence_space::local_space);
            }
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const float p = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>());
                    part[r][m] = lane == s ? p : part[r][m];
                    acc[r][m] = 0.0f;
                }
        }
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float total = kpar_finish(sg, part[r][m]);
                if (lane == 0) a.y1[size_t(m) * nkv + row0 + r] = total;
            }
    }

    void run_normal(sycl::nd_item<1> it, int block) const {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id();
        const int wg_row0 = block * (WG_SG * R);
        const int row0 = wg_row0 + int(sg.get_group_linear_id()) * R;
        const size_t rb = row_bytes(a.K);
        const uint8_t* rows[NA][R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            rows[0][r] = a.w0 + size_t(row0 + r) * rb;
            if constexpr (NA == 2) rows[1][r] = a.w1 + size_t(row0 + r) * rb;
        }
        const float* xb = a.x;
        if constexpr (FAM == 3) xb += size_t(wg_row0 / woa_n) * woa_k;
        float acc[NA][R][M]{};
        const int blocks = a.K / 32;
        for (int b0 = 0; b0 < blocks; b0 += CHUNK_BLOCKS) {
            stage<false>(it, xb, b0);
            for (int cb = 0; cb < CHUNK_BLOCKS; ++cb) {
                const int b = b0 + cb;
                const size_t boff = size_t(b) * 34;
                float d[NA][R], w0[NA][R], w1[NA][R];
#pragma unroll
                for (int n = 0; n < NA; ++n)
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint8_t* blk = rows[n][r] + boff;
                        d[n][r] = f16_bits_to_f32(rd_u16(blk));
                        const uint16_t qpair = rd_u16(blk + 2 + lane * 2);
                        w0[n][r] = static_cast<float>(static_cast<int8_t>(qpair & 0xffu));
                        w1[n][r] = static_cast<float>(static_cast<int8_t>(qpair >> 8));
                    }
#pragma unroll
                for (int m = 0; m < M; ++m) {
                    const sycl::float2 xv = slm[m * CHUNK_F2 + cb * q8_sg + lane];
#pragma unroll
                    for (int n = 0; n < NA; ++n)
#pragma unroll
                        for (int r = 0; r < R; ++r)
                            acc[n][r][m] = mac(acc[n][r][m], d[n][r], w0[n][r] * xv[0] + w1[n][r] * xv[1]);
                }
            }
            if (b0 + CHUNK_BLOCKS < blocks) it.barrier(sycl::access::fence_space::local_space);
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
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
            if (lane < R) {
                float v = mine[0];
                if constexpr (FAM == 2) {
                    const float gg = sycl::fmin(mine[0], a.limit);
                    const float uu = sycl::fmax(-a.limit, sycl::fmin(mine[1], a.limit));
                    v = (gg / (1.0f + sycl::exp(-gg))) * uu;
                }
                a.y0[size_t(m) * size_t(a.y_pitch) + row0 + lane] = v;
            }
        }
    }

    void operator()(sycl::nd_item<1> it) const {
        const int block = int(it.get_group(0));
        if constexpr (FAM == 1) {
            if (block >= Q_BLOCKS) {
                run_kpar(it, block - Q_BLOCKS);
                return;
            }
        }
        run_normal(it, block);
    }
};

template<int FAM, int M, int R, int WG_SG>
inline void submit_w22k_slm(sycl::queue& q, const W22kSlmArgs& a) {
    using Kernel = Dsv41LosslessQ8SlmDecodeKernel<FAM, M, R, WG_SG>;
    const int rows = FAM == 1 ? nq + nkv : FAM == 3 ? woa_y_pitch : a.N;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::float2, 1> slm(size_t(Kernel::STAGE_F2), h);
        h.parallel_for(sycl::nd_range<1>(size_t(rows / R) * q8_sg, size_t(Kernel::WG)), Kernel{a, slm});
    });
}
#endif
} // namespace detail

#ifndef B70_SHARED_HOST_ONLY
[[nodiscard]] inline bool try_launch_dsv41_lossless_multirow_q8_0(
    sycl::queue& q, const void* w, const float* x, float* out, int M, int N, int K, int R = 0,
    const Dsv41Plan& plan = Dsv41Plan{}) {
    if (R == 0) {
        const auto c = detail::q8_w22k_multi_cfg(N, K, M, detail::w22k_env_enabled(plan));
        if (c.r != 0 && N % (c.wg_sg * c.r) == 0 &&
            detail::valid_multi_io(q.is_in_order(), w, x, out, M, N, K, c.r)) {
#ifdef B70_XE_LPG
            return false;
#else
            bool dispatched = false;
            detail::with_rows(M, [&](auto rows) {
                constexpr int m = decltype(rows)::value;
                if constexpr (m <= 6) {
                    constexpr int wg = m == 5 ? 32 : 16;   // q8_w22k_multi_cfg: {32, 2} at M = 5, else {16, 2}
                    if (c.wg_sg != wg || c.r != 2) return;
                    detail::submit_w22k_slm<0, m, 2, wg>(q, {static_cast<const uint8_t*>(w), nullptr, x, out,
                                                             nullptr, N, K, K, N, 0.0f});
                    dispatched = true;
                }
            });
            if (dispatched) return true;
#endif
        }
        R = detail::q8_mr_cfg(N, K, M);
    }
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
    float* out_qa, float* out_kv, int M, int R = 0, const Dsv41Plan& plan = Dsv41Plan{}) {
    if (R == 0) {
        const auto c = detail::q8_w22k_dual_cfg(M, detail::w22k_env_enabled(plan));
        if (c.r != 0 && detail::nq % (c.wg_sg * c.r) == 0 && detail::nkv % (c.wg_sg * c.r) == 0 &&
            detail::valid_dual_io(q.is_in_order(), wq_a, wkv, x, out_qa, out_kv, M, c.r)) {
#ifdef B70_XE_LPG
            return false;
#else
            if (M == 8) {
                detail::submit_w22k_slm<1, 8, 1, 32>(q, {static_cast<const uint8_t*>(wq_a),
                    static_cast<const uint8_t*>(wkv), x, out_qa, out_kv, detail::nq, detail::kqkv,
                    detail::kqkv, detail::nq, 0.0f});
                return true;
            }
#endif
        }
        R = detail::q8_dual_cfg(M);
    }
    if (!detail::valid_dual_io(q.is_in_order(), wq_a, wkv, x, out_qa, out_kv, M, R)) return false;
#ifdef B70_XE_LPG
    return false;
#else
    detail::with_rows(M, [&](auto rows) {
        constexpr int m = decltype(rows)::value;
        auto launch = [&]<int r>() {
            using Kernel = detail::Dsv41LosslessQ8DualQkvKernel<m, r>;
            q.parallel_for(sycl::nd_range<1>(size_t(Kernel::groups) * detail::wg_sg * q8_sg,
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
    sycl::queue& q, const void* weights, const float* attn, float* cat, int M,
    const Dsv41Plan& plan = Dsv41Plan{}) {
    if (detail::valid_woa_io(q.is_in_order(), weights, attn, cat, M)) {
        const auto c = detail::q8_w22k_woa_cfg(M, detail::w22k_env_enabled(plan));
        if (c.r != 0 && detail::woa_n % (c.wg_sg * c.r) == 0) {
#ifdef B70_XE_LPG
            return false;
#else
            if (M == 5) {
                detail::submit_w22k_slm<3, 5, 4, 32>(q, {static_cast<const uint8_t*>(weights), nullptr, attn, cat,
                    nullptr, detail::woa_y_pitch, detail::woa_k, detail::woa_x_pitch, detail::woa_y_pitch, 0.0f});
                return true;
            }
            if (M == 6) {
                detail::submit_w22k_slm<3, 6, 4, 32>(q, {static_cast<const uint8_t*>(weights), nullptr, attn, cat,
                    nullptr, detail::woa_y_pitch, detail::woa_k, detail::woa_x_pitch, detail::woa_y_pitch, 0.0f});
                return true;
            }
            if (M == 8) {
                detail::submit_w22k_slm<3, 8, 2, 32>(q, {static_cast<const uint8_t*>(weights), nullptr, attn, cat,
                    nullptr, detail::woa_y_pitch, detail::woa_k, detail::woa_x_pitch, detail::woa_y_pitch, 0.0f});
                return true;
            }
#endif
        }
    } else {
        return false;
    }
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

// ---------------------------------------------------------------------------
// Wave-21Y Track A. Single-launch M > 8 prefill for the four Q8_0 families.
//
// Every (row, token) output keeps the M = 1 arithmetic above exactly: lane l owns
// k = 32 b + 2 l, 2 l + 1 of every block b, accumulates b = 0 .. K/32 - 1 in order
// with acc = mac(acc, d, w0 * x0 + w1 * x1), then one sub-group reduce + 0.0f
// (DualShexp keeps its clamp/SwiGLU expression). A work-group owns wg_sg * R rows
// x MT tokens. Its X tile is staged through double-buffered SLM (MT * KC floats per
// stage); the next stage is loaded into registers before the current one is used,
// so there is one barrier per KC-float chunk. Work-groups are swizzled in bands of
// `band` row blocks so every token tile of a row block runs close together and the
// band's weights are re-read from L3, not DRAM. Tokens >= M are zero-staged and
// never stored. The M <= 8 launchers above are unchanged.
// ---------------------------------------------------------------------------
namespace pf {
inline constexpr int max_m = 1 << 16;
inline constexpr int multi = 0, dual_qkv = 1, shexp = 2, woa = 3;
} // namespace pf

namespace detail {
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
    const PfBuf b[] = {{w, weight_bytes(N, K), 2}, {x, pf_rows_bytes(M, K), 64}, {out, pf_rows_bytes(M, N), 64}};
    return pf_valid_bufs(b);
}

// Wave-21Z: wq_a (1280 x 5120) is prefill-only. supported_shape (the M <= 8 decode
// contract and valid_pf_multi_io) stays without it: M = 1 runs wq_a on the graph's
// GemvMRKernel<GGML_Q8_0> path, whose per-row chain the multi prefill kernel keeps.
inline constexpr bool supported_pf_wq_a_shape(int N, int K) noexcept { return N == nq && K == kqkv; }

inline bool valid_pf_wq_a_io(bool in_order, const void* w, const void* x, const void* out, int M) noexcept {
    if (!pf_m_ok(in_order, M)) return false;
    const PfBuf b[] = {{w, weight_bytes(nq, kqkv), 2}, {x, pf_rows_bytes(M, kqkv), 64}, {out, pf_rows_bytes(M, nq), 64}};
    return pf_valid_bufs(b);
}

inline bool valid_pf_dual_qkv_io(bool in_order, const void* wq, const void* wkv, const void* x,
                                 const void* out_q, const void* out_kv, int M) noexcept {
    if (!pf_m_ok(in_order, M)) return false;
    const PfBuf b[] = {{wq, weight_bytes(nq, kqkv), 2}, {wkv, weight_bytes(nkv, kqkv), 2},
                       {x, pf_rows_bytes(M, kqkv), 64}, {out_q, pf_rows_bytes(M, nq), 64},
                       {out_kv, pf_rows_bytes(M, nkv), 64}};
    return pf_valid_bufs(b);
}

inline bool valid_pf_shexp_io(bool in_order, const void* gate, const void* up, const void* x,
                              const void* out, float limit, int M, int FF, int K) noexcept {
    if (!pf_m_ok(in_order, M) || FF != ff || K != kqkv || !(limit > 0.0f) || !std::isfinite(limit))
        return false;
    const PfBuf b[] = {{gate, weight_bytes(ff, kqkv), 2}, {up, weight_bytes(ff, kqkv), 2},
                       {x, pf_rows_bytes(M, kqkv), 64}, {out, pf_rows_bytes(M, ff), 64}};
    return pf_valid_bufs(b);
}

inline bool valid_pf_woa_io(bool in_order, const void* weights, const void* attn, const void* cat,
                            int M) noexcept {
    if (!pf_m_ok(in_order, M)) return false;
    const PfBuf b[] = {{weights, size_t(woa_y_pitch) * row_bytes(woa_k), 2},
                       {attn, pf_rows_bytes(M, woa_x_pitch), 64}, {cat, pf_rows_bytes(M, woa_y_pitch), 64}};
    return pf_valid_bufs(b);
}

// Launch geometry shared by the launchers and the host tests.
// Wave-22H Track B: WG_SG=16 (256 work-items) across all 4 Q8_0 prefill families
// (KC=64 8 KiB SLM on woa & dual_shexp; KC=128 on multi & dual_qkv, fixing dual_qkv spill=1536).
struct PfCfg {
    int mt, r, kc, band, wgsg;
};
inline constexpr PfCfg pf_cfg(int family) noexcept {
    return family == pf::shexp ? PfCfg{16, 2, 64, 16, 16}
         : family == pf::woa   ? PfCfg{16, 4, 64, 16, 16}
                               : PfCfg{16, 4, 128, 16, 16};
}
// Per-M Wave-22K prefill policy. KC=128 measured 0.9383x..1.0171x (run 1)
// and 0.9377x..1.0037x (run 2), so every size retains pf_cfg exactly.
inline constexpr PfCfg pf_w22k_cfg(int family, int M, bool enabled = true) noexcept {
    (void)M; (void)enabled;
    return pf_cfg(family);
}
inline constexpr int pf_rows(int family, int N) noexcept {
    return family == pf::dual_qkv ? nq + nkv : family == pf::shexp ? ff : family == pf::woa ? woa_y_pitch : N;
}
// Wave-22F: dual QKV wkv work-groups hold pf_kv_r rows per sub-group (wgsg * pf_kv_r rows).
inline constexpr int pf_kv_r = 2;
inline constexpr int pf_row_blocks(int family, int N, PfCfg c) noexcept {
    return family == pf::dual_qkv ? nq / (c.wgsg * c.r) + nkv / (c.wgsg * pf_kv_r) : pf_rows(family, N) / (c.wgsg * c.r);
}
inline constexpr bool pf_geometry_ok(int family, int N, int K, PfCfg c) noexcept {
    const int rows = pf_rows(family, N);
    const int wg = c.wgsg * q8_sg;
    return c.mt > 0 && c.r > 0 && (c.wgsg == 8 || c.wgsg == 16) && c.kc >= 32 && c.kc % 32 == 0 &&
           c.band > 0 && K > 0 && K % c.kc == 0 && rows % (c.wgsg * c.r) == 0 &&
           (family != pf::dual_qkv || nq % (c.wgsg * c.r) == 0) &&
           (family != pf::woa || woa_n % (c.wgsg * c.r) == 0) &&
           (family != pf::dual_qkv || (nkv % (c.wgsg * pf_kv_r) == 0 && (K / 32) % kpar_sg == 0 &&
                                       (K / 32 / kpar_sg) % (c.kc / 32) == 0 && (c.mt * c.kc / 8) >= 1)) &&
           (c.mt * c.kc / 4) % wg == 0 && 2 * c.mt * c.kc * sizeof(float) <= 32768;
}
static_assert(pf_geometry_ok(pf::multi, nq_b, kq_b, pf_cfg(pf::multi)));
static_assert(pf_geometry_ok(pf::multi, no_b, ko_b, pf_cfg(pf::multi)));
static_assert(pf_geometry_ok(pf::multi, nsh, ksh, pf_cfg(pf::multi)));
static_assert(pf_geometry_ok(pf::multi, nq, kqkv, pf_cfg(pf::multi)));  // wq_a: same kernel instantiation
static_assert(pf_geometry_ok(pf::dual_qkv, 0, kqkv, pf_cfg(pf::dual_qkv)));
static_assert(pf_geometry_ok(pf::shexp, 0, kqkv, pf_cfg(pf::shexp)));
static_assert(pf_geometry_ok(pf::woa, 0, woa_k, pf_cfg(pf::woa)));

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
struct PfArgs {
    const uint8_t* w0;  // multi W, wq_a, gate or wo_a
    const uint8_t* w1;  // wkv or up (else null)
    const float* x;
    float* y0;          // out, qa, sh_a or cat
    float* y1;          // kv_raw (else null)
    int M, N, K;
    float limit;
};

template<int FAM, int MT, int R, int KC, int WG_SG = 16>
struct Dsv41LosslessQ8PrefillKernel {
    static constexpr int NA = FAM == pf::shexp ? 2 : 1;  // accumulators per (row, token)
    static constexpr int WG = WG_SG * q8_sg;
    static constexpr int WG_ROWS = WG_SG * R;
    static constexpr int STAGE_F2 = MT * KC / 2;
    static constexpr int PER = MT * KC / 4 / WG;
    static_assert(q8_sg == 16 && (WG_SG == 8 || WG_SG == 16) && R >= 1 && R <= 4 && MT >= 1 && KC % 32 == 0 &&
                  PER >= 1 && PER * WG * 4 == MT * KC && 2 * MT * KC * sizeof(float) <= 32768);

    PfArgs a;
    int x_stride, y_pitch;
    uint32_t mtiles, band, rbs;
    sycl::local_accessor<sycl::float2, 1> slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag tag) const { return kernel_properties(tag); }

    void load_stage(int lid, const float* xb, int m0, int k0, sycl::float4 (&v)[PER]) const {
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            const int e = lid + i * WG;
            const int t = e / (KC / 4), c4 = e % (KC / 4);
            v[i] = m0 + t < a.M
                ? *reinterpret_cast<const sycl::float4*>(xb + size_t(m0 + t) * size_t(x_stride) + size_t(k0 + c4 * 4))
                : sycl::float4(0.0f);
        }
    }

    void store_stage(int lid, int buf, const sycl::float4 (&v)[PER]) const {
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            const int e = lid + i * WG;
            const int o = buf * STAGE_F2 + (e / (KC / 4)) * (KC / 2) + (e % (KC / 4)) * 2;
            slm[o] = sycl::float2(v[i].x(), v[i].y());
            slm[o + 1] = sycl::float2(v[i].z(), v[i].w());
        }
    }

    // ---- Wave-22F dual QKV wkv rows: launch_gemv_kpar_typed<GGML_Q8_0, 8, M>'s arithmetic. ----
    // K runs chain-major: chain s = 0..7 covers blocks s, s + 8, ..., in increasing order, CPC
    // chunks of KC / 32 blocks each, so one accumulator per (row, token) is live; at the end of
    // a chain its sub-group sum goes to lane s of part[][], which (lanes 8..15 = +0.0f) is
    // gemv_kpar's final vector. The stage keeps float2(x[32 b + l], x[32 b + l + 16]) at lane l.
    static constexpr int RK = pf_kv_r;
    static constexpr int Q_BLOCKS = nq / WG_ROWS;
    static constexpr int CPC = (kqkv / 32 / kpar_sg) / (KC / 32);
    static constexpr int KV_ITEMS = MT * KC / 8;
    static constexpr int KV_ACTIVE = WG < KV_ITEMS ? WG : KV_ITEMS;
    static constexpr int PER2 = (KV_ITEMS + WG - 1) / WG;
    static_assert(FAM != pf::dual_qkv ||
                  (nq % WG_ROWS == 0 && nkv % (WG_SG * RK) == 0 &&
                   CPC * (KC / 32) * kpar_sg == kqkv / 32 && PER2 >= 1 &&
                   PER2 * WG >= KV_ITEMS && (PER2 - 1) * WG < KV_ITEMS));

    static constexpr int kv_block(int s, int j, int ib) { return s + kpar_sg * (j * (KC / 32) + ib); }

    void load_stage_kv(int lid, int m0, int s, int j, sycl::float4 (&lo)[PER2], sycl::float4 (&hi)[PER2]) const {
        if (lid >= KV_ACTIVE) return;
#pragma unroll
        for (int i = 0; i < PER2; ++i) {
            const int e = lid + i * WG;
            if (e >= KV_ITEMS) break;
            const int t = e / (KC / 8), ib = (e % (KC / 8)) / 4, q4 = e % 4;
            const float* p = a.x + size_t(m0 + t) * size_t(x_stride) + size_t(kv_block(s, j, ib)) * 32 + q4 * 4;
            const bool live = m0 + t < a.M;
            lo[i] = live ? *reinterpret_cast<const sycl::float4*>(p) : sycl::float4(0.0f);
            hi[i] = live ? *reinterpret_cast<const sycl::float4*>(p + 16) : sycl::float4(0.0f);
        }
    }

    void store_stage_kv(int lid, int buf, const sycl::float4 (&lo)[PER2], const sycl::float4 (&hi)[PER2]) const {
        if (lid >= KV_ACTIVE) return;
#pragma unroll
        for (int i = 0; i < PER2; ++i) {
            const int e = lid + i * WG;
            if (e >= KV_ITEMS) break;
            const int o = buf * STAGE_F2 + (e / (KC / 8)) * (KC / 2) + ((e % (KC / 8)) / 4) * 16 + (e % 4) * 4;
            slm[o] = sycl::float2(lo[i].x(), hi[i].x());
            slm[o + 1] = sycl::float2(lo[i].y(), hi[i].y());
            slm[o + 2] = sycl::float2(lo[i].z(), hi[i].z());
            slm[o + 3] = sycl::float2(lo[i].w(), hi[i].w());
        }
    }

    void run_kv(sycl::nd_item<1> it, int kv_wg_block, int m0) const {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id();
        const int lid = it.get_local_linear_id();
        const int row0 = kv_wg_block * (WG_SG * RK) + int(sg.get_group_linear_id()) * RK;
        constexpr size_t rb = row_bytes(kqkv);
        const uint8_t* rows[RK];
#pragma unroll
        for (int r = 0; r < RK; ++r) rows[r] = a.w1 + size_t(row0 + r) * rb;
        float acc[RK][MT], part[RK][MT];
#pragma unroll
        for (int r = 0; r < RK; ++r)
#pragma unroll
            for (int m = 0; m < MT; ++m) acc[r][m] = part[r][m] = 0.0f;

        sycl::float4 lo[PER2], hi[PER2];
        load_stage_kv(lid, m0, 0, 0, lo, hi);
        store_stage_kv(lid, 0, lo, hi);
        it.barrier(sycl::access::fence_space::local_space);
        int c = 0;
        for (int s = 0; s < kpar_sg; ++s) {
            for (int j = 0; j < CPC; ++j, ++c) {
                const bool more = c + 1 < kpar_sg * CPC;
                if (more) load_stage_kv(lid, m0, j + 1 < CPC ? s : s + 1, j + 1 < CPC ? j + 1 : 0, lo, hi);
                const int sbase = (c & 1) * STAGE_F2 + lane;
                for (int ib = 0; ib < KC / 32; ++ib) {
                    const size_t boff = size_t(kv_block(s, j, ib)) * 34;
                    float d[RK], w0[RK], w1[RK];
#pragma unroll
                    for (int r = 0; r < RK; ++r) {
                        const uint8_t* blk = rows[r] + boff;
                        d[r] = f16_bits_to_f32(rd_u16(blk));
                        w0[r] = static_cast<float>(static_cast<int8_t>(blk[2 + lane]));
                        w1[r] = static_cast<float>(static_cast<int8_t>(blk[2 + lane + 16]));
                    }
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        const sycl::float2 xv = slm[sbase + m * (KC / 2) + ib * 16];
#pragma unroll
                        for (int r = 0; r < RK; ++r)
                            acc[r][m] = mac(acc[r][m], d[r], w0[r] * xv[0] + w1[r] * xv[1]);
                    }
                }
                if (more) store_stage_kv(lid, (c + 1) & 1, lo, hi);
                it.barrier(sycl::access::fence_space::local_space);
            }
#pragma unroll
            for (int r = 0; r < RK; ++r)
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const float p = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>());
                    part[r][m] = lane == s ? p : part[r][m];
                    acc[r][m] = 0.0f;
                }
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            float mine = 0.0f;
#pragma unroll
            for (int r = 0; r < RK; ++r) {
                const float total = kpar_finish(sg, part[r][m]);
                mine = lane == r ? total : mine;
            }
            const int tok = m0 + m;
            if (lane < RK && tok < a.M) a.y1[size_t(tok) * nkv + (row0 + lane)] = mine;
        }
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id();
        const int lid = it.get_local_linear_id();
        const uint32_t g = it.get_group(0), span = band * mtiles, grp = g / span;
        const uint32_t first = grp * band, width = sycl::min(band, rbs - first), within = g - grp * span;
        const int m0 = int(within / width) * MT;
        if constexpr (FAM == pf::dual_qkv) {
            const int blk = int(first + within % width);
            if (blk >= Q_BLOCKS) {  // work-group uniform
                run_kv(it, blk - Q_BLOCKS, m0);
                return;
            }
        }
        const int wg_row0 = int(first + within % width) * WG_ROWS;
        const int row0 = wg_row0 + int(sg.get_group_linear_id()) * R;
        const float* xb = a.x;
        if constexpr (FAM == pf::woa) xb += size_t(wg_row0 / woa_n) * woa_k;
        const size_t rb = row_bytes(a.K);
        const uint8_t* rows[NA][R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            if constexpr (FAM == pf::dual_qkv)
                rows[0][r] = row < nq ? a.w0 + size_t(row) * rb : a.w1 + size_t(row - nq) * rb;
            else
                rows[0][r] = a.w0 + size_t(row) * rb;
            if constexpr (NA == 2) rows[1][r] = a.w1 + size_t(row) * rb;
        }
        float acc[NA][R][MT];
#pragma unroll
        for (int n = 0; n < NA; ++n)
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int m = 0; m < MT; ++m) acc[n][r][m] = 0.0f;

        const int chunks = a.K / KC;
        sycl::float4 pre[PER];
        load_stage(lid, xb, m0, 0, pre);
        store_stage(lid, 0, pre);
        it.barrier(sycl::access::fence_space::local_space);
        for (int c = 0; c < chunks; ++c) {
            const bool more = c + 1 < chunks;
            if (more) load_stage(lid, xb, m0, (c + 1) * KC, pre);
            const int sbase = (c & 1) * STAGE_F2 + lane;
            for (int bb = 0; bb < KC / 32; ++bb) {
                const size_t boff = size_t(c * (KC / 32) + bb) * 34;
                float d[NA][R], w0[NA][R], w1[NA][R];
#pragma unroll
                for (int n = 0; n < NA; ++n) {
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        const uint8_t* blk = rows[n][r] + boff;
                        d[n][r] = f16_bits_to_f32(rd_u16(blk));
                        const uint16_t qpair = rd_u16(blk + 2 + lane * 2);
                        w0[n][r] = static_cast<float>(static_cast<int8_t>(qpair & 0xffu));
                        w1[n][r] = static_cast<float>(static_cast<int8_t>(qpair >> 8));
                    }
                }
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    const sycl::float2 xv = slm[sbase + m * (KC / 2) + bb * 16];
#pragma unroll
                    for (int n = 0; n < NA; ++n)
#pragma unroll
                        for (int r = 0; r < R; ++r)
                            acc[n][r][m] = mac(acc[n][r][m], d[n][r], w0[n][r] * xv[0] + w1[n][r] * xv[1]);
                }
            }
            if (more) store_stage(lid, (c + 1) & 1, pre);
            it.barrier(sycl::access::fence_space::local_space);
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
                const float uu = sycl::fmax(-a.limit, sycl::fmin(mine[1], a.limit));
                v = (gg / (1.0f + sycl::exp(-gg))) * uu;
            }
            const int tok = m0 + m;
            if (lane < R && tok < a.M) {
                const int row = row0 + lane;
                if constexpr (FAM == pf::dual_qkv) {
                    if (row0 < nq) a.y0[size_t(tok) * nq + row] = v;
                    else a.y1[size_t(tok) * nkv + (row - nq)] = v;
                } else {
                    a.y0[size_t(tok) * size_t(y_pitch) + row] = v;
                }
            }
        }
    }
};

template<int FAM, int MT, int R, int KC, int WG_SG>
inline void submit_prefill(sycl::queue& q, const PfArgs& a, int band) {
    using Kernel = Dsv41LosslessQ8PrefillKernel<FAM, MT, R, KC, WG_SG>;
    const uint32_t rbs = uint32_t(pf_row_blocks(FAM, a.N, PfCfg{MT, R, KC, band, WG_SG}));
    const uint32_t mtiles = uint32_t((a.M + MT - 1) / MT);
    const uint32_t bnd = uint32_t(band < 1 ? 1 : band) > rbs ? rbs : uint32_t(band < 1 ? 1 : band);
    const int x_stride = FAM == pf::woa ? woa_x_pitch : a.K;
    const int y_pitch = FAM == pf::woa ? woa_y_pitch : FAM == pf::shexp ? ff : a.N;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::float2, 1> slm(size_t(2 * Kernel::STAGE_F2), h);
        h.parallel_for(sycl::nd_range<1>(size_t(rbs) * mtiles * Kernel::WG, Kernel::WG),
                       Kernel{a, x_stride, y_pitch, mtiles, bnd, rbs, slm});
    });
}

template<int FAM>
inline void submit_prefill_default(sycl::queue& q, const PfArgs& a) {
    constexpr PfCfg c = pf_cfg(FAM);
    submit_prefill<FAM, c.mt, c.r, c.kc, c.wgsg>(q, a, c.band);
}
#endif
} // namespace detail

#ifndef B70_SHARED_HOST_ONLY
// M > 8 only; a false return means nothing was submitted.
[[nodiscard]] inline bool try_launch_dsv41_lossless_prefill_multirow_q8_0(
    sycl::queue& q, const void* w, const float* x, float* out, int M, int N, int K) {
    if (!detail::valid_pf_multi_io(q.is_in_order(), w, x, out, M, N, K) ||
        !detail::pf_geometry_ok(pf::multi, N, K, detail::pf_cfg(pf::multi))) return false;
#ifdef B70_XE_LPG
    return false;
#else
    detail::submit_prefill_default<pf::multi>(
        q, {static_cast<const uint8_t*>(w), nullptr, x, out, nullptr, M, N, K, 0.0f});
    return true;
#endif
}

// wq_a (N = 1280, K = 5120) on the multi prefill kernel (same instantiation as wq_b / wo_b /
// sh_down). M > 8 only; a false return means nothing was submitted.
[[nodiscard]] inline bool try_launch_dsv41_lossless_prefill_wq_a_q8_0(
    sycl::queue& q, const void* w, const float* x, float* out, int M) {
    if (!detail::valid_pf_wq_a_io(q.is_in_order(), w, x, out, M) ||
        !detail::pf_geometry_ok(pf::multi, detail::nq, detail::kqkv, detail::pf_cfg(pf::multi))) return false;
#ifdef B70_XE_LPG
    return false;
#else
    detail::submit_prefill_default<pf::multi>(
        q, {static_cast<const uint8_t*>(w), nullptr, x, out, nullptr, M, detail::nq, detail::kqkv, 0.0f});
    return true;
#endif
}

[[nodiscard]] inline bool try_launch_dsv41_lossless_prefill_strided_woa_q8_0(
    sycl::queue& q, const void* weights, const float* attn, float* cat, int M) {
    if (!detail::valid_pf_woa_io(q.is_in_order(), weights, attn, cat, M)) return false;
#ifdef B70_XE_LPG
    return false;
#else
    detail::submit_prefill_default<pf::woa>(
        q, {static_cast<const uint8_t*>(weights), nullptr, attn, cat, nullptr, M, detail::woa_y_pitch,
            detail::woa_k, 0.0f});
    return true;
#endif
}

[[nodiscard]] inline bool try_launch_dsv41_lossless_prefill_dual_shexp_q8_0(
    sycl::queue& q, const void* gate, const void* up, const float* x, float* out, float limit,
    int M, int FF, int K) {
    if (!detail::valid_pf_shexp_io(q.is_in_order(), gate, up, x, out, limit, M, FF, K)) return false;
#ifdef B70_XE_LPG
    return false;
#else
    detail::submit_prefill_default<pf::shexp>(
        q, {static_cast<const uint8_t*>(gate), static_cast<const uint8_t*>(up), x, out, nullptr, M,
            detail::ff, detail::kqkv, limit});
    return true;
#endif
}

[[nodiscard]] inline bool try_launch_dsv41_lossless_prefill_dual_qkv_q8_0(
    sycl::queue& q, const void* wq_a, const void* wkv, const float* x, float* out_qa, float* out_kv, int M) {
    if (!detail::valid_pf_dual_qkv_io(q.is_in_order(), wq_a, wkv, x, out_qa, out_kv, M)) return false;
#ifdef B70_XE_LPG
    return false;
#else
    detail::submit_prefill_default<pf::dual_qkv>(
        q, {static_cast<const uint8_t*>(wq_a), static_cast<const uint8_t*>(wkv), x, out_qa, out_kv, M,
            detail::nq + detail::nkv, detail::kqkv, 0.0f});
    return true;
#endif
}
#endif
} // namespace b70::dsv41_lossless_q8_0
