#pragma once
// Wave-21R. Exact-order raw GGUF Q6_K fused decode for DeepSeek V4.1.
// Deliberately independent of xe2_gemv.hpp: every row retains its R=1 chain.
#include "ggml_types.hpp"
#include "dsv41_plan_types.hpp"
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
// Wave-30C: the head's vocabulary rows on one of six cards (peers, owner). Rows are independent, so same bits.
inline constexpr int no_head_peer = 21504, no_head_owner = 21760;
inline constexpr int n_engram = 25600, k_engram = 6144;
inline constexpr int groups = 8, woa_n = 1024, woa_k = 4096;
inline constexpr int woa_x_pitch = groups * woa_k, woa_y_pitch = groups * woa_n;
inline constexpr int wg_sg = 8;

inline constexpr size_t row_bytes(int K) noexcept { return size_t(K / 256) * 210; }
inline constexpr size_t weight_bytes(int N, int K) noexcept { return size_t(N) * row_bytes(K); }
inline constexpr bool is_head_shape(int N, int K) noexcept {
    return (N == no_head || N == no_head_peer || N == no_head_owner) && K == ko_head;
}
inline constexpr bool supported_shape(int N, int K) noexcept {
    return (N == nq_b && K == kq_b) || (N == no_b && K == ko_b) ||
           is_head_shape(N, K) || (N == n_engram && K == k_engram);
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
    if (is_head_shape(N, K)) return (M >= 5 && M <= 7) ? 2 : 0;
    return 0;
}
inline constexpr int q6k_dual_cfg(int M) noexcept { return M >= 1 && M <= 8 ? 1 : 0; }

// Wave-22J: SLM-staged superblock Q6_K decode configurations that cleared >=1.05x
// in both independent Card-5 cold-DRAM ABBA processes (zero spill, zero PTMB).
struct W22jDecCfg {
    int wg_sg;
    int r;
};
inline constexpr W22jDecCfg q6k_w22j_multi_cfg(int N, int K, int M, bool enabled = true) noexcept {
    (void)N; (void)K; (void)M; (void)enabled;
    return {0, 0};  // wq_b M=8 measured 1.0129x/1.0255x on Card 5 (< 1.05x gate); keep MultiRow<8,2>.
}
inline constexpr W22jDecCfg q6k_w22j_dual_cfg(int M, bool enabled = true) noexcept {
    if (!enabled) return {0, 0};
    if (M == 8) return {32, 1};
    return {0, 0};
}
inline constexpr W22jDecCfg q6k_w22j_woa_cfg(int M, bool enabled = true) noexcept {
    if (!enabled) return {0, 0};
    switch (M) {
        case 2: return {8, 4};
        case 4: return {16, 4};
        case 6: return {32, 4};
        case 8: return {32, 2};
        default: return {0, 0};
    }
}
inline bool dec_w22j_env_enabled(const Dsv41Plan& plan = Dsv41Plan{}) noexcept {
    return plan.lossless_q6k_dec_w22j;
}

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

template<int M, int R, int WG_SG, class SlmBuf>
[[gnu::always_inline]] inline void slm_accumulate_rows(const sycl::nd_item<1>& it, int lane,
                                                       const uint8_t* const (&rows)[R], const float* xb,
                                                       int K, int x_stride, SlmBuf& slm, float (&acc)[R][M]) {
    constexpr int WG = WG_SG * q6k_sg;
    constexpr int STAGE_F4 = M * 64;
    const int lid = it.get_local_linear_id();
    const int q_sel = lane >> 3;
    const int l4 = (lane & 7) * 4;
    const int is = (lane >> 2) & 1;
    const int qh_sh_lo = q_sel * 2;
    const int qh_sh_hi = 4 + q_sel * 2;
    const int sc_idx_lo = q_sel * 2 + is;
    const int sc_idx_hi = 4 + q_sel * 2 + is;
    const int blocks = K / 256;

#pragma nounroll
    for (int b = 0; b < blocks; ++b) {
        for (int e = lid; e < STAGE_F4; e += WG) {
            const int m = e >> 6, c = e & 63;
            slm[e] = *reinterpret_cast<const sycl::float4*>(
                xb + size_t(m) * size_t(x_stride) + size_t(b * 256 + c * 4));
        }
        it.barrier(sycl::access::fence_space::local_space);

        const size_t boff = size_t(b) * 210u;
        float d_r[R];
#pragma unroll
        for (int r = 0; r < R; ++r) d_r[r] = f16_bits_to_f32(rd_u16_a2(rows[r] + boff + 208));

#pragma unroll
        for (int half_i = 0; half_i < 2; ++half_i) {
            float sc_lo[R], sc_hi[R], wl[R][4], wh[R][4];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* blk = rows[r] + boff;
                const int8_t* sc_h = reinterpret_cast<const int8_t*>(blk + 192 + half_i * 8);
                sc_lo[r] = d_r[r] * static_cast<float>(sc_h[sc_idx_lo]);
                sc_hi[r] = d_r[r] * static_cast<float>(sc_h[sc_idx_hi]);
                const uint32_t qlv = rd_u32_a2(blk + half_i * 64 + lane * 4);
                const uint32_t qhv = rd_u32_a2(blk + 128 + half_i * 32 + l4);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    wl[r][j] = static_cast<float>(static_cast<int>(((qlv >> (8 * j)) & 0xFu) |
                        (((qhv >> (8 * j + qh_sh_lo)) & 3u) << 4)) - 32);
                    wh[r][j] = static_cast<float>(static_cast<int>(((qlv >> (8 * j + 4)) & 0xFu) |
                        (((qhv >> (8 * j + qh_sh_hi)) & 3u) << 4)) - 32);
                }
            }
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const sycl::float4 xl = slm[m * 64 + half_i * 32 + lane];
                const sycl::float4 xh = slm[m * 64 + half_i * 32 + lane + 16];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float dl = mac(mac(mac(wl[r][0] * xl.x(), wl[r][1], xl.y()), wl[r][2], xl.z()),
                                         wl[r][3], xl.w());
                    const float dh = mac(mac(mac(wh[r][0] * xh.x(), wh[r][1], xh.y()), wh[r][2], xh.z()),
                                         wh[r][3], xh.w());
                    acc[r][m] = mac(mac(acc[r][m], sc_lo[r], dl), sc_hi[r], dh);
                }
            }
        }
        if (b + 1 < blocks) it.barrier(sycl::access::fence_space::local_space);
    }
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
        if constexpr (M == 8 && R == 4) {
            // Avoid ~25-reg AOT spill on <8, 4> by staging one 256-float superblock/token in 8 KiB SLM.
            auto& slm = *sycl::ext::oneapi::group_local_memory_for_overwrite<sycl::float4[M * 64]>(it.get_group());
            slm_accumulate_rows<M, R, wg_sg>(it, lane, rows, x, K, K, slm, acc);
        } else {
            accumulate_rows(rows, x, K, lane, acc);
        }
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
struct W22jSlmArgs {
    const uint8_t* w0;
    const uint8_t* w1;
    const float* x;
    float* y0;
    float* y1;
    int N, K, x_stride, y_pitch;
};

template<int FAM, int M, int R, int WG_SG>
struct Dsv41LosslessQ6kSlmDecodeKernel {
    static_assert(q6k_sg == 16 && M >= 1 && M <= 8);
    static_assert(R == 1 || R == 2 || R == 4);
    static_assert(WG_SG == 8 || WG_SG == 16 || WG_SG == 32);
    static_assert(FAM == 0 || FAM == 1 || FAM == 3);
    static_assert(FAM != 1 || ((nq + nkv) % (WG_SG * R) == 0 && nq % (WG_SG * R) == 0));
    static_assert(FAM != 3 || woa_n % (WG_SG * R) == 0);
    static_assert(M * 256 * sizeof(float) <= 16384);
    static constexpr int WG = WG_SG * q6k_sg;
    static constexpr int STAGE_F4 = M * 64;

    W22jSlmArgs a;
    sycl::local_accessor<sycl::float4, 1> slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag tag) const { return kernel_properties(tag); }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id();
        const int row0 = (it.get_group(0) * WG_SG + sg.get_group_linear_id()) * R;
        const size_t rb = row_bytes(a.K);
        const uint8_t* rows[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            if constexpr (FAM == 1)
                rows[r] = row < nq ? a.w0 + size_t(row) * rb : a.w1 + size_t(row - nq) * rb;
            else
                rows[r] = a.w0 + size_t(row) * rb;
        }
        const float* xb = a.x;
        if constexpr (FAM == 3) xb += size_t(row0 / woa_n) * woa_k;
        float acc[R][M]{};
        slm_accumulate_rows<M, R, WG_SG>(it, lane, rows, xb, a.K, a.x_stride, slm, acc);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
#pragma unroll
            for (int m = 0; m < M; ++m) {
                const float total = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>()) + 0.0f;
                if (lane == 0) {
                    if constexpr (FAM == 1) {
                        if (row < nq) a.y0[size_t(m) * nq + row] = total;
                        else a.y1[size_t(m) * nkv + row - nq] = total;
                    } else {
                        a.y0[size_t(m) * size_t(a.y_pitch) + row] = total;
                    }
                }
            }
        }
    }
};

template<int FAM, int M, int R, int WG_SG>
inline void submit_w22j_slm(sycl::queue& q, const W22jSlmArgs& a) {
    using Kernel = Dsv41LosslessQ6kSlmDecodeKernel<FAM, M, R, WG_SG>;
    const int rows = FAM == 1 ? (nq + nkv) : (FAM == 3 ? woa_y_pitch : a.N);
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::float4, 1> slm(size_t(Kernel::STAGE_F4), h);
        h.parallel_for(sycl::nd_range<1>(size_t(rows / R) * q6k_sg, size_t(Kernel::WG)), Kernel{a, slm});
    });
}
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
    float* out_qa, float* out_kv, int M, int R = 0, const Dsv41Plan& plan = Dsv41Plan{}) {
    if (R == 0) {
        const auto w22j = detail::q6k_w22j_dual_cfg(M, detail::dec_w22j_env_enabled(plan));
        if (w22j.r != 0 && detail::valid_dual_io(q.is_in_order(), wq_a, wkv, x, out_qa, out_kv, M, w22j.r)) {
#ifdef B70_XE_LPG
            return false;
#else
            // Verified Card-5 KEEP: dual_qkv M=8 WG_SG=32 R=1 (1.1746x / 1.1745x).
            detail::submit_w22j_slm<1, 8, 1, 32>(
                q, {static_cast<const uint8_t*>(wq_a), static_cast<const uint8_t*>(wkv), x, out_qa, out_kv,
                    detail::nq + detail::nkv, detail::kqkv, detail::kqkv, detail::nq});
            return true;
#endif
        }
        R = detail::q6k_dual_cfg(M);
    }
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
    sycl::queue& q, const void* weights, const float* attn, float* cat, int M,
    const Dsv41Plan& plan = Dsv41Plan{}) {
    if (!detail::valid_woa_io(q.is_in_order(), weights, attn, cat, M)) return false;
#ifdef B70_XE_LPG
    (void)plan;
    return false;
#else
    if (detail::dec_w22j_env_enabled(plan)) {
        const detail::W22jSlmArgs args{static_cast<const uint8_t*>(weights), nullptr, attn, cat, nullptr,
                                     detail::woa_y_pitch, detail::woa_k, detail::woa_x_pitch, detail::woa_y_pitch};
        // Verified Card-5 KEEP: woa M=2/4/6/8 (1.073x..1.539x).
        switch (M) {
            case 2: detail::submit_w22j_slm<3, 2, 4, 8>(q, args); return true;
            case 4: detail::submit_w22j_slm<3, 4, 4, 16>(q, args); return true;
            case 6: detail::submit_w22j_slm<3, 6, 4, 32>(q, args); return true;
            case 8: detail::submit_w22j_slm<3, 8, 2, 32>(q, args); return true;
            default: break;
        }
    }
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

// ---------------------------------------------------------------------------
// Wave-21Z Track A. Single-launch M > 8 prefill for the Q6_K families.
//
// Every (row, token) output keeps the M = 1 arithmetic above exactly: for every
// superblock b and half h (in that order) lane l reads x[256 b + 128 h + 32 (l >> 3)
// + 4 (l & 7) .. + 3] and the same + 64, forms the dl / dh mac chains with the same
// unpacked weights and does acc = mac(mac(acc, sc_lo, dl), sc_hi, dh); then one
// sub-group reduce + 0.0f. Each 128-float superblock half is one double-buffered SLM
// stage of MT token rows, so lane l reads its two float4 at stage float4 index l and
// l + 16 of each token row. A work-group owns wg_sg * R rows x MT tokens; the next
// stage is loaded into registers before the current one is used (one barrier per
// half). Work-groups are swizzled in bands of `band` row blocks so a band's weights
// are re-read from L3, not DRAM. Tokens >= M are zero-staged and never stored.
// ---------------------------------------------------------------------------
namespace pf {
inline constexpr int max_m = 512;  // DeepSeek41Graph kMaxChunk
inline constexpr int kc = 128;     // floats per stage = one Q6_K superblock half
inline constexpr int multi = 0, dual_qkv = 1, woa = 3;
} // namespace pf

namespace detail {
// Prefill-only shapes: wq_a (1280 x 5120) runs standalone only when wkv has another type.
inline constexpr bool supported_pf_shape(int N, int K) noexcept {
    return (N == nq_b && K == kq_b) || (N == no_b && K == ko_b) || (N == nq && K == kqkv) ||
           (N == n_engram && K == k_engram);
}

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
    if (!pf_m_ok(in_order, M) || !supported_pf_shape(N, K)) return false;
    const PfBuf b[] = {{w, weight_bytes(N, K), 16}, {x, pf_rows_bytes(M, K), 64}, {out, pf_rows_bytes(M, N), 64}};
    return pf_valid_bufs(b);
}

inline bool valid_pf_dual_qkv_io(bool in_order, const void* wq, const void* wkv, const void* x,
                                 const void* out_q, const void* out_kv, int M) noexcept {
    if (!pf_m_ok(in_order, M)) return false;
    const PfBuf b[] = {{wq, weight_bytes(nq, kqkv), 16}, {wkv, weight_bytes(nkv, kqkv), 16},
                       {x, pf_rows_bytes(M, kqkv), 64}, {out_q, pf_rows_bytes(M, nq), 64},
                       {out_kv, pf_rows_bytes(M, nkv), 64}};
    return pf_valid_bufs(b);
}

inline bool valid_pf_woa_io(bool in_order, const void* weights, const void* attn, const void* cat,
                            int M) noexcept {
    if (!pf_m_ok(in_order, M)) return false;
    const PfBuf b[] = {{weights, weight_bytes(woa_y_pitch, woa_k), 16},
                       {attn, pf_rows_bytes(M, woa_x_pitch), 64}, {cat, pf_rows_bytes(M, woa_y_pitch), 64}};
    return pf_valid_bufs(b);
}

// Launch geometry shared by the launchers and the host tests (measured on Card 4,
// test_dsv41_w21z_lossless_kquant_prefill_gpu).
struct PfCfg {
    int mt, r, band;
};
inline constexpr PfCfg pf_cfg(int family) noexcept {
    (void)family;  // MT = 8, R = 2 keeps 0 GRF spill under IGC 2.43.9 while reusing SLM loads across R
    return PfCfg{8, 2, 16};
}
inline constexpr PfCfg pf_cfg_mt16(int family) noexcept {
    (void)family;
    return PfCfg{16, 2, 16};
}
inline constexpr bool pf_use_mt16(int family, int N, int K, int M) noexcept {
    if (M <= 8 || M > pf::max_m) return false;
    if (family == pf::dual_qkv) return M >= 32;
    if (family == pf::woa) return (M >= 16 && M <= 32) || M >= 128;
    if (family == pf::multi) {
        if (N == nq_b && K == kq_b) return M >= 16;
        if (N == no_b && K == ko_b) return M >= 64;
        if (N == n_engram && K == k_engram) return M >= 32;
    }
    return false;
}
inline bool pf_mt16_env_enabled(const Dsv41Plan& plan = Dsv41Plan{}) noexcept {
    return plan.lossless_q6k_mt16;
}
inline constexpr int pf_rows(int family, int N) noexcept {
    return family == pf::dual_qkv ? nq + nkv : family == pf::woa ? woa_y_pitch : N;
}
inline constexpr bool pf_geometry_ok(int family, int N, int K, PfCfg c, int wgsg = wg_sg) noexcept {
    const int rows = pf_rows(family, N);
    return (wgsg == 8 || wgsg == 16) && c.mt > 0 && c.r > 0 && c.band > 0 && K > 0 && K % 256 == 0 &&
           rows % (wgsg * c.r) == 0 && (family != pf::dual_qkv || nq % (wgsg * c.r) == 0) &&
           (family != pf::woa || woa_n % (wgsg * c.r) == 0) &&
           (c.mt * pf::kc / 4) % (wgsg * q6k_sg) == 0 && 2 * c.mt * pf::kc * sizeof(float) <= 16384;
}
// Wave-22I: WG_SG=16 (256 work-items) on verified Q6_K shapes (wq_a 1280x5120 stays WG_SG=8).
inline constexpr bool pf_wg16_shape_ok(int family, int N, int K) noexcept {
    return (family == pf::dual_qkv && K == kqkv) || (family == pf::woa && K == woa_k) ||
           (family == pf::multi && ((N == nq_b && K == kq_b) || (N == no_b && K == ko_b) ||
                                    (N == n_engram && K == k_engram)));
}
inline bool pf_wg16_env_enabled(const Dsv41Plan& plan = Dsv41Plan{}) noexcept {
    return plan.lossless_kquant_wg16;
}
inline constexpr bool pf_use_wg16(int family, int N, int K, int M, int mt, int r) noexcept {
    (void)mt;
    (void)r;
    return pf_wg16_shape_ok(family, N, K) && M >= 64 && M <= pf::max_m;
}
static_assert(pf_geometry_ok(pf::multi, nq_b, kq_b, pf_cfg(pf::multi)));
static_assert(pf_geometry_ok(pf::multi, no_b, ko_b, pf_cfg(pf::multi)));
static_assert(pf_geometry_ok(pf::multi, nq, kqkv, pf_cfg(pf::multi)));
static_assert(pf_geometry_ok(pf::multi, n_engram, k_engram, pf_cfg(pf::multi)));
static_assert(pf_geometry_ok(pf::dual_qkv, 0, kqkv, pf_cfg(pf::dual_qkv)));
static_assert(pf_geometry_ok(pf::woa, 0, woa_k, pf_cfg(pf::woa)));
static_assert(pf_geometry_ok(pf::multi, no_b, ko_b, pf_cfg_mt16(pf::multi)));
static_assert(pf_geometry_ok(pf::multi, nq_b, kq_b, pf_cfg_mt16(pf::multi)));
static_assert(pf_geometry_ok(pf::multi, n_engram, k_engram, pf_cfg_mt16(pf::multi)));
static_assert(pf_geometry_ok(pf::dual_qkv, 0, kqkv, pf_cfg_mt16(pf::dual_qkv)));
static_assert(pf_geometry_ok(pf::woa, 0, woa_k, pf_cfg_mt16(pf::woa)));
static_assert(pf_geometry_ok(pf::multi, nq_b, kq_b, pf_cfg_mt16(pf::multi), 16));
static_assert(pf_geometry_ok(pf::multi, no_b, ko_b, pf_cfg_mt16(pf::multi), 16));
static_assert(pf_geometry_ok(pf::multi, n_engram, k_engram, pf_cfg_mt16(pf::multi), 16));
static_assert(pf_geometry_ok(pf::dual_qkv, 0, kqkv, pf_cfg_mt16(pf::dual_qkv), 16));
static_assert(pf_geometry_ok(pf::woa, 0, woa_k, pf_cfg_mt16(pf::woa), 16));

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
struct PfArgs {
    const uint8_t* w0;  // multi W, wq_a or wo_a
    const uint8_t* w1;  // wkv (else null)
    const float* x;
    float* y0;          // out, qa or cat
    float* y1;          // kv_raw (else null)
    int M, N, K;
};

template<int FAM, int MT, int R, int WG_SG = wg_sg>
struct Dsv41LosslessQ6kPrefillKernel {
    static constexpr int KC = pf::kc;
    static constexpr int WG = WG_SG * q6k_sg;
    static constexpr int WG_ROWS = WG_SG * R;
    static constexpr int ROW_F4 = KC / 4;  // float4 per token row of a stage
    static constexpr int STAGE_F4 = MT * ROW_F4;
    static constexpr int PER = STAGE_F4 / WG;
    static_assert(q6k_sg == 16 && (WG_SG == 8 || WG_SG == 16) && ROW_F4 == 2 * q6k_sg &&
                  R >= 1 && R <= 4 && MT >= 1 && PER >= 1 &&
                  PER * WG == STAGE_F4 && 2 * STAGE_F4 * sizeof(sycl::float4) <= 16384);

    PfArgs a;
    int x_stride, y_pitch;
    uint32_t mtiles, band, rbs;
    sycl::local_accessor<sycl::float4, 1> slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag tag) const { return kernel_properties(tag); }

    void load_stage(int lid, const float* xb, int m0, int k0, sycl::float4 (&v)[PER]) const {
#pragma unroll
        for (int i = 0; i < PER; ++i) {
            const int e = lid + i * WG;
            if (e >= STAGE_F4) break;
            const int t = e / ROW_F4, c4 = e % ROW_F4;
            v[i] = m0 + t < a.M
                ? *reinterpret_cast<const sycl::float4*>(xb + size_t(m0 + t) * size_t(x_stride) + size_t(k0 + c4 * 4))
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
        const int wg_row0 = int(first + within % width) * WG_ROWS;
        const int m0 = int(within / width) * MT;
        const int row0 = wg_row0 + int(sg.get_group_linear_id()) * R;
        const float* xb = a.x;
        if constexpr (FAM == pf::woa) xb += size_t(wg_row0 / woa_n) * woa_k;
        const size_t rb = row_bytes(a.K);
        const uint8_t* rows[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            if constexpr (FAM == pf::dual_qkv)
                rows[r] = row < nq ? a.w0 + size_t(row) * rb : a.w1 + size_t(row - nq) * rb;
            else
                rows[r] = a.w0 + size_t(row) * rb;
        }
        float acc[R][MT];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int m = 0; m < MT; ++m) acc[r][m] = 0.0f;

        const int q_sel = lane >> 3;
        const int l4 = (lane & 7) * 4;
        const int is = (lane >> 2) & 1;
        const int qh_sh_lo = q_sel * 2;
        const int qh_sh_hi = 4 + q_sel * 2;
        const int sc_idx_lo = q_sel * 2 + is;
        const int sc_idx_hi = 4 + q_sel * 2 + is;
        const int blocks = a.K / 256;
        const int chunks = blocks * 2;
        sycl::float4 pre[PER];
        load_stage(lid, xb, m0, 0, pre);
        store_stage(lid, 0, pre);
        it.barrier(sycl::access::fence_space::local_space);
#pragma nounroll
        for (int c = 0; c < chunks; ++c) {
            const size_t boff = static_cast<size_t>(c >> 1) * 210u;
            const int half_i = c & 1;
            // Stage c = 2 b + half_i lives in SLM buffer half_i.
            const bool more = c + 1 < chunks;
            if (more) load_stage(lid, xb, m0, (c + 1) * KC, pre);
            float sc_lo[R], sc_hi[R], wl[R][4], wh[R][4];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint8_t* blk = rows[r] + boff;
                const float d = f16_bits_to_f32(rd_u16_a2(blk + 208));
                const int8_t* sc_h = reinterpret_cast<const int8_t*>(blk + 192 + half_i * 8);
                sc_lo[r] = d * static_cast<float>(sc_h[sc_idx_lo]);
                sc_hi[r] = d * static_cast<float>(sc_h[sc_idx_hi]);
                const uint32_t qlv = rd_u32_a2(blk + half_i * 64 + lane * 4);
                const uint32_t qhv = rd_u32_a2(blk + 128 + half_i * 32 + l4);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    wl[r][j] = static_cast<float>(static_cast<int>(((qlv >> (8 * j)) & 0xFu) |
                                                   (((qhv >> (8 * j + qh_sh_lo)) & 3u) << 4)) - 32);
                    wh[r][j] = static_cast<float>(static_cast<int>(((qlv >> (8 * j + 4)) & 0xFu) |
                                                   (((qhv >> (8 * j + qh_sh_hi)) & 3u) << 4)) - 32);
                }
            }
            const int sbase = half_i * STAGE_F4 + lane;
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                const sycl::float4 xl = slm[sbase + m * ROW_F4];
                const sycl::float4 xh = slm[sbase + m * ROW_F4 + q6k_sg];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const float dl = mac(mac(mac(wl[r][0] * xl.x(), wl[r][1], xl.y()), wl[r][2], xl.z()),
                                         wl[r][3], xl.w());
                    const float dh = mac(mac(mac(wh[r][0] * xh.x(), wh[r][1], xh.y()), wh[r][2], xh.z()),
                                         wh[r][3], xh.w());
                    acc[r][m] = mac(mac(acc[r][m], sc_lo[r], dl), sc_hi[r], dh);
                }
            }
            if (more) store_stage(lid, half_i ^ 1, pre);
            it.barrier(sycl::access::fence_space::local_space);
        }

        // Lane r stores row0 + r: R adjacent floats per token, one store per token.
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            float mine = 0.0f;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float total = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>()) + 0.0f;
                mine = lane == r ? total : mine;
            }
            const int tok = m0 + m;
            if (lane < R && tok < a.M) {
                const int row = row0 + lane;
                if constexpr (FAM == pf::dual_qkv) {
                    if (row0 < nq) a.y0[size_t(tok) * nq + row] = mine;
                    else a.y1[size_t(tok) * nkv + (row - nq)] = mine;
                } else {
                    a.y0[size_t(tok) * size_t(y_pitch) + row] = mine;
                }
            }
        }
    }
};

template<int FAM, int MT, int R, int WG_SG = wg_sg>
inline void submit_prefill(sycl::queue& q, const PfArgs& a, int band) {
    using Kernel = Dsv41LosslessQ6kPrefillKernel<FAM, MT, R, WG_SG>;
    const int rows = pf_rows(FAM, a.N);
    const uint32_t rbs = uint32_t(rows / Kernel::WG_ROWS);
    const uint32_t mtiles = uint32_t((a.M + MT - 1) / MT);
    const uint32_t bnd = uint32_t(band < 1 ? 1 : band) > rbs ? rbs : uint32_t(band < 1 ? 1 : band);
    const int x_stride = FAM == pf::woa ? woa_x_pitch : a.K;
    const int y_pitch = FAM == pf::woa ? woa_y_pitch : a.N;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<sycl::float4, 1> slm(size_t(2 * Kernel::STAGE_F4), h);
        h.parallel_for(sycl::nd_range<1>(size_t(rbs) * mtiles * Kernel::WG, Kernel::WG),
                       Kernel{a, x_stride, y_pitch, mtiles, bnd, rbs, slm});
    });
}

template<int FAM, int MT, int R>
inline void submit_prefill_cfg(sycl::queue& q, const PfArgs& a, int band, const Dsv41Plan& plan) {
    if constexpr (FAM == pf::multi || FAM == pf::woa || FAM == pf::dual_qkv) {
        if (pf_wg16_env_enabled(plan) && pf_use_wg16(FAM, a.N, a.K, a.M, MT, R) &&
            pf_geometry_ok(FAM, a.N, a.K, PfCfg{MT, R, band}, 16)) {
            submit_prefill<FAM, MT, R, 16>(q, a, band);
            return;
        }
    }
    submit_prefill<FAM, MT, R, wg_sg>(q, a, band);
}

template<int FAM>
inline void submit_prefill_default(sycl::queue& q, const PfArgs& a, const Dsv41Plan& plan) {
    constexpr PfCfg c = pf_cfg(FAM);
    if (pf_mt16_env_enabled(plan) && pf_use_mt16(FAM, a.N, a.K, a.M)) {
        constexpr PfCfg c16 = pf_cfg_mt16(FAM);
        submit_prefill_cfg<FAM, c16.mt, c16.r>(q, a, c16.band, plan);
    } else {
        submit_prefill_cfg<FAM, c.mt, c.r>(q, a, c.band, plan);
    }
}
#endif
} // namespace detail

#ifndef B70_SHARED_HOST_ONLY
// M = 9 .. 512 only; a false return means nothing was submitted.
[[nodiscard]] inline bool try_launch_dsv41_lossless_prefill_multirow_q6k(
    sycl::queue& q, const void* w, const float* x, float* out, int M, int N, int K,
    const Dsv41Plan& plan = Dsv41Plan{}) {
    if (!detail::valid_pf_multi_io(q.is_in_order(), w, x, out, M, N, K) ||
        !detail::pf_geometry_ok(pf::multi, N, K, detail::pf_cfg(pf::multi))) return false;
#ifdef B70_XE_LPG
    (void)plan;
    return false;
#else
    detail::submit_prefill_default<pf::multi>(q, {static_cast<const uint8_t*>(w), nullptr, x, out, nullptr, M, N, K}, plan);
    return true;
#endif
}

[[nodiscard]] inline bool try_launch_dsv41_lossless_prefill_strided_woa_q6k(
    sycl::queue& q, const void* weights, const float* attn, float* cat, int M,
    const Dsv41Plan& plan = Dsv41Plan{}) {
    if (!detail::valid_pf_woa_io(q.is_in_order(), weights, attn, cat, M)) return false;
#ifdef B70_XE_LPG
    (void)plan;
    return false;
#else
    detail::submit_prefill_default<pf::woa>(
        q, {static_cast<const uint8_t*>(weights), nullptr, attn, cat, nullptr, M, detail::woa_y_pitch, detail::woa_k}, plan);
    return true;
#endif
}

[[nodiscard]] inline bool try_launch_dsv41_lossless_prefill_dual_qkv_q6k(
    sycl::queue& q, const void* wq_a, const void* wkv, const float* x, float* out_qa, float* out_kv, int M,
    const Dsv41Plan& plan = Dsv41Plan{}) {
    if (!detail::valid_pf_dual_qkv_io(q.is_in_order(), wq_a, wkv, x, out_qa, out_kv, M)) return false;
#ifdef B70_XE_LPG
    (void)plan;
    return false;
#else
    detail::submit_prefill_default<pf::dual_qkv>(
        q, {static_cast<const uint8_t*>(wq_a), static_cast<const uint8_t*>(wkv), x, out_qa, out_kv, M,
            detail::nq + detail::nkv, detail::kqkv}, plan);
    return true;
#endif
}
#endif
} // namespace b70::dsv41_lossless_q6k
