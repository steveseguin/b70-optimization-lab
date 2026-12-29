#pragma once
// Issue #212 / Wave-22O: bounded 512-row single-slot LFM3 sliding-window KV cache.
// Logical positions remain unchanged for RoPE and masks; only physical K/V/scalar-scale rows wrap.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>

#ifndef B70_SHARED_HOST_ONLY
#include "kernel_plan_config.hpp"
#include "xe2_ops.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace b70 {

inline constexpr int kLfm3SwaKvRingRows = 512;
inline constexpr int kLfm3SwaKvRingMask = kLfm3SwaKvRingRows - 1;

inline bool lfm3_swa_kv_ring_env_enabled() noexcept {
    const char* value = std::getenv("B70_LFM3_SWA_KV_RING");
    if (!value || value[0] == '\0') return true;
    return std::strcmp(value, "0") != 0 && std::strcmp(value, "false") != 0 &&
           std::strcmp(value, "FALSE") != 0 && std::strcmp(value, "off") != 0 &&
           std::strcmp(value, "OFF") != 0;
}

inline bool lfm3_swa_kv_ring_eligible(
    bool enabled, bool wide, bool is_swa, bool queue_in_order,
    int M, int max_chunk, int swa_window, int max_ctx
) noexcept {
    return enabled && !wide && is_swa && queue_in_order && M > 0 && M <= 256 &&
           max_chunk > 0 && M <= max_chunk && swa_window > 0 && swa_window <= 256 && max_ctx > 512;
}

inline constexpr uint32_t lfm3_swa_kv_ring_row(uint32_t logical_pos) noexcept {
    return logical_pos & uint32_t(kLfm3SwaKvRingMask);
}

inline constexpr uint32_t lfm3_swa_kv_ring_row_cap(uint32_t logical_pos, uint32_t cap) noexcept {
    return cap ? logical_pos % cap : 0;
}

inline constexpr size_t lfm3_swa_kv_ring_saved_bytes(
    int max_ctx, int swa_layers, int kv_dim, bool q8_kv
) noexcept {
    if (max_ctx <= kLfm3SwaKvRingRows || swa_layers <= 0 || kv_dim <= 0) return 0;
    const size_t row_bytes = size_t(kv_dim) * (q8_kv ? sizeof(int8_t) : 2u) * 2u +
                             (q8_kv ? size_t(kv_dim / 32) * 2u * 2u : 0u);
    return size_t(max_ctx - kLfm3SwaKvRingRows) * size_t(swa_layers) * row_bytes;
}

#ifndef B70_SHARED_HOST_ONLY

inline auto lfm3_swa_kv_ring_kernel_properties() {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size<128>,
        sycl::ext::oneapi::experimental::sub_group_size<16>
    };
}

struct Lfm3SwaRing512KvWriteF16Kernel {
    const float* K;
    const float* V;
    sycl::half* k_cache;
    sycl::half* v_cache;
    int M, pos0, n_kv_heads, head_dim;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return lfm3_swa_kv_ring_kernel_properties();
    }
    void operator()(sycl::nd_item<1> it) const {
        const int kv_dim = n_kv_heads * head_dim;
        const int total = M * kv_dim;
        const int g = static_cast<int>(it.get_global_id(0));
        if (g >= total) return;
        const int m = g / kv_dim, c = g % kv_dim;
        const size_t dst = size_t(lfm3_swa_kv_ring_row(uint32_t(pos0) + uint32_t(m))) * kv_dim + c;
        k_cache[dst] = static_cast<sycl::half>(K[g]);
        v_cache[dst] = static_cast<sycl::half>(V[g]);
    }
};

struct Lfm3SwaRing512KvWriteQ8Kernel {
    const float* K;
    const float* V;
    int8_t* k_q8;
    sycl::half* k_sc;
    int8_t* v_q8;
    sycl::half* v_sc;
    int M, pos0, n_kv_heads, head_dim;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return lfm3_swa_kv_ring_kernel_properties();
    }
    void operator()(sycl::nd_item<1> it) const {
        const int kv_dim = n_kv_heads * head_dim;
        const int n_blks = kv_dim / 32;
        const int total_blks = M * n_blks;
        const int gb = static_cast<int>(it.get_global_id(0));
        if (gb >= total_blks) return;
        const int m = gb / n_blks, b = gb % n_blks;
        const size_t src0 = size_t(m) * kv_dim + b * 32;
        const size_t row = lfm3_swa_kv_ring_row(uint32_t(pos0) + uint32_t(m));
        const size_t dst0 = row * kv_dim + b * 32;
        const size_t sc_i = row * n_blks + b;
        auto quant32 = [](const float* src, int8_t* dst, sycl::half* sc_out) {
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 32; ++i) { float a = sycl::fabs(src[i]); if (a > amax) amax = a; }
            const float d = amax / 127.0f;
            const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
            *sc_out = static_cast<sycl::half>(d);
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                int qv = static_cast<int>(sycl::round(src[i] * inv));
                if (qv > 127) qv = 127;
                if (qv < -127) qv = -127;
                dst[i] = static_cast<int8_t>(qv);
            }
        };
        quant32(K + src0, k_q8 + dst0, k_sc + sc_i);
        quant32(V + src0, v_q8 + dst0, v_sc + sc_i);
    }
};

inline void validate_lfm3_swa_ring_write_args(
    sycl::queue& q, const float* K, const float* V,
    int M, int pos0, int n_kv_heads, int head_dim
) {
    if (!q.is_in_order()) throw std::invalid_argument("LFM3 SWA ring requires an in-order queue");
    if (!K || !V) throw std::invalid_argument("LFM3 SWA ring null K/V pointer");
    if (M <= 0 || M > 256) throw std::invalid_argument("LFM3 SWA ring invalid M");
    if (pos0 < 0 || pos0 > std::numeric_limits<int>::max() - M)
        throw std::invalid_argument("LFM3 SWA ring pos0 overflow");
    if (n_kv_heads <= 0 || head_dim <= 0 || head_dim > 512)
        throw std::invalid_argument("LFM3 SWA ring invalid KV geometry");
    const int64_t kv_dim64 = int64_t(n_kv_heads) * int64_t(head_dim);
    if (kv_dim64 <= 0 || (kv_dim64 % 32) != 0 ||
        kv_dim64 > std::numeric_limits<int>::max() / M)
        throw std::invalid_argument("LFM3 SWA ring kv_dim alignment or int overflow");
}

inline void launch_lfm3_swa_ring512_kv_write_f16(
    sycl::queue& q, const float* K, const float* V,
    sycl::half* k_cache, sycl::half* v_cache,
    int M, int pos0, int n_kv_heads, int head_dim
) {
    validate_lfm3_swa_ring_write_args(q, K, V, M, pos0, n_kv_heads, head_dim);
    if (!k_cache || !v_cache) throw std::invalid_argument("LFM3 SWA ring null FP16 cache");
    const int total = M * n_kv_heads * head_dim;
    constexpr int wg = 256;
    const int glob = ((total + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg),
        Lfm3SwaRing512KvWriteF16Kernel{K, V, k_cache, v_cache, M, pos0, n_kv_heads, head_dim}));
}

inline void launch_lfm3_swa_ring512_kv_write_q8(
    sycl::queue& q, const float* K, const float* V,
    int8_t* k_q8, sycl::half* k_sc, int8_t* v_q8, sycl::half* v_sc,
    int M, int pos0, int n_kv_heads, int head_dim
) {
    validate_lfm3_swa_ring_write_args(q, K, V, M, pos0, n_kv_heads, head_dim);
    if (!k_q8 || !k_sc || !v_q8 || !v_sc) throw std::invalid_argument("LFM3 SWA ring null Q8 cache");
    const int total = M * (n_kv_heads * head_dim / 32);
    constexpr int wg = 128;
    const int glob = ((total + wg - 1) / wg) * wg;
    prof_emit(q.parallel_for(sycl::nd_range<1>(glob, wg),
        Lfm3SwaRing512KvWriteQ8Kernel{K, V, k_q8, k_sc, v_q8, v_sc, M, pos0, n_kv_heads, head_dim}));
}

template <bool Q8_KV, int NSG, bool RING>
struct Lfm3SwaRing512GqaAttnKernel {
    static constexpr int SG = 16;
    static constexpr int MAX_HD_PER_LANE = 32;
    const float* Q;
    const sycl::half* k_f16;
    const sycl::half* v_f16;
    const int8_t* k_q8;
    const sycl::half* k_sc;
    const int8_t* v_q8;
    const sycl::half* v_sc;
    float* out;
    int M, pos0, n_heads, n_kv_heads, head_dim;
    float scale;
    int swa_window;
    sycl::local_accessor<float, 1> smax, ssum, sout;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
#if defined(ARCANE_BUILD_PACK) && !defined(B70_XE_LPG)
        // Leave room for the scalarized Q, accumulator and reduction weights below.
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
#else
        return lfm3_swa_kv_ring_kernel_properties();
#endif
    }
    void operator()(sycl::nd_item<1> it) const {
        const int kv_dim = n_kv_heads * head_dim;
        const int kv_blks = kv_dim / 32;
        const int head_blocks = head_dim / 32;
        const int gqa_ratio = n_heads / n_kv_heads;
        auto sg = it.get_sub_group();
        const int wg_id = static_cast<int>(it.get_group(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int m = wg_id / n_heads;
        const int qh = wg_id % n_heads;
        const int kvh = qh / gqa_ratio;
        const int seq_len = pos0 + m + 1;
        const int t_start = (swa_window > 0 && seq_len > swa_window) ? seq_len - swa_window : 0;
        const float* qptr = Q + (size_t(m) * n_heads + qh) * head_dim;
        float q_reg[MAX_HD_PER_LANE];
        float acc[MAX_HD_PER_LANE];
        const int n_per_lane = head_dim / SG;
        auto each_element = [n_per_lane](auto body) {
#ifdef ARCANE_BUILD_PACK
            // Runtime subscripts forced q_reg and acc into private memory in the
            // standalone AOT image. Keep constant subscripts, in the same order.
#pragma unroll
            for (int j = 0; j < MAX_HD_PER_LANE; ++j)
                if (j < n_per_lane) body(j);
#else
            for (int j = 0; j < n_per_lane; ++j) body(j);
#endif
        };
        each_element([&](int j) {
            q_reg[j] = qptr[lane + j * SG];
            acc[j] = 0.0f;
        });
        float max_s = -1e38f;
        float sum_e = 0.0f;
        // Logical key order and subgroup reduction order are identical to launch_gqa_attn_kernel.
        for (int t = t_start + sg_id; t < seq_len; t += NSG) {
            const size_t tg = RING ? size_t(lfm3_swa_kv_ring_row(uint32_t(t))) : size_t(t);
            const size_t kv_off = tg * kv_dim + size_t(kvh) * head_dim;
            float dot = 0.0f;
            if constexpr (!Q8_KV) {
                const sycl::half* kp = k_f16 + kv_off;
                each_element([&](int j) {
                    dot += q_reg[j] * static_cast<float>(kp[lane + j * SG]);
                });
            } else {
                const int8_t* kp = k_q8 + kv_off;
                const sycl::half* ksp = k_sc + tg * kv_blks + size_t(kvh) * head_blocks;
                each_element([&](int j) {
                    const int d = lane + j * SG;
                    dot += q_reg[j] * (static_cast<float>(ksp[d >> 5]) * static_cast<float>(kp[d]));
                });
            }
            const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
            const float new_max = (score > max_s) ? score : max_s;
            const float alpha = (sum_e > 0.0f) ? sycl::exp(max_s - new_max) : 0.0f;
            const float beta = sycl::exp(score - new_max);
            sum_e = sum_e * alpha + beta;
            max_s = new_max;
            if constexpr (!Q8_KV) {
                const sycl::half* vp = v_f16 + kv_off;
                each_element([&](int j) {
                    acc[j] = acc[j] * alpha + beta * static_cast<float>(vp[lane + j * SG]);
                });
            } else {
                const int8_t* vp = v_q8 + kv_off;
                const sycl::half* vsp = v_sc + tg * kv_blks + size_t(kvh) * head_blocks;
                each_element([&](int j) {
                    const int d = lane + j * SG;
                    acc[j] = acc[j] * alpha + beta * (static_cast<float>(vsp[d >> 5]) * static_cast<float>(vp[d]));
                });
            }
        }
        if (lane == 0) { smax[sg_id] = max_s; ssum[sg_id] = sum_e; }
        each_element([&](int j) { sout[sg_id * head_dim + lane + j * SG] = acc[j]; });
        it.barrier(sycl::access::fence_space::local_space);
        if (sg_id == 0) {
            float g_max = -1e38f;
            for (int s = 0; s < NSG; ++s) if (ssum[s] > 0.0f && smax[s] > g_max) g_max = smax[s];
            float g_sum = 0.0f, w[NSG];
#ifdef ARCANE_BUILD_PACK
#pragma unroll
#endif
            for (int s = 0; s < NSG; ++s) {
                w[s] = (ssum[s] > 0.0f) ? sycl::exp(smax[s] - g_max) : 0.0f;
                g_sum += ssum[s] * w[s];
            }
            const float inv_sum = (g_sum > 0.0f) ? (1.0f / g_sum) : 0.0f;
            float* optr = out + (size_t(m) * n_heads + qh) * head_dim;
            each_element([&](int j) {
                const int d = lane + j * SG;
                float val = 0.0f;
#ifdef ARCANE_BUILD_PACK
#pragma unroll
#endif
                for (int s = 0; s < NSG; ++s) val += sout[s * head_dim + d] * w[s];
                optr[d] = val * inv_sum;
            });
        }
    }
};

template <bool Q8_KV, bool RING = true>
inline void launch_lfm3_swa_ring512_gqa_attn(
    sycl::queue& q, const float* Q,
    const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc,
    const int8_t* v_q8, const sycl::half* v_sc,
    float* out, int M, int pos0, int n_heads, int n_kv_heads, int head_dim,
    float scale, int swa_window
) {
    if (!q.is_in_order()) throw std::invalid_argument("LFM3 SWA ring requires an in-order queue");
    if (!Q || !out) throw std::invalid_argument("LFM3 SWA ring null Q/out");
    if constexpr (!Q8_KV) {
        if (!k_f16 || !v_f16) throw std::invalid_argument("LFM3 SWA ring null FP16 KV");
    } else {
        if (!k_q8 || !k_sc || !v_q8 || !v_sc) throw std::invalid_argument("LFM3 SWA ring null Q8 KV");
    }
    if (M <= 0 || M > 256 || pos0 < 0 || pos0 > std::numeric_limits<int>::max() - M)
        throw std::invalid_argument("LFM3 SWA ring invalid M/pos0");
    if (n_heads <= 0 || n_kv_heads <= 0 || (n_heads % n_kv_heads) != 0 ||
        head_dim <= 0 || head_dim > 512 || (head_dim % 32) != 0)
        throw std::invalid_argument("LFM3 SWA ring invalid attention geometry");
    if constexpr (RING) {
        if (swa_window <= 0 || swa_window > 256)
            throw std::invalid_argument("LFM3 SWA ring requires 1 <= swa_window <= 256");
    } else if (swa_window < 0) {
        throw std::invalid_argument("LFM3 SWA ring negative swa_window");
    }
    constexpr int NSG = 16;
    using Kernel = Lfm3SwaRing512GqaAttnKernel<Q8_KV, NSG, RING>;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> smax(NSG, h);
        sycl::local_accessor<float, 1> ssum(NSG, h);
        sycl::local_accessor<float, 1> sout(NSG * head_dim, h);
        h.parallel_for(sycl::nd_range<1>(size_t(M) * n_heads * NSG * 16, NSG * 16),
            Kernel{Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc, out,
                   M, pos0, n_heads, n_kv_heads, head_dim, scale, swa_window, smax, ssum, sout});
    }));
}

template <bool Q8_KV>
struct Lfm3SwaRing512GqaSplitKPart128Kernel {
    static constexpr int SG = 16, NSG = 8, HD = 128;
    const float* Q;
    const sycl::half* k_f16;
    const sycl::half* v_f16;
    const int8_t* k_q8;
    const sycl::half* k_sc;
    const int8_t* v_q8;
    const sycl::half* v_sc;
    float* part_o;
    float* part_ms;
    int M, pos0, n_heads, n_kv_heads, gqa_ratio, n_splits, swa_window;
    float scale;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return lfm3_swa_kv_ring_kernel_properties();
    }
    void operator()(sycl::nd_item<1> it) const {
        using h8 = sycl::vec<sycl::half, 8>;
        using i8x8 = sycl::vec<int8_t, 8>;
        auto sg = it.get_sub_group();
        const int wg = static_cast<int>(it.get_group(0));
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int sp = wg % n_splits;
        const int tmp = wg / n_splits;
        const int hg = tmp % ((n_heads + NSG - 1) / NSG);
        const int m = tmp / ((n_heads + NSG - 1) / NSG);
        const int h = hg * NSG + sg_id;
        if (h >= n_heads) return;
        const int kvh = h / gqa_ratio;
        const size_t head_idx = size_t(m) * n_heads + h;
        const int64_t end = int64_t(pos0) + m + 1;
        const int64_t start = (swa_window > 0 && end > swa_window) ? end - swa_window : 0;
        const int64_t row_len = end - start;
        const int row_splits = detail::gqa_splitk_row_splits(int(row_len), n_heads, HD);
        const int64_t row_block = row_splits > 0 ? (row_len + row_splits - 1) / row_splits : 0;
        const int64_t k0 = start + int64_t(sp) * row_block;
        const int64_t k1 = sp < row_splits ? std::min(end, k0 + row_block) : k0;
        const size_t part_idx = head_idx * n_splits + sp;
        float* po = part_o + part_idx * HD;
        if (k0 >= k1) {
            if (lane == 0) { part_ms[part_idx * 2] = -1e38f; part_ms[part_idx * 2 + 1] = 0.0f; }
            #pragma unroll
            for (int e = 0; e < 8; ++e) po[lane * 8 + e] = 0.0f;
            return;
        }
        const float* qp = Q + head_idx * HD;
        float q_reg[8], acc[8];
        #pragma unroll
        for (int e = 0; e < 8; ++e) { q_reg[e] = qp[lane * 8 + e]; acc[e] = 0.0f; }
        float max_s = -std::numeric_limits<float>::infinity();
        float sum_e = 0.0f;
        const int kv_dim = n_kv_heads * HD;
        const int kv_blks = kv_dim / 32;
        for (int64_t t = k0; t < k1; ++t) {
            const size_t tg = lfm3_swa_kv_ring_row(uint32_t(t));
            const size_t kv_off = tg * kv_dim + size_t(kvh) * HD;
            float dot = 0.0f;
            h8 vf16;
            i8x8 vq8;
            float vscale = 0.0f;
            if constexpr (!Q8_KV) {
                auto kp = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(k_f16 + kv_off);
                auto vp = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(v_f16 + kv_off);
                h8 kv;
                kv.load(size_t(lane), kp);
                vf16.load(size_t(lane), vp);
                #pragma unroll
                for (int e = 0; e < 8; ++e) dot += q_reg[e] * static_cast<float>(kv[e]);
            } else {
                const sycl::half* ksp = k_sc + tg * kv_blks + kvh * (HD / 32);
                const sycl::half* vsp = v_sc + tg * kv_blks + kvh * (HD / 32);
                const int blk = lane >> 2;
                const float ks = static_cast<float>(ksp[blk]);
                auto kp = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(k_q8 + kv_off);
                auto vp = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(v_q8 + kv_off);
                i8x8 kv;
                kv.load(size_t(lane), kp);
                vq8.load(size_t(lane), vp);
                vscale = static_cast<float>(vsp[blk]);
                #pragma unroll
                for (int e = 0; e < 8; ++e) dot += q_reg[e] * (ks * static_cast<float>(kv[e]));
            }
            const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
            const float new_max = std::max(score, max_s);
            const float alpha = sum_e > 0.0f
                ? (max_s == new_max ? 1.0f : sycl::exp(max_s - new_max)) : 0.0f;
            const float beta = score == -std::numeric_limits<float>::infinity() ? 0.0f
                : (score == new_max ? 1.0f : sycl::exp(score - new_max));
            sum_e = sum_e * alpha + beta;
            max_s = new_max;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float vv = [&] {
                    if constexpr (!Q8_KV) return static_cast<float>(vf16[e]);
                    else return vscale * static_cast<float>(vq8[e]);
                }();
                acc[e] = beta > 0.0f ? acc[e] * alpha + beta * vv : acc[e] * alpha;
            }
        }
        #pragma unroll
        for (int e = 0; e < 8; ++e) po[lane * 8 + e] = acc[e];
        if (lane == 0) { part_ms[part_idx * 2] = max_s; part_ms[part_idx * 2 + 1] = sum_e; }
    }
};

template <bool Q8_KV>
inline bool launch_lfm3_swa_ring512_gqa_splitk_128(
    sycl::queue& q, GqaSplitKWorkspace& splitk_ws, const float* Q,
    const sycl::half* k_f16, const sycl::half* v_f16,
    const int8_t* k_q8, const sycl::half* k_sc, const int8_t* v_q8, const sycl::half* v_sc,
    float* out, int M, int pos0, int n_heads, int n_kv_heads, float scale, int swa_window
) {
    constexpr int HD = 128, NSG = 8;
    if (!q.is_in_order() || !Q || !out || !detail::gqa_splitk_enabled() || M < 1 || M > 8 ||
        pos0 < 0 || pos0 > std::numeric_limits<int>::max() - M || pos0 + M < 128 ||
        swa_window <= 0 || swa_window > 256 ||
        n_heads <= 0 || n_kv_heads <= 0 || n_heads % n_kv_heads != 0) return false;
    if constexpr (!Q8_KV) {
        if (!k_f16 || !v_f16 ||
            ((reinterpret_cast<uintptr_t>(k_f16) | reinterpret_cast<uintptr_t>(v_f16)) & 15u) != 0)
            return false;
    } else {
        if (!k_q8 || !k_sc || !v_q8 || !v_sc ||
            ((reinterpret_cast<uintptr_t>(k_q8) | reinterpret_cast<uintptr_t>(v_q8)) & 7u) != 0 ||
            ((reinterpret_cast<uintptr_t>(k_sc) | reinterpret_cast<uintptr_t>(v_sc)) & 1u) != 0)
            return false;
    }
    int max_splits = 0, min_splits = std::numeric_limits<int>::max();
    for (int m = 0; m < M; ++m) {
        const int64_t end = int64_t(pos0) + m + 1;
        const int64_t start = swa_window > 0 && end > swa_window ? end - swa_window : 0;
        const int splits = detail::gqa_splitk_row_splits(int(end - start), n_heads, HD);
        max_splits = std::max(max_splits, splits);
        min_splits = std::min(min_splits, splits);
    }
    if (min_splits <= 0 || max_splits <= 0) return false;
    const size_t heads = size_t(M) * n_heads;
    const size_t total_floats = heads * size_t(max_splits) * (HD + 2);
    if (total_floats > detail::kGqaSplitkRowCapFloats) return false; // graph then uses its exact generic path
    float* scratch = splitk_ws.ensure(q, total_floats);
    if (detail::gqa_splitk_scratch_conflicts(scratch, total_floats, Q, out, M, n_heads, HD)) return false;
    float* part_o = scratch;
    float* part_ms = scratch + heads * size_t(max_splits) * HD;
    const int head_groups = (n_heads + NSG - 1) / NSG;
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(size_t(M) * head_groups * max_splits * NSG * 16, NSG * 16),
        Lfm3SwaRing512GqaSplitKPart128Kernel<Q8_KV>{Q, k_f16, v_f16, k_q8, k_sc, v_q8, v_sc,
            part_o, part_ms, M, pos0, n_heads, n_kv_heads, n_heads / n_kv_heads,
            max_splits, swa_window, scale}));
    prof_emit(q.parallel_for(
        sycl::nd_range<1>(size_t(M) * head_groups * NSG * 16, NSG * 16),
        detail::GqaSplitKMergeKernel<HD>{part_o, part_ms, out, n_heads, max_splits}));
    return true;
}

struct Lfm3SwaRing512StageF16Kernel {
    const sycl::half* src_k;
    const sycl::half* src_v;
    sycl::half* dst_k;
    sycl::half* dst_v;
    int first, count, kv_dim;
    const float* K = nullptr;
    const float* V = nullptr;
    sycl::half* ring_k = nullptr;
    sycl::half* ring_v = nullptr;
    int M = 0, pos0 = 0, old_rows = 0;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return lfm3_swa_kv_ring_kernel_properties();
    }
    void operator()(sycl::nd_item<1> it) const {
        const int g = static_cast<int>(it.get_global_id(0));
        if (g < count * kv_dim) {
            const int row = g / kv_dim, c = g % kv_dim;
            const size_t src = size_t(lfm3_swa_kv_ring_row(uint32_t(first) + uint32_t(row))) * kv_dim + c;
            dst_k[g] = src_k[src];
            dst_v[g] = src_v[src];
        }
        if (K && g < M * kv_dim) {
            const int m = g / kv_dim, c = g % kv_dim;
            const size_t ring = size_t(lfm3_swa_kv_ring_row(uint32_t(pos0) + uint32_t(m))) * kv_dim + c;
            const sycl::half k = static_cast<sycl::half>(K[g]);
            const sycl::half v = static_cast<sycl::half>(V[g]);
            ring_k[ring] = k;
            ring_v[ring] = v;
            const size_t staged = size_t(old_rows + m) * kv_dim + c;
            dst_k[staged] = k;
            dst_v[staged] = v;
        }
    }
};

struct Lfm3SwaRing512StageQ8Kernel {
    const int8_t* src_k;
    const sycl::half* src_ks;
    const int8_t* src_v;
    const sycl::half* src_vs;
    int8_t* dst_k;
    sycl::half* dst_ks;
    int8_t* dst_v;
    sycl::half* dst_vs;
    int first, count, kv_dim;
    const float* K = nullptr;
    const float* V = nullptr;
    int8_t* ring_k = nullptr;
    sycl::half* ring_ks = nullptr;
    int8_t* ring_v = nullptr;
    sycl::half* ring_vs = nullptr;
    int M = 0, pos0 = 0, old_rows = 0;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return lfm3_swa_kv_ring_kernel_properties();
    }
    void operator()(sycl::nd_item<1> it) const {
        using i8x16 = sycl::vec<int8_t, 16>;
        const int g = static_cast<int>(it.get_global_id(0));
        const int blocks = kv_dim / 32;
        const int vecs16 = kv_dim / 16;
        if (g < count * vecs16) {
            const int row = g / vecs16, v = g % vecs16;
            const size_t src_vec = size_t(lfm3_swa_kv_ring_row(uint32_t(first) + uint32_t(row))) * vecs16 + size_t(v);
            auto sk = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(src_k);
            auto sv = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(src_v);
            auto dk = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(dst_k);
            auto dv = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(dst_v);
            i8x16 tk, tv;
            tk.load(src_vec, sk);
            tv.load(src_vec, sv);
            tk.store(size_t(g), dk);
            tv.store(size_t(g), dv);
        }
        if (g < count * blocks) {
            const int row = g / blocks, b = g % blocks;
            const size_t src = size_t(lfm3_swa_kv_ring_row(uint32_t(first) + uint32_t(row))) * blocks + b;
            dst_ks[g] = src_ks[src];
            dst_vs[g] = src_vs[src];
        }
        if (K && g < 2 * M * blocks) {
            const int mb = M * blocks;
            const bool do_v = g >= mb;
            const int gb = do_v ? (g - mb) : g;
            const int m = gb / blocks, b = gb % blocks;
            const size_t src0 = size_t(m) * kv_dim + b * 32;
            const size_t row = lfm3_swa_kv_ring_row(uint32_t(pos0) + uint32_t(m));
            const size_t ring0 = row * kv_dim + b * 32;
            const size_t ring_sc = row * blocks + b;
            const size_t staged0 = size_t(old_rows + m) * kv_dim + b * 32;
            const size_t staged_sc = size_t(old_rows + m) * blocks + b;
            const float* src = (do_v ? V : K) + src0;
            int8_t* ring = (do_v ? ring_v : ring_k) + ring0;
            sycl::half* ring_scale = (do_v ? ring_vs : ring_ks) + ring_sc;
            int8_t* staged = (do_v ? dst_v : dst_k) + staged0;
            sycl::half* staged_scale = (do_v ? dst_vs : dst_ks) + staged_sc;
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 32; ++i) { float a = sycl::fabs(src[i]); if (a > amax) amax = a; }
            const float d = amax / 127.0f;
            const float inv = d > 0.0f ? 1.0f / d : 0.0f;
            const sycl::half scale = static_cast<sycl::half>(d);
            *ring_scale = scale;
            *staged_scale = scale;
            auto rp = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(ring);
            auto sp = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(staged);
            #pragma unroll
            for (int w = 0; w < 2; ++w) {
                i8x16 q16;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    int qv = static_cast<int>(sycl::round(src[w * 16 + j] * inv));
                    if (qv > 127) qv = 127;
                    if (qv < -127) qv = -127;
                    q16[j] = static_cast<int8_t>(qv);
                }
                q16.store(size_t(w), rp);
                q16.store(size_t(w), sp);
            }
        }
    }
};

inline void validate_lfm3_swa_ring_stage_args(
    sycl::queue& q, int first, int count, int kv_dim
) {
    if (!q.is_in_order()) throw std::invalid_argument("LFM3 SWA ring requires an in-order queue");
    if (first < 0 || count <= 0 || count >= kLfm3SwaKvRingRows)
        throw std::invalid_argument("Invalid LFM3 SWA staging rows");
    if (first > std::numeric_limits<int>::max() - count)
        throw std::invalid_argument("LFM3 SWA staging position overflow");
    if (kv_dim <= 0 || (kv_dim % 32) != 0 || kv_dim > std::numeric_limits<int>::max() / count)
        throw std::invalid_argument("Invalid LFM3 SWA staging kv_dim");
}

inline int validate_lfm3_swa_ring_prefill_args(
    sycl::queue& q, const float* K, const float* V,
    int M, int pos0, int swa_window, int n_kv_heads, int head_dim, int& out_first, int& out_kv_dim
) {
    validate_lfm3_swa_ring_write_args(q, K, V, M, pos0, n_kv_heads, head_dim);
    if (swa_window <= 0 || swa_window > 256)
        throw std::invalid_argument("LFM3 SWA ring prefill requires 1 <= swa_window <= 256");
    out_kv_dim = n_kv_heads * head_dim;
    out_first = (pos0 >= swa_window) ? (pos0 + 1 - swa_window) : 0;
    const int old_rows = pos0 - out_first;
    if (old_rows < 0 || old_rows >= swa_window || old_rows + M >= kLfm3SwaKvRingRows)
        throw std::invalid_argument("LFM3 SWA ring staging capacity exceeded");
    if (old_rows > std::numeric_limits<int>::max() / out_kv_dim)
        throw std::invalid_argument("LFM3 SWA ring staging size overflow");
    return old_rows;
}

inline void launch_lfm3_swa_ring512_stage_f16(
    sycl::queue& q, const sycl::half* src_k, const sycl::half* src_v,
    sycl::half* dst_k, sycl::half* dst_v, int first, int count, int kv_dim
) {
    validate_lfm3_swa_ring_stage_args(q, first, count, kv_dim);
    if (!src_k || !src_v || !dst_k || !dst_v) throw std::invalid_argument("LFM3 SWA stage null FP16 pointer");
    constexpr int wg = 256;
    const int total = count * kv_dim;
    prof_emit(q.parallel_for(sycl::nd_range<1>(((total + wg - 1) / wg) * wg, wg),
        Lfm3SwaRing512StageF16Kernel{src_k, src_v, dst_k, dst_v, first, count, kv_dim}));
}

inline void launch_lfm3_swa_ring512_stage_q8(
    sycl::queue& q, const int8_t* src_k, const sycl::half* src_ks,
    const int8_t* src_v, const sycl::half* src_vs,
    int8_t* dst_k, sycl::half* dst_ks, int8_t* dst_v, sycl::half* dst_vs,
    int first, int count, int kv_dim
) {
    validate_lfm3_swa_ring_stage_args(q, first, count, kv_dim);
    if (!src_k || !src_ks || !src_v || !src_vs || !dst_k || !dst_ks || !dst_v || !dst_vs)
        throw std::invalid_argument("LFM3 SWA stage null Q8 pointer");
    if (((reinterpret_cast<uintptr_t>(src_k) | reinterpret_cast<uintptr_t>(src_v) |
          reinterpret_cast<uintptr_t>(dst_k) | reinterpret_cast<uintptr_t>(dst_v)) & 15u) != 0)
        throw std::invalid_argument("LFM3 SWA stage unaligned Q8 pointer");
    constexpr int wg = 128;
    const int total = count * (kv_dim / 16);
    prof_emit(q.parallel_for(sycl::nd_range<1>(((total + wg - 1) / wg) * wg, wg),
        Lfm3SwaRing512StageQ8Kernel{src_k, src_ks, src_v, src_vs, dst_k, dst_ks, dst_v, dst_vs,
                                    first, count, kv_dim}));
}

inline void launch_lfm3_swa_ring512_prefill_f16(
    sycl::queue& q, const float* K, const float* V,
    sycl::half* ring_k, sycl::half* ring_v, sycl::half* stage_k, sycl::half* stage_v,
    int M, int pos0, int swa_window, int n_kv_heads, int head_dim
) {
    if (!ring_k || !ring_v || !stage_k || !stage_v)
        throw std::invalid_argument("LFM3 SWA prefill null FP16 pointer");
    int first = 0, kv_dim = 0;
    const int old_rows = validate_lfm3_swa_ring_prefill_args(
        q, K, V, M, pos0, swa_window, n_kv_heads, head_dim, first, kv_dim);
    const int total = std::max(M, old_rows) * kv_dim;
    constexpr int wg = 256;
    prof_emit(q.parallel_for(sycl::nd_range<1>(((total + wg - 1) / wg) * wg, wg),
        Lfm3SwaRing512StageF16Kernel{ring_k, ring_v, stage_k, stage_v, first, old_rows, kv_dim,
                                     K, V, ring_k, ring_v, M, pos0, old_rows}));
}

inline void launch_lfm3_swa_ring512_prefill_q8(
    sycl::queue& q, const float* K, const float* V,
    int8_t* ring_k, sycl::half* ring_ks, int8_t* ring_v, sycl::half* ring_vs,
    int8_t* stage_k, sycl::half* stage_ks, int8_t* stage_v, sycl::half* stage_vs,
    int M, int pos0, int swa_window, int n_kv_heads, int head_dim
) {
    if (!ring_k || !ring_ks || !ring_v || !ring_vs || !stage_k || !stage_ks || !stage_v || !stage_vs)
        throw std::invalid_argument("LFM3 SWA prefill null Q8 pointer");
    if (((reinterpret_cast<uintptr_t>(ring_k) | reinterpret_cast<uintptr_t>(ring_v) |
          reinterpret_cast<uintptr_t>(stage_k) | reinterpret_cast<uintptr_t>(stage_v)) & 15u) != 0)
        throw std::invalid_argument("LFM3 SWA prefill unaligned Q8 pointer");
    int first = 0, kv_dim = 0;
    const int old_rows = validate_lfm3_swa_ring_prefill_args(
        q, K, V, M, pos0, swa_window, n_kv_heads, head_dim, first, kv_dim);
    const int total = std::max(old_rows * (kv_dim / 16), 2 * M * (kv_dim / 32));
    constexpr int wg = 128;
    prof_emit(q.parallel_for(sycl::nd_range<1>(((total + wg - 1) / wg) * wg, wg),
        Lfm3SwaRing512StageQ8Kernel{ring_k, ring_ks, ring_v, ring_vs, stage_k, stage_ks, stage_v, stage_vs,
                                    first, old_rows, kv_dim, K, V, ring_k, ring_ks, ring_v, ring_vs,
                                    M, pos0, old_rows}));
}

#endif // B70_SHARED_HOST_ONLY
} // namespace b70
