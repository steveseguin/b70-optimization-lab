#pragma once

#include "dispatch_m.hpp"   // ::b70::vit_fast_fp16_enabled() (host-only switch read by the launcher)
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace b70::vit_xe2 {
namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using bf = sycl::ext::oneapi::bfloat16;
using hf = sycl::half;

enum class Activation { none, gelu_tanh, gelu_erf };

inline bool enabled() {
    const char* value = std::getenv("B70_VIT_XMX");
    return !value || std::strcmp(value, "0") != 0;
}

struct EsimdProps {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<1>};
    }
};

// Reuse each 8-token A tile and each 16-channel B tile across two DPAS
// outputs. F32 weights need a residual B tile and retain their 8x16 shape.
// Exact (FAST_FP16 false): each FP32 activation tile is split into hi + lo
// 16-bit halves and every sub-tile runs two DPAS (b * hi, b * lo).
// FAST_FP16 (balanced / speed, 16-bit weights only): the tile is rounded
// once (RNE, the same conversion as hi) and every sub-tile runs one DPAS.
// F32 weights always take the exact path.
template<class WT, bool FAST_FP16 = false>
struct Gemm : EsimdProps {
    static constexpr int blocks = std::is_same_v<WT, float> ? 1 : 2;
    static constexpr bool one_pass = FAST_FP16 && !std::is_same_v<WT, float>;
    const WT* w;
    const float* x;
    float* y;
    const float *bias, *scale;
    int rows, cols, n;
    bool add_to_y;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        using operand = std::conditional_t<std::is_same_v<WT, hf>, hf, bf>;
        const size_t channel = it.get_global_id(0) * (16 * blocks);
        const size_t token = it.get_global_id(1) * (8 * blocks);
        if (channel >= size_t(rows) || token >= size_t(n)) return;
        const int r0 = int(channel), m0 = int(token);
        const unsigned xp = unsigned(cols * sizeof(float)) - 1;
        const unsigned wp = unsigned(cols * sizeof(WT)) - 1;
        es::simd<float, 128> acc[blocks][blocks];
#pragma unroll
        for (int m = 0; m < blocks; ++m)
#pragma unroll
            for (int r = 0; r < blocks; ++r) acc[m][r] = 0.f;
        for (int k = 0; k < cols; k += 16) {
            es::simd<operand, 128> ah[blocks];
            [[maybe_unused]] es::simd<operand, 128> al[blocks];   // dead (eliminated) when one_pass
#pragma unroll
            for (int m = 0; m < blocks; ++m) {
                auto a = esx::lsc_load_2d<float, 16, 8>(x, xp, n - 1, xp, k, m0 + 8 * m);
                if constexpr (std::is_same_v<operand, hf>)
                    a = es::min<float>(es::max<float>(a, -65504.0f), 65504.0f);
                ah[m] = es::convert<operand>(a);
                if constexpr (!one_pass)
                    al[m] = es::convert<operand>(a - es::convert<float>(ah[m]));
            }
            if constexpr (std::is_same_v<WT, float>) {
                // Transpose the two halves of the F32 tile, then interleave
                // adjacent K values into DPAS operand B ([k/2][channel][2]).
                es::simd<operand, 256> b, residual;
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const auto f = esx::lsc_load_2d<float, 8, 16, 1, true>(
                        w, wp, rows - 1, wp, k + half * 8, r0);
                    auto high = es::convert<operand>(f);
                    auto low = es::convert<operand>(f - es::convert<float>(high));
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int offset = half * 128 + (j / 2) * 32 + j % 2;
                        b.template select<16, 2>(offset) = high.template select<16, 1>(j * 16);
                        residual.template select<16, 2>(offset) = low.template select<16, 1>(j * 16);
                    }
                }
                acc[0][0] = xmx::dpas<8, 8, float>(acc[0][0], residual, ah[0]);
                acc[0][0] = xmx::dpas<8, 8, float>(acc[0][0], residual, al[0]);
                acc[0][0] = xmx::dpas<8, 8, float>(acc[0][0], b, ah[0]);
                acc[0][0] = xmx::dpas<8, 8, float>(acc[0][0], b, al[0]);
            } else {
#pragma unroll
                for (int r = 0; r < blocks; ++r) {
                    auto pairs = esx::lsc_load_2d<uint32_t, 8, 16, 1, true>(
                        reinterpret_cast<const uint32_t*>(w), wp, rows - 1, wp, k / 2, r0 + 16 * r);
                    es::simd<operand, 256> b = pairs.template bit_cast_view<operand>();
#pragma unroll
                    for (int m = 0; m < blocks; ++m) {
                        acc[m][r] = xmx::dpas<8, 8, float>(acc[m][r], b, ah[m]);
                        if constexpr (!one_pass)
                            acc[m][r] = xmx::dpas<8, 8, float>(acc[m][r], b, al[m]);
                    }
                }
            }
        }
#pragma unroll
        for (int r = 0; r < blocks; ++r) {
            const int c = r0 + r * 16;
            if (c < rows) {
                es::simd<float, 16> biasv = 0.f, scalev = 1.f;
                if (bias) biasv = es::block_load<float, 16>(bias + c);
                if (scale) scalev = es::block_load<float, 16>(scale + c);
#pragma unroll
                for (int i = 0; i < 8 * blocks; ++i) {
                    if (m0 + i < n) {
                        auto* dst = y + size_t(m0 + i) * rows + c;
                        auto row = acc[i / 8][r].template select<16, 1>((i % 8) * 16).read();
                        es::simd<float, 16> v = (row + biasv) * scalev;
                        if (add_to_y) v += es::block_load<float, 16>(dst);
                        es::block_store(dst, v);
                    }
                }
            }
        }
    }
};

struct Gelu {
    float* data;
    size_t count;
    Activation mode;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i >= count) return;
        const float v = data[i];
        const float a = mode == Activation::gelu_erf ? sycl::erf(v * 0.7071067811865475f)
            : sycl::tanh(0.7978845608028654f * (v + 0.044715f * v * v * v));
        data[i] = (0.5f * v) * (1.f + a);
    }
};

template<class WT>
inline sycl::event matmul(sycl::queue& q, const WT* w, const float* x, float* y,
                          const float* bias, const float* scale, int rows, int cols,
                          int n, bool add_to_y, Activation activation) {
    if (!q.is_in_order()) throw std::logic_error("ViT GEMM requires an in-order queue");
    if (rows <= 0 || cols <= 0 || n <= 0 || rows % 16 || cols % 16 ||
        size_t(cols) * sizeof(WT) < 64 ||
        ((reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(x)) & 63u) != 0 ||
        ((reinterpret_cast<uintptr_t>(y) | reinterpret_cast<uintptr_t>(bias) | reinterpret_cast<uintptr_t>(scale)) & 15u) != 0)
        throw std::invalid_argument("invalid ViT XMX matrix dimensions or alignment");
    constexpr size_t blocks = Gemm<WT>::blocks;
    constexpr size_t wg_c = blocks == 1 ? 4 : 2, wg_m = blocks == 1 ? 1 : 4;
    constexpr size_t group_channels = 16 * blocks * wg_c, group_tokens = 8 * blocks * wg_m;
    const sycl::nd_range<2> range({(size_t(rows) + group_channels - 1) / group_channels * wg_c,
                                   (size_t(n) + group_tokens - 1) / group_tokens * wg_m}, {wg_c, wg_m});
    // Balanced / speed (::b70::vit_fast_fp16_enabled()) run 16-bit weights 1-pass; F32 weights and
    // lossless keep the exact 2-pass kernel (no Gemm<float, true> is ever instantiated).
    sycl::event event;
    if constexpr (!std::is_same_v<WT, float>) {
        if (::b70::vit_fast_fp16_enabled())
            event = q.parallel_for(range, Gemm<WT, true>{{}, w, x, y, bias, scale, rows, cols, n, add_to_y});
        else
            event = q.parallel_for(range, Gemm<WT, false>{{}, w, x, y, bias, scale, rows, cols, n, add_to_y});
    } else {
        event = q.parallel_for(range, Gemm<WT, false>{{}, w, x, y, bias, scale, rows, cols, n, add_to_y});
    }
    if (activation == Activation::none) return event;
    const size_t count = size_t(n) * rows;
    return q.parallel_for(sycl::nd_range<1>((count + 127) / 128 * 128, 128),
                          Gelu{y, count, activation});
}

template<int HD>
ESIMD_INLINE es::simd<hf, 16> load_attention_row(const float* ptr, int row, int head, int d, int n, int stride)
    SYCL_ESIMD_FUNCTION {
    es::simd<hf, 16> result = hf(0.0f);
    if (row < n) {
        const float* p = ptr + size_t(row) * stride + head * HD + d;
        if constexpr (HD % 16 == 0) {
            auto f = es::min<float>(es::max<float>(es::block_load<float, 16>(p), -65504.0f), 65504.0f);
            result = es::convert<hf>(f);
        } else if (d + 16 <= HD) {
            auto f = es::min<float>(es::max<float>(es::block_load<float, 16>(p), -65504.0f), 65504.0f);
            result = es::convert<hf>(f);
        } else {
            auto f = es::min<float>(es::max<float>(es::block_load<float, 8>(p), -65504.0f), 65504.0f);
            result.template select<8, 1>(0) = es::convert<hf>(f);
        }
    }
    return result;
}

// Both attention paths use the same FP32 reductions and FP16 probabilities.
template<int HD>
struct AttentionRows {
    static constexpr int tiles = (HD + 15) / 16;
    es::simd<float, 128> accum[tiles];
    es::simd<float, 8> maximum = -std::numeric_limits<float>::infinity(), sum = 0.f;

    template<bool skip_unit_scale>
    ESIMD_INLINE es::simd<hf, 128> probabilities(es::simd<float, 128> scores, float scale,
                                                  es::simd_mask<16> valid) SYCL_ESIMD_FUNCTION {
        es::simd<hf, 128> prob;

#pragma unroll
        for (int r = 0; r < 8; ++r) {
            es::simd<float, 16> s = scores.template select<16, 1>(r * 16).read() * scale;
            s.merge(-std::numeric_limits<float>::infinity(), !valid);
            const float old = maximum[r];
            const float next = std::max(old, es::hmax<float>(s));
            const float alpha = es::exp(old - next);
            es::simd<float, 16> p = es::exp(s - next);
            p.merge(0.f, !valid);
            prob.template select<16, 1>(r * 16) = es::convert<hf>(p);
            sum[r] = sum[r] * alpha + es::reduce<float>(p, std::plus<>{});
            maximum[r] = next;
            if constexpr (skip_unit_scale) {
                if (alpha == 1.f) continue;
            }
#pragma unroll
            for (int dt = 0; dt < tiles; ++dt)
                accum[dt].template select<16, 1>(r * 16) *= alpha;
        }
        return prob;
    }

    ESIMD_INLINE void store(float* output, int m0, int n, int heads, int head) SYCL_ESIMD_FUNCTION {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (m0 + r >= n) break;
            float* out = output + (size_t(m0 + r) * heads + head) * HD;
            const float inv = 1.0f / sum[r];
#pragma unroll
            for (int dt = 0; dt < tiles; ++dt) {
                es::simd<float, 16> v = accum[dt].template select<16, 1>(r * 16).read() * inv;
                if (dt * 16 + 16 <= HD) es::block_store(out + dt * 16, v);
                else es::block_store(out + dt * 16, v.template select<8, 1>(0).read());
            }
        }
    }
};

// Each of eight items owns eight queries. The work-group shares one 32-key
// tile per head, already packed in the different VNNI orders for K^T and V.
// No item leaves early: the final, partially occupied group still stages K/V.
template<int HD>
struct FullAttention : EsimdProps {
    static_assert(HD == 64 || HD == 72);
    static constexpr int tiles = (HD + 15) / 16, wg = 8, bk = 32;
    static constexpr unsigned tile_bytes = 256 * sizeof(hf);
    static constexpr unsigned vbase = 2 * tiles * tile_bytes;
    static constexpr unsigned qbase = 2 * vbase;
    const float *query, *key, *value;
    float* output;
    int n, heads, stride;
    float scale;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<qbase + wg * tiles * 128 * sizeof(hf)>();
        const int lid = int(it.get_local_id(0)), head = int(it.get_group(1));
        const int m0 = (int(it.get_group(0)) * wg + lid) * 8;
        const unsigned qoff = qbase + lid * tiles * 128 * sizeof(hf);
        AttentionRows<HD> rows;
#pragma unroll
        for (int dt = 0; dt < tiles; ++dt) {
            es::simd<hf, 128> qt;
#pragma unroll
            for (int r = 0; r < 8; ++r)
                qt.template select<16, 1>(r * 16) = load_attention_row<HD>(query, m0 + r, head, 16 * dt, n, stride);
            es::slm_block_store<hf, 128>(qoff + dt * 128 * sizeof(hf), qt);
            rows.accum[dt] = 0.0f;
        }
        const es::simd<uint32_t, 8> kpair_offset(0, 16 * sizeof(uint32_t));
        const es::simd<int, 16> column(0, 1);
        for (int k0 = 0; k0 < n; k0 += bk) {
            for (int pair = lid; pair < bk / 2; pair += wg) {
                const int kr = k0 + pair * 2;
#pragma unroll
                for (int dt = 0; dt < tiles; ++dt) {
                    const unsigned off = ((pair / 8) * tiles + dt) * tile_bytes;
                    // K: [channel-pair][key][2]. V: [key-pair][channel][2].
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        auto krow = load_attention_row<HD>(key, kr + j, head, 16 * dt, n, stride);
                        es::simd<uint32_t, 8> packed = krow.template bit_cast_view<uint32_t>();
                        es::slm_scatter<uint32_t, 8>(
                            kpair_offset + unsigned(off + (pair % 8 * 2 + j) * sizeof(uint32_t)), packed);
                    }
                    es::simd<hf, 32> vp;
                    vp.template select<16, 2>(0) = load_attention_row<HD>(value, kr, head, 16 * dt, n, stride);
                    vp.template select<16, 2>(1) = load_attention_row<HD>(value, kr + 1, head, 16 * dt, n, stride);
                    es::slm_block_store<hf, 32>(vbase + off + pair % 8 * 32 * sizeof(hf), vp);
                }
            }
            es::barrier();
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                if (k0 + 16 * half >= n) break;
                es::simd<float, 128> scores = 0.f;
#pragma unroll
                for (int dt = 0; dt < tiles; ++dt) {
                    auto b = es::slm_block_load<hf, 256>((half * tiles + dt) * tile_bytes);
                    auto a = es::slm_block_load<hf, 128>(qoff + dt * 128 * sizeof(hf));
                    scores = xmx::dpas<8, 8, float>(scores, b, a);
                }
                auto prob = rows.template probabilities<false>(scores, scale, column + (k0 + 16 * half) < n);
#pragma unroll
                for (int dt = 0; dt < tiles; ++dt) {
                    auto b = es::slm_block_load<hf, 256>(vbase + (half * tiles + dt) * tile_bytes);
                    rows.accum[dt] = xmx::dpas<8, 8, float>(rows.accum[dt], b, prob);
                }
            }
            es::barrier();
        }
        rows.store(output, m0, n, heads, head);
    }
};

template<int HD>
struct PackQkvAttnKernel : EsimdProps {
    static constexpr int tiles = (HD + 15) / 16;
    const float *query, *key, *value;
    hf *packed_q, *packed_k, *packed_v;
    int n, stride, q_blocks, k_blocks;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int kb = int(it.get_global_id(0)), head = int(it.get_global_id(1));
        if (kb >= k_blocks) return;
        const int row = kb * 16;
        const size_t kv_offset = (size_t(head) * k_blocks + kb) * tiles * 256;
        for (int dt = 0; dt < tiles; ++dt) {
            const int d = 16 * dt;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int qb = kb * 2 + half;
                if (qb >= q_blocks) break;
                es::simd<hf, 128> qt;
#pragma unroll
                for (int r = 0; r < 8; ++r)
                    qt.template select<16, 1>(r * 16) =
                        load_attention_row<HD>(query, row + half * 8 + r, head, d, n, stride);
                es::block_store(packed_q + ((size_t(head) * q_blocks + qb) * tiles + dt) * 128, qt);
            }

            // Transpose pairs of channels for K; interleave pairs of keys for V.
            es::simd<uint32_t, 128> kt;
            es::simd<hf, 256> vt;
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                auto kr = load_attention_row<HD>(key, row + r, head, d, n, stride);
                kt.template select<8, 16>(r) = kr.template bit_cast_view<uint32_t>();
                vt.template select<16, 2>((r / 2) * 32 + r % 2) =
                    load_attention_row<HD>(value, row + r, head, d, n, stride);
            }
            es::block_store(packed_k + kv_offset + dt * 256, kt.template bit_cast_view<hf>().read());
            es::block_store(packed_v + kv_offset + dt * 256, vt);
        }
    }
};

// Eight queries keep Q and the output accumulators in 48 (HD64) or 60
// (HD72) 64-byte GRFs. Neighboring items read the same cached K/V tiles.
template<int HD>
struct FullAttentionPrepacked : EsimdProps {
    static constexpr int tiles = (HD + 15) / 16;
    const hf *packed_q, *packed_k, *packed_v;
    float* output;
    int n, heads, q_blocks, k_blocks;
    float scale;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int qb = int(it.get_global_id(0)), head = int(it.get_global_id(1));
        if (qb >= q_blocks) return;
        const size_t q_offset = (size_t(head) * q_blocks + qb) * tiles * 128;
        const size_t kv_offset = size_t(head) * k_blocks * tiles * 256;
        constexpr es::properties cached{es::cache_hint_L1<es::cache_hint::cached>,
                                        es::cache_hint_L2<es::cache_hint::cached>, es::alignment<16>};
        es::simd<hf, 128> qt[tiles];
        AttentionRows<HD> rows;
#pragma unroll
        for (int dt = 0; dt < tiles; ++dt) {
            qt[dt] = es::block_load<hf, 128>(packed_q + q_offset + dt * 128);
            rows.accum[dt] = 0.f;
        }
        const es::simd<int, 16> column(0, 1);
        for (int kb = 0; kb < k_blocks; ++kb) {
            const size_t off = kv_offset + size_t(kb) * tiles * 256;
            es::simd<float, 128> scores = 0.f;
#pragma unroll
            for (int dt = 0; dt < tiles; ++dt) {
                auto b = es::block_load<hf, 256>(packed_k + off + dt * 256, cached);
                scores = xmx::dpas<8, 8, float>(scores, b, qt[dt]);
            }
            auto prob = rows.template probabilities<true>(scores, scale, column + kb * 16 < n);
#pragma unroll
            for (int dt = 0; dt < tiles; ++dt) {
                auto b = es::block_load<hf, 256>(packed_v + off + dt * 256, cached);
                rows.accum[dt] = xmx::dpas<8, 8, float>(rows.accum[dt], b, prob);
            }
        }
        rows.store(output, qb * 8, n, heads, head);
    }
};

template<int HD>
inline sycl::event launch_attention(sycl::queue& q, const float* qp, const float* kp, const float* vp,
                                    float* out, int n, int nh, int stride, float scale,
                                    void* scratch, size_t scratch_bytes) {
    constexpr size_t tiles = (HD + 15) / 16;
    const int qb = 1 + (n - 1) / 8, kb = 1 + (n - 1) / 16;
    const size_t q_per_head = size_t(qb) * tiles * 128, kv_per_head = size_t(kb) * tiles * 256;
    const size_t bytes_per_head = (q_per_head + 2 * kv_per_head) * sizeof(hf);
    if (scratch && !(reinterpret_cast<uintptr_t>(scratch) & 15u) && scratch_bytes / bytes_per_head >= size_t(nh)) {
        hf* pq = static_cast<hf*>(scratch);
        hf* pk = pq + nh * q_per_head;
        hf* pv = pk + nh * kv_per_head;
        const auto groups = [nh](int blocks) {
            return sycl::nd_range<2>({(size_t(blocks) + 3) / 4 * 4, size_t(nh)}, {4, 1});
        };
        q.parallel_for(groups(kb), PackQkvAttnKernel<HD>{{}, qp, kp, vp, pq, pk, pv, n, stride, qb, kb});
        return q.parallel_for(groups(qb), FullAttentionPrepacked<HD>{{}, pq, pk, pv, out, n, nh, qb, kb, scale});
    }
    const sycl::nd_range<2> range({(size_t(n) + 63) / 64 * 8, size_t(nh)}, {8, 1});
    return q.parallel_for(range, FullAttention<HD>{{}, qp, kp, vp, out, n, nh, stride, scale});
}

// Optional device scratch must be disjoint from the inputs and output through completion.
inline sycl::event attention(sycl::queue& q, const float* qp, const float* kp, const float* vp,
                             float* out, int n, int nh, int hd, int qkv_stride, float scale,
                             void* scratch = nullptr, size_t scratch_bytes = 0) {
    if (!q.is_in_order()) throw std::logic_error("ViT attention requires an in-order queue");
    if (n <= 0 || nh <= 0 || (hd != 64 && hd != 72) || qkv_stride / hd < nh)
        throw std::invalid_argument("invalid ViT attention dimensions");
    if (hd == 64)
        return launch_attention<64>(q, qp, kp, vp, out, n, nh, qkv_stride, scale, scratch, scratch_bytes);
    return launch_attention<72>(q, qp, kp, vp, out, n, nh, qkv_stride, scale, scratch, scratch_bytes);
}

} // namespace b70::vit_xe2
