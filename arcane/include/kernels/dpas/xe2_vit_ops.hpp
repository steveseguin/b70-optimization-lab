#pragma once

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

// fast_fp16: the caller's precision mode (::b70::vit_fast_fp16_enabled()). The default is the exact 2-pass kernel.
template<class WT>
inline sycl::event matmul(sycl::queue& q, const WT* w, const float* x, float* y,
                          const float* bias, const float* scale, int rows, int cols,
                          int n, bool add_to_y, Activation activation, bool fast_fp16 = false) {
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
    // Balanced / speed (fast_fp16) run 16-bit weights 1-pass; F32 weights and
    // lossless keep the exact 2-pass kernel (no Gemm<float, true> is ever instantiated).
    (void)fast_fp16;
    sycl::event event;
    if constexpr (!std::is_same_v<WT, float>) {
        if (fast_fp16)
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

// ---- Wave-75M5J: fused FP16-weight GEMMs ----
//
// They read the row-major [N][K] FP16 weights through the hardware 2D VNNI transpose. All launchers below are templates,
// so a model that does not call them gets no extra device kernels.

// FP16 residuals of an FP16-rounded activation are mostly subnormal. 2^11 lifts them into the normal range; the largest
// one (16, next to 65504) becomes 32768, so nothing overflows.
inline constexpr float VIT_LO_SCALE = 2048.0f;
inline constexpr float VIT_INV_LO_SCALE = 1.0f / 2048.0f;

// Host helper: row-major [N][K] -> [N / 16][K / 16][8][16][2], the DPAS operand B order. Partial tiles are zero-filled.
inline void pack_vnni_strip_f16(const hf* src, hf* dst, int N, int K) {
    for (int n0 = 0; n0 < N; n0 += 16)
        for (int k0 = 0; k0 < K; k0 += 16, dst += 256)
            for (int k = 0; k < 16; ++k)
                for (int c = 0; c < 16; ++c)
                    dst[(k / 2) * 32 + c * 2 + k % 2] =
                        n0 + c < N && k0 + k < K ? src[size_t(n0 + c) * size_t(K) + size_t(k0 + k)] : hf(0.0f);
}

// 0.5 x (1 + tanh(z)) = x / (1 + exp(-2 z)), z = sqrt(2 / pi) (x + 0.044715 x^3). The quotient does not cancel for
// negative x, and the clamp keeps exp finite for every finite x. Not bit-identical to Gelu: up to about 5e-7 absolute.
ESIMD_INLINE es::simd<float, 16> gelu_tanh_clamp88(es::simd<float, 16> x) SYCL_ESIMD_FUNCTION {
    es::simd<float, 16> s = x * (x * x * 0.044715f + 1.0f) * (2.0f * 0.7978845608028654f);
    s = es::min<float>(es::max<float>(s, -88.0f), 88.0f);
    es::simd<float, 16> d = es::exp(es::simd<float, 16>(-s)) + 1.0f;
    es::simd<float, 16> res = x / d;
    res.merge(0.0f, x < -12.0f);
    return res;
}

// 0.5 x (1 + erf(x / sqrt(2))) with the Abramowitz & Stegun 7.1.26 polynomial for erfc: up to about 5e-7 absolute.
ESIMD_INLINE es::simd<float, 16> gelu_erf_as7126(es::simd<float, 16> x) SYCL_ESIMD_FUNCTION {
    es::simd<float, 16> u = es::abs<float>(x) * 0.7071067811865475f;
    es::simd<float, 16> t = 1.0f / (u * 0.3275911f + 1.0f);
    es::simd<float, 16> p = t * 1.061405429f - 1.453152027f;
    p = p * t + 1.421413741f;
    p = p * t - 0.284496736f;
    p = p * t + 0.254829592f;
    es::simd<float, 16> e = es::min<float>(u * u, 88.0f);
    es::simd<float, 16> tail = p * t * es::exp(es::simd<float, 16>(-e)) * 0.5f;   // erfc(u) / 2
    es::simd<float, 16> upper = 1.0f - tail;
    tail.merge(upper, x >= 0.0f);
    return x * tail;
}

template<Activation Act>
ESIMD_INLINE es::simd<float, 16> activate(es::simd<float, 16> v) SYCL_ESIMD_FUNCTION {
    if constexpr (Act == Activation::gelu_tanh) return gelu_tanh_clamp88(v);
    else if constexpr (Act == Activation::gelu_erf) return gelu_erf_as7126(v);
    else return v;
}

template<int Size>
ESIMD_INLINE es::simd<float, Size> clamp_f16(es::simd<float, Size> v) SYCL_ESIMD_FUNCTION {
    return es::min<float>(es::max<float>(v, -65504.0f), 65504.0f);
}

// a (within the FP16 range) = hi + lo / VIT_LO_SCALE with scaled residual for FTZ safety.
ESIMD_INLINE void split_f16(es::simd<float, 128> a, es::simd<hf, 128>& hi, es::simd<hf, 128>& lo) SYCL_ESIMD_FUNCTION {
    hi = es::convert<hf>(a);
    lo = es::convert<hf>((a - es::convert<float>(hi)) * VIT_LO_SCALE);
}

// The 16 x 16 weight tile at (row r, column k) in operand B order. Rows past N read as zero.
ESIMD_INLINE es::simd<hf, 256> load_weight_tile(const hf* w, int N, int K, int k, int r) SYCL_ESIMD_FUNCTION {
    const unsigned wp = unsigned(K * sizeof(hf)) - 1;
    auto pairs = esx::lsc_load_2d<uint32_t, 8, 16, 1, true>(
        reinterpret_cast<const uint32_t*>(w), wp, N - 1, wp, k / 2, r);
    return pairs.template bit_cast_view<hf>().read();
}

// Prefetches the NT weight tiles PF_DIST tiles ahead of column k.
template<int NT, int PF_DIST>
ESIMD_INLINE void prefetch_weight_tiles(const hf* w, int N, int K, int k, int r0) SYCL_ESIMD_FUNCTION {
    if constexpr (PF_DIST > 0) {
        if (k + 16 * PF_DIST < K) {
            const unsigned wp = unsigned(K * sizeof(hf)) - 1;
#pragma unroll
            for (int r = 0; r < NT; ++r)
                esx::lsc_prefetch_2d<uint32_t, 8, 16, 1, es::cache_hint::cached, es::cache_hint::cached>(
                    reinterpret_cast<const uint32_t*>(w), wp, N - 1, wp, (k + 16 * PF_DIST) / 2, r0 + 16 * r);
        }
    }
}

// The 8 x 16 activation tile at (row m, column k), clamped to the FP16 range when XT is float. Rows past M read as zero.
template<class XT>
ESIMD_INLINE es::simd<XT, 128> load_activation_tile(const XT* x, int M, int K, int k, int m) SYCL_ESIMD_FUNCTION {
    const unsigned xp = unsigned(K * sizeof(XT)) - 1;
    es::simd<XT, 128> a = esx::lsc_load_2d<XT, 16, 8>(x, xp, M - 1, xp, k, m);
    if constexpr (std::is_same_v<XT, float>) a = clamp_f16<128>(a);
    return a;
}

// Balanced: one DPAS per tile. y = act(W x + b), or y += W x + b. An item owns 8 MT rows by 16 NT columns.
template<int MT, int NT, bool InF16, bool OutF16, bool AddToY, Activation Act, int PF_DIST>
struct GemmRaw1P : EsimdProps {
    static_assert(!(AddToY && OutF16), "the residual stream is FP32");
    using XT = std::conditional_t<InF16, hf, float>;
    using YT = std::conditional_t<OutF16, hf, float>;
    const hf* w;
    const XT* x;
    YT* y;
    const float* bias;
    int M, K, N;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const size_t channel = it.get_global_id(0) * (16 * NT), token = it.get_global_id(1) * (8 * MT);
        if (channel >= size_t(N) || token >= size_t(M)) return;
        const int r0 = int(channel), m0 = int(token);
        es::simd<float, 128> acc[MT][NT];
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int r = 0; r < NT; ++r) acc[m][r] = 0.0f;
        for (int k = 0; k < K; k += 16) {
            prefetch_weight_tiles<NT, PF_DIST>(w, N, K, k, r0);
            es::simd<hf, 128> ah[MT];
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if constexpr (InF16) ah[m] = load_activation_tile<hf>(x, M, K, k, m0 + 8 * m);
                else ah[m] = es::convert<hf>(load_activation_tile<float>(x, M, K, k, m0 + 8 * m));
            }
#pragma unroll
            for (int r = 0; r < NT; ++r) {
                es::simd<hf, 256> b = load_weight_tile(w, N, K, k, r0 + 16 * r);
#pragma unroll
                for (int m = 0; m < MT; ++m) acc[m][r] = xmx::dpas<8, 8, float>(acc[m][r], b, ah[m]);
            }
        }
#pragma unroll
        for (int r = 0; r < NT; ++r) {
            const int c = r0 + r * 16;
            if (c < N) {
                es::simd<float, 16> biasv = 0.0f;
                if (bias) biasv = es::block_load<float, 16>(bias + c);
#pragma unroll
                for (int m = 0; m < MT; ++m)
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (m0 + m * 8 + i < M) {
                            YT* dst = y + size_t(m0 + m * 8 + i) * size_t(N) + c;
                            es::simd<float, 16> v = acc[m][r].template select<16, 1>(i * 16).read() + biasv;
                            v = activate<Act>(v);
                            if constexpr (AddToY) v += es::block_load<float, 16>(dst);
                            if constexpr (OutF16) {
                                es::simd<hf, 16> h = es::convert<hf>(clamp_f16<16>(v));
                                es::block_store(dst, h);
                            } else {
                                es::block_store(dst, v);
                            }
                        }
                    }
            }
        }
    }
};

// Lossless: the FP32 activation is split into an FP16 value and a scaled FP16 residual, each with its own accumulator.
// The same y as GemmRaw1P, FP32 only. MT = NT = 2 fits 128 registers; MT = 4 spills.
template<int MT, int NT, bool AddToY, Activation Act, int PF_DIST>
struct GemmRaw2P : EsimdProps {
    static_assert(Act != Activation::gelu_erf, "lossless erf GELU runs in the separate Gelu kernel");
    const hf* w;
    const float* x;
    float* y;
    const float* bias;
    int M, K, N;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const size_t channel = it.get_global_id(0) * (16 * NT), token = it.get_global_id(1) * (8 * MT);
        if (channel >= size_t(N) || token >= size_t(M)) return;
        const int r0 = int(channel), m0 = int(token);
        es::simd<float, 128> acc_h[MT][NT], acc_l[MT][NT];
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int r = 0; r < NT; ++r) { acc_h[m][r] = 0.0f; acc_l[m][r] = 0.0f; }
        for (int k = 0; k < K; k += 16) {
            prefetch_weight_tiles<NT, PF_DIST>(w, N, K, k, r0);
            es::simd<hf, 128> ah[MT], al[MT];
#pragma unroll
            for (int m = 0; m < MT; ++m) split_f16(load_activation_tile<float>(x, M, K, k, m0 + 8 * m), ah[m], al[m]);
#pragma unroll
            for (int r = 0; r < NT; ++r) {
                es::simd<hf, 256> b = load_weight_tile(w, N, K, k, r0 + 16 * r);
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    acc_h[m][r] = xmx::dpas<8, 8, float>(acc_h[m][r], b, ah[m]);
                    acc_l[m][r] = xmx::dpas<8, 8, float>(acc_l[m][r], b, al[m]);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < NT; ++r) {
            const int c = r0 + r * 16;
            if (c < N) {
                es::simd<float, 16> biasv = 0.0f;
                if (bias) biasv = es::block_load<float, 16>(bias + c);
#pragma unroll
                for (int m = 0; m < MT; ++m)
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        if (m0 + m * 8 + i < M) {
                            float* dst = y + size_t(m0 + m * 8 + i) * size_t(N) + c;
                            es::simd<float, 16> v = acc_h[m][r].template select<16, 1>(i * 16).read() +
                                                    acc_l[m][r].template select<16, 1>(i * 16).read() * VIT_INV_LO_SCALE;
                            v += biasv;
                            v = activate<Act>(v);
                            if constexpr (AddToY) v += es::block_load<float, 16>(dst);
                            es::block_store(dst, v);
                        }
                    }
            }
        }
    }
};

// Q/K/V projection that writes the packed tiles of FullAttentionPrepacked<HD> directly, for `batch` chunks of n_chunk
// rows. w stacks Q, K and V as [3 nh HD][K]. The tiles hold the bytes PackQkvAttnKernel<HD> would write from the same
// FP32 projection. An item owns (part, head, 16 NT channels) x (8 MT rows of one chunk), with the eight accumulators of
// GemmRaw1P<4, 2> or GemmRaw2P<2, 2>; chunk c starts chunk_stride_hf elements after chunk c - 1 in each of pq, pk and pv.
// FP16 inputs/outputs are clamped to ±65504; representable FP16 subnormals are preserved (no software flushing).
template<int HD, int MT, int NT, bool InF16, bool TwoPass, int PF_DIST>
struct GemmPrepackedQkv : EsimdProps {
    static_assert(HD == 64 || HD == 72);
    static_assert((MT == 2 || MT == 4) && NT == 2);
    static_assert(!(InF16 && TwoPass), "an FP16 input has no residual");
    static constexpr int tiles = (HD + 15) / 16, tile_pairs = (tiles + 1) / 2, KB_PER_THREAD = MT / 2;
    using XT = std::conditional_t<InF16, hf, float>;
    const hf* w;
    const XT* x;
    hf *pq, *pk, *pv;
    const float* bias;
    size_t chunk_stride_hf;
    int n_chunk, nh, K, q_blocks, k_blocks;

    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
        const int slot = int(it.get_global_id(0)), kb0 = int(it.get_global_id(1)) * KB_PER_THREAD;
        const size_t chunk = it.get_global_id(2);
        if (slot >= 3 * nh * tile_pairs || kb0 >= k_blocks) return;
        const int dt0 = slot % tile_pairs * 2, head = slot / tile_pairs % nh, part = slot / (tile_pairs * nh);
        const int N = 3 * nh * HD, c0 = (part * nh + head) * HD + dt0 * 16;
        const bool second = tiles % 2 == 0 || dt0 + 1 < tiles;    // the last tile of a 72-wide head stands alone
        const XT* xc = x + chunk * size_t(n_chunk) * size_t(K);   // rows past the chunk read as zero, not as its neighbour
        es::simd<float, 128> acc_h[MT][NT];
        [[maybe_unused]] es::simd<float, 128> acc_l[MT][NT];
#pragma unroll
        for (int m = 0; m < MT; ++m)
#pragma unroll
            for (int r = 0; r < NT; ++r) {
                acc_h[m][r] = 0.0f;
                if constexpr (TwoPass) acc_l[m][r] = 0.0f;
            }
        for (int k = 0; k < K; k += 16) {
            if (second) prefetch_weight_tiles<2, PF_DIST>(w, N, K, k, c0);
            else prefetch_weight_tiles<1, PF_DIST>(w, N, K, k, c0);
            es::simd<hf, 128> ah[MT];
            [[maybe_unused]] es::simd<hf, 128> al[MT];
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                es::simd<XT, 128> a = load_activation_tile<XT>(xc, n_chunk, K, k, kb0 * 16 + 8 * m);
                if constexpr (InF16) ah[m] = a;
                else if constexpr (TwoPass) split_f16(a, ah[m], al[m]);
                else ah[m] = es::convert<hf>(a);
            }
#pragma unroll
            for (int r = 0; r < NT; ++r) {
                if (r == 0 || second) {
                    es::simd<hf, 256> b = load_weight_tile(w, N, K, k, c0 + 16 * r);
#pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        acc_h[m][r] = xmx::dpas<8, 8, float>(acc_h[m][r], b, ah[m]);
                        if constexpr (TwoPass) acc_l[m][r] = xmx::dpas<8, 8, float>(acc_l[m][r], b, al[m]);
                    }
                }
            }
        }

        const es::simd<int, 16> column(0, 1);
#pragma unroll
        for (int r = 0; r < NT; ++r) {
            if (r == 0 || second) {
                // The last tile of a 72-wide head has 8 channels. The other 8 columns belong to the next head (or lie past
                // the matrix) and must be zero in the packed tile; the bias load stops at the head's end.
                const int dt = dt0 + r, r0 = c0 + 16 * r;
                es::simd<float, 16> biasv = 0.0f;
                if (bias) {
                    if (dt * 16 + 16 <= HD) biasv = es::block_load<float, 16>(bias + r0);
                    else biasv.template select<8, 1>(0) = es::block_load<float, 8>(bias + r0);
                }
                const es::simd_mask<16> outside = column >= HD - dt * 16;
#pragma unroll
                for (int off = 0; off < KB_PER_THREAD; ++off) {
                    const int kb = kb0 + off;
                    if (kb < k_blocks) {
                        es::simd<hf, 256> rows = hf(0.0f);
#pragma unroll
                        for (int i = 0; i < 16; ++i) {
                            if (kb * 16 + i < n_chunk) {
                                const int m = off * 2 + i / 8;
                                es::simd<float, 16> v = acc_h[m][r].template select<16, 1>(i % 8 * 16).read();
                                if constexpr (TwoPass)
                                    v += acc_l[m][r].template select<16, 1>(i % 8 * 16).read() * VIT_INV_LO_SCALE;
                                v = clamp_f16<16>(v + biasv);
                                v.merge(0.0f, outside);
                                rows.template select<16, 1>(i * 16) = es::convert<hf>(v);
                            }
                        }
                        store_tile(rows, chunk * chunk_stride_hf, part, head, kb, dt);
                    }
                }
            }
        }
    }

    // One packed tile: channels 16 dt.. of the 16 rows from 16 kb.
    ESIMD_INLINE void store_tile(es::simd<hf, 256> rows, size_t base, int part, int head, int kb, int dt) const
        SYCL_ESIMD_FUNCTION {
        const size_t offset = base + ((size_t(head) * k_blocks + kb) * tiles + dt) * 256;
        if (part == 0) {          // Q: [query][channel], 8 queries per tile
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int qb = kb * 2 + half;
                if (qb < q_blocks) {
                    es::simd<hf, 128> qt = rows.template select<128, 1>(half * 128).read();
                    es::block_store(pq + base + ((size_t(head) * q_blocks + qb) * tiles + dt) * 128, qt);
                }
            }
        } else if (part == 1) {   // K: [channel pair][key][2]
            es::simd<uint32_t, 128> kt;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                es::simd<hf, 16> krow = rows.template select<16, 1>(i * 16).read();
                kt.template select<8, 16>(i) = krow.template bit_cast_view<uint32_t>();
            }
            es::block_store(pk + offset, kt.template bit_cast_view<hf>().read());
        } else {                  // V: [key pair][channel][2]
            es::simd<hf, 256> vt;
#pragma unroll
            for (int i = 0; i < 16; ++i)
                vt.template select<16, 2>((i / 2) * 32 + i % 2) = rows.template select<16, 1>(i * 16).read();
            es::block_store(pv + offset, vt);
        }
    }
};

// The attention half of launch_attention: pq, pk and pv are one chunk's packed tiles.
template<int HD>
inline sycl::event launch_attention_prepacked(sycl::queue& q, const hf* pq, const hf* pk, const hf* pv, float* out,
                                              int n, int nh, float scale) {
    if (!q.is_in_order()) throw std::logic_error("ViT attention requires an in-order queue");
    if (n <= 0 || nh <= 0) throw std::invalid_argument("invalid ViT attention dimensions");
    const int qb = 1 + (n - 1) / 8, kb = 1 + (n - 1) / 16;
    return q.parallel_for(sycl::nd_range<2>({(size_t(qb) + 3) / 4 * 4, size_t(nh)}, {4, 1}),
                          FullAttentionPrepacked<HD>{{}, pq, pk, pv, out, n, nh, qb, kb, scale});
}

// FullAttentionPrepacked for `batch` chunks of n rows in one launch. Chunk c reads its tiles at c * chunk_stride_hf and
// writes rows c * n .. of out; no chunk reads another's tiles. OutF16 (balanced) clamps outputs to ±65504 and rounds to
// FP16 (no software subnormal flushing); the FP32 form has the bits of FullAttentionPrepacked.
template<int HD, bool OutF16>
struct FullAttentionPrepackedBatched : EsimdProps {
    static_assert(HD == 64 || HD == 72);
    static constexpr int tiles = (HD + 15) / 16;
    using YT = std::conditional_t<OutF16, hf, float>;
    const hf *packed_q, *packed_k, *packed_v;
    YT* output;
    size_t chunk_stride_hf;
    int n, heads, q_blocks, k_blocks;
    float scale;

    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
        const int qb = int(it.get_global_id(0)), head = int(it.get_global_id(1));
        const size_t chunk = it.get_global_id(2), base = chunk * chunk_stride_hf;
        if (qb >= q_blocks) return;
        const size_t q_offset = base + (size_t(head) * q_blocks + qb) * tiles * 128;
        const size_t kv_offset = base + size_t(head) * k_blocks * tiles * 256;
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
            es::simd<hf, 128> prob = rows.template probabilities<true>(scores, scale, column + kb * 16 < n);
#pragma unroll
            for (int dt = 0; dt < tiles; ++dt) {
                auto b = es::block_load<hf, 256>(packed_v + off + dt * 256, cached);
                rows.accum[dt] = xmx::dpas<8, 8, float>(rows.accum[dt], b, prob);
            }
        }
        YT* out = output + chunk * size_t(n) * size_t(heads) * HD;
        if constexpr (OutF16) store_f16(rows, out, qb * 8, head);
        else rows.store(out, qb * 8, n, heads, head);
    }

    // AttentionRows::store in FP16.
    ESIMD_INLINE void store_f16(AttentionRows<HD>& rows, hf* out, int m0, int head) const SYCL_ESIMD_FUNCTION {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (m0 + r >= n) break;
            hf* dst = out + (size_t(m0 + r) * heads + head) * HD;
            const float inv = 1.0f / rows.sum[r];
#pragma unroll
            for (int dt = 0; dt < tiles; ++dt) {
                es::simd<float, 16> v = rows.accum[dt].template select<16, 1>(r * 16).read() * inv;
                es::simd<hf, 16> h = es::convert<hf>(clamp_f16<16>(v));
                if (dt * 16 + 16 <= HD) es::block_store(dst + dt * 16, h);
                else es::block_store(dst + dt * 16, h.template select<8, 1>(0).read());
            }
        }
    }
};

// YT is hf (balanced) or float. out is [batch * n_chunk][nh * HD].
template<int HD, class YT>
inline sycl::event launch_attention_prepacked_batched(sycl::queue& q, const hf* pq, const hf* pk, const hf* pv, YT* out,
                                                      size_t chunk_stride_hf, int n_chunk, int batch, int nh,
                                                      float scale) {
    constexpr bool out16 = std::is_same_v<YT, hf>;
    static_assert(out16 || std::is_same_v<YT, float>);
    if (!q.is_in_order()) throw std::logic_error("ViT attention requires an in-order queue");
    if (n_chunk <= 0 || batch <= 0 || nh <= 0) throw std::invalid_argument("invalid ViT attention dimensions");
    constexpr size_t tiles = (HD + 15) / 16;
    const int qb = 1 + (n_chunk - 1) / 8, kb = 1 + (n_chunk - 1) / 16;
    const size_t min_stride = size_t(nh) * (size_t(qb) * tiles * 128 + 2 * size_t(kb) * tiles * 256);
    if ((batch > 1 && (chunk_stride_hf % 8 || chunk_stride_hf < min_stride)) ||
        ((reinterpret_cast<uintptr_t>(pq) | reinterpret_cast<uintptr_t>(pk) | reinterpret_cast<uintptr_t>(pv) |
          reinterpret_cast<uintptr_t>(out)) & 15u) != 0)
        throw std::invalid_argument("invalid ViT packed Q/K/V layout");
    return q.parallel_for(
        sycl::nd_range<3>({(size_t(qb) + 3) / 4 * 4, size_t(nh), size_t(batch)}, {4, 1, 1}),
        FullAttentionPrepackedBatched<HD, out16>{{}, pq, pk, pv, out, chunk_stride_hf, n_chunk, nh, qb, kb, scale});
}

// 2D block loads need 64-byte aligned bases and a pitch of at least 64 bytes; block stores need 16-byte alignment.
inline void check_raw_gemm(const sycl::queue& q, const void* w, const void* x, size_t x_bytes, const void* y,
                           const void* bias, int N, int K, int M) {
    if (!q.is_in_order()) throw std::logic_error("ViT GEMM requires an in-order queue");
    if (N <= 0 || K <= 0 || M <= 0 || N % 16 || K % 16 || size_t(K) * std::min(x_bytes, sizeof(hf)) < 64 ||
        ((reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(x)) & 63u) != 0 ||
        ((reinterpret_cast<uintptr_t>(y) | reinterpret_cast<uintptr_t>(bias)) & 15u) != 0)
        throw std::invalid_argument("invalid ViT XMX matrix dimensions or alignment");
}

template<int MT, int NT, size_t wg_c = 4, size_t wg_m = 2>
inline sycl::nd_range<2> raw_gemm_range(int N, int M) {
    constexpr size_t channels = 16 * NT * wg_c, tokens = 8 * MT * wg_m;
    return {{(size_t(N) + channels - 1) / channels * wg_c, (size_t(M) + tokens - 1) / tokens * wg_m}, {wg_c, wg_m}};
}

// Prefetching two tiles ahead wins on matrices that stay in L2 and loses on the ones that stream from memory.
inline bool raw_1p_prefetches(int N, int K) { return N <= 4304 && K <= 4304; }
inline bool raw_2p_prefetches(int N, int K) { return N <= 4304 && K <= 4608; }

// y = act(W x + b), or y += W x + b. add_to_y with an activation is refused: matmul would activate the sum instead.
template<class XT, class YT>
inline sycl::event matmul_raw_1p(sycl::queue& q, const hf* w, const XT* x, YT* y, const float* bias, int rows, int cols,
                                 int n, bool add_to_y, Activation activation) {
    constexpr bool in16 = std::is_same_v<XT, hf>, out16 = std::is_same_v<YT, hf>;
    static_assert((in16 || std::is_same_v<XT, float>) && (out16 || std::is_same_v<YT, float>));
    check_raw_gemm(q, w, x, sizeof(XT), y, bias, rows, cols, n);
    if (add_to_y && (out16 || activation != Activation::none))
        throw std::invalid_argument("ViT GEMM adds only to an FP32 output without activation");
    // 32 x 32 items leave most threads idle on a small output, so it gets twice as many items of half the rows.
    const bool narrow = n <= 256 && rows <= 1152;
    const auto range = narrow ? raw_gemm_range<2, 2, 2, 4>(rows, n) : raw_gemm_range<4, 2>(rows, n);
    const auto launch = [&]<bool Add, Activation Act>() {
        const auto submit = [&]<int MT, int PF>() {
            return q.parallel_for(range, GemmRaw1P<MT, 2, in16, out16, Add, Act, PF>{{}, w, x, y, bias, n, cols, rows});
        };
        if (raw_1p_prefetches(rows, cols))
            return narrow ? submit.template operator()<2, 2>() : submit.template operator()<4, 2>();
        return narrow ? submit.template operator()<2, 0>() : submit.template operator()<4, 0>();
    };
    if constexpr (!out16) {
        if (add_to_y) return launch.template operator()<true, Activation::none>();
    }
    switch (activation) {
        case Activation::gelu_tanh: return launch.template operator()<false, Activation::gelu_tanh>();
        case Activation::gelu_erf: return launch.template operator()<false, Activation::gelu_erf>();
        default: return launch.template operator()<false, Activation::none>();
    }
}

// Balanced, FP16 activations in (already clamped). YT is hf or float.
template<class YT>
inline sycl::event matmul_raw_f16_in(sycl::queue& q, const hf* w, const hf* x, YT* y, const float* bias, int rows,
                                     int cols, int n, bool add_to_y, Activation activation) {
    return matmul_raw_1p(q, w, x, y, bias, rows, cols, n, add_to_y, activation);
}

// Balanced, FP32 activations in, rounded once. YT is hf or float.
template<class YT>
inline sycl::event matmul_raw_f32_in(sycl::queue& q, const hf* w, const float* x, YT* y, const float* bias, int rows,
                                     int cols, int n, bool add_to_y, Activation activation) {
    return matmul_raw_1p(q, w, x, y, bias, rows, cols, n, add_to_y, activation);
}

// Lossless. The tanh GELU is fused; the erf GELU stays the exact Gelu kernel, launched after the GEMM.
template<class WT>
inline sycl::event matmul_raw_2p(sycl::queue& q, const WT* w, const float* x, float* y, const float* bias, int rows,
                                 int cols, int n, bool add_to_y, Activation activation) {
    static_assert(std::is_same_v<WT, hf>, "the weights must be FP16");
    constexpr int MT = 2, NT = 2;
    check_raw_gemm(q, w, x, sizeof(float), y, bias, rows, cols, n);
    if (add_to_y && activation != Activation::none)
        throw std::invalid_argument("ViT GEMM adds only to an FP32 output without activation");
    const auto range = raw_gemm_range<MT, NT>(rows, n);
    const auto launch = [&]<bool Add, Activation Act>() {
        if (raw_2p_prefetches(rows, cols))
            return q.parallel_for(range, GemmRaw2P<MT, NT, Add, Act, 2>{{}, w, x, y, bias, n, cols, rows});
        return q.parallel_for(range, GemmRaw2P<MT, NT, Add, Act, 0>{{}, w, x, y, bias, n, cols, rows});
    };
    if (add_to_y) return launch.template operator()<true, Activation::none>();
    if (activation == Activation::gelu_tanh) return launch.template operator()<false, Activation::gelu_tanh>();
    const sycl::event event = launch.template operator()<false, Activation::none>();
    if (activation == Activation::none) return event;
    const size_t count = size_t(n) * size_t(rows);
    return q.parallel_for(sycl::nd_range<1>((count + 127) / 128 * 128, 128), Gelu{y, count, activation});
}

// See GemmPrepackedQkv. x is [batch * n_chunk][cols]; two_pass (lossless) needs FP32 activations.
template<int HD, class XT>
inline sycl::event matmul_prepacked_qkv(sycl::queue& q, const hf* w, const XT* x, hf* pq, hf* pk, hf* pv,
                                        const float* bias, size_t chunk_stride_hf, int n_chunk, int batch, int nh,
                                        int cols, bool two_pass) {
    constexpr bool in16 = std::is_same_v<XT, hf>;
    static_assert(in16 || std::is_same_v<XT, float>);
    if (batch <= 0 || nh <= 0) throw std::invalid_argument("invalid ViT attention dimensions");
    const int64_t rows64 = int64_t(3) * int64_t(nh) * int64_t(HD);
    if (rows64 <= 0 || rows64 > std::numeric_limits<int>::max())
        throw std::invalid_argument("invalid ViT attention dimensions");
    const int rows = int(rows64);
    check_raw_gemm(q, w, x, sizeof(XT), pq, bias, rows, cols, n_chunk);
    const int qb = 1 + (n_chunk - 1) / 8, kb = 1 + (n_chunk - 1) / 16;
    constexpr size_t tiles = (HD + 15) / 16;
    const size_t min_stride = size_t(nh) * (size_t(qb) * tiles * 128 + 2 * size_t(kb) * tiles * 256);
    // Every chunk's rows must start on a 64-byte boundary, and its tiles on a 16-byte one without overlap.
    if ((batch > 1 && (size_t(n_chunk) * size_t(cols) * sizeof(XT) % 64 || chunk_stride_hf % 8 ||
                       chunk_stride_hf < min_stride)) ||
        ((reinterpret_cast<uintptr_t>(pk) | reinterpret_cast<uintptr_t>(pv)) & 15u) != 0)
        throw std::invalid_argument("invalid ViT packed Q/K/V layout");
    const auto launch = [&]<int MT, bool TwoPass, int PF>() {
        using Kernel = GemmPrepackedQkv<HD, MT, 2, in16, TwoPass, PF>;
        const size_t slots = size_t(3 * nh * Kernel::tile_pairs);
        const size_t items = (size_t(kb) + Kernel::KB_PER_THREAD - 1) / Kernel::KB_PER_THREAD;
        return q.parallel_for(sycl::nd_range<3>({(slots + 3) / 4 * 4, (items + 1) / 2 * 2, size_t(batch)}, {4, 2, 1}),
                              Kernel{{}, w, x, pq, pk, pv, bias, chunk_stride_hf, n_chunk, nh, cols, qb, kb});
    };
    if (two_pass) {
        if constexpr (in16) throw std::invalid_argument("two-pass ViT GEMM needs FP32 activations");
        else return raw_2p_prefetches(rows, cols) ? launch.template operator()<2, true, 2>()
                                                  : launch.template operator()<2, true, 0>();
    }
    return raw_1p_prefetches(rows, cols) ? launch.template operator()<4, false, 2>()
                                         : launch.template operator()<4, false, 0>();
}

} // namespace b70::vit_xe2
