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

// One ESIMD item computes eight tokens by sixteen output channels. Bound the
// 2D surface by M so the final A load zero-fills rows outside the image.
template<class WT>
struct Gemm : EsimdProps {
    const WT* w;
    const float* x;
    float* y;
    const float *bias, *scale;
    int rows, cols, n;
    bool add_to_y;

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        using operand = std::conditional_t<std::is_same_v<WT, hf>, hf, bf>;
        const int r0 = int(it.get_global_id(0)) * 16;
        const int m0 = int(it.get_global_id(1)) * 8;
        if (r0 >= rows) return;
        const unsigned xp = unsigned(cols * sizeof(float)) - 1;
        const unsigned wp = unsigned(cols * sizeof(WT)) - 1;
        es::simd<float, 128> acc = 0.0f;
        for (int k = 0; k < cols; k += 16) {
            auto a = esx::lsc_load_2d<float, 16, 8>(x, xp, n - 1, xp, k, m0);
            if constexpr (std::is_same_v<operand, hf>) {
                a = es::min<float>(es::max<float>(a, -65504.0f), 65504.0f);
            }
            const auto ah = es::convert<operand>(a);
            const auto al = es::convert<operand>(a - es::convert<float>(ah));
            es::simd<operand, 256> b;
            if constexpr (std::is_same_v<WT, float>) {
                // Transpose the two halves of the F32 tile, then interleave
                // adjacent K values into DPAS operand B ([k/2][channel][2]).
                es::simd<operand, 256> residual;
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
                acc = xmx::dpas<8, 8, float>(acc, residual, ah);
                acc = xmx::dpas<8, 8, float>(acc, residual, al);
            } else {
                auto pairs = esx::lsc_load_2d<uint32_t, 8, 16, 1, true>(
                    reinterpret_cast<const uint32_t*>(w), wp, rows - 1, wp, k / 2, r0);
                b = pairs.template bit_cast_view<operand>();
            }
            acc = xmx::dpas<8, 8, float>(acc, b, ah);
            acc = xmx::dpas<8, 8, float>(acc, b, al);
        }
        es::simd<float, 16> biasv = 0.f, scalev = 1.f;
        if (bias) biasv = es::block_load<float, 16>(bias + r0);
        if (scale) scalev = es::block_load<float, 16>(scale + r0);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (m0 + i < n) {
                auto* dst = y + size_t(m0 + i) * rows + r0;
                es::simd<float, 16> v = (acc.template select<16, 1>(i * 16).read() + biasv) * scalev;
                if (add_to_y) v += es::block_load<float, 16>(dst);
                es::block_store(dst, v);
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
    const size_t nt = size_t(rows) / 16;
    const sycl::nd_range<2> range({(nt + 3) / 4 * 4, (size_t(n) + 7) / 8}, {4, 1});
    auto event = q.parallel_for(range, Gemm<WT>{{}, w, x, y, bias, scale, rows, cols, n, add_to_y});
    if (activation == Activation::none) return event;
    const size_t count = size_t(n) * rows;
    return q.parallel_for(sycl::nd_range<1>((count + 127) / 128 * 128, 128),
                          Gelu{y, count, activation});
}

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

    ESIMD_INLINE es::simd<hf, 16> load_row(const float* ptr, int row, int head, int d) const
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

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<qbase + wg * tiles * 128 * sizeof(hf)>();
        const int lid = int(it.get_local_id(0)), head = int(it.get_group(1));
        const int m0 = (int(it.get_group(0)) * wg + lid) * 8;
        const unsigned qoff = qbase + lid * tiles * 128 * sizeof(hf);
        es::simd<float, 128> accum[tiles];
#pragma unroll
        for (int dt = 0; dt < tiles; ++dt) {
            es::simd<hf, 128> qt;
#pragma unroll
            for (int r = 0; r < 8; ++r)
                qt.template select<16, 1>(r * 16) = load_row(query, m0 + r, head, 16 * dt);
            es::slm_block_store<hf, 128>(qoff + dt * 128 * sizeof(hf), qt);
            accum[dt] = 0.0f;
        }
        es::simd<float, 8> maximum = -std::numeric_limits<float>::infinity(), sum = 0.f;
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
                        auto krow = load_row(key, kr + j, head, 16 * dt);
                        es::simd<uint32_t, 8> packed = krow.template bit_cast_view<uint32_t>();
                        es::slm_scatter<uint32_t, 8>(
                            kpair_offset + unsigned(off + (pair % 8 * 2 + j) * sizeof(uint32_t)), packed);
                    }
                    es::simd<hf, 32> vp;
                    vp.template select<16, 2>(0) = load_row(value, kr, head, 16 * dt);
                    vp.template select<16, 2>(1) = load_row(value, kr + 1, head, 16 * dt);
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
                es::simd<hf, 128> prob;
                const auto valid = column + (k0 + 16 * half) < n;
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
#pragma unroll
                    for (int dt = 0; dt < tiles; ++dt)
                        accum[dt].template select<16, 1>(r * 16) *= alpha;
                }
#pragma unroll
                for (int dt = 0; dt < tiles; ++dt) {
                    auto b = es::slm_block_load<hf, 256>(vbase + (half * tiles + dt) * tile_bytes);
                    accum[dt] = xmx::dpas<8, 8, float>(accum[dt], b, prob);
                }
            }
            es::barrier();
        }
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

inline sycl::event attention(sycl::queue& q, const float* qp, const float* kp, const float* vp,
                             float* out, int n, int nh, int hd, int qkv_stride, float scale) {
    if (!q.is_in_order()) throw std::logic_error("ViT attention requires an in-order queue");
    if (n <= 0 || nh <= 0 || (hd != 64 && hd != 72) || qkv_stride < nh * hd)
        throw std::invalid_argument("invalid ViT attention dimensions");
    const sycl::nd_range<2> range({(size_t(n) + 63) / 64 * 8, size_t(nh)}, {8, 1});
    if (hd == 64)
        return q.parallel_for(range, FullAttention<64>{{}, qp, kp, vp, out, n, nh, qkv_stride, scale});
    return q.parallel_for(range, FullAttention<72>{{}, qp, kp, vp, out, n, nh, qkv_stride, scale});
}

} // namespace b70::vit_xe2
