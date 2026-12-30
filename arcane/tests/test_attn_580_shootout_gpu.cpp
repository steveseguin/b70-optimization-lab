// Standalone Card-0 B70 Shootout for Issue #580 Stage 2:
// Direct 16-bit FP16 KV XMX DPAS Split-K vs ESIMD SLM Split-K vs Shipped V0
//
// Shapes:
//   1. Muse 1.5 global:     H=32, KVH=2 (G=16), HD=128 (TP1; identical G=16 per KV head as TP2 16/1)
//   2. Qwen3.5/3.8-27B:     H=24, KVH=4 (G=6),  HD=256 (currently falls back to V0 in prod!)
//   3. Qwen3.5-9B:          H=16, KVH=4 (G=4),  HD=256 (head-to-head vs shipped E7!)
//
// Decoupled: includes ONLY kernels/attention/xe2_gqa_splitk.hpp + SYCL/ESIMD/XMX headers.
// All arms share GqaSplitKMergeKernel<HD> for apples-to-apples part+merge timing.

#include "kernels/attention/xe2_gqa_splitk.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace shootout {

namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using hf = sycl::half;

inline constexpr float kLog2e = 1.4426950408889634f;
inline constexpr float kLn2   = 0.6931471805599453f;
inline constexpr float kNegInf = -1.0e38f;

// -----------------------------------------------------------------------------
// Arm B: Generalized ESIMD cooperative GROUP-head SLM Split-K part kernel
// (HD=128 GROUP=16 -> 8 KiB SLM; HD=256 GROUP=6 -> 6 KiB SLM; HD=256 GROUP=4 = E7)
// -----------------------------------------------------------------------------
template <int HD, int GROUP>
struct GqaSplitKPartEsimdSlmGenKernel {
    static_assert(HD == 128 || HD == 256);
    static_assert(GROUP >= 2 && GROUP <= 16);
    static constexpr int CH = HD / 128; // 1 for HD=128, 2 for HD=256
    static constexpr uint32_t kRowBytes = static_cast<uint32_t>(HD * sizeof(hf));
    static constexpr uint32_t kVOff = static_cast<uint32_t>(GROUP) * kRowBytes;
    static constexpr uint32_t kSlmBytes = 2u * kVOff;

    const float* Q;
    const hf* k_f16;
    const hf* v_f16;
    float* part_o;
    float* part_ms;
    int M, pos0, n_heads, n_kv_heads, gqa_ratio, n_splits, swa_window;
    float scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<kSlmBytes>();
        const int wg = static_cast<int>(it.get_group(0));
        const int lid = static_cast<int>(it.get_local_id(0)); // 0..GROUP-1
        const int sp = wg % n_splits;
        const int tmp = wg / n_splits;
        const int hg_cnt = n_heads / GROUP;
        const int hg = tmp % hg_cnt;
        const int m = tmp / hg_cnt;
        const int h = hg * GROUP + lid;
        const int kvh = (hg * GROUP) / gqa_ratio; // uniform across WG (gqa_ratio % GROUP == 0)

        const int64_t end = static_cast<int64_t>(pos0) + m + 1;
        const int64_t start = (swa_window > 0 && end > swa_window) ? end - swa_window : 0;
        const int64_t row_len = end - start;
        const int64_t row_block = (row_len + n_splits - 1) / n_splits;
        const int64_t k0 = start + static_cast<int64_t>(sp) * row_block;
        const int64_t k1 = std::min(end, k0 + row_block);

        const size_t head_idx = static_cast<size_t>(m) * n_heads + h;
        const size_t part_idx = head_idx * n_splits + sp;
        float* po = part_o + part_idx * HD;

        if (k0 >= k1) {
            part_ms[part_idx * 2] = kNegInf;
            part_ms[part_idx * 2 + 1] = 0.0f;
            const es::simd<float, 128> z = 0.0f;
            #pragma unroll
            for (int c = 0; c < CH; ++c) es::block_store<float, 128>(po + c * 128, z);
            return;
        }

        const float* qp = Q + head_idx * HD;
        es::simd<float, 128> q[CH];
        es::simd<float, 128> acc[CH];
        #pragma unroll
        for (int c = 0; c < CH; ++c) {
            q[c] = es::block_load<float, 128>(qp + c * 128);
            acc[c] = 0.0f;
        }

        float max_s = -std::numeric_limits<float>::infinity();
        float sum_e = 0.0f;
        const size_t kv_dim = static_cast<size_t>(n_kv_heads) * HD;
        const size_t kvh_off = static_cast<size_t>(kvh) * HD;

        for (int64_t t = k0; t < k1; t += GROUP) {
            const int64_t tl = t + lid;
            if (tl < k1) {
                const size_t o = static_cast<size_t>(tl) * kv_dim + kvh_off;
                const uint32_t soff = static_cast<uint32_t>(lid) * kRowBytes;
                #pragma unroll
                for (int c = 0; c < CH; ++c) {
                    es::slm_block_store<hf, 128>(soff + c * 256u, es::block_load<hf, 128>(k_f16 + o + c * 128));
                    es::slm_block_store<hf, 128>(kVOff + soff + c * 256u, es::block_load<hf, 128>(v_f16 + o + c * 128));
                }
            }
            es::barrier();
            const int cnt = static_cast<int>(std::min<int64_t>(GROUP, k1 - t));
            for (int j = 0; j < cnt; ++j) {
                const uint32_t soff = static_cast<uint32_t>(j) * kRowBytes;
                es::simd<float, 128> prod = 0.0f;
                #pragma unroll
                for (int c = 0; c < CH; ++c) {
                    const es::simd<hf, 128> kh = es::slm_block_load<hf, 128>(soff + c * 256u);
                    prod += q[c] * es::simd<float, 128>(kh);
                }
                const float score = es::reduce<float>(prod, std::plus<>{}) * scale;
                if (score > max_s) {
                    const float al = (sum_e > 0.0f) ? es::exp(max_s - score) : 0.0f;
                    sum_e = sum_e * al + 1.0f;
                    max_s = score;
                    #pragma unroll
                    for (int c = 0; c < CH; ++c) {
                        const es::simd<hf, 128> vh = es::slm_block_load<hf, 128>(kVOff + soff + c * 256u);
                        acc[c] = acc[c] * al + es::simd<float, 128>(vh);
                    }
                } else if (std::isnan(score) || std::isnan(max_s)) {
                    const float nan = std::numeric_limits<float>::quiet_NaN();
                    max_s = nan; sum_e = nan;
                    #pragma unroll
                    for (int c = 0; c < CH; ++c) acc[c] = nan;
                } else if (score > -std::numeric_limits<float>::infinity()) {
                    const float bt = (score == max_s) ? 1.0f : es::exp(score - max_s);
                    sum_e += bt;
                    if (bt > 0.0f) {
                        #pragma unroll
                        for (int c = 0; c < CH; ++c) {
                            const es::simd<hf, 128> vh = es::slm_block_load<hf, 128>(kVOff + soff + c * 256u);
                            acc[c] += es::simd<float, 128>(vh) * bt;
                        }
                    }
                }
            }
            if (t + GROUP < k1) es::barrier();
        }
        #pragma unroll
        for (int c = 0; c < CH; ++c) es::block_store<float, 128>(po + c * 128, acc[c]);
        part_ms[part_idx * 2] = max_s;
        part_ms[part_idx * 2 + 1] = sum_e;
    }
};

// -----------------------------------------------------------------------------
// Arm C1: Direct 16-bit FP16 KV XMX DPAS Split-K for HD=128 (zero SLM, IN_FLIGHT=2)
// Packs aggregate query rows (m, h_in_group) for one KV head into BQ=8 XMX M-rows.
// For G=16 (Muse TP1 32/2 & TP2 16/1): Q_eff = 16*M -> 2*M full tiles (100% XMX util!).
// -----------------------------------------------------------------------------
template <int IN_FLIGHT = 2>
struct GqaSplitKPartDpas128Kernel {
    static constexpr int BQ = 8, BK = 16, HD = 128, DT = HD / 16; // DT=8
    static_assert(DT % IN_FLIGHT == 0);

    const float* Q;
    const hf* k_f16;
    const hf* v_f16;
    float* part_o;
    float* part_ms;
    int M, pos0, n_heads, n_kv_heads, gqa_ratio, n_splits;
    float scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int gid = static_cast<int>(it.get_global_id(0));
        const int sp = gid % n_splits;
        const int tmp = gid / n_splits;
        const int q_eff = gqa_ratio * M;
        const int q_tiles = (q_eff + BQ - 1) / BQ;
        const int qt = tmp % q_tiles;
        const int kvh = tmp / q_tiles;

        const int64_t max_end = static_cast<int64_t>(pos0) + M;
        const int64_t total_tiles = (max_end + BK - 1) / BK;
        const int64_t tb = (static_cast<int64_t>(sp) * total_tiles) / n_splits;
        const int64_t te = (static_cast<int64_t>(sp + 1) * total_tiles) / n_splits;

        if (tb >= te) {
            #pragma unroll
            for (int r = 0; r < BQ; ++r) {
                const int idx = qt * BQ + r;
                if (idx >= q_eff) continue;
                const int m = idx / gqa_ratio;
                const int h = kvh * gqa_ratio + (idx % gqa_ratio);
                const size_t head_idx = static_cast<size_t>(m) * n_heads + h;
                const size_t part_idx = head_idx * n_splits + sp;
                part_ms[part_idx * 2] = kNegInf;
                part_ms[part_idx * 2 + 1] = 0.0f;
                const es::simd<float, 16> z = 0.0f;
                #pragma unroll
                for (int dt = 0; dt < DT; ++dt)
                    es::block_store<float, 16>(part_o + part_idx * HD + dt * 16, z);
            }
            return;
        }

        es::simd<hf, BQ * 16> q[DT];
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) q[dt] = hf(0.0f);
        int min_end = std::numeric_limits<int>::max();
        #pragma unroll
        for (int r = 0; r < BQ; ++r) {
            const int idx = qt * BQ + r;
            if (idx >= q_eff) continue;
            const int m = idx / gqa_ratio;
            const int h = kvh * gqa_ratio + (idx % gqa_ratio);
            const int re = pos0 + m + 1;
            if (re < min_end) min_end = re;
            const float* qp = Q + (static_cast<size_t>(m) * n_heads + h) * HD;
            #pragma unroll
            for (int dt = 0; dt < DT; ++dt)
                q[dt].template select<16, 1>(r * 16) = es::convert<hf>(es::block_load<float, 16>(qp + dt * 16));
        }

        const auto* k_base = reinterpret_cast<const uint32_t*>(k_f16 + static_cast<size_t>(kvh) * HD);
        const hf* v_base = v_f16 + static_cast<size_t>(kvh) * HD;
        const unsigned surf_w = static_cast<unsigned>(128 * sizeof(hf)) - 1u;
        const unsigned kv_pitch = static_cast<unsigned>(n_kv_heads * HD * sizeof(hf)) - 1u;
        const unsigned kv_rows = static_cast<unsigned>(max_end) - 1u;

        es::simd<float, BQ * 16> acc[DT];
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) acc[dt] = 0.0f;
        es::simd<float, BQ> top = kNegInf;
        es::simd<float, BQ> sum = 0.0f;
        const float scale_l2 = scale * kLog2e;

        #pragma unroll 1
        for (int64_t ti = tb; ti < te; ++ti) {
            const int k0 = static_cast<int>(ti * BK);
            es::simd<float, BQ * 16> s = 0.0f;
            #pragma unroll
            for (int d0 = 0; d0 < DT; d0 += IN_FLIGHT) {
                es::simd<hf, 256> b[IN_FLIGHT];
                #pragma unroll
                for (int j = 0; j < IN_FLIGHT; ++j) {
                    es::simd<uint32_t, 128> w = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                        k_base, surf_w, kv_rows, kv_pitch, (d0 + j) * 8, k0);
                    b[j] = w.template bit_cast_view<hf>().read();
                }
                #pragma unroll
                for (int j = 0; j < IN_FLIGHT; ++j)
                    s = xmx::dpas<8, BQ, float>(s, b[j], q[d0 + j]);
            }
            s *= scale_l2;

            const bool whole = (k0 + BK <= min_end);
            es::simd<float, BQ> new_top, mass;
            #pragma unroll
            for (int r = 0; r < BQ; ++r) {
                es::simd<float, 16> sr = s.template select<16, 1>(r * 16).read();
                if (!whole) {
                    const int idx = qt * BQ + r;
                    const int re = (idx < q_eff) ? (pos0 + (idx / gqa_ratio) + 1) : 0;
                    const es::simd<int32_t, 16> cols(k0, 1);
                    sr.merge(kNegInf, cols >= re);
                }
                const float t = std::max(float(top[r]), es::hmax<float>(sr));
                sr -= t;
                new_top[r] = t;
                s.template select<16, 1>(r * 16) = sr;
            }
            s = es::exp2(s);
            if (!whole) {
                const es::simd<int32_t, 16> cols(k0, 1);
                #pragma unroll
                for (int r = 0; r < BQ; ++r) {
                    const int idx = qt * BQ + r;
                    const int re = (idx < q_eff) ? (pos0 + (idx / gqa_ratio) + 1) : 0;
                    s.template select<16, 1>(r * 16).merge(0.0f, cols >= re);
                }
            }
            #pragma unroll
            for (int r = 0; r < BQ; ++r)
                mass[r] = es::reduce<float>(es::simd<float, 16>(s.template select<16, 1>(r * 16)), std::plus<>{});
            const es::simd<hf, BQ * 16> p = es::convert<hf>(s);
            const es::simd<float, BQ> alpha = es::exp2(es::simd<float, BQ>(top - new_top));
            sum = sum * alpha + mass;
            top = new_top;
            if ((alpha != 1.0f).any()) {
                #pragma unroll
                for (int r = 0; r < BQ; ++r) {
                    const float f = alpha[r];
                    #pragma unroll
                    for (int dt = 0; dt < DT; ++dt) acc[dt].template select<16, 1>(r * 16) *= f;
                }
            }
            #pragma unroll
            for (int d0 = 0; d0 < DT; d0 += IN_FLIGHT) {
                es::simd<hf, 256> b[IN_FLIGHT];
                #pragma unroll
                for (int j = 0; j < IN_FLIGHT; ++j) {
                    b[j] = esx::lsc_load_2d<hf, 16, 16, 1, false, true>(
                        v_base, surf_w, kv_rows, kv_pitch, (d0 + j) * 16, k0);
                }
                #pragma unroll
                for (int j = 0; j < IN_FLIGHT; ++j)
                    acc[d0 + j] = xmx::dpas<8, BQ, float>(acc[d0 + j], b[j], p);
            }
        }

        #pragma unroll
        for (int r = 0; r < BQ; ++r) {
            const int idx = qt * BQ + r;
            if (idx >= q_eff) continue;
            const int m = idx / gqa_ratio;
            const int h = kvh * gqa_ratio + (idx % gqa_ratio);
            const size_t head_idx = static_cast<size_t>(m) * n_heads + h;
            const size_t part_idx = head_idx * n_splits + sp;
            float* po = part_o + part_idx * HD;
            #pragma unroll
            for (int dt = 0; dt < DT; ++dt)
                es::block_store<float, 16>(po + dt * 16, acc[dt].template select<16, 1>(r * 16).read());
            part_ms[part_idx * 2] = float(top[r]) * kLn2;
            part_ms[part_idx * 2 + 1] = float(sum[r]);
        }
    }
};

// -----------------------------------------------------------------------------
// Arm C2: Direct 16-bit FP16 KV XMX DPAS Split-K for HD=256 (2-thread D-sliced)
// Each thread holds 128 dims (DT=8 -> Q=32, acc=64, 0 spills on grf_size<128>!).
// Double-buffered 2048 B SLM exchanges partial S[8x16] with only 1 barrier per 16 keys.
// -----------------------------------------------------------------------------
template <int IN_FLIGHT = 2>
struct GqaSplitKPartDpas256Slice2Kernel {
    static constexpr int BQ = 8, BK = 16, HD = 256, HALF_HD = 128, DT = HALF_HD / 16; // DT=8 per slice
    static constexpr uint32_t kSliceBytes = BQ * BK * sizeof(float); // 512 B
    static constexpr uint32_t kBufBytes = 2u * kSliceBytes;          // 1024 B
    static constexpr uint32_t kSlmBytes = 2u * kBufBytes;            // 2048 B (double-buffered)
    static_assert(DT % IN_FLIGHT == 0);

    const float* Q;
    const hf* k_f16;
    const hf* v_f16;
    float* part_o;
    float* part_ms;
    int M, pos0, n_heads, n_kv_heads, gqa_ratio, n_splits;
    float scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<kSlmBytes>();
        const int wg = static_cast<int>(it.get_group(0));
        const int sid = static_cast<int>(it.get_local_id(0)); // 0 or 1
        const int sp = wg % n_splits;
        const int tmp = wg / n_splits;
        const int q_eff = gqa_ratio * M;
        const int q_tiles = (q_eff + BQ - 1) / BQ;
        const int qt = tmp % q_tiles;
        const int kvh = tmp / q_tiles;

        const int64_t max_end = static_cast<int64_t>(pos0) + M;
        const int64_t total_tiles = (max_end + BK - 1) / BK;
        const int64_t tb = (static_cast<int64_t>(sp) * total_tiles) / n_splits;
        const int64_t te = (static_cast<int64_t>(sp + 1) * total_tiles) / n_splits;

        const int d_base = sid * HALF_HD;
        if (tb >= te) {
            #pragma unroll
            for (int r = 0; r < BQ; ++r) {
                const int idx = qt * BQ + r;
                if (idx >= q_eff) continue;
                const int m = idx / gqa_ratio;
                const int h = kvh * gqa_ratio + (idx % gqa_ratio);
                const size_t head_idx = static_cast<size_t>(m) * n_heads + h;
                const size_t part_idx = head_idx * n_splits + sp;
                if (sid == 0) {
                    part_ms[part_idx * 2] = kNegInf;
                    part_ms[part_idx * 2 + 1] = 0.0f;
                }
                const es::simd<float, 16> z = 0.0f;
                #pragma unroll
                for (int dt = 0; dt < DT; ++dt)
                    es::block_store<float, 16>(part_o + part_idx * HD + d_base + dt * 16, z);
            }
            return;
        }

        es::simd<hf, BQ * 16> q[DT];
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) q[dt] = hf(0.0f);
        int min_end = std::numeric_limits<int>::max();
        #pragma unroll
        for (int r = 0; r < BQ; ++r) {
            const int idx = qt * BQ + r;
            if (idx >= q_eff) continue;
            const int m = idx / gqa_ratio;
            const int h = kvh * gqa_ratio + (idx % gqa_ratio);
            const int re = pos0 + m + 1;
            if (re < min_end) min_end = re;
            const float* qp = Q + (static_cast<size_t>(m) * n_heads + h) * HD + d_base;
            #pragma unroll
            for (int dt = 0; dt < DT; ++dt)
                q[dt].template select<16, 1>(r * 16) = es::convert<hf>(es::block_load<float, 16>(qp + dt * 16));
        }

        const auto* k_base = reinterpret_cast<const uint32_t*>(k_f16 + static_cast<size_t>(kvh) * HD + d_base);
        const hf* v_base = v_f16 + static_cast<size_t>(kvh) * HD + d_base;
        const unsigned surf_w = static_cast<unsigned>(128 * sizeof(hf)) - 1u;
        const unsigned kv_pitch = static_cast<unsigned>(n_kv_heads * HD * sizeof(hf)) - 1u;
        const unsigned kv_rows = static_cast<unsigned>(max_end) - 1u;

        es::simd<float, BQ * 16> acc[DT];
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) acc[dt] = 0.0f;
        es::simd<float, BQ> top = kNegInf;
        es::simd<float, BQ> sum = 0.0f;
        const float scale_l2 = scale * kLog2e;

        int buf_idx = 0;
        #pragma unroll 1
        for (int64_t ti = tb; ti < te; ++ti) {
            const int k0 = static_cast<int>(ti * BK);
            es::simd<float, BQ * 16> s = 0.0f;
            #pragma unroll
            for (int d0 = 0; d0 < DT; d0 += IN_FLIGHT) {
                es::simd<hf, 256> b[IN_FLIGHT];
                #pragma unroll
                for (int j = 0; j < IN_FLIGHT; ++j) {
                    es::simd<uint32_t, 128> w = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                        k_base, surf_w, kv_rows, kv_pitch, (d0 + j) * 8, k0);
                    b[j] = w.template bit_cast_view<hf>().read();
                }
                #pragma unroll
                for (int j = 0; j < IN_FLIGHT; ++j)
                    s = xmx::dpas<8, BQ, float>(s, b[j], q[d0 + j]);
            }
            const uint32_t buf_off = static_cast<uint32_t>(buf_idx) * kBufBytes;
            es::slm_block_store<float, BQ * 16>(buf_off + static_cast<uint32_t>(sid) * kSliceBytes, s);
            es::barrier();
            const uint32_t other_off = buf_off + static_cast<uint32_t>(sid ^ 1) * kSliceBytes;
            #pragma unroll
            for (int r = 0; r < BQ; ++r) {
                s.template select<16, 1>(r * 16) += es::slm_block_load<float, 16>(other_off + static_cast<uint32_t>(r * 64));
            }
            s *= scale_l2;
            buf_idx ^= 1;

            const bool whole = (k0 + BK <= min_end);
            es::simd<float, BQ> new_top, mass;
            #pragma unroll
            for (int r = 0; r < BQ; ++r) {
                es::simd<float, 16> sr = s.template select<16, 1>(r * 16).read();
                if (!whole) {
                    const int idx = qt * BQ + r;
                    const int re = (idx < q_eff) ? (pos0 + (idx / gqa_ratio) + 1) : 0;
                    const es::simd<int32_t, 16> cols(k0, 1);
                    sr.merge(kNegInf, cols >= re);
                }
                const float t = std::max(float(top[r]), es::hmax<float>(sr));
                sr -= t;
                new_top[r] = t;
                s.template select<16, 1>(r * 16) = sr;
            }
            s = es::exp2(s);
            if (!whole) {
                const es::simd<int32_t, 16> cols(k0, 1);
                #pragma unroll
                for (int r = 0; r < BQ; ++r) {
                    const int idx = qt * BQ + r;
                    const int re = (idx < q_eff) ? (pos0 + (idx / gqa_ratio) + 1) : 0;
                    s.template select<16, 1>(r * 16).merge(0.0f, cols >= re);
                }
            }
            #pragma unroll
            for (int r = 0; r < BQ; ++r)
                mass[r] = es::reduce<float>(es::simd<float, 16>(s.template select<16, 1>(r * 16)), std::plus<>{});
            const es::simd<hf, BQ * 16> p = es::convert<hf>(s);
            const es::simd<float, BQ> alpha = es::exp2(es::simd<float, BQ>(top - new_top));
            sum = sum * alpha + mass;
            top = new_top;
            if ((alpha != 1.0f).any()) {
                #pragma unroll
                for (int r = 0; r < BQ; ++r) {
                    const float f = alpha[r];
                    #pragma unroll
                    for (int dt = 0; dt < DT; ++dt) acc[dt].template select<16, 1>(r * 16) *= f;
                }
            }
            #pragma unroll
            for (int d0 = 0; d0 < DT; d0 += IN_FLIGHT) {
                es::simd<hf, 256> b[IN_FLIGHT];
                #pragma unroll
                for (int j = 0; j < IN_FLIGHT; ++j) {
                    b[j] = esx::lsc_load_2d<hf, 16, 16, 1, false, true>(
                        v_base, surf_w, kv_rows, kv_pitch, (d0 + j) * 16, k0);
                }
                #pragma unroll
                for (int j = 0; j < IN_FLIGHT; ++j)
                    acc[d0 + j] = xmx::dpas<8, BQ, float>(acc[d0 + j], b[j], p);
            }
        }

        #pragma unroll
        for (int r = 0; r < BQ; ++r) {
            const int idx = qt * BQ + r;
            if (idx >= q_eff) continue;
            const int m = idx / gqa_ratio;
            const int h = kvh * gqa_ratio + (idx % gqa_ratio);
            const size_t head_idx = static_cast<size_t>(m) * n_heads + h;
            const size_t part_idx = head_idx * n_splits + sp;
            float* po = part_o + part_idx * HD + d_base;
            #pragma unroll
            for (int dt = 0; dt < DT; ++dt)
                es::block_store<float, 16>(po + dt * 16, acc[dt].template select<16, 1>(r * 16).read());
            if (sid == 0) {
                part_ms[part_idx * 2] = float(top[r]) * kLn2;
                part_ms[part_idx * 2 + 1] = float(sum[r]);
            }
        }
    }
};

// -----------------------------------------------------------------------------
// Reference FP64 exact attention for parity verification
// -----------------------------------------------------------------------------
std::vector<double> ref_attention_fp64(
    const std::vector<float>& Q, const std::vector<hf>& K, const std::vector<hf>& V,
    int M, int pos0, int H, int KVH, int HD, float scale) {
    const int G = H / KVH;
    const size_t kv_dim = static_cast<size_t>(KVH) * HD;
    std::vector<double> out(static_cast<size_t>(M) * H * HD, 0.0);
    for (int m = 0; m < M; ++m) {
        const int end = pos0 + m + 1;
        std::vector<double> scores(end);
        for (int h = 0; h < H; ++h) {
            const int kvh = h / G;
            const float* qp = Q.data() + (static_cast<size_t>(m) * H + h) * HD;
            double mx = -std::numeric_limits<double>::infinity();
            for (int t = 0; t < end; ++t) {
                const hf* kp = K.data() + static_cast<size_t>(t) * kv_dim + kvh * HD;
                double d = 0.0;
                for (int i = 0; i < HD; ++i) d += double(qp[i]) * double(float(kp[i]));
                d *= double(scale);
                scores[t] = d;
                if (d > mx) mx = d;
            }
            double se = 0.0;
            for (int t = 0; t < end; ++t) { scores[t] = std::exp(scores[t] - mx); se += scores[t]; }
            double* op = out.data() + (static_cast<size_t>(m) * H + h) * HD;
            const double inv = se > 0.0 ? 1.0 / se : 0.0;
            for (int t = 0; t < end; ++t) {
                const double w = scores[t] * inv;
                const hf* vp = V.data() + static_cast<size_t>(t) * kv_dim + kvh * HD;
                for (int i = 0; i < HD; ++i) op[i] += w * double(float(vp[i]));
            }
        }
    }
    return out;
}

struct ErrStats {
    bool finite = true;
    double max_abs = 0.0;
    double rmse = 0.0;
    double cos = 0.0;
};

ErrStats compare_fp64(const std::vector<float>& got, const std::vector<double>& ref) {
    ErrStats e;
    double sq = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) { e.finite = false; e.max_abs = 1e30; e.rmse = 1e30; return e; }
        const double a = got[i], b = ref[i], d = a - b;
        e.max_abs = std::max(e.max_abs, std::abs(d));
        sq += d * d; dot += a * b; na += a * a; nb += b * b;
    }
    e.rmse = std::sqrt(sq / double(got.size()));
    e.cos = (na > 0.0 && nb > 0.0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
    return e;
}

double ev_ms(const sycl::event& e0, const sycl::event& e1) {
    const uint64_t t0 = e0.get_profiling_info<sycl::info::event_profiling::command_start>();
    const uint64_t t1 = e1.get_profiling_info<sycl::info::event_profiling::command_end>();
    return double(t1 - t0) * 1e-6;
}

enum class Arm { V0, EsimdSlm, DpasSp32, DpasSp64 };

const char* arm_name(Arm a) {
    switch (a) {
        case Arm::V0: return "V0_SIMT_sp32";
        case Arm::EsimdSlm: return "ESIMD_SLM_sp32";
        case Arm::DpasSp32: return "DPAS_F16_sp32";
        case Arm::DpasSp64: return "DPAS_F16_sp64";
    }
    return "?";
}

template <int HD, int GROUP>
std::pair<sycl::event, sycl::event> launch_arm(
    sycl::queue& q, Arm arm, const float* dq, const hf* dk, const hf* dv,
    float* part_o, float* part_ms, float* dout,
    int M, int pos0, int H, int KVH, float scale) {
    using namespace b70::detail;
    const int gqa = H / KVH;
    const int n_splits = (arm == Arm::DpasSp64) ? 64 : 32;
    const int head_groups = (H + kGqaSplitkNsg - 1) / kGqaSplitkNsg;

    sycl::event e0;
    if (arm == Arm::V0) {
        e0 = q.parallel_for(
            sycl::nd_range<1>(size_t(M) * head_groups * n_splits * kGqaSplitkNsg * 16, kGqaSplitkNsg * 16),
            GqaSplitKPartKernel<false, HD>{dq, dk, dv, nullptr, nullptr, nullptr, nullptr,
                part_o, part_ms, M, pos0, H, KVH, gqa, n_splits, 0, scale});
    } else if (arm == Arm::EsimdSlm) {
        if constexpr (HD == 256 && GROUP == 4) {
            e0 = q.parallel_for(
                sycl::nd_range<1>(size_t(M) * H * n_splits, 4),
                GqaSplitKPartEsimd256SlmKernel{dq, dk, dv, part_o, part_ms,
                    M, pos0, H, KVH, gqa, n_splits, 0, scale});
        } else {
            e0 = q.parallel_for(
                sycl::nd_range<1>(size_t(M) * H * n_splits, GROUP),
                GqaSplitKPartEsimdSlmGenKernel<HD, GROUP>{dq, dk, dv, part_o, part_ms,
                    M, pos0, H, KVH, gqa, n_splits, 0, scale});
        }
    } else {
        const int q_eff = gqa * M;
        const int q_tiles = (q_eff + 7) / 8;
        if constexpr (HD == 128) {
            e0 = q.parallel_for(
                sycl::nd_range<1>(size_t(KVH) * q_tiles * n_splits, 1),
                GqaSplitKPartDpas128Kernel<1>{dq, dk, dv, part_o, part_ms,
                    M, pos0, H, KVH, gqa, n_splits, scale});
        } else {
            e0 = q.parallel_for(
                sycl::nd_range<1>(size_t(KVH) * q_tiles * n_splits * 2, 2),
                GqaSplitKPartDpas256Slice2Kernel<1>{dq, dk, dv, part_o, part_ms,
                    M, pos0, H, KVH, gqa, n_splits, scale});
        }
    }
    sycl::event e1 = q.parallel_for(
        sycl::nd_range<1>(size_t(M) * head_groups * kGqaSplitkNsg * 16, kGqaSplitkNsg * 16),
        GqaSplitKMergeKernel<HD>{part_o, part_ms, dout, H, n_splits});
    return {e0, e1};
}

double median(std::vector<double>& v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

void fill_kv_q(std::vector<hf>& k, std::vector<hf>& v, std::vector<float>& qv, uint32_t seed) {
    uint32_t s = seed ^ 0x9e3779b9u;
    auto next_f = [&]() -> float {
        s ^= s << 13; s ^= s >> 17; s ^= s << 5;
        return (static_cast<float>(s & 0xFFFFu) / 32768.0f - 1.0f);
    };
    for (size_t i = 0; i < k.size(); ++i) k[i] = hf(0.15f * next_f());
    for (size_t i = 0; i < v.size(); ++i) v[i] = hf(0.15f * next_f());
    for (size_t i = 0; i < qv.size(); ++i) qv[i] = 0.5f * next_f();
}

template <int HD, int GROUP>
void run_shape(sycl::queue& q, const char* name, int H, int KVH,
               const std::vector<int>& ctxs, const std::vector<int>& ms, bool parity_only) {
    const float scale = 1.0f / std::sqrt(float(HD));
    const int max_m = 8;
    const size_t kv_dim = size_t(KVH) * HD;

    // 1. Parity checks vs FP64 at P=513 (non-16-aligned tail!) and P=4097
    std::printf("\n=== PARITY %s (H=%d KVH=%d G=%d HD=%d) ===\n", name, H, KVH, H / KVH, HD);
    for (int P : {513, 4097}) {
        const size_t rows = size_t(P + max_m);
        std::vector<hf> hk(rows * kv_dim), hv(rows * kv_dim);
        std::vector<float> hq(size_t(max_m) * H * HD);
        fill_kv_q(hk, hv, hq, uint32_t(P * 17 + H * 31 + HD));
        auto* dk = sycl::aligned_alloc_device<hf>(64, hk.size(), q);
        auto* dv = sycl::aligned_alloc_device<hf>(64, hv.size(), q);
        auto* dq = sycl::aligned_alloc_device<float>(64, hq.size(), q);
        const size_t max_sp = 64;
        const size_t po_n = size_t(max_m) * H * max_sp * HD;
        const size_t pm_n = size_t(max_m) * H * max_sp * 2;
        auto* dpo = sycl::aligned_alloc_device<float>(64, po_n, q);
        auto* dpm = sycl::aligned_alloc_device<float>(64, pm_n, q);
        auto* dout = sycl::aligned_alloc_device<float>(64, size_t(max_m) * H * HD, q);
        q.memcpy(dk, hk.data(), hk.size() * 2).wait_and_throw();
        q.memcpy(dv, hv.data(), hv.size() * 2).wait_and_throw();
        q.memcpy(dq, hq.data(), hq.size() * 4).wait_and_throw();

        for (int M : ms) {
            const auto ref = ref_attention_fp64(hq, hk, hv, M, P, H, KVH, HD, scale);
            for (Arm arm : {Arm::V0, Arm::EsimdSlm, Arm::DpasSp32, Arm::DpasSp64}) {
                std::vector<float> got(size_t(M) * H * HD, std::numeric_limits<float>::infinity());
                q.memcpy(dout, got.data(), got.size() * 4).wait_and_throw();
                launch_arm<HD, GROUP>(q, arm, dq, dk, dv, dpo, dpm, dout, M, P, H, KVH, scale);
                q.wait_and_throw();
                q.memcpy(got.data(), dout, got.size() * 4).wait_and_throw();
                const auto e = compare_fp64(got, ref);
                std::printf("  P=%4d M=%d %-14s finite=%d max_abs=%.3e rmse=%.3e cos=%.10f\n",
                            P, M, arm_name(arm), int(e.finite), e.max_abs, e.rmse, e.cos);
                if (!e.finite || e.cos < 0.9999 || e.max_abs > 5e-2) {
                    std::fprintf(stderr, "PARITY FAIL %s P=%d M=%d %s\n", name, P, M, arm_name(arm));
                    std::exit(1);
                }
            }
        }
        sycl::free(dk, q); sycl::free(dv, q); sycl::free(dq, q);
        sycl::free(dpo, q); sycl::free(dpm, q); sycl::free(dout, q);
    }
    if (parity_only) return;

    // 2. Cold-DRAM (>L2) ABBA Benchmark: P=4K, 16K, 32K, 64K, 131K x M=1, 4, 8
    std::printf("\n=== BENCH %s (H=%d KVH=%d G=%d HD=%d) ===\n", name, H, KVH, H / KVH, HD);
    std::printf("  %6s %1s %5s %8s | %9s %9s %9s %9s | %7s %7s %7s | %10s\n",
                "P", "M", "slots", "ring_MiB",
                "V0_ms", "ESLM_ms", "DP32_ms", "DP64_ms",
                "ESLM/V0", "DP32/V0", "DP64/V0", "Eff_KV_GBs");
    for (int P : ctxs) {
        const size_t rows = size_t(P + max_m);
        const size_t one_kv_elems = rows * kv_dim;
        const size_t one_kv_bytes = one_kv_elems * 2 * sizeof(hf); // K+V
        // Use rotating ring up to 32 slots targeting >=128 MiB to exceed BMG-G31 18 MiB L2 cache.
        const int slots = std::max(1, std::min(32, int((128ull * 1024 * 1024 + one_kv_bytes - 1) / one_kv_bytes)));
        const double ring_mib = double(slots) * double(one_kv_bytes) / (1024.0 * 1024.0);
        const double dram_bytes_read = double(P + 1) * double(kv_dim) * 2.0 * sizeof(hf);

        std::vector<hf> base_k(one_kv_elems), base_v(one_kv_elems);
        std::vector<float> hq(size_t(max_m) * H * HD);
        fill_kv_q(base_k, base_v, hq, uint32_t(P + H * 13));

        std::vector<hf*> dks(slots), dvs(slots);
        for (int s = 0; s < slots; ++s) {
            dks[s] = sycl::aligned_alloc_device<hf>(64, one_kv_elems, q);
            dvs[s] = sycl::aligned_alloc_device<hf>(64, one_kv_elems, q);
            q.memcpy(dks[s], base_k.data(), one_kv_elems * 2);
            q.memcpy(dvs[s], base_v.data(), one_kv_elems * 2);
        }
        auto* dq = sycl::aligned_alloc_device<float>(64, hq.size(), q);
        const size_t max_sp = 64;
        auto* dpo = sycl::aligned_alloc_device<float>(64, size_t(max_m) * H * max_sp * HD, q);
        auto* dpm = sycl::aligned_alloc_device<float>(64, size_t(max_m) * H * max_sp * 2, q);
        auto* dout = sycl::aligned_alloc_device<float>(64, size_t(max_m) * H * HD, q);
        q.memcpy(dq, hq.data(), hq.size() * 4).wait_and_throw();

        const int iters = (P >= 65536) ? 10 : 16;
        // ABBA symmetric arm order: V0, ESLM, DP32, DP64, DP64, DP32, ESLM, V0
        const Arm order[8] = {Arm::V0, Arm::EsimdSlm, Arm::DpasSp32, Arm::DpasSp64,
                              Arm::DpasSp64, Arm::DpasSp32, Arm::EsimdSlm, Arm::V0};

        for (int M : ms) {
            // Warmup all arms once
            for (Arm arm : {Arm::V0, Arm::EsimdSlm, Arm::DpasSp32, Arm::DpasSp64}) {
                launch_arm<HD, GROUP>(q, arm, dq, dks[0], dvs[0], dpo, dpm, dout, M, P, H, KVH, scale);
            }
            q.wait_and_throw();

            std::vector<double> samples[4];
            int slot = 0;
            for (Arm arm : order) {
                for (int it = 0; it < iters; ++it) {
                    const int sidx = slot % slots;
                    ++slot;
                    auto [e0, e1] = launch_arm<HD, GROUP>(
                        q, arm, dq, dks[sidx], dvs[sidx], dpo, dpm, dout, M, P, H, KVH, scale);
                    e1.wait_and_throw();
                    samples[int(arm)].push_back(ev_ms(e0, e1));
                }
            }
            const double t_v0   = median(samples[0]);
            const double t_eslm = median(samples[1]);
            const double t_dp32 = median(samples[2]);
            const double t_dp64 = median(samples[3]);
            const double best = std::min({t_v0, t_eslm, t_dp32, t_dp64});
            const double bw = (dram_bytes_read / 1e9) / (best / 1e3);
            std::printf("  %6d %1d %5d %8.1f | %9.4f %9.4f %9.4f %9.4f | %6.3fx %6.3fx %6.3fx | %7.1f\n",
                        P, M, slots, ring_mib,
                        t_v0, t_eslm, t_dp32, t_dp64,
                        t_v0 / t_eslm, t_v0 / t_dp32, t_v0 / t_dp64, bw);
            std::fflush(stdout);
        }

        for (int s = 0; s < slots; ++s) { sycl::free(dks[s], q); sycl::free(dvs[s], q); }
        sycl::free(dq, q); sycl::free(dpo, q); sycl::free(dpm, q); sycl::free(dout, q);
    }
}

} // namespace shootout

int main(int argc, char** argv) {
    bool parity_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--parity-only") == 0) parity_only = true;
    }
    try {
        sycl::queue q(sycl::gpu_selector_v,
                      sycl::property_list{sycl::property::queue::in_order{},
                                          sycl::property::queue::enable_profiling{}});
        const auto dev = q.get_device();
        std::printf("DEVICE: %s | max_compute_units=%u | local_mem=%llu B | global_mem=%.1f GiB\n",
                    dev.get_info<sycl::info::device::name>().c_str(),
                    dev.get_info<sycl::info::device::max_compute_units>(),
                    (unsigned long long)dev.get_info<sycl::info::device::local_mem_size>(),
                    double(dev.get_info<sycl::info::device::global_mem_size>()) / (1024.0 * 1024.0 * 1024.0));

        const std::vector<int> ctxs = {4096, 16384, 32768, 65536, 131072};
        const std::vector<int> ms = {1, 4, 8};

        shootout::run_shape<128, 16>(q, "Muse_1.5_global_TP1", 32, 2, ctxs, ms, parity_only);
        shootout::run_shape<256, 6>(q,  "Qwen35_27B_TP1",      24, 4, ctxs, ms, parity_only);
        shootout::run_shape<256, 4>(q,  "Qwen35_9B_TP1",       16, 4, ctxs, ms, parity_only);

        std::printf("\nSHOOTOUT_580 %s DONE\n", parity_only ? "PARITY_ONLY" : "FULL");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "SHOOTOUT_580 EXCEPTION: %s\n", e.what());
        return 1;
    }
}
