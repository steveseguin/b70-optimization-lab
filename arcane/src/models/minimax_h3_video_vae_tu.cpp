// Copyright (c) 2026 Arcane contributors.
// SPDX-License-Identifier: MIT-0
//
// models/minimax_h3_video_vae_tu.cpp — compiles the MiniMax-H3 video VAE decoder (kernels and runner).
// Independent of every other model TU.
//
// Kernels: 17 (limit: fewer than 20). Environment read: cached B70_PROF profiling gate only. 1 to 9 are strict FP32 and the only ones the default submits.
//   1. SgemmKernel               SLM register-tiled FP32 SGEMM BM=64 BN=64 BK=16, bounds-checked tails, bias, optional SiLU
//   2. FlashAttnHd64Kernel       tiled FP32 FlashAttention for head_dim=64, online softmax, explicit j==0 init (no -inf)
//   3. NormKernel                RMSNorm (with or without weight) and LayerNorm (weight + bias)
//   4. RopeKernel                split-half 3-axis RoPE on first rotary_dim channels of each head (in-place safe)
//   5. GluKernel                 SwiGLU on [rows, 2*ffn]: silu(second half gate) * first half value
//   6. LayerScaleResidualKernel  x[row, col] += y[row, col] * scale[col]
//   7. PackLatentKernel          NCTHW tile gather -> channel-last [tokens, C] with optional latent denormalization
//   8. SgemmTileKernel           ESIMD FP32 SGEMM, 12x64 register tile, 2D block loads (default when aligned64 and act == 0)
//   9. FlashAttnTileKernel       ESIMD FP32 FlashAttention for head_dim=64, 8 queries x 16 keys (default when aligned64)
//  10. F32ToBf16Kernel           rounds GEMM inputs to BF16, 8 values per work-item (bf16_gemm only)
//  11-17. xe2_video_ops.hpp      XmxGemm x4 (activation, layout), SpmdGemm x2 (layout), PackVnni. bf16_gemm submits only the two
//                                XmxGemm without activation, and PackVnni at load; the launcher instantiates the others.
// Kernels 1 and 2 are the fallback for unaligned buffers or unsupported shapes. 8 and 9 fuse mul+add into mad (FP32 with one
// rounding), and 9 uses hardware exp2 (native_exp2, ~4 ULP) on scaled deltas, so results can differ from 1 and 2 in the last bits.

#include "minimax_h3_video_vae.hpp"
#include "minimax_h3_types.hpp"

#ifndef B70_SHARED_HOST_ONLY

#include <atomic>
#include <cstdlib>
#include <optional>
#include <span>

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/fp_control_kernel_properties.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

namespace b70::minimax_h3 {

namespace {

bool h3_vvae_prof_on() noexcept {
    static const bool on = []() {
        const char* v = std::getenv("B70_PROF");
        if (!v || !*v) return false;
        std::string s(v);
        for (char& c : s) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        return s == "1" || s == "true" || s == "yes" || s == "on";
    }();
    return on;
}

double h3_vvae_span_ms(const std::optional<sycl::event>& a, const std::optional<sycl::event>& b) noexcept {
    if (!a || !b) return 0.0;
    uint64_t ta = 0, tb = 0;
    try {
        ta = a->get_profiling_info<sycl::info::event_profiling::command_start>();
        tb = b->get_profiling_info<sycl::info::event_profiling::command_end>();
    } catch (...) {
        return 0.0;         // timestamp query failure only; queue waits below propagate sync errors
    }
    return tb >= ta ? static_cast<double>(tb - ta) * 1e-6 : 0.0;
}

struct H3VvaeAccum {
    std::atomic<uint64_t> decodes{0}, tile_calls{0};
    std::atomic<double> dev_total{0.0}, upload_pack{0.0}, blocks{0.0}, norm_out{0.0};
};

H3VvaeAccum& h3_vvae_accum() {
    static H3VvaeAccum a;
    return a;
}

} // namespace

void minimax_h3_video_vae_dev_prof_add_tile_stage(int kind, double ms) {
    if (!h3_vvae_prof_on() || ms <= 0.0) return;
    H3VvaeAccum& a = h3_vvae_accum();
    if (kind == 0) a.upload_pack.fetch_add(ms, std::memory_order_relaxed);
    else if (kind == 1) a.blocks.fetch_add(ms, std::memory_order_relaxed);
    else if (kind == 2) {
        a.norm_out.fetch_add(ms, std::memory_order_relaxed);
        a.tile_calls.fetch_add(1, std::memory_order_relaxed);
    }
}

void minimax_h3_video_vae_dev_prof_add_total(double ms) {
    if (!h3_vvae_prof_on() || ms <= 0.0) return;
    h3_vvae_accum().dev_total.fetch_add(ms, std::memory_order_relaxed);
    h3_vvae_accum().decodes.fetch_add(1, std::memory_order_relaxed);
}

MinimaxH3VideoVaeDevProf minimax_h3_video_vae_dev_prof_snapshot() {
    H3VvaeAccum& a = h3_vvae_accum();
    MinimaxH3VideoVaeDevProf out;
    out.decodes = a.decodes.load(std::memory_order_relaxed);
    out.tile_calls = a.tile_calls.load(std::memory_order_relaxed);
    out.dev_ms_total = a.dev_total.load(std::memory_order_relaxed);
    out.upload_pack_ms = a.upload_pack.load(std::memory_order_relaxed);
    out.blocks_ms = a.blocks.load(std::memory_order_relaxed);
    out.norm_out_proj_download_ms = a.norm_out.load(std::memory_order_relaxed);
    return out;
}

namespace {

namespace syclex = sycl::ext::oneapi::experimental;
namespace syclix = sycl::ext::intel::experimental;

namespace vops = vid::gpu;

struct Spmd128 {
    auto get(syclex::properties_tag) const { return syclex::properties{syclix::grf_size<128>}; }
};

struct SgemmKernel : Spmd128 {
    const float* a;
    const float* w;      // [N, K] row-major (PyTorch Linear weight)
    const float* bias;   // [N] or nullptr
    float* out;          // [M, N] row-major
    int m, n, k, act;    // act: 0 none, 1 SiLU
    sycl::local_accessor<float, 1> as, bs;

    void operator()(sycl::nd_item<1> it) const {
        const size_t lid = it.get_local_id(0);
        const size_t g = it.get_group(0);
        const size_t groups_n = static_cast<size_t>((n + 63) / 64);
        const int bx = static_cast<int>(g % groups_n);
        const int by = static_cast<int>(g / groups_n);
        const int tx = static_cast<int>(lid % 16); // 16 across N -> 16 * 4 = 64 columns
        const int ty = static_cast<int>(lid / 16); // 8 across M -> 8 * 8 = 64 rows

        float acc[8][4];
#pragma unroll
        for (int r = 0; r < 8; ++r)
#pragma unroll
            for (int c = 0; c < 4; ++c) acc[r][c] = 0.0f;

        for (int k0 = 0; k0 < k; k0 += 16) {
            for (int idx = static_cast<int>(lid); idx < 64 * 16; idx += 128) {
                const int r = idx >> 4, kk = idx & 15;
                const int gr = by * 64 + r, gk = k0 + kk;
                as[idx] = (gr < m && gk < k) ? a[static_cast<size_t>(gr) * k + gk] : 0.0f;
            }
            for (int idx = static_cast<int>(lid); idx < 64 * 16; idx += 128) {
                const int c = idx >> 4, kk = idx & 15;
                const int gc = bx * 64 + c, gk = k0 + kk;
                bs[c * 17 + kk] = (gc < n && gk < k) ? w[static_cast<size_t>(gc) * k + gk] : 0.0f;
            }
            it.barrier(sycl::access::fence_space::local_space);

#pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                float av[8], bv[4];
#pragma unroll
                for (int r = 0; r < 8; ++r) av[r] = as[(ty * 8 + r) * 16 + kk];
#pragma unroll
                for (int c = 0; c < 4; ++c) bv[c] = bs[(tx * 4 + c) * 17 + kk];
#pragma unroll
                for (int r = 0; r < 8; ++r)
#pragma unroll
                    for (int c = 0; c < 4; ++c) acc[r][c] += av[r] * bv[c];
            }
            it.barrier(sycl::access::fence_space::local_space);
        }

#pragma unroll
        for (int r = 0; r < 8; ++r) {
            const int gr = by * 64 + ty * 8 + r;
            if (gr >= m) continue;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const int gc = bx * 64 + tx * 4 + c;
                if (gc >= n) continue;
                float v = acc[r][c] + (bias ? bias[gc] : 0.0f);
                if (act == 1) v = v / (1.0f + sycl::exp(-v));
                out[static_cast<size_t>(gr) * n + gc] = v;
            }
        }
    }
};

// Zero-spill tiled FP32 FlashAttention (HD=64): 16 SIMD16 sub-groups per work-group (256 work-items) handle 16 queries
// sharing 32-key SLM tiles (16x K/V reuse). Each lane holds 4 floats of Q and 4 floats of O (8 regs, 0 spills).
struct FlashAttnHd64Kernel {
    const float* q;
    const float* k;
    const float* v;
    float* out;
    int s_len, heads, batch;
    float scale;
    sycl::local_accessor<float, 1> ks, vs;

    [[sycl::reqd_sub_group_size(16)]]
    void operator()(sycl::nd_item<1> it) const {
        constexpr int HD = 64;
        constexpr int BKV = 32;
        constexpr int Q_PER_WG = 16;
        const auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int lid = static_cast<int>(it.get_local_id(0));
        const size_t gid = it.get_group(0);
        const int head = static_cast<int>(gid % static_cast<size_t>(heads));
        const int b = static_cast<int>((gid / static_cast<size_t>(heads)) % static_cast<size_t>(batch));
        const int qb = static_cast<int>(gid / static_cast<size_t>(heads * batch));
        const int qi = qb * Q_PER_WG + sg_id;
        const bool live_q = qi < s_len;
        const int d0 = lane * 4;

        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        if (live_q) {
            const size_t qb_off = (static_cast<size_t>(b * s_len + qi) * heads + head) * HD + d0;
            q0 = q[qb_off]; q1 = q[qb_off + 1]; q2 = q[qb_off + 2]; q3 = q[qb_off + 3];
        }
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        float m_i = 0.0f, l_i = 0.0f;

        for (int j0 = 0; j0 < s_len; j0 += BKV) {
            for (int idx = lid; idx < BKV * HD; idx += 256) {
                const int j = idx >> 6, d = idx & 63;
                const int kj = j0 + j;
                const bool ok = kj < s_len;
                const size_t base = ok ? (static_cast<size_t>(b * s_len + kj) * heads + head) * HD + d : 0;
                ks[idx] = ok ? k[base] : 0.0f;
                vs[idx] = ok ? v[base] : 0.0f;
            }
            it.barrier(sycl::access::fence_space::local_space);

            const int valid = sycl::min(BKV, s_len - j0);
            for (int j = 0; j < valid; ++j) {
                const int row = j * HD + d0;
                const float dot = q0 * ks[row] + q1 * ks[row + 1] + q2 * ks[row + 2] + q3 * ks[row + 3];
                const float sc = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
                const float v0 = vs[row], v1 = vs[row + 1], v2 = vs[row + 2], v3 = vs[row + 3];
                if (j0 == 0 && j == 0) {
                    m_i = sc;
                    l_i = 1.0f;
                    o0 = v0; o1 = v1; o2 = v2; o3 = v3;
                } else {
                    const float m_new = sycl::max(m_i, sc);
                    const float alpha = sycl::exp(m_i - m_new);
                    const float p = sycl::exp(sc - m_new);
                    l_i = l_i * alpha + p;
                    o0 = o0 * alpha + p * v0;
                    o1 = o1 * alpha + p * v1;
                    o2 = o2 * alpha + p * v2;
                    o3 = o3 * alpha + p * v3;
                    m_i = m_new;
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
        }

        if (live_q) {
            const float inv_l = 1.0f / l_i;
            const size_t ob_off = (static_cast<size_t>(b * s_len + qi) * heads + head) * HD + d0;
            out[ob_off] = o0 * inv_l;
            out[ob_off + 1] = o1 * inv_l;
            out[ob_off + 2] = o2 * inv_l;
            out[ob_off + 3] = o3 * inv_l;
        }
    }
};

namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;

struct Esimd128 {
    auto get(syclex::properties_tag) const { return syclex::properties{syclix::grf_size<128>}; }
};

// ESIMD flushes FP32 denormals unless asked. This is the attribute behind fp_control<>, which oneAPI refuses on kernel functors.
constexpr syclix::fp_mode kIeeeFp = syclix::fp_mode::round_to_nearest | syclix::fp_mode::denorm_allow;

// 12 rows x 64 outputs per thread, no SLM, no barrier. Surface sizes are minus-1 encoded; the hardware zero-fills reads
// and drops writes outside the surface, which covers every M / N / K tail.
struct SgemmTileKernel : Esimd128 {
    static constexpr int MT = 12, NB = 4, NT = NB * 16, KT = 8, WG = 16;
    const float* a;
    const float* w;
    const float* bias;
    float* out;
    int m, n, k, num_m, num_n, band;

    [[__sycl_detail__::add_ir_attributes_function("sycl-floating-point-control", kIeeeFp)]]
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int g = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(0));
        const int bi = g / (num_m * band), first = bi * band;
        const int width = (num_n - first < band) ? num_n - first : band;
        const int inside = g - bi * num_m * band;
        const int n0 = (first + inside % width) * NT;
        const int m0 = ((inside / width) * WG + lid) * MT;
        if (m0 >= m) return;
        const int kp = k * 4 - 1, np = n * 4 - 1;

        es::simd<float, MT * NT> acc = 0.0f;
        for (int k0 = 0; k0 < k; k0 += KT) {
            es::simd<float, MT * KT> at = esx::lsc_load_2d<float, KT, MT>(a, kp, m - 1, kp, k0, m0);
            es::simd<float, NT * KT> wt; // [c][kk][16 outputs]
#pragma unroll
            for (int c = 0; c < NB; ++c)
                wt.select<128, 1>(c * 128) = esx::lsc_load_2d<float, 8, 16, 1, true>(w, kp, n - 1, kp, k0, n0 + c * 16);
#pragma unroll
            for (int kk = 0; kk < KT; ++kk)
#pragma unroll
                for (int r = 0; r < MT; ++r)
#pragma unroll
                    for (int c = 0; c < NB; ++c)
                        acc.select<16, 1>(r * NT + c * 16) +=
                            at.replicate_w<16, 1>(r * KT + kk) * wt.select<16, 1>(c * 128 + kk * 16);
        }

#pragma unroll
        for (int c = 0; c < NB; ++c) {
            if (n0 + c * 16 >= n) continue;
            es::simd<float, 16> bv = 0.0f;
            if (bias) bv = esx::lsc_load_2d<float, 16, 1>(bias, np, 0, np, n0 + c * 16, 0);
            es::simd<float, 128> hi;
            es::simd<float, 64> lo;
#pragma unroll
            for (int r = 0; r < 8; ++r) hi.select<16, 1>(r * 16) = acc.select<16, 1>(r * NT + c * 16) + bv;
#pragma unroll
            for (int r = 0; r < 4; ++r) lo.select<16, 1>(r * 16) = acc.select<16, 1>((r + 8) * NT + c * 16) + bv;
            esx::lsc_store_2d<float, 16, 8>(out, np, m - 1, np, n0 + c * 16, m0, hi);
            esx::lsc_store_2d<float, 16, 4>(out, np, m - 1, np, n0 + c * 16, m0 + 8, lo);
        }
    }
};

// 8 queries per thread, 16 keys per softmax step, HD = 64. All FP32, no SLM, no barrier.
struct FlashAttnTileKernel : Esimd128 {
    static constexpr int BQ = 8, BK = 16, HD = 64, WG = 16;
    const float* q;
    const float* k;
    const float* v;
    float* out;
    int s_len, heads, batch;
    float scale;

    [[__sycl_detail__::add_ir_attributes_function("sycl-floating-point-control", kIeeeFp)]]
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr float kLog2e = 1.4426950408889634f;
        const int g = static_cast<int>(it.get_group(0)), lid = static_cast<int>(it.get_local_id(0));
        const int head = g % heads, b = (g / heads) % batch;
        const int m0 = ((g / (heads * batch)) * WG + lid) * BQ;
        if (m0 >= s_len) return;
        const size_t off = (static_cast<size_t>(b) * s_len * heads + head) * HD;
        const float *qh = q + off, *kh = k + off, *vh = v + off;
        float* oh = out + off;
        const int wb = HD * 4 - 1, hb = s_len - 1, pb = heads * HD * 4 - 1;

        es::simd<float, BQ * HD> qt, acc = 0.0f; // [t][query][16 channels]
#pragma unroll
        for (int t = 0; t < 4; ++t) qt.select<128, 1>(t * 128) = esx::lsc_load_2d<float, 16, 8>(qh, wb, hb, pb, t * 16, m0);
        es::simd<float, BQ> top = 0.0f, sum = 0.0f;
        const es::simd<int, 16> lane(0, 1);

        for (int j0 = 0; j0 < s_len; j0 += BK) {
            es::simd<float, BQ * BK> s = 0.0f;
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                es::simd<float, 128> kt = esx::lsc_load_2d<float, 8, 16, 1, true>(kh, wb, hb, pb, d * 8, j0);
#pragma unroll
                for (int dd = 0; dd < 8; ++dd)
#pragma unroll
                    for (int r = 0; r < BQ; ++r)
                        s.select<16, 1>(r * 16) +=
                            qt.replicate_w<16, 1>((d / 2) * 128 + r * 16 + (d % 2) * 8 + dd) * kt.select<16, 1>(dd * 16);
            }
            const es::simd_mask<16> live = (lane + j0) < s_len;
#pragma unroll
            for (int r = 0; r < BQ; ++r) {
                es::simd<float, 16> x = s.select<16, 1>(r * 16) * scale;
                x.merge(std::numeric_limits<float>::lowest(), !live);
                const float mx = es::hmax<float>(x), old = top[r];
                const float now = (j0 == 0 || mx > old) ? mx : old;
                const float keep = j0 == 0 ? 0.0f : static_cast<float>(es::exp2((old - now) * kLog2e));
                es::simd<float, 16> p = es::exp2(es::simd<float, 16>((x - now) * kLog2e));
                p.merge(0.0f, !live);
                sum[r] = sum[r] * keep + es::reduce<float>(p, std::plus<>());
                top[r] = now;
                s.select<16, 1>(r * 16) = p;
#pragma unroll
                for (int t = 0; t < 4; ++t) acc.select<16, 1>(t * 128 + r * 16) *= keep;
            }
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                es::simd<float, 256> vt = esx::lsc_load_2d<float, 16, 16>(vh, wb, hb, pb, t * 16, j0);
#pragma unroll
                for (int j = 0; j < BK; ++j)
#pragma unroll
                    for (int r = 0; r < BQ; ++r)
                        acc.select<16, 1>(t * 128 + r * 16) += s.replicate_w<16, 1>(r * 16 + j) * vt.select<16, 1>(j * 16);
            }
        }
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            es::simd<float, 128> o;
#pragma unroll
            for (int r = 0; r < BQ; ++r) o.select<16, 1>(r * 16) = acc.select<16, 1>(t * 128 + r * 16) * (1.0f / static_cast<float>(sum[r]));
            esx::lsc_store_2d<float, 16, 8>(oh, wb, hb, pb, t * 16, m0, o);
        }
    }
};

inline bool aligned64(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 63u) == 0; }

inline bool sgemm_tile_ok(const float* a, const float* w, const float* bias, const float* out, int m, int n, int k, int act) {
    constexpr int kMax = 1 << 22; // 2D surfaces: at most 2^24 bytes wide, at least 64, pitch a multiple of 16
    return act == 0 && a != nullptr && w != nullptr && out != nullptr && m > 0 && m <= kMax && n >= 16 && n <= kMax &&
           k >= 16 && k <= kMax && n % 4 == 0 && k % 4 == 0 && aligned64(a) && aligned64(w) &&
           (bias == nullptr || aligned64(bias)) && aligned64(out);
}

inline bool flash_attn_tile_ok(const float* q, const float* k, const float* v, const float* out, int batch, int s_len, int heads) {
    constexpr int kMaxS = 1 << 24;
    constexpr int kMaxH = 1 << 16; // heads * 64 * 4 <= 2^24 bytes
    using K = FlashAttnTileKernel;
    if (q == nullptr || k == nullptr || v == nullptr || out == nullptr) return false;
    if (!aligned64(q) || !aligned64(k) || !aligned64(v) || !aligned64(out)) return false;
    if (batch <= 0 || s_len <= 0 || s_len > kMaxS || heads <= 0 || heads > kMaxH) return false;
    const uint64_t bh = static_cast<uint64_t>(batch) * static_cast<uint64_t>(heads);
    const uint64_t qb = (static_cast<uint64_t>(s_len) + K::BQ * K::WG - 1) / (K::BQ * K::WG);
    const uint64_t max_groups = static_cast<uint64_t>(std::numeric_limits<int>::max()) / K::WG;
    return bh <= max_groups && qb <= max_groups / std::max<uint64_t>(bh, 1);
}

// mode: 0 = RMSNorm with weight, 1 = RMSNorm without weight, 2 = LayerNorm with weight and bias. In-place x == out is safe.
struct NormKernel : Spmd128 {
    const float* x;
    const float* w;
    const float* b;
    float* out;
    int dim;
    float eps;
    int mode;
    sycl::local_accessor<float, 1> slm, red;

    void operator()(sycl::nd_item<1> it) const {
        const size_t row = it.get_group(0), lx = it.get_local_id(0);
        const float* xr = x + row * static_cast<size_t>(dim);
        float* yr = out + row * static_cast<size_t>(dim);
        float sum = 0.0f, sq = 0.0f;
        for (int i = static_cast<int>(lx); i < dim; i += 64) {
            const float v = xr[i];
            slm[i] = v;
            sum += v;
            sq += v * v;
        }
        red[lx] = mode == 2 ? sum : sq;
        it.barrier(sycl::access::fence_space::local_space);
        float tot = 0.0f;
        for (int k = 0; k < 64; ++k) tot += red[k];
        it.barrier(sycl::access::fence_space::local_space);

        if (mode == 2) {
            const float mean = tot / static_cast<float>(dim);
            float vs = 0.0f;
            for (int i = static_cast<int>(lx); i < dim; i += 64) {
                const float d = slm[i] - mean;
                vs += d * d;
            }
            red[lx] = vs;
            it.barrier(sycl::access::fence_space::local_space);
            float vtot = 0.0f;
            for (int k = 0; k < 64; ++k) vtot += red[k];
            const float inv = 1.0f / sycl::sqrt(vtot / static_cast<float>(dim) + eps);
            for (int i = static_cast<int>(lx); i < dim; i += 64)
                yr[i] = (slm[i] - mean) * inv * w[i] + (b ? b[i] : 0.0f);
        } else {
            const float inv = 1.0f / sycl::sqrt(tot / static_cast<float>(dim) + eps);
            for (int i = static_cast<int>(lx); i < dim; i += 64)
                yr[i] = slm[i] * inv * (mode == 0 ? w[i] : 1.0f);
        }
    }
};

struct RopeKernel : Spmd128 {
    float* x;
    const float* cos_t;
    const float* sin_t;
    int total_pairs, heads, hd, rot_half;

    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i >= static_cast<size_t>(total_pairs)) return;
        const size_t row = i / static_cast<size_t>(rot_half);
        const size_t j = i % static_cast<size_t>(rot_half);
        const size_t tok = row / static_cast<size_t>(heads);
        float* rowp = x + row * static_cast<size_t>(hd);
        const size_t ci = tok * static_cast<size_t>(rot_half) + j;
        const float a = rowp[j], b = rowp[j + rot_half];
        const float c = cos_t[ci], s = sin_t[ci];
        rowp[j] = a * c - b * s;
        rowp[j + rot_half] = b * c + a * s;
    }
};

struct GluKernel : Spmd128 {
    const float* x;
    float* out;
    int ffn;

    void operator()(sycl::nd_item<2> it) const {
        const size_t r = it.get_global_id(0), c = it.get_global_id(1);
        if (c >= static_cast<size_t>(ffn)) return;
        const size_t base = r * static_cast<size_t>(2 * ffn);
        // diffusers SwiGLU: value = first half, gate = second half, silu(gate) * value.
        const float value = x[base + c];
        const float gate = x[base + ffn + c];
        out[r * static_cast<size_t>(ffn) + c] = (gate / (1.0f + sycl::exp(-gate))) * value;
    }
};

struct LayerScaleResidualKernel : Spmd128 {
    float* x;
    const float* y;
    const float* scale;
    int dim;

    void operator()(sycl::nd_item<2> it) const {
        const size_t r = it.get_global_id(0), c = it.get_global_id(1);
        if (c >= static_cast<size_t>(dim)) return;
        const size_t i = r * static_cast<size_t>(dim) + c;
        x[i] += y[i] * scale[c];
    }
};

struct PackLatentKernel : Spmd128 {
    const float* z; // [latent_channels, t_lat, h_lat, w_lat] contiguous for one batch item
    const float* mean;
    const float* std_;
    float* out;     // [tokens, latent_channels]
    int tokens, channels, denorm;

    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        const size_t ch = static_cast<size_t>(channels);
        if (i >= static_cast<size_t>(tokens) * ch) return;
        const int c = static_cast<int>(i % ch);
        // NCTHW index for channel-last slot (tok, c): channel offset c * tokens plus token index tok = i / channels.
        const float v0 = z[static_cast<size_t>(c) * static_cast<size_t>(tokens) + i / ch];
        const float v = denorm ? v0 * std_[c] + mean[c] : v0;
        out[i] = v;
    }
};

// Nearest-even, as the host rounding of the weights. dst must be 16-byte aligned.
struct F32ToBf16Kernel : vops::SpmdKernel {
    const float* src;
    uint16_t* dst;
    size_t units; // of vops::kWide values

    void operator()(sycl::nd_item<1> it) const {
        const size_t u = it.get_global_linear_id();
        if (u >= units) return;
        float v[vops::kWide];
#pragma unroll
        for (int i = 0; i < vops::kWide; ++i) v[i] = src[u * vops::kWide + static_cast<size_t>(i)];
        vops::store_wide(dst + u * vops::kWide, v); // rounds with vid::f32_to_bf16
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Launch helpers (in-order queue, no wait inside; caller waits and checks latch)
// ---------------------------------------------------------------------------------------------------------------------
void run_sgemm(sycl::queue& q, const float* a, const float* w, const float* bias, float* out, int m, int n, int k, int act = 0) {
    video_vae_detail::check(a != nullptr && w != nullptr && out != nullptr && m > 0 && n > 0 && k > 0,
                            "invalid SGEMM arguments");
    if (sgemm_tile_ok(a, w, bias, out, m, n, k, act)) {
        using K = SgemmTileKernel;
        const int num_m = (m + K::MT * K::WG - 1) / (K::MT * K::WG), num_n = (n + K::NT - 1) / K::NT;
        // Keep one band of W near 8 MiB so it stays in L2 while M is walked.
        const int band = static_cast<int>(std::clamp<int64_t>((int64_t{8} << 20) / (int64_t{K::NT} * k * 4), 1, num_n));
        const size_t groups = static_cast<size_t>(num_m) * num_n;
        if (groups <= static_cast<size_t>(std::numeric_limits<int>::max()) / K::WG) {
            q.parallel_for(sycl::nd_range<1>(groups * K::WG, K::WG), K{{}, a, w, bias, out, m, n, k, num_m, num_n, band});
            return;
        }
    }
    const uint64_t gn = (static_cast<uint64_t>(n) + 63) / 64;
    const uint64_t gm = (static_cast<uint64_t>(m) + 63) / 64;
    const uint64_t total_wi = video_vae_detail::checked_mul_u64(
        video_vae_detail::checked_mul_u64(gm, gn, "SGEMM grid"), 128, "SGEMM work-items");
    q.submit([&](sycl::handler& h) {
        SgemmKernel kern{{}, a, w, bias, out, m, n, k, act, sycl::local_accessor<float, 1>(64 * 16, h),
                         sycl::local_accessor<float, 1>(64 * 17, h)};
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(total_wi), 128), kern);
    });
}

void run_flash_attn_hd64(sycl::queue& q, const float* query, const float* key, const float* value, float* out, int batch, int s_len,
                         int heads) {
    video_vae_detail::check(query != nullptr && key != nullptr && value != nullptr && out != nullptr &&
                                batch > 0 && s_len > 0 && heads > 0,
                            "invalid FlashAttention arguments");
    const float scale = 1.0f / std::sqrt(64.0f);
    if (flash_attn_tile_ok(query, key, value, out, batch, s_len, heads)) {
        using K = FlashAttnTileKernel;
        const size_t qb = (static_cast<size_t>(s_len) + K::BQ * K::WG - 1) / (K::BQ * K::WG);
        const size_t groups = qb * static_cast<size_t>(batch) * static_cast<size_t>(heads);
        q.parallel_for(sycl::nd_range<1>(groups * K::WG, K::WG), K{{}, query, key, value, out, s_len, heads, batch, scale});
        return;
    }
    const uint64_t bh = video_vae_detail::checked_mul_u64(static_cast<uint64_t>(batch), static_cast<uint64_t>(heads), "FA batch*heads");
    video_vae_detail::check(s_len <= std::numeric_limits<int>::max() - 15 && bh <= static_cast<uint64_t>(std::numeric_limits<int>::max()),
                            "invalid FlashAttention dimensions");
    const uint64_t q_blocks = (static_cast<uint64_t>(s_len) + 15) / 16;
    const uint64_t total_wi = video_vae_detail::checked_mul_u64(
        video_vae_detail::checked_mul_u64(q_blocks, bh, "FA grid"), 256, "FA work-items");
    q.submit([&](sycl::handler& h) {
        FlashAttnHd64Kernel kern{query, key, value, out, s_len, heads, batch, scale, sycl::local_accessor<float, 1>(32 * 64, h),
                                 sycl::local_accessor<float, 1>(32 * 64, h)};
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(total_wi), 256), kern);
    });
}

void run_norm(sycl::queue& q, const float* x, const float* w, const float* b, float* out, int rows, int dim, float eps, int mode) {
    q.submit([&](sycl::handler& h) {
        NormKernel kern{{}, x, w, b, out, dim, eps, mode, sycl::local_accessor<float, 1>(static_cast<size_t>(dim), h),
                        sycl::local_accessor<float, 1>(64, h)};
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * 64, 64), kern);
    });
}

void run_rope(sycl::queue& q, float* x, const float* cos_t, const float* sin_t, int tokens, int heads, int hd, int rot_half) {
    const size_t pairs = static_cast<size_t>(tokens) * static_cast<size_t>(heads) * static_cast<size_t>(rot_half);
    video_vae_detail::check(pairs <= static_cast<size_t>(std::numeric_limits<int>::max()), "RoPE pair count overflows int");
    const size_t wg = 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((pairs + wg - 1) / wg * wg, wg),
                       RopeKernel{{}, x, cos_t, sin_t, static_cast<int>(pairs), heads, hd, rot_half});
    });
}

void run_glu(sycl::queue& q, const float* x, float* out, int rows, int ffn) {
    const size_t gx = (static_cast<size_t>(ffn) + 63) / 64 * 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>({static_cast<size_t>(rows), gx}, {1, 64}), GluKernel{{}, x, out, ffn});
    });
}

void run_layerscale_residual(sycl::queue& q, float* x, const float* y, const float* scale, int rows, int dim) {
    const size_t gx = (static_cast<size_t>(dim) + 63) / 64 * 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>({static_cast<size_t>(rows), gx}, {1, 64}), LayerScaleResidualKernel{{}, x, y, scale, dim});
    });
}

void run_pack_latent(sycl::queue& q, const float* z, const float* mean, const float* std_, float* out, int t_lat, int h_lat, int w_lat,
                     int channels, bool denorm) {
    const size_t total = static_cast<size_t>(t_lat) * h_lat * w_lat * channels;
    const size_t wg = 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>((total + wg - 1) / wg * wg, wg),
                       PackLatentKernel{{}, z, mean, std_, out, t_lat * h_lat * w_lat, channels, denorm ? 1 : 0});
    });
}

// Rounds src [rows][dim] into dst.
void run_f32_to_bf16(sycl::queue& q, const float* src, uint16_t* dst, int rows, int dim) {
    video_vae_detail::check(src != nullptr && dst != nullptr && rows > 0 && dim > 0 && dim % vops::kWide == 0 && vid::aligned16(dst),
                            "invalid BF16 rounding arguments");
    const size_t units = static_cast<size_t>(rows) * static_cast<size_t>(dim / vops::kWide);
    constexpr size_t wg = vops::kWg;
    q.parallel_for(sycl::nd_range<1>((units + wg - 1) / wg * wg, wg), F32ToBf16Kernel{{}, src, dst, units});
}

// A block linear: FP32 (w, b), or BF16 (w16, b16) under bf16_gemm. The other pair is null.
struct LinearDev {
    const float *w = nullptr, *b = nullptr;
    vid::Bf16Weights w16;
    const uint16_t* b16 = nullptr;
};

struct BlockDev {
    const float *norm1_w, *norm2_w, *scale1, *scale2;
    LinearDev q, k, v, o, ff0, ff2;
};

void upload_tensor(sycl::queue& q, const MiniMaxH3VideoPreadReader& reader, const ltx25::StTensor& t, float* dst, size_t chunk,
                   std::byte* stage, const std::shared_ptr<ltx25::AsyncErrorLatch>& latch) {
    for (uint64_t off = 0; off < t.bytes;) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(chunk, t.bytes - off));
        reader.read(t, off, stage, n);
        q.memcpy(reinterpret_cast<std::byte*>(dst) + off, stage, n);
        q.wait_and_throw();
        latch->throw_if_failed("video VAE weight upload");
        off += n;
    }
}

// Rounds an FP32 tensor on the host and uploads it to dst, a slice at a time. A Vnni16 weight goes through `pack`, which holds
// the whole matrix, and is packed on the card.
void upload_tensor_bf16(sycl::queue& q, const MiniMaxH3VideoPreadReader& reader, const ltx25::StTensor& t, const VideoVaeWeightSlot& slot,
                        uint16_t* dst, const ltx25::DevAlloc<uint16_t>& pack, size_t chunk, std::byte* stage,
                        ltx25::ScopedHostStage<uint16_t>& stage16, const std::shared_ptr<ltx25::AsyncErrorLatch>& latch) {
    const bool packed = slot.layout == vid::WeightLayout::Vnni16;
    video_vae_detail::check_runtime(t.bytes % 4 == 0 && chunk % 4 == 0 && stage16.size() >= chunk / 4 && (!packed || pack.size() >= t.elems),
                                    "BF16 staging too small for " + t.name);
    uint16_t* const rows = packed ? pack.get() : dst;
    for (uint64_t off = 0; off < t.bytes;) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(chunk, t.bytes - off));
        reader.read(t, off, stage, n);
        ltx25::convert_f32_to_bf16(stage, std::span<uint16_t>(stage16.data(), n / 4));
        q.memcpy(rows + off / 4, stage16.data(), n / 2);
        q.wait_and_throw();
        latch->throw_if_failed("video VAE BF16 weight upload");
        off += n;
    }
    if (!packed) return;
    vid::launch_pack_bf16_vnni(q, rows, dst, 0, slot.n, slot.n, slot.k);
    q.wait_and_throw();
    latch->throw_if_failed("video VAE BF16 weight packing");
}

} // namespace

struct MiniMaxH3VideoVaeRunner::Impl {
    sycl::queue q;
    ltx25::PostFreeDrain post_free_; // declared before all allocations: runs after them

    ltx25::DevAlloc<float> weights;
    const float *pq_w = nullptr, *pq_b = nullptr, *pin_w = nullptr, *pin_b = nullptr, *reg_tok = nullptr;
    const float *norm_out_w = nullptr, *norm_out_b = nullptr, *pout_w = nullptr, *pout_b = nullptr;
    std::vector<BlockDev> blocks;
    ltx25::DevAlloc<uint16_t> weights_bf16, act_bf16; // bf16_gemm only: block linears, and the rounded input of the current one
    bool bf16_gemm = false;

    ltx25::DevAlloc<float> x, norm, qbuf, kbuf, vbuf, attn, proj, ffn, glu, tokens_out, cos_dev, sin_dev, mean_dev, std_dev, z_dev;
    std::unique_ptr<ltx25::ScopedHostStage<float>> host_tokens; // download target; leaked when the queue cannot be drained
    int max_tile_tokens = 0;
    int rope_t = -1, rope_h = -1, rope_w = -1;

    ltx25::QueueDrain drain_{q}; // last member: destroyed first

    explicit Impl(const sycl::queue& queue) : q(queue) {}
};

MiniMaxH3VideoVaeRunner::MiniMaxH3VideoVaeRunner(const sycl::queue& queue, const std::string& index_json_path,
                                                 const MiniMaxH3VideoVaeConfig& config, const MiniMaxH3VideoVaeOptions& options)
    : q_(queue), latch_(options.async_latch), cfg_(config) {
    cfg_.validate();
    video_vae_detail::check(q_.is_in_order(), "MiniMax-H3 video VAE queue must be in-order");
    video_vae_detail::check(latch_ != nullptr, "MiniMax-H3 video VAE requires a non-null AsyncErrorLatch matching the queue handler");
    video_vae_detail::check(options.upload_chunk >= 64 && options.upload_chunk <= ltx25::kLtx25UploadChunk &&
                                options.upload_chunk % 64 == 0,
                            "upload_chunk must be a multiple of 64 up to 16 MiB");
    video_vae_detail::check(options.max_tile_tokens > 0, "max_tile_tokens must be positive");
    video_vae_detail::check(cfg_.decoder_attention_head_dim == 64, "GPU FlashAttention requires decoder_attention_head_dim == 64");

    MiniMaxH3VideoShardSet shards = MiniMaxH3VideoShardSet::open(index_json_path);
    const auto specs = minimax_h3_video_vae_tensor_specs(cfg_);
    const auto bound = shards.bind_decoder(cfg_);
    video_vae_detail::check_runtime(specs.size() == bound.size(), "bound tensor count mismatch");

    const VideoVaeWeightPlan plan = video_vae_weight_plan(cfg_, options.bf16_gemm);
    video_vae_detail::check_runtime(plan.slots.size() == specs.size(), "weight plan does not match the tensor specs");
    std::map<std::string, size_t> index_by_name;
    for (size_t i = 0; i < specs.size(); ++i) index_by_name.emplace(specs[i].name, i);

    const int D = cfg_.dim(), C = cfg_.latent_channels, FF = cfg_.ffn_inner(), POD = cfg_.proj_out_dim();
    const size_t norm_slm_bytes = (static_cast<size_t>(D) + 64) * sizeof(float);
    const size_t max_local_mem = q_.get_device().get_info<sycl::info::device::local_mem_size>();
    video_vae_detail::check(norm_slm_bytes <= max_local_mem && (64 * 16 + 64 * 17) * sizeof(float) <= max_local_mem,
                            "device local memory insufficient for video VAE kernels");
    const int64_t max_s64 = static_cast<int64_t>(options.max_tile_tokens) + cfg_.decoder_num_register_tokens + 1;
    video_vae_detail::check(max_s64 <= std::numeric_limits<int>::max(), "max sequence length overflows int");
    const int max_s = static_cast<int>(max_s64);
    const int rd_half = cfg_.rotary_dim() / 2;
    auto elems = [](int64_t a, int64_t b) {
        return video_vae_detail::checked_mul_u64(static_cast<uint64_t>(a), static_cast<uint64_t>(b), "video VAE scratch");
    };
    const uint64_t sD = elems(max_s, D);
    const uint64_t z_elems = elems(options.max_tile_tokens, C);
    uint64_t scratch_floats = video_vae_detail::checked_mul_u64(7, sD, "video VAE scratch");
    scratch_floats = video_vae_detail::checked_add_u64(scratch_floats, elems(max_s, static_cast<int64_t>(2) * FF), "video VAE scratch");
    scratch_floats = video_vae_detail::checked_add_u64(scratch_floats, elems(max_s, FF), "video VAE scratch");
    scratch_floats = video_vae_detail::checked_add_u64(scratch_floats, elems(options.max_tile_tokens, POD), "video VAE scratch");
    scratch_floats = video_vae_detail::checked_add_u64(
        scratch_floats, video_vae_detail::checked_mul_u64(2, elems(max_s, rd_half), "video VAE scratch"), "video VAE scratch");
    scratch_floats = video_vae_detail::checked_add_u64(scratch_floats, static_cast<uint64_t>(2) * C, "video VAE scratch");
    scratch_floats = video_vae_detail::checked_add_u64(scratch_floats, z_elems, "video VAE scratch");
    const uint64_t wt_bytes = video_vae_detail::checked_mul_u64(plan.f32_elems, 4, "video VAE weights bytes");
    const uint64_t sc_bytes = video_vae_detail::checked_mul_u64(scratch_floats, 4, "video VAE scratch bytes");
    device_bytes_ = video_vae_detail::checked_add_u64(
        video_vae_detail::checked_add_u64(wt_bytes, sc_bytes, "video VAE device_bytes"), options.upload_chunk, "video VAE device_bytes");
    const uint64_t act_elems = options.bf16_gemm ? elems(max_s, std::max(D, FF)) : 0;
    if (options.bf16_gemm) {
        uint64_t bf16_elems = video_vae_detail::checked_add_u64(plan.bf16_elems, act_elems, "video VAE BF16 buffers");
        bf16_elems = video_vae_detail::checked_add_u64(bf16_elems, plan.pack_elems, "video VAE BF16 buffers");
        device_bytes_ = video_vae_detail::checked_add_u64(
            device_bytes_, video_vae_detail::checked_mul_u64(bf16_elems, 2, "video VAE BF16 bytes"), "video VAE device_bytes");
    }
    ltx25::require_free_vram(q_, device_bytes_, options.vram_reserve_bytes);

    impl_ = std::make_unique<Impl>(q_);
    impl_->post_free_.armed = true;
    impl_->weights = ltx25::DevAlloc<float>(q_, static_cast<size_t>(plan.f32_elems));
    if (options.bf16_gemm) {
        impl_->bf16_gemm = true;
        impl_->weights_bf16 = ltx25::DevAlloc<uint16_t>(q_, static_cast<size_t>(plan.bf16_elems));
        impl_->act_bf16 = ltx25::DevAlloc<uint16_t>(q_, static_cast<size_t>(act_elems));
    }

    auto wp = [&](const std::string& name) -> const float* {
        const VideoVaeWeightSlot& s = plan.slots[index_by_name.at(name)];
        video_vae_detail::check_runtime(!s.bf16, name + " is not stored in FP32");
        return impl_->weights.get() + s.offset;
    };
    auto linear = [&](const std::string& name) {
        LinearDev l;
        if (!options.bf16_gemm) {
            l.w = wp(name + ".weight");
            l.b = wp(name + ".bias");
            return l;
        }
        const VideoVaeWeightSlot &w = plan.slots[index_by_name.at(name + ".weight")], &b = plan.slots[index_by_name.at(name + ".bias")];
        video_vae_detail::check_runtime(w.bf16 && b.bf16, name + " is not stored in BF16");
        l.w16 = {impl_->weights_bf16.get() + w.offset, w.layout};
        l.b16 = impl_->weights_bf16.get() + b.offset;
        return l;
    };
    impl_->pq_w = wp("post_quant_conv.weight");
    impl_->pq_b = wp("post_quant_conv.bias");
    impl_->pin_w = wp("decoder.proj_in.weight");
    impl_->pin_b = wp("decoder.proj_in.bias");
    impl_->reg_tok = wp("decoder.register_tokens");
    impl_->norm_out_w = wp("decoder.norm_out.weight");
    impl_->norm_out_b = wp("decoder.norm_out.bias");
    impl_->pout_w = wp("decoder.proj_out.weight");
    impl_->pout_b = wp("decoder.proj_out.bias");
    impl_->blocks.resize(static_cast<size_t>(cfg_.decoder_num_layers));
    for (int b = 0; b < cfg_.decoder_num_layers; ++b) {
        const std::string p = "decoder.transformer_blocks." + std::to_string(b) + ".";
        impl_->blocks[static_cast<size_t>(b)] = {
            wp(p + "norm1.weight"), wp(p + "norm2.weight"), wp(p + "scale1"), wp(p + "scale2"),
            linear(p + "attn.to_q"), linear(p + "attn.to_k"), linear(p + "attn.to_v"), linear(p + "attn.to_out.0"),
            linear(p + "ff.net.0.proj"), linear(p + "ff.net.2"),
        };
    }

    impl_->x = ltx25::DevAlloc<float>(q_, static_cast<size_t>(sD));
    impl_->norm = ltx25::DevAlloc<float>(q_, static_cast<size_t>(sD));
    impl_->qbuf = ltx25::DevAlloc<float>(q_, static_cast<size_t>(sD));
    impl_->kbuf = ltx25::DevAlloc<float>(q_, static_cast<size_t>(sD));
    impl_->vbuf = ltx25::DevAlloc<float>(q_, static_cast<size_t>(sD));
    impl_->attn = ltx25::DevAlloc<float>(q_, static_cast<size_t>(sD));
    impl_->proj = ltx25::DevAlloc<float>(q_, static_cast<size_t>(sD));
    impl_->ffn = ltx25::DevAlloc<float>(q_, static_cast<size_t>(elems(max_s, 2 * FF)));
    impl_->glu = ltx25::DevAlloc<float>(q_, static_cast<size_t>(elems(max_s, FF)));
    impl_->tokens_out = ltx25::DevAlloc<float>(q_, static_cast<size_t>(elems(options.max_tile_tokens, POD)));
    impl_->cos_dev = ltx25::DevAlloc<float>(q_, static_cast<size_t>(elems(max_s, rd_half)));
    impl_->sin_dev = ltx25::DevAlloc<float>(q_, static_cast<size_t>(elems(max_s, rd_half)));
    impl_->mean_dev = ltx25::DevAlloc<float>(q_, static_cast<size_t>(C));
    impl_->std_dev = ltx25::DevAlloc<float>(q_, static_cast<size_t>(C));
    impl_->z_dev = ltx25::DevAlloc<float>(q_, static_cast<size_t>(z_elems));
    impl_->max_tile_tokens = options.max_tile_tokens;
    impl_->host_tokens = std::make_unique<ltx25::ScopedHostStage<float>>(static_cast<size_t>(elems(options.max_tile_tokens, POD)),
                                                                         std::initializer_list<sycl::queue*>{&q_});

    ltx25::ScopedHostStage<std::byte> stage(options.upload_chunk, {&q_});

    ltx25::ScopedHostStage<float> stat_stage(static_cast<size_t>(2) * C, {&q_});
    std::copy_n(cfg_.latents_mean.data(), C, stat_stage.data());
    std::copy_n(cfg_.latents_std.data(), C, stat_stage.data() + C);
    q_.memcpy(impl_->mean_dev.get(), stat_stage.data(), C * sizeof(float));
    q_.memcpy(impl_->std_dev.get(), stat_stage.data() + C, C * sizeof(float));
    q_.wait_and_throw();
    latch_->throw_if_failed("video VAE stats upload");

    std::map<std::string, std::unique_ptr<MiniMaxH3VideoPreadReader>> readers;
    for (const auto& [fname, fptr] : shards.files) {
        (void)fptr;
        readers.emplace(fname, std::make_unique<MiniMaxH3VideoPreadReader>(shards.dir + fname));
    }
    std::optional<ltx25::ScopedHostStage<uint16_t>> stage16;
    ltx25::DevAlloc<uint16_t> pack; // whole row-major matrix on its way to Vnni16; freed when the constructor returns
    if (options.bf16_gemm) {
        stage16.emplace(options.upload_chunk / 4, std::initializer_list<sycl::queue*>{&q_});
        if (plan.pack_elems > 0) pack = ltx25::DevAlloc<uint16_t>(q_, static_cast<size_t>(plan.pack_elems));
    }
    for (size_t i = 0; i < specs.size(); ++i) {
        const VideoVaeWeightSlot& slot = plan.slots[i];
        const MiniMaxH3VideoPreadReader& reader = *readers.at(bound[i].shard_name);
        if (slot.bf16)
            upload_tensor_bf16(q_, reader, *bound[i].tensor, slot, impl_->weights_bf16.get() + slot.offset, pack, options.upload_chunk,
                               stage.data(), *stage16, latch_);
        else
            upload_tensor(q_, reader, *bound[i].tensor, impl_->weights.get() + slot.offset, options.upload_chunk, stage.data(), latch_);
    }
    q_.wait_and_throw();
    latch_->throw_if_failed("video VAE load complete");
}

MiniMaxH3VideoVaeRunner::~MiniMaxH3VideoVaeRunner() = default;

void MiniMaxH3VideoVaeRunner::check_async(const char* where) const {
    if (latch_) latch_->throw_if_failed(where);
}

void MiniMaxH3VideoVaeRunner::run_one_item(const float* z_item, int t_lat, int h_lat, int w_lat, float* out_item,
                                           bool input_denormalized) {
    check_async("video VAE entry");
    const ltx25::QueueDrain drain(q_);
    const int C = cfg_.latent_channels, D = cfg_.dim(), H = cfg_.decoder_num_attention_heads, HD = cfg_.decoder_attention_head_dim;
    const int FF = cfg_.ffn_inner(), POD = cfg_.proj_out_dim();
    const int R = cfg_.decoder_num_register_tokens, rd_half = cfg_.rotary_dim() / 2;
    const int64_t patches64 = static_cast<int64_t>(t_lat) * static_cast<int64_t>(h_lat) * static_cast<int64_t>(w_lat);
    video_vae_detail::check(patches64 > 0 && patches64 <= impl_->max_tile_tokens, "tile latent pack exceeds max_tile_tokens");
    const int patches = static_cast<int>(patches64);
    const int S = patches + R + 1;
    const float eps = cfg_.decoder_norm_eps;
    const size_t z_elems = static_cast<size_t>(patches) * static_cast<size_t>(C);
    video_vae_detail::check(z_elems <= impl_->z_dev.size() && z_elems <= impl_->attn.size(),
                            "tile latent pack exceeds scratch capacity");

    // Owned until the queue is confirmed idle, on exception paths too; the caller's tile may be gone by then.
    ltx25::ScopedHostStage<float> z_stage(z_elems, {&q_});
    std::copy_n(z_item, z_elems, z_stage.data());

    const bool prof_on = h3_vvae_prof_on() && q_.has_property<sycl::property::queue::enable_profiling>();
    std::optional<sycl::event> up0, up1, bl0, bl1, no0, no1;
    try {
        // Stage 1: upload host latent tile into z_dev, pack to channel-last, post_quant_conv (C->C), proj_in (C->D),
        // append registers + zero cls token.
        if (prof_on) up0 = q_.ext_oneapi_submit_barrier();
        q_.memcpy(impl_->z_dev.get(), z_stage.data(), z_elems * sizeof(float));
        run_pack_latent(q_, impl_->z_dev.get(), impl_->mean_dev.get(), impl_->std_dev.get(), impl_->attn.get(), t_lat, h_lat, w_lat, C,
                        !input_denormalized);
        run_sgemm(q_, impl_->attn.get(), impl_->pq_w, impl_->pq_b, impl_->qbuf.get(), patches, C, C, 0);
        run_sgemm(q_, impl_->qbuf.get(), impl_->pin_w, impl_->pin_b, impl_->x.get(), patches, D, C, 0);
        if (R > 0) q_.memcpy(impl_->x.get() + static_cast<size_t>(patches) * D, impl_->reg_tok, static_cast<size_t>(R) * D * sizeof(float));
        q_.memset(impl_->x.get() + static_cast<size_t>(patches + R) * D, 0, static_cast<size_t>(D) * sizeof(float));

        if (impl_->rope_t != t_lat || impl_->rope_h != h_lat || impl_->rope_w != w_lat) {
            const VideoVaeRopeTables rope =
                video_vae_build_rope(t_lat, h_lat, w_lat, cfg_.rotary_dim(), cfg_.decoder_rope_theta, R + 1);
            const size_t rope_elems = static_cast<size_t>(S) * static_cast<size_t>(rd_half);
            // One stage for both copies: if the second submission throws, the first may still be reading.
            ltx25::ScopedHostStage<float> rope_stage(2 * rope_elems, {&q_});
            std::copy_n(rope.cos.data(), rope_elems, rope_stage.data());
            std::copy_n(rope.sin.data(), rope_elems, rope_stage.data() + rope_elems);
            q_.memcpy(impl_->cos_dev.get(), rope_stage.data(), rope_elems * sizeof(float));
            q_.memcpy(impl_->sin_dev.get(), rope_stage.data() + rope_elems, rope_elems * sizeof(float));
            q_.wait_and_throw();
            check_async("video VAE RoPE upload");
            impl_->rope_t = t_lat;
            impl_->rope_h = h_lat;
            impl_->rope_w = w_lat;
        }

        if (prof_on) {
            up1 = q_.ext_oneapi_submit_barrier();
            up1->wait_and_throw();
            minimax_h3_video_vae_dev_prof_add_tile_stage(0, h3_vvae_span_ms(up0, up1));
            up0.reset(); up1.reset();               // read & release stage-1 pair immediately, never retained across tile stages
            bl0 = q_.ext_oneapi_submit_barrier();
        }
        // The input of the next block linears. Under bf16_gemm it is rounded once, however many linears read it.
        const float* in = nullptr;
        const auto set_input = [&](const float* a, int k) {
            in = a;
            if (impl_->bf16_gemm) run_f32_to_bf16(q_, a, impl_->act_bf16.get(), S, k);
        };
        const auto linear = [&](const LinearDev& l, float* out, int n, int k) {
            if (impl_->bf16_gemm) vid::launch_bf16_xmx_gemm<float>(q_, impl_->act_bf16.get(), l.w16, l.b16, out, S, n, k);
            else run_sgemm(q_, in, l.w, l.b, out, S, n, k, 0);
        };
        for (int b = 0; b < cfg_.decoder_num_layers; ++b) {
            const BlockDev& bw = impl_->blocks[static_cast<size_t>(b)];
            run_norm(q_, impl_->x.get(), bw.norm1_w, nullptr, impl_->norm.get(), S, D, eps, 0);
            set_input(impl_->norm.get(), D);
            linear(bw.q, impl_->qbuf.get(), D, D);
            linear(bw.k, impl_->kbuf.get(), D, D);
            linear(bw.v, impl_->vbuf.get(), D, D);
            run_norm(q_, impl_->qbuf.get(), nullptr, nullptr, impl_->qbuf.get(), S * H, HD, eps, 1); // norm_q: no affine
            run_norm(q_, impl_->kbuf.get(), nullptr, nullptr, impl_->kbuf.get(), S * H, HD, eps, 1); // norm_k: no affine
            run_rope(q_, impl_->qbuf.get(), impl_->cos_dev.get(), impl_->sin_dev.get(), S, H, HD, rd_half);
            run_rope(q_, impl_->kbuf.get(), impl_->cos_dev.get(), impl_->sin_dev.get(), S, H, HD, rd_half);
            run_flash_attn_hd64(q_, impl_->qbuf.get(), impl_->kbuf.get(), impl_->vbuf.get(), impl_->attn.get(), 1, S, H);
            set_input(impl_->attn.get(), D);
            linear(bw.o, impl_->proj.get(), D, D);
            run_layerscale_residual(q_, impl_->x.get(), impl_->proj.get(), bw.scale1, S, D);

            run_norm(q_, impl_->x.get(), bw.norm2_w, nullptr, impl_->norm.get(), S, D, eps, 0);
            set_input(impl_->norm.get(), D);
            linear(bw.ff0, impl_->ffn.get(), 2 * FF, D);
            run_glu(q_, impl_->ffn.get(), impl_->glu.get(), S, FF);
            set_input(impl_->glu.get(), FF);
            linear(bw.ff2, impl_->proj.get(), D, FF);
            run_layerscale_residual(q_, impl_->x.get(), impl_->proj.get(), bw.scale2, S, D);
        }

        if (prof_on) {
            bl1 = q_.ext_oneapi_submit_barrier();
            bl1->wait_and_throw();
            minimax_h3_video_vae_dev_prof_add_tile_stage(1, h3_vvae_span_ms(bl0, bl1));
            bl0.reset(); bl1.reset();               // read & release blocks pair immediately
            no0 = q_.ext_oneapi_submit_barrier();
        }
        run_norm(q_, impl_->x.get(), impl_->norm_out_w, impl_->norm_out_b, impl_->norm.get(), patches, D, eps, 2);
        run_sgemm(q_, impl_->norm.get(), impl_->pout_w, impl_->pout_b, impl_->tokens_out.get(), patches, POD, D, 0);
        q_.memcpy(impl_->host_tokens->data(), impl_->tokens_out.get(),
                  static_cast<size_t>(patches) * static_cast<size_t>(POD) * sizeof(float));
        if (prof_on) no1 = q_.ext_oneapi_submit_barrier();
        q_.wait_and_throw();
        check_async("video VAE tile decode");
        if (prof_on) {
            minimax_h3_video_vae_dev_prof_add_tile_stage(2, h3_vvae_span_ms(no0, no1));
            no0.reset(); no1.reset();               // read & release tail pair immediately (nothing kept across tile loop)
        }
    } catch (...) {
        quarantined_ = true;
        throw;
    }

    const VideoVaeVolume vol =
        video_vae_unpatchify(impl_->host_tokens->data(), 1, t_lat, h_lat, w_lat, cfg_.out_channels, cfg_.patch_size_t, cfg_.patch_size);
    std::copy(vol.data.begin(), vol.data.end(), out_item);
}

void MiniMaxH3VideoVaeRunner::decode_tile(const float* z, int batch, int t_lat, int h_lat, int w_lat, float* out,
                                          bool input_denormalized) {
    video_vae_detail::check(!quarantined_, "runner was quarantined");
    check_async("video VAE decode_tile entry");
    video_vae_detail::check(z != nullptr && out != nullptr && batch > 0 && t_lat > 0 && h_lat > 0 && w_lat > 0,
                            "invalid decode_tile arguments");
    const int64_t patches64 = video_vae_detail::checked_mul_i64(
        video_vae_detail::checked_mul_i64(t_lat, h_lat, "tile patches"), w_lat, "tile patches");
    video_vae_detail::check(patches64 > 0 && patches64 <= impl_->max_tile_tokens, "tile exceeds max_tile_tokens");
    const int patches = static_cast<int>(patches64);
    const size_t in_item = static_cast<size_t>(cfg_.latent_channels) * static_cast<size_t>(patches);
    const size_t out_item = static_cast<size_t>(cfg_.out_channels) * static_cast<size_t>(t_lat) * static_cast<size_t>(cfg_.patch_size_t) *
                            static_cast<size_t>(h_lat) * static_cast<size_t>(cfg_.patch_size) * static_cast<size_t>(w_lat) *
                            static_cast<size_t>(cfg_.patch_size);
    for (int b = 0; b < batch; ++b)
        run_one_item(z + static_cast<size_t>(b) * in_item, t_lat, h_lat, w_lat, out + static_cast<size_t>(b) * out_item,
                     input_denormalized);
}

std::vector<VideoVaeVolume> MiniMaxH3VideoVaeRunner::decode_chunk_tiles(const VideoVaeVolume& chunk_latents, int first_tile,
                                                                       int end_tile, bool input_denormalized) {
    video_vae_detail::check(!quarantined_, "runner was quarantined");
    check_async("video VAE decode_chunk_tiles entry");
    video_vae_detail::check(chunk_latents.c() == cfg_.latent_channels, "chunk latent channel count mismatch");
    const int h_lat = chunk_latents.h(), w_lat = chunk_latents.w();
    const VideoVaeTileSplit ys = video_vae_split_tiles(h_lat * cfg_.patch_size, cfg_.tile_sample_min_height,
                                                      cfg_.tile_sample_min_overlap_height, cfg_.patch_size);
    const VideoVaeTileSplit xs = video_vae_split_tiles(w_lat * cfg_.patch_size, cfg_.tile_sample_min_width,
                                                      cfg_.tile_sample_min_overlap_width, cfg_.patch_size);
    const int rows = static_cast<int>(ys.starts.size()), cols = static_cast<int>(xs.starts.size());
    const int total = rows * cols;
    video_vae_detail::check(0 <= first_tile && first_tile <= end_tile && end_tile <= total, "spatial tile range out of bounds");
    for (size_t i = 0; i < ys.starts.size(); ++i)
        video_vae_detail::check(ys.starts[i] % cfg_.patch_size == 0 && ys.lengths[i] % cfg_.patch_size == 0,
                                "spatial height tile not latent-aligned");
    for (size_t i = 0; i < xs.starts.size(); ++i)
        video_vae_detail::check(xs.starts[i] % cfg_.patch_size == 0 && xs.lengths[i] % cfg_.patch_size == 0,
                                "spatial width tile not latent-aligned");

    std::vector<VideoVaeVolume> out;
    out.reserve(static_cast<size_t>(end_tile - first_tile));
    for (int job = first_tile; job < end_tile; ++job) {
        const int i = job / cols, j = job % cols;
        const int h0 = ys.starts[static_cast<size_t>(i)] / cfg_.patch_size;
        const int hh = ys.lengths[static_cast<size_t>(i)] / cfg_.patch_size;
        const int w0 = xs.starts[static_cast<size_t>(j)] / cfg_.patch_size;
        const int ww = xs.lengths[static_cast<size_t>(j)] / cfg_.patch_size;
        const VideoVaeVolume sub = video_vae_crop(chunk_latents, 0, chunk_latents.t(), h0, h0 + hh, w0, w0 + ww);
        VideoVaeVolume dec(chunk_latents.b(), cfg_.out_channels, chunk_latents.t() * cfg_.patch_size_t, hh * cfg_.patch_size,
                           ww * cfg_.patch_size);
        decode_tile(sub.data.data(), sub.b(), sub.t(), sub.h(), sub.w(), dec.data.data(), input_denormalized);
        out.push_back(std::move(dec));
    }
    return out;
}

VideoVaeVolume MiniMaxH3VideoVaeRunner::decode(const float* latents, int batch, int t_lat, int h_lat, int w_lat,
                                               bool apply_imagenet_denorm) {
    video_vae_detail::check(!quarantined_, "runner was quarantined");
    check_async("video VAE decode entry");
    video_vae_detail::check(latents != nullptr && batch > 0 && t_lat > 0 && h_lat > 0 && w_lat > 0, "invalid decode arguments");
    VideoVaeVolume z(batch, cfg_.latent_channels, t_lat, h_lat, w_lat);
    std::copy_n(latents, z.size(), z.data.begin());
    for (int b = 0; b < z.b(); ++b)
        for (int c = 0; c < z.c(); ++c)
            for (int t = 0; t < z.t(); ++t)
                for (int h = 0; h < z.h(); ++h)
                    for (int w = 0; w < z.w(); ++w)
                        z.at(b, c, t, h, w) = z.at(b, c, t, h, w) * cfg_.latents_std[c] + cfg_.latents_mean[c];

    VideoTemporalStitcher stitcher(cfg_, t_lat);
    const VideoTemporalPlan& plan = stitcher.plan();
    int rows = 1, cols = 1;
    if (cfg_.use_tiling) {
        const auto ys = video_vae_split_tiles(h_lat * cfg_.patch_size, cfg_.tile_sample_min_height,
                                              cfg_.tile_sample_min_overlap_height, cfg_.patch_size);
        const auto xs = video_vae_split_tiles(w_lat * cfg_.patch_size, cfg_.tile_sample_min_width,
                                              cfg_.tile_sample_min_overlap_width, cfg_.patch_size);
        rows = static_cast<int>(ys.starts.size());
        cols = static_cast<int>(xs.starts.size());
    }

    for (int ci = 0; ci < plan.num_chunks; ++ci) {
        const int l_clip = video_vae_chunk_latent_frames(plan, ci);
        const int start = ci * plan.tokens_chunk_size;
        VideoVaeVolume chunk_z(batch, cfg_.latent_channels, l_clip, h_lat, w_lat);
        for (int b = 0; b < batch; ++b)
            for (int c = 0; c < cfg_.latent_channels; ++c)
                for (int t = 0; t < l_clip; ++t)
                    for (int h = 0; h < h_lat; ++h)
                        for (int w = 0; w < w_lat; ++w)
                            chunk_z.at(b, c, t, h, w) = z.at(b, c, std::min(start + t, t_lat - 1), h, w);

        VideoVaeVolume chunk_dec;
        if (cfg_.use_tiling) {
            const auto ys = video_vae_split_tiles(h_lat * cfg_.patch_size, cfg_.tile_sample_min_height,
                                                  cfg_.tile_sample_min_overlap_height, cfg_.patch_size);
            const auto xs = video_vae_split_tiles(w_lat * cfg_.patch_size, cfg_.tile_sample_min_width,
                                                  cfg_.tile_sample_min_overlap_width, cfg_.patch_size);
            auto tiles = decode_chunk_tiles(chunk_z, 0, rows * cols, true);
            chunk_dec = video_vae_stitch_tiles(tiles, rows, cols, ys.overlaps, xs.overlaps);
        } else {
            // Untiled: one full-frame tile (respect max_tile_tokens limit).
            const int64_t untiled_patches = video_vae_detail::checked_mul_i64(
                video_vae_detail::checked_mul_i64(l_clip, h_lat, "untiled patches"), w_lat, "untiled patches");
            video_vae_detail::check(t_lat >= 0 && untiled_patches > 0 && untiled_patches <= impl_->max_tile_tokens,
                                    "untiled chunk exceeds max_tile_tokens; enable tiling");
            chunk_dec = VideoVaeVolume(batch, cfg_.out_channels, l_clip * cfg_.patch_size_t, h_lat * cfg_.patch_size,
                                       w_lat * cfg_.patch_size);
            decode_tile(chunk_z.data.data(), batch, l_clip, h_lat, w_lat, chunk_dec.data.data(), true);
        }
        video_vae_detail::check(chunk_dec.h() == h_lat * cfg_.patch_size && chunk_dec.w() == w_lat * cfg_.patch_size,
                                "decoded chunk spatial size mismatch");
        stitcher.push(chunk_dec);
    }
    return stitcher.finish(apply_imagenet_denorm);
}

sycl::queue make_minimax_h3_video_vae_queue(const sycl::device& device, const std::shared_ptr<ltx25::AsyncErrorLatch>& latch) {
    video_vae_detail::check(latch != nullptr, "queue needs a non-null AsyncErrorLatch");
    const sycl::async_handler handler = ltx25::make_ltx25_async_handler(latch);
    const sycl::context context(device, handler);
    const sycl::property_list props = h3_vvae_prof_on()
        ? sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}
        : sycl::property_list{sycl::property::queue::in_order{}};
    return sycl::queue(context, device, handler, props);
}

std::unique_ptr<MiniMaxH3VideoVaeRunner> make_minimax_h3_video_vae_runner(const sycl::queue& queue,
                                                                         const std::string& index_json_path,
                                                                         const MiniMaxH3VideoVaeConfig& config,
                                                                         const MiniMaxH3VideoVaeOptions& options) {
    return std::make_unique<MiniMaxH3VideoVaeRunner>(queue, index_json_path, config, options);
}

} // namespace b70::minimax_h3

#endif // B70_SHARED_HOST_ONLY
