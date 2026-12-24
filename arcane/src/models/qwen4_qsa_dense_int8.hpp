#pragma once
// Wave-26Q: dense causal prefill attention over the Q8_0 KV cache (HD = 256, 8 query heads per KV head, M >= 32).
//
// It replaces two dense kernels behind launch_gqa_attn_impl<true>: EsimdFa2Attn256Kernel (what 64-byte aligned buffers
// really run) and its much slower fallback GqaFlashAttn256Fa2Kernel<true>.
// One work-group owns 8 or 16 query rows x 1 KV head; a thread owns 8 rows x 1 head x 64 dims. All 64 or 128 query
// vectors read the same 32-key K and V tiles, so the int8 codes are unpacked once per group: a thread turns one
// 16 key x 16 dim block into scaled FP16 (VNNI order) in SLM and the FP16 DPAS then chain with no conversions.
// Two barriers per 32-key chunk instead of four, because each phase works ahead:
//   A: P x V of chunk c-1, then Q x K of chunk c; publish the partial scores of this 64-dim slice.
//   B: softmax of two of the thread's eight rows over all 32 keys; publish the weights; stage V of c and K of c+1.
// Query rows are normalized to their own maximum before the FP16 conversion, the factor goes into the FP32 scores.
// A V block with scales above 512 is staged divided by 256 (127 * scale would not fit FP16).
// A query head holding NaN/Inf returns zeros. Non-finite value scales count as zero, so a future key cannot poison a
// live row. Same precision class as the kernels it replaces, not bit-identical to them.
// B70_QSA_DENSE_Q8_INT8=0 restores launch_gqa_attn_impl. Never used in Lossless, tree, wide, sparse or FP16-cache runs.
#include "device.hpp"
#include "platform.hpp"
#include <cstdint>
#include <functional>
#include <limits>
#ifndef B70_XE_LPG
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace b70::qwen4_qsa_dense_int8 {

inline constexpr int kHD = 256;
inline constexpr int kGQA = 8;
inline constexpr int kMaxTokens = 1 << 24;   // 2D block load surface height limit

struct Args {
    const float* Q;                // [M][n_heads][256]
    const int8_t* k;               // [pos0 + M][n_kv_heads][256]
    const sycl::half* k_sc;        // [pos0 + M][n_kv_heads][8]
    const int8_t* v;
    const sycl::half* v_sc;
    float* out;                    // [M][n_heads][256]
    int M, pos0, n_heads, n_kv_heads;
    float scale;
};

#ifndef B70_XE_LPG
namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;

// kBlocks = 8-row blocks per work-group.
template <int kBlocks>
struct Kernel {
    static_assert(kBlocks == 1 || kBlocks == 2);
    static constexpr int kRows = 8;                        // per thread
    static constexpr int kSlices = 4;
    static constexpr int kDims = kHD / kSlices;            // 64 per thread
    static constexpr int kBlockThreads = kGQA * kSlices;
    static constexpr int kThreads = kBlocks * kBlockThreads;
    static constexpr int kChunk = 32;                      // keys
    static constexpr int kTiles = kDims / 16;
    // SLM: K and V tiles [half][16-dim block] FP16, partial scores [head][slice][half][row][16 keys] FP32, weights
    // [head][half][row][16 keys] FP16, {alpha[8], weight sum[8]} [head], V units [half][16-dim block]. "head" also counts
    // through the row blocks.
    static constexpr int kHeads = kBlocks * kGQA;
    static constexpr uint32_t kTile = 512, kSlice = 1024;
    static constexpr uint32_t kK = 0;
    static constexpr uint32_t kV = kChunk * kHD * 2;
    static constexpr uint32_t kPart = 2 * kV;
    static constexpr uint32_t kP = kPart + kHeads * kSlices * kSlice;
    static constexpr uint32_t kInfo = kP + kHeads * 512;
    static constexpr uint32_t kUnits = kInfo + kHeads * 64;
    static constexpr uint32_t kSlm = kUnits + 128;
    static constexpr float kLow = -std::numeric_limits<float>::max();
    static constexpr float kInf = std::numeric_limits<float>::infinity();
    static constexpr auto kHint = esx::cache_hint::cached;
    using hf = sycl::half;

    Args a;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    // FP32 scales of 16 consecutive keys for one 32-dim block; zero past the end of the cache.
    ESIMD_INLINE es::simd<float, 16> scales(const hf* sc, int key0, int kvh, int block) const SYCL_ESIMD_FUNCTION {
        const es::simd<uint32_t, 16> tok(uint32_t(key0), 1u);
        const es::simd<uint32_t, 16> off = tok * uint32_t(a.n_kv_heads * (kHD / 32) * 2);
        const es::simd<hf, 16> s = es::gather<hf, 16>(sc + kvh * (kHD / 32) + block, off, tok < uint32_t(a.pos0 + a.M),
                                                      es::simd<hf, 16>(hf(0.0f)));
        return es::simd<float, 16>(s);
    }

    // Codes and scales that stage_k/stage_v of this tile (all 16 scale rows, one per thread) will read.
    ESIMD_INLINE void prefetch(const int8_t* p, const hf* sc, int k0, int kvh, int tile) const SYCL_ESIMD_FUNCTION {
        const int key0 = k0 + (tile >> 4) * 16, dt = tile & 15;
        const uint32_t pitch = uint32_t(a.n_kv_heads) * kHD - 1, height = uint32_t(a.pos0 + a.M) - 1;
        esx::lsc_prefetch_2d<int8_t, 16, 16, 1, kHint, kHint>(p, pitch, height, pitch, kvh * kHD + dt * 16, key0);
        const int row = es::min(key0 + dt, a.pos0 + a.M - 1);
        es::prefetch<uint32_t, 1>(reinterpret_cast<const uint32_t*>(sc + (size_t(row) * a.n_kv_heads + kvh) * (kHD / 32)),
            es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>});
    }

    // 16 keys x 16 dims of K, DPAS order [dim pair][key][2].
    ESIMD_INLINE void stage_k(int k0, int kvh, int lid) const SYCL_ESIMD_FUNCTION {
        const int key0 = k0 + (lid >> 4) * 16, dt = lid & 15;
        const uint32_t pitch = uint32_t(a.n_kv_heads) * kHD - 1;
        es::simd<uint32_t, 64> w = esx::lsc_load_2d<uint32_t, 4, 16, 1, true, false, kHint, kHint>(
            reinterpret_cast<const uint32_t*>(a.k), pitch, uint32_t(a.pos0 + a.M) - 1, pitch, kvh * (kHD / 4) + dt * 4, key0);
        es::simd<hf, 16> s = scales(a.k_sc, key0, kvh, dt >> 1);
        es::simd<uint32_t, 16> pair = s.template bit_cast_view<uint16_t>();       // {s, s} per key
        pair |= pair << 16;
        es::simd<hf, 256> b;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            es::simd<int8_t, 64> c = w.template select<16, 1>((g >> 1) * 16).template bit_cast_view<int8_t>();
            es::simd<int16_t, 32> i;
            i.template select<16, 2>(0) = c.template select<16, 4>((g & 1) * 2);
            i.template select<16, 2>(1) = c.template select<16, 4>((g & 1) * 2 + 1);
            b.template select<32, 1>(g * 32) = es::simd<hf, 32>(i) * pair.template bit_cast_view<hf>();
        }
        es::slm_block_store<hf, 256>(kK + uint32_t(lid) * kTile, b);
    }

    // 16 keys x 16 dims of V, DPAS order [key pair][dim][2]. Returns the unit the block is stored in.
    ESIMD_INLINE float stage_v(int k0, int kvh, int lid) const SYCL_ESIMD_FUNCTION {
        const int key0 = k0 + (lid >> 4) * 16, dt = lid & 15;
        const uint32_t pitch = uint32_t(a.n_kv_heads) * kHD - 1;
        es::simd<int8_t, 256> c = esx::lsc_load_2d<int8_t, 16, 16, 1, false, false, kHint, kHint>(
            a.v, pitch, uint32_t(a.pos0 + a.M) - 1, pitch, kvh * kHD + dt * 16, key0);
        es::simd<float, 16> sf = scales(a.v_sc, key0, kvh, dt >> 1);
        const es::simd<float, 16> mag = es::abs(sf);
        sf = es::merge(sf, es::simd<float, 16>(0.0f), mag <= 65504.0f);
        const es::simd_mask<16> big = (mag >= 512.0f) & (mag <= 65504.0f);
        const bool wide = big.any();
        if (wide) sf *= 1.0f / 256.0f;
        es::simd<hf, 16> s = sf;
        es::simd<uint32_t, 8> pair = s.template bit_cast_view<uint32_t>();
        es::simd<hf, 256> b;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            es::simd<int16_t, 32> i;
            i.template select<16, 2>(0) = c.template select<16, 1>(g * 32);
            i.template select<16, 2>(1) = c.template select<16, 1>(g * 32 + 16);
            es::simd<uint32_t, 16> f = uint32_t(pair[g]);
            b.template select<32, 1>(g * 32) = es::simd<hf, 32>(i) * f.template bit_cast_view<hf>();
        }
        es::slm_block_store<hf, 256>(kV + uint32_t(lid) * kTile, b);
        return wide ? 256.0f : 1.0f;
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<kSlm>();
        const int lid = int(it.get_local_id(0));
        const int block = lid / kBlockThreads, tile = lid % kBlockThreads;
        const int head = lid >> 2, slice = lid & 3;             // head counts through the row blocks
        const int g = int(it.get_group(0));
        const int kvh = g % a.n_kv_heads;
        constexpr int kGroupRows = kBlocks * kRows;
        const int first = ((a.M + kGroupRows - 1) / kGroupRows - 1 - g / a.n_kv_heads) * kGroupRows;   // longest first
        const int n_keys = a.pos0 + es::min(first + kGroupRows, a.M);
        const int m0 = first + block * kRows;
        const int rows = es::max(0, es::min(kRows, a.M - m0));
        const uint32_t info = kInfo + uint32_t(head) * 64, weights = kP + uint32_t(head) * 512;
        const uint32_t part = kPart + uint32_t(head) * kSlices * kSlice;
        const size_t stride = size_t(a.n_heads) * kHD;
        const size_t at = size_t(m0) * stride + size_t(kvh * kGQA + (head & 7)) * kHD + size_t(slice) * kDims;

        // Query tiles [16-dim block][row][dim], normalized to the row maximum over all 256 dims.
        es::simd<hf, 128> q[kTiles];
        es::simd<float, 2> qs;                              // score factor of this thread's two softmax rows
        {
            es::simd<float, 8> mx = 0.0f;
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                if (r < rows) {
                    const es::simd<float, kDims> av = es::abs(es::simd<float, kDims>(
                        es::block_load<float, kDims>(a.Q + at + size_t(r) * stride, es::properties{es::alignment<4>})));
                    const es::simd_mask<kDims> finite = av <= std::numeric_limits<float>::max();
                    mx[r] = finite.all() ? es::hmax<float>(av) : kInf;
                }
            }
            es::slm_block_store<float, 8>(part + uint32_t(slice) * 32, mx);
            es::barrier();
#pragma unroll
            for (int s = 0; s < kSlices; ++s) mx = es::max(mx, es::simd<float, 8>(es::slm_block_load<float, 8>(part + uint32_t(s) * 32)));
            const es::simd_mask<8> live = (mx > 1e-30f) & (mx < kInf);
            es::simd<float, 8> inv = es::merge(es::simd<float, 8>(1.0f / mx), es::simd<float, 8>(0.0f), live);
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                es::simd<float, kDims> v = 0.0f;
                if (r < rows && float(inv[r]) > 0.0f)
                    v = es::block_load<float, kDims>(a.Q + at + size_t(r) * stride, es::properties{es::alignment<4>}) * float(inv[r]);
                es::simd<hf, kDims> h = v;
#pragma unroll
                for (int d = 0; d < kTiles; ++d) q[d].template select<16, 1>(r * 16) = h.template select<16, 1>(d * 16);
            }
            // NaN factor: every score is NaN, the weight sum fails the final `sum > 0` test and the row is zero.
            es::simd<float, 8> f = es::merge(es::simd<float, 8>(mx * a.scale),
                                             es::simd<float, 8>(std::numeric_limits<float>::quiet_NaN()), mx < kInf);
#pragma unroll
            for (int s = 0; s < kSlices; ++s)
                if (s == slice) qs = f.template select<2, 1>(s * 2);
        }

        es::simd<float, 128> acc[kTiles];
#pragma unroll
        for (int d = 0; d < kTiles; ++d) acc[d] = 0.0f;
        es::simd<float, 2> top = kLow, sum = 0.0f;

        if (block == kBlocks - 1) stage_k(0, kvh, tile);
        es::barrier();
        for (int k0 = 0; k0 < n_keys; k0 += kChunk) {
            if (block == 0) prefetch(a.v, a.v_sc, k0 + kChunk, kvh, tile);
            if (block == kBlocks - 1) prefetch(a.k, a.k_sc, k0 + 2 * kChunk, kvh, tile);
            {
                es::simd<float, 128> z[2];
                z[0] = 0.0f;
                z[1] = 0.0f;
#pragma unroll
                for (int d = 0; d < kTiles; ++d)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
                        z[h] = es::xmx::dpas<8, 8, float>(z[h], es::slm_block_load<hf, 256>(
                            kK + uint32_t(h * 16 + slice * kTiles + d) * kTile), q[d]);
                es::slm_block_store<float, 128>(part + uint32_t(slice) * kSlice, z[0]);
                es::slm_block_store<float, 128>(part + uint32_t(slice) * kSlice + 512, z[1]);
            }
            es::barrier();

            {
                es::simd<float, 64> x;                      // this thread's row pair [half][row][key]
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const uint32_t at = part + uint32_t(h) * 512 + uint32_t(slice) * 128;
                    es::simd<float, 32> y = es::slm_block_load<float, 32>(at) + es::slm_block_load<float, 32>(at + kSlice);
                    y += es::slm_block_load<float, 32>(at + 2 * kSlice) + es::slm_block_load<float, 32>(at + 3 * kSlice);
                    x.template select<32, 1>(h * 32) = y;
                }
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    x.template select<16, 1>(r * 16) *= float(qs[r]);
                    x.template select<16, 1>(32 + r * 16) *= float(qs[r]);
                }
                if (k0 + kChunk > a.pos0 + m0 + 1) {        // the causal edge crosses this chunk
                    const es::simd<int32_t, 16> key(k0, 1);
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const int row = slice * 2 + r;
                        const int last = row < rows ? a.pos0 + m0 + row : -1;
                        x.template select<16, 1>(r * 16).merge(-kInf, key > last);
                        x.template select<16, 1>(32 + r * 16).merge(-kInf, key + 16 > last);
                    }
                }
                es::simd<float, 2> alpha;
                es::simd<hf, 32> w[2];                      // [half][row][key]
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    es::simd<float, 16> x0 = x.template select<16, 1>(r * 16), x1 = x.template select<16, 1>(32 + r * 16);
                    const float old = top[r];
                    const float next = es::max(old, es::hmax<float>(es::simd<float, 16>(es::max(x0, x1))));
                    const float keep = old == next ? 1.0f : float(es::exp(old - next));
                    x0 = es::exp(es::simd<float, 16>(x0 - next));
                    x1 = es::exp(es::simd<float, 16>(x1 - next));
                    w[0].template select<16, 1>(r * 16) = es::simd<hf, 16>(x0);
                    w[1].template select<16, 1>(r * 16) = es::simd<hf, 16>(x1);
                    top[r] = next;
                    sum[r] = float(sum[r]) * keep + es::reduce<float>(es::simd<float, 16>(x0 + x1), std::plus<>());
                    alpha[r] = keep;
                }
                es::slm_block_store<hf, 32>(weights + uint32_t(slice) * 64, w[0]);
                es::slm_block_store<hf, 32>(weights + 256 + uint32_t(slice) * 64, w[1]);
                es::slm_block_store<float, 2>(info + uint32_t(slice) * 8, alpha, es::properties{es::alignment<8>});
                es::slm_block_store<float, 2>(info + 32 + uint32_t(slice) * 8, sum, es::properties{es::alignment<8>});
            }
            if (block == 0) es::slm_scalar_store<float>(kUnits + uint32_t(tile) * 4, stage_v(k0, kvh, tile));
            if (block == kBlocks - 1 && k0 + kChunk < n_keys) stage_k(k0 + kChunk, kvh, tile);
            es::barrier();

            es::simd<hf, 128> p[2];                         // [row][key]
            p[0] = es::slm_block_load<hf, 128>(weights);
            p[1] = es::slm_block_load<hf, 128>(weights + 256);
            es::simd<float, 8> keep = es::slm_block_load<float, 8>(info);
            const es::simd_mask<8> moved = keep != 1.0f;
            if (moved.any()) {
#pragma unroll
                for (int d = 0; d < kTiles; ++d)
#pragma unroll
                    for (int r = 0; r < kRows; ++r) acc[d].template select<16, 1>(r * 16) *= float(keep[r]);
            }
            es::simd<float, 8> units;                       // of this slice's V tiles [half][16-dim block]
            units.template select<4, 1>(0) = es::slm_block_load<float, 4>(kUnits + uint32_t(slice) * 16);
            units.template select<4, 1>(4) = es::slm_block_load<float, 4>(kUnits + 64 + uint32_t(slice) * 16);
            const es::simd_mask<8> scaled = units != 1.0f;
            if (!scaled.any()) {
#pragma unroll
                for (int d = 0; d < kTiles; ++d)
#pragma unroll
                    for (int h = 0; h < 2; ++h)
                        acc[d] = es::xmx::dpas<8, 8, float>(acc[d], es::slm_block_load<hf, 256>(
                            kV + uint32_t(h * 16 + slice * kTiles + d) * kTile), p[h]);
            } else {
#pragma unroll
                for (int d = 0; d < kTiles; ++d)
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const es::simd<float, 128> z = es::xmx::dpas<8, 8, float>(es::simd<float, 128>(0.0f),
                            es::slm_block_load<hf, 256>(kV + uint32_t(h * 16 + slice * kTiles + d) * kTile), p[h]);
                        acc[d] += z * float(units[h * 4 + d]);
                    }
            }
        }

        es::simd<float, 8> total = es::slm_block_load<float, 8>(info + 32);
#pragma unroll
        for (int r = 0; r < kRows; ++r) {
            if (r < rows) {
                const float s = total[r];
                es::simd<float, kDims> o = 0.0f;
                if (s > 0.0f) {
                    const float inv = 1.0f / s;
#pragma unroll
                    for (int d = 0; d < kTiles; ++d) o.template select<16, 1>(d * 16) = acc[d].template select<16, 1>(r * 16) * inv;
                }
                es::block_store<float, kDims>(a.out + at + size_t(r) * stride, o, es::properties{es::alignment<4>});
            }
        }
    }
};

template <int kBlocks>
inline sycl::event submit(sycl::queue& q, const Args& a) {
    using K = Kernel<kBlocks>;
    constexpr int rows = kBlocks * K::kRows;
    const size_t groups = size_t((a.M + rows - 1) / rows) * size_t(a.n_kv_heads);
    return q.parallel_for(sycl::nd_range<1>(groups * K::kThreads, K::kThreads), K{a});
}

// 16-row groups halve the K/V unpacking but fill a whole Xe core each. The 8-row form (one group per core at most) wins
// while all of its groups fit the 32 cores at once.
inline sycl::event submit(sycl::queue& q, const Args& a) {
    return int64_t(a.M) * a.n_kv_heads > 256 ? submit<2>(q, a) : submit<1>(q, a);
}
#endif

inline bool enabled() {
    static const bool on = env_flag("B70_QSA_DENSE_Q8_INT8", true);
    return on;
}

// False when the shape, the pointers or the queue do not qualify.
inline bool applicable(const sycl::queue& q, const Args& a, int head_dim) {
#ifdef B70_XE_LPG
    (void)q; (void)a; (void)head_dim;
    return false;
#else
    const auto aligned = [](const void* p, uintptr_t n) {
        return p != nullptr && (reinterpret_cast<uintptr_t>(p) & (n - 1)) == 0;
    };
    const uint64_t need_slm = int64_t(a.M) * a.n_kv_heads > 256 ? 108544u : 70656u;
    return q.is_in_order() && head_dim == kHD && a.M >= 32 && a.pos0 >= 0 && a.M <= kMaxTokens &&
           a.pos0 <= kMaxTokens - a.M && a.n_kv_heads > 0 && a.n_kv_heads <= 8 && a.n_heads == a.n_kv_heads * kGQA &&
           aligned(a.k, 64) && aligned(a.v, 64) && aligned(a.k_sc, 4) && aligned(a.v_sc, 4) &&
           aligned(a.Q, 4) && aligned(a.out, 4) &&
           q.get_device().get_info<sycl::info::device::local_mem_size>() >= need_slm;
#endif
}

// Returns false when the launch does not qualify; the caller then runs launch_gqa_attn_impl.
inline bool try_launch(sycl::queue& q, const Args& a, int head_dim) {
    if (!enabled() || !applicable(q, a, head_dim)) return false;
#ifndef B70_XE_LPG
    prof_emit(submit(q, a));
#endif
    return true;
}

}  // namespace b70::qwen4_qsa_dense_int8
