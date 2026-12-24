#pragma once
// Wave-26E: Qwen4 sparse prefill attention over the Q8_0 KV cache (head_dim 256, 8 query heads per KV head, kpool 4).
//
// Replaces the generic launch_qsa_sparse_attn_256<true> (one work-group per query head, so each selected K/V row was
// read 8 times). Here a work-group owns one (row, KV head) and serves its 8 query heads: 4 threads x 64 dims.
// The selected keys are walked in chunks of kChunk with an online softmax:
//   1. each thread scores its 64 dims with XMX DPAS and leaves the partial scores in SLM;
//   2. the threads split the chunk's keys, sum the partials and compute exp(score - running max);
//   3. each thread accumulates its 64 output dims with DPAS.
// The int8 codes convert to FP16 exactly. Key block scales are applied to the FP32 partial scores and value block
// scales to the softmax weights, so no dequantized K/V value is rounded. Not bit-identical to the legacy kernel
// (different summation order, FP16 softmax weights); Q8_0 KV itself exists only in Balanced / Speed.
//
// Cache layout (launch_kv_write_q8), kv_dim = n_kv_heads * 256: element (t, kvh, d) at q8[t * kv_dim + kvh * 256 + d],
// its scale at sc[t * kv_dim / 32 + kvh * 8 + d / 32].
// B70_QSA_SPARSE_Q8_FAST=0 disables both Q8 fast paths. For FP16, B70_QSA_SPARSE_F16_FAST also requires
// B70_XMX_SPARSE_ATTN (defaults to B70_XMX_PREFILL). The caller never uses it in Lossless, tree or wide.
#include "device.hpp"
#include "platform.hpp"
#include <cstdint>
#include <limits>
#include <type_traits>
#ifndef B70_XE_LPG
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace b70::qwen4_qsa_q8 {

inline constexpr int kHD = 256;
inline constexpr int kGQA = 8;
inline constexpr int kPool = 4;
inline constexpr int kMaxTokens = 1 << 24;   // 2D block load surface height limit

struct Args {
    const float* Q;                // [M][n_heads][256]
    const void* k;                 // int8 codes, or FP16 values for the FP16 cache
    const sycl::half* k_sc;        // null for the FP16 cache
    const void* v;
    const sycl::half* v_sc;
    const int32_t* top_blocks;     // [M][n_top_pool]
    float* out;                    // [M][n_heads][256]
    int M, pos0, n_top_pool, n_heads, n_kv_heads;
    float scale;
};

#ifndef B70_XE_LPG
namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;

template <bool Q8_KV, int TILES>   // TILES = 16-key tiles per chunk
struct Kernel {
    static constexpr int kThreads = 4;
    static constexpr int kDims = kHD / kThreads;       // 64 per thread
    static constexpr int kChunk = TILES * 16;          // keys
    static constexpr int kOwn = kChunk / kThreads;     // softmax keys per thread
    static_assert(TILES > 0 && kOwn % 8 == 0);
    // SLM bytes: partial scores [thread][key][head], weights [key / 8][head][8], maxima/sums [thread][head], valid masks.
    static constexpr uint32_t kPart = kChunk * kGQA * 4;
    static constexpr uint32_t kW = kThreads * kPart;
    static constexpr uint32_t kMax = kW + kPart;
    static constexpr uint32_t kSum = kMax + kThreads * kGQA * 4;
    static constexpr uint32_t kMask = kSum + kThreads * kGQA * 4;   // TILES * uint32_t (16 key bits per tile)
    static constexpr uint32_t kSlm = kMask + uint32_t(TILES) * 4u;
    static constexpr float kVScale = 64.0f;            // normal fast-path weight scale; extreme v_sc rescales dynamically
    static constexpr float kVFastMin = 0.0625f;
    static constexpr float kVFastMax = 512.0f;
    static constexpr float kVPivot = 4096.0f;          // keeps w * sh * (kVPivot / smax) safely inside normal FP16
    static constexpr float kLoScale = 2048.0f;         // query residuals are <= 2^-12 of the slice maximum
    using hf = sycl::half;

    Args a;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    using Elem = std::conditional_t<Q8_KV, int8_t, hf>;
    static constexpr int kCols = 64 / int(sizeof(Elem));   // dims per 64-byte wide 2D load: 64 (Q8_0) or 32 (FP16)

    struct Tile {
        es::simd<int32_t, 4> y;                 // first cache row of each pool block
        es::simd<Elem, 16 * kCols> v;           // [key][dim]
        es::simd<hf, Q8_KV ? 32 : 1> s;         // [key][32-dim block]
        uint32_t valid;                         // bit j set iff key j in this tile is causally valid & in-range
    };

    // 4 pool blocks = 16 keys. first = position of the tile's first block in the row's attended block list. Blocks past
    // the list or invalid (-1 / >= nv for selected blocks) are cleared in t.valid and masked out by the softmax.
    ESIMD_INLINE void open(const hf* sc, const int32_t* tb, int first, int n_sel, int n_blk, int nv, int tail,
                           int kvh, int slice, Tile& t) const SYCL_ESIMD_FUNCTION {
        const es::simd<int32_t, 4> pos(first, 1);
        es::simd<int32_t, 4> blk = pos;
        if (tb) {
            const es::simd_mask<4> sel = pos < n_sel;
            const es::simd<uint32_t, 4> off = es::merge(pos, es::simd<int32_t, 4>(0), sel) * 4;
            blk = es::gather<int32_t, 4>(tb, off, sel, es::simd<int32_t, 4>(nv));
        }
        uint32_t vmask = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int p = first + i;
            const int b = int(blk[i]);
            if (p < n_sel && b >= 0 && b < nv) vmask |= (0xFu << (i * 4));
            else if (p == n_sel && tail > 0 && b == nv) vmask |= ((1u << tail) - 1u) << (i * 4);
        }
        t.valid = vmask;
        const uint32_t n_keys = uint32_t(a.pos0 + a.M);
        const uint32_t end = (n_keys + kPool - 1) / kPool;
        blk.merge(0, pos >= n_blk);
        const es::simd<uint32_t, 4> ub = blk;
        blk.merge(int32_t(end), ub >= end);     // the first block past the surface: the 2D loads return zeros
        t.y = blk * kPool;
        if constexpr (Q8_KV) {
            es::simd<uint32_t, 16> tok;
#pragma unroll
            for (int i = 0; i < 4; ++i) tok.template select<4, 1>(i * 4) = es::simd<uint32_t, 4>(uint32_t(int(t.y[i])), 1u);
            const uint32_t row = uint32_t(a.n_kv_heads) * (kHD / 32);
            const es::simd<uint32_t, 16> off = (tok * row + uint32_t(kvh * 8 + slice * 2)) * uint32_t(sizeof(hf));
            es::simd<uint32_t, 16> s = es::gather<uint32_t, 16>(reinterpret_cast<const uint32_t*>(sc), off,
                                                                tok < n_keys, es::simd<uint32_t, 16>(0u));
            t.s = s.template bit_cast_view<hf>();
        }
    }

    // Loads the kCols dims from slice dim d0 on for the tile's 16 keys.
    ESIMD_INLINE void load(const void* src, int kvh, int slice, int d0, Tile& t) const SYCL_ESIMD_FUNCTION {
        const uint32_t pitch = uint32_t(a.n_kv_heads) * kHD * uint32_t(sizeof(Elem)) - 1;
        const uint32_t height = uint32_t(a.pos0 + a.M) - 1;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            t.v.template select<4 * kCols, 1>(i * 4 * kCols) =
                esx::lsc_load_2d<Elem, kCols, 4, 1, false, false, esx::cache_hint::uncached, esx::cache_hint::cached>(
                    static_cast<const Elem*>(src), pitch, height, pitch, kvh * kHD + slice * kDims + d0, int(t.y[i]));
    }

    ESIMD_INLINE void load_v(int kvh, int slice, int d0, Tile& v) const SYCL_ESIMD_FUNCTION {
        load(a.v, kvh, slice, d0, v);
        // A partial pool can read future rows. Zero their bits before DPAS (0 * Inf is NaN).
        if (v.valid != 0xffffu) {
#pragma unroll
            for (int i = 0; i < 16; ++i)
                if (!(v.valid & (1u << i))) v.v.template select<kCols, 1>(i * kCols) = Elem(0);
        }
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<kSlm>();
        const int slice = int(it.get_local_id(0));
        const int g = int(it.get_group(0));
        const int m = g / a.n_kv_heads, kvh = g % a.n_kv_heads;
        const int seq = a.pos0 + m + 1;
        const int nv = seq / kPool, tail = seq % kPool;
        const bool sparse = nv > a.n_top_pool;
        const int n_sel = sparse ? a.n_top_pool : nv;           // full blocks; the partial block nv follows them
        const int n_blk = n_sel + (tail ? 1 : 0);
        const int n_att = n_sel * kPool + tail;
        const int32_t* tb = sparse ? a.top_blocks + size_t(m) * a.n_top_pool : nullptr;
        const size_t head0 = (size_t(m) * a.n_heads + size_t(kvh) * kGQA) * kHD + size_t(slice) * kDims;

        // Query as four VNNI tiles [dim pair][lane]. Lanes 0-7 hold the 8 heads, normalized and rounded to FP16; lanes
        // 8-15 would be idle and hold the rounding residuals, which gives FP32-grade scores for the same DPAS count.
        es::simd<uint32_t, 512> qb;
        es::simd<float, 8> qs;
#pragma unroll
        for (int h = 0; h < kGQA; ++h) {
            const es::simd<float, kDims> v = es::block_load<float, kDims>(a.Q + head0 + size_t(h) * kHD,
                                                                          es::properties{es::alignment<4>});
            const float mx = es::hmax<float>(es::abs(v));
            const bool is_nan = !(mx == mx);
            const bool live = is_nan || mx > 1e-30f;
            qs[h] = live ? mx * a.scale : 0.0f;
            const es::simd<float, kDims> u = is_nan ? v : v * (live ? 1.0f / mx : 0.0f);
            es::simd<hf, kDims> hi = u;
            es::simd<hf, kDims> lo = (u - es::simd<float, kDims>(hi)) * kLoScale;
            qb.template select<32, 16>(h) = hi.template bit_cast_view<uint32_t>();
            qb.template select<32, 16>(h + 8) = lo.template bit_cast_view<uint32_t>();
        }

        es::simd<float, 128> acc[4];                            // [16 dims][head][dim]
#pragma unroll
        for (int d = 0; d < 4; ++d) acc[d] = 0.0f;
        es::simd<float, 8> top = -std::numeric_limits<float>::infinity(), sum = 0.0f;

        for (int c = 0; c < n_blk; c += TILES * 4) {
            const int left = (n_blk - c + 3) / 4;
            const int nt = left < TILES ? left : TILES;
            for (int t = 0; t < nt; ++t) {
                Tile k;
                open(a.k_sc, tb, c + t * 4, n_sel, n_blk, nv, tail, kvh, slice, k);
                if (slice == 0) es::slm_scalar_store<uint32_t>(kMask + uint32_t(t) * 4u, k.valid);
                if constexpr (Q8_KV) load(a.k, kvh, slice, 0, k);
                es::simd<float, 128> part = 0.0f;               // [key][head]
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    if constexpr (!Q8_KV) load(a.k, kvh, slice, b * 32, k);
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        es::simd<float, 128> s = 0.0f;
#pragma unroll
                        for (int d = 0; d < 2; ++d) {
                            es::simd<hf, 128> x;
#pragma unroll
                            for (int i = 0; i < 8; ++i)
                                x.template select<16, 1>(i * 16) =
                                    k.v.template select<16, 1>((r * 8 + i) * kCols + (Q8_KV ? b * 32 : 0) + d * 16);
                            s = es::xmx::dpas<8, 8, float>(s,
                                es::simd<hf, 256>(qb.template select<128, 1>(b * 256 + d * 128).template bit_cast_view<hf>()), x);
                        }
#pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            es::simd<float, 8> y =
                                s.template select<8, 1>(i * 16) + s.template select<8, 1>(i * 16 + 8) * (1.0f / kLoScale);
                            if constexpr (Q8_KV) y *= float(hf(k.s[(r * 8 + i) * 2 + b]));
                            part.template select<8, 1>((r * 8 + i) * 8) += y;
                        }
                    }
                }
#pragma unroll
                for (int i = 0; i < 16; ++i) part.template select<8, 1>(i * 8) *= qs;
                const uint32_t o = uint32_t(slice) * kPart + uint32_t(t) * 512u;
                es::slm_block_store<float, 64>(o, part.template select<64, 1>(0));
                es::slm_block_store<float, 64>(o + 256u, part.template select<64, 1>(64));
            }
            es::barrier();

            // Softmax of this thread's keys.
            es::simd<float, kOwn * 8> x;
            es::simd<float, 8> mx = -std::numeric_limits<float>::infinity();
            const int key0 = slice * kOwn;
#pragma unroll
            for (int j = 0; j < kOwn / 8; ++j) {
                const int kk = key0 + j * 8;
                const int tile_idx = kk >> 4;
                es::simd<float, 64> v;
                if (tile_idx < nt) {
                    const uint32_t o = uint32_t(kk) * 32u;
                    v = (es::slm_block_load<float, 64>(o) + es::slm_block_load<float, 64>(o + kPart)) +
                        (es::slm_block_load<float, 64>(o + 2 * kPart) + es::slm_block_load<float, 64>(o + 3 * kPart));
                    const uint32_t tmask = es::slm_scalar_load<uint32_t>(kMask + uint32_t(tile_idx) * 4u);
                    const int shift = kk & 15;
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const bool ok = (((tmask >> (shift + i)) & 1u) != 0u) && (c * kPool + kk + i < n_att);
                        if (!ok) v.template select<8, 1>(i * 8) = -std::numeric_limits<float>::infinity();
                        mx = es::max(mx, es::simd<float, 8>(v.template select<8, 1>(i * 8)));
                    }
                } else {
                    v = -std::numeric_limits<float>::infinity();
                }
                x.template select<64, 1>(j * 64) = v;
            }
            es::slm_block_store<float, 8>(kMax + uint32_t(slice) * 32u, mx);
            es::barrier();
            es::simd<float, 32> all = es::slm_block_load<float, 32>(kMax);
            es::simd<float, 8> next = top;
#pragma unroll
            for (int i = 0; i < kThreads; ++i) next = es::max(next, es::simd<float, 8>(all.template select<8, 1>(i * 8)));
            const es::simd<float, 8> dtop = top - next;
            const es::simd_mask<8> top_live = dtop > -200.0f;
            const es::simd<float, 8> alpha = es::exp(es::simd<float, 8>(es::max(dtop, -200.0f)));
            const es::simd<float, 8> keep = es::merge(alpha, es::simd<float, 8>(0.0f), top_live);
            top = next;
            sum *= keep;
#pragma unroll
            for (int j = 0; j < kOwn / 8; ++j) {
                es::simd<float, 64> e;
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    e.template select<8, 1>(i * 8) = x.template select<8, 1>(j * 64 + i * 8) - next;
                const es::simd_mask<64> live = e > -200.0f;
                e = es::exp(es::simd<float, 64>(es::max(e, -200.0f)));
                e.merge(0.0f, !live);
                es::simd<float, 64> w;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sum += e.template select<8, 1>(i * 8);
                    w.template select<8, 8>(i) = e.template select<8, 1>(i * 8);
                }
                es::slm_block_store<float, 64>(kW + uint32_t(key0 + j * 8) * 32u, w);
            }
            es::barrier();

#pragma unroll
            for (int d = 0; d < 4; ++d)
#pragma unroll
                for (int h = 0; h < 8; ++h) acc[d].template select<16, 1>(h * 16) *= float(keep[h]);
            for (int t = 0; t < nt; ++t) {
                Tile v;
                open(a.v_sc, tb, c + t * 4, n_sel, n_blk, nv, tail, kvh, slice, v);
                if constexpr (Q8_KV) load_v(kvh, slice, 0, v);
                es::simd<float, 64> w0 = es::slm_block_load<float, 64>(kW + uint32_t(t) * 512u);
                es::simd<float, 64> w1 = es::slm_block_load<float, 64>(kW + uint32_t(t) * 512u + 256u);
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    es::simd<float, 16> sf = kVScale;
                    bool rescale = false;
                    float undo_scale = 1.0f;
                    if constexpr (Q8_KV) {
                        const es::simd<hf, 16> sh = v.s.template select<16, 2>(b);
                        es::simd<float, 16> shf = sh;
                        shf.merge(0.0f, !es::unpack_mask<16>(v.valid));  // Only attended keys set the FP16 scale.
                        const float smax = es::hmax<float>(es::abs(shf));
                        if (smax > 0.0f && smax <= 65504.0f && (smax > kVFastMax || smax < kVFastMin)) {
                            // Keep weight * scale out of FP16 overflow (>= 1024.0h) and deep subnormals (tiny V).
                            rescale = true;
                            sf = shf * (kVPivot / smax);
                            undo_scale = (kVScale / kVPivot) * smax;
                        } else {
                            sf *= shf;
                        }
                    } else {
                        load_v(kvh, slice, b * 32, v);
                    }
                    es::simd<hf, 128> p;
#pragma unroll
                    for (int h = 0; h < 8; ++h) {
                        es::simd<float, 16> w;
                        w.template select<8, 1>(0) = w0.template select<8, 1>(h * 8);
                        w.template select<8, 1>(8) = w1.template select<8, 1>(h * 8);
                        p.template select<16, 1>(h * 16) = w * sf;
                    }
#pragma unroll
                    for (int d = 0; d < 2; ++d) {
                        es::simd<hf, 256> vb;
#pragma unroll
                        for (int i = 0; i < 16; ++i)
                            vb.template select<16, 2>((i >> 1) * 32 + (i & 1)) =
                                v.v.template select<16, 1>(i * kCols + (Q8_KV ? b * 32 : 0) + d * 16);
                        if constexpr (Q8_KV) {
                            if (rescale) {
                                es::simd<float, 128> tmp = 0.0f;
                                tmp = es::xmx::dpas<8, 8, float>(tmp, vb, p);
                                acc[b * 2 + d] += tmp * undo_scale;
                            } else {
                                acc[b * 2 + d] = es::xmx::dpas<8, 8, float>(acc[b * 2 + d], vb, p);
                            }
                        } else {
                            acc[b * 2 + d] = es::xmx::dpas<8, 8, float>(acc[b * 2 + d], vb, p);
                        }
                    }
                }
            }
        }

        es::slm_block_store<float, 8>(kSum + uint32_t(slice) * 32u, sum);
        es::barrier();
        es::simd<float, 32> sums = es::slm_block_load<float, 32>(kSum);
        const es::simd<float, 8> total =
            (sums.template select<8, 1>(0) + sums.template select<8, 1>(8)) +
            (sums.template select<8, 1>(16) + sums.template select<8, 1>(24));
        const es::simd<float, 8> inv =
            es::merge(es::simd<float, 8>((1.0f / kVScale) / total), es::simd<float, 8>(0.0f), total > 0.0f);
#pragma unroll
        for (int h = 0; h < kGQA; ++h) {
            es::simd<float, kDims> o;
#pragma unroll
            for (int d = 0; d < 4; ++d)
                o.template select<16, 1>(d * 16) = acc[d].template select<16, 1>(h * 16) * float(inv[h]);
            es::block_store<float, kDims>(a.out + head0 + size_t(h) * kHD, o, es::properties{es::alignment<4>});
        }
    }
};

// 32-key chunks: ~5.4 KiB SLM (6 KiB reserved) per work-group keeps all 64 threads of an Xe core resident.
template <bool Q8_KV, int TILES = 2>
inline void launch(sycl::queue& q, const Args& a) {
    using K = Kernel<Q8_KV, TILES>;
    const size_t threads = size_t(a.M) * size_t(a.n_kv_heads) * K::kThreads;
    prof_emit(q.parallel_for(sycl::nd_range<1>(threads, K::kThreads), K{a}));
}
#endif

template <bool Q8_KV>
inline bool enabled() {
    static const bool on = Q8_KV ? env_flag("B70_QSA_SPARSE_Q8_FAST", true)
                                 : env_flag("B70_QSA_SPARSE_F16_FAST", true) &&
                                   env_flag("B70_XMX_SPARSE_ATTN", env_flag("B70_XMX_PREFILL", true));
    return on;
}

// False when the shape, the pointers or the queue do not qualify.
template <bool Q8_KV>
inline bool applicable(const sycl::queue& q, const Args& a, int head_dim, int kpool) {
#ifdef B70_XE_LPG
    (void)q; (void)a; (void)head_dim; (void)kpool;
    return false;
#else
    const auto aligned = [](const void* p, uintptr_t n) {
        return p != nullptr && (reinterpret_cast<uintptr_t>(p) & (n - 1)) == 0;
    };
    return q.is_in_order() && head_dim == kHD && kpool == kPool && a.M >= 16 && a.pos0 >= 0 &&
           a.pos0 <= kMaxTokens - a.M && a.n_kv_heads > 0 && a.n_kv_heads <= 8 &&
           a.n_heads == a.n_kv_heads * kGQA && a.n_top_pool > 0 &&
           a.n_top_pool <= std::numeric_limits<int>::max() / kPool - 1 &&
           aligned(a.k, 64) && aligned(a.v, 64) && (!Q8_KV || (aligned(a.k_sc, 4) && aligned(a.v_sc, 4))) &&
           aligned(a.Q, 4) && aligned(a.out, 4) && aligned(a.top_blocks, 4);
#endif
}

// Returns false when the launch does not qualify; the caller then runs the legacy kernel.
template <bool Q8_KV>
inline bool try_launch(sycl::queue& q, const Args& a, int head_dim, int kpool) {
    if (!enabled<Q8_KV>() || !applicable<Q8_KV>(q, a, head_dim, kpool)) return false;
#ifndef B70_XE_LPG
    launch<Q8_KV>(q, a);
#endif
    return true;
}

}  // namespace b70::qwen4_qsa_q8
