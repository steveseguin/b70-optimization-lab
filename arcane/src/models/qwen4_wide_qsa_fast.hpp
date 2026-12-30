#pragma once
// Wave-26J: Qwen4 wide-batch QSA decode attention, ESIMD/XMX split-K (head_dim 256, 8 or 4 query heads per KV head,
// Q8_0 or FP16 KV cache).
//
// Replaces Qwen4WideQsaSplitKernel + Qwen4WideQsaMergeKernel (qwen4_wide_qsa.hpp), which staged K/V through SLM with two
// barriers per 8 keys and ran scalar FP32 dot products. The split / merge contract and the scratch layout are the same:
// one work-group per (row, KV head, split), an unnormalized vector plus (max, denominator) per query head and split.
//
// A work-group is 8 threads x 32 dims. It walks its keys in chunks of 32 with an online softmax and two barriers:
//   1. each thread loads its 32-dim slice of K straight into registers, scores it with DPAS and leaves partial scores
//      in SLM;
//   2. each thread sums the partials of 4 keys and publishes exp(score - own maximum) and that maximum;
//   3. each thread rescales to the common maximum and accumulates its 32 output dims with DPAS.
// Loads for both tiles of a chunk are issued before their first use; loading V before step 1's barrier was slower.
// Rounding: Q8_0 codes and FP16 values enter DPAS exactly. The query and the softmax weights are split into a high and a
// low FP16 part, and block scales are applied in FP32, so the error against an exact reference is that of the FP32 SIMT
// kernels (about 1e-6 of the vector maximum), but the output is not bit-identical to theirs. Never used in Lossless.
//
// The slices are 32 bytes (Q8_0) or 64 bytes (FP16) wide, so two or more threads share each L2 line: L2 has to stay
// cached (L2-uncached loads halve the throughput).
//
// Cache layout, kv_dim = kv_heads * 256: element (t, kvh, d) of a slot at t * kv_dim + kvh * 256 + d, its Q8_0 scale at
// that offset / 32. Slot s starts at s * slot_ctx * kv_dim. B70_QWEN4_WIDE_QSA_ESIMD=0 restores the SIMT kernels.
//
// Wave-42: the flattened rows of a multi-slot verify step run through the same split and merge kernels (try_launch_verify).
// Their slots and positions are not on the device, so they travel in the kernel arguments. A row's surfaces end at its own
// position: it never reads the keys of the later rows of its slot. Work-groups that share one K / V tile between 2 or 4
// rows lost everywhere but at one 12K point (Card 4, 8 x 8 rows): L2 already absorbs the repeated reads.
#include "device.hpp"
#include "platform.hpp"
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <type_traits>
#include <utility>
#if !defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace b70::qwen4_wide::fast {

inline constexpr int kHD = 256;
inline constexpr int kSplitLimit = 16;       // the merge handles its splits in one 16-wide vector
inline constexpr int kMaxTokens = 1 << 24;   // 2D block load surface height limit
inline constexpr float kFloor = -1e38f;      // maximum of an empty split

#ifdef B70_SHARED_HOST_ONLY
using HalfPtr = const uint16_t*;
#else
using HalfPtr = const sycl::half*;
#endif

struct Args {
    const float* query;            // [rows][heads][256]
    const void* k;                 // int8 codes or FP16 values
    HalfPtr k_sc;                  // null for the FP16 cache
    const void* v;
    HalfPtr v_sc;
    const int32_t *slots, *positions;
    int slot_ctx, kv_heads, splits;
    float scale;
    float* vectors;                // [rows * heads][splits][256] scratch
    float* stats;                  // [rows * heads][splits][2] scratch
    float* out;                    // [rows][heads][256]
};

// Slot and position of each row, for launches whose rows are only known to the host.
struct RowTable {
    static constexpr int kMax = 64;
    int32_t slot[kMax] = {}, pos[kMax] = {};
};

inline bool enabled() {
#ifdef B70_XE_LPG
    return false;
#else
    static const bool on = env_flag("B70_QWEN4_WIDE_QSA_ESIMD", true);
    return on;
#endif
}

// False when the shape or the pointers do not fit the 2D block loads; the caller then runs the SIMT kernels.
template <bool Q8_KV>
inline bool applicable(const Args& a, int rows, int heads, bool row_table = false) {
#ifdef B70_XE_LPG
    (void)a; (void)rows; (void)heads; (void)row_table;
    return false;
#else
    const auto aligned = [](const void* p, uintptr_t n) {
        return p != nullptr && (reinterpret_cast<uintptr_t>(p) & (n - 1)) == 0;
    };
    return rows > 0 && a.kv_heads > 0 && a.kv_heads <= 8 && (heads == 8 * a.kv_heads || heads == 4 * a.kv_heads) &&
           a.splits >= 1 && a.splits <= kSplitLimit && a.slot_ctx > 0 && a.slot_ctx <= kMaxTokens &&
           aligned(a.k, 64) && aligned(a.v, 64) && (!Q8_KV || (aligned(a.k_sc, 2) && aligned(a.v_sc, 2))) &&
           aligned(a.query, 4) && aligned(a.out, 4) &&
           (row_table || (aligned(a.slots, 4) && aligned(a.positions, 4))) &&
           (a.splits == 1 || (aligned(a.vectors, 4) && aligned(a.stats, 4)));
#endif
}

#if !defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)
namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;

struct NoRowTable {};

template <bool Q8_KV, int G, bool TABLE = false>   // G = query heads per KV head
struct Qwen4WideQsaSplitEsimdKernel {
    static_assert(G == 4 || G == 8);
    static constexpr int kThreads = 8;
    static constexpr int kDims = kHD / kThreads;       // 32: one Q8_0 scale per key and thread
    static constexpr int kTiles = 2;                   // 16-key tiles per chunk
    static constexpr int kChunk = kTiles * 16;
    static constexpr int kOwn = kChunk / kThreads;     // softmax keys per thread
    static constexpr int kOwners = 16 / kOwn;          // threads that own a tile's keys
    // SLM bytes: partial scores [thread][key][head], weights [thread][head][own key], maxima and sums [thread][head].
    static constexpr uint32_t kTileBytes = 16 * G * 4;
    static constexpr uint32_t kPart = kTiles * kTileBytes;
    static constexpr uint32_t kW = kThreads * kPart;
    static constexpr uint32_t kMax = kW + kPart;
    static constexpr uint32_t kSum = kMax + kThreads * G * 4;
    static constexpr uint32_t kSlm = kSum + kThreads * G * 4;
    static constexpr float kLoScale = 2048.0f;         // query residuals are <= 2^-12 of the slice maximum
    static constexpr float kPScale = 16384.0f;         // FP16 weights are <= this: far from overflow and subnormals
    using hf = sycl::half;
    using Elem = std::conditional_t<Q8_KV, int8_t, hf>;
    using Tile = es::simd<Elem, 16 * kDims>;           // [key][dim]

    Args a;
    std::conditional_t<TABLE, RowTable, NoRowTable> table = {};

    // Constant indices only: a run-time index into a by-value member puts the table in private memory.
    template <size_t... I>
    ESIMD_INLINE void find_row(int b, int& slot, int& pos, std::index_sequence<I...>) const SYCL_ESIMD_FUNCTION {
        ((slot = b == int(I) ? table.slot[I] : slot, pos = b == int(I) ? table.pos[I] : pos), ...);
    }

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    // One thread's slice of a slot's K or V. Keys from `end` on read as zero and never touch memory.
    struct Plane {
        const Elem* base;
        const hf* sc;
        uint32_t pitch, sc_pitch, sc_off;
        int x, end;

        ESIMD_INLINE Tile load(int key) const SYCL_ESIMD_FUNCTION {
            return esx::lsc_load_2d<Elem, kDims, 16, 1, false, false, esx::cache_hint::cached, esx::cache_hint::cached>(
                base, pitch - 1, uint32_t(end) - 1, pitch - 1, x, key);
        }
        ESIMD_INLINE es::simd<float, 16> scales(int key) const SYCL_ESIMD_FUNCTION {
            const es::simd<int32_t, 16> t(key, 1);
            const es::simd<uint32_t, 16> off = es::simd<uint32_t, 16>(t) * sc_pitch + sc_off;
            es::simd<uint16_t, 16> s = es::gather<uint16_t, 16>(reinterpret_cast<const uint16_t*>(sc), off, t < end,
                                                                es::simd<uint16_t, 16>(uint16_t(0)));
            return es::simd<hf, 16>(s.template bit_cast_view<hf>());
        }
    };

    ESIMD_INLINE Plane plane(const void* p, const hf* sc, size_t slot_off, int kvh, int slice, int end) const
        SYCL_ESIMD_FUNCTION {
        const uint32_t kv_dim = uint32_t(a.kv_heads) * kHD;
        return {static_cast<const Elem*>(p) + slot_off, Q8_KV ? sc + slot_off / 32 : nullptr,
                kv_dim * uint32_t(sizeof(Elem)), kv_dim / 32 * uint32_t(sizeof(hf)),
                uint32_t(kvh * (kHD / 32) + slice) * uint32_t(sizeof(hf)), kvh * kHD + slice * kDims, end};
    }

    // tile = query head * splits + split.
    ESIMD_INLINE void put_stats(size_t tile, float m, float l) const SYCL_ESIMD_FUNCTION {
        es::simd<float, 2> s;
        s[0] = m;
        s[1] = l;
        es::block_store<float, 2>(a.stats + tile * 2, s, es::properties{es::alignment<4>});
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<kSlm>();
        const es::properties a4{es::alignment<4>};
        const int slice = int(it.get_local_id(0));
        const int wg = int(it.get_group(0));
        const int group = wg / a.splits, split = wg % a.splits;
        const int b = group / a.kv_heads, kvh = group % a.kv_heads;
        int slot = 0, pos = 0;                         // validated against slot_ctx by the graph
        if constexpr (TABLE) {
            find_row(b, slot, pos, std::make_index_sequence<RowTable::kMax>{});
        } else {
            pos = es::block_load<int32_t, 1>(a.positions + b, a4)[0];
            slot = es::block_load<int32_t, 1>(a.slots + b, a4)[0];
        }
        const int len = pos + 1;
        const int step = ((len + a.splits - 1) / a.splits + 15) & ~15;            // whole tiles
        const int begin = split * step;
        const int end = std::min(len, begin + step);
        const size_t head0 = size_t(group) * G;

        if (begin >= end) {
            // Empty ranges publish (kFloor, 0) and zero vectors even on scratch reuse.
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const size_t tile = (head0 + h) * a.splits + split;
                es::block_store<float, kDims>((a.splits == 1 ? a.out : a.vectors) + tile * kHD + slice * kDims,
                                              es::simd<float, kDims>(0.0f), a4);
                if (h == slice && a.splits > 1) put_stats(tile, kFloor, 0.0f);
            }
            return;
        }

        const size_t slot_off = size_t(slot) * size_t(a.slot_ctx) * size_t(a.kv_heads) * kHD;
        const Plane kp = plane(a.k, a.k_sc, slot_off, kvh, slice, end);
        const Plane vp = plane(a.v, a.v_sc, slot_off, kvh, slice, end);

        // Query as two VNNI tiles [dim pair][lane]: lanes 0..G-1 hold the heads, normalized and rounded to FP16, and the
        // otherwise idle lanes 8.. hold the rounding residuals.
        es::simd<uint32_t, kDims / 2 * 16> qb = 0u;
        es::simd<float, G> qs;
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const es::simd<float, kDims> x =
                es::block_load<float, kDims>(a.query + (head0 + h) * kHD + slice * kDims, a4);
            const float mx = es::hmax<float>(es::abs(x));
            const bool dead = mx <= 1e-30f;            // false for NaN, which has to reach the output
            qs[h] = dead ? 0.0f : mx * a.scale;
            const es::simd<float, kDims> u = x * (dead ? 0.0f : 1.0f / mx);
            es::simd<hf, kDims> hi = u;
            es::simd<hf, kDims> lo = (u - es::simd<float, kDims>(hi)) * kLoScale;
            qb.template select<kDims / 2, 16>(h) = hi.template bit_cast_view<uint32_t>();
            qb.template select<kDims / 2, 16>(h + 8) = lo.template bit_cast_view<uint32_t>();
        }

        es::simd<float, G * 16> acc0 = 0.0f, acc1 = 0.0f;   // [head][dim] for dims 0-15 and 16-31
        es::simd<float, G> top = kFloor, sum = 0.0f;
        float unit = 1.0f / kPScale;                        // value of 1.0 in acc

        for (int c = begin; c < end; c += kChunk) {
            // Issue the chunk's loads before the first use. Tiles past `end` read as zeros and are masked by the softmax.
            Tile k[kTiles], v[kTiles];
            es::simd<float, kChunk> ks = 1.0f, sf = kPScale;   // sf: V scale per key in units of acc
#pragma unroll
            for (int t = 0; t < kTiles; ++t) {
                k[t] = kp.load(c + t * 16);
                if constexpr (Q8_KV) ks.template select<16, 1>(t * 16) = kp.scales(c + t * 16);
            }

            // 1. Partial scores of this thread's dims.
#pragma unroll
            for (int t = 0; t < kTiles; ++t) {
                es::simd<float, 16 * G> part;           // [key][head]
#pragma unroll
                for (int r = 0; r < 16; r += 8) {
                    es::simd<float, 128> s = 0.0f;
#pragma unroll
                    for (int d = 0; d < 2; ++d) {
                        es::simd<hf, 128> x;
#pragma unroll
                        for (int i = 0; i < 8; ++i)
                            x.template select<16, 1>(i * 16) = k[t].template select<16, 1>((r + i) * kDims + d * 16);
                        s = es::xmx::dpas<8, 8, float>(
                            s, es::simd<hf, 256>(qb.template select<128, 1>(d * 128).template bit_cast_view<hf>()), x);
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        es::simd<float, G> p = s.template select<G, 1>(i * 16) +
                                               s.template select<G, 1>(i * 16 + 8) * (1.0f / kLoScale);
                        if constexpr (Q8_KV) p *= float(ks[t * 16 + r + i]);
                        part.template select<G, 1>((r + i) * G) = p * qs;
                    }
                }
                const uint32_t o = uint32_t(slice) * kPart + uint32_t(t) * kTileBytes;
#pragma unroll
                for (int i = 0; i < G / 4; ++i)
                    es::slm_block_store<float, 64>(o + i * 256u, part.template select<64, 1>(i * 64));
            }
            es::barrier();

            // 2. Softmax of this thread's keys, relative to their own maximum.
            const int key0 = slice * kOwn;
            es::simd<float, G> mine = kFloor, mine_sum = 0.0f;
            es::simd<float, kOwn * G> x = 0.0f;
#pragma unroll
            for (int j = 0; j < kThreads; ++j)
                x += es::slm_block_load<float, kOwn * G>(uint32_t(j) * kPart + uint32_t(key0 * G) * 4u);
#pragma unroll
            for (int i = 0; i < kOwn; ++i) {
                if (c + key0 + i >= end) x.template select<G, 1>(i * G) = -std::numeric_limits<float>::infinity();
                mine = es::max(mine, es::simd<float, G>(x.template select<G, 1>(i * G)));
            }
            es::simd<float, kOwn * G> w;                // [head][own key]
#pragma unroll
            for (int i = 0; i < kOwn; ++i) {
                const es::simd<float, G> e = es::exp(es::simd<float, G>(x.template select<G, 1>(i * G) - mine));
                mine_sum += e;
                w.template select<G, kOwn>(i) = e;
            }
            es::slm_block_store<float, kOwn * G>(kW + uint32_t(key0 * G) * 4u, w);
            es::slm_block_store<float, G>(kMax + uint32_t(slice) * G * 4, mine);
            es::barrier();

            // 3. Rescale to the new common maximum and accumulate V.
#pragma unroll
            for (int t = 0; t < kTiles; ++t) {
                v[t] = vp.load(c + t * 16);
                if constexpr (Q8_KV) sf.template select<16, 1>(t * 16) = vp.scales(c + t * 16);
            }
            es::simd<float, kThreads * G> rel = es::slm_block_load<float, kThreads * G>(kMax);
            es::simd<float, G> next = top;
#pragma unroll
            for (int i = 0; i < kThreads; ++i) next = es::max(next, es::simd<float, G>(rel.template select<G, 1>(i * G)));
#pragma unroll
            for (int i = 0; i < kThreads; ++i) rel.template select<G, 1>(i * G) -= next;
            rel = es::exp(rel);
            es::simd<float, G> keep = es::exp(es::simd<float, G>(top - next));
            top = next;
            sum = sum * keep + mine_sum * rel.template select<G, 1>(slice * G);
            if constexpr (Q8_KV) {
                // Normalized by the chunk's largest scale, so weight * scale stays in the normal FP16 range.
                const float smax = es::hmax<float>(es::abs(sf));
                if (!(smax == 0.0f)) {
                    const float u = smax * (1.0f / kPScale);
                    sf *= 1.0f / u;
                    keep *= unit / u;
                    unit = u;
                }
            }
#pragma unroll
            for (int h = 0; h < G; ++h) {
                acc0.template select<16, 1>(h * 16) *= float(keep[h]);
                acc1.template select<16, 1>(h * 16) *= float(keep[h]);
            }
#pragma unroll
            for (int t = 0; t < kTiles; ++t) {
                es::simd<float, 16 * G> wt = es::slm_block_load<float, 16 * G>(kW + uint32_t(t) * kTileBytes);
                es::simd<float, kOwners * G> rt = rel.template select<kOwners * G, 1>(t * kOwners * G);
                es::simd<hf, 16 * G> hi, lo;            // [head][key]
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    es::simd<float, 16> p;
#pragma unroll
                    for (int o = 0; o < kOwners; ++o)
                        p.template select<kOwn, 1>(o * kOwn) =
                            wt.template select<kOwn, 1>((o * G + h) * kOwn) * float(rt[o * G + h]);
                    p *= sf.template select<16, 1>(t * 16);
                    const es::simd<hf, 16> ph = p;
                    hi.template select<16, 1>(h * 16) = ph;
                    lo.template select<16, 1>(h * 16) = es::simd<float, 16>(p - es::simd<float, 16>(ph));
                }
#pragma unroll
                for (int d = 0; d < 2; ++d) {
                    es::simd<hf, 256> vb;               // VNNI [key pair][dim][2]
#pragma unroll
                    for (int i = 0; i < 16; ++i)
                        vb.template select<16, 2>((i >> 1) * 32 + (i & 1)) =
                            v[t].template select<16, 1>(i * kDims + d * 16);
                    auto& acc = d == 0 ? acc0 : acc1;
                    acc = es::xmx::dpas<8, G, float>(acc, vb, hi);
                    acc = es::xmx::dpas<8, G, float>(acc, vb, lo);
                }
            }
        }

        es::slm_block_store<float, G>(kSum + uint32_t(slice) * G * 4, sum);
        es::barrier();
        es::simd<float, G> total = 0.0f;
#pragma unroll
        for (int i = 0; i < kThreads; ++i) total += es::slm_block_load<float, G>(kSum + uint32_t(i) * G * 4);
        // A single split is already the answer: normalize it and skip the merge.
        const bool direct = a.splits == 1;
        es::simd<float, G> f = unit;
        if (direct) f /= total;
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const size_t tile = (head0 + h) * a.splits + split;
            es::simd<float, kDims> o;
            o.template select<16, 1>(0) = acc0.template select<16, 1>(h * 16) * float(f[h]);
            o.template select<16, 1>(16) = acc1.template select<16, 1>(h * 16) * float(f[h]);
            es::block_store<float, kDims>((direct ? a.out : a.vectors) + tile * kHD + slice * kDims, o, a4);
            if (h == slice && !direct) put_stats(tile, top[h], total[h]);
        }
    }
};

// Weighs the splits of one query head: kParts threads per head, a quarter of the dims each.
struct Qwen4WideQsaMergeEsimdKernel {
    static constexpr int kParts = 4;
    static constexpr int kDims = kHD / kParts;

    const float *vectors, *stats;
    float* out;
    int splits;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const es::properties a4{es::alignment<4>};
        const size_t id = it.get_global_id(0);
        const size_t head = id / kParts, off = (id % kParts) * kDims, first = head * splits;
        const es::simd<uint32_t, 16> n(0u, 1u);
        const es::simd_mask<16> on = n < uint32_t(splits);
        const es::simd<float, 16> m =
            es::gather<float, 16>(stats + first * 2, n * 8u, on, es::simd<float, 16>(kFloor));
        const es::simd<float, 16> l =
            es::gather<float, 16>(stats + first * 2 + 1, n * 8u, on, es::simd<float, 16>(0.0f));
        es::simd<float, 16> w = es::exp(es::simd<float, 16>(m - es::hmax<float>(m)));
        w.merge(0.0f, l == 0.0f);                       // empty splits; a NaN denominator stays and reaches the output
        const float total = es::reduce<float>(es::simd<float, 16>(w * l), std::plus<>());
        w *= total == 0.0f ? 0.0f : 1.0f / total;

        es::simd<float, kDims> acc = 0.0f;
        for (int s = 0; s < splits; s += 4) {
            es::simd<float, 4 * kDims> v = 0.0f;        // issue four loads before the first use
#pragma unroll
            for (int j = 0; j < 4; ++j)
                if (s + j < splits)
                    v.template select<kDims, 1>(j * kDims) =
                        es::block_load<float, kDims>(vectors + (first + s + j) * kHD + off, a4);
            es::simd<float, 4> f = w.template select<4, 1>(s);
#pragma unroll
            for (int j = 0; j < 4; ++j) acc += v.template select<kDims, 1>(j * kDims) * float(f[j]);
        }
        es::block_store<float, kDims>(out + head * kHD + off, acc, a4);
    }
};

template <bool Q8_KV, int G, bool TABLE = false>
inline void launch(sycl::queue& q, int rows, const Args& a, const std::conditional_t<TABLE, RowTable, NoRowTable>& table = {}) {
    using Split = Qwen4WideQsaSplitEsimdKernel<Q8_KV, G, TABLE>;
    using Merge = Qwen4WideQsaMergeEsimdKernel;
    const size_t groups = size_t(rows) * size_t(a.kv_heads);
    prof_emit(q.parallel_for(sycl::nd_range<1>(groups * a.splits * Split::kThreads, Split::kThreads), Split{a, table}));
    if (a.splits > 1)
        prof_emit(q.parallel_for(sycl::nd_range<1>(groups * G * Merge::kParts, 1),
                                 Merge{a.vectors, a.stats, a.out, a.splits}));
}
#endif

#ifndef B70_SHARED_HOST_ONLY
// Needs an in-order queue (split, merge and scratch reuse). Returns false when the launch does not qualify.
template <bool Q8_KV>
inline bool try_launch(sycl::queue& q, int rows, int heads, const Args& a) {
    if (!enabled() || !applicable<Q8_KV>(a, rows, heads)) return false;
#ifndef B70_XE_LPG
    if (heads == 8 * a.kv_heads) launch<Q8_KV, 8>(q, rows, a);
    else                         launch<Q8_KV, 4>(q, rows, a);
#else
    (void)q;
#endif
    return true;
}
#endif

inline bool verify_enabled() {
    static const bool on = enabled() && env_flag("B70_QWEN4_WIDE_QSA_SLOT_ESIMD", true);
    return on;
}

// Splits for a verify step: fill the card's 256 work-groups of 8 threads, but never start a second wave. Rounding up instead, as
// plain wide decode does, cost 25-35% at 24, 40 and 52 rows.
constexpr int verify_splits(int rows, int kv_heads, int max_len) {
    return std::max(2, std::min({kSplitLimit, max_len / 64, 256 / std::max(1, rows * kv_heads)}));
}

constexpr size_t scratch_floats(int rows, int heads, int splits) {
    return size_t(rows) * size_t(heads) * size_t(splits) * (kHD + 2);
}

// Validate every row's slot [0, max_slots) and position [0, slot_ctx) before copying into the kernel argument table.
inline bool fill_verify_row_table(int rows, int slot_ctx, int max_slots, const int32_t* slots,
                                  const int32_t* positions, RowTable& table) noexcept {
    if (rows < 1 || rows > RowTable::kMax || slot_ctx < 1 || slot_ctx > kMaxTokens || max_slots < 1 ||
        !slots || !positions) return false;
    for (int i = 0; i < rows; ++i) {
        if (slots[i] < 0 || slots[i] >= max_slots || positions[i] < 0 || positions[i] >= slot_ctx) return false;
        table.slot[i] = slots[i];
        table.pos[i] = positions[i];
    }
    return true;
}

// Host-callable contract validator shared by try_launch_verify and -DB70_SHARED_HOST_ONLY tests.
template <bool Q8_KV>
inline bool validate_verify_launch(bool in_order, int rows, int heads, Args& a, const int32_t* slots,
                                   const int32_t* positions, float* scratch, size_t scratch_cap,
                                   int max_slots, RowTable& table) {
    if (!verify_enabled() || !in_order || rows < 1 || rows > RowTable::kMax || heads < 1 || a.splits < 1 ||
        a.splits > kSplitLimit || max_slots < 1 || !slots || !positions || !scratch ||
        scratch_floats(rows, heads, a.splits) > scratch_cap) return false;
    a.slots = a.positions = nullptr;
    a.vectors = scratch;
    a.stats = scratch + size_t(rows) * size_t(heads) * size_t(a.splits) * kHD;
    if (!applicable<Q8_KV>(a, rows, heads, true)) return false;
    return fill_verify_row_table(rows, a.slot_ctx, max_slots, slots, positions, table);
}

#ifndef B70_SHARED_HOST_ONLY
// All rows of a verify step in one split and one merge launch. slots, positions: host arrays [rows]. a.slots, a.positions,
// a.vectors and a.stats are ignored; scratch holds scratch_floats(rows, heads, a.splits); slots[i] must be in [0, max_slots).
// Not bit-identical to the per-slot kernels, so never in Lossless. Returns false, with nothing launched, when the step does not qualify.
template <bool Q8_KV>
inline bool try_launch_verify(sycl::queue& q, int rows, int heads, Args a, const int32_t* slots, const int32_t* positions,
                              float* scratch, size_t scratch_cap, int max_slots) {
    if (!verify_enabled() || !q.is_in_order() || rows < 1 || rows > RowTable::kMax || heads < 1 || a.splits < 1 ||
        a.splits > kSplitLimit || max_slots < 1 || !slots || !positions || !scratch ||
        scratch_floats(rows, heads, a.splits) > scratch_cap) return false;
    a.slots = a.positions = nullptr;
    a.vectors = scratch;
    a.stats = scratch + size_t(rows) * size_t(heads) * size_t(a.splits) * kHD;
    if (!applicable<Q8_KV>(a, rows, heads, true)) return false;
    RowTable table;
    if (!fill_verify_row_table(rows, a.slot_ctx, max_slots, slots, positions, table)) return false;
#ifndef B70_XE_LPG
    if (heads == 8 * a.kv_heads) launch<Q8_KV, 8, true>(q, rows, a, table);
    else                         launch<Q8_KV, 4, true>(q, rows, a, table);
#endif
    return true;
}
#endif

}  // namespace b70::qwen4_wide::fast
