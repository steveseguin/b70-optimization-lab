#pragma once
// Muse Glimmer 1.5, waves 1G and 1H: DFlash-2 launches that do the work of two or more, and its attention on the XMX units.
//
//   RowNormKernel<PlainRows, ToRecords>   launch_rmsnorm + QuantKernel                         encoder norm of a commit
//   RowNormKernel<MixedRows, ToFloat>     Conv<true> + launch_rmsnorm of the next sublayer     every mode
//   Df2ConvQuantKernel                    Conv<false> + QuantKernel                            Balanced and Speed
//   Df2QkNormRopeKernel                   2 x (launch_head_rmsnorm + launch_rope)              every mode
//   EsimdDf2Attn, EsimdDf2Merge           df2_attn::launch (wave 1H, other bits)                Balanced and Speed
//   Df2CommitKvPrep5Kernel                5 x (launch_head_rmsnorm + launch_rope + launch_kv_write_f16)   every mode
//
// All but EsimdDf2Attn keep the bits of what they replace. The ESIMD compiler fuses a product into a following sum even under -ffp-contract=off; the SIMT kernels do not. unfused()
// keeps the two apart (see PostNormKernel). test_muse_1x_w1g_gpu.cpp compares every kernel with the launches it replaces.
//
// Included by muse_glimmer_dflash.hpp and by that test only.
#include "muse_df2_validate.hpp"
#include "muse_glimmer_gqa16_decode.hpp"
#include "muse_glimmer_norm_fast.hpp"
#include "xe2_df2_attn.hpp"
#include "xe2_ops.hpp"

#include <algorithm>

namespace b70::muse::df2 {

// Rows of `n * kv_dim` floats that the K and V of all five blocks take in q, gate and attn: 4, 4 and 2. Then one launch can
// write the whole history. `floats`: the size of the smallest of the three. A split drafter keeps to the draft widths.
inline constexpr bool commit_slots_ok(int tp, int n, size_t floats) noexcept {
    return n >= 1 && (tp == 1 || n <= max_rows) && size_t(4) * size_t(n) * kv_dim <= floats;
}
// K of block `layer`; its V is n * kv_dim floats further on.
template <class T>
inline T* commit_slot(T* q, T* gate, T* attn, int layer, int n) {
    return (layer < 2 ? q : layer < 4 ? gate : attn) + size_t(layer & 1) * 2 * size_t(n) * kv_dim;
}

#ifndef B70_SHARED_HOST_ONLY
// Both sides use the coefficients computed on input to the sublayer.
// History is local to this block. The first row has no predecessor.
template<bool Residual>
struct Conv {
    const float *src, *base, *dyn;
    float* dst;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const int idx = int(it.get_global_id(0));
        const int row = idx / embd, c = idx % embd;
        constexpr int side = Residual ? conv_taps : 0;
        const int b = side * embd + c, d = row * dynamic + side * groups + c / group_size;
        float value = (base[b] + dyn[d]) * src[idx];
        if (row) value += (base[b + embd] + dyn[d + groups]) * src[idx - embd];
        if constexpr (Residual) value += dst[idx];
        dst[idx] = value;
    }
};
#endif

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
namespace es = sycl::ext::intel::esimd;
using i8fast::Mode;
using i8fast::Span;

// ---------------------------------------------------------------------------------------------------------------------
// Rows of 6656 columns in blocks of 256
// ---------------------------------------------------------------------------------------------------------------------
static_assert(embd == normfast::kE && conv_taps == 2 && group_size == 16 && groups % 16 == 0 && dynamic % 16 == 0);

ESIMD_INLINE es::simd<float, 256> load256(const float* p) SYCL_ESIMD_FUNCTION {
    constexpr auto al = es::properties{es::alignment<64>};
    es::simd<float, 256> v;
    v.template select<128, 1>(0) = es::block_load<float, 128>(p, al);
    v.template select<128, 1>(128) = es::block_load<float, 128>(p + 128, al);
    return v;
}
// zero: 0, but the compiler must not know it.
ESIMD_INLINE void unfused(es::simd<float, 256>& v, uint32_t zero) SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, 256> bits = v.template bit_cast_view<uint32_t>();
    bits ^= zero;
    v = bits.template bit_cast_view<float>();
}
// Block b of Conv's row m without the residual.
template <bool Residual>
ESIMD_INLINE es::simd<float, 256> mixed_block(const float* src, const float* base, const float* dyn, int m, int b, uint32_t zero) SYCL_ESIMD_FUNCTION {
    constexpr int side = Residual ? conv_taps : 0;
    const float* const s = src + size_t(m) * embd + size_t(b) * 256;
    const float* const ws = base + size_t(side) * embd + size_t(b) * 256;
    const float* const ds = dyn + size_t(m) * dynamic + size_t(side) * groups + size_t(b) * 16;
    const auto tap = [&](int j) SYCL_ESIMD_FUNCTION {
        es::simd<float, 256> w = load256(ws + size_t(j) * embd);
        const es::simd<float, 16> d = es::block_load<float, 16>(ds + size_t(j) * groups, es::properties{es::alignment<64>});
        #pragma unroll
        for (int g = 0; g < 16; ++g) w.template select<16, 1>(g * 16) += float(d[g]);
        w *= load256(s - size_t(j) * embd);
        unfused(w, zero);
        return w;
    };
    es::simd<float, 256> v = tap(0);
    if (m) v += tap(1);
    return v;
}

struct PlainRows {
    const float* x;
    ESIMD_INLINE es::simd<float, 256> operator()(int m, int b, int) const SYCL_ESIMD_FUNCTION {
        return load256(x + size_t(m) * embd + size_t(b) * 256);
    }
};
// Conv<true>, which also updates x.
struct MixedRows {
    const float *src, *base, *dyn;
    float* x;
    ESIMD_INLINE es::simd<float, 256> operator()(int m, int b, int rows) const SYCL_ESIMD_FUNCTION {
        es::simd<float, 256> v = mixed_block<true>(src, base, dyn, m, b, uint32_t(rows) >> 31);
        v += load256(x + size_t(m) * embd + size_t(b) * 256);
        normfast::ToFloat{x}(v, m, b, rows);
        return v;
    }
};

// One work-group per row in the layout of normfast. SkipRow0: the first row gets no norm and row m goes to m - 1 of the sink.
template <class Rows, class Sink, bool SkipRow0>
struct RowNormKernel : i8fast::Props {
    Rows rows;
    const float* weight;
    Sink sink;
    int M;
    float rms_eps;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<normfast::kSlm>();
        const int m = int(it.get_group(0)), t = int(it.get_local_id(0));
        const bool own = t < normfast::kBlocks;
        es::simd<float, 256> v = 0.0f;
        if (own) v = rows(m, t, M);
        if constexpr (SkipRow0)
            if (!m) return;   // the whole work-group
        const float inv = normfast::inv_rms(normfast::row_sum(v, t), rms_eps);
        if (!own) return;
        v *= inv;
        v *= load256(weight + size_t(t) * 256);
        unfused(v, uint32_t(M) >> 31);
        sink(v, m - int(SkipRow0), t, M - int(SkipRow0));
    }
};

template <Mode MO>
struct Df2ConvQuantKernel : i8fast::Props {
    const float *src, *base, *dyn;
    uint8_t* out;
    int M, mtiles;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int b = int(it.get_global_id(0)), m = int(it.get_global_id(1));
        es::simd<float, 256> v = mixed_block<false>(src, base, dyn, m, b, uint32_t(M) >> 31);
        i8fast::RowRecords<MO>{out, mtiles}(v, m, b, M);
    }
};

// Launchers for an in-order queue. False: nothing was submitted, take the separate launches.
template <class Rows, class Sink, bool SkipRow0>
inline void submit_row_norm(sycl::queue& q, const Rows& rows, const float* weight, const Sink& sink, int M) {
    ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(M) * normfast::kLocal, normfast::kLocal),
                                    RowNormKernel<Rows, Sink, SkipRow0>{{}, rows, weight, sink, M, eps}));
}

// The records of rmsnorm(x) * weight; the norm itself is nowhere. Refuses rows that leave a tile empty, see full_tiles().
inline bool rmsnorm_quant_ok(const float* x, const float* weight, const void* scratch, size_t cap, int M, int E, Mode mode) noexcept {
    if (E != embd || !i8fast::quant_ok(x, scratch, cap, M, E, mode, false) || !i8fast::full_tiles(M)) return false;
    return i8fast::spans_ok({Span{scratch, i8fast::scratch_bytes(M, E, mode)}, Span{weight, size_t(embd) * 4}}, 1);
}
[[nodiscard]] inline bool try_rmsnorm_quant(sycl::queue& q, const float* x, const float* weight, void* scratch, size_t cap,
                                            int M, int E, Mode mode) {
    if (!q.is_in_order() || !rmsnorm_quant_ok(x, weight, scratch, cap, M, E, mode)) return false;
    auto* const out = static_cast<uint8_t*>(scratch);
    const int mtiles = i8fast::pad_rows(M) / 8;
    if (mode == Mode::p32) submit_row_norm<PlainRows, normfast::ToRecords<Mode::p32>, false>(q, {x}, weight, {out, mtiles}, M);
    else submit_row_norm<PlainRows, normfast::ToRecords<Mode::p256>, false>(q, {x}, weight, {out, mtiles}, M);
    return true;
}

// x += Conv<true>(src), then the RMSNorm of x to out. skip_row0: of rows 1 .. rows - 1, to rows 0 .. of out.
// A work-group reads row m - 1 of src, which another one owns, so out may not be src.
struct ConvNorm {
    const float *src, *base, *dyn;
    float* x;
    const float* weight;
    float* out;
    int rows;
    bool skip_row0;
};
inline bool conv_spans_ok(const float* src, const float* base, const float* dyn, int rows, Span out, Span out2) noexcept {
    if (rows < 2 || rows > max_rows) return false;
    const Span in[] = {{src, i8fast::row_floats(rows, embd)}, {base, size_t(2 * conv_taps) * embd * 4}, {dyn, i8fast::row_floats(rows, dynamic)}};
    return i8fast::spans_ok({out, out2, in[0], in[1], in[2]}, 2);
}
inline bool conv_norm_ok(const ConvNorm& a) noexcept {
    if (a.rows < 2 || a.rows > max_rows) return false;
    const Span x{a.x, i8fast::row_floats(a.rows, embd)}, out{a.out, i8fast::row_floats(a.rows - int(a.skip_row0), embd)};
    return conv_spans_ok(a.src, a.base, a.dyn, a.rows, x, out) && i8fast::spans_ok({x, out, Span{a.weight, size_t(embd) * 4}}, 2);
}
[[nodiscard]] inline bool try_conv_norm(sycl::queue& q, const ConvNorm& a) {
    if (!q.is_in_order() || !conv_norm_ok(a)) return false;
    const MixedRows rows{a.src, a.base, a.dyn, a.x};
    if (a.skip_row0) submit_row_norm<MixedRows, normfast::ToFloat, true>(q, rows, a.weight, {a.out}, a.rows);
    else submit_row_norm<MixedRows, normfast::ToFloat, false>(q, rows, a.weight, {a.out}, a.rows);
    return true;
}

// The records of Conv<false>(src); its FP32 values are nowhere.
inline bool conv_quant_ok(const float* src, const float* base, const float* dyn, const void* scratch, size_t cap, int rows, Mode mode) noexcept {
    if (rows < 2 || rows > max_rows || !i8fast::full_tiles(rows) || cap < i8fast::scratch_bytes(rows, embd, mode)) return false;
    const size_t n = i8fast::scratch_bytes(rows, embd, mode);
    return i8fast::spans_ok({Span{scratch, n}, Span{src, i8fast::row_floats(rows, embd)}, Span{base, size_t(2 * conv_taps) * embd * 4},
                             Span{dyn, i8fast::row_floats(rows, dynamic)}}, 1);
}
template <Mode MO>
inline void submit_conv_quant(sycl::queue& q, const float* src, const float* base, const float* dyn, void* scratch, int rows) {
    ::b70::prof_emit(q.parallel_for(sycl::nd_range<2>({size_t(embd / 256), size_t(rows)}, {1, 1}),
        Df2ConvQuantKernel<MO>{{}, src, base, dyn, static_cast<uint8_t*>(scratch), rows, i8fast::pad_rows(rows) / 8}));
}
[[nodiscard]] inline bool try_conv_quant(sycl::queue& q, const float* src, const float* base, const float* dyn, void* scratch,
                                         size_t cap, int rows, Mode mode) {
    if (!q.is_in_order() || !conv_quant_ok(src, base, dyn, scratch, cap, rows, mode)) return false;
    if (mode == Mode::p32) submit_conv_quant<Mode::p32>(q, src, base, dyn, scratch, rows);
    else submit_conv_quant<Mode::p256>(q, src, base, dyn, scratch, rows);
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// Heads of 128 values: one sub-group of 16 per head. Column i and its split-half RoPE partner i + 64 are in one lane.
// ---------------------------------------------------------------------------------------------------------------------
static_assert(head_dim == 128);
inline constexpr int kHeadSg = 16, kHeadWg = 128, kLaneVals = head_dim / kHeadSg;

struct HeadProps {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<kHeadSg>};
    }
};
// launch_head_rmsnorm and launch_rope(neox) of src, in the registers v.
inline void norm_rope_head(const sycl::sub_group& sg, const float* src, const float* weight, float (&v)[kLaneVals], int lane,
                           int pos, float rope_theta, float rms_eps) {
    constexpr int half = head_dim / 2;
    float sum = 0.0f;
#pragma unroll
    for (int j = 0; j < kLaneVals; ++j) {
        v[j] = src[lane + kHeadSg * j];
        sum += v[j] * v[j];
    }
    sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
    const float inv = sycl::rsqrt(sum / static_cast<float>(head_dim) + rms_eps);
#pragma unroll
    for (int j = 0; j < kLaneVals; ++j) v[j] = v[j] * inv * weight[lane + kHeadSg * j];
#pragma unroll
    for (int j = 0; j < kLaneVals / 2; ++j) {
        const int i = lane + kHeadSg * j;
        const float freq = sycl::pow(rope_theta, -2.0f * static_cast<float>(i) / static_cast<float>(2 * half));
        const float angle = static_cast<float>(pos) * freq;
        const float c = sycl::cos(angle), s = sycl::sin(angle);
        const float x0 = v[j], x1 = v[j + kLaneVals / 2];
        v[j] = x0 * c - x1 * s;
        v[j + kLaneVals / 2] = x0 * s + x1 * c;
    }
}

// Heads 0 .. q_heads - 1 of a row are Q's, the kv_heads behind them K's. Both are updated in place.
struct Df2QkNormRopeKernel : HeadProps {
    float *q, *k;
    const float *q_norm, *k_norm;
    int n, q_heads, pos;
    float rope_theta, rms_eps;
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int id = int(it.get_group(0)) * (kHeadWg / kHeadSg) + int(sg.get_group_linear_id());
        const int lane = int(sg.get_local_linear_id()), per_row = q_heads + kv_heads;
        if (id >= n * per_row) return;
        const int m = id / per_row, h = id % per_row;
        const bool is_k = h >= q_heads;
        float* const p = is_k ? k + (size_t(m) * kv_heads + (h - q_heads)) * head_dim : q + (size_t(m) * q_heads + h) * head_dim;
        float v[kLaneVals];
        norm_rope_head(sg, p, is_k ? k_norm : q_norm, v, lane, pos + m, rope_theta, rms_eps);
#pragma unroll
        for (int j = 0; j < kLaneVals; ++j) p[lane + kHeadSg * j] = v[j];
    }
};

// In device memory: a table of structs in the kernel arguments, indexed at run time, would be copied to private memory.
struct Df2KvLayerDesc {
    const float* k_norm;
    sycl::half *keys, *values;
};
// K and V of all blocks from the slots of commit_slot() to their rings, starting at row `slot` of the ring. The FP32 K stays
// as projected.
struct Df2CommitKvPrep5Kernel : HeadProps {
    const float *q, *gate, *attn;
    const Df2KvLayerDesc* table;
    int n, pos, slot;
    float rope_theta, rms_eps;
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int id = int(it.get_group(0)) * (kHeadWg / kHeadSg) + int(sg.get_group_linear_id());
        const int lane = int(sg.get_local_linear_id()), per_layer = n * kv_heads;
        if (id >= layers * per_layer) return;
        const int layer = id / per_layer, at = id % per_layer, m = at / kv_heads, h = at % kv_heads;
        const float* const K = commit_slot(q, gate, attn, layer, n) + size_t(at) * head_dim;
        const float* const V = K + size_t(n) * kv_dim;
        const Df2KvLayerDesc d = table[layer];
        const size_t dst = size_t((slot + m) & (ring - 1)) * kv_dim + size_t(h) * head_dim + lane;
        float v[kLaneVals];
        norm_rope_head(sg, K, d.k_norm, v, lane, pos + m, rope_theta, rms_eps);
#pragma unroll
        for (int j = 0; j < kLaneVals; ++j) {
            d.keys[dst + kHeadSg * j] = static_cast<sycl::half>(v[j]);
            d.values[dst + kHeadSg * j] = static_cast<sycl::half>(V[lane + kHeadSg * j]);
        }
    }
};

inline sycl::nd_range<1> head_grid(size_t count) {
    return {(count * kHeadSg + kHeadWg - 1) / kHeadWg * kHeadWg, kHeadWg};
}
inline bool qk_norm_rope_ok(const float* q, const float* k, const float* q_norm, const float* k_norm, int n, int q_heads, int pos) noexcept {
    if (n < 1 || n > i8fast::kMaxRows || q_heads < 1 || q_heads > heads || pos < 0 || pos > INT32_MAX - n) return false;
    const size_t w = size_t(head_dim) * 4;
    return i8fast::spans_ok({Span{q, i8fast::row_floats(n, q_heads * head_dim)}, Span{k, i8fast::row_floats(n, kv_dim)},
                             Span{q_norm, w}, Span{k_norm, w}}, 2);
}
[[nodiscard]] inline bool try_qk_norm_rope(sycl::queue& queue, float* q, float* k, const float* q_norm, const float* k_norm, int n,
                                           int q_heads, int pos) {
    if (!queue.is_in_order() || !qk_norm_rope_ok(q, k, q_norm, k_norm, n, q_heads, pos)) return false;
    ::b70::prof_emit(queue.parallel_for(head_grid(size_t(n) * size_t(q_heads + kv_heads)),
        Df2QkNormRopeKernel{{}, q, k, q_norm, k_norm, n, q_heads, pos, theta, eps}));
    return true;
}
// The caller answers for the rings in the table; the slots must fit, see commit_slots_ok().
inline bool commit_kv_ok(const float* q, const float* gate, const float* attn, const Df2KvLayerDesc* table, int n, int pos) noexcept {
    if (n < 1 || n > ring || pos < 0 || pos > INT32_MAX - n) return false;
    const size_t two = i8fast::row_floats(n, 2 * kv_dim);
    return i8fast::spans_ok({Span{q, 2 * two}, Span{gate, 2 * two}, Span{attn, two}, Span{table, sizeof(Df2KvLayerDesc) * layers}}, 3);
}
[[nodiscard]] inline bool try_commit_kv(sycl::queue& queue, const float* q, const float* gate, const float* attn,
                                        const Df2KvLayerDesc* table, int n, int pos) {
    if (!queue.is_in_order() || !commit_kv_ok(q, gate, attn, table, n, pos)) return false;
    ::b70::prof_emit(queue.parallel_for(head_grid(size_t(layers) * n * kv_heads),
        Df2CommitKvPrep5Kernel{{}, q, gate, attn, table, n, pos, pos & (ring - 1), theta, eps}));
    return true;
}

// ---------------------------------------------------------------------------------------------------------------------
// Wave 1H: df2_attn::launch<4, false> on the XMX units, for Balanced and Speed on one card.
//
// 32 query heads of 128 on eight K/V heads, up to 16 slots. As in EsimdGqa16SplitK a thread owns up to eight slots of one query
// head and a run of 16-key tiles. The threads of one K/V head and one run, up to eight, share a work-group and so one L1:
//   prefix  [lo, pos)    FP16 K/V of the ring, in tiles that start at a multiple of 16. The ring is a multiple of 16 rows long, so
//                        a tile never wraps. Slot s sees the keys from max(lo, pos + s - window + 1) on. What else the ring holds in the
//                        first and the last tile gets no weight, also if it is Inf or NaN.
//   tail    n rows       K/V of this block in FP32, rounded to FP16 here, all visible to every slot. It is the last split: a path of its own, because its
//                        FP32 data do not fit the registers next to the sums of a run.
// The partitions go to the scratch of df2_attn: [slot][head][split] in pO, pM and pL.
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr int kAttnRows = 8, kAttnKeys = 16, kAttnRatio = heads / kv_heads;
static_assert(heads == kXmxHeads && kAttnRatio == 4 && ring % kAttnKeys == 0 && chunks <= detail::kGqaSplitkMaxSplits);

struct Df2AttnArgs {
    const float *Q, *kb, *vb;    // [n][32][128], [n][8][128]
    const sycl::half *K, *V;     // [ring][8][128]
    float *out, *top, *sum;      // splits > 1: the partitions. 1: the output, null and null
    int n, pos, lo, splits;
    int first, prefix;           // first key of tile 0, and tiles of the prefix
    float scale;
    uint64_t slots;              // four bits per slot: how many keys from lo on have left its window
};

// FP16 of finite values stays finite; NaN and Inf stay what they are.
template <int N>
ESIMD_INLINE es::simd<sycl::half, N> half_of(es::simd<float, N> v) SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, N> bits = v.template bit_cast_view<uint32_t>();
    const es::simd<uint32_t, N> mag = bits & 0x7fffffffu;
    bits.merge(es::simd<uint32_t, N>((bits & 0x80000000u) | 0x477fe000u), (mag > 0x477fe000u) & (mag < 0x7f800000u));   // 65504
    v = bits.template bit_cast_view<float>();
    return es::convert<sycl::half>(v);
}

template <int IN_FLIGHT = 2, int AHEAD = 1>
struct EsimdDf2Attn {
    static constexpr int BQ = kAttnRows, BK = kAttnKeys, HD = head_dim, DT = HD / 16;
    static_assert(DT % IN_FLIGHT == 0);
    Df2AttnArgs a;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    // The block's own rows, which every slot sees: FP32 to FP16. Rows from n on lie outside the surface and are zero.
    ESIMD_INLINE void tail(int kvh, int qh, int sp, int m0) const SYCL_ESIMD_FUNCTION {
        namespace esx = sycl::ext::intel::experimental::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        using hf = sycl::half;
        constexpr unsigned pitch = unsigned(kv_dim * sizeof(float)) - 1u, q_pitch = unsigned(q_dim * sizeof(float)) - 1u;
        const unsigned rows = unsigned(a.n) - 1u;
        // Q and K as a rounded value and its rounded rest: K is not in the ring yet, so nothing else has rounded it, and with few
        // keys an error of the score shows.
        es::simd<float, BQ * 16> s = 0.0f;
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            es::simd<float, BQ * 16> qf = esx::lsc_load_2d<float, 16, BQ>(a.Q + size_t(qh) * HD, q_pitch, rows, q_pitch, dt * 16, m0);
            const uint32_t qbig = es::hmax<uint32_t>(es::simd<uint32_t, BQ * 16>(qf.template bit_cast_view<uint32_t>() & 0x7fffffffu));
            es::simd<float, 128> kf0 = esx::lsc_load_2d<float, 16, 8>(a.kb + size_t(kvh) * HD, pitch, rows, pitch, dt * 16, 0);
            es::simd<float, 128> kf1 = esx::lsc_load_2d<float, 16, 8>(a.kb + size_t(kvh) * HD, pitch, rows, pitch, dt * 16, 8);
            const uint32_t kbig0 = es::hmax<uint32_t>(es::simd<uint32_t, 128>(kf0.template bit_cast_view<uint32_t>() & 0x7fffffffu));
            const uint32_t kbig1 = es::hmax<uint32_t>(es::simd<uint32_t, 128>(kf1.template bit_cast_view<uint32_t>() & 0x7fffffffu));
            const bool bad_qk = (qbig > 0x477fe000u) || (kbig0 > 0x477fe000u) || (kbig1 > 0x477fe000u);
            if (!bad_qk) [[likely]] {
                const es::simd<hf, BQ * 16> q0 = half_of<BQ * 16>(qf);
                qf -= es::convert<float>(q0);
                const es::simd<hf, BQ * 16> q1 = half_of<BQ * 16>(qf);
                es::simd<uint32_t, 128> w0, w1;   // [pair of columns][key]
                #pragma unroll
                for (int k = 0; k < BK; k += 8) {
                    es::simd<float, 128> kf = k ? kf1 : kf0;
                    es::simd<hf, 128> h0 = half_of<128>(kf);
                    kf -= es::convert<float>(h0);
                    es::simd<hf, 128> h1 = half_of<128>(kf);
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        w0.template select<8, 1>(c * 16 + k) = h0.template bit_cast_view<uint32_t>().template select<8, 8>(c);
                        w1.template select<8, 1>(c * 16 + k) = h1.template bit_cast_view<uint32_t>().template select<8, 8>(c);
                    }
                }
                const es::simd<hf, 256> b0 = w0.template bit_cast_view<hf>(), b1 = w1.template bit_cast_view<hf>();
                s = xmx::dpas<8, BQ, float>(s, b0, q0);
                s = xmx::dpas<8, BQ, float>(s, b0, q1);
                s = xmx::dpas<8, BQ, float>(s, b1, q0);
            } else {
                const es::simd<uint32_t, 16> lane(0u, 1u);
                for (int k = 0; k < a.n; ++k) {
                    const es::simd<float, 16> krow = es::block_load<float, 16>(
                        a.kb + size_t(k) * kv_dim + size_t(kvh) * HD + size_t(dt) * 16);
                    const es::simd_mask<16> kmask = lane == uint32_t(k);
                    #pragma unroll
                    for (int r = 0; r < BQ; ++r) {
                        if (m0 + r < a.n) {
                            const es::simd<float, 16> qrow = es::block_load<float, 16>(
                                a.Q + size_t(m0 + r) * q_dim + size_t(qh) * HD + size_t(dt) * 16);
                            const float dot = es::reduce<float>(es::simd<float, 16>(qrow * krow), std::plus<>{});
                            es::simd<float, 16> sr = s.template select<16, 1>(r * 16);
                            sr.merge(sr + dot, kmask);
                            s.template select<16, 1>(r * 16) = sr;
                        }
                    }
                }
            }
        }
        s *= a.scale * kLog2e;
        const es::simd_mask<16> on = es::simd<uint32_t, 16>(0u, 1u) < uint32_t(a.n);
        es::simd<float, BQ> top, sum;
        #pragma unroll
        for (int r = 0; r < BQ; ++r) {
            es::simd<float, 16> v = s.template select<16, 1>(r * 16);
            v.merge(-1.0e38f, !on);
            const float t = es::hmax<float>(v);
            v = es::exp2(es::simd<float, 16>(v - t));
            v.merge(0.0f, !on);
            top[r] = t;
            sum[r] = es::reduce<float>(v, std::plus<>{});
            s.template select<16, 1>(r * 16) = v;
        }
        const es::simd<hf, BQ * 16> p = es::convert<hf>(s);
        #pragma unroll 1
        for (int dt = 0; dt < DT; ++dt) {
            es::simd<float, 256> v = esx::lsc_load_2d<float, 16, 16>(a.vb + size_t(kvh) * HD, pitch, rows, pitch, dt * 16, 0);
            // Finite values beyond FP16 or any Inf/NaN fall back to exact FP32 (avoids tile-wide flush or disabled scaling).
            const uint32_t big = es::hmax<uint32_t>(es::simd<uint32_t, 256>(v.template bit_cast_view<uint32_t>() & 0x7fffffffu));
            const bool over = big > 0x477fe000u;
            if (!over) [[likely]] {
                es::simd<hf, 256> h = es::convert<hf>(v);
                es::simd<hf, 256> b;   // [pair of keys][column][2]
                #pragma unroll
                for (int k = 0; k < 16; ++k) b.template select<16, 2>((k / 2) * 32 + (k & 1)) = h.template select<16, 1>(k * 16);
                es::simd<float, BQ * 16> o = 0.0f;
                o = xmx::dpas<8, BQ, float>(o, b, p);
                store(qh, sp, m0, dt, o, sum);
            } else {
                es::simd<float, BQ * 16> o = 0.0f;
                es::simd<float, BQ * 16> ps = s;
                for (int k = 0; k < a.n; ++k) {
                    const es::simd<float, 16> vf = es::block_load<float, 16>(
                        a.vb + size_t(k) * kv_dim + size_t(kvh) * HD + size_t(dt) * 16);
                    #pragma unroll
                    for (int r = 0; r < BQ; ++r) {
                        const float pv = float(ps[r * 16]);
                        if (pv != 0.0f) o.template select<16, 1>(r * 16) += pv * vf;
                    }
                    #pragma unroll
                    for (int r = 0; r < BQ; ++r)
                        ps.template select<15, 1>(r * 16) = ps.template select<15, 1>(r * 16 + 1);
                }
                store(qh, sp, m0, dt, o, sum);
            }
        }
        if (a.splits > 1) store_mass(qh, sp, m0, top, sum);
    }
    ESIMD_INLINE void store(int qh, int sp, int m0, int dt, es::simd<float, BQ * 16> v, es::simd<float, BQ> sum) const SYCL_ESIMD_FUNCTION {
        namespace esx = sycl::ext::intel::experimental::esimd;
        if (a.splits == 1) {
            #pragma unroll
            for (int r = 0; r < BQ; ++r) {
                const float m = sum[r];
                v.template select<16, 1>(r * 16) *= (m != m) ? m : (m > 0.0f ? 1.0f / m : 0.0f);
            }
        }
        const unsigned pitch = unsigned(q_dim * sizeof(float)) * unsigned(a.splits) - 1u;
        esx::lsc_store_2d<float, 16, BQ>(a.out + size_t(qh * a.splits + sp) * HD, pitch, unsigned(a.n) - 1u, pitch, dt * 16, m0, v);
    }
    ESIMD_INLINE void store_mass(int qh, int sp, int m0, es::simd<float, BQ> top, es::simd<float, BQ> sum) const SYCL_ESIMD_FUNCTION {
        namespace esx = sycl::ext::intel::experimental::esimd;
        const unsigned pitch = unsigned(heads * sizeof(float)) * unsigned(a.splits) - 1u;
        top *= kLn2;
        esx::lsc_store_2d<float, 1, BQ>(a.top, pitch, unsigned(a.n) - 1u, pitch, qh * a.splits + sp, m0, top);
        esx::lsc_store_2d<float, 1, BQ>(a.sum, pitch, unsigned(a.n) - 1u, pitch, qh * a.splits + sp, m0, sum);
    }

    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
        namespace esx = sycl::ext::intel::experimental::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        using hf = sycl::half;
        constexpr float kNone = -1.0e38f;
        constexpr unsigned kv_pitch = unsigned(kv_dim * sizeof(hf)) - 1u, kv_rows = unsigned(ring) - 1u;

        const int rt = int(it.get_global_id(0)), kvh = int(it.get_group(1)) / a.splits, sp = int(it.get_group(1)) % a.splits;
        const int hq = int(it.get_global_id(2)), qh = kvh * kAttnRatio + hq, m0 = rt * BQ;
        if (sp == a.splits - 1) return tail(kvh, qh, sp, m0);   // the last split
        const int part = rt * kAttnRatio + hq;
        const unsigned q_pitch = unsigned(q_dim * sizeof(float)) - 1u;
        es::simd<hf, BQ * 16> q[DT];
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt)
            q[dt] = half_of<BQ * 16>(esx::lsc_load_2d<float, 16, BQ>(a.Q + size_t(qh) * HD, q_pitch, unsigned(a.n) - 1u, q_pitch, dt * 16, m0));
        const auto* k_base = reinterpret_cast<const uint32_t*>(a.K + size_t(kvh) * HD);
        const hf* v_base = a.V + size_t(kvh) * HD;
        const int runs = a.splits - 1, begin = sp * a.prefix / runs, end = (sp + 1) * a.prefix / runs;
        // The team brings a tile to its L1 together, 1 KB per thread. Up to 8 slots: four threads, which bring K.
        const auto fetch = [&](int i) SYCL_ESIMD_FUNCTION {
            if (i >= end) return;
            const auto* base = (part & 4) ? reinterpret_cast<const uint32_t*>(v_base) : k_base;
            esx::lsc_prefetch_2d<uint32_t, 16, 16, 1, esx::cache_hint::cached, esx::cache_hint::cached>(
                base, kv_pitch, kv_rows, kv_pitch, (part & 3) * 16, (a.first + i * BK) & (ring - 1));
        };
        #pragma unroll
        for (int i = 0; i < AHEAD; ++i) fetch(begin + i);

        // The first key of each slot. From the arguments, as in EsimdGqa16SplitK: with a ramp of constants the compiler changes the
        // code behind it and puts 1.6 KB of registers into a thread buffer.
        es::simd<int32_t, BQ> from;
        {
            const es::simd<uint32_t, BQ> nibble(0u, 4u);
            es::simd<uint32_t, BQ> d = es::simd<uint32_t, BQ>(uint32_t(a.slots >> (rt * 32))) >> nibble;
            d &= 15u;
            from = es::max<int32_t>(es::simd<int32_t, BQ>(es::simd<int32_t, BQ>(d) + a.lo), es::simd<int32_t, BQ>(0));
        }
        const int from_last = es::hmax<int32_t>(from);

        es::simd<float, BQ * 16> acc[DT];
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) acc[dt] = 0.0f;
        es::simd<float, BQ> top = kNone, sum = 0.0f;   // the maximum in units of ln 2
        const float scale = a.scale * kLog2e;

        #pragma unroll 1
        for (int i = begin; i < end; ++i) {
            if constexpr (AHEAD > 0) fetch(i + AHEAD);
            const int k0 = a.first + i * BK, y = k0 & (ring - 1);
            es::simd<float, BQ * 16> s = 0.0f;
            #pragma unroll
            for (int d0 = 0; d0 < DT; d0 += IN_FLIGHT) {
                es::simd<hf, 256> b[IN_FLIGHT];
                #pragma unroll
                for (int j = 0; j < IN_FLIGHT; ++j) {
                    es::simd<uint32_t, 128> w = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                        k_base, kv_pitch, kv_rows, kv_pitch, (d0 + j) * 8, y);
                    b[j] = w.template bit_cast_view<hf>();
                }
                #pragma unroll
                for (int j = 0; j < IN_FLIGHT; ++j) s = xmx::dpas<8, BQ, float>(s, b[j], q[d0 + j]);
            }

            s *= scale;
            const bool whole = k0 >= from_last && k0 + BK <= a.pos;
            es::simd<uint32_t, BQ> see;
            if (!whole) {   // one bit per key
                es::simd<int32_t, BQ> skip = from - k0;
                skip = es::min<int32_t>(es::max<int32_t>(skip, es::simd<int32_t, BQ>(0)), es::simd<int32_t, BQ>(BK));
                see = es::simd<uint32_t, BQ>(0xffffu) << es::simd<uint32_t, BQ>(skip);
                see &= (1u << std::min(BK, a.pos - k0)) - 1u;
                #pragma unroll
                for (int r = 0; r < BQ; ++r)
                    s.template select<16, 1>(r * 16).merge(kNone, es::unpack_mask<16>(~uint32_t(see[r])));
            }
            // Online softmax. A row without a key in this tile keeps its maximum and sum, and P is zero there.
            es::simd<float, BQ> new_top, mass;
            #pragma unroll
            for (int r = 0; r < BQ; ++r) {
                const float t = std::max(float(top[r]), es::hmax<float>(es::simd<float, 16>(s.template select<16, 1>(r * 16))));
                s.template select<16, 1>(r * 16) -= t;
                new_top[r] = t;
            }
            s = es::exp2(s);
            if (!whole) {
                #pragma unroll
                for (int r = 0; r < BQ; ++r)
                    s.template select<16, 1>(r * 16).merge(0.0f, es::unpack_mask<16>(~uint32_t(see[r])));
            }
            #pragma unroll
            for (int r = 0; r < BQ; ++r)
                mass[r] = es::reduce<float>(es::simd<float, 16>(s.template select<16, 1>(r * 16)), std::plus<>{});
            const es::simd<hf, BQ * 16> p = es::convert<hf>(s);
            const es::simd<float, BQ> alpha = es::exp2(es::simd<float, BQ>(top - new_top));
            sum = sum * alpha + mass;
            top = new_top;
            if ((alpha != 1.0f).any()) {   // rare once the largest score is found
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
                for (int j = 0; j < IN_FLIGHT; ++j)
                    b[j] = esx::lsc_load_2d<hf, 16, 16, 1, false, true>(v_base, kv_pitch, kv_rows, kv_pitch, (d0 + j) * 16, y);
                bool bad_v = false;
                if (!whole) {
                    #pragma unroll
                    for (int j = 0; j < IN_FLIGHT; ++j) {
                        const es::simd<uint16_t, 256> bits = b[j].template bit_cast_view<uint16_t>();
                        bad_v = bad_v || ((bits & uint16_t(0x7C00u)) == uint16_t(0x7C00u)).any();
                    }
                }
                if (!bad_v) [[likely]] {
                    #pragma unroll
                    for (int j = 0; j < IN_FLIGHT; ++j) acc[d0 + j] = xmx::dpas<8, BQ, float>(acc[d0 + j], b[j], p);
                } else {
                    const size_t v_stride = (size_t(kv_pitch) + 1u) / sizeof(hf);
                    es::simd<hf, BQ * 16> ps = p;
                    for (int k = 0; k < 16; ++k) {
                        if (y + k <= int(kv_rows)) {
                            #pragma unroll
                            for (int j = 0; j < IN_FLIGHT; ++j) {
                                const size_t row_off = size_t(y + k) * v_stride + size_t((d0 + j) * 16);
                                const es::simd<float, 16> vf = es::convert<float>(es::block_load<hf, 16>(v_base + row_off));
                                #pragma unroll
                                for (int r = 0; r < BQ; ++r) {
                                    if ((uint32_t(see[r]) >> k) & 1u)
                                        acc[d0 + j].template select<16, 1>(r * 16) += float(hf(ps[r * 16])) * vf;
                                }
                            }
                        }
                        #pragma unroll
                        for (int r = 0; r < BQ; ++r)
                            ps.template select<15, 1>(r * 16) = ps.template select<15, 1>(r * 16 + 1);
                    }
                }
            }
        }

        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) store(qh, sp, m0, dt, acc[dt], sum);
        store_mass(qh, sp, m0, top, sum);
    }
};

struct EsimdDf2Merge : i8fast::Props {
    SplitParts parts;
    float* out;
    int n;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int b = int(it.get_global_id(0)), m = int(it.get_global_id(1));
        es::simd<float, 256> v = merge_two_heads<true>(parts, size_t(m) * heads + size_t(b) * kMergeHeads, uint32_t(n) >> 31);
        constexpr auto al = es::properties{es::alignment<64>};
        float* const o = out + size_t(m) * q_dim + size_t(b) * kMergeCols;
        es::block_store<float, 128>(o, es::simd<float, 128>(v.template select<128, 1>(0)), al);
        es::block_store<float, 128>(o + 128, es::simd<float, 128>(v.template select<128, 1>(128)), al);
    }
};

// Runs of the prefix, and one split for the tail. More runs cost more in the merge, see gqa16_xmx_splits: sqrt(3 * tiles)
// met the fastest of 2 .. 32 splits or came within a few percent at 20 and 128 tiles. test_muse_1x_w1h_gpu.cpp --sweep times the others.
inline constexpr int df2_xmx_splits(int prefix) noexcept {
    int s = 0;
    while (s < std::min(prefix, chunks - 1) && s * s < 3 * prefix) ++s;
    return s + 1;
}

// The shape of the drafter on one card, or false. partials: floats of g.pM and of g.pL; g.pO has 128 times as many.
[[nodiscard]] inline bool df2_xmx_prepare(Df2AttnArgs& a, const df2_attn::Geom& g, size_t partials, int hkv, int n, int force_splits = 0) noexcept {
    if (hkv != kv_heads || n < 2 || n > max_rows || g.q_ld != q_dim || g.out_ld != q_dim || g.kv_ld != kv_dim || g.kd != kv_dim ||
        g.km != ring - 1 || g.win != window || g.P0 < 0 || g.P0 > INT32_MAX - 2 * ring || g.lo < 0 || g.lo > g.P0 ||
        g.P0 - g.lo >= window || g.nctx != g.P0 - g.lo || g.nk != g.nctx + n || force_splits < 0) return false;
    a = {g.q, g.kb, g.vb, g.K, g.V, g.out, nullptr, nullptr, n, g.P0, g.lo, 1, g.lo & ~(kAttnKeys - 1), 0, g.scale, 0};
    for (int s = 0; s < max_rows; ++s) a.slots |= uint64_t(std::max(0, g.P0 + s - window + 1 - g.lo)) << (4 * s);   // at most s
    a.prefix = g.nctx ? (g.P0 - a.first + kAttnKeys - 1) / kAttnKeys : 0;
    const int tiles = a.prefix + 1;
    a.splits = force_splits ? force_splits : df2_xmx_splits(a.prefix);
    const size_t parts = size_t(n) * heads * size_t(a.splits), w = sizeof(float), kv = size_t(ring) * kv_dim * sizeof(sycl::half);
    if (a.splits > tiles || a.splits > chunks || (a.splits == 1) != (a.prefix == 0) || (a.splits > 1 && parts > partials)) return false;
    const Span q{g.q, i8fast::row_floats(n, q_dim)}, kb{g.kb, i8fast::row_floats(n, kv_dim)}, vb{g.vb, i8fast::row_floats(n, kv_dim)};
    if (!i8fast::spans_ok({Span{g.out, i8fast::row_floats(n, q_dim)}, q, kb, vb, Span{g.K, kv}, Span{g.V, kv}}, 1)) return false;
    if (a.splits == 1) return true;
    if (!i8fast::spans_ok({Span{g.pO, parts * head_dim * w}, Span{g.pM, parts * w}, Span{g.pL, parts * w}, q, kb, vb, Span{g.K, kv}, Span{g.V, kv},
                           Span{g.out, i8fast::row_floats(n, q_dim)}}, 3)) return false;
    a.out = g.pO, a.top = g.pM, a.sum = g.pL;
    return true;
}
template <int IN_FLIGHT = 2, int AHEAD = 1>
inline void submit_df2_attn_xmx(sycl::queue& q, const Df2AttnArgs& a, float* out) {
    const size_t rows = size_t(a.n + kAttnRows - 1) / kAttnRows;
    ::b70::prof_emit(q.parallel_for(sycl::nd_range<3>({rows, size_t(kv_heads) * size_t(a.splits), size_t(kAttnRatio)}, {rows, 1, size_t(kAttnRatio)}),
                                    EsimdDf2Attn<IN_FLIGHT, AHEAD>{a}));
    if (a.splits > 1)
        ::b70::prof_emit(q.parallel_for(sycl::nd_range<2>({size_t(heads / kMergeHeads), size_t(a.n)}, {1, 1}),
                                        EsimdDf2Merge{{}, {a.out, a.top, a.sum, a.splits, 1}, out, a.n}));
}
// False: nothing was submitted, take df2_attn::launch.
[[nodiscard]] inline bool try_df2_attn_xmx(sycl::queue& q, const df2_attn::Geom& g, size_t partials, int hkv, int n, int force_splits = 0) {
    Df2AttnArgs a;
    if (!q.is_in_order() || !df2_xmx_prepare(a, g, partials, hkv, n, force_splits)) return false;
    submit_df2_attn_xmx(q, a, g.out);
    return true;
}
#endif

} // namespace b70::muse::df2
