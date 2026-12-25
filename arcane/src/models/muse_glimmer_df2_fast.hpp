#pragma once
// Muse Glimmer 1.5, wave 1G: DFlash-2 launches that do the work of two or more, with the same bits.
//
//   RowNormKernel<PlainRows, ToRecords>   launch_rmsnorm + QuantKernel                         encoder norm of a commit
//   RowNormKernel<MixedRows, ToFloat>     Conv<true> + launch_rmsnorm of the next sublayer     every mode
//   Df2ConvQuantKernel                    Conv<false> + QuantKernel                            Balanced and Speed
//   Df2QkNormRopeKernel                   2 x (launch_head_rmsnorm + launch_rope)              every mode
//   Df2CommitKvPrep5Kernel                5 x (launch_head_rmsnorm + launch_rope + launch_kv_write_f16)   every mode
//
// The ESIMD compiler fuses a product into a following sum even under -ffp-contract=off; the SIMT kernels do not. unfused()
// keeps the two apart (see PostNormKernel). test_muse_1x_w1g_gpu.cpp compares every kernel with the launches it replaces.
//
// Included by muse_glimmer_dflash.hpp and by that test only.
#include "muse_df2_validate.hpp"
#include "muse_glimmer_norm_fast.hpp"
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
#endif

} // namespace b70::muse::df2
