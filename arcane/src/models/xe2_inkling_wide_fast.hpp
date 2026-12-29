#pragma once
// Wave-25V: fast non-lossless kernels for Inkling-2-Mini wide steps of 9..32 rows (--mode balanced / speed only).
//
// Included only by models/inkling2_wide.hpp. Every kernel reads a weight layout that is already in VRAM and uses only
// scratch the graph already owns, so nothing here allocates:
//   launch_dense  attn_{q,k,v,gate,rel} + the small BF16 projections in one launch, and attn_output with its fused
//                 post-convolution (pack_projection_decode / pack_dense BF16 layouts);
//   launch_rows   F32 pack_scalar_rows matrices (a Q5_K attention projection);
//   launch_router the BF16 pack_scalar_rows router;
//   launch_head   the Q6_K pack_head vocabulary matrix;
//   launch_tail   the pack_tail_host experts of blk.20..23, on nvfp4_dpas_wide's grouping and slot reduction;
//   launch_control the halfword loop controllers.
// Where they differ from the lossless kernels: activations enter the DPAS as one FP16 plane (dense, rows, head, tail) or
// two BF16 planes (router, controllers), and quantized weights as FP16 products of code and scale. Sums stay FP32.
// A row's arithmetic does not depend on the step's other rows.
#include <stdexcept>
#include "xe2_inkling_ops.hpp"
#include "xe2_nvfp4_moe_dpas_wide.hpp"

namespace b70::inkling_wide_fast {
inline constexpr int min_rows = 9, max_rows = 32;
inline constexpr bool rows_ok(int m) { return m >= min_rows && m <= max_rows; }

#ifndef B70_XE_LPG
inline constexpr bool supported = true;
namespace detail {
namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using hf = sycl::half;
using bf = sycl::ext::oneapi::bfloat16;
using u32 = uint32_t;
constexpr auto al16 = es::properties{es::alignment<16>};

struct Props {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
};
// Weight loads: streamed past L1 (each tile is read once per step), cached in L2 unless UC.
template <int N, bool UC = false> ESIMD_INLINE es::simd<u32, N> wload(const u32* p) SYCL_ESIMD_FUNCTION {
    constexpr auto pr = es::properties{es::cache_hint_L1<es::cache_hint::streaming>,
                                       es::cache_hint_L2<UC ? es::cache_hint::uncached : es::cache_hint::cached>, es::alignment<4>};
    es::simd<u32, N> r;
    constexpr int full = N / 64, rem = N % 64;
    if constexpr (full > 0) {
#pragma unroll
        for (int i = 0; i < full; ++i) r.template select<64, 1>(64 * i) = es::block_load<u32, 64>(p + 64 * i, pr);
    }
    if constexpr (rem >= 32) r.template select<32, 1>(64 * full) = es::block_load<u32, 32>(p + 64 * full, pr);
    if constexpr (rem % 32 >= 16)
        r.template select<16, 1>(64 * full + rem / 32 * 32) = es::block_load<u32, 16>(p + 64 * full + rem / 32 * 32, pr);
    if constexpr (rem % 16 >= 8)
        r.template select<8, 1>(64 * full + rem / 16 * 16) = es::block_load<u32, 8>(p + 64 * full + rem / 16 * 16, pr);
    return r;
}
ESIMD_INLINE es::simd<hf, 32> dup(es::simd<hf, 16> d) SYCL_ESIMD_FUNCTION {
    es::simd<hf, 32> r;
    r.template select<16, 2>(0) = d;
    r.template select<16, 2>(1) = d;
    return r;
}
template <int N> ESIMD_INLINE es::simd<hf, N> to_hf(es::simd<float, N> v) SYCL_ESIMD_FUNCTION {
    return es::simd<hf, N>(es::min(es::max(v, -65504.0f), 65504.0f));
}

// ---- activation packs -------------------------------------------------------------------------------------------
// FP16 rows as DPAS row operands: p[plane][cols / 16][MP][16]; rows past m are zero.
constexpr int pitch(int m) { return m <= 16 ? 16 : 32; }
struct PackRows : Props {
    const float *x0, *x1, *x2;
    hf* p;
    int cols, m, mp;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int id = int(it.get_global_linear_id()), nt = mp / 8, per = cols / 32 * nt;
        const int plane = id / per, rem = id % per, k = rem / nt, t0 = (rem % nt) * 8;
        const float* x = plane == 0 ? x0 : plane == 1 ? x1 : x2;
        es::simd<hf, 256> h = hf(0.0f);
#pragma unroll
        for (int t = 0; t < 8; ++t)
            if (t0 + t < m)
                h.template select<32, 1>(32 * t) = to_hf<32>(es::block_load<float, 32>(x + size_t(t0 + t) * cols + 32 * k, al16));
        hf* o = p + (size_t(plane) * cols + 32 * k) * mp + 16 * t0;
        auto v = h.template bit_cast_view<hf, 8, 32>();
        es::simd<hf, 128> a = v.template select<8, 1, 16, 1>(0, 0), b = v.template select<8, 1, 16, 1>(0, 16);
        es::block_store<hf, 128>(o, a, al16);
        es::block_store<hf, 128>(o + 16 * mp, b, al16);
    }
};
// FP16 columns as DPAS weight operands (VNNI): p[token tile][cols / 16][8][16 tokens][2].
struct PackVnni : Props {
    const float* x;
    hf* p;
    int cols, m;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int id = int(it.get_global_linear_id()), nk = cols / 16, tile = id / nk, k = id % nk;
        es::simd<hf, 256> h = hf(0.0f), o;
#pragma unroll
        for (int t = 0; t < 16; ++t)
            if (tile * 16 + t < m)
                h.template select<16, 1>(16 * t) =
                    to_hf<16>(es::block_load<float, 16>(x + size_t(tile * 16 + t) * cols + 16 * k, al16));
        auto s = h.template bit_cast_view<u32>();
        auto d = o.template bit_cast_view<u32>();
#pragma unroll
        for (int j = 0; j < 8; ++j) d.template select<16, 1>(16 * j) = s.template select<16, 8>(j);
        es::block_store<hf, 256>(p + size_t(id) * 256, o, al16);
    }
};

// ---- dense projections ------------------------------------------------------------------------------------------
struct DenseJob {
    const uint8_t* w = nullptr;
    const hf* x = nullptr;
    float* y = nullptr;
    int end = 0, rows = 0, type = 0;   // end: cumulative 16-row blocks
};
inline constexpr float dense_scale = 64.0f;   // keeps code x scale products in FP16's normal range

// 16 output rows x 32 inputs of one packed 256-input unit (pack_projection_decode / pack_dense BF16) as two VNNI tiles.
template <int Type> struct Unit {
    // Q8 units are read in whole lines, so they can bypass L2; Q6 loads straddle lines and would be fetched twice.
    static constexpr bool UC = Type == GGML_Q8_0;
    const uint8_t* base;
    es::simd<hf, 128> d;     // Q8: [8 blocks][16 rows]
    ESIMD_INLINE void init(const uint8_t* p) SYCL_ESIMD_FUNCTION {
        base = p;
        if constexpr (Type == GGML_Q8_0) {
            es::simd<u32, 64> s = wload<64, UC>(reinterpret_cast<const u32*>(p + 4096));
            auto h = s.template bit_cast_view<hf>();
#pragma unroll
            for (int b = 0; b < 8; ++b)
                d.template select<16, 1>(16 * b) = es::simd<hf, 16>(h.template select<16, 2>(32 * (b / 2) + b % 2)) * hf(dense_scale);
        } else if constexpr (Type == GGML_Q6_K) {
            es::simd<u32, 72> s = wload<72, UC>(reinterpret_cast<const u32*>(p + 3072));
            es::simd<float, 16> sd = es::simd<hf, 16>(s.template bit_cast_view<hf>().template select<16, 1>(128));
            sd *= dense_scale;
            sb = s.template select<64, 1>(0).template bit_cast_view<int8_t>();
            f = sd;
        }
    }
    es::simd<int8_t, 256> sb;
    es::simd<float, 16> f;
    ESIMD_INLINE void tiles(int b, es::simd<hf, 256>& t0, es::simd<hf, 256>& t1) SYCL_ESIMD_FUNCTION {
        if constexpr (Type == GGML_Q8_0) {
            es::simd<u32, 128> c = wload<128, UC>(reinterpret_cast<const u32*>(base + 512 * b));
            auto cb = c.template bit_cast_view<int8_t>();
            es::simd<hf, 32> dd = dup(d.template select<16, 1>(16 * b));
            auto one = [&](es::simd<hf, 256>& t, int g) SYCL_ESIMD_FUNCTION {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    es::simd<hf, 32> v;
                    v.template select<16, 2>(0) = cb.template select<16, 4>(256 * g + 64 * (j / 2) + 2 * (j % 2));
                    v.template select<16, 2>(1) = cb.template select<16, 4>(256 * g + 64 * (j / 2) + 2 * (j % 2) + 1);
                    t.template select<32, 1>(32 * j) = v * dd;
                }
            };
            one(t0, 0);
            one(t1, 1);
        } else if constexpr (Type == GGML_Q6_K) {
            es::simd<u32, 96> c = wload<96, UC>(reinterpret_cast<const u32*>(base + 384 * b));
            auto one = [&](es::simd<hf, 256>& t, int g) SYCL_ESIMD_FUNCTION {
                const int step = 2 * b + g;
                es::simd<float, 16> sc = sb.template select<16, 4>(64 * (step / 4) + step % 4);
                es::simd<hf, 32> dd = dup(es::simd<hf, 16>(sc * f));
                es::simd<u32, 16> hi = c.template select<16, 1>(48 * g + 32);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    es::simd<u32, 16> lo = c.template select<16, 1>(48 * g + 16 * (j / 4));
                    lo >>= u32(8 * (j % 4));
                    es::simd<u32, 16> h = hi >> u32(4 * j);
                    es::simd<u32, 16> v = (lo & 0xFu) | ((lo & 0xF0u) << 12) | ((h & 3u) << 4) | ((h & 0xCu) << 18) | 0x64006400u;
                    es::simd<hf, 32> vh = v.template bit_cast_view<hf>();
                    vh -= hf(1056.0f);
                    t.template select<32, 1>(32 * j) = vh * dd;
                }
            };
            one(t0, 0);
            one(t1, 1);
        } else {
            es::simd<u32, 256> c = wload<256, UC>(reinterpret_cast<const u32*>(base + 1024 * b));
            auto one = [&](es::simd<hf, 256>& t, int g) SYCL_ESIMD_FUNCTION {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    es::simd<u32, 16> v = c.template bit_cast_view<uint16_t>().template select<16, 1>(256 * g + 16 * j);
                    v <<= 16;
                    es::simd<float, 16> fv = v.template bit_cast_view<float>();
                    t.template select<16, 1>(16 * j) = to_hf<16>(fv * dense_scale);
                }
            };
            one(t0, 0);
            one(t1, 1);
        }
    }
};
inline constexpr size_t unit_bytes(int type) { return type == GGML_Q8_0 ? 4352u : type == GGML_Q6_K ? 3360u : 8192u; }

inline constexpr uint64_t pack_dense_meta(int end, int rows, int type, int x_plane) {
    return (uint64_t(uint32_t(end)) & 0xFFFFFu) | ((uint64_t(uint32_t(rows)) & 0xFFFFFu) << 20) |
           ((uint64_t(uint32_t(type)) & 0xFFu) << 40) | ((uint64_t(uint32_t(x_plane)) & 3u) << 48);
}

// One work-group per 16 output rows: NSEG = cols / 256 segments of 256 inputs, SPT per thread, for every token row.
template <int NSEG, int SPT, int MT, bool Conv>
struct DenseK : Props {
    static constexpr int NG = NSEG / SPT, A = MT * 16;   // threads; floats of one thread's sums
    static constexpr u32 part = A * 4;                   // SLM bytes per thread
    const uint8_t *w0, *w1, *w2, *w3, *w4, *w5, *w6, *w7;
    const hf *x0, *x1, *x2;
    float *y0, *y1, *y2, *y3, *y4, *y5, *y6, *y7;
    uint64_t m0, m1, m2, m3, m4, m5, m6, m7;
    int M;
    inkling_ops::ProjectionTail tail;

    template <int Type>
    ESIMD_INLINE void sum(const uint8_t* jw, const hf* jx, int r16, int tid) const SYCL_ESIMD_FUNCTION {
        es::simd<float, A> acc = 0.0f;
#pragma unroll 1
        for (int sg = tid * SPT; sg < (tid + 1) * SPT; ++sg) {
            Unit<Type> un;
            un.init(jw + size_t(r16 * NSEG + sg) * unit_bytes(Type));
            const hf* xp = jx + size_t(sg) * 256 * MT;
#pragma unroll 1
            for (int b = 0; b < 8; ++b) {
                es::simd<hf, 256> t[2];
                un.tiles(b, t[0], t[1]);
#pragma unroll
                for (int g = 0; g < 2; ++g)
#pragma unroll
                    for (int h = 0; h < MT / 8; ++h) {
                        if (h * 8 >= M) continue;
                        es::simd<hf, 128> a = es::block_load<hf, 128>(xp + ((2 * b + g) * MT + h * 8) * 16, al16);
                        acc.template select<128, 1>(128 * h) =
                            xmx::dpas<8, 8, float>(es::simd<float, 128>(acc.template select<128, 1>(128 * h)), t[g], a);
                    }
            }
        }
#pragma unroll
        for (int h = 0; h < A / 64; ++h)
            es::slm_block_store<float, 64>(u32(tid) * part + 256 * h, acc.template select<64, 1>(64 * h));
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<NG * part>();
        const int tid = int(it.get_local_id(0)), group = int(it.get_group(0));
        uintptr_t jw_u = reinterpret_cast<uintptr_t>(w0);
        uintptr_t jy_u = reinterpret_cast<uintptr_t>(y0);
        uint64_t jm = m0;
        int begin = 0;
        if constexpr (!Conv) {
            auto pick = [&](uint64_t prev_m, const uint8_t* nw, float* ny, uint64_t nm) SYCL_ESIMD_FUNCTION {
                const int prev_end = int(prev_m & 0xFFFFFu);
                const uint64_t mask = uint64_t(-int64_t(group >= prev_end));
                const int imask = int(mask);
                begin = (begin & ~imask) | (prev_end & imask);
                jw_u = (jw_u & ~mask) | (reinterpret_cast<uintptr_t>(nw) & mask);
                jy_u = (jy_u & ~mask) | (reinterpret_cast<uintptr_t>(ny) & mask);
                jm = (jm & ~mask) | (nm & mask);
            };
            pick(m0, w1, y1, m1);
            pick(m1, w2, y2, m2);
            pick(m2, w3, y3, m3);
            pick(m3, w4, y4, m4);
            pick(m4, w5, y5, m5);
            pick(m5, w6, y6, m6);
            pick(m6, w7, y7, m7);
        }
        const uint8_t* jw = reinterpret_cast<const uint8_t*>(jw_u);
        float* jy = reinterpret_cast<float*>(jy_u);
        const int jrows = int((jm >> 20) & 0xFFFFFu);
        const int jtype = int((jm >> 40) & 0xFFu);
        const int jxp = int((jm >> 48) & 3u);
        const hf* jx = (jxp == 0) ? x0 : (jxp == 1) ? x1 : x2;
        const int r16 = group - begin, r0 = r16 * 16, live = jrows - r0;
        if (jtype == GGML_Q8_0) sum<GGML_Q8_0>(jw, jx, r16, tid);
        else if (jtype == GGML_Q6_K) sum<GGML_Q6_K>(jw, jx, r16, tid);
        else sum<GGML_BF16>(jw, jx, r16, tid);
        es::barrier();
        for (int tk = tid; tk < M; tk += NG) {
            es::simd<float, 16> v = 0.0f;
#pragma unroll
            for (int s = 0; s < NG; ++s) v += es::slm_block_load<float, 16>(u32(s) * part + u32(tk) * 64);
            v *= 1.0f / dense_scale;
            if constexpr (Conv) convolve(tk, r0, jrows, v);
            else {
                float* y = jy + size_t(tk) * jrows + r0;
                if (live >= 16) es::block_store<float, 16>(y, v, es::properties{es::alignment<4>});
                else es::scatter<float, 16>(y, es::simd<u32, 16>(0u, 4u), v, es::simd<int, 16>(0, 1) < live);
            }
        }
    }
    // The per-sequence post-convolution and residual of WideWOESIMDK, on one row's sixteen outputs.
    ESIMD_INLINE void convolve(int tk, int r0, int rows, es::simd<float, 16> v) const SYCL_ESIMD_FUNCTION {
        using inkling_ops::dense_detail::wo_esimd_detail::row_int;
        es::simd<float, 64> w = es::block_load<float, 64>(tail.w + size_t(r0) * 4, al16);
        const uint8_t* row = tail.wide_rows + size_t(tk) * 16;
        const int slot = row_int(row, 0), par = row_int(row, 8);
        const size_t at = tail.wide_st_app + size_t(tail.wide_st_off + r0) * 3;
        const float* si = tail.wide_states + (size_t(par) * tail.wide_slots + slot) * tail.wide_st_slot + at;
        float* so = tail.wide_states + (size_t(1 - par) * tail.wide_slots + slot) * tail.wide_st_slot + at;
        constexpr auto a4 = es::properties{es::alignment<4>};
        es::simd<float, 48> s;
        s.template select<32, 1>(0) = es::block_load<float, 32>(si, a4);
        s.template select<16, 1>(32) = es::block_load<float, 16>(si + 32, a4);
        es::simd<float, 16> s0 = s.template select<16, 3>(0), s1 = s.template select<16, 3>(1), s2 = s.template select<16, 3>(2);
        es::simd<float, 16> w0 = w.template select<16, 4>(0), w1 = w.template select<16, 4>(1),
                                  w2 = w.template select<16, 4>(2), w3 = w.template select<16, 4>(3);
        es::simd<float, 16> conv = (v + (s0 * w0 + s1 * w1 + s2 * w2 + v * w3)) * tail.scale;
        const size_t off = size_t(tk) * rows + r0;
        if (tail.y) es::block_store<float, 16>(tail.y + off, conv, al16);
        if (tail.out) es::block_store<float, 16>(tail.out + off, es::simd<float, 16>(es::block_load<float, 16>(tail.residual + off, al16)) + conv, al16);
        s.template select<16, 3>(0) = s1;
        s.template select<16, 3>(1) = s2;
        s.template select<16, 3>(2) = v;
        es::block_store<float, 32>(so, s.template select<32, 1>(0), a4);
        es::block_store<float, 16>(so + 32, s.template select<16, 1>(32), a4);
    }
};

// ---- pack_scalar_rows matrices (router: BF16; a Q5_K projection: F32) ---------------------------------------------
// Stored column of input k = 512 turn + 32 lane + 4 i + j: 512 turn + 4 (i span + lane) + j. A thread owns 128 inputs
// (four lanes of a turn), which are eight stored runs of sixteen. The transposed block load makes the VNNI tile.
inline constexpr int row_inputs = 2304, row_slices = row_inputs / 128;
inline constexpr auto w2d = es::properties{es::cache_hint_L1<es::cache_hint::streaming>, es::cache_hint_L2<es::cache_hint::cached>};
// Eight token rows of slice s (128 inputs) in stored order: step i = v.select<8, 1, 16, 1>(8 i, 0).
ESIMD_INLINE es::simd<float, 1024> load_rows(const float* x, int s, int t0, int m) SYCL_ESIMD_FUNCTION {
    es::simd<float, 1024> o = 0.0f;
    auto ov = o.template bit_cast_view<float, 64, 16>();
#pragma unroll
    for (int t = 0; t < 8; ++t)
        if (t0 + t < m) {
            const float* p = x + size_t(t0 + t) * row_inputs + 128 * s;
            es::simd<float, 128> r;
            r.template select<64, 1>(0) = es::block_load<float, 64>(p, al16);
            r.template select<64, 1>(64) = es::block_load<float, 64>(p + 64, al16);
            auto rv = r.template bit_cast_view<float, 4, 32>();
#pragma unroll
            for (int l = 0; l < 4; ++l) ov.template select<8, 8, 4, 1>(t, 4 * l) = rv.template select<1, 1, 32, 1>(l, 0);
        }
    return o;
}
// FP16 stored-order rows p[slice][step][MP][16] for RowsF32K.
struct PackStored : Props {
    const float* x;
    hf* p;
    int m, mp;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int id = int(it.get_global_linear_id()), nt = mp / 8, s = id / nt, t0 = (id % nt) * 8;
        es::simd<float, 1024> v = load_rows(x, s, t0, m);
#pragma unroll
        for (int i = 0; i < 8; ++i)
            es::block_store<hf, 128>(p + (size_t(s * 8 + i) * mp + t0) * 16, to_hf<128>(v.template select<128, 1>(128 * i)), al16);
    }
};
ESIMD_INLINE int stored_at(int s, int i) SYCL_ESIMD_FUNCTION {
    const int turn = s / 4;
    return 512 * turn + 4 * (i * (turn < 4 ? 16 : 8) + 4 * (s % 4));
}
template <int MT>
struct RowsF32K : Props {
    static constexpr int NG = row_slices, A = MT * 16;
    static constexpr u32 part = A * 4;
    const float* w;
    const hf* x;
    float* y;
    int rows, M;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<NG * part>();
        const int s = int(it.get_local_id(0)), r16 = int(it.get_group(0));
        constexpr unsigned pb = row_inputs * 4 - 1;
        es::simd<float, A> acc = 0.0f;
#pragma unroll 1
        for (int i = 0; i < 8; ++i) {
            es::simd<hf, 256> b;
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                es::simd<float, 128> f = es::load_2d<float, 8, 16, 1, true, false>(w, pb, unsigned(rows - 1), pb, stored_at(s, i) + 8 * g, r16 * 16, w2d);
                es::simd<hf, 128> h = to_hf<128>(f * dense_scale);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    b.template select<16, 2>(128 * g + 32 * j) = h.template select<16, 1>(32 * j);
                    b.template select<16, 2>(128 * g + 32 * j + 1) = h.template select<16, 1>(32 * j + 16);
                }
            }
#pragma unroll
            for (int h = 0; h < MT / 8; ++h) {
                if (h * 8 >= M) continue;
                es::simd<hf, 128> a = es::block_load<hf, 128>(x + (size_t(s * 8 + i) * MT + h * 8) * 16, al16);
                acc.template select<128, 1>(128 * h) = xmx::dpas<8, 8, float>(es::simd<float, 128>(acc.template select<128, 1>(128 * h)), b, a);
            }
        }
#pragma unroll
        for (int h = 0; h < A / 64; ++h) es::slm_block_store<float, 64>(u32(s) * part + 256 * h, acc.template select<64, 1>(64 * h));
        es::barrier();
        for (int tk = s; tk < M; tk += NG) {
            es::simd<float, 16> v = 0.0f;
#pragma unroll
            for (int g = 0; g < NG; ++g) v += es::slm_block_load<float, 16>(u32(g) * part + u32(tk) * 64);
            es::block_store<float, 16>(y + size_t(tk) * rows + r16 * 16, v * (1.0f / dense_scale), al16);
        }
    }
};
// x as two truncated BF16 planes: hi + lo keeps 16 mantissa bits and any float range.
template <int N>
ESIMD_INLINE void split2(es::simd<float, N> x, es::simd<bf, N>& hi, es::simd<bf, N>& lo) SYCL_ESIMD_FUNCTION {
    hi = x.template bit_cast_view<bf>().template select<N, 2>(1);
    es::simd<u32, N> h = x.template bit_cast_view<u32>() & 0xFFFF0000u;
    es::simd<float, N> r = x - h.template bit_cast_view<float>();
    lo = r.template bit_cast_view<bf>().template select<N, 2>(1);
}
// Router: work-group = (16 outputs, 8 tokens), one thread per slice.
struct RouterK : Props {
    static constexpr int NG = row_slices;
    static constexpr u32 part = 512;
    const u32* w;
    const float* x;
    float* y;
    int rows, M;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<NG * part>();
        const int s = int(it.get_local_id(0)), g = int(it.get_group(0)), nr = rows / 16, r16 = g % nr, t0 = g / nr * 8;
        constexpr unsigned pb = row_inputs * 2 - 1;
        es::simd<float, 1024> xs = load_rows(x, s, t0, M);
        es::simd<float, 128> acc = 0.0f;
#pragma unroll 1
        for (int i = 0; i < 8; ++i) {
            es::simd<u32, 128> f = es::load_2d<u32, 8, 16, 1, true, false>(w, pb, unsigned(rows - 1), pb, stored_at(s, i) / 2, r16 * 16, w2d);
            es::simd<bf, 256> b = f.template bit_cast_view<bf>();
            es::simd<bf, 128> hi, lo;
            split2<128>(xs.template select<128, 1>(128 * i), hi, lo);
            acc = xmx::dpas<8, 8, float, float>(acc, b, hi);
            acc = xmx::dpas<8, 8, float, float>(acc, b, lo);
        }
        es::slm_block_store<float, 64>(s * part, acc.template select<64, 1>(0));
        es::slm_block_store<float, 64>(s * part + 256, acc.template select<64, 1>(64));
        es::barrier();
        if (s < 8 && t0 + s < M) {
            es::simd<float, 16> v = 0.0f;
#pragma unroll
            for (int k = 0; k < NG; ++k) v += es::slm_block_load<float, 16>(u32(k) * part + u32(s) * 64);
            es::block_store<float, 16>(y + size_t(t0 + s) * rows + r16 * 16, v, al16);
        }
    }
};

// ---- Q6_K vocabulary head -----------------------------------------------------------------------------------------
// Eight rows per thread are the DPAS row operand (pack_head keeps rows contiguous); the packed tokens are its weights.
template <int TT>
struct HeadK : Props {
    static constexpr float S = 256.0f;
    const u32* w;
    const hf* x;
    float* y;
    int rows, cols, M;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int r0 = int(it.get_global_linear_id()) * 8;
        if (r0 >= rows) return;
        const int nb = cols / 256;
        const u32* wp = w + size_t(r0) * nb * 56;
        es::simd<float, 128> acc[TT];
#pragma unroll
        for (int t = 0; t < TT; ++t) acc[t] = 0.0f;
#pragma unroll 1
        for (int b = 0; b < nb; ++b) {
            es::simd<u32, 448> raw;
#pragma unroll
            for (int r = 0; r < 8; ++r)
                raw.template select<56, 1>(56 * r) = wload<56>(wp + (r * nb + b) * 56);
            auto v2 = raw.template bit_cast_view<u32, 8, 56>();
#pragma unroll 1
            for (int c = 0; c < 8; ++c) {
                es::simd<u32, 32> lo = v2.template select<8, 1, 4, 8>(0, c);
                es::simd<u32, 16> hi = v2.template select<8, 1, 2, 8>(0, 32 + c);
                es::simd<u32, 8> hd = v2.template select<8, 1, 1, 1>(0, 48 + c);
                // nibbles in order as bytes, then the two high bits of each code
                es::simd<uint16_t, 128> n = lo.template bit_cast_view<uint8_t>();
                n = (n | (n << 4)) & uint16_t(0x0F0F);
                es::simd<u32, 64> hs;
                auto hb = hi.template bit_cast_view<uint8_t>();
                hs = hb;
                hs = (hs | (hs << 12)) & 0x000F000Fu;
                hs = (hs | (hs << 6)) & 0x03030303u;
                es::simd<u32, 64> code = n.template bit_cast_view<u32>() | (hs << 4);
                es::simd<uint16_t, 256> u = code.template bit_cast_view<uint8_t>();
                u += uint16_t(0x6400);
                es::simd<hf, 256> a = u.template bit_cast_view<hf>();
                a -= hf(1056.0f);
                es::simd<float, 8> d = es::simd<hf, 8>(hd.template bit_cast_view<hf>().template select<8, 2>(0));
                d *= S;
                auto sb = hd.template bit_cast_view<int8_t>();
                es::simd<float, 8> f0 = sb.template select<8, 4>(2), f1 = sb.template select<8, 4>(3);
                es::simd<hf, 8> d0 = d * f0, d1 = d * f1;
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    es::simd<hf, 128> av;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const hf sc = g ? d1[r] : d0[r];
                        av.template select<16, 1>(16 * r) = a.template select<16, 1>(32 * r + 16 * g) * sc;
                    }
#pragma unroll
                    for (int t = 0; t < TT; ++t) {
                        es::simd<hf, 256> bx = es::block_load<hf, 256>(x + (size_t(t) * (cols / 16) + b * 16 + 2 * c + g) * 256, al16);
                        acc[t] = xmx::dpas<8, 8, float>(acc[t], bx, av);
                    }
                }
            }
        }
#pragma unroll
        for (int t = 0; t < TT; ++t)
#pragma unroll
            for (int k = 0; k < 16; ++k)
                if (t * 16 + k < M) {
                    es::simd<float, 8> v = acc[t].template select<8, 16>(k);
                    es::block_store<float, 8>(y + size_t(t * 16 + k) * rows + r0, v * (1.0f / S), es::properties{es::alignment<4>});
                }
    }
};

// ---- tail experts (pack_tail_host units: 4 nibble planes, [fifth bits], scale, [offset]; 16 rows x 32 inputs) --------
using inkling_ops::expert_detail::affine;
using inkling_ops::expert_fast_detail::fifth_bit;
template <int T> inline constexpr int tail_words = 16 * (5 + fifth_bit<T> + affine<T>);
template <int T> inline constexpr bool codebook = T == GGML_IQ4_XS || T == GGML_IQ4_NL;
inline constexpr u32 book_bytes = 1024;
// IQ4 codebook: FP16 value pairs of every code byte in local memory, filled by the group's TH threads.
template <int TH> ESIMD_INLINE void fill_book(u32 at, int tid) SYCL_ESIMD_FUNCTION {
    const es::simd<int16_t, 16> cb({-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113});
    es::simd<hf, 16> v = cb;
    es::simd<u32, 16> lo = v.template bit_cast_view<uint16_t>();
    for (int r = tid; r < 16; r += TH) {
        const u32 hi = lo[r];
        es::simd<u32, 16> pair = lo | (hi << 16);
        es::slm_block_store<u32, 16>(at + 64 * r, pair);
    }
    es::barrier();
}
template <int T>
ESIMD_INLINE void tail_tiles(const u32* p, u32 book, es::simd<hf, 256>& t0, es::simd<hf, 256>& t1) SYCL_ESIMD_FUNCTION {
    constexpr int meta = 4 + fifth_bit<T>;
    constexpr float S = 256.0f;
    es::simd<u32, tail_words<T>> u = wload<tail_words<T>>(p);
    es::simd<float, 16> sc = u.template bit_cast_view<float>().template select<16, 1>(16 * meta);
    es::simd<hf, 32> dd = dup(to_hf<16>(sc * S));
    es::simd<hf, 32> oo;
    if constexpr (affine<T>) {
        es::simd<float, 16> of = u.template bit_cast_view<float>().template select<16, 1>(16 * (meta + 1));
        oo = dup(to_hf<16>(of * S));
    }
    auto one = [&](es::simd<hf, 256>& t, int g) SYCL_ESIMD_FUNCTION {
        if constexpr (codebook<T>) {
            auto bytes = u.template bit_cast_view<uint8_t>();
#pragma unroll
            for (int j = 0; j < 8; j += 2) {
                const int at = 64 * (2 * g + j / 4) + j % 4;
                es::simd<u32, 32> ix;
                ix.template select<16, 1>(0) = bytes.template select<16, 4>(at);
                ix.template select<16, 1>(16) = bytes.template select<16, 4>(at + 1);
                ix = (ix << 2) + book;
                es::simd<u32, 32> v = es::slm_gather<u32, 32>(ix);
                es::simd<hf, 64> h = v.template bit_cast_view<hf>();
                t.template select<32, 1>(32 * j) = h.template select<32, 1>(0) * dd;
                t.template select<32, 1>(32 * j + 32) = h.template select<32, 1>(32) * dd;
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                es::simd<u32, 16> lo = u.template select<16, 1>(16 * (2 * g + j / 4));
                lo >>= u32(8 * (j % 4));
                es::simd<u32, 16> v = (lo & 0xFu) | ((lo & 0xF0u) << 12) | 0x64006400u;
                if constexpr (fifth_bit<T>) {
                    es::simd<u32, 16> hb = u.template select<16, 1>(64);
                    hb >>= u32(16 * g + 2 * j);
                    v |= ((hb & 1u) << 4) | ((hb & 2u) << 19);
                }
                es::simd<hf, 32> h = v.template bit_cast_view<hf>();
                h -= hf(1024.0f + (fifth_bit<T> ? 16.0f : 8.0f));
                h *= dd;
                if constexpr (affine<T>) h += oo;
                t.template select<32, 1>(32 * j) = h;
            }
        }
    };
    one(t0, 0);
    one(t1, 1);
}

template <int T>
struct TailGateUpK : Props {
    static constexpr int TH = 3, FF = 1152, E = 2304, NB = E / 32;
    static constexpr u32 part = 8 * 16 * 4, book_at = 2 * TH * part;
    const u32* W;
    const float* gs;
    nvfp4_dpas_wide::Workspace ws;
    template <int R>
    ESIMD_INLINE void run(int tid, int tile, int le, int cnt, int off) const SYCL_ESIMD_FUNCTION {
        const size_t tw = size_t(NB) * tail_words<T>;
        const u32 *wg = W + (size_t(le) * 144 + tile) * tw, *wu = wg + 72 * tw;
        es::simd<u32, R> xo;
#pragma unroll
        for (int c = 0; c < R; ++c) xo[c] = u32(ws.d_row_tok[off + (c < cnt ? c : cnt - 1)]) * E;
        es::simd<float, R * 16> g = 0.0f, u = 0.0f;
#pragma unroll 1
        for (int b = tid * (NB / TH); b < (tid + 1) * (NB / TH); ++b) {
            es::simd<hf, R * 32> xa;
#pragma unroll
            for (int c = 0; c < R; ++c)
                xa.template select<32, 1>(32 * c) = es::block_load<hf, 32>(ws.d_x_f16 + u32(xo[c]) + 32 * b, al16);
            auto xv = xa.template bit_cast_view<hf, R, 32>();
            es::simd<hf, R * 16> a0 = xv.template select<R, 1, 16, 1>(0, 0), a1 = xv.template select<R, 1, 16, 1>(0, 16);
            es::simd<hf, 256> t0, t1;
            tail_tiles<T>(wg + size_t(b) * tail_words<T>, book_at, t0, t1);
            g = xmx::dpas<8, R, float>(g, t0, a0);
            g = xmx::dpas<8, R, float>(g, t1, a1);
            tail_tiles<T>(wu + size_t(b) * tail_words<T>, book_at, t0, t1);
            u = xmx::dpas<8, R, float>(u, t0, a0);
            u = xmx::dpas<8, R, float>(u, t1, a1);
        }
        nvfp4_dpas_wide::detail::slm_store_tile<R * 16>(tid * part, g);
        nvfp4_dpas_wide::detail::slm_store_tile<R * 16>((TH + tid) * part, u);
        es::barrier();
        for (int c = tid; c < cnt; c += TH) {
            es::simd<float, 16> sg = 0.0f, su = 0.0f;
#pragma unroll
            for (int t = 0; t < TH; ++t) {
                sg += es::slm_block_load<float, 16>(u32(t * part + c * 64));
                su += es::slm_block_load<float, 16>(u32((TH + t) * part + c * 64));
            }
            es::simd<float, 16> v = nvfp4_dpas_m8::situ_eval_16(sg * (1.0f / 256.0f), su * (1.0f / 256.0f),
                                                                    gs ? gs[le] : 1.0f, gs != nullptr, 4.0f, 25.0f);
            es::block_store<hf, 16>(ws.d_act_hf + size_t(off + c) * FF + tile * 16, to_hf<16>(v), al16);
        }
    }
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<book_at + (codebook<T> ? book_bytes : 0)>();
        const int g = int(it.get_group(1));
        if (g >= ws.d_n_groups[0]) return;
        const int tid = int(it.get_local_id(1)), tile = int(it.get_group(0));
        if constexpr (codebook<T>) fill_book<TH>(book_at, tid);
        const int le = ws.d_g_exp[g], cnt = ws.d_g_cnt[g], off = ws.d_g_off[g];
        if (cnt <= 4) run<4>(tid, tile, le, cnt, off);
        else run<8>(tid, tile, le, cnt, off);
    }
};
template <int T>
struct TailDownK : Props {
    static constexpr int TH = 4, FF = 1152, E = 2304, NB = FF / 32, NN = 2;
    static constexpr u32 part = 8 * 16 * 4, book_at = NN * TH * part;
    const u32* W;
    nvfp4_dpas_wide::Workspace ws;
    float* slots;
    template <int R>
    ESIMD_INLINE void run(int tid, int pair, int le, int cnt, int off) const SYCL_ESIMD_FUNCTION {
        const size_t tw = size_t(NB) * tail_words<T>;
        const u32* w = W + (size_t(le) * 144 + pair * NN) * tw;
        es::simd<float, R * 16> acc[NN];
#pragma unroll
        for (int n = 0; n < NN; ++n) acc[n] = 0.0f;
#pragma unroll 1
        for (int b = tid * (NB / TH); b < (tid + 1) * (NB / TH); ++b) {
            es::simd<hf, R * 32> xa;
#pragma unroll
            for (int c = 0; c < R; ++c)
                xa.template select<32, 1>(32 * c) = es::block_load<hf, 32>(ws.d_act_hf + size_t(off + (c < cnt ? c : cnt - 1)) * FF + 32 * b, al16);
            auto xv = xa.template bit_cast_view<hf, R, 32>();
            es::simd<hf, R * 16> a0 = xv.template select<R, 1, 16, 1>(0, 0), a1 = xv.template select<R, 1, 16, 1>(0, 16);
#pragma unroll
            for (int n = 0; n < NN; ++n) {
                es::simd<hf, 256> t0, t1;
                tail_tiles<T>(w + n * tw + size_t(b) * tail_words<T>, book_at, t0, t1);
                acc[n] = xmx::dpas<8, R, float>(acc[n], t0, a0);
                acc[n] = xmx::dpas<8, R, float>(acc[n], t1, a1);
            }
        }
#pragma unroll
        for (int n = 0; n < NN; ++n) nvfp4_dpas_wide::detail::slm_store_tile<R * 16>((n * TH + tid) * part, acc[n]);
        es::barrier();
        for (int task = tid; task < NN * cnt; task += TH) {
            const int n = task % NN, c = task / NN;
            es::simd<float, 16> v = 0.0f;
#pragma unroll
            for (int t = 0; t < TH; ++t) v += es::slm_block_load<float, 16>(u32((n * TH + t) * part + c * 64));
            es::block_store<float, 16>(slots + size_t(off + c) * E + (pair * NN + n) * 16, v * (1.0f / 256.0f), al16);
        }
    }
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<book_at + (codebook<T> ? book_bytes : 0)>();
        const int g = int(it.get_group(0));
        if (g >= ws.d_n_groups[0]) return;
        const int tid = int(it.get_local_id(1)), pair = int(it.get_group(1));
        if constexpr (codebook<T>) fill_book<TH>(book_at, tid);
        const int le = ws.d_g_exp[g], cnt = ws.d_g_cnt[g], off = ws.d_g_off[g];
        if (cnt <= 4) run<4>(tid, pair, le, cnt, off);
        else run<8>(tid, pair, le, cnt, off);
    }
};

// ---- loop controllers (halfword layouts of depth_mix::pack_ctl_*_host) ----------------------------------------------
ESIMD_INLINE const void* pick(const void* const (&p)[4], int m) SYCL_ESIMD_FUNCTION {
    return m == 0 ? p[0] : m == 1 ? p[1] : m == 2 ? p[2] : p[3];
}
ESIMD_INLINE const float* pick(const float* const (&p)[4], int m) SYCL_ESIMD_FUNCTION {
    return m == 0 ? p[0] : m == 1 ? p[1] : m == 2 ? p[2] : p[3];
}
// down: work-group = (module, 16 of the 64 z rows, 8 tokens), 32 threads x 144 inputs of [cur ; msg]. The two RMS scales
// are applied to the two halves of the sum, so the raw rows are read once.
struct CtlDownK : Props {
    static constexpr int TH = 32, STEPS = 9;
    static constexpr u32 part = 512, sq_at = TH * part;
    depth_mix::CtlArgs a;
    size_t ld;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<TH * part + TH * 32>();
        const int s = int(it.get_local_id(0)), g = int(it.get_group(0)), nt = (a.ntok + 7) / 8, M = a.ntok;
        const int m = g / (4 * nt), r16 = g % 4, t0 = g / 4 % nt * 8;
        const u32* w = static_cast<const u32*>(pick(a.down, m));
        const float* x = (s < TH / 2 ? pick(a.cur, m) : pick(a.msg, m)) + (s % (TH / 2)) * 144 + size_t(t0) * ld;
        constexpr unsigned pb = 2304 * 4 - 1;
        es::simd<float, 128> acc = 0.0f;
        es::simd<float, 8> sq = 0.0f;
#pragma unroll 1
        for (int k = 0; k < STEPS; k += 3) {
            es::simd<u32, 384> wt;               // three steps, all loads issued before the first use
#pragma unroll
            for (int j = 0; j < 3; ++j)
                wt.template select<128, 1>(128 * j) = es::load_2d<u32, 8, 16, 1, true, false>(w, pb, 63u, pb, s * 72 + 8 * (k + j), r16 * 16, w2d);
            es::simd<float, 384> xv = 0.0f;      // three steps of eight rows
#pragma unroll
            for (int t = 0; t < 8; ++t)
                if (t0 + t < M) {
                    const float* xr = x + size_t(t) * ld + 16 * k;
                    es::simd<float, 48> r;
                    r.template select<32, 1>(0) = es::block_load<float, 32>(xr, al16);
                    r.template select<16, 1>(32) = es::block_load<float, 16>(xr + 32, al16);
#pragma unroll
                    for (int j = 0; j < 3; ++j) xv.template select<16, 1>(128 * j + 16 * t) = r.template select<16, 1>(16 * j);
                    es::simd<float, 16> r0 = r.template select<16, 1>(0), r1 = r.template select<16, 1>(16), r2 = r.template select<16, 1>(32);
                    r0 = r0 * r0 + r1 * r1 + r2 * r2;
                    sq.template select<1, 1>(t) += es::detail::sum<float, float, 16>(r0);
                }
#pragma unroll
            for (int j = 0; j < 3; ++j) {
                es::simd<bf, 256> b = wt.template bit_cast_view<bf>().template select<256, 1>(256 * j);
                es::simd<bf, 128> hi, lo;
                split2<128>(xv.template select<128, 1>(128 * j), hi, lo);
                acc = xmx::dpas<8, 8, float, float>(acc, b, hi);
                acc = xmx::dpas<8, 8, float, float>(acc, b, lo);
            }
        }
        es::slm_block_store<float, 64>(s * part, acc.template select<64, 1>(0));
        es::slm_block_store<float, 64>(s * part + 256, acc.template select<64, 1>(64));
        es::slm_block_store<float, 8>(sq_at + s * 32, sq);
        es::barrier();
        if (s < 8 && t0 + s < M) {
            es::simd<float, 16> z = 0.0f;
#pragma unroll 1
            for (int side = 0; side < 2; ++side) {
                es::simd<float, 16> v = 0.0f;
#pragma unroll
                for (int i = 0; i < TH / 2; ++i) v += es::slm_block_load<float, 16>(u32(side * 16 + i) * part + u32(s) * 64);
                es::simd<u32, 16> at(sq_at + u32(side * 16 * 8 + s) * 4, 32u);
                es::simd<float, 16> q = es::slm_gather<float, 16>(at);
                es::simd<float, 1> n = es::detail::sum<float, float, 16>(q) * (1.0f / 2304.0f) + 1e-6f;
                n = es::rsqrt(n);
                z += v * float(n[0]);
            }
            es::block_store<float, 16>(a.z + (size_t(t0 + s) * a.nm + m) * 64 + r16 * 16, z, al16);
        }
    }
};
// gain / forget and the output: one thread per (module, 16 output rows, 8 tokens), every weight load issued first.
struct CtlOutK : Props {
    depth_mix::CtlArgs a;
    size_t ld;
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int id = int(it.get_global_linear_id()), nt = (a.ntok + 7) / 8;
        const int m = id / (144 * nt), rem = id % (144 * nt), t0 = rem / 144 * 8, r16 = rem % 144;
        const float *cur = pick(a.cur, m), *msg = pick(a.msg, m);
        float* y = m == 0 ? a.y[0] : m == 1 ? a.y[1] : m == 2 ? a.y[2] : a.y[3];
        es::simd<u32, 512> gw = wload<512>(static_cast<const u32*>(pick(a.gain, m)) + r16 * 512);
        es::simd<u32, 512> fw = wload<512>(static_cast<const u32*>(pick(a.forget, m)) + r16 * 512);
        es::simd<float, 128> g = 0.0f, f = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            es::simd<float, 128> z = 0.0f;
#pragma unroll
            for (int t = 0; t < 8; ++t)
                if (t0 + t < a.ntok)
                    z.template select<16, 1>(16 * t) = es::block_load<float, 16>(a.z + (size_t(t0 + t) * a.nm + m) * 64 + 16 * k, al16);
            es::simd<bf, 128> hi, lo;
            split2<128>(z, hi, lo);
            es::simd<bf, 256> gb = gw.template bit_cast_view<bf>().template select<256, 1>(256 * k);
            g = xmx::dpas<8, 8, float, float>(g, gb, hi);
            g = xmx::dpas<8, 8, float, float>(g, gb, lo);
            es::simd<bf, 256> fb = fw.template bit_cast_view<bf>().template select<256, 1>(256 * k);
            f = xmx::dpas<8, 8, float, float>(f, fb, hi);
            f = xmx::dpas<8, 8, float, float>(f, fb, lo);
        }
        auto tanh = [](es::simd<float, 16> v) SYCL_ESIMD_FUNCTION {
            es::simd<float, 16> c = es::min(es::max(v, -10.0f), 10.0f), e = es::exp(2.0f * c);
            return es::simd<float, 16>((e - 1.0f) / (e + 1.0f));
        };
#pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t0 + t >= a.ntok) continue;
            const size_t o = size_t(t0 + t) * ld + r16 * 16;
            es::simd<float, 16> c = es::block_load<float, 16>(cur + o, al16), v = es::block_load<float, 16>(msg + o, al16);
            es::simd<float, 16> fo = tanh(f.template select<16, 1>(16 * t)), ga = tanh(g.template select<16, 1>(16 * t));
            es::block_store<float, 16>(y + o, (1.0f - fo) * c + ga * v, al16);
        }
    }
};

inline bool aligned(const void* p, uintptr_t a) { return p && reinterpret_cast<uintptr_t>(p) % a == 0; }
} // namespace detail

// The jobs' x must be inputs[0..2]; weights: compact (Q8_0 / Q6_K) or BF16 pack_dense rows. With tail.wide_rows the one
// job is attn_output and the launch also runs the per-sequence convolution and residual.
inline bool dense_supported(const inkling_ops::ProjectionList& l, int m, int cols, const inkling_ops::ProjectionTail& tail = {}) {
    using detail::aligned;
    if (!rows_ok(m) || l.n < 1 || l.n > 8 || (cols != 2304 && cols != 3072)) return false;
    for (int i = 0; i < l.n; ++i) {
        const auto& j = l.jobs[i];
        const bool quant = j.type == GGML_Q8_0 || j.type == GGML_Q6_K;
        if ((!quant && j.type != GGML_BF16) || j.rows < 1 || !aligned(j.x, 16)) return false;
        if (!aligned(quant ? static_cast<const void*>(j.compact) : static_cast<const void*>(j.weight), 16)) return false;
        if (!tail.wide_rows && !aligned(j.y, 4)) return false;
    }
    if (!tail.wide_rows) return !tail.w;
    return l.n == 1 && l.jobs[0].rows == 2304 && aligned(tail.w, 16) && tail.wide_states && (tail.y || tail.out) &&
           (!tail.y || aligned(tail.y, 16)) && (!tail.out || (aligned(tail.out, 16) && aligned(tail.residual, 16)));
}
// Whether launch_dense beats the lossless kernels by 1.15x or more. Those already read the weights at about 460 GB/s up
// to 16 rows, and up to 24 when every job is Q8_0 / BF16 (their part-major ESIMD path); attn_output pays from 17.
inline bool dense_pays(const inkling_ops::ProjectionList& l, int m, bool conv) {
    if (m > 24 || conv) return m > 16;
    for (int i = 0; i < l.n; ++i)
        if (l.jobs[i].type == GGML_Q6_K) return m > 16;
    return false;
}
// Scratch halves of `planes` distinct inputs.
inline size_t dense_scratch(int m, int cols, int planes) { return size_t(planes) * cols * detail::pitch(m); }
template <class Record>
inline void launch_dense(sycl::queue& q, const inkling_ops::ProjectionList& l, int m, int cols, uint16_t* scratch,
                         size_t scratch_cells, const inkling_ops::ProjectionTail& tail, Record record) {
    using namespace detail;
    if (!dense_supported(l, m, cols, tail) || !q.is_in_order()) throw std::invalid_argument("Inkling fast dense request");
    const int mp = pitch(m);
    const float* xs[3]{};
    int planes = 0;
    const uint8_t* ws[8]{};
    float* ys[8]{};
    uint64_t ms[8]{};
    int end = 0;
    hf* p = reinterpret_cast<hf*>(scratch);
    for (int i = 0; i < l.n; ++i) {
        const auto& j = l.jobs[i];
        int k = 0;
        while (k < planes && xs[k] != j.x) ++k;
        if (k == planes) {
            if (planes == 3) throw std::invalid_argument("Inkling fast dense inputs");
            xs[planes++] = j.x;
        }
        end += (j.rows + 15) / 16;
        ws[i] = j.type == GGML_BF16 ? j.weight : reinterpret_cast<const uint8_t*>(j.compact);
        ys[i] = j.y;
        ms[i] = pack_dense_meta(end, j.rows, int(j.type), k);
    }
    for (int i = l.n; i < 8; ++i) { ws[i] = ws[l.n - 1]; ys[i] = ys[l.n - 1]; ms[i] = ms[l.n - 1]; }
    if (!aligned(scratch, 16) || dense_scratch(m, cols, planes) > scratch_cells) throw std::invalid_argument("Inkling fast dense scratch");
    record(q.parallel_for(sycl::nd_range<1>(size_t(planes) * (cols / 32) * (mp / 8), 8), PackRows{{}, xs[0], xs[1], xs[2], p, cols, m, mp}));
    const hf* px0 = p;
    const hf* px1 = planes > 1 ? p + size_t(cols) * mp : p;
    const hf* px2 = planes > 2 ? p + size_t(2) * cols * mp : p;
    auto run = [&]<int NSEG, int SPT, int MT, bool Conv>() {
        using K = DenseK<NSEG, SPT, MT, Conv>;
        record(q.parallel_for(sycl::nd_range<1>(size_t(end) * K::NG, K::NG),
                              K{{}, ws[0], ws[1], ws[2], ws[3], ws[4], ws[5], ws[6], ws[7], px0, px1, px2,
                                ys[0], ys[1], ys[2], ys[3], ys[4], ys[5], ys[6], ys[7],
                                ms[0], ms[1], ms[2], ms[3], ms[4], ms[5], ms[6], ms[7], m, tail}));
    };
    auto rows = [&]<int MT>() {
        if (tail.wide_rows) {
            if (cols != 3072) throw std::invalid_argument("Inkling fast dense convolution width");
            run.template operator()<12, 1, MT, true>();
        } else if (cols == 2304) run.template operator()<9, 3, MT, false>();
        else run.template operator()<12, 1, MT, false>();
    };
    if (mp == 16) rows.template operator()<16>();
    else rows.template operator()<32>();
}
// pack_scalar_rows matrices of 2304 inputs: high16 = the BF16 router rows; otherwise F32 rows, which also need
// 2304 * pitch(m) halves of scratch.
inline bool rows_supported(const uint8_t* w, int rows, int cols, const float* x, int m, const float* y) {
    return rows_ok(m) && cols == detail::row_inputs && rows >= 16 && rows % 16 == 0 && detail::aligned(w, 64) &&
           detail::aligned(x, 16) && detail::aligned(y, 16);
}
template <class Record>
inline void launch_router(sycl::queue& q, const uint8_t* w, int rows, int cols, const float* x, int m, float* y, Record record) {
    if (!rows_supported(w, rows, cols, x, m, y)) throw std::invalid_argument("Inkling fast router");
    using K = detail::RouterK;
    record(q.parallel_for(sycl::nd_range<1>(size_t(rows / 16) * ((m + 7) / 8) * K::NG, K::NG),
                          K{{}, reinterpret_cast<const uint32_t*>(w), x, y, rows, m}));
}
template <class Record>
inline void launch_rows(sycl::queue& q, const uint8_t* w, int rows, int cols, const float* x, int m, float* y, uint16_t* scratch,
                        size_t scratch_cells, Record record) {
    using namespace detail;
    const int mp = pitch(m);
    if (!rows_supported(w, rows, cols, x, m, y) || !aligned(scratch, 16) || size_t(cols) * mp > scratch_cells || !q.is_in_order())
        throw std::invalid_argument("Inkling fast scalar rows");
    hf* p = reinterpret_cast<hf*>(scratch);
    record(q.parallel_for(sycl::nd_range<1>(size_t(row_slices) * (mp / 8), 2), PackStored{{}, x, p, m, mp}));
    auto run = [&]<int MT>() {
        using K = RowsF32K<MT>;
        record(q.parallel_for(sycl::nd_range<1>(size_t(rows / 16) * K::NG, K::NG), K{{}, reinterpret_cast<const float*>(w), p, y, rows, m}));
    };
    if (mp == 16) run.template operator()<16>();
    else run.template operator()<32>();
}

// scratch: 16-token tiles of cols halves (inkling_ops::head_lanes_cells floats are twice that).
inline bool head_supported(const uint32_t* w, int rows, int cols, const float* x, int m, const float* y, const float* scratch,
                           size_t scratch_floats) {
    return rows_ok(m) && rows > 0 && rows % 8 == 0 && cols == 2304 && detail::aligned(w, 4) && detail::aligned(x, 16) &&
           detail::aligned(y, 16) && detail::aligned(scratch, 16) && size_t(detail::pitch(m)) * cols <= 2 * scratch_floats;
}
template <class Record>
inline void launch_head(sycl::queue& q, const uint32_t* w, int rows, int cols, const float* x, int m, float* y, float* scratch,
                        size_t scratch_floats, Record record) {
    using namespace detail;
    if (!head_supported(w, rows, cols, x, m, y, scratch, scratch_floats) || !q.is_in_order()) throw std::invalid_argument("Inkling fast head");
    hf* p = reinterpret_cast<hf*>(scratch);
    const int tt = pitch(m) / 16;
    record(q.parallel_for(sycl::nd_range<1>(size_t(tt) * (cols / 16), 16), PackVnni{{}, x, p, cols, m}));
    const sycl::nd_range<1> nr((size_t(rows / 8) + 31) / 32 * 32, 32);
    if (tt == 1) record(q.parallel_for(nr, HeadK<1>{{}, w, p, y, rows, cols, m}));
    else record(q.parallel_for(nr, HeadK<2>{{}, w, p, y, rows, cols, m}));
}

inline bool tail_supported(int gate_type, int down_type, int m, const nvfp4_dpas_wide::Workspace& ws) {
    return rows_ok(m) && m <= ws.max_tokens_cap && ws.d_n_groups &&
           (gate_type == GGML_Q5_K || gate_type == GGML_Q4_K || gate_type == GGML_IQ4_XS) &&
           (down_type == GGML_Q5_0 || down_type == GGML_IQ4_NL);
}
// slots: [m * 8][2304] FP32 scratch.
template <class Record>
inline void launch_tail(sycl::queue& q, const nvfp4_dpas_wide::Workspace& ws, const uint8_t* gu, int gt, const uint8_t* dn, int dt,
                        const float* gs, const float* ds, const float* x, const int32_t* ids, const float* route_weights,
                        float* slots, float* out, int m, Record record) {
    namespace nw = nvfp4_dpas_wide;
    if (!tail_supported(gt, dt, m, ws) || !gu || !dn || !x || !ids || !route_weights || !slots || !out || !q.is_in_order())
        throw std::invalid_argument("Inkling fast tail experts");
    using Prep = nw::detail::PrepSmall<8>;
    const size_t nx = (size_t(m) * (nw::width / 4) + Prep::WG - 1) / Prep::WG, groups = nw::max_groups_for(m, 8);
    record(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> mask(nw::local_experts * 8, h);
        h.parallel_for(sycl::nd_range<1>((nx + 1) * Prep::WG, Prep::WG), Prep{{}, ids, x, m, ws, mask});
    }));
    auto gate = [&]<int T>() {
        using K = detail::TailGateUpK<T>;
        record(q.parallel_for(sycl::nd_range<2>({72, groups * K::TH}, {1, size_t(K::TH)}), K{{}, reinterpret_cast<const uint32_t*>(gu), gs, ws}));
    };
    auto down = [&]<int T>() {
        using K = detail::TailDownK<T>;
        record(q.parallel_for(sycl::nd_range<2>({groups, size_t(144 / K::NN) * K::TH}, {1, size_t(K::TH)}),
                              K{{}, reinterpret_cast<const uint32_t*>(dn), ws, slots}));
    };
    if (gt == GGML_Q5_K) gate.template operator()<GGML_Q5_K>();
    else if (gt == GGML_Q4_K) gate.template operator()<GGML_Q4_K>();
    else gate.template operator()<GGML_IQ4_XS>();
    if (dt == GGML_Q5_0) down.template operator()<GGML_Q5_0>();
    else down.template operator()<GGML_IQ4_NL>();
    record(q.parallel_for(sycl::nd_range<2>({size_t(m), size_t(nw::width / 32)}, {1, 1}),
                          nvfp4_dpas_m8::EsimdNvf4SlotReduceKernel{slots, ws.d_slot_pos, ids, route_weights, ds, out}));
}

inline bool control_supported(const depth_mix::CtlArgs& a) {
    using detail::aligned;
    if (!rows_ok(a.ntok) || !a.half || a.n != 2304 || a.nm < 1 || a.nm > 4 || !aligned(a.z, 16) || (a.ld && a.ld < 2304) || a.ld % 4) return false;
    for (int m = 0; m < a.nm; ++m)
        if (!aligned(a.down[m], 64) || !aligned(a.gain[m], 16) || !aligned(a.forget[m], 16) || !aligned(a.cur[m], 16) ||
            !aligned(a.msg[m], 16) || !aligned(a.y[m], 16)) return false;
    return true;
}
template <class Record>
inline void launch_control(sycl::queue& q, const depth_mix::CtlArgs& a, Record record) {
    using namespace detail;
    if (!control_supported(a) || !q.is_in_order()) throw std::invalid_argument("Inkling fast controllers");
    const size_t ld = a.ld ? a.ld : size_t(a.n);
    record(q.parallel_for(sycl::nd_range<1>(size_t(a.nm) * 4 * ((a.ntok + 7) / 8) * 32, 32), CtlDownK{{}, a, ld}));
    record(q.parallel_for(sycl::nd_range<1>(size_t(a.nm) * 144 * ((a.ntok + 7) / 8), 8), CtlOutK{{}, a, ld}));
}

#else  // B70_XE_LPG: no Xe2 XMX. Nothing is supported, so the graph keeps its lossless kernels.
inline constexpr bool supported = false;
inline bool dense_pays(const inkling_ops::ProjectionList&, int, bool) { return false; }
inline bool dense_supported(const inkling_ops::ProjectionList&, int, int, const inkling_ops::ProjectionTail& = {}) { return false; }
inline bool rows_supported(const uint8_t*, int, int, const float*, int, const float*) { return false; }
inline bool head_supported(const uint32_t*, int, int, const float*, int, const float*, const float*, size_t) { return false; }
inline bool tail_supported(int, int, int, const nvfp4_dpas_wide::Workspace&) { return false; }
inline bool control_supported(const depth_mix::CtlArgs&) { return false; }
[[noreturn]] inline void unavailable() { throw std::logic_error("Inkling wide fast kernels need Xe2 XMX"); }
template <class... A> inline void launch_dense(sycl::queue&, const inkling_ops::ProjectionList&, int, int, uint16_t*, size_t,
                                               const inkling_ops::ProjectionTail&, A&&...) { unavailable(); }
template <class... A> inline void launch_router(sycl::queue&, A&&...) { unavailable(); }
template <class... A> inline void launch_rows(sycl::queue&, A&&...) { unavailable(); }
template <class... A> inline void launch_head(sycl::queue&, A&&...) { unavailable(); }
template <class... A> inline void launch_tail(sycl::queue&, A&&...) { unavailable(); }
template <class... A> inline void launch_control(sycl::queue&, A&&...) { unavailable(); }
#endif
} // namespace b70::inkling_wide_fast
