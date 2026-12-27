#pragma once
#include <cstdint>
#include <limits>
#include <type_traits>
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
#include "../quant/xe2_dsv41_mxfp4.hpp"   // fast_exp_spmd: sycl::exp of the SPMD kernels on every float (es::exp is not)
#endif
// Wave-44A: Lossless MLA V4 for DeepSeek-V4.1, bit for bit Dsv41LosslessMlaH16V3Kernel (xe2_dsv41_lossless_mla_fast.hpp).
// Include after that header. Compile with -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div.
//
// V3 reads and converts every key once per head in pass 1 and broadcasts every weight with a sub-group shuffle in pass 2.
// Here an ESIMD thread keeps a register tile of 8 heads x 8 keys (pass 1) or 8 heads x 32 dimensions (pass 2): one FP16
// load and conversion serves eight heads, the weight of a key is a scalar source region, and a work-group has 2 barriers.
// The order of every rounding is that of V3:
//   dot    lane l of 16 sums q[l + 16 t] * k[l + 16 t] over t = 0 .. 31 from +0.0f, then the 8-4-2-1 tree of sum16
//   sum    block g: (w[g] + w[g + 16]) + w[g + 32] per lane, sum16 over lanes, sum16 over g, then the sink
//   out    acc += w[j] * k[j] over increasing j from +0.0f, times 1 / sum, then the de-RoPE of the last 64 dimensions
// Products and sums are separate instructions (inline vISA): VC contracts them into mad even under -ffp-contract=off.

namespace b70::dsv41_attn {

// The shapes V3 serves in the graph. Any other goes to the reference kernel behind it.
constexpr bool select_lossless_mla_v4(int M, int ratio, int k_sel) noexcept {
    return M >= 16 && M <= 512 && ratio >= 0 && ratio <= 2 && k_sel >= 0 && k_sel <= 512;
}

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
namespace detail::mla_v4 {
namespace es = sycl::ext::intel::esimd;

using V16 = es::simd<float, 16>;
using H16 = es::simd<sycl::half, 16>;

// One FP32 product, rounded once. b may be FP16: the mixed-mode multiplication widens it exactly, denormals included.
template <class A, class B>
ESIMD_INLINE V16 mul_rounded(A a, B b) SYCL_ESIMD_FUNCTION {
#ifdef __SYCL_DEVICE_ONLY__
    V16 r;
    if constexpr (std::is_same_v<A, float>) asm("mul (M1, 16) %0 %1 %2" : "=rw"(r.data_ref()) : "rw"(a), "rw"(b.data()));
    else asm("mul (M1, 16) %0 %1 %2" : "=rw"(r.data_ref()) : "rw"(a.data()), "rw"(b.data()));
    return r;
#else
    return V16(a) * V16(b);
#endif
}

inline constexpr int kH = 8, kThreads = 16, kMaxKeys = kSwa + kTopK, kBlk = kMaxKeys / 16;
// Products issued before their sums. Card 4, 640 keys: 1 -> 1.28x of V3, 2 -> 1.37x, 4 -> 1.38x, 8 -> 1.35x.
inline constexpr int kAhead = 4;
static_assert(kHeads % kH == 0 && kHeadDim == 512 && kMaxKeys == 640 && kRopeDim == 64, "geometry");

// cos / sin of the last 64 dimensions as V3 computes them. ESIMD has no bit-exact sycl::cos. Each half waits in the
// output of the one thread that reads it and stores there afterwards: no scratch buffer and no barrier.
struct RopeRowKernel {
    float* out;
    Rope rope;
    int pos0;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const int m = int(it.get_group(0)), pair = int(it.get_local_linear_id());
        const float theta = rope.angle(pos0 + m, pair);
        const float c = sycl::cos(theta) * rope.magnitude, s = -sycl::sin(theta) * rope.magnitude;
        for (int g = 0; g < kHeads / kH; ++g) {
            float* row = out + (size_t(m) * kHeads + size_t(g) * kH) * kHeadDim;
            const int at = kHeadDim - kRopeDim + pair + (pair & 16);   // c of 16 pairs, s of 16 pairs, twice
            row[at] = c;
            row[at + 16] = s;
        }
    }
};

// One work-group: one token, eight heads, 16 threads.
struct Kernel {
    static constexpr uint32_t W_BYTES = kBlk * kH * 16 * sizeof(float);   // [block of 16 keys][head][key]
    static constexpr uint32_t TOP = W_BYTES, SUB = TOP + kThreads * kH * 4;  // [thread][head] maxima, [head][16] partial sums
    static constexpr uint32_t SINK = SUB + kH * 64, KEY = SINK + 64;         // exp of the sink per head, row code of every key
    static constexpr uint32_t SLM_BYTES = KEY + kMaxKeys * 4;
    static_assert(SLM_BYTES <= 24576, "four work-groups and their SLM share an Xe core");

    const float* q_rot;
    const sycl::half* scratch;
    const float* sinks;
    const sycl::half* comp_rows;
    const int32_t* topk;
    float* out;
    int selected, pos0, M, ratio, prev;
    float scale;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    // ESIMD flushes denormals unless asked. The attribute behind fp_control: oneAPI 2026.3 refuses the property here.
    [[__sycl_detail__::add_ir_attributes_function(
        "sycl-floating-point-control",
        sycl::ext::intel::experimental::fp_mode::round_to_nearest | sycl::ext::intel::experimental::fp_mode::denorm_allow)]]
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using hf = sycl::half;
        constexpr auto cached = es::properties{es::alignment<4>, es::cache_hint_L1<es::cache_hint::cached>,
                                               es::cache_hint_L2<es::cache_hint::cached>};
        es::slm_init<SLM_BYTES>();
        const int group = int(it.get_group(0)), tid = int(it.get_local_linear_id());
        const int m = group / (kHeads / kH), h0 = (group % (kHeads / kH)) * kH;
        const int pos = pos0 + m;
        const int visible = ratio ? (pos + 1) / ratio : 0;
        const int len = pos + 1 < kSwa ? pos + 1 : kSwa, count = len + selected;
        const int nblk = (count + 15) >> 4;
        const uint64_t raw = reinterpret_cast<uint64_t>(scratch + size_t(prev + m + 1 - len) * kHeadDim);
        const uint64_t comp = reinterpret_cast<uint64_t>(comp_rows);
        const int32_t* ids = topk + size_t(m) * selected;
        const float* q = q_rot + (size_t(m) * kHeads + h0) * kHeadDim;

        // Row codes of the 16 keys of block k: raw row j -> 2 j, compressed row i -> 2 i + 1, no such key -> -1.
        const auto codes = [&](int k) SYCL_ESIMD_FUNCTION {
            const es::simd<int, 16> l(0, 1), j = l + 16 * k;
            es::simd<int, 16> c = j * 2;
            c.merge(es::simd<int, 16>(-1), j >= len);
            if (selected && 16 * k + 16 > len && 16 * k < count) {
                const es::simd_mask<16> sel = (j >= len) & (j < count);
                const es::simd<uint32_t, 16> off = es::simd<uint32_t, 16>((j - len) * 4);
                const es::simd<int, 16> id = es::gather<int, 16>(ids, off, sel, es::simd<int, 16>(-1));
                const es::simd_mask<16> ok_id = sel & (id >= 0) & (id < visible);
                const es::simd<int, 16> id_max(visible > 0 ? visible - 1 : 0);
                const es::simd<int, 16> safe_id = es::max<int>(es::min<int>(id, id_max), es::simd<int, 16>(0));
                c.merge(safe_id * 2 + 1, ok_id);
            }
            return c;
        };
        // A key that does not exist reads raw row 0, as in V3.
        const auto address = [&]<int N>(es::simd<int, N> c) SYCL_ESIMD_FUNCTION {
            const es::simd<uint32_t, N> nonneg = es::simd<uint32_t, N>(es::max<int>(c, es::simd<int, N>(0)));
            es::simd<uint64_t, N> at = es::simd<uint64_t, N>(nonneg >> 1) * uint64_t(kCompRowHalfs * 2) + comp;
            at.merge(es::simd<uint64_t, N>(nonneg) * uint64_t(kHeadDim) + raw, ((c & 1) == 0) | (c < 0));
            return at;
        };

        es::simd<float, kH> top = neg_inf;
        // Pass 1: eight heads x eight keys. acc[h][r] holds the 16 lanes of one dot.
        for (int kb = tid; kb < 2 * nblk; kb += kThreads) {
            es::simd<int, 16> code16 = codes(kb >> 1);
            es::simd<int, 8> code = code16.select<8, 1>(0);
            if (kb & 1) code = code16.select<8, 1>(8);
            es::slm_block_store<int, 8>(KEY + kb * 32, code, es::overaligned_tag<16>{});
            es::simd<uint64_t, 8> addr = address(code);
            const es::simd_mask<8> ok = code >= 0;
            const uint32_t w_at = uint32_t(kb >> 1) * (kH * 64) + (kb & 1) * 32;
            es::simd<float, 8> sc[kH];
            if (ok.any()) {
                V16 acc[kH][8];
#pragma unroll
                for (int h = 0; h < kH; ++h)
#pragma unroll
                    for (int r = 0; r < 8; ++r) acc[h][r] = 0.0f;
#pragma unroll 1
                for (int d = 0; d < kHeadDim; d += 32) {
                    es::simd<hf, 32> k[8];
#pragma unroll
                    for (int r = 0; r < 8; ++r)
                        k[r].template bit_cast_view<uint32_t>() =
                            es::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(uint64_t(addr[r]) + 2u * d), cached);
                    es::simd<float, 32> qv[kH];
#pragma unroll
                    for (int h = 0; h < kH; ++h) qv[h] = es::block_load<float, 32>(q + size_t(h) * kHeadDim + d, cached);
#pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        H16 kv[8];
#pragma unroll
                        for (int r = 0; r < 8; ++r) kv[r] = k[r].template select<16, 1>(16 * s);
#pragma unroll
                        for (int h = 0; h < kH; ++h) {
                            const V16 qs = qv[h].template select<16, 1>(16 * s);
#pragma unroll
                            for (int r = 0; r < 8; r += kAhead) {
                                V16 p[kAhead];
#pragma unroll
                                for (int i = 0; i < kAhead; ++i) p[i] = mul_rounded(qs, kv[r + i]);
#pragma unroll
                                for (int i = 0; i < kAhead; ++i) acc[h][r + i] = acc[h][r + i] + p[i];
                            }
                        }
                    }
                }
#pragma unroll
                for (int h = 0; h < kH; ++h) {
#pragma unroll
                    for (int r = 0; r < 8; ++r) sc[h][r] = esimd_sum16(acc[h][r]);
                    sc[h] = sc[h] * scale + 0.0f;
                    sc[h].merge(es::simd<float, 8>(neg_inf), code < 0);
                    top.select<1, 1>(h) = es::max<float>(float(top[h]), es::hmax<float>(sc[h]));
                }
            } else {
#pragma unroll
                for (int h = 0; h < kH; ++h) sc[h] = neg_inf;
            }
#pragma unroll
            for (int h = 0; h < kH; ++h) es::slm_block_store<float, 8>(w_at + h * 64, sc[h], es::overaligned_tag<16>{});
        }
        es::slm_block_store<float, kH>(TOP + tid * kH * 4, top, es::overaligned_tag<16>{});
        es::barrier();

        // Softmax: two threads per head, one for the even and one for the odd blocks.
        {
            const int h = tid & (kH - 1), par = tid >> 3;
            const float sink = es::block_load<float, 1>(sinks + h0 + h)[0];
            es::simd<float, 128> tops = es::slm_block_load<float, 128>(TOP, es::overaligned_tag<16>{});
            es::simd<float, 16> mine = tops.select<16, kH>(h);
            const float head_max = es::max<float>(sink, es::hmax<float>(mine));
            const uint32_t at = h * 64;
#pragma unroll 1
            for (int g4 = 0; g4 < 8; g4 += 4) {
                es::simd<float, 64> s = 0.0f;
#pragma unroll 1
                for (int i = g4; 2 * i + par < nblk; i += 8) {
                    es::simd<float, 64> w;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int blk = 2 * (i + e) + par;
                        w.select<16, 1>(16 * e) =
                            blk < nblk ? es::slm_block_load<float, 16>(at + blk * (kH * 64), es::overaligned_tag<16>{})
                                       : V16(neg_inf);
                    }
                    w = dsv41_mxfp4::detail::fast_exp_spmd<64>(es::simd<float, 64>(w - head_max));
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const int blk = 2 * (i + e) + par;
                        if (blk < nblk) {
                            es::slm_block_store<float, 16>(at + blk * (kH * 64), w.select<16, 1>(16 * e), es::overaligned_tag<16>{});
                        } else {
                            w.select<16, 1>(16 * e) = V16(0.0f);
                        }
                    }
                    s = s + w;
                }
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    es::slm_block_store<float, 1>(SUB + at + (2 * (g4 + e) + par) * 4,
                                                  es::simd<float, 1>(esimd_sum16(s.select<16, 1>(16 * e))),
                                                  es::properties{es::alignment<4>});
            }
            if (par == 0)
                es::slm_block_store<float, 1>(SINK + h * 4,
                                              dsv41_mxfp4::detail::fast_exp_spmd<1>(es::simd<float, 1>(sink - head_max)),
                                              es::properties{es::alignment<4>});
        }
        es::barrier();

        // Pass 2: 32 dimensions of eight heads, over increasing keys.
        const int D = 32 * tid;
        V16 acc[kH][2];
#pragma unroll
        for (int h = 0; h < kH; ++h) acc[h][0] = 0.0f, acc[h][1] = 0.0f;
        // The next block is loaded before the products of this one. A key that does not exist has weight 0 and leaves
        // every sum as it is: a block without keys is skipped.
        struct Block { es::simd<hf, 32 * 16> k; es::simd<float, 128> w; bool live; };
        const auto load = [&](int b, Block& t) SYCL_ESIMD_FUNCTION {
            const es::simd<int, 16> code = es::slm_block_load<int, 16>(KEY + b * 64, es::overaligned_tag<16>{});
            t.live = (code >= 0).any();
            if (!t.live) return;
            es::simd<uint64_t, 16> addr = address(code) + uint64_t(2 * D);
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                if (code[r] < 0)
                    t.k.template select<32, 1>(32 * r) = hf(0.0f);
                else
                    t.k.template select<32, 1>(32 * r).template bit_cast_view<uint32_t>() =
                        es::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(uint64_t(addr[r])), cached);
            }
            t.w = es::slm_block_load<float, 128>(b * (kH * 64), es::overaligned_tag<16>{});
        };
        const auto add = [&](Block& t) SYCL_ESIMD_FUNCTION {
            if (!t.live) return;
#pragma unroll
            for (int r = 0; r < 16; ++r) {
                const H16 lo = t.k.template select<16, 1>(32 * r), hi = t.k.template select<16, 1>(32 * r + 16);
#pragma unroll
                for (int h = 0; h < kH; h += kAhead / 2) {
                    V16 p[kAhead];
#pragma unroll
                    for (int i = 0; i < kAhead / 2; ++i) {
                        const float w = t.w[(h + i) * 16 + r];
                        p[2 * i] = mul_rounded(w, lo);
                        p[2 * i + 1] = mul_rounded(w, hi);
                    }
#pragma unroll
                    for (int i = 0; i < kAhead / 2; ++i) {
                        acc[h + i][0] = acc[h + i][0] + p[2 * i];
                        acc[h + i][1] = acc[h + i][1] + p[2 * i + 1];
                    }
                }
            }
        };
        Block t[2];
        load(0, t[0]);
#pragma unroll 1
        for (int b = 0; b < nblk; b += 2) {
            if (b + 1 < nblk) load(b + 1, t[1]);
            add(t[0]);
            if (b + 1 >= nblk) break;
            if (b + 2 < nblk) load(b + 2, t[0]);
            add(t[1]);
        }

        es::simd<float, 128> sub = es::slm_block_load<float, 128>(SUB, es::overaligned_tag<16>{});
        es::simd<float, kH> inv = es::slm_block_load<float, kH>(SINK, es::overaligned_tag<16>{});
#pragma unroll
        for (int h = 0; h < kH; ++h) inv.select<1, 1>(h) = esimd_sum16(sub.select<16, 1>(16 * h)) + float(inv[h]);
        inv = es::div_ieee(es::simd<float, kH>(1.0f), inv);
        // Sums start at +0.0f and never are -0.0f. What is stored may be: V3 stores the -0.0f that a product or the de-RoPE
        // makes of a zero, so "+ 0.0f" here would change its bits.
        float* dst = out + (size_t(m) * kHeads + h0) * kHeadDim;
        const bool turn = D >= kHeadDim - kRopeDim;
        V16 c = 0.0f, s = 0.0f;
        if (turn) {
            c = es::block_load<float, 16>(dst + D);
            s = es::block_load<float, 16>(dst + D + 16);
        }
#pragma unroll
        for (int h = 0; h < kH; ++h) {
            es::simd<float, 32> v;
            v.select<16, 1>(0) = acc[h][0] * float(inv[h]);
            v.select<16, 1>(16) = acc[h][1] * float(inv[h]);
            if (turn) {
                const V16 x = v.select<16, 2>(0), y = v.select<16, 2>(1);
                v.select<16, 2>(0) = mul_rounded(x, c) - mul_rounded(y, s);
                v.select<16, 2>(1) = mul_rounded(x, s) + mul_rounded(y, c);
            }
            es::block_store<float, 32>(dst + size_t(h) * kHeadDim + D, v);
        }
    }
};

inline sycl::event submit(sycl::queue& q, const Kernel& k) {
    return q.parallel_for(sycl::nd_range<1>{size_t(k.M) * (kHeads / kH) * kThreads, kThreads}, k);
}

inline void launch(sycl::queue& q, RawWindowCache& raw_cache, const float* q_rot_dev, const float* kv_rot_dev,
                   const float* attn_sinks_dev, const sycl::half* comp_rows_f16, const int32_t* topk_sorted_dev, int k_sel,
                   int pos0, int M, int ratio, sycl::half* scratch_win_f16, float* attn_derope_out_dev) {
    const int selected = ratio ? k_sel : 0, prev = std::min(pos0, kSwa - 1);
    const size_t stage_n = (size_t(prev) + M) * kHeadDim;
    q.parallel_for(sycl::nd_range<1>{((stage_n + 3) / 4 + 255) / 256 * 256, 256},
                   Dsv41LosslessMlaStageWindowKernel{raw_cache.ring_f16, kv_rot_dev, scratch_win_f16, stage_n, pos0, prev});
    q.parallel_for(sycl::nd_range<1>{size_t(M) * 32, 32}, RopeRowKernel{attn_derope_out_dev, resolve_rope(ratio), pos0});
    const float scale = 1.0f / std::sqrt(float(kHeadDim));
    submit(q, Kernel{q_rot_dev, scratch_win_f16, attn_sinks_dev, comp_rows_f16, topk_sorted_dev, attn_derope_out_dev,
                     selected, pos0, M, ratio, prev, scale});
    const int retained = std::min(M, kSwa);
    const size_t ring_n = size_t(retained) * kHeadDim;
    q.parallel_for(sycl::nd_range<1>{((ring_n + 3) / 4 + 255) / 256 * 256, 256},
                   Dsv41LosslessMlaUpdateRingKernel{raw_cache.ring_f16, scratch_win_f16, ring_n, pos0, prev, M - retained});
}

} // namespace detail::mla_v4

// attend_and_update_window_tiled with V4 in every tile. False, with nothing submitted, for a shape or an alignment it does
// not take: the caller then runs attend_and_update_window_tiled, V3 included.
inline bool try_attend_and_update_window_tiled_v4(
    sycl::queue& q, RawWindowCache& cache, const float* queries, const float* kv, const float* sinks,
    const sycl::half* comp, const int32_t* selected, int ks, int pos0, int M, int ratio, sycl::half* scratch, float* output) {
    if (M < 1 || M > dsv41_prompt_tiles::kMaxRows || !select_lossless_mla_v4(std::min(M, dsv41_prompt_tiles::kTileRows), ratio, ks))
        return false;
    const auto low = [](const void* p) { return reinterpret_cast<uintptr_t>(p) & 63u; };
    if (low(queries) || low(scratch) || low(output) || (ratio && ks && low(comp))) return false;   // no split cache lines
    detail::ordered(q);
    const auto end = detail::end_pos(pos0, M);
    const size_t n = size_t(M) * kHeads * kHeadDim;
    const int sel = ratio ? ks : 0, span = sel ? end / ratio : 0;
    detail::check_buffers({{cache.ring_f16, kSwa * kHeadDim}, {scratch, (size_t(M) + kSwa) * kHeadDim}, {output, n}},
                          {{queries, n}, {kv, size_t(M) * kHeadDim}, {sinks, kHeads},
                           {comp, size_t(span) * kCompRowHalfs}, {selected, size_t(M) * sel}});
    return dsv41_prompt_tiles::submit(M, [&](int off, int rows) {
        const size_t start = size_t(off) * kHeads * kHeadDim;
        detail::mla_v4::launch(q, cache, queries + start, kv + size_t(off) * kHeadDim, sinks, comp,
                               sel ? selected + size_t(off) * ks : nullptr, ks, pos0 + off, rows, ratio, scratch, output + start);
        return true;
    });
}
#endif
} // namespace b70::dsv41_attn
