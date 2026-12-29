#pragma once
// Raw-GGUF Q5_K/Q6_K small-M decode kernels. One launch per MoE layer or
// lm_head/shortlist projection; no repack, temporary storage, or atomics.
// MoE uses SLM for eight ordered expert epilogues per workgroup.
//
// Q6_K's 210-byte blocks alternate between 0 and 2 (mod 4) alignment. Vector
// loads therefore start at the preceding 4-byte boundary and realign in GRFs;
// the extra word stays inside the block (or its following scale plane).
// All expert reductions are IEEE FP32 in ascending k order.

#include "ggml_types.hpp"
#include "prof_hook.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace b70 {
namespace gguf_fast_detail {

namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;

// N uint32_t values from a 2-byte-aligned address without reading past the block.
// On 4-byte-aligned addresses (including every b=0 block and every even block's
// scales at blk+192), loads exactly N words; on 2-mod-4 addresses (odd 210-byte
// blocks, always >=210B past W and with >=2B trailing d inside the block),
// aligns back 2 bytes and shifts by 1 uint16_t.
template <int N>
SYCL_ESIMD_FUNCTION inline es::simd<uint32_t, N> load_u32_a2(const uint8_t* ptr) {
    constexpr auto a4 = es::properties{es::alignment<4>};
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    if ((addr & 2u) == 0u) {
        return es::block_load<uint32_t, N>(reinterpret_cast<const uint32_t*>(addr), a4);
    }
    const uint16_t* base = reinterpret_cast<const uint16_t*>(addr - 2u);
    es::simd<uint16_t, 2 * N + 2> raw = es::block_load<uint16_t, 2 * N + 2>(base, a4);
    es::simd<uint16_t, 2 * N> words = raw.template select<2 * N, 1>(1);
    return words.template bit_cast_view<uint32_t>();
}

SYCL_ESIMD_FUNCTION inline void q6k_decode(
    const uint8_t* blk, es::simd<float, 32> (&f)[2][4]
) {
    es::simd<uint32_t, 32> qlv = load_u32_a2<32>(blk);
    es::simd<uint32_t, 16> qhv = load_u32_a2<16>(blk + 128);
    es::simd<uint32_t, 4> scw = load_u32_a2<4>(blk + 192);
    const es::simd<int8_t, 16> scv = scw.bit_cast_view<int8_t>();
    const uint16_t du = static_cast<uint16_t>(blk[208]) | (static_cast<uint16_t>(blk[209]) << 8);
    const float d = static_cast<float>(sycl::bit_cast<sycl::half>(du));
    const es::simd<float, 16> scf = es::simd<float, 16>(scv) * d;
    auto qlb = qlv.bit_cast_view<uint8_t>();
    auto qhb = qhv.bit_cast_view<uint8_t>();

    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const es::simd<uint8_t, 32> l0 = qlb.template select<32, 1>(h * 64);
        const es::simd<uint8_t, 32> l1 = qlb.template select<32, 1>(h * 64 + 32);
        const es::simd<uint8_t, 32> hb = qhb.template select<32, 1>(h * 32);
        const int sb = h * 8;
        f[h][0] = es::simd<float, 32>(es::simd<int32_t, 32>(
            (l0 & uint8_t(0x0Fu)) | ((hb & uint8_t(0x03u)) << uint8_t(4))) - 32);
        f[h][1] = es::simd<float, 32>(es::simd<int32_t, 32>(
            (l1 & uint8_t(0x0Fu)) | (((hb >> uint8_t(2)) & uint8_t(0x03u)) << uint8_t(4))) - 32);
        f[h][2] = es::simd<float, 32>(es::simd<int32_t, 32>(
            (l0 >> uint8_t(4)) | (((hb >> uint8_t(4)) & uint8_t(0x03u)) << uint8_t(4))) - 32);
        f[h][3] = es::simd<float, 32>(es::simd<int32_t, 32>(
            (l1 >> uint8_t(4)) | (((hb >> uint8_t(6)) & uint8_t(0x03u)) << uint8_t(4))) - 32);
        f[h][0].template select<16, 1>(0)  *= float(scf[sb + 0]);
        f[h][0].template select<16, 1>(16) *= float(scf[sb + 1]);
        f[h][1].template select<16, 1>(0)  *= float(scf[sb + 2]);
        f[h][1].template select<16, 1>(16) *= float(scf[sb + 3]);
        f[h][2].template select<16, 1>(0)  *= float(scf[sb + 4]);
        f[h][2].template select<16, 1>(16) *= float(scf[sb + 5]);
        f[h][3].template select<16, 1>(0)  *= float(scf[sb + 6]);
        f[h][3].template select<16, 1>(16) *= float(scf[sb + 7]);
    }
}

SYCL_ESIMD_FUNCTION inline es::simd<float, 32> q6k_apply(
    const es::simd<float, 32> (&f)[4], const float* xm, es::simd<float, 32> r
) {
    constexpr auto a16 = es::properties{es::alignment<16>};
    const es::simd<float, 32> x0 = es::block_load<float, 32>(xm, a16);
    const es::simd<float, 32> x1 = es::block_load<float, 32>(xm + 32, a16);
    const es::simd<float, 32> x2 = es::block_load<float, 32>(xm + 64, a16);
    const es::simd<float, 32> x3 = es::block_load<float, 32>(xm + 96, a16);
    r = esx::fma(f[0], x0, r);
    r = esx::fma(f[1], x1, r);
    r = esx::fma(f[2], x2, r);
    return esx::fma(f[3], x3, r);
}

template <int O, int NX>
SYCL_ESIMD_FUNCTION inline es::simd<float, 32> q6k_apply_preloaded(
    const es::simd<float, 32> (&f)[4], const es::simd<float, 32> (&x)[NX], es::simd<float, 32> r
) {
    static_assert(O >= 0 && O + 4 <= NX);
    r = esx::fma(f[0], x[O + 0], r);
    r = esx::fma(f[1], x[O + 1], r);
    r = esx::fma(f[2], x[O + 2], r);
    return esx::fma(f[3], x[O + 3], r);
}

template <int B, int NX>
SYCL_ESIMD_FUNCTION inline void q6k_block_preloaded(
    const uint8_t* blk, const es::simd<float, 32> (&x)[NX], es::simd<float, 32> (&acc)[1]
) {
    static_assert(B >= 0 && B * 8 + 8 <= NX);
    es::simd<float, 32> f[2][4];
    q6k_decode(blk, f);
    acc[0] = q6k_apply_preloaded<B * 8, NX>(f[0], x, acc[0]);
    acc[0] = q6k_apply_preloaded<B * 8 + 4, NX>(f[1], x, acc[0]);
}

template <int M>
SYCL_ESIMD_FUNCTION inline void q6k_block(
    const uint8_t* blk, const float* X, int x_stride,
    es::simd<float, 32> (&acc)[M]
) {
    es::simd<float, 32> f[2][4];
    q6k_decode(blk, f);
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        es::simd<float, 32> r = acc[m];
        #pragma unroll
        for (int h = 0; h < 2; ++h)
            r = q6k_apply(f[h], X + h * 128 + m * x_stride, r);
        acc[m] = r;
    }
}

template <int M>
SYCL_ESIMD_FUNCTION inline void q5k_block(
    const uint8_t* blk, const float* X, int x_stride,
    es::simd<float, 32> (&acc)[M]
) {
    constexpr auto a16 = es::properties{es::alignment<16>};
    es::simd<uint32_t, 4> hdr = es::block_load<uint32_t, 4>(
        reinterpret_cast<const uint32_t*>(blk), a16);
    const uint32_t h0 = hdr[0], s0 = hdr[1], s1 = hdr[2], s2 = hdr[3];
    const float d = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(h0)));
    const float dmin = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(h0 >> 16)));
    es::simd<uint32_t, 8> qhw = es::block_load<uint32_t, 8>(
        reinterpret_cast<const uint32_t*>(blk + 16), a16);
    es::simd<uint32_t, 32> qsw = es::block_load<uint32_t, 32>(
        reinterpret_cast<const uint32_t*>(blk + 48), a16);
    auto qh = qhw.bit_cast_view<uint8_t>();
    auto qs = qsw.bit_cast_view<uint8_t>();

    #pragma unroll
    for (int grp = 0; grp < 4; ++grp) {
        uint32_t sc0, mn0, sc1, mn1;
        if (grp < 2) {
            const int sh = grp * 16;
            sc0 = (s0 >> sh) & 63u;
            mn0 = (s1 >> sh) & 63u;
            sc1 = (s0 >> (sh + 8)) & 63u;
            mn1 = (s1 >> (sh + 8)) & 63u;
        } else {
            const int sh = (grp - 2) * 16;
            const uint32_t b0 = (s2 >> sh) & 0xFFu;
            const uint32_t b1 = (s2 >> (sh + 8)) & 0xFFu;
            sc0 = (b0 & 0x0Fu) | (((s0 >> sh) & 0xC0u) >> 2);
            mn0 = (b0 >> 4) | (((s1 >> sh) & 0xC0u) >> 2);
            sc1 = (b1 & 0x0Fu) | (((s0 >> (sh + 8)) & 0xC0u) >> 2);
            mn1 = (b1 >> 4) | (((s1 >> (sh + 8)) & 0xC0u) >> 2);
        }
        const es::simd<uint8_t, 32> qv = qs.template select<32, 1>(grp * 32);
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            const int bit = grp * 2 + sub;
            es::simd<uint32_t, 32> hi =
                (es::simd<uint32_t, 32>(qh >> uint8_t(bit)) & 1u) << 4u;
            const es::simd<uint8_t, 32> nib = sub == 0 ? (qv & uint8_t(0x0Fu)) : (qv >> uint8_t(4));
            const es::simd<float, 32> qf = es::simd<float, 32>(
                es::simd<uint32_t, 32>(nib & uint8_t(0x0Fu)) | hi);
            const float ds = d * static_cast<float>(sub == 0 ? sc0 : sc1);
            const float dm = dmin * static_cast<float>(sub == 0 ? mn0 : mn1);
            const es::simd<float, 32> wf = qf * ds - dm;
            const float* xb = X + grp * 64 + sub * 32;
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                acc[m] = esx::fma(wf, es::block_load<float, 32>(xb + m * x_stride, a16), acc[m]);
            }
        }
    }
}

// MoE-down epilogue shared by the Q6_K/Q5_K kernels below (#135 K1). Thread k computes expert slot k's dots for
// the workgroup's 8 output rows and scatters them transposed into SLM (row r, slot k -> float index r * 8 + k),
// so after the barrier row r's 8 slot dots are contiguous. Every thread then owns one output row (k), loads its
// 8 dots with one SLM block load and the token's 8 ids/weights with one block load each, and reduces in the same
// ascending j order with the same fmaf chain (inactive slots skipped) as the former thread-0-only loop, so each
// output is bit-identical to it. 256 B SLM per workgroup, as before.
SYCL_ESIMD_FUNCTION inline void moe_down_store_dots_t(int k, const es::simd<float, 8>& dots) {
    const es::simd<uint32_t, 8> offs =
        (es::simd<uint32_t, 8>(0u, 8u) + static_cast<uint32_t>(k)) * static_cast<uint32_t>(sizeof(float));
    es::slm_scatter<float, 8>(offs, dots);
}

SYCL_ESIMD_FUNCTION inline void moe_down_row_epilogue(
    int k, int m, int idx0, int total_rows, const int32_t* ids, const float* wts,
    int exp_lo, int exp_hi, bool add_to_out, float* out
) {
    if (idx0 + k >= total_rows) return;
    const es::simd<float, 8> d = es::slm_block_load<float, 8>(static_cast<uint32_t>(k * 8) * sizeof(float));
    const es::simd<int32_t, 8> e = es::block_load<int32_t, 8>(ids + m * 8);
    const es::simd<float, 8> w = es::block_load<float, 8>(wts + m * 8);
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int ej = e[j];
        if (ej >= exp_lo && ej < exp_hi) {
            sum = __builtin_fmaf(w[j], d[j], sum);
        }
    }
    if (add_to_out) out[idx0 + k] += sum;
    else            out[idx0 + k]  = sum;
}

template <int NB>
struct MoeDownQ6KEsimdKernel {
    static_assert(NB == 1 || NB == 2);
    const uint8_t* W;
    const float* act;
    const int32_t* ids;
    const float* wts;
    float* out;
    size_t row_bytes, expert_bytes;
    int total_rows, E, exp_lo, exp_hi;
    bool add_to_out;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int R = 8;
        constexpr int NX = NB * 8;
        constexpr size_t ACT_STRIDE = static_cast<size_t>(NB) * 256u;
        es::slm_init(8u * R * sizeof(float));
        const int gid = static_cast<int>(it.get_global_id(0));
        const int idx0 = (gid >> 3) * R;
        const int k = static_cast<int>(it.get_local_id(0));
        if (idx0 >= total_rows) return;
        const int m = idx0 / E;
        const int row0 = idx0 - m * E;
        const int slot = m * 8 + k;
        const int eid = ids[slot];
        const bool active = eid >= exp_lo && eid < exp_hi;
        const float* a = act + static_cast<size_t>(slot) * ACT_STRIDE;
        const uint8_t* wr = W + static_cast<size_t>(active ? eid - exp_lo : 0) * expert_bytes
                          + static_cast<size_t>(row0) * row_bytes;
        es::simd<float, 32> x[NX];
        if (active) {
            #pragma unroll
            for (int i = 0; i < NX; ++i)
                x[i] = es::block_load<float, 32>(a + i * 32, es::properties{es::alignment<16>});
        }
        es::simd<float, R> dots = 0.0f;
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if (active) {
                es::simd<float, 32> acc[1] = {es::simd<float, 32>(0.0f)};
                q6k_block_preloaded<0, NX>(wr + static_cast<size_t>(r) * row_bytes, x, acc);
                if constexpr (NB == 2) {
                    q6k_block_preloaded<1, NX>(wr + static_cast<size_t>(r) * row_bytes + 210, x, acc);
                }
                dots[r] = es::reduce<float>(acc[0], std::plus<>{});
            }
        }
        moe_down_store_dots_t(k, dots);
        es::barrier();
        moe_down_row_epilogue(k, m, idx0, total_rows, ids, wts, exp_lo, exp_hi, add_to_out, out);
    }
};

template <int NB>
struct MoeDownQ5KEsimdKernel {
    static_assert(NB == 1 || NB == 2);
    const uint8_t* W;
    const float* act;
    const int32_t* ids;
    const float* wts;
    float* out;
    size_t row_bytes, expert_bytes;
    int total_rows, E, exp_lo, exp_hi;
    bool add_to_out;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr int R = 8;
        constexpr int FF = NB * 256;
        es::slm_init(8u * R * sizeof(float));
        const int gid = static_cast<int>(it.get_global_id(0));
        const int idx0 = (gid >> 3) * R;
        const int k = static_cast<int>(it.get_local_id(0));
        if (idx0 >= total_rows) return;
        const int m = idx0 / E;
        const int row0 = idx0 - m * E;
        const int slot = m * 8 + k;
        const int eid = ids[slot];
        const bool active = eid >= exp_lo && eid < exp_hi;
        const float* a = act + static_cast<size_t>(slot) * static_cast<size_t>(FF);
        const uint8_t* wr = W + static_cast<size_t>(active ? eid - exp_lo : 0) * expert_bytes
                          + static_cast<size_t>(row0) * row_bytes;
        es::simd<float, R> dots = 0.0f;
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            if (active) {
                es::simd<float, 32> acc[1] = {es::simd<float, 32>(0.0f)};
                q5k_block<1>(wr + static_cast<size_t>(r) * row_bytes, a, FF, acc);
                if constexpr (NB == 2) {
                    q5k_block<1>(wr + static_cast<size_t>(r) * row_bytes + 176, a + 256, FF, acc);
                }
                dots[r] = es::reduce<float>(acc[0], std::plus<>{});
            }
        }
        moe_down_store_dots_t(k, dots);
        es::barrier();
        moe_down_row_epilogue(k, m, idx0, total_rows, ids, wts, exp_lo, exp_hi, add_to_out, out);
    }
};

template <int M>
struct Q6KSmallMEsimdKernel {
    static_assert(M >= 1 && M <= 8);
    const uint8_t* W;
    const float* X;
    float* Y;
    const float* bias;
    size_t row_bytes;
    int N, K;
    bool add_to_y;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int row = static_cast<int>(it.get_global_id(0));
        if (row >= N) return;
        const uint8_t* wr = W + static_cast<size_t>(row) * row_bytes;
        es::simd<float, 32> acc[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) acc[m] = 0.0f;
        #pragma nounroll
        for (int b = 0; b < 8; ++b) q6k_block<M>(wr + b * 210, X + b * 256, K, acc);
        const float bv = bias ? bias[row] : 0.0f;
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const float tot = es::reduce<float>(acc[m], std::plus<>{}) + bv;
            const size_t idx = static_cast<size_t>(m) * static_cast<size_t>(N) + static_cast<size_t>(row);
            if (add_to_y) Y[idx] += tot;
            else          Y[idx]  = tot;
        }
    }
};

inline bool aligned_wx(const uint8_t* W, const float* X) {
    return (reinterpret_cast<uintptr_t>(W) & 15u) == 0u
        && (reinterpret_cast<uintptr_t>(X) & 15u) == 0u;
}

} // namespace gguf_fast_detail

// Returns false without launching when the shape/type/alignment is unsupported
// or the caller passes enabled = false (B70_GGUF_FAST_ESIMD=0). No handler dependencies are installed: this is safe
// for in-order queues and for callers that discard the optional event.
inline bool try_launch_gguf_moe_down_esimd(
    sycl::queue& q, uint32_t wtype,
    const uint8_t* W_down, const float* act_in,
    const int32_t* exp_ids, const float* exp_wts, float* out,
    int M, int top_k, int E, int FF_exp,
    bool add_to_out = false,
    int exp_lo = 0, int exp_hi = 1 << 30,
    sycl::event* out_ev = nullptr, bool enabled = true, ProfEmitFn emit = nullptr
) {
    using namespace gguf_fast_detail;
    if (!enabled || M < 1 || M > 8 || top_k != 8 || E <= 0 || (E % 8) != 0
        || (FF_exp != 256 && FF_exp != 512)
        || (wtype != GGML_Q5_K && wtype != GGML_Q6_K) || !W_down || !act_in || !exp_ids || !exp_wts || !out
        || exp_lo < 0 || exp_hi < exp_lo || !aligned_wx(W_down, act_in)) return false;
    // On EP>=2 shards with FF_exp==256 (e.g. 4x GGUF: exp_hi-exp_lo==128, ~4/8 active threads),
    // half the 8-thread ESIMD workgroup idles at the barrier while scalar skips inactive experts
    // tightly (380 vs 306 GB/s). Keep ESIMD on full-expert FF=256 (2x GGUF +7.2%) and FF=512 (1x).
    if (FF_exp == 256 && (exp_hi - exp_lo) < 256) return false;
    if (static_cast<int64_t>(M) * static_cast<int64_t>(E) > std::numeric_limits<int>::max()) return false;

    constexpr int WG = 8;
    const int total_rows = M * E;
    const size_t glob = static_cast<size_t>(total_rows / 8) * WG;
    const size_t rb = ggml_row_bytes(wtype, FF_exp);
    const size_t eb = rb * static_cast<size_t>(E);
    sycl::event ev;
    if (wtype == GGML_Q6_K) {
        if (FF_exp == 256) {
            ev = q.parallel_for(sycl::nd_range<1>(glob, WG),
                MoeDownQ6KEsimdKernel<1>{W_down, act_in, exp_ids, exp_wts, out, rb, eb,
                                         total_rows, E, exp_lo, exp_hi, add_to_out});
        } else {
            ev = q.parallel_for(sycl::nd_range<1>(glob, WG),
                MoeDownQ6KEsimdKernel<2>{W_down, act_in, exp_ids, exp_wts, out, rb, eb,
                                         total_rows, E, exp_lo, exp_hi, add_to_out});
        }
    } else {
        if (FF_exp == 256) {
            ev = q.parallel_for(sycl::nd_range<1>(glob, WG),
                MoeDownQ5KEsimdKernel<1>{W_down, act_in, exp_ids, exp_wts, out, rb, eb,
                                         total_rows, E, exp_lo, exp_hi, add_to_out});
        } else {
            ev = q.parallel_for(sycl::nd_range<1>(glob, WG),
                MoeDownQ5KEsimdKernel<2>{W_down, act_in, exp_ids, exp_wts, out, rb, eb,
                                         total_rows, E, exp_lo, exp_hi, add_to_out});
        }
    }
    if (emit) emit(ev);
    if (out_ev) *out_ev = ev;
    return true;
}

inline bool try_launch_q6k_esimd_small_m(
    sycl::queue& q,
    const uint8_t* W, const float* X, float* Y,
    int N, int K, int M,
    const float* bias = nullptr, bool add_to_y = false,
    sycl::event* out_ev = nullptr, bool enabled = true, ProfEmitFn emit = nullptr
) {
    using namespace gguf_fast_detail;
    if (!enabled || K != 2048 || M < 1 || M > 8
        || !(N >= 16384 || N == 320)
        || !W || !X || !Y || !aligned_wx(W, X)) return false;

    constexpr int WG = 8;
    const size_t glob = ((static_cast<size_t>(N) + static_cast<size_t>(WG) - 1u) / static_cast<size_t>(WG)) * static_cast<size_t>(WG);
    const size_t rb = ggml_row_bytes(GGML_Q6_K, K);
    auto run = [&](auto mt) {
        constexpr int MC = decltype(mt)::value;
        return q.parallel_for(sycl::nd_range<1>(glob, WG),
            Q6KSmallMEsimdKernel<MC>{W, X, Y, bias, rb, N, K, add_to_y});
    };
    sycl::event ev;
    switch (M) {
        case 1: ev = run(std::integral_constant<int, 1>{}); break;
        case 2: ev = run(std::integral_constant<int, 2>{}); break;
        case 3: ev = run(std::integral_constant<int, 3>{}); break;
        case 4: ev = run(std::integral_constant<int, 4>{}); break;
        case 5: ev = run(std::integral_constant<int, 5>{}); break;
        case 6: ev = run(std::integral_constant<int, 6>{}); break;
        case 7: ev = run(std::integral_constant<int, 7>{}); break;
        default: ev = run(std::integral_constant<int, 8>{}); break;
    }
    if (emit) emit(ev);
    if (out_ev) *out_ev = ev;
    return true;
}

} // namespace b70
