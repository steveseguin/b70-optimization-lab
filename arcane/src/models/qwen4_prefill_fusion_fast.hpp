#pragma once
// Wave-26I: four fused launches for the flat Qwen4 prefill on one card (Balanced / Speed, TP=1, M >= 64).
//
//   Conv    GDN conv1d + SiLU + head L2 norm. A thread owns one 128-column head x R rows and slides over the rows, so
//           each input row is read once (plus three rows per tile) instead of four times, without SLM or barriers.
//   Router  cur -> 256 logits -> softmax -> normalized top-k in one work-group per row tile. The logits never leave
//           SLM. While it stages cur it also sums cur . w_gate, so the shared-expert sigmoid costs no extra read.
//   Down    p_out += sig * (act . down^T), for Q8_0_P and XeBit4 weights. No [M, E] temporary.
//   BetaG   GDN beta = sigmoid(b), g = softplus(a + dt) * ssm_a from cur in one launch.
//
// Not bit-identical to the former path: K is summed in another grouping, ESIMD fuses multiply-add, and es::exp is not
// sycl::exp. The accumulators, the softmax, the convolution and the residual stay FP32.
// Launchers take raw pointers and return the last event; the caller checks the shapes and the 64-byte alignment.
// Wave-26W: Conv also reads the projection as FP16 (T = half); the convolution itself stays FP32.
// B70_QWEN4_PREFILL_FUSE_FAST=0 restores the former paths; B70_QWEN4_PF_{CONV1D,ROUTER,BA,SHEXP} do so one by one.
#include "qwen4_q8p_prefill_fast.hpp"
#include "qwen4_wide_fast.hpp"

#ifndef B70_XE_LPG
namespace b70::qwen4_pf {

namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using hf = sycl::half;
using bf = sycl::ext::oneapi::bfloat16;

inline constexpr int kMinRows = 64, kE = 2048, kExperts = 256, kHeads = 32, kSff = 512;
inline constexpr auto kAl64 = es::properties{es::alignment<64>};

// ---------------------------------------------------------------------------------------------------------------------
// Same recurrence as Conv1dSiluL2NormSplitPrefillKernel<128>. Reads conv_state only; ConvState writes it afterwards.
template <int R, class T = float>
struct Conv {
    static_assert(R % 4 == 0);
    static constexpr int S = 128;
    const T* x;
    const float *w, *st;
    float *q, *k, *v;
    int stride, M, hk, hv;
    float eps;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return qwen4_hc::grf128(); }

    SYCL_ESIMD_FUNCTION es::simd<float, S> row(int m, int c) const {
        return es::simd<float, S>(es::block_load<T, S>(x + static_cast<size_t>(m) * stride + c, kAl64));
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int h = static_cast<int>(it.get_global_id(1)), m0 = static_cast<int>(it.get_global_id(0)) * R, c = h * S;
        if (m0 >= M || h >= 2 * hk + hv) return;
        es::simd<float, S> w0, w1, w2, w3;
        #pragma unroll 1
        for (int i = 0; i < S; i += 32) {
            es::simd<float, 128> t = es::block_load<float, 128>(w + static_cast<size_t>(c + i) * 4, kAl64);
            w0.template select<32, 1>(i) = t.template select<32, 4>(0);
            w1.template select<32, 1>(i) = t.template select<32, 4>(1);
            w2.template select<32, 1>(i) = t.template select<32, 4>(2);
            w3.template select<32, 1>(i) = t.template select<32, 4>(3);
        }
        // Row m lives in s[m & 3]; m0 is a multiple of 4, so every index below is a constant.
        es::simd<float, S> s[4];
        if (m0 == 0) {
            #pragma unroll 1
            for (int i = 0; i < S; i += 32) {
                es::simd<float, 96> t;
                t.template select<64, 1>(0)  = es::block_load<float, 64>(st + static_cast<size_t>(c + i) * 3);
                t.template select<32, 1>(64) = es::block_load<float, 32>(st + static_cast<size_t>(c + i) * 3 + 64);
                s[1].template select<32, 1>(i) = t.template select<32, 3>(0);
                s[2].template select<32, 1>(i) = t.template select<32, 3>(1);
                s[3].template select<32, 1>(i) = t.template select<32, 3>(2);
            }
        } else {
            s[1] = row(m0 - 3, c);
            s[2] = row(m0 - 2, c);
            s[3] = row(m0 - 1, c);
        }
        const bool norm = h < 2 * hk;
        const int width = (norm ? hk : hv) * S;
        float* out = (h < hk ? q : norm ? k : v) + c - (h < hk ? 0 : norm ? hk : 2 * hk) * S;
        #pragma unroll 1
        for (int b = 0; b < R; b += 4) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int m = m0 + b + j;
                if (m >= M) return;
                s[j] = row(m, c);
                const es::simd<float, S> y = s[(j + 1) & 3] * w0 + s[(j + 2) & 3] * w1 + s[(j + 3) & 3] * w2 + s[j] * w3;
                es::simd<float, S> act = y / (1.0f + es::exp(es::simd<float, S>(-y)));
                if (norm) {
                    const float sum = es::reduce<float>(es::simd<float, S>(act * act), std::plus<>());
                    act *= float(es::rsqrt(es::simd<float, 1>(sum + eps))[0]);
                }
                es::block_store<float, S>(out + static_cast<size_t>(m) * width, act, kAl64);
            }
        }
    }
};

// conv_state[c] = the last three input rows. A separate launch: row tile 0 of Conv reads the old state.
template <class T>
struct ConvState {
    const T* x;
    float* st;
    int stride, M, dim;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return qwen4_hc::grf128(); }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int c = static_cast<int>(it.get_global_id(0)) * 64;
        if (c >= dim) return;
        es::simd<float, 192> t;
        #pragma unroll
        for (int i = 0; i < 3; ++i) {
            if constexpr (std::is_same_v<T, float>)
                t.template select<64, 3>(i) = es::block_load<float, 64>(x + static_cast<size_t>(M - 3 + i) * stride + c, kAl64);
            else
                t.template select<64, 3>(i) = es::simd<float, 64>(es::block_load<T, 64>(x + static_cast<size_t>(M - 3 + i) * stride + c, kAl64));
        }
        #pragma unroll
        for (int i = 0; i < 3; ++i)
            es::block_store<float, 64>(st + static_cast<size_t>(c) * 3 + i * 64, es::simd<float, 64>(t.template select<64, 1>(i * 64)));
    }
};

// `emit` gets the first event.
template <int R = 8, class T = float, class Emit>
inline sycl::event launch_conv(sycl::queue& q, const Conv<R, T>& k, float* conv_state, Emit&& emit) {
    const size_t rows = static_cast<size_t>((k.M + R - 1) / R), heads = static_cast<size_t>(2 * k.hk + k.hv);
    emit(q.parallel_for(sycl::nd_range<2>({rows, (heads + 7) / 8 * 8}, {1, 8}), k));
    const int dim = static_cast<int>(heads) * Conv<R, T>::S;
    return q.parallel_for(sycl::nd_range<1>((dim / 64 + 7) / 8 * 8, 8), ConvState<T>{k.x, conv_state, k.stride, k.M, dim});
}

// ---------------------------------------------------------------------------------------------------------------------
// 8 x 16 tiles of cur [M, 2048]; rows from M on read as zero.
SYCL_ESIMD_FUNCTION inline es::simd<float, 128> load_f32(const float* x, int M, int m, int k) {
    constexpr unsigned p = kE * 4 - 1u;
    return esx::lsc_load_2d<float, 16, 8, 1, false, false>(x, p, static_cast<unsigned>(M) - 1u, p, k, m);
}
SYCL_ESIMD_FUNCTION inline es::simd<hf, 128> load_f16(const hf* x, int M, int m, int k) {
    constexpr unsigned p = kE * 2 - 1u;
    return esx::lsc_load_2d<hf, 16, 8, 1, false, false>(x, p, static_cast<unsigned>(M) - 1u, p, k, m);
}

// ---------------------------------------------------------------------------------------------------------------------
// ids, wts [M, TOPK] = the largest softmax probabilities of cur [M, 2048] . W^T [256, 2048] (BF16), renormalized; ties
// go to the lower expert. sig [M] = sigmoid(cur . w_gate) when w_gate is not null.
//
// cur is split into two BF16 parts (hi + lo) like launch_xmx_split_x<2>, so the logits are as accurate as before: on 2048
// Gaussian rows the experts and their order equal an FP64 router. FP16(cur) is 1.3x faster but changes 1 row in 700.
//
// A work-group owns 8 MT rows x all experts: KS teams of 16 threads, a team per 1 / KS of K, a thread per 16 experts. A
// team copies KB columns of cur at a time into SLM, two buffers in turn. The K parts meet pairwise in SLM. Every core
// streams the whole 1 MB of weights per row tile, so few rows cannot win: see kRouterMinRows.
template <int MT, int KS, int KB, int TOPK>
struct Router {
    static constexpr int NT = 16, WG = NT * KS, ROWS = MT * 8, PARTS = 2, UNITS = MT * (KB / 16);
    static constexpr int ROUNDS = kE / KS / KB, PER_ROW = WG / MT;
    static constexpr uint32_t A_BYTES = static_cast<uint32_t>(UNITS * PARTS) * 256u, PART = MT * 512u;
    static constexpr uint32_t LOGITS = ROWS * 1024u, SIG = LOGITS, SIG_BYTES = WG * 32u;
    static constexpr uint32_t S0 = 2u * KS * A_BYTES, S1 = KS / 2 * NT * PART, S2 = LOGITS + SIG_BYTES;
    static constexpr uint32_t SLM = S0 > S1 ? (S0 > S2 ? S0 : S2) : (S1 > S2 ? S1 : S2);
    static_assert(WG <= 64 && ROWS <= WG && NT % MT == 0 && kE % (KS * KB) == 0 && SLM <= 128 * 1024);
    static_assert(KS == 2 || KS == 4 || KS == 8);

    const uint32_t* W;
    const float *cur, *w_gate;
    int32_t* ids;
    float *wts, *sig;
    int M;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return qwen4_hc::grf128(); }

    // SLM tile of (16 K, part, 8 rows).
    static constexpr uint32_t at(int k16, int part, int mi) { return static_cast<uint32_t>((k16 * PARTS + part) * MT + mi) * 256u; }

    // One thread always stages the same 8 rows (NT is a multiple of MT), so `dot` is a partial sum of eight rows.
    SYCL_ESIMD_FUNCTION void stage(int cn, int m0, int k0, uint32_t buf, es::simd<float, 128>& dot) const {
        const int mi = cn % MT;
        #pragma unroll 1
        for (int u = cn; u < UNITS; u += NT) {
            const int j = u / MT, k = k0 + j * 16;
            const es::simd<float, 128> x = load_f32(cur, M, m0 + mi * 8, k);
            const es::simd<bf, 128> hi = x;
            const es::simd<bf, 128> lo = es::simd<float, 128>(x - es::simd<float, 128>(hi));
            es::slm_block_store<bf, 128>(buf + at(j, 0, mi), hi, kAl64);
            es::slm_block_store<bf, 128>(buf + at(j, 1, mi), lo, kAl64);
            if (w_gate) {
                es::simd<float, 16> g = es::block_load<float, 16>(w_gate + k, kAl64);
                dot += x * es::simd<float, 128>(g.template replicate<8>());
            }
        }
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        const int lid = static_cast<int>(it.get_local_id(0)), cn = lid % NT, ks = lid / NT;
        const int m0 = static_cast<int>(it.get_group(0)) * ROWS, e0 = cn * 16, kb = ks * (kE / KS);
        const uint32_t abuf = static_cast<uint32_t>(ks) * 2u * A_BYTES;
        constexpr unsigned wp = kE * 2 - 1u, wh = kExperts - 1u;

        es::simd<float, 128> acc[MT], dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < MT; ++i) acc[i] = 0.0f;

        stage(cn, m0, kb, abuf, dot);
        es::barrier();
        #pragma unroll 1
        for (int i = 0; i < ROUNDS; ++i) {
            const uint32_t buf = abuf + static_cast<uint32_t>(i & 1) * A_BYTES;
            if (i + 1 < ROUNDS) stage(cn, m0, kb + (i + 1) * KB, abuf + static_cast<uint32_t>((i + 1) & 1) * A_BYTES, dot);
            #pragma unroll 1
            for (int j = 0; j < KB / 16; ++j) {
                es::simd<uint32_t, 128> w =
                    esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W, wp, wh, wp, (kb + i * KB) / 2 + j * 8, e0);
                const es::simd<bf, 256> v = w.template bit_cast_view<bf>().read();
                #pragma unroll
                for (int p = 0; p < PARTS; ++p)
                    #pragma unroll
                    for (int mi = 0; mi < MT; ++mi)
                        acc[mi] = xmx::dpas<8, 8, float>(acc[mi], v, es::simd<bf, 128>(es::slm_block_load<bf, 128>(buf + at(j, p, mi), kAl64)));
            }
            es::barrier();   // both buffers are free after the last one
        }

        #pragma unroll
        for (int s = 1; s < KS; s *= 2) {
            const uint32_t slot = static_cast<uint32_t>((ks / (2 * s)) * NT + cn) * PART;
            if (ks % (2 * s) == s) {
                #pragma unroll
                for (int i = 0; i < MT; ++i) es::slm_block_store<float, 128>(slot + i * 512u, acc[i], kAl64);
            }
            es::barrier();
            if (ks % (2 * s) == 0) {
                #pragma unroll
                for (int i = 0; i < MT; ++i) acc[i] += es::slm_block_load<float, 128>(slot + i * 512u, kAl64);
            }
            es::barrier();
        }

        if (ks == 0) {
            #pragma unroll
            for (int i = 0; i < MT; ++i)
                #pragma unroll
                for (int r = 0; r < 8; ++r)
                    es::slm_block_store<float, 16>(static_cast<uint32_t>((i * 8 + r) * 1024 + e0 * 4),
                                                   es::simd<float, 16>(acc[i].template select<16, 1>(r * 16)), kAl64);
        }
        if (w_gate) {   // [row][thread that staged a part of it]
            es::simd<float, 64> h = dot.template bit_cast_view<float, 8, 16>().template select<8, 1, 8, 1>(0, 0) +
                                    dot.template bit_cast_view<float, 8, 16>().template select<8, 1, 8, 1>(0, 8);
            es::simd<float, 32> h4 = h.template bit_cast_view<float, 8, 8>().template select<8, 1, 4, 1>(0, 0) +
                                     h.template bit_cast_view<float, 8, 8>().template select<8, 1, 4, 1>(0, 4);
            es::simd<float, 16> h2 = h4.template bit_cast_view<float, 8, 4>().template select<8, 1, 2, 1>(0, 0) +
                                     h4.template bit_cast_view<float, 8, 4>().template select<8, 1, 2, 1>(0, 2);
            es::simd<float, 8> h1 = h2.template select<8, 2>(0) + h2.template select<8, 2>(1);
            es::slm_scatter<float, 8>(es::simd<uint32_t, 8>(SIG + static_cast<uint32_t>(cn % MT * 8 * PER_ROW + lid / MT) * 4u, PER_ROW * 4u), h1);
        }
        es::barrier();
        if (lid < ROWS && m0 + lid < M) route(lid, m0 + lid);
    }

    // MoeRoute256EsimdKernel on the logits in SLM.
    SYCL_ESIMD_FUNCTION void route(int r, int m) const {
        es::simd<float, 64> v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = es::slm_block_load<float, 64>(static_cast<uint32_t>(r * 1024 + i * 256), kAl64);
        const float top = es::hmax<float>(es::max<float>(es::max<float>(v[0], v[1]), es::max<float>(v[2], v[3])));
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = es::exp(es::simd<float, 64>(v[i] - top));
        const float sum = es::reduce<float>(es::simd<float, 64>(v[0] + v[1] + v[2] + v[3]), std::plus<>{});
        const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] *= inv;

        const es::simd<int32_t, 64> idx(0, 1);
        es::simd<int32_t, 8> pe = 0;
        es::simd<float, 8> pw = 0.0f;
        float wsum = 0.0f;
        #pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            es::simd<float, 4> hm;
            #pragma unroll
            for (int i = 0; i < 4; ++i) hm[i] = es::hmax<float>(v[i]);
            float gm = hm[0];
            #pragma unroll
            for (int i = 1; i < 4; ++i) if (hm[i] > gm) gm = hm[i];
            // The first quarter that holds the maximum; without one (NaN) the expert id is 256, which no consumer routes.
            int32_t we = kExperts;
            bool open = true;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (open && (i == 3 || hm[i] == gm)) {
                    es::simd<int32_t, 64> c = kExperts;
                    c.merge(idx + i * 64, v[i] == gm);
                    we = es::hmin<int32_t>(c);
                    v[i].merge(-1e38f, idx + i * 64 == we);
                    open = false;
                }
            }
            pe[k] = we;
            pw[k] = gm;
            wsum += gm;
        }
        pw *= 1.0f / (wsum + 1e-20f);
        int32_t* oi = ids + static_cast<size_t>(m) * TOPK;
        float* ow = wts + static_cast<size_t>(m) * TOPK;
        if constexpr (TOPK == 8) {
            es::block_store<int32_t, 8>(oi, pe);
            es::block_store<float, 8>(ow, pw);
        } else {
            static_assert(TOPK == 6);
            constexpr auto al8 = es::properties{es::alignment<8>};  // 24-byte row stride
            es::block_store<int32_t, 4>(oi, es::simd<int32_t, 4>(pe.template select<4, 1>(0)), al8);
            es::block_store<int32_t, 2>(oi + 4, es::simd<int32_t, 2>(pe.template select<2, 1>(4)), al8);
            es::block_store<float, 4>(ow, es::simd<float, 4>(pw.template select<4, 1>(0)), al8);
            es::block_store<float, 2>(ow + 4, es::simd<float, 2>(pw.template select<2, 1>(4)), al8);
        }
        if (w_gate) {
            const float d = es::reduce<float>(es::slm_block_load<float, PER_ROW>(SIG + static_cast<uint32_t>(r * PER_ROW * 4)), std::plus<>{});
            es::block_store<float, 1>(sig + m, es::simd<float, 1>(1.0f / (1.0f + es::exp(es::simd<float, 1>(-d)))), es::properties{es::alignment<4>});
        }
    }
};

struct RouterArgs {
    const uint8_t* w = nullptr;       // [256, 2048] BF16
    const float* cur = nullptr;       // [M, 2048]
    const float* w_gate = nullptr;    // [2048], or null
    int32_t* ids = nullptr;           // [M, top_k]
    float *wts = nullptr, *sig = nullptr;
    int M = 0, top_k = 0;
};

template <int MT, int KS, int KB>
inline sycl::event launch_router_tiled(sycl::queue& q, const RouterArgs& a) {
    const auto go = [&](auto tk) {
        using K = Router<MT, KS, KB, decltype(tk)::value>;
        const size_t groups = static_cast<size_t>((a.M + K::ROWS - 1) / K::ROWS);
        return q.parallel_for(sycl::nd_range<1>(groups * K::WG, K::WG),
                              K{reinterpret_cast<const uint32_t*>(a.w), a.cur, a.w_gate, a.ids, a.wts, a.sig, a.M});
    };
    return a.top_k == 6 ? go(std::integral_constant<int, 6>{}) : go(std::integral_constant<int, 8>{});
}

inline constexpr int kRouterMinRows = 384;

// The largest tile that still gives most Xe cores (32) a work-group. MT = 8 is 5 to 15 us faster at 2048 rows, but it spills
// 1 KB to scratch memory with 128 registers.
inline sycl::event launch_router(sycl::queue& q, const RouterArgs& a) {
    if (a.M > 512) return launch_router_tiled<4, 4, 64>(q, a);
    return launch_router_tiled<2, 4, 128>(q, a);
}

// ---------------------------------------------------------------------------------------------------------------------
// beta [M, 32] = sigmoid(y[0..31]), g [M, 32] = softplus(y[32..63] + dt) * ssm_a, y = cur . W^T [64, 2048].
// A work-group owns 8 MT rows; each of its KS threads multiplies 1 / KS of K by all 64 columns, in FP16.
template <bool PLANE, bool Q8, int MT, int KS>
struct BetaG {
    static constexpr int ROWS = MT * 8, N = 2 * kHeads;
    static constexpr uint32_t SLM = KS * ROWS * N * 4;
    static_assert(SLM <= 128 * 1024 && ROWS <= KS && kE / KS % 32 == 0);
    const uint8_t* W;
    const float* cur;
    const hf* plane;
    const float *dt, *ssm_a;
    float *beta, *g;
    int M;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return qwen4_hc::grf128(); }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        const int t = static_cast<int>(it.get_local_id(0)), m0 = static_cast<int>(it.get_group(0)) * ROWS;
        const uint32_t* W32 = reinterpret_cast<const uint32_t*>(W);
        es::simd<float, 128> acc[4 * MT];
        #pragma unroll
        for (int i = 0; i < 4 * MT; ++i) acc[i] = 0.0f;
        #pragma unroll 1
        for (int k = t * (kE / KS); k < (t + 1) * (kE / KS); k += 32) {
            es::simd<hf, 128> a[2 * MT];
            #pragma unroll
            for (int i = 0; i < 2 * MT; ++i) {
                if constexpr (PLANE) a[i] = load_f16(plane, M, m0 + i / 2 * 8, k + i % 2 * 16);
                else a[i] = qwen4_hc::to_half<128>(load_f32(cur, M, m0 + i / 2 * 8, k + i % 2 * 16));
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if constexpr (Q8) {
                    const uint32_t* D = reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(N) * kE);
                    constexpr unsigned p = kE - 1u, dp = kE / 16 - 1u;
                    const es::simd<uint32_t, 16> d2 = esx::lsc_load_2d<uint32_t, 1, 16, 1, true, false>(D, dp, N - 1u, dp, k / 64, c * 16);
                    es::simd<uint16_t, 16> d = d2 >> (k / 32 % 2 * 16);
                    const es::simd<hf, 32> dd = qwen4_hc::twice(d.template bit_cast_view<hf>());
                    es::simd<uint32_t, 128> w = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, p, N - 1u, p, k / 4, c * 16);
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const es::simd<hf, 256> v = qwen4_hc::vnni16(w.template select<64, 1>(h * 64), dd);
                        #pragma unroll
                        for (int i = 0; i < MT; ++i) acc[c * MT + i] = xmx::dpas<8, 8, float>(acc[c * MT + i], v, a[i * 2 + h]);
                    }
                } else {
                    constexpr unsigned p = kE * 2 - 1u;
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        es::simd<uint32_t, 128> w = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(W32, p, N - 1u, p, k / 2 + h * 8, c * 16);
                        const es::simd<hf, 256> v = es::simd<float, 256>(w.template bit_cast_view<bf>().read());
                        #pragma unroll
                        for (int i = 0; i < MT; ++i) acc[c * MT + i] = xmx::dpas<8, 8, float>(acc[c * MT + i], v, a[i * 2 + h]);
                    }
                }
            }
        }
        // [row][K part][64]
        #pragma unroll
        for (int i = 0; i < MT; ++i)
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                es::simd<float, 64> y;
                #pragma unroll
                for (int c = 0; c < 4; ++c) y.template select<16, 1>(c * 16) = acc[c * MT + i].template select<16, 1>(r * 16);
                es::slm_block_store<float, 64>(static_cast<uint32_t>(((i * 8 + r) * KS + t) * 256), y, kAl64);
            }
        es::barrier();
        const int m = m0 + t;
        if (t >= ROWS || m >= M) return;
        es::simd<float, 64> y = es::slm_block_load<float, 64>(static_cast<uint32_t>(t * KS * 256), kAl64);
        #pragma unroll 1
        for (int s = 1; s < KS; ++s) y += es::slm_block_load<float, 64>(static_cast<uint32_t>((t * KS + s) * 256), kAl64);

        const es::simd<float, 32> b = y.template select<32, 1>(0);
        es::block_store<float, 32>(beta + static_cast<size_t>(m) * kHeads, es::simd<float, 32>(1.0f / (1.0f + es::exp(es::simd<float, 32>(-b)))));

        // softplus(a) = max(a, 0) + log1p(e), e = exp(-|a|) <= 1, and log1p(e) = 2 atanh(z), z = e / (2 + e) <= 1/3.
        const es::simd<float, 32> al = y.template select<32, 1>(32) + es::block_load<float, 32>(dt);
        const es::simd<float, 32> e = es::exp(es::simd<float, 32>(-es::abs<float>(al)));
        const es::simd<float, 32> z = e / (2.0f + e), z2 = z * z;
        const es::simd<float, 32> l = 2.0f * z * (1.0f + z2 * (1.f / 3 + z2 * (1.f / 5 + z2 * (1.f / 7 + z2 * (1.f / 9 + z2 * (1.f / 11 + z2 * (1.f / 13)))))));
        es::simd<float, 32> pos = 0.0f;
        pos.merge(al, al > 0.0f);
        es::block_store<float, 32>(g + static_cast<size_t>(m) * kHeads, es::simd<float, 32>((pos + l) * es::block_load<float, 32>(ssm_a)));
    }
};

struct BetaGArgs {
    const uint8_t* w = nullptr;   // [64, 2048] Q8_0_P or BF16
    bool q8 = false;
    const float* cur = nullptr;   // [M, 2048]
    const hf* plane = nullptr;    // FP16(cur), or null
    const float *dt = nullptr, *ssm_a = nullptr;   // [32]
    float *beta = nullptr, *g = nullptr;           // [M, 32]
    int M = 0;
};

template <bool PLANE, int MT, int KS>
inline sycl::event launch_beta_g_tiled(sycl::queue& q, const BetaGArgs& a) {
    const auto go = [&](auto q8) {
        using K = BetaG<PLANE, decltype(q8)::value, MT, KS>;
        const size_t groups = static_cast<size_t>((a.M + K::ROWS - 1) / K::ROWS);
        return q.parallel_for(sycl::nd_range<1>(groups * KS, KS), K{a.w, a.cur, a.plane, a.dt, a.ssm_a, a.beta, a.g, a.M});
    };
    return a.q8 ? go(std::true_type{}) : go(std::false_type{});
}

inline sycl::event launch_beta_g(sycl::queue& q, const BetaGArgs& a) {
    if (a.M > 256) return a.plane ? launch_beta_g_tiled<true, 2, 16>(q, a) : launch_beta_g_tiled<false, 2, 16>(q, a);
    return a.plane ? launch_beta_g_tiled<true, 1, 16>(q, a) : launch_beta_g_tiled<false, 1, 16>(q, a);
}

// ---------------------------------------------------------------------------------------------------------------------
// out [M, 2048] += sig[m] * (X [M, 512] . W^T). qwen4_q8p::Kernel with another epilogue and, for XB, another decoder:
// 32 rows x 16 NT columns per thread, WM threads above each other share the decoded FP16 weights through SLM.
// X: FP16(act) for Q8_0_P; the signed FWHT-128 of act for XeBit4, whose integer weights are exact in FP16.
template <bool XB, int NT, int WM, int KC>
struct Down {
    static constexpr int N = kE, K = kSff, MT = 4, ROWS = MT * 8 * WM, COLS = NT * 16, UK = XB ? 64 : 32;
    static constexpr uint32_t BUF = COLS * KC * 2;
    static_assert(KC % 64 == 0 && K % KC == 0 && 2 * BUF <= 128 * 1024);
    const uint8_t* W;
    const hf* X;
    const float* sig;
    float* out;
    int M;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return qwen4_hc::grf128(); }

    // [KC / 16][NT] VNNI tiles of 16 x 16; the threads share units of UK x 16 columns.
    SYCL_ESIMD_FUNCTION void stage(int t, int n0, int k0, uint32_t buf) const {
        #pragma unroll 1
        for (int u = t; u < NT * (KC / UK); u += WM) {
            const int c = u % NT, k = k0 + u / NT * UK, n = n0 + c * 16;
            const uint32_t o = buf + static_cast<uint32_t>(u / NT * (UK / 16) * NT + c) * 512u;
            const auto put = [&](int h, es::simd<hf, 256> v) SYCL_ESIMD_FUNCTION {
                es::slm_block_store<hf, 128>(o + static_cast<uint32_t>(h * NT) * 512u, v.template select<128, 1>(0), kAl64);
                es::slm_block_store<hf, 128>(o + static_cast<uint32_t>(h * NT) * 512u + 256u, v.template select<128, 1>(128), kAl64);
            };
            if constexpr (XB) {
                const auto* U = reinterpret_cast<const uint16_t*>(W + ::b70::xebit4_u_offset(N, K));
                es::simd<uint32_t, 128> w = esx::lsc_load_2d<uint32_t, 16, 8, 1, false, false>(
                    reinterpret_cast<const uint32_t*>(W), N * 4 - 1u, K / 8 - 1u, N * 4 - 1u, n, k / 8);
                const es::simd<uint16_t, 16> s = es::block_load<uint16_t, 16>(U + static_cast<size_t>(k / 64) * N + n);
                #pragma unroll
                for (int h = 0; h < 4; ++h) put(h, qwen4_wide::xmx_wide::xb_vnni(w.template select<32, 1>(h * 32), s, h));
            } else {
                // 32 bytes of scales per row: too narrow for a 2D surface.
                const uint32_t* D = reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(N) * K);
                const es::simd<uint32_t, 16> off(static_cast<uint32_t>((n * (K / 32) + (k / 32 & ~1)) * 2), static_cast<uint32_t>(K / 16));
                es::simd<uint16_t, 16> d = es::gather<uint32_t, 16>(D, off) >> (k / 32 % 2 * 16);
                const es::simd<hf, 32> dd = qwen4_hc::twice(d.template bit_cast_view<hf>());
                es::simd<uint32_t, 128> w = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                    reinterpret_cast<const uint32_t*>(W), K - 1u, N - 1u, K - 1u, k / 4, n);
                #pragma unroll
                for (int h = 0; h < 2; ++h) put(h, qwen4_hc::vnni16(w.template select<64, 1>(h * 64), dd));
            }
        }
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<2 * BUF>();
        const int t = static_cast<int>(it.get_local_id(1)), n0 = static_cast<int>(it.get_group(0)) * COLS;
        const int m0 = static_cast<int>(it.get_group(1)) * ROWS + t * MT * 8;
        const bool live = m0 < M;   // the others still decode and meet every barrier
        constexpr unsigned p = K * 2 - 1u, op = N * 4 - 1u;
        const unsigned mh = static_cast<unsigned>(M) - 1u;
        es::simd<float, 128> acc[MT * NT];
        #pragma unroll
        for (int i = 0; i < MT * NT; ++i) acc[i] = 0.0f;
        constexpr int blocks = K / KC;
        stage(t, n0, 0, 0u);
        es::barrier();
        #pragma unroll 1
        for (int b = 0; b < blocks; ++b) {
            const uint32_t buf = static_cast<uint32_t>(b & 1) * BUF;
            if (b + 1 < blocks) stage(t, n0, (b + 1) * KC, static_cast<uint32_t>((b + 1) & 1) * BUF);
            if (live) {
                #pragma unroll 1
                for (int j = 0; j < KC / 32; ++j) {
                    es::simd<hf, 256> a2[MT];   // [K, K + 16][8 rows][16]; rows from M on read as zero
                    #pragma unroll
                    for (int mi = 0; mi < MT; ++mi)
                        a2[mi] = esx::lsc_load_2d<hf, 16, 8, 2, false, false>(X, p, mh, p, b * KC + j * 32, m0 + mi * 8);
                    #pragma unroll
                    for (int h = 0; h < 2; ++h)
                        #pragma unroll
                        for (int c = 0; c < NT; ++c) {
                            const uint32_t o = buf + static_cast<uint32_t>((j * 2 + h) * NT + c) * 512u;
                            es::simd<hf, 256> v;
                            v.template select<128, 1>(0)   = es::slm_block_load<hf, 128>(o, kAl64);
                            v.template select<128, 1>(128) = es::slm_block_load<hf, 128>(o + 256u, kAl64);
                            #pragma unroll
                            for (int mi = 0; mi < MT; ++mi)
                                acc[c * MT + mi] = xmx::dpas<8, 8, float>(acc[c * MT + mi], v, es::simd<hf, 128>(a2[mi].template select<128, 1>(h * 128)));
                        }
                }
            }
            es::barrier();
        }
        if (!live) return;
        const es::simd<float, 32> s = es::block_load<float, 32>(sig + m0);   // the buffer is longer than M + 32
        #pragma unroll
        for (int i = 0; i < MT * NT; ++i) {
            const int m = m0 + i % MT * 8, n = n0 + i / MT * 16;
            es::simd<float, 128> y = acc[i];
            if constexpr (XB) {
                es::simd<float, 16> d = es::block_load<float, 16>(reinterpret_cast<const float*>(W + ::b70::xebit4_d_offset(N, K)) + n);
                y *= es::simd<float, 128>(d.template replicate<8>());
            }
            #pragma unroll
            for (int r = 0; r < 8; ++r) y.template select<16, 1>(r * 16) *= float(s[i % MT * 8 + r]);
            y += esx::lsc_load_2d<float, 16, 8, 1, false, false>(out, op, mh, op, n, m);
            qwen4_hc::store_tile<float>(out, N, M, m, n, y);
        }
    }
};

template <bool XB, int NT, int WM, int KC>
inline sycl::event launch_down_tiled(sycl::queue& q, const uint8_t* W, const hf* X, const float* sig, float* out, int M) {
    using Kr = Down<XB, NT, WM, KC>;
    const size_t gn = kE / Kr::COLS, gm = static_cast<size_t>((M + Kr::ROWS - 1) / Kr::ROWS);
    return q.parallel_for(sycl::nd_range<2>({gn, gm * WM}, {1, WM}), Kr{W, X, sig, out, M});
}

template <bool XB>
inline sycl::event launch_down(sycl::queue& q, const uint8_t* W, const hf* X, const float* sig, float* out, int M) {
    return M > 256 ? launch_down_tiled<XB, 2, 8, 128>(q, W, X, sig, out, M) : launch_down_tiled<XB, 1, 8, 256>(q, W, X, sig, out, M);
}

} // namespace b70::qwen4_pf
#endif // B70_XE_LPG
