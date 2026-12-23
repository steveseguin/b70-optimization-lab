#pragma once
// Wave-26H: dense Q8_0_P projections of the Qwen4 prefill (GDN qkv+gate / out, QSA qkv / out, shared expert).
//
// EsimdXmxQ8PFp16Kernel (xe2_gemv.hpp) multiplies 32 x 16 tiles: every activation byte it loads feeds one DPAS, and
// every thread decodes its own weights. Here a thread owns 32 rows x 16 NT columns, the WM threads above each other
// share the decoded FP16 weights through SLM, and one message loads two activation tiles.
// The DPAS chain of an output is the former one (ascending K, FP16(int8) * FP16(d) weights, FP32 sum), so the bits are.
//
// Input: an FP16 plane [M, K], or FP32 rows packed 1024 at a time. The FP32 input of a 2048-row chunk does not fit in
// L2 (33 MB at K = 4096), and converting inside the GEMM reads it once per work-group column: 0.4-1.4x the former path,
// against 1.2-1.75x for pack + GEMM.
// Pack clamps to +-65504 and keeps NaN.
//
// Launchers take raw pointers and return the last event. B70_QWEN4_Q8P_PREFILL_FAST=0 restores the former path.
#include "qwen4_hc_prefill_fast.hpp"
#include <algorithm>
#include <type_traits>

#ifndef B70_XE_LPG
namespace b70::qwen4_q8p {

namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using hf = sycl::half;

inline constexpr int kSliceRows = 1024;   // rows per pack + GEMM pair of an FP32 input

// A work-group owns 32 WM rows x 16 NT WN columns. SLM holds two blocks of KC columns of K in turn: the next one is
// decoded while the current one is multiplied, one barrier per block. SLM stays at 2 KB per thread, so that every
// hardware thread of an Xe core can be resident.
template <int NT, int WM, int WN, int KC>
struct Kernel {
    static constexpr int MT = 4, kWM = WM, kWN = WN, WG = WM * WN, ROWS = MT * 8 * WM, COLS = NT * 16 * WN, CT = NT * WN;
    static constexpr uint32_t BUF = COLS * KC * 2;
    static_assert(KC % 64 == 0 && 2 * BUF <= 2048 * WG && NT <= 2 && WG <= 64);
    const uint8_t* W;
    const hf* X;
    float* Y;
    int N, K, M;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return qwen4_hc::grf128(); }

    // FP16 scales of 16 columns from n for the K = 32 block b, each twice.
    SYCL_ESIMD_FUNCTION es::simd<hf, 32> load_d(int n, int b) const {
        const uint32_t* D = reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(N) * K);
        es::simd<uint32_t, 16> v;
        if (K >= 1024) {
            const unsigned p = static_cast<unsigned>(K / 16) - 1u;
            v = esx::lsc_load_2d<uint32_t, 1, 16, 1, true, false>(D, p, static_cast<unsigned>(N) - 1u, p, b >> 1, n);
        } else {   // a 2D surface needs a pitch of 64 bytes
            const es::simd<uint32_t, 16> off(static_cast<uint32_t>((n * (K / 32) + (b & ~1)) * 2), static_cast<uint32_t>(K / 16));
            v = es::gather<uint32_t, 16>(D, off);
        }
        es::simd<uint16_t, 16> d = v >> ((b & 1) * 16);
        return qwen4_hc::twice(d.template bit_cast_view<hf>());
    }

    // Decode [KC][COLS] weights from (k0, n0) into SLM: [KC / 16][CT] VNNI tiles of 16 x 16.
    SYCL_ESIMD_FUNCTION void stage(int t, int n0, int k0, uint32_t buf) const {
        constexpr auto al = es::properties{es::alignment<64>};
        const unsigned p = static_cast<unsigned>(K) - 1u;
        #pragma unroll 1
        for (int u = t; u < CT * (KC / 32); u += WG) {
            const int c = u % CT, kb = u / CT, n = n0 + c * 16;
            const es::simd<hf, 32> d = load_d(n, k0 / 32 + kb);
            es::simd<uint32_t, 128> w = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                reinterpret_cast<const uint32_t*>(W), p, static_cast<unsigned>(N) - 1u, p, k0 / 4 + kb * 8, n);
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                es::simd<hf, 256> v = qwen4_hc::vnni16(w.template select<64, 1>(h * 64), d);
                const uint32_t o = buf + static_cast<uint32_t>((kb * 2 + h) * CT + c) * 512u;
                es::slm_block_store<hf, 128>(o, v.template select<128, 1>(0), al);
                es::slm_block_store<hf, 128>(o + 256u, v.template select<128, 1>(128), al);
            }
        }
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<2 * BUF>();
        constexpr auto al = es::properties{es::alignment<64>};
        const int ln = static_cast<int>(it.get_local_id(0)), lm = static_cast<int>(it.get_local_id(1)), t = lm * WN + ln;
        const int gn0 = static_cast<int>(it.get_group(0)) * COLS, n0 = gn0 + ln * NT * 16;
        const int m0 = static_cast<int>(it.get_group(1)) * ROWS + lm * MT * 8;
        // A thread whose rows are all past M still decodes its share and meets every barrier.
        const bool live = m0 < M;
        const unsigned p = static_cast<unsigned>(K) * 2u - 1u, mh = static_cast<unsigned>(M) - 1u;

        es::simd<float, 128> acc[MT * NT];
        #pragma unroll
        for (int i = 0; i < MT * NT; ++i) acc[i] = 0.0f;

        const int blocks = K / KC;
        stage(t, gn0, 0, 0u);
        es::barrier();
        #pragma unroll 1
        for (int b = 0; b < blocks; ++b) {
            const uint32_t buf = static_cast<uint32_t>(b & 1) * BUF;
            // Do not write the other buffer as BUF - buf: the generated code is 15% slower on Card 4.
            if (b + 1 < blocks) stage(t, gn0, (b + 1) * KC, static_cast<uint32_t>((b + 1) & 1) * BUF);
            if (live) {
                #pragma unroll 1
                for (int j = 0; j < KC / 32; ++j) {
                    es::simd<hf, 256> a2[MT];   // [K, K + 16][8 rows][16]; rows from M on read as zero
                    #pragma unroll
                    for (int mi = 0; mi < MT; ++mi)
                        a2[mi] = esx::lsc_load_2d<hf, 16, 8, 2, false, false>(X, p, mh, p, b * KC + j * 32, m0 + mi * 8);
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        es::simd<hf, 128> a[MT];
                        #pragma unroll
                        for (int mi = 0; mi < MT; ++mi) a[mi] = a2[mi].template select<128, 1>(h * 128);
                        #pragma unroll
                        for (int c = 0; c < NT; ++c) {
                            const uint32_t o = buf + static_cast<uint32_t>((j * 2 + h) * CT + ln * NT + c) * 512u;
                            es::simd<hf, 256> v;
                            v.template select<128, 1>(0)   = es::slm_block_load<hf, 128>(o, al);
                            v.template select<128, 1>(128) = es::slm_block_load<hf, 128>(o + 256u, al);
                            #pragma unroll
                            for (int mi = 0; mi < MT; ++mi) acc[c * MT + mi] = xmx::dpas<8, 8, float>(acc[c * MT + mi], v, a[mi]);
                        }
                    }
                }
            }
            es::barrier();
        }
        if (!live) return;
        #pragma unroll
        for (int i = 0; i < MT * NT; ++i)
            qwen4_hc::store_tile<float>(Y, N, M, m0 + (i % MT) * 8, n0 + (i / MT) * 16, acc[i]);
    }
};

struct PackKernel {
    const float* x;
    hf* p;
    size_t count;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return qwen4_hc::grf128(); }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto al = es::properties{es::alignment<64>};
        const size_t o = it.get_global_id(0) * 256;
        if (o >= count) return;
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            es::block_store<hf, 128>(p + o + i * 128, qwen4_hc::to_half<128>(es::block_load<float, 128>(x + o + i * 128, al)), al);
    }
};

// p = FP16(x). k is a multiple of 256.
inline sycl::event launch_pack(sycl::queue& q, const float* x, hf* p, int rows, int k) {
    const size_t count = static_cast<size_t>(rows) * k;
    return q.parallel_for(sycl::nd_range<1>((count / 256 + 7) / 8 * 8, 8), PackKernel{x, p, count});
}

template <class Kr>
inline sycl::event launch_tiled(sycl::queue& q, const uint8_t* W, const hf* X, float* Y, int N, int K, int M) {
    const size_t gn = static_cast<size_t>(N / Kr::COLS), gm = static_cast<size_t>((M + Kr::ROWS - 1) / Kr::ROWS);
    return q.parallel_for(sycl::nd_range<2>({gn * Kr::kWN, gm * Kr::kWM}, {Kr::kWN, Kr::kWM}), Kr{W, X, Y, N, K, M});
}

inline bool aligned(const void* p) { return p && (reinterpret_cast<uintptr_t>(p) & 63u) == 0; }

inline bool shape_ok(int N, int K, int M) {
    return N >= 512 && N % 64 == 0 && K >= 512 && K % 256 == 0 && M >= (N >= 4096 ? 128 : 64) &&
           N < (1 << 22) && K < (1 << 23) && M < (1 << 24);   // 2D surface limits
}

// Y [M, N] = X [M, K] . W^T, for an FP16 plane X. M >= 1 (shape_ok gates entry) and every pointer is 64-byte aligned.
inline sycl::event launch_f16(sycl::queue& q, const uint8_t* W, const hf* X, float* Y, int N, int K, int M) {
    if (N >= 4096) {
        if (M < 256)   return launch_tiled<Kernel<2, 4, 2, 64>>(q, W, X, Y, N, K, M);
        if (M <= 1024) return launch_tiled<Kernel<2, 8, 1, 128>>(q, W, X, Y, N, K, M);
        return launch_tiled<Kernel<2, 8, 2, 128>>(q, W, X, Y, N, K, M);
    }
    // Few columns: 32-column tiles leave most hardware threads idle until there are enough rows.
    if (static_cast<size_t>(N) * M <= size_t(1) << 20) return launch_tiled<Kernel<1, 8, 1, 128>>(q, W, X, Y, N, K, M);
    return launch_tiled<Kernel<2, 8, 1, 128>>(q, W, X, Y, N, K, M);
}

inline size_t pack_elems(int K, int M) { return static_cast<size_t>(M < kSliceRows ? M : kSliceRows) * K; }

// The same for an FP32 X. scratch holds pack_elems(K, M) halves. `emit` gets every event but the last.
template <class Emit>
inline sycl::event launch_f32(sycl::queue& q, const uint8_t* W, const float* X, hf* scratch, float* Y, int N, int K, int M,
                              Emit&& emit) {
    for (int m = 0;; m += kSliceRows) {
        const int rows = M - m < kSliceRows ? M - m : kSliceRows;
        emit(launch_pack(q, X + static_cast<size_t>(m) * K, scratch, rows, K));
        sycl::event e = launch_f16(q, W, scratch, Y + static_cast<size_t>(m) * N, N, K, rows);
        if (m + rows == M) return e;
        emit(std::move(e));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Wave-26M: the same projections as s8 x s8 -> s32 DPAS (Balanced / Speed). The weights stay the stored bytes: a K = 32
// block is one DPAS, and a transposed load is already its VNNI layout. The activations are rounded to 8 bits with one
// multiplier per row, like the XeBit4 projections of the same modes.
//
// Every block has its own d, so the block sums have to be scaled one by one, and s32 -> FP32 -> multiply-add costs more
// than the DPAS. Here the DPAS starts from the bits of 1.5 * 2^23: its result, read as FP32, is 1.5 * 2^23 + sum, exact
// for |sum| < 2^22 (it is at most 32 * 127 * 128). The rows hold every second K block negated and that block is added
// with -d, so the constants nearly cancel along K; the rest, 1.5 * 2^23 * (d0 - d1 + d2 - ...), is subtracted at the end.
// Relative L2 against FP64 on normal data: 0.45-0.75% (FP16 kernel: 0.015-0.03%); the constants are at most 3% of a row's
// error. Nothing rotates these rows, unlike XeBit4: a few entries at 40 times the rest cost such a row 5-10%.
// B70_QWEN4_Q8P_INT8_PREFILL=0 keeps the FP16 kernel above.

inline constexpr int kFloatOneAndHalf23 = 0x4b400000;   // 12582912.0f

// Rows of FP32 or FP16 (T) -> int8 [rows, K], odd K blocks negated, and scale [rows]. As in the FP16 pack, +-Inf and
// values beyond 65504 count as 65504. A row with a NaN gets the scale NaN, so its outputs are NaN; a row below 1e-30
// becomes zero.
template <class S>
struct FromRows {   // rows [M, K] in memory
    using T = S;
    const T* x;
    SYCL_ESIMD_FUNCTION es::simd<T, 128> load(size_t o, int) const { return es::block_load<T, 128>(x + o, es::properties{es::alignment<64>}); }
};

// Src: load(o, k) computes or reads the 128 values at element o = m * K + k. qwen4_xb::NormRows and GateRows compute them.
template <class Src, int CH>
struct QuantKernel {
    static constexpr int B = 128;
    using T = typename Src::T;
    using U = std::conditional_t<sizeof(T) == 2, uint16_t, uint32_t>;
    static constexpr U kAbs = static_cast<U>(~U(0)) >> 1, kInf = sizeof(T) == 2 ? U(0x7c00u) : U(0x7f800000u);
    Src src;
    int8_t* y;
    float* scale;
    int K;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return qwen4_hc::grf128(); }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<64>();
        constexpr auto al = es::properties{es::alignment<64>};
        const int m = static_cast<int>(it.get_group(0)), t = static_cast<int>(it.get_local_id(0)), n = K / CH;
        const size_t o = static_cast<size_t>(m) * K + static_cast<size_t>(t) * CH;
        es::simd<T, CH> h;
        es::simd<U, B> a = U(0);   // the largest |x| as bits: NaN > Inf > every number, whatever the FP mode
        #pragma unroll
        for (int k = 0; k < CH; k += B) {
            es::simd<T, B> v = src.load(o + k, t * CH + k);
            h.template select<B, 1>(k) = v;
            const es::simd<U, B> u = v.template bit_cast_view<U>();
            a = es::max<U>(a, es::simd<U, B>(u & kAbs));
        }
        uint32_t top = es::hmax<U>(a);
        if (n > 1) {
            es::slm_block_store<uint32_t, 1>(t * 4, es::simd<uint32_t, 1>(top));
            es::barrier();
            const es::simd<uint32_t, 16> all = es::slm_block_load<uint32_t, 16>(0, al);
            #pragma unroll 1
            for (int i = 0; i < n; ++i) top = std::max(top, uint32_t(all[i]));
        }
        const bool nan = top > uint32_t(kInf);
        float mag;
        if constexpr (sizeof(T) == 2) mag = static_cast<float>(sycl::bit_cast<hf>(static_cast<uint16_t>(std::min(top, 0x7bffu))));
        else mag = sycl::bit_cast<float>(std::min(top, qwen4_hc::kHalfMaxBits));
        const bool zero = nan || mag < 1e-30f;
        const float inv = zero ? 0.0f : 127.0f / mag;
        if (t == 0) scale[m] = nan ? sycl::bit_cast<float>(0x7fc00000u) : zero ? 0.0f : mag * (1.0f / 127.0f);
        es::simd<float, B> mul = inv;
        mul.template select<32, 1>(32) = -inv;
        mul.template select<32, 1>(96) = -inv;
        #pragma unroll
        for (int k = 0; k < CH; k += B) {
            es::simd<int8_t, B> b = int8_t(0);
            if (!zero) {
                const es::simd<float, B> r = es::rnde<float>(es::simd<float, B>(h.template select<B, 1>(k)) * mul);
                b = es::simd<int8_t, B>(es::simd<float, B>(es::min(es::max(r, -127.0f), 127.0f)));
            }
            es::block_store<int8_t, B>(y + o + k, b, al);
        }
    }
};

template <int CH, class Src>
inline sycl::event launch_quant_from(sycl::queue& q, const Src& src, int8_t* y, float* scale, int K, int M) {
    const size_t wg = static_cast<size_t>(K / CH);
    return q.parallel_for(sycl::nd_range<1>(wg * M, wg), QuantKernel<Src, CH>{src, y, scale, K});
}

template <class T>
inline sycl::event launch_quant(sycl::queue& q, const T* x, int8_t* y, float* scale, int K, int M) {
    if constexpr (sizeof(T) == 2)
        if (K % 2048 == 0) return launch_quant_from<2048>(q, FromRows<T>{x}, y, scale, K, M);
    return launch_quant_from<512>(q, FromRows<T>{x}, y, scale, K, M);
}

// A thread owns 32 rows x 16 columns, a work-group 512 rows x 16 WN columns. Its threads share the weights and the FP32 d
// of KC columns of K through SLM, in three buffers with a split barrier (qwen4_xb::Core): a thread only waits when a
// neighbour is a whole step behind. The columns are the fast dimension of the nd_range: work-groups that share a core
// then read the same rows, which is 1.1-1.2x at 2048 rows.
// ADD: Y[m] += sig[m] * (X . W^T)[m], the shared expert's output; else Y = X . W^T.
// T: float, or half (Wave-26W) with the clamp of qwen4_hc::to_half. Two threads then swap tiles through SLM, so that
// each of them stores 16 rows x 32 columns: see qwen4_hc::store_tile2.
template <int WN, bool ADD, class T = float>
struct Int8Kernel {
    static constexpr bool HALF = !std::is_same_v<T, float>;
    static_assert(!HALF || (WN == 2 && !ADD));
    static constexpr int MT = 4, WM = 16, WG = WM * WN, ROWS = MT * 8 * WM, COLS = 16 * WN, KC = 256, NB = 3;
    static constexpr uint32_t DOFF = COLS * KC, BUF = DOFF + WN * (KC / 32) * 64;
    static constexpr uint32_t SWAP = NB * BUF, SLM = SWAP + (HALF ? WG * MT * 256 : 0);
    static_assert(SLM <= 2048 * WG);   // every hardware thread of an Xe core can be resident
    const uint8_t* W;
    const int8_t* X;
    const float* scale;   // [M], readable up to a multiple of 32; so is sig
    const float* sig;
    T* Y;
    int N, K, M;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return qwen4_hc::grf128(); }

    // [KC / 32][WN] VNNI tiles of 32 K x 16 columns, then as many rows of 16 d.
    SYCL_ESIMD_FUNCTION void stage(int t, int n0, int k0, uint32_t buf) const {
        constexpr auto al = es::properties{es::alignment<64>};
        const unsigned p = static_cast<unsigned>(K) - 1u, nh = static_cast<unsigned>(N) - 1u;
        const uint32_t* D = reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(N) * K);
        #pragma unroll 1
        for (int u = t; u < WN * (KC / 32); u += WG) {
            const int c = u % WN, kb = u / WN, n = n0 + c * 16, b = k0 / 32 + kb;
            es::simd<uint32_t, 16> v;
            if (K >= 1024) {
                const unsigned dp = static_cast<unsigned>(K / 16) - 1u;
                v = esx::lsc_load_2d<uint32_t, 1, 16, 1, true, false>(D, dp, nh, dp, b >> 1, n);
            } else {   // a 2D surface needs a pitch of 64 bytes
                const es::simd<uint32_t, 16> off(static_cast<uint32_t>((n * (K / 32) + (b & ~1)) * 2), static_cast<uint32_t>(K / 16));
                v = es::gather<uint32_t, 16>(D, off);
            }
            es::simd<uint16_t, 16> d = v >> ((b & 1) * 16);
            es::simd<uint32_t, 128> w = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                reinterpret_cast<const uint32_t*>(W), p, nh, p, b * 8, n);
            es::slm_block_store<uint32_t, 64>(buf + static_cast<uint32_t>(u) * 512u, w.template select<64, 1>(0), al);
            es::slm_block_store<uint32_t, 64>(buf + static_cast<uint32_t>(u) * 512u + 256u, w.template select<64, 1>(64), al);
            es::slm_block_store<float, 16>(buf + DOFF + static_cast<uint32_t>(u) * 64u, es::simd<float, 16>(d.template bit_cast_view<hf>()), al);
        }
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        constexpr auto al = es::properties{es::alignment<64>};
        const int lm = static_cast<int>(it.get_local_id(0)), ln = static_cast<int>(it.get_local_id(1)), t = lm * WN + ln;
        const int m0 = static_cast<int>(it.get_group(0)) * ROWS + lm * MT * 8;
        const int gn0 = static_cast<int>(it.get_group(1)) * COLS, n0 = gn0 + ln * 16;
        const bool live = m0 < M;   // the others still stage and meet every barrier
        const unsigned p = static_cast<unsigned>(K) - 1u, mh = static_cast<unsigned>(M) - 1u;

        es::simd<float, 128> acc[MT];
        #pragma unroll
        for (int i = 0; i < MT; ++i) acc[i] = 0.0f;
        es::simd<float, 16> dsum = 0.0f;
        const es::simd<int32_t, 128> bias = kFloatOneAndHalf23;

        const int blocks = K / KC;
        stage(t, gn0, 0, 0u);
        es::barrier();
        #pragma unroll 1
        for (int b = 0; b < blocks; ++b) {
            // Step b + 1 goes to the buffer of step b - 2, which every thread had read when it signalled in step b - 1.
            if (b + 1 < blocks) stage(t, gn0, (b + 1) * KC, static_cast<uint32_t>((b + 1) % NB) * BUF);
            es::fence<es::memory_kind::local, es::fence_flush_op::none, es::fence_scope::group>();
            esx::split_barrier<esx::split_barrier_action::signal>();
            const uint32_t buf = static_cast<uint32_t>(b % NB) * BUF;
            if (live) {
                #pragma unroll 1
                for (int j = 0; j < KC / 64; ++j) {
                    es::simd<uint32_t, 128> a[MT];   // [K, K + 32][8 rows][32]; rows from M on read as zero
                    #pragma unroll
                    for (int mi = 0; mi < MT; ++mi)
                        a[mi] = esx::lsc_load_2d<uint32_t, 8, 8, 2, false, false>(
                            reinterpret_cast<const uint32_t*>(X), p, mh, p, (b * KC + j * 64) / 4, m0 + mi * 8);
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint32_t i = static_cast<uint32_t>((j * 2 + h) * WN + ln);
                        es::simd<int8_t, 512> v;
                        v.template select<256, 1>(0)   = es::slm_block_load<int8_t, 256>(buf + i * 512u, al);
                        v.template select<256, 1>(256) = es::slm_block_load<int8_t, 256>(buf + i * 512u + 256u, al);
                        es::simd<float, 16> d = es::slm_block_load<float, 16>(buf + DOFF + i * 64u, al);
                        if (h) d = -d;
                        dsum += d;
                        #pragma unroll
                        for (int mi = 0; mi < MT; ++mi) {
                            const es::simd<int8_t, 256> ai = a[mi].template bit_cast_view<int8_t>().template select<256, 1>(h * 256);
                            es::simd<int32_t, 128> s = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(bias, v, ai);
                            es::simd<float, 128> f = s.template bit_cast_view<float>();
                            #pragma unroll
                            for (int r = 0; r < 8; ++r)
                                acc[mi].template select<16, 1>(r * 16) = esx::fma<float, 16>(
                                    f.template select<16, 1>(r * 16), d, acc[mi].template select<16, 1>(r * 16));
                        }
                    }
                }
            }
            esx::split_barrier<esx::split_barrier_action::wait>();
        }
        if (live) {
            es::simd<float, MT * 8> s = es::block_load<float, MT * 8>(scale + m0);
            if constexpr (ADD) s *= es::block_load<float, MT * 8>(sig + m0);
            const es::simd<float, 16> neg = -sycl::bit_cast<float>(kFloatOneAndHalf23);
            #pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                const int m = m0 + mi * 8;
                es::simd<float, 128> y;
                #pragma unroll
                for (int r = 0; r < 8; ++r)
                    y.template select<16, 1>(r * 16) = esx::fma<float, 16>(dsum, neg, acc[mi].template select<16, 1>(r * 16)) * float(s[mi * 8 + r]);
                if constexpr (ADD) {
                    const unsigned op = static_cast<unsigned>(N) * 4u - 1u;
                    y += esx::lsc_load_2d<float, 16, 8, 1, false, false>(Y, op, mh, op, n0, m);
                }
                if constexpr (HALF) es::slm_block_store<hf, 128>(SWAP + static_cast<uint32_t>((lm * MT + mi) * 2 + ln) * 256u, qwen4_hc::to_half<128>(y), al);
                else qwen4_hc::store_tile<float>(Y, N, M, m, n0, y);
            }
        }
        if constexpr (HALF) {
            es::barrier();
            if (live) {
                #pragma unroll
                for (int i = 0; i < MT / 2; ++i) {
                    const int mi = ln * (MT / 2) + i;
                    const uint32_t o = SWAP + static_cast<uint32_t>(lm * MT + mi) * 512u;
                    const es::simd<hf, 128> a = es::slm_block_load<hf, 128>(o, al), b = es::slm_block_load<hf, 128>(o + 256u, al);
                    qwen4_hc::store_tile2(Y, N, M, m0 + mi * 8, gn0, a, b);
                }
            }
        }
    }
};

template <int WN, bool ADD, class T>
inline sycl::event launch_int8_tiled(sycl::queue& q, const uint8_t* W, const int8_t* X, const float* scale, const float* sig, T* Y,
                                     int N, int K, int M) {
    using Kr = Int8Kernel<WN, ADD, T>;
    const size_t gn = static_cast<size_t>(N / Kr::COLS), gm = static_cast<size_t>((M + Kr::ROWS - 1) / Kr::ROWS);
    return q.parallel_for(sycl::nd_range<2>({gm * Kr::WM, gn * WN}, {Kr::WM, WN}), Kr{W, X, scale, sig, Y, N, K, M});
}

// Card 4, with the conversions, at 256 / 512 / 2048 rows: 1.03-1.55x / 1.32-1.70x / 1.21-1.71x. At 64..192 rows N >= 4096 can lose.
inline constexpr int kInt8MinRows = 256;
inline bool int8_shape_ok(int N, int K, int M) { return shape_ok(N, K, M) && K % 512 == 0 && K <= 8192 && M >= kInt8MinRows; }

// Y [M, N] = X [M, K] . W^T for the rows and scales of launch_quant.
inline sycl::event launch_int8(sycl::queue& q, const uint8_t* W, const int8_t* X, const float* scale, float* Y, int N, int K, int M) {
    return N >= 4096 ? launch_int8_tiled<1, false>(q, W, X, scale, nullptr, Y, N, K, M)
                     : launch_int8_tiled<2, false>(q, W, X, scale, nullptr, Y, N, K, M);
}
// The same with FP16 results, for N >= 4096.
inline sycl::event launch_int8_f16out(sycl::queue& q, const uint8_t* W, const int8_t* X, const float* scale, hf* Y, int N, int K, int M) {
    return launch_int8_tiled<2, false>(q, W, X, scale, nullptr, Y, N, K, M);
}
// Y[m] += sig[m] * (X . W^T)[m], the INT8 twin of qwen4_pf::launch_down.
inline sycl::event launch_int8_add(sycl::queue& q, const uint8_t* W, const int8_t* X, const float* scale, const float* sig, float* Y,
                                   int N, int K, int M) {
    return launch_int8_tiled<2, true>(q, W, X, scale, sig, Y, N, K, M);
}

// Halves of XMX scratch behind the INT8 rows [M, K] and, 64-byte aligned after them, their scales.
inline size_t int8_rows(int M) { return static_cast<size_t>(M + 31) / 32 * 32; }
inline size_t int8_elems(int K, int M) { return int8_rows(M) * K / 2 + int8_rows(M) * 2; }

} // namespace b70::qwen4_q8p
#endif // B70_XE_LPG
