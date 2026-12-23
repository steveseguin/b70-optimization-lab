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

} // namespace b70::qwen4_q8p
#endif // B70_XE_LPG
