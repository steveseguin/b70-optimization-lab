#pragma once
// Wave-26X: down and up of the INT8 prefill hyper-connection chain (qwen4_hc_int8_prefill_fast.hpp) with the DPAS operands
// exchanged. Same buffers, same formats and the same floating-point operations in the same order, so the same bits.
//
// The Wave-26O kernels put the weights into the VNNI operand: a transposed 2D load per 32 K x 16 columns, waited for before
// its first DPAS. The stored weights are rows of K, which is what the other operand wants. So here
//   - a weight block is a plain 2D load, and the next one is on its way while the current one is multiplied;
//   - the activations are the VNNI operand. They go through SLM once per work-group, transposed on the way in;
//   - results are [column][16 rows]: the row multipliers are vectors, the block scales d are scalars;
//   - up stores whole cache lines only, after one barrier.
// Card 4, cold, against Wave-26O: down 1.12x at 1024 and 1.15x at 2048 rows (up to 768 rows it stays the old kernel);
// up 1.12-1.32x plain and 1.06-1.20x with the rotation; both together 1.05-1.25x at 256..2048.
// B70_QWEN4_HC_SWAP=0 restores the Wave-26O kernels.
#include "platform.hpp"
#include "qwen4_hc_int8_prefill_fast.hpp"
#include <algorithm>

#ifndef B70_XE_LPG
namespace b70::qwen4_hc::swap {

using int8::LoRows;
using int8::XnRows;
using int8::kBias;
using int8::kLoG;
using int8::kLoGroups;
using int8::kXnG;
using int8::kXnGroups;

// The caller has checked the INT8 chain itself (Qwen4Graph::hc_prefill_fast and HcXn::int8).
inline bool enabled() {
    static const bool on = ::b70::env_flag("B70_QWEN4_HC_SWAP", true);
    return on;
}

// acc[8 columns][16 rows] = acc * mul[row] + pre[column], a step into the next scale group.
SYCL_ESIMD_FUNCTION inline void rescale(es::simd<float, 128>& acc, es::simd<float, 16> mul, es::simd<float, 8> pre) {
    #pragma unroll
    for (int c = 0; c < 8; ++c)
        acc.template select<16, 1>(c * 16) = esx::fma<float, 16>(acc.template select<16, 1>(c * 16), mul, es::simd<float, 16>(float(pre[c])));
}
// acc[8 columns][16 rows] += (kBias + rows . block) * d[column]. a: 16 rows x 32 K in VNNI layout, w: 8 columns x 32 K.
SYCL_ESIMD_FUNCTION inline void add_block(es::simd<float, 128>& acc, es::simd<int8_t, 512> a, es::simd<int8_t, 256> w, es::simd<float, 8> d) {
    const es::simd<int32_t, 128> bias = sycl::bit_cast<int32_t>(kBias);
    es::simd<int32_t, 128> s = xmx::dpas<8, 8, int32_t, int32_t, int8_t, int8_t>(bias, a, w);
    es::simd<float, 128> f = s.template bit_cast_view<float>();
    #pragma unroll
    for (int c = 0; c < 8; ++c)
        acc.template select<16, 1>(c * 16) = esx::fma<float, 16>(f.template select<16, 1>(c * 16), es::simd<float, 16>(float(d[c])), acc.template select<16, 1>(c * 16));
}
// [16][16] -> its transpose: four perfect shuffles.
SYCL_ESIMD_FUNCTION inline es::simd<float, 256> transpose16(es::simd<float, 256> x) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        es::simd<float, 256> y;
        y.template select<128, 2>(0) = x.template select<128, 1>(0);
        y.template select<128, 2>(1) = x.template select<128, 1>(128);
        x = y;
    }
    return x;
}

// One row of SiLU(lo) into LoRows, as HcDownInjectInt8Kernel::round_lo.
SYCL_ESIMD_FUNCTION inline void round_lo_row(const LoRows& lo, int m, es::simd<float, kLr> v) {
    constexpr auto al = es::properties{es::alignment<64>};
    es::simd<float, kLoGroups> s;
    es::simd<int8_t, kLr> y;
    #pragma unroll
    for (int g = 0; g < kLoGroups; ++g) {
        es::simd<float, kLoG> x = v.template select<kLoG, 1>(g * kLoG);
        const uint32_t top = es::hmax<uint32_t>(es::simd<uint32_t, kLoG>(x.template bit_cast_view<uint32_t>() & 0x7fffffffu));
        const bool nan = top > 0x7f800000u;
        const float mag = std::max(sycl::bit_cast<float>(std::min(top, kHalfMaxBits)), int8::kMinTop);
        const float mul = nan ? 0.0f : 127.0f / mag;
        s[g] = nan ? sycl::bit_cast<float>(int8::kNanBits) : mag * (1.0f / 127.0f);
        x = es::min<float>(es::max<float>(es::rnde<float>(es::simd<float, kLoG>(x * mul)), -127.0f), 127.0f);
        y.template select<kLoG, 1>(g * kLoG) = es::simd<int8_t, kLoG>(x);
    }
    es::block_store<int8_t, kLr>(lo.x + static_cast<size_t>(m) * kLr, y, al);
    #pragma unroll
    for (int g = 0; g < kLoGroups; ++g) {
        es::simd<float, 1> f = s.template select<1, 1>(g ? g - 1 : kLoGroups - 1);
        if (g) f = f / es::simd<float, 1>(s.template select<1, 1>(g));
        es::block_store<float, 1>(lo.mul + static_cast<size_t>(g) * lo.rows + m, f, es::properties{es::alignment<4>});
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// HcDownInjectInt8Kernel<2 RT, 1, KS, 256>: RT tiles of 16 rows x 17 threads of 16 columns x KS teams.
template <int RT, int KS>
struct HcDownSwapKernel {
    static constexpr int KB = 256, LO_T = kLr / 16, NT = LO_T + 1, WG = NT * KS, ROWS = RT * 16, KT = KB / 32;
    static constexpr int N = kLr + kHc, BLOCKS = kXnK / KB, ROUNDS = (BLOCKS + KS - 1) / KS, GB = KB / kXnG;
    static constexpr uint32_t A_BYTES = ROWS * KB, BUF = A_BYTES + GB * ROWS * 4, PART = ROWS * 64;
    static constexpr uint32_t SLM_A = 2 * KS * BUF, SLM_P = NT * PART, SLM = SLM_A > SLM_P ? SLM_A : SLM_P;
    static_assert(WG <= 64 && SLM <= 128 * 1024);
    const uint8_t* W;
    XnRows xn;
    LoRows lo;
    float* inject;
    int M;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return grf128(); }

    // SLM: bytes [KT][RT] tiles of 16 rows x 32 K (VNNI), then the step into each scale group, FP32 [GB][ROWS].
    SYCL_ESIMD_FUNCTION void stage(int t, int m0, int b, bool first, uint32_t buf) const {
        constexpr unsigned p = kXnK - 1u, sp = kXnGroups * 4 - 1u;
        constexpr auto al = es::properties{es::alignment<64>};
        const unsigned mh = static_cast<unsigned>(M) - 1u;
        #pragma unroll 1
        for (int u = t; u < RT * KT; u += NT) {
            const int ri = u % RT, kb = u / RT;
            es::simd<uint32_t, 128> a = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                reinterpret_cast<const uint32_t*>(xn.x), p, mh, p, (b * KB + kb * 32) / 4, m0 + ri * 16);
            es::slm_block_store<uint32_t, 128>(buf + static_cast<uint32_t>(kb * RT + ri) * 512u, a, al);
        }
        #pragma unroll 1
        for (int u = NT - 1 - t; u < RT * GB; u += NT) {
            const int ri = u % RT, gi = u / RT, g = b * GB + gi;
            es::simd<float, 16> mul = 0.0f;
            if (!first || gi) {
                es::simd<float, 32> s = esx::lsc_load_2d<float, 2, 16, 1, false, false>(xn.scale, sp, mh, sp, g - 1, m0 + ri * 16);
                mul = es::simd<float, 16>(s.template select<16, 2>(0)) / es::simd<float, 16>(s.template select<16, 2>(1));
            }
            es::slm_block_store<float, 16>(buf + A_BYTES + static_cast<uint32_t>((gi * RT + ri) * 64), mul, al);
        }
    }
    // The block scales of round b: [4 pairs][16 columns]. Past the end of K they read as zero.
    SYCL_ESIMD_FUNCTION es::simd<uint32_t, KB / 64 * 16> scales(int b, int n0) const {
        constexpr unsigned dp = kXnK / 16 - 1u, wh = N - 1u;
        return esx::lsc_load_2d<uint32_t, KB / 64, 16, 1, true, false>(
            reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(N) * kXnK), dp, wh, dp, b * (KB / 64), n0);
    }
    // 16 columns x 32 K; a block past the end of K reads as zero.
    SYCL_ESIMD_FUNCTION es::simd<int8_t, 512> weights(int kb, int n0) const {
        constexpr unsigned wp = kXnK - 1u, wh = N - 1u;
        es::simd<uint32_t, 128> w = esx::lsc_load_2d<uint32_t, 8, 16, 1, false, false>(reinterpret_cast<const uint32_t*>(W), wp, wh, wp, kb * 8, n0);
        return w.template bit_cast_view<int8_t>();
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        constexpr auto al = es::properties{es::alignment<64>};
        const int lid = static_cast<int>(it.get_local_id(0));
        const int cn = lid % NT, ks = lid / NT;
        const int m0 = static_cast<int>(it.get_group(0)) * ROWS, n0 = cn * 16;
        const int b0 = ks * ROUNDS;
        const uint32_t abuf = static_cast<uint32_t>(ks) * 2u * BUF;

        es::simd<float, 128> acc[RT * 2];
        #pragma unroll
        for (int i = 0; i < RT * 2; ++i) acc[i] = 0.0f;
        es::simd<int8_t, 512> next = weights(b0 * KT, n0);
        es::simd<uint32_t, KB / 64 * 16> next_dd = scales(b0, n0);

        stage(cn, m0, b0, true, abuf);
        es::barrier();
        #pragma unroll 1
        for (int i = 0; i < ROUNDS; ++i) {
            const int b = b0 + i;
            if (i + 1 < ROUNDS && b + 1 < BLOCKS) stage(cn, m0, b + 1, false, abuf + static_cast<uint32_t>((i + 1) & 1) * BUF);
            if (b < BLOCKS) {
                const uint32_t buf = abuf + static_cast<uint32_t>(i & 1) * BUF;
                es::simd<uint32_t, KB / 64 * 16> dd = next_dd;
                next_dd = scales(b + 1, n0);
                #pragma unroll 1
                for (int g = 0; g < GB; ++g) {
                    es::simd<float, 16> d[4], pre = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        es::simd<uint32_t, 16> d2 = dd.template select<16, 1>((g * 2 + (j >> 1)) * 16);
                        es::simd<uint16_t, 16> d16 = d2 >> ((j & 1) * 16);
                        d[j] = es::simd<float, 16>(es::simd<hf, 16>(d16.template bit_cast_view<hf>()));
                        pre += d[j];
                    }
                    pre *= -kBias;
                    #pragma unroll
                    for (int ri = 0; ri < RT; ++ri) {
                        es::simd<float, 16> mul = es::slm_block_load<float, 16>(buf + A_BYTES + static_cast<uint32_t>((g * RT + ri) * 64), al);
                        rescale(acc[ri * 2 + 0], mul, pre.template select<8, 1>(0));
                        rescale(acc[ri * 2 + 1], mul, pre.template select<8, 1>(8));
                    }
                    #pragma unroll 1
                    for (int j = 0; j < 4; ++j) {
                        es::simd<int8_t, 512> w = next;
                        next = weights(b * KT + g * 4 + j + 1, n0);
                        es::simd<float, 16> dj = d[0];   // selects: a runtime index would put d in memory
                        if (j == 1) dj = d[1];
                        if (j == 2) dj = d[2];
                        if (j == 3) dj = d[3];
                        #pragma unroll
                        for (int ri = 0; ri < RT; ++ri) {
                            const es::simd<int8_t, 512> a = es::slm_block_load<int8_t, 512>(buf + static_cast<uint32_t>((g * 4 + j) * RT + ri) * 512u, al);
                            add_block(acc[ri * 2 + 0], a, w.template select<256, 1>(0), dj.template select<8, 1>(0));
                            add_block(acc[ri * 2 + 1], a, w.template select<256, 1>(256), dj.template select<8, 1>(8));
                        }
                    }
                }
            }
            es::barrier();
        }
        {   // out of the units of the team's last group
            constexpr unsigned sp = kXnGroups * 4 - 1u;
            const int last = std::min(b0 + ROUNDS, BLOCKS) * GB - 1;
            #pragma unroll
            for (int ri = 0; ri < RT; ++ri) {
                es::simd<float, 16> s = esx::lsc_load_2d<float, 1, 16, 1, false, false>(
                    xn.scale, sp, static_cast<unsigned>(M) - 1u, sp, last, m0 + ri * 16);
                #pragma unroll
                for (int c = 0; c < 16; ++c) acc[ri * 2 + c / 8].template select<16, 1>(c % 8 * 16) *= s;
            }
        }

        // The activation buffers are free now: team 1 leaves its sums there, the next ones add theirs, team 0 comes last.
        const uint32_t part = static_cast<uint32_t>(cn) * PART;
        #pragma unroll 1
        for (int k = 1; k < KS; ++k) {
            if (ks == k)
                #pragma unroll
                for (int i = 0; i < RT * 2; ++i) {   // acc itself stays: carrying it through this loop costs a thread buffer
                    es::simd<float, 128> v = acc[i];
                    if (k > 1) v += es::slm_block_load<float, 128>(part + i * 512u, al);
                    es::slm_block_store<float, 128>(part + i * 512u, v, al);
                }
            es::barrier();
        }
        if (ks == 0)
            #pragma unroll
            for (int i = 0; i < RT * 2; ++i) acc[i] += es::slm_block_load<float, 128>(part + i * 512u, al);
        es::barrier();
        // SiLU(lo) as [ROWS][256] over the same SLM; inject goes out here.
        if (ks == 0) {
            #pragma unroll   // a runtime index would put acc in memory
            for (int ri = 0; ri < RT; ++ri) {
                es::simd<float, 256> sv;
                sv.template select<128, 1>(0)   = acc[ri * 2 + 0] * 0.25f;
                sv.template select<128, 1>(128) = acc[ri * 2 + 1] * 0.25f;
                sv = transpose16(sv);
                if (cn < LO_T) {
                    #pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        es::simd<float, 64> v = sv.template select<64, 1>(h * 64);
                        es::simd<float, 64> y = sigmoid64(v) * v;
                        #pragma unroll
                        for (int r = 0; r < 4; ++r)
                            es::slm_block_store<float, 16>(static_cast<uint32_t>((ri * 16 + h * 4 + r) * (kLr * 4) + cn * 64), es::simd<float, 16>(y.template select<16, 1>(r * 16)), al);
                    }
                } else {
                    #pragma unroll 1
                    for (int r = 0; r < 16; ++r)
                        if (m0 + ri * 16 + r < M)
                            es::block_store<float, 4>(inject + static_cast<size_t>(m0 + ri * 16 + r) * kHc, es::simd<float, 4>(sv.template select<4, 1>(r * 16)));
                }
            }
        }
        es::barrier();
        #pragma unroll 1
        for (int r = lid; r < ROWS; r += WG)
            if (m0 + r < M) {
                es::simd<float, kLr> v;
                v.template select<128, 1>(0)   = es::slm_block_load<float, 128>(static_cast<uint32_t>(r * (kLr * 4)), al);
                v.template select<128, 1>(128) = es::slm_block_load<float, 128>(static_cast<uint32_t>(r * (kLr * 4) + 512), al);
                round_lo_row(lo, m0 + r, v);
            }
    }
};

template <int RT, int KS>
inline sycl::event launch_down_tiled(sycl::queue& q, const uint8_t* W, const void* xn, void* lo, float* inject, int M) {
    using K = HcDownSwapKernel<RT, KS>;
    const size_t groups = static_cast<size_t>((M + K::ROWS - 1) / K::ROWS);
    return q.parallel_for(sycl::nd_range<1>(groups * K::WG, K::WG), K{W, XnRows(const_cast<void*>(xn), M), LoRows(lo, M), inject, M});
}

// Only the tiles that beat the Wave-26O ones, with their split of K, so that the bits stay.
inline sycl::event launch_down(sycl::queue& q, const uint8_t* W, const void* xn, void* lo, float* inject, int M) {
    if (M > 1024) return launch_down_tiled<4, 3>(q, W, xn, lo, inject, M);
    if (M > 768)  return launch_down_tiled<2, 3>(q, W, xn, lo, inject, M);
    return int8::launch_down(q, W, xn, lo, inject, M);
}

// ---------------------------------------------------------------------------------------------------------------------
// HcUpPreMeanInt8Kernel: eight threads of 16 columns x 32 rows. Rows from M on: +0 in the rotated copy, else not written.
template <bool FWHT>
struct HcUpSwapKernel {
    static constexpr int RT = 2, CN = 8, ROWS = RT * 16, BLK = kLr / 32;
    static constexpr uint32_t LINE = CN * 64, SLM = ROWS * LINE;
    static_assert(SLM >= ROWS * kLr);
    const uint8_t* W;
    LoRows lo;
    XnRows xn;
    const int8_t* signs;
    float* cur;
    hf* packed;
    int M, Mpad;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return grf128(); }

    // Block b (0..31) of the four streams' weights: 16 columns x 32 K.
    SYCL_ESIMD_FUNCTION es::simd<int8_t, 512> weights(int b, int e0) const {
        constexpr unsigned wp = kLr - 1u, wh = kXnK - 1u;
        es::simd<uint32_t, 128> w = esx::lsc_load_2d<uint32_t, 8, 16, 1, false, false>(
            reinterpret_cast<const uint32_t*>(W), wp, wh, wp, b % BLK * 8, b / BLK * kE + e0);
        return w.template bit_cast_view<int8_t>();
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        constexpr auto al = es::properties{es::alignment<64>};
        es::slm_init<SLM>();
        const int ln = static_cast<int>(it.get_local_id(0));
        const int c0 = static_cast<int>(it.get_group(0)) * (CN * 16), e0 = c0 + ln * 16;
        const int m0 = static_cast<int>(it.get_group(1)) * ROWS;
        if (m0 >= M) {   // the same for the whole work-group, before any barrier
            if constexpr (FWHT) {
                const es::simd<hf, 128> z = static_cast<hf>(0.0f);
                #pragma unroll 1
                for (int r = m0 + ln; r < m0 + ROWS; r += CN)
                    if (r < Mpad) es::block_store<hf, 128>(packed + static_cast<size_t>(r) * kE + c0, z, al);
            }
            return;
        }
        const hf* D = reinterpret_cast<const hf*>(W + static_cast<size_t>(kXnK) * kLr);
        constexpr unsigned lp = kLr - 1u, xp = kXnK - 1u, sp = kXnGroups * 4 - 1u;
        const unsigned mh = static_cast<unsigned>(M) - 1u;
        const float* mul = lo.mul + m0;

        es::simd<int8_t, 512> next = weights(0, e0);
        #pragma unroll 1
        for (int u = ln; u < RT * BLK; u += CN) {   // SiLU(lo): [BLK][RT] tiles of 16 rows x 32 K (VNNI)
            es::simd<uint32_t, 128> a = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                reinterpret_cast<const uint32_t*>(lo.x), lp, mh, lp, u / RT * 8, m0 + u % RT * 16);
            es::slm_block_store<uint32_t, 128>(static_cast<uint32_t>(u) * 512u, a, al);
        }
        es::simd<uint32_t, ROWS> bad = 0u;   // a NaN anywhere in a row of lo
        #pragma unroll 1
        for (int j = 0; j < kLoGroups; ++j) {
            es::simd<float, ROWS> f = es::block_load<float, ROWS>(mul + static_cast<size_t>(j) * lo.rows, al);
            bad = es::max<uint32_t>(bad, es::simd<uint32_t, ROWS>(f.template bit_cast_view<uint32_t>() & 0x7fffffffu));
        }
        es::barrier();

        es::simd<float, 128> sum[RT * 2];   // [row tile][8 columns][16 rows]
        #pragma unroll
        for (int i = 0; i < RT * 2; ++i) sum[i] = 0.0f;
        #pragma unroll 1
        for (int s = 0; s < kHc; ++s) {
            const int n0 = s * kE + e0;
            es::simd<float, 128> g[RT * 2];
            #pragma unroll
            for (int i = 0; i < RT * 2; ++i) g[i] = 0.0f;
            es::simd<hf, 128> dh = es::block_load<hf, 128>(D + static_cast<size_t>(n0) * BLK, al);   // [16 columns][8 blocks]
            #pragma unroll 1
            for (int j = 0; j < kLoGroups; ++j) {   // a scale group: two weight blocks
                es::simd<float, 32> d;
                d.template select<16, 1>(0)  = es::simd<float, 16>(es::simd<hf, 16>(dh.template select<16, 8>(j * 2)));
                d.template select<16, 1>(16) = es::simd<float, 16>(es::simd<hf, 16>(dh.template select<16, 8>(j * 2 + 1)));
                es::simd<float, 16> pre = (d.template select<16, 1>(0) + d.template select<16, 1>(16)) * -kBias;
                es::simd<float, ROWS> f = es::block_load<float, ROWS>(mul + static_cast<size_t>(j) * lo.rows, al);
                #pragma unroll
                for (int i = 0; i < RT * 2; ++i) rescale(g[i], f.template select<16, 1>(i / 2 * 16), pre.template select<8, 1>(i % 2 * 8));
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int b = j * 2 + h;
                    es::simd<int8_t, 512> w = next;
                    next = weights(s * BLK + b + 1, e0);   // past the last stream: zeros
                    #pragma unroll
                    for (int ri = 0; ri < RT; ++ri) {
                        const es::simd<int8_t, 512> a = es::slm_block_load<int8_t, 512>(static_cast<uint32_t>(b * RT + ri) * 512u, al);
                        add_block(g[ri * 2 + 0], a, w.template select<256, 1>(0), d.template select<8, 1>(h * 16));
                        add_block(g[ri * 2 + 1], a, w.template select<256, 1>(256), d.template select<8, 1>(h * 16 + 8));
                    }
                }
            }
            es::simd<float, ROWS> f = es::block_load<float, ROWS>(mul, al);
            es::simd<float, ROWS> xs = esx::lsc_load_2d<float, 1, ROWS, 1, false, false>(xn.scale, sp, mh, sp, n0 / kXnG, m0);
            xs.merge(sycl::bit_cast<float>(int8::kNanBits), bad > 0x7f800000u);
            #pragma unroll
            for (int ri = 0; ri < RT; ++ri) {
                // [4 dwords][16 rows]: byte c of a dword is column c of its four.
                es::simd<uint32_t, 64> xw = esx::lsc_load_2d<uint32_t, 4, 16, 1, true, false>(
                    reinterpret_cast<const uint32_t*>(xn.x), xp, mh, xp, n0 / 4, m0 + ri * 16);
                es::simd<float, 16> fr = f.template select<16, 1>(ri * 16), xr = xs.template select<16, 1>(ri * 16);
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    es::simd<float, 128>& gi = g[ri * 2 + h];
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) gi.template select<16, 1>(c * 16) *= fr;
                    es::simd<float, 128> sig, x;
                    sig.template select<64, 1>(0)  = int8::sigmoid_fast(gi.template select<64, 1>(0));
                    sig.template select<64, 1>(64) = int8::sigmoid_fast(gi.template select<64, 1>(64));
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        sig.template select<16, 1>(c * 16) *= xr;
                        x.template select<16, 1>(c * 16) = es::simd<float, 16>(es::simd<int8_t, 16>(
                            xw.template bit_cast_view<int8_t>().template select<16, 4>((h * 2 + c / 4) * 64 + c % 4)));
                    }
                    sum[ri * 2 + h] = esx::fma<float, 128>(x, sig, sum[ri * 2 + h]);
                }
            }
        }

        // lo is done with once every thread is here: SLM becomes [32 rows][128 columns], and a thread finishes four rows.
        es::barrier();
        #pragma unroll
        for (int ri = 0; ri < RT; ++ri) {
            es::simd<float, 256> v;
            v.template select<128, 1>(0)   = sum[ri * 2 + 0] * 0.25f;
            v.template select<128, 1>(128) = sum[ri * 2 + 1] * 0.25f;
            v = transpose16(v);
            #pragma unroll
            for (int r = 0; r < 16; ++r)
                es::slm_block_store<float, 16>(static_cast<uint32_t>(ri * 16 + r) * LINE + static_cast<uint32_t>(ln * 64), es::simd<float, 16>(v.template select<16, 1>(r * 16)), al);
        }
        es::barrier();
        es::simd<int8_t, 128> sg;
        if constexpr (FWHT) sg = es::block_load<int8_t, 128>(signs + c0);
        #pragma unroll 1
        for (int r = ln; r < ROWS; r += CN) {
            const int m = m0 + r;
            if (m < M) {
                es::simd<float, 128> row = es::slm_block_load<float, 128>(static_cast<uint32_t>(r) * LINE, al);
                es::block_store<float, 128>(cur + static_cast<size_t>(m) * kE + c0, row, al);
                if constexpr (FWHT) ::b70::detail::fwht_inplace_esimd<128>(row, sg);
                if (FWHT || packed) es::block_store<hf, 128>(packed + static_cast<size_t>(m) * kE + c0, to_half<128>(row), al);
            } else if (FWHT && m < Mpad) {
                es::block_store<hf, 128>(packed + static_cast<size_t>(m) * kE + c0, es::simd<hf, 128>(static_cast<hf>(0.0f)), al);
            }
        }
    }
};

template <bool FWHT>
inline sycl::event launch_up(sycl::queue& q, const uint8_t* W, const void* lo, const void* xn, const int8_t* signs,
                             float* cur, hf* packed, int M, int Mpad) {
    using K = HcUpSwapKernel<FWHT>;
    return q.parallel_for(sycl::nd_range<2>({static_cast<size_t>(kE / 16), static_cast<size_t>(Mpad / K::ROWS)}, {K::CN, 1}),
                          K{W, LoRows(const_cast<void*>(lo), M), XnRows(const_cast<void*>(xn), M), signs, cur, packed, M, Mpad});
}

} // namespace b70::qwen4_hc::swap
#endif // B70_XE_LPG
