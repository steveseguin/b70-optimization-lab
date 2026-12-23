#pragma once
// Wave-26T: dense Q5_K projections of the Qwen4 prefill (Balanced / Speed). In UD-Q4_K_XL that is all of blk.40, the MTP
// layer: eh_proj, hc_*_up, Q / K / V / O and the shared expert.
//
// The weights are the ones launch_dense_dpas_m8() reads: at load, set_weight_quality_layout() turns every eligible dense
// Q5_K matrix in place into tiles of 16 columns x 256 K (2816 bytes, ordered [N / 16][K / 256]; dense_dpas_repacked).
// They are neither raw Q5_K nor Q5_K_P. That launcher only shares weights between rows for some shapes; the others,
// eh_proj and hc_*_up among them, take one launch per 8 rows. Here one launch covers up to 1024 rows.
//
// Same scheme as qwen4_q8p::Kernel: a work-group decodes the weights w = FP16(q d sc - dmin m) into SLM, two buffers
// in turn, and its threads chain FP16 DPAS over all of K into FP32 sums. No permanent memory; the input is an
// FP16 copy of the rows in the XMX scratch. Not bit-identical to the former path, which applies the scales and
// the minimums to the sums in FP32. Inputs are clamped to +-65504, NaN stays NaN; decoded weights assume FP16 range
// (real LLM Q5_K blocks stay well inside +-65504; extreme synthetic d/dmin can overflow to +-Inf).
//
// Launchers take raw pointers and return the last event. B70_QWEN4_Q5K_PREFILL_FAST=0 restores the former path.
#include "qwen4_q8p_prefill_fast.hpp"
#include "xe2_dense_kquant_iq4xs_dpas_m8.hpp"
#include <algorithm>
#include <cstdlib>
#include <string_view>

#ifndef B70_XE_LPG
namespace b70::qwen4_q5k {

namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
namespace dk  = ::b70::dense_kquant_iq4xs_dpas;
using hf = sycl::half;

inline constexpr int kTileDwords = 16 * 176 / 4;   // [16 d|dmin, 48 scales, 128 high bits, 512 low nibbles]

// A work-group owns 8 MT WM rows x 16 NT WN columns, a thread 8 MT rows x 16 NT columns.
template <int MT_, int NT, int WM, int WN, int KC>
struct Kernel {
    static constexpr int MT = MT_, kWM = WM, kWN = WN, WG = WM * WN, ROWS = MT * 8 * WM, COLS = NT * 16 * WN, CT = NT * WN;
    static constexpr uint32_t BUF = COLS * KC * 2, SLM = 2 * BUF;
    static_assert((KC == 128 || KC == 256) && SLM <= 2048 * WG && NT <= 2 && MT <= 4 && WG <= 64);
    const uint32_t* W;
    const hf* X;
    float* Y;
    int N, K, M;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return qwen4_hc::grf128(); }

    // Decode [KC][COLS] weights from (k0, n0) into SLM: [KC / 16][CT] VNNI tiles of 16 x 16. A unit is one column tile and
    // the K half h of both 32-K sub-blocks that share a byte of low nibbles.
    SYCL_ESIMD_FUNCTION void stage(int t, int n0, int k0, uint32_t buf) const {
        constexpr auto al = es::properties{es::alignment<64>};
        #pragma unroll 1
        for (int u = t; u < CT * (KC / 32); u += WG) {
            const int c = u % CT, h = (u / CT) & 1, g = u / CT / 2, k = k0 + g * 64, grp = (k / 64) & 3;
            const uint32_t* src = W + (static_cast<size_t>(n0 / 16 + c) * (K / 256) + k / 256) * kTileDwords;
            es::simd<uint32_t, 64> hdr = es::block_load<uint32_t, 64>(src, al);
            es::simd<uint32_t, 64> qh  = es::block_load<uint32_t, 64>(src + 64 + h * 64, al);
            es::simd<uint32_t, 64> ql  = es::block_load<uint32_t, 64>(src + 192 + grp * 128 + h * 64, al);
            es::simd<float, 16> s0, m0, s1, m1;
            dk::decode_k45_scales_16(hdr, grp, s0, m0, s1, m1);
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                es::simd<hf, 256> v;
                dk::unpack_k45_vnni_16<true>(
                    ql.template select<16, 1>(0), ql.template select<16, 1>(16), ql.template select<16, 1>(32), ql.template select<16, 1>(48),
                    qh.template select<16, 1>(0), qh.template select<16, 1>(16), qh.template select<16, 1>(32), qh.template select<16, 1>(48),
                    sub * 4, grp * 2 + sub, v);
                // FP32 until the weight is complete: with FP16 scales the difference has 2-5 times the error.
                es::simd<float, 32> s, m;
                s.template select<16, 2>(0) = sub ? s1 : s0;
                s.template select<16, 2>(1) = sub ? s1 : s0;
                m.template select<16, 2>(0) = sub ? m1 : m0;
                m.template select<16, 2>(1) = sub ? m1 : m0;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const es::simd<float, 32> qi(es::simd<hf, 32>(v.template select<32, 1>(i * 32)));
                    v.template select<32, 1>(i * 32) = es::simd<hf, 32>(es::simd<float, 32>(qi * s - m));
                }
                const uint32_t o = buf + static_cast<uint32_t>((g * 4 + sub * 2 + h) * CT + c) * 512u;
                es::slm_block_store<hf, 128>(o, v.template select<128, 1>(0), al);
                es::slm_block_store<hf, 128>(o + 256u, v.template select<128, 1>(128), al);
            }
        }
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        constexpr auto al = es::properties{es::alignment<64>};
        const int ln = static_cast<int>(it.get_local_id(0)), lm = static_cast<int>(it.get_local_id(1)), t = lm * WN + ln;
        const int gn0 = static_cast<int>(it.get_group(0)) * COLS, n0 = gn0 + ln * NT * 16;
        const int m0 = static_cast<int>(it.get_group(1)) * ROWS + lm * MT * 8;
        const bool live = m0 < M;   // the others still decode their share and meet every barrier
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

template <class Kr>
inline sycl::event launch_tiled(sycl::queue& q, const uint8_t* W, const hf* X, float* Y, int N, int K, int M) {
    const size_t gn = static_cast<size_t>(N / Kr::COLS), gm = static_cast<size_t>((M + Kr::ROWS - 1) / Kr::ROWS);
    return q.parallel_for(sycl::nd_range<2>({gn * Kr::kWN, gm * Kr::kWM}, {Kr::kWN, Kr::kWM}),
                          Kr{reinterpret_cast<const uint32_t*>(W), X, Y, N, K, M});
}

// Y [M, N] = X [M, K] . W^T, for an FP16 plane X.
inline sycl::event launch_f16(sycl::queue& q, const uint8_t* W, const hf* X, float* Y, int N, int K, int M) {
    const size_t out = static_cast<size_t>(N) * M;   // few outputs: smaller tiles, so that more hardware threads have work
    if (out <= size_t(1) << 18) return launch_tiled<Kernel<2, 1, 8, 1, 256>>(q, W, X, Y, N, K, M);
    if (out <= size_t(1) << 20) return launch_tiled<Kernel<2, 2, 16, 1, 256>>(q, W, X, Y, N, K, M);
    if (K >= 4096) return launch_tiled<Kernel<4, 2, 16, 1, 256>>(q, W, X, Y, N, K, M);
    return launch_tiled<Kernel<4, 2, 8, 1, 128>>(q, W, X, Y, N, K, M);
}

inline size_t scratch_elems(int K, int M) { return qwen4_q8p::pack_elems(K, M); }

// The same for an FP32 X. scratch holds scratch_elems(K, M) halves. `emit` gets every event but the last.
template <class Emit>
inline sycl::event launch_f32(sycl::queue& q, const uint8_t* W, const float* X, hf* scratch, float* Y, int N, int K, int M,
                              Emit&& emit) {
    for (int m = 0;; m += qwen4_q8p::kSliceRows) {
        const int rows = std::min(M - m, qwen4_q8p::kSliceRows);
        emit(qwen4_q8p::launch_pack(q, X + static_cast<size_t>(m) * K, scratch, rows, K));
        sycl::event e = launch_f16(q, W, scratch, Y + static_cast<size_t>(m) * N, N, K, rows);
        if (m + rows == M) return e;
        emit(std::move(e));
    }
}

// Unset or anything but 0 / false / off / no, in any case, is on.
inline bool flag_on(const char* v) {
    if (!v) return true;
    const std::string_view s(v);
    for (const std::string_view off : {"0", "false", "off", "no"})
        if (s.size() == off.size() && std::equal(s.begin(), s.end(), off.begin(), [](char a, char b) {
                return (a >= 'A' && a <= 'Z' ? static_cast<char>(a - 'A' + 'a') : a) == b; })) return false;
    return true;
}
inline bool enabled() {
    static const bool on = flag_on(std::getenv("B70_QWEN4_Q5K_PREFILL_FAST"));
    return on;
}

inline constexpr int kMinRows = 64;
inline bool shape_ok(int N, int K, int M) {
    return N >= 256 && N % 32 == 0 && K >= 256 && K % 256 == 0 && M >= kMinRows &&
           N < (1 << 22) && K < (1 << 23) && M < (1 << 24);   // 2D surface limits
}

// W: a Q5_K matrix [N, K] in the tile layout above. The caller checks the type, the layout and the quality mode.
inline bool applicable(const sycl::queue& q, const void* W, const void* X, const void* Y, int N, int K, int M) {
    return enabled() && !::b70::verify_mode_on() && q.is_in_order() && shape_ok(N, K, M) &&
           qwen4_q8p::aligned(W) && qwen4_q8p::aligned(X) && qwen4_q8p::aligned(Y) &&
           q.get_device().get_info<sycl::info::device::local_mem_size>() >= 32 * 1024;
}

} // namespace b70::qwen4_q5k
#endif // B70_XE_LPG
