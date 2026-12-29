#pragma once
// Wave-21N Track A: Balanced Q5_K shared-expert gate + up + clamped SwiGLU prefill, V6 design
// (wired into deepseek41_graph.hpp behind B70_DSV41_Q5K_DUAL_SH_V6).
//
// Replaces the V4 fused shared-expert prefill (deepseek41_prefill_fast.hpp,
// EsimdDsv41Q5KPrefillV4DualShexpKernel) for sh_gate / sh_up (N = FF = 2304, K = E = 5120) on the
// Balanced prefill buckets M = 256 and M = 512.
//
// Inputs: W_gate and W_up repacked in place by dense_kquant_iq4xs_dpas::repack_dense_to_xmx_gpu_inplace
// (16-column x 256-K tiles of 2816 B, ordered (tile, K block)); X_hf FP16 [M, K] (pitch K). The FP32
// per-32 input sums V4 reads are not needed.
// Outputs: act_hf FP16 [M, N] and, when act_sx is not null, act_sx FP32 [M, N / 32], the same surfaces
// V4 writes (the graph passes rk.sh_g / rk.sh_u to sh_down).
//
// Design (the V6 C1 one of xe2_dsv41_q5k_prefill_v6.hpp, two weights instead of two column tiles):
// per 64-wide K stage the work-group dequantizes its WN gate and WN up tiles once into SLM as scaled
// FP16 VNNI, w = q * hf(d * sc) + hf(-dmin * mn), double-buffered with one barrier per stage. Every
// thread owns a 32-row x 16-column tile of BOTH gate and up (RP = 4 row blocks x 2 weights, 64
// accumulator GRFs) and chains DPAS over the whole K. A work-group is WM = 4 row panels x WN column
// tiles (128 rows x 16 * WN columns), so X is re-read from L2 N / (16 * WN) times.
// C2 is the same kernel launched in half-height row chunks when one launch would need 1 to 1.5 waves
// (M = 512: 16 x 144 = 2304 threads for 2048 resident); rows are independent, so C2 == C1 bit for bit.
//
// Epilogue: g = min(gate, limit), u = max(-limit, min(up, limit)), act = (g / (1 + exp(-g))) * u (the V4
// formula, ESIMD exp), act_hf = RTE FP16 of act saturated to +-65504. act_sx is the FP32 per-32 sum of
// the ROUNDED values float(act_hf) in V4's pairwise tree (columns c and c + 16 first). This differs
// from V4, which sums the unrounded FP32 act: with V6's sums, a V2-V5 sh_down's min term sees the same
// FP16 activations as its main term. Thread pairs (2i, 2i + 1) of a work-group row own the two
// 16-column halves of each 32-column block; the odd thread hands its FP16 tile to the even one
// through the SLM stage buffer the last DPAS stage does not read (one extra barrier).
//
// Numerics: Balanced only, NOT bit-identical to V4 (weights rounded to FP16 once after the scale fold,
// min term against FP16 X instead of the FP32 sums). Precondition as V6: |d * sc * 31| and |dmin * mn|
// below 65504. Gate: cosine vs an FP32 reference in test_dsv41_w21n_q5k_dual_shexp_v6_gpu.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

#ifndef B70_SHARED_HOST_ONLY
#include "device.hpp"
#endif
#include "xe2_dsv41_q5k_prefill_v6.hpp"

namespace b70::dsv41_q5k_dual_shexp_v6 {

inline constexpr uint32_t kTileBytes = ::b70::dsv41_q5k_v6::kTileBytes;  // 16 columns x 256 K, 2816 B
inline constexpr size_t kMax2d = ::b70::dsv41_q5k_v6::kMax2d;
inline constexpr int kFf = 2304, kEmbd = 5120;  // DeepSeek-V4.1 shared expert: N = FF, K = E
inline constexpr int kWm = 4;                   // row panels per work-group (128 rows)
inline constexpr int kRowsWg = kWm * 32;
inline constexpr long kResidentThreads = 2048;  // 32 Xe-cores x 64 threads at GRF 128

// One thread per 32-row x 16-column (gate + up) tile.
inline constexpr long dual_threads(int N, int M) noexcept {
    return (N < 16 || M < 1) ? 0 : (long(M) + 31) / 32 * long(N / 16);
}
// C2 rows per launch (a multiple of 128), or 0 for one launch: split when one launch needs between
// one and 1.5 waves of resident threads (same rule as dsv41_q5k_v6::c2_rows_per_launch).
inline constexpr int c2_rows_per_launch(int N, int M) noexcept {
    const long t = dual_threads(N, M);
    if (t <= kResidentThreads || t > kResidentThreads + kResidentThreads / 2) return 0;
    const int rows = ((M + 1) / 2 + kRowsWg - 1) / kRowsWg * kRowsWg;
    return rows < M ? rows : 0;
}

// Launch configuration: 0 = keep V4, else WN * 10 + C where C = 1 (one launch) or 2 (C2 wave split).
// Exact Balanced buckets only. Card-4 measurements (test_dsv41_w21n_q5k_dual_shexp_v6_gpu, cold
// 40-slot rotational A B B A vs try_launch_dsv41_q5k_dual_shexp_prefill_v4, two independent runs):
// C2 WN=2 wins at M=512 (1.32x) and C1 WN=2 wins at M=256 (1.73x).
inline constexpr int q5k_dual_sh_v6_cfg(int N, int K, int M) noexcept {
    if (N != kFf || K != kEmbd) return 0;
    if (M == 512) return 22;
    if (M == 256) return 21;
    return 0;
}
inline constexpr int cfg_wn(int cfg) noexcept { return cfg / 10; }
inline constexpr bool cfg_c2(int cfg) noexcept { return cfg % 10 == 2; }
inline constexpr bool wn_ok(int N, int wn) noexcept {
    return (wn == 2 || wn == 4 || wn == 8) && N >= 32 && N % 32 == 0 && (N / 16) % wn == 0;
}

// I/O for one launch. act_sx may be null; every other pointer is required. All bases 64-byte
// aligned; the outputs may not overlap each other or any input.
inline bool valid_dual_shexp_v6_io(const void* wg, const void* wu, const void* x_hf, const void* act_hf,
                                   const void* act_sx, float clamp_limit, int M, int N, int K) noexcept {
    if (!wg || !wu || !x_hf || !act_hf || M < 1 || N < 32 || N % 32 || K < 256 || K % 256 ||
        size_t(M) > kMax2d || size_t(K) * 2u > kMax2d || size_t(N) * 2u > kMax2d ||
        !(clamp_limit > 0.0f) || !(clamp_limit <= std::numeric_limits<float>::max()))
        return false;
    if ((uintptr_t(wg) | uintptr_t(wu) | uintptr_t(x_hf) | uintptr_t(act_hf) | uintptr_t(act_sx)) & 63u)
        return false;
    const size_t wb = size_t(N / 16) * size_t(K / 256) * kTileBytes;
    const size_t xb = size_t(M) * size_t(K) * 2u, hb = size_t(M) * size_t(N) * 2u;
    const size_t sb = act_sx ? size_t(M) * size_t(N / 32) * 4u : 0u;
    const void* ptr[] = {wg, wu, x_hf, act_hf, act_sx};
    const size_t len[] = {wb, wb, xb, hb, sb};
    for (int i = 0; i < 5; ++i)
        if (ptr[i] && len[i] > UINTPTR_MAX - uintptr_t(ptr[i])) return false;
    for (int o = 3; o < 5; ++o)
        for (int a = 0; a < 5; ++a)
            if (a != o && ::b70::dsv41_q5k_v6::ranges_overlap(ptr[o], len[o], ptr[a], len[a])) return false;
    return true;
}

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)

template<int WN>
struct EsimdDsv41Q5KDualShexpV6Kernel {
    static constexpr int WM = kWm, RP = 4, TN = 2 * WN, THREADS = WM * WN;
    static_assert(WN == 2 || WN == 4 || WN == 8, "even WN pairs the two halves of every 32-column block");
    static_assert(THREADS == 2 * TN, "one (tile, K-half) unpack unit per thread");
    static constexpr uint32_t K16 = 512u;            // 16 K x 16 columns of FP16 VNNI
    static constexpr uint32_t TILE_STAGE = 4u * K16;  // 64 K per stage
    static constexpr uint32_t STAGE = TN * TILE_STAGE;
    static constexpr uint32_t SLM = 2u * STAGE;
    static constexpr uint32_t XCHG = 1024u;           // 32 x 16 FP16 tile per thread
    static_assert(SLM <= 64u * 1024u);
    static_assert(uint32_t(THREADS) * XCHG <= STAGE, "act_sx exchange fits in the idle stage buffer");

    const uint8_t* WG;
    const uint8_t* WU;
    const sycl::half* X;
    sycl::half* AH;
    float* AS;
    float limit;
    int M, N, K;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace dp = dense_kquant_iq4xs_dpas;
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        using hf = sycl::half;
        es::slm_init<SLM>();
        const int lane = int(it.get_local_id(0)), tn = lane % WN, tm = lane / WN;
        const int nb = K / 256, stages = K / 64;
        const int tile0 = int(it.get_group(0)) * WN;
        const int row0 = (int(it.get_group(1)) * WM + tm) * 32;
        const bool active = row0 < M;
        const unsigned mh = unsigned(M - 1), xw = unsigned(K * 2 - 1);

        // Unpack unit of this thread: SLM tile t (gate tiles 0..WN-1, up tiles WN..2WN-1), K half h.
        const int t = lane >> 1, h = lane & 1;
        const uint32_t* tsrc = reinterpret_cast<const uint32_t*>(
            (t < WN ? WG : WU) + size_t(tile0 + t % WN) * size_t(nb) * kTileBytes);

        es::simd<float, 128> acc[2][RP];  // [gate, up][row block]
        #pragma unroll
        for (int w = 0; w < 2; ++w)
            #pragma unroll
            for (int r = 0; r < RP; ++r) acc[w][r] = 0.0f;

        auto load_unit = [&](int s, es::simd<uint32_t, 64>& hdr, es::simd<uint32_t, 64>& qh,
                             es::simd<uint32_t, 64>& ql) SYCL_ESIMD_FUNCTION {
            const uint32_t* src = tsrc + size_t(s >> 2) * (kTileBytes / 4u);
            hdr = dp::load_stream_cached<uint32_t, 64>(src);
            qh = dp::load_stream_cached<uint32_t, 64>(src + 64 + h * 64);
            ql = dp::load_stream_cached<uint32_t, 64>(src + 192 + (s & 3) * 128 + h * 64);
        };
        auto store_unit = [&](int s, uint32_t buf, es::simd<uint32_t, 64> hdr, es::simd<uint32_t, 64> qh,
                              es::simd<uint32_t, 64> ql) SYCL_ESIMD_FUNCTION {
            const int grp = s & 3;
            es::simd<float, 16> d1, dm1, d2, dm2;
            dp::decode_k45_scales_16(hdr, grp, d1, dm1, d2, dm2);
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                es::simd<hf, 256> bw;
                dp::unpack_k45_vnni_16<true>(
                    ql.template select<16, 1>(0), ql.template select<16, 1>(16),
                    ql.template select<16, 1>(32), ql.template select<16, 1>(48),
                    qh.template select<16, 1>(0), qh.template select<16, 1>(16),
                    qh.template select<16, 1>(32), qh.template select<16, 1>(48), sub * 4, grp * 2 + sub, bw);
                es::simd<hf, 16> s16(sub ? d2 : d1);
                es::simd<hf, 16> m16(sub ? -dm2 : -dm1);
                // VNNI: element 2c + j of every 32-wide chunk belongs to column c.
                const es::simd<hf, 32> s32 = s16.template replicate_vs_w_hs<16, 1, 2, 0>(0);
                const es::simd<hf, 32> m32 = m16.template replicate_vs_w_hs<16, 1, 2, 0>(0);
                #pragma unroll
                for (int c = 0; c < 8; ++c) {
                    es::simd<hf, 32> v = bw.template select<32, 1>(c * 32);
                    bw.template select<32, 1>(c * 32) = v * s32 + m32;
                }
                es::simd<uint32_t, 128> u = bw.template bit_cast_view<uint32_t>();
                const uint32_t off = buf + uint32_t(t) * TILE_STAGE + uint32_t(sub * 2 + h) * K16;
                es::slm_block_store<uint32_t, 64>(off, u.template select<64, 1>(0));
                es::slm_block_store<uint32_t, 64>(off + 256u, u.template select<64, 1>(64));
            }
        };
        auto compute = [&](int s, uint32_t buf) SYCL_ESIMD_FUNCTION {
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                es::simd<hf, 512> a = esx::lsc_load_2d<hf, 16, 32, 1, false, false>(
                    X, xw, mh, xw, s * 64 + kk * 16, row0);
                #pragma unroll
                for (int w = 0; w < 2; ++w) {
                    es::simd<uint32_t, 128> ub =
                        dp::load_local<uint32_t, 128>(buf + uint32_t(w * WN + tn) * TILE_STAGE + uint32_t(kk) * K16);
                    const es::simd<hf, 256> bw = ub.template bit_cast_view<hf>();
                    #pragma unroll
                    for (int r = 0; r < RP; ++r) {
                        const es::simd<hf, 128> ar = a.template select<128, 1>(r * 128);
                        acc[w][r] = es::xmx::dpas<8, 8, float>(acc[w][r], bw, ar);
                    }
                }
            }
        };

        {
            es::simd<uint32_t, 64> hdr, qh, ql;
            load_unit(0, hdr, qh, ql);
            store_unit(0, 0u, hdr, qh, ql);
        }
        es::barrier();
        #pragma nounroll
        for (int s = 0; s + 1 < stages; ++s) {
            const uint32_t cur = uint32_t(s & 1) * STAGE;
            es::simd<uint32_t, 64> hdr, qh, ql;
            load_unit(s + 1, hdr, qh, ql);
            if (active) compute(s, cur);
            store_unit(s + 1, STAGE - cur, hdr, qh, ql);
            es::barrier();
        }
        const uint32_t last = uint32_t((stages - 1) & 1) * STAGE;
        if (active) compute(stages - 1, last);

        // Epilogue. The other stage buffer was last read by compute(stages - 2), before the final
        // loop barrier, and is never written again: both threads of each 32-column block write their
        // rounded FP16 tiles there so nothing stays live across the array/barrier.
        const uint32_t idle = STAGE - last;
        const bool odd = (tn & 1) != 0;
        const int col0 = (tile0 + tn) * 16;
        const unsigned hw = unsigned(N * 2 - 1);
        if (active) {
            const uint32_t xw_slm = idle + uint32_t(lane) * XCHG;
            #pragma unroll
            for (int r = 0; r < RP; ++r) {
                const auto g = es::min(acc[0][r], limit);
                const auto u = es::max(es::min(acc[1][r], limit), -limit);
                const es::simd<float, 128> a = (g / (1.0f + es::exp(-g))) * u;
                es::simd<hf, 128> hv = es::min(es::max(a, -65504.0f), 65504.0f);
                const int row = row0 + r * 8;
                if (row < M) {
                    if (row + 8 <= M)
                        esx::lsc_store_2d<hf, 16, 8>(AH, hw, mh, hw, unsigned(col0), unsigned(row), hv);
                    else
                        for (int i = 0; i < M - row; ++i)
                            es::block_store<hf, 16>(AH + size_t(row + i) * N + col0,
                                                    hv.template select<16, 1>(i * 16));
                }
                if (AS) {
                    const es::simd<uint32_t, 64> u32 = hv.template bit_cast_view<uint32_t>();
                    es::slm_block_store<uint32_t, 64>(xw_slm + uint32_t(r) * 256u, u32);
                }
            }
        }
        if (!AS) return;  // uniform kernel argument: every thread of the work-group takes the same path
        es::barrier();
        if (!active || odd) return;
        const uint32_t xe = idle + uint32_t(lane) * XCHG;
        const uint32_t xo = xe + XCHG;
        #pragma unroll
        for (int r = 0; r < RP; ++r) {
            const int row = row0 + r * 8;
            if (row >= M) continue;
            es::simd<uint32_t, 64> pe = dp::load_local<uint32_t, 64>(xe + uint32_t(r) * 256u);
            es::simd<uint32_t, 64> po = dp::load_local<uint32_t, 64>(xo + uint32_t(r) * 256u);
            const es::simd<hf, 128> he = pe.template bit_cast_view<hf>();
            const es::simd<hf, 128> ho = po.template bit_cast_view<hf>();
            // V4 / host_block_sum32 tree: columns c and c + 16 first, then adjacent pairs.
            es::simd<float, 128> pair = es::simd<float, 128>(he) + es::simd<float, 128>(ho);
            es::simd<float, 64> v8 = pair.template select<64, 2>(0) + pair.template select<64, 2>(1);
            es::simd<float, 32> v4 = v8.template select<32, 2>(0) + v8.template select<32, 2>(1);
            es::simd<float, 16> v2 = v4.template select<16, 2>(0) + v4.template select<16, 2>(1);
            const es::simd<float, 8> sum = v2.template select<8, 2>(0) + v2.template select<8, 2>(1);
            const es::simd<uint32_t, 8> idx(0u, 1u);
            const es::simd<uint32_t, 8> offs = idx * uint32_t(N / 32 * 4);
            const es::simd_mask<8> mask = es::simd<int, 8>(idx) < (M - row);
            es::scatter<float, 8>(AS + size_t(row) * (N / 32) + col0 / 32, offs, sum, mask);
        }
    }
};

template<int WN>
inline sycl::event launch_dual_shexp_v6_wn(sycl::queue& q, const uint8_t* wg, const uint8_t* wu,
                                           const sycl::half* x_hf, sycl::half* act_hf, float* act_sx,
                                           float limit, int M, int N, int K) {
    using Kernel = EsimdDsv41Q5KDualShexpV6Kernel<WN>;
    const size_t n_wg = size_t(N / 16 / WN);
    const size_t m_wg = (size_t(M) + kRowsWg - 1) / kRowsWg;
    const sycl::nd_range<2> grid({n_wg * Kernel::THREADS, m_wg}, {size_t(Kernel::THREADS), 1});
    return ::b70::prof_emit(q.parallel_for(grid, Kernel{wg, wu, x_hf, act_hf, act_sx, limit, M, N, K}));
}

// Explicit launch (used by the gate to screen WN and C1 / C2). Throws on invalid arguments.
inline sycl::event launch_dsv41_q5k_dual_shexp_v6(sycl::queue& q, const void* W_gate, const void* W_up,
                                                  const sycl::half* X_hf, sycl::half* act_hf, float* act_sx,
                                                  float clamp_limit, int M, int N, int K, int wn, bool c2) {
    if (!q.is_in_order() || !wn_ok(N, wn) ||
        !valid_dual_shexp_v6_io(W_gate, W_up, X_hf, act_hf, act_sx, clamp_limit, M, N, K))
        throw std::invalid_argument("DSV41 Q5_K dual shexp V6 invalid launch arguments");
    const auto* wg = static_cast<const uint8_t*>(W_gate);
    const auto* wu = static_cast<const uint8_t*>(W_up);
    const int rows = c2 ? c2_rows_per_launch(N, M) : 0;
    const int step = rows ? rows : M;
    sycl::event ev;
    for (int r0 = 0; r0 < M; r0 += step) {
        const size_t r = size_t(r0);
        const int m = M - r0 < step ? M - r0 : step;
        const sycl::half* x = X_hf + r * size_t(K);
        sycl::half* ah = act_hf + r * size_t(N);
        float* as = act_sx ? act_sx + r * size_t(N / 32) : nullptr;
        switch (wn) {
            case 8: ev = launch_dual_shexp_v6_wn<8>(q, wg, wu, x, ah, as, clamp_limit, m, N, K); break;
            case 4: ev = launch_dual_shexp_v6_wn<4>(q, wg, wu, x, ah, as, clamp_limit, m, N, K); break;
            default: ev = launch_dual_shexp_v6_wn<2>(q, wg, wu, x, ah, as, clamp_limit, m, N, K); break;
        }
    }
    return ev;
}

#endif  // !B70_SHARED_HOST_ONLY && !B70_XE_LPG

#ifndef B70_SHARED_HOST_ONLY
// Graph entry: false (nothing launched) unless the bucket is enabled in q5k_dual_sh_v6_cfg and the
// I/O is valid. Same output surfaces as try_launch_dsv41_q5k_dual_shexp_prefill_v4 minus its sx input.
inline bool try_launch_dsv41_q5k_dual_shexp_prefill_v6(sycl::queue& q, const void* W_gate, const void* W_up,
                                                       const sycl::half* X_hf, sycl::half* act_hf, float* act_sx,
                                                       float clamp_limit, int M, int N, int K) {
#ifdef B70_XE_LPG
    (void)q; (void)W_gate; (void)W_up; (void)X_hf; (void)act_hf; (void)act_sx; (void)clamp_limit;
    (void)M; (void)N; (void)K;
    return false;
#else
    const int cfg = q5k_dual_sh_v6_cfg(N, K, M);
    if (!cfg || !q.is_in_order() || !wn_ok(N, cfg_wn(cfg)) ||
        !valid_dual_shexp_v6_io(W_gate, W_up, X_hf, act_hf, act_sx, clamp_limit, M, N, K))
        return false;
    launch_dsv41_q5k_dual_shexp_v6(q, W_gate, W_up, X_hf, act_hf, act_sx, clamp_limit, M, N, K, cfg_wn(cfg),
                                   cfg_c2(cfg));
    return true;
#endif
}
#else
// Host-only builds have no SYCL queue type; any queue-like argument gets the no-launch stub.
template<class Queue>
inline bool try_launch_dsv41_q5k_dual_shexp_prefill_v6(Queue&, const void*, const void*, const void*, void*, float*,
                                                       float, int, int, int) {
    return false;
}
#endif

}  // namespace b70::dsv41_q5k_dual_shexp_v6
