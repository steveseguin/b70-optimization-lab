#pragma once
// Wave-21M Track A (Z161): Balanced Q5_K FP16-XMX DPAS prefill V6 (opt-in, not wired into the graph).
//
// Input contract is the V2-V5 one (deepseek41_prefill_fast.hpp): Q5_K weights repacked in place by
// dense_kquant_iq4xs_dpas::repack_dense_to_xmx_gpu_inplace (16-column x 256-K tiles of 2816 B,
// ordered (tile, K block)), X prepacked FP16 [M, x_pitch]. V6 does not read the FP32 per-32 sums.
// Outputs: FP32 Y [M, y_pitch] and/or (CAT_HF, grouped wo_a) FP16 YH + per-32 FP32 sums YS, the
// same surfaces V4/V5 write, so V6 wo_a output can feed any wo_b kernel.
//
// C1 ("fold"): per 64-wide K stage the work-group dequantizes its 2 * WN weight tiles once into SLM
// as *scaled* FP16 VNNI, w = q * hf(d * sc) + hf(-dmin * mn), double-buffered with one barrier per
// stage; each thread issues the next stage's weight loads before its DPAS and unpacks after them.
// Every thread owns a 32-row x 32-column register tile (RP = 4 row blocks x NT = 2 column tiles,
// 64 accumulator GRFs) and chains DPAS over the whole K: no per-32 FP32 scale/min epilogue, no sx
// loads, no per-panel scale decode. A work-group is WM = 4 row panels x WN column panels
// (128 rows x 32 * WN columns), so X is re-read from L2 N / (32 * WN) times instead of N / 32.
//
// Numerics: Balanced only, NOT bit-identical to V2-V5. Each weight is rounded to FP16 once after the
// scale fold (the scale and min are FP16-rounded first), and the min term multiplies FP16 X rather
// than the FP32 per-32 sums. Precondition: |d * sc * 31| and |dmin * mn| stay below 65504 (true for
// any real Q5_K tensor). Gate: cosine vs an FP32 reference in test_dsv41_w21m_q5k_pf_v6_gpu.

#include <cstddef>
#include <cstdint>
#include <stdexcept>

#ifndef B70_SHARED_HOST_ONLY
#include "xe2_dense_kquant_iq4xs_dpas_m8.hpp"
#endif

namespace b70::dsv41_q5k_v6 {

inline constexpr uint32_t kTileBytes = 16u * 176u;  // one repacked 16-column Q5_K x 256-K tile
inline constexpr int kWm = 4;                       // C1 row panels per work-group (128 rows)
inline constexpr int kRowsWg = kWm * 32;
inline constexpr size_t kMax2d = size_t(1) << 24;

// C1 column panels per work-group. Largest WN in {8, 4, 2, 1} that divides N / 32 and still gives
// >= 64 work-groups; else the largest giving >= 32 (one per Xe-core); else the narrowest.
inline constexpr int c1_wn(int N, int M, int G) noexcept {
    if (N < 32 || N % 32 || M < 1 || G < 1) return 0;
    const long m_wg = (long(M) + kRowsWg - 1) / kRowsWg;
    for (int floor_wg : {64, 32})
        for (int wn : {8, 4, 2, 1})
            if (N % (32 * wn) == 0 && long(N / (32 * wn)) * G * m_wg >= floor_wg) return wn;
    return 1;
}

// C2 ("wave split"): the C1 kernel, launched in row chunks when one launch would need between one
// and 1.5 waves of resident threads. A C1 thread owns a 32 x 32 output tile, so a launch has
// ceil(M / 32) * (N / 32) * G threads; B70 keeps 32 Xe-cores x 64 (GRF 128) = 2048 resident, and
// C1's SLM (8 * WN KiB per 4 * WN threads) never lowers that. Between 1 and 1.5 waves the tail
// wave runs a few hundred threads on idle cores (Card-4 C1 ABBA, N = 5120 at M = 512: 2560 threads,
// 62 TFLOPS vs 74 at M = 256). Two half-height launches each fit in one wave. Every output row is
// computed independently with the same K order, so C2 is bit-identical to C1.
inline constexpr long kResidentThreads = 2048;
inline constexpr long c1_threads(int N, int M, int G) noexcept {
    return (N < 32 || M < 1 || G < 1) ? 0 : (long(M) + 31) / 32 * long(N / 32) * G;
}
// Rows per launch (a multiple of 128), or 0 for one launch.
inline constexpr int c2_rows_per_launch(int N, int M, int G) noexcept {
    const long t = c1_threads(N, M, G);
    if (t <= kResidentThreads || t > kResidentThreads + kResidentThreads / 2) return 0;
    const int rows = ((M + 1) / 2 + kRowsWg - 1) / kRowsWg * kRowsWg;
    return rows < M ? rows : 0;
}

// Card-4 dispatch table (test_dsv41_w21m_q5k_pf_v6_gpu, cold 40-slot rotational A B B A vs the shipped
// V2-V5 dispatch with every flag on, two independent runs, 2026-12-15). Returns 2 to launch
// launch_dsv41_q5k_v6_c2 (C1 wherever no split applies), 0 to keep the shipped dispatch. Exact-M
// buckets only, each >= 1.08x in both runs; the comments give run-1 M = 512 / M = 256 speedups.
// V6 is Balanced-only and changes Balanced output bits vs V2-V5 (cosine >= 0.9999998 vs FP32).
inline constexpr int q5k_v6_cfg(int N, int K, int G, int M) noexcept {
    if (M != 256 && M != 512) return 0;
    if (G == 8) return N == 1024 && K == 4096 ? 2 : 0;   // wo_a 1.54x / 1.53x
    if (G != 1) return 0;
    if (N == 5120 && K == 8192) return 2;                  // wo_b 1.43x / 2.09x
    if (N == 32768 && K == 1280) return 2;                 // wq_b 1.32x / 1.43x
    if (N == 5120 && K == 2304) return 2;                  // sh_down 1.27x / 1.90x
    if (N == 512 && K == 5120) return M == 512 ? 2 : 0;    // wkv 1.18x; M = 256 is off the Q5_K fast path
    if (N == 1280 && K == 5120) return M == 256 ? 2 : 0;   // wq_a 1.15x at 256; 1.06x at 512 stays V5
    return 0;
}

inline bool ranges_overlap(const void* a, size_t an, const void* b, size_t bn) noexcept {
    if (!a || !b || !an || !bn) return false;
    const uintptr_t x = uintptr_t(a), y = uintptr_t(b);
    return x < y + bn && y < x + an;
}

// I/O for one V6 launch. Grouped (G = 8) means wo_a: group g reads X columns [g*K, g*K+K) and
// writes Y/YH columns [g*N, g*N+N) and YS columns [g*N/32, ...). Y may be null only with YH + YS.
inline bool valid_v6_io(const void* W, const void* X, const void* Y, const void* YH, const void* YS,
                        int M, int N, int K, int G, int x_pitch, int y_pitch) noexcept {
    if (!W || !X || (!Y && !(YH && YS)) || bool(YH) != bool(YS) || M < 1 || N < 32 || N % 32 ||
        K < 256 || K % 256 || (G != 1 && G != 8) || x_pitch < G * K || y_pitch < G * N ||
        x_pitch % 32 || y_pitch % 32 || size_t(M) > kMax2d || size_t(x_pitch) * 2u > kMax2d ||
        size_t(y_pitch) * 4u > kMax2d)
        return false;
    if ((uintptr_t(W) | uintptr_t(X) | uintptr_t(Y) | uintptr_t(YH) | uintptr_t(YS)) & 63u) return false;
    const size_t wb = size_t(G) * size_t(N / 16) * size_t(K / 256) * kTileBytes;
    const size_t xb = size_t(M) * size_t(x_pitch) * 2u, yb = size_t(M) * size_t(y_pitch) * 4u;
    const size_t hb = yb / 2u, sb = size_t(M) * size_t(y_pitch / 32) * 4u;
    const void* ptr[] = {W, X, Y, YH, YS};
    const size_t len[] = {wb, xb, Y ? yb : 0u, YH ? hb : 0u, YS ? sb : 0u};
    for (int i = 0; i < 5; ++i)
        if (ptr[i] && len[i] > UINTPTR_MAX - uintptr_t(ptr[i])) return false;
    for (int o = 2; o < 5; ++o)
        for (int a = 0; a < 5; ++a)
            if (a != o && ranges_overlap(ptr[o], len[o], ptr[a], len[a])) return false;
    return true;
}

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)

template<int WM, int WN, bool GROUPED, bool CAT_HF>
struct EsimdDsv41Q5KPrefillV6Kernel {
    static constexpr int NT = 2, RP = 4, TN = 2 * WN, THREADS = WM * WN;
    static_assert(WM == 4 && (WN == 1 || WN == 2 || WN == 4 || WN == 8));
    static_assert(!CAT_HF || GROUPED);
    static_assert(THREADS == 2 * TN, "one (tile, K-half) unpack unit per thread");
    static constexpr uint32_t K16 = 512u;            // 16 K x 16 columns of FP16 VNNI
    static constexpr uint32_t TILE_STAGE = 4u * K16;  // 64 K per stage
    static constexpr uint32_t STAGE = TN * TILE_STAGE;
    static constexpr uint32_t SLM = 2u * STAGE;
    static_assert(SLM <= 64u * 1024u);

    const uint8_t* W;
    const sycl::half* X;
    float* Y;
    sycl::half* YH;
    float* YS;
    int M, N, K, x_pitch, y_pitch;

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
        const int ntiles = N / 16, n_wg = ntiles / TN, nb = K / 256, stages = K / 64;
        int gn = int(it.get_group(0)), g = 0;
        if constexpr (GROUPED) {
            g = gn / n_wg;
            gn %= n_wg;
        }
        const int tile0 = gn * TN;
        const int row0 = (int(it.get_group(1)) * WM + tm) * 32;
        const bool active = row0 < M;
        const hf* xp = X + size_t(g) * K;
        const unsigned mh = unsigned(M - 1), xw = unsigned(K * 2 - 1), xpitch = unsigned(x_pitch * 2 - 1);

        // Unpack unit of this thread: tile t of the work-group, K half h of every 32-K sub-block.
        const int t = lane >> 1, h = lane & 1;
        const uint32_t* tsrc = reinterpret_cast<const uint32_t*>(
            W + (size_t(g) * size_t(ntiles) + size_t(tile0 + t)) * size_t(nb) * kTileBytes);

        es::simd<float, 128> acc[NT][RP];
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            #pragma unroll
            for (int r = 0; r < RP; ++r) acc[nt][r] = 0.0f;

        auto load_unit = [&](int s, es::simd<uint32_t, 64>& hdr, es::simd<uint32_t, 64>& qh,
                             es::simd<uint32_t, 64>& ql) SYCL_ESIMD_FUNCTION {
            const uint32_t* src = tsrc + size_t(s >> 2) * (kTileBytes / 4u);
            hdr = dp::load_stream_cached<uint32_t, 64>(src);
            qh = dp::load_stream_cached<uint32_t, 64>(src + 64 + h * 64);
            ql = dp::load_stream_cached<uint32_t, 64>(src + 192 + (s & 3) * 128 + h * 64);
        };
        auto store_unit = [&](int s, uint32_t buf, es::simd<uint32_t, 64> hdr, es::simd<uint32_t, 64> qh,
                              es::simd<uint32_t, 64> ql)
            SYCL_ESIMD_FUNCTION {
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
                    xp, xw, mh, xpitch, s * 64 + kk * 16, row0);
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    es::simd<uint32_t, 128> ub =
                        dp::load_local<uint32_t, 128>(buf + uint32_t(2 * tn + nt) * TILE_STAGE + uint32_t(kk) * K16);
                    const es::simd<hf, 256> bw = ub.template bit_cast_view<hf>();
                    #pragma unroll
                    for (int r = 0; r < RP; ++r) {
                        const es::simd<hf, 128> ar = a.template select<128, 1>(r * 128);
                        acc[nt][r] = es::xmx::dpas<8, 8, float>(acc[nt][r], bw, ar);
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
        if (!active) return;
        compute(stages - 1, uint32_t((stages - 1) & 1) * STAGE);

        const int col0 = (tile0 + 2 * tn) * 16;
        if (Y) {
            float* yp = Y + size_t(g) * N;
            const unsigned yw = unsigned(N * 4 - 1), ypitch = unsigned(y_pitch * 4 - 1);
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt)
                #pragma unroll
                for (int r = 0; r < RP; ++r) {
                    const int row = row0 + r * 8;
                    if (row >= M) continue;
                    if (row + 8 <= M)
                        esx::lsc_store_2d<float, 16, 8>(yp, yw, mh, ypitch, unsigned(col0 + nt * 16), unsigned(row),
                                                        acc[nt][r]);
                    else
                        for (int i = 0; i < M - row; ++i)
                            es::block_store<float, 16>(yp + size_t(row + i) * y_pitch + col0 + nt * 16,
                                                       acc[nt][r].template select<16, 1>(i * 16));
                }
        }
        if constexpr (CAT_HF) {
            hf* hp = YH + size_t(g) * N;
            float* sxo = YS + size_t(g) * (N / 32);
            const unsigned hw = unsigned(N * 2 - 1), hpitch = unsigned(y_pitch * 2 - 1);
            #pragma unroll
            for (int r = 0; r < RP; ++r) {
                const int row = row0 + r * 8;
                if (row >= M) continue;
                #pragma unroll
                for (int nt = 0; nt < NT; ++nt) {
                    es::simd<hf, 128> hv = es::min(es::max(acc[nt][r], -65504.0f), 65504.0f);
                    if (row + 8 <= M)
                        esx::lsc_store_2d<hf, 16, 8>(hp, hw, mh, hpitch, unsigned(col0 + nt * 16), unsigned(row), hv);
                    else
                        for (int i = 0; i < M - row; ++i)
                            es::block_store<hf, 16>(hp + size_t(row + i) * y_pitch + col0 + nt * 16,
                                                    hv.template select<16, 1>(i * 16));
                }
                // Same pairwise tree as V5 N_TILES = 2 (columns c and c + 16 first).
                es::simd<float, 128> v = acc[0][r] + acc[1][r];
                es::simd<float, 64> v8 = v.template select<64, 2>(0) + v.template select<64, 2>(1);
                es::simd<float, 32> v4 = v8.template select<32, 2>(0) + v8.template select<32, 2>(1);
                es::simd<float, 16> v2 = v4.template select<16, 2>(0) + v4.template select<16, 2>(1);
                const es::simd<float, 8> sx = v2.template select<8, 2>(0) + v2.template select<8, 2>(1);
                const es::simd<uint32_t, 8> idx(0u, 1u);
                const es::simd<uint32_t, 8> offs = idx * uint32_t(y_pitch / 32 * 4);
                const es::simd_mask<8> mask = es::simd<int, 8>(idx) < (M - row);
                es::scatter<float, 8>(sxo + size_t(row) * (y_pitch / 32) + col0 / 32, offs, sx, mask);
            }
        }
    }
};

template<int WN, bool GROUPED, bool CAT_HF>
inline sycl::event launch_v6_c1(sycl::queue& q, const uint8_t* W, const sycl::half* X, float* Y, sycl::half* YH,
                                float* YS, int M, int N, int K, int G, int x_pitch, int y_pitch,
                                ProfEmitFn emit = nullptr) {
    using Kernel = EsimdDsv41Q5KPrefillV6Kernel<kWm, WN, GROUPED, CAT_HF>;
    if (N % (32 * WN)) throw std::invalid_argument("DSV41 Q5_K V6 C1: N not a multiple of the work-group width");
    const size_t n_wg = size_t(N / (32 * WN)) * size_t(G);
    const size_t m_wg = (size_t(M) + kRowsWg - 1) / kRowsWg;
    const sycl::nd_range<2> grid({n_wg * Kernel::THREADS, m_wg}, {size_t(Kernel::THREADS), 1});
    const sycl::event ev = q.parallel_for(grid, Kernel{W, X, Y, YH, YS, M, N, K, x_pitch, y_pitch});
    return emit ? emit(ev) : ev;
}

// Candidate C1 entry. Dense: G = 1, x_pitch = K, y_pitch = N, YH = YS = null.
// Grouped wo_a: G = 8 with YH + YS (Y optional), pitches 8 * K and 8 * N.
// emit: the caller's profiling hook (::b70::prof_emit), called once per launch.
inline sycl::event launch_dsv41_q5k_v6(sycl::queue& q, const uint8_t* W, const sycl::half* X, float* Y,
                                       sycl::half* YH, float* YS, int M, int N, int K, int G, int x_pitch,
                                       int y_pitch, ProfEmitFn emit = nullptr) {
    if (!q.is_in_order() || !valid_v6_io(W, X, Y, YH, YS, M, N, K, G, x_pitch, y_pitch) || (G == 8) != bool(YH))
        throw std::invalid_argument("DSV41 Q5_K V6 invalid launch arguments");
    const int wn = c1_wn(N, M, G);
    if (G == 8) {
        switch (wn) {
            case 8: return launch_v6_c1<8, true, true>(q, W, X, Y, YH, YS, M, N, K, G, x_pitch, y_pitch, emit);
            case 4: return launch_v6_c1<4, true, true>(q, W, X, Y, YH, YS, M, N, K, G, x_pitch, y_pitch, emit);
            case 2: return launch_v6_c1<2, true, true>(q, W, X, Y, YH, YS, M, N, K, G, x_pitch, y_pitch, emit);
            default: return launch_v6_c1<1, true, true>(q, W, X, Y, YH, YS, M, N, K, G, x_pitch, y_pitch, emit);
        }
    }
    switch (wn) {
        case 8: return launch_v6_c1<8, false, false>(q, W, X, Y, YH, YS, M, N, K, G, x_pitch, y_pitch, emit);
        case 4: return launch_v6_c1<4, false, false>(q, W, X, Y, YH, YS, M, N, K, G, x_pitch, y_pitch, emit);
        case 2: return launch_v6_c1<2, false, false>(q, W, X, Y, YH, YS, M, N, K, G, x_pitch, y_pitch, emit);
        default: return launch_v6_c1<1, false, false>(q, W, X, Y, YH, YS, M, N, K, G, x_pitch, y_pitch, emit);
    }
}

// Candidate C2 entry: same arguments and bits as launch_dsv41_q5k_v6, wave-split row chunks.
inline sycl::event launch_dsv41_q5k_v6_c2(sycl::queue& q, const uint8_t* W, const sycl::half* X, float* Y,
                                          sycl::half* YH, float* YS, int M, int N, int K, int G, int x_pitch,
                                          int y_pitch, ProfEmitFn emit = nullptr) {
    const int rows = c2_rows_per_launch(N, M, G);
    if (!rows) return launch_dsv41_q5k_v6(q, W, X, Y, YH, YS, M, N, K, G, x_pitch, y_pitch, emit);
    if (!q.is_in_order() || !valid_v6_io(W, X, Y, YH, YS, M, N, K, G, x_pitch, y_pitch))
        throw std::invalid_argument("DSV41 Q5_K V6 C2 invalid launch arguments");
    sycl::event ev;
    for (int r0 = 0; r0 < M; r0 += rows) {
        const size_t r = size_t(r0);
        ev = launch_dsv41_q5k_v6(q, W, X + r * size_t(x_pitch), Y ? Y + r * size_t(y_pitch) : nullptr,
                                 YH ? YH + r * size_t(y_pitch) : nullptr, YS ? YS + r * size_t(y_pitch / 32) : nullptr,
                                 M - r0 < rows ? M - r0 : rows, N, K, G, x_pitch, y_pitch, emit);
    }
    return ev;
}

#endif  // !B70_SHARED_HOST_ONLY && !B70_XE_LPG

}  // namespace b70::dsv41_q5k_v6
