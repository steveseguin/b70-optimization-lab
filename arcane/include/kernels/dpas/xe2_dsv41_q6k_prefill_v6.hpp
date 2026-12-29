#pragma once
// Wave-21R Track A: Balanced Q6_K FP16-XMX DPAS prefill V6 (opt-in, not wired into the graph).
//
// Input contract: Q6_K weights repacked in place by dense_kquant_iq4xs_dpas::repack_dense_to_xmx_gpu_inplace
// (sync_dense_xmx_layout(true)): 16-column x 256-K tiles of 3360 B (16 x 210 B, tile_raw_hw_for_xmx<GGML_Q6_K>),
// ordered (tile, K block). In 32-bit words a tile is word dw * 16 + c = dword dw of column c's block for
// dw 0..51 (ql: 0..511, qh: 512..767, scales: 768..831), then the 16 FP16 d at bytes 3328..3359.
// X is a plain FP16 pack [M, x_pitch] (no per-32 sums: Q6_K has no dmin term).
// Outputs: FP32 Y [M, y_pitch] and / or (grouped wo_a) FP16 YH [M, y_pitch], so a V6 wo_a can feed a V6
// wo_b directly from YH without an FP32 cat round trip.
//
// Per 64-wide K stage the work-group dequantizes its 2 * WN weight tiles once into SLM as *scaled* FP16
// VNNI, w = hf(float(q6 - 32) * (float(d) * float(sc))), double-buffered with one barrier per stage; each
// thread issues the next stage's weight loads before its DPAS and unpacks after them. Every thread owns a
// 32-row x 32-column register tile (4 row blocks x 2 column tiles, 64 accumulator GRFs) and chains DPAS
// over the whole K. A work-group is WM = 4 row panels x WN column panels (128 rows x 32 * WN columns).
// C2 is the V6 wave split (row chunks when one launch needs between one and 1.5 waves).
//
// Numerics: Balanced only, NOT bit-identical to the shipped M8 / MT Q6_K paths (those round X to FP16
// too but apply d * sc in FP32 after each 16-K DPAS). float(d) * float(sc) is exact in FP32 (11 x 8 bits)
// and so is its product with q6 - 32 (6 more bits), so each folded weight is the GGUF dequant value
// rounded to FP16 exactly once. Precondition: |d * sc| * 32 <= 65504 for every 16-element group
// (q6k_v6_scale_ok; true for any real Q6_K tensor). Gate: test_dsv41_w21r_q6k_prefill_v6_gpu (Card 4).

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#ifndef B70_SHARED_HOST_ONLY
#include "xe2_dense_kquant_iq4xs_dpas_m8.hpp"
#endif

namespace b70::dsv41_q6k_v6 {

inline constexpr uint32_t kBlockBytes = 210u;
inline constexpr uint32_t kTileBytes = 16u * kBlockBytes;  // one repacked 16-column Q6_K x 256-K tile
inline constexpr uint32_t kTileWords = kTileBytes / 4u;
inline constexpr uint32_t kQlWord = 0u, kQhWord = 512u, kScWord = 768u, kDHalf = 1664u;
inline constexpr int kWm = 4;  // row panels per work-group (128 rows)
inline constexpr int kRowsWg = kWm * 32;
inline constexpr size_t kMax2d = size_t(1) << 24;
static_assert(kTileBytes == 3360u && kTileBytes % 16u == 0u && kDHalf * 2u == 3328u);

// FP16 precondition of the scale fold for one 16-element group: |d * sc| * 32 (the largest |q6 - 32|).
inline bool q6k_v6_scale_ok(float d, int sc) noexcept {
    const float v = std::fabs(d * float(sc)) * 32.0f;
    return std::isfinite(v) && v <= 65504.0f;
}

// Default column panels per work-group (the V6 Q5_K rule): largest WN in {8, 4, 2, 1} dividing N / 32
// with >= 64 work-groups; else the largest with >= 32 (one per Xe-core); else 1.
inline constexpr int c1_wn(int N, int M, int G) noexcept {
    if (N < 32 || N % 32 || M < 1 || G < 1) return 0;
    const long m_wg = (long(M) + kRowsWg - 1) / kRowsWg;
    for (int floor_wg : {64, 32})
        for (int wn : {8, 4, 2, 1})
            if (N % (32 * wn) == 0 && long(N / (32 * wn)) * G * m_wg >= floor_wg) return wn;
    return 1;
}
inline constexpr bool wn_ok(int N, int wn) noexcept {
    return (wn == 1 || wn == 2 || wn == 4 || wn == 8) && N >= 32 && N % (32 * wn) == 0;
}

// C2 wave split: B70 keeps 32 Xe-cores x 64 (GRF 128) = 2048 threads resident; between 1 and 1.5 waves
// two half-height launches each fit one wave. Rows are computed independently with one K order, so C2 is
// bit-identical to C1 (and every WN gives the same bits).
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

// Card-4 dispatch table (test_dsv41_w21r_q6k_prefill_v6_gpu, cold rotational A B B A vs the shipped
// Balanced Q6_K route: M8 / MT DPAS on FP32 X, grouped wo_a kernel; the V6 side includes its FP16 pack).
// 0 = keep the shipped route, else WN * 10 + C (C = 1 one launch, 2 = C2 wave split). Exact-M buckets
// only; a bucket is enabled iff both independent Card-4 processes measure >= 1.08x. WN from the Card-4
// screen (narrower than c1_wn wins on Q6_K). Comments: smoke-run M = 512 / M = 256 speedups (2026-12-16).
inline constexpr int q6k_v6_cfg(int N, int K, int G, int M) noexcept {
    if (M != 256 && M != 512) return 0;
    if (G == 8) return N == 1024 && K == 4096 ? 41 : 0;    // wo_a 3.65x / 3.43x (YH + Y)
    if (G != 1) return 0;
    if (N == 5120 && K == 8192) return M == 512 ? 12 : 11;  // wo_b 4.03x (C2) / 4.34x
    if (N == 32768 && K == 1280) return 21;                 // wq_b 6.43x / 7.03x (vs MT)
    if (N == 25600 && K == 6144) return M == 512 ? 41 : 21;  // engram_kv 4.71x / 4.52x
    if (N == 129280 && K == 5120) return 41;                // output 7.10x / 6.99x
    if (N == 1280 && K == 5120) return 11;                  // wq_a 3.09x / 1.82x
    if (N == 512 && K == 5120) return M == 512 ? 11 : 0;    // wkv 1.75x; 0.98x at M = 256 stays M8
    return 0;
}
inline constexpr int cfg_wn(int cfg) noexcept { return cfg / 10; }
inline constexpr bool cfg_c2(int cfg) noexcept { return cfg % 10 == 2; }

inline bool ranges_overlap(const void* a, size_t an, const void* b, size_t bn) noexcept {
    if (!a || !b || !an || !bn) return false;
    const uintptr_t x = uintptr_t(a), y = uintptr_t(b);
    return x < y + bn && y < x + an;
}

// I/O for one V6 launch. Grouped (G = 8, wo_a): group g reads X columns [g*K, g*K+K) and writes Y / YH
// columns [g*N, g*N+N). Dense (G = 1) writes FP32 Y only; grouped writes YH (Y optional).
inline bool valid_v6_io(const void* W, const void* X, const void* Y, const void* YH, int M, int N, int K, int G,
                        int x_pitch, int y_pitch) noexcept {
    if (!W || !X || (!Y && !YH) || M < 1 || N < 32 || N % 32 || K < 256 || K % 256 || (G != 1 && G != 8) ||
        (G == 8) != bool(YH) || x_pitch < G * K || y_pitch < G * N || x_pitch % 32 || y_pitch % 32 ||
        size_t(M) > kMax2d || size_t(x_pitch) * 2u > kMax2d || size_t(y_pitch) * 4u > kMax2d)
        return false;
    if ((uintptr_t(W) | uintptr_t(X) | uintptr_t(Y) | uintptr_t(YH)) & 63u) return false;
    const size_t wb = size_t(G) * size_t(N / 16) * size_t(K / 256) * kTileBytes;
    const size_t xb = size_t(M) * size_t(x_pitch) * 2u, yb = size_t(M) * size_t(y_pitch) * 4u;
    const void* ptr[] = {W, X, Y, YH};
    const size_t len[] = {wb, xb, Y ? yb : 0u, YH ? yb / 2u : 0u};
    for (int i = 0; i < 4; ++i)
        if (ptr[i] && len[i] > UINTPTR_MAX - uintptr_t(ptr[i])) return false;
    for (int o = 2; o < 4; ++o)
        for (int a = 0; a < 4; ++a)
            if (a != o && ranges_overlap(ptr[o], len[o], ptr[a], len[a])) return false;
    return true;
}

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)

// 16 K (4 words of 4 K per column) x 16 columns of q6 - 32, scaled by s16 per column, rounded once to FP16
// VNNI (element 2c + j of every 32-wide chunk is column c, K row j of the pair). Byte i of word w is K 4w + i.
ESIMD_INLINE void unpack_q6k_scaled_vnni_16(sycl::ext::intel::esimd::simd<uint32_t, 64> ql,
                                            sycl::ext::intel::esimd::simd<uint32_t, 64> qh, uint32_t ql_shift,
                                            uint32_t qh_shift, sycl::ext::intel::esimd::simd<float, 16> s16,
                                            sycl::ext::intel::esimd::simd<sycl::half, 256>& b) SYCL_ESIMD_FUNCTION {
    namespace es = sycl::ext::intel::esimd;
    const es::simd<float, 16> m16 = s16 * -32.0f;  // exact (power of two)
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        es::simd<uint32_t, 16> q =
            ((ql.template select<16, 1>(w * 16) >> ql_shift) & 0x0F0F0F0Fu) |
            (((qh.template select<16, 1>(w * 16) >> qh_shift) & 0x03030303u) << 4u);
        es::simd<uint8_t, 64> qb = q.template bit_cast_view<uint8_t>();
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            // u * s and u * s - 32 s are exact in FP32 (6 + 18 significant bits), fused or not.
            const es::simd<float, 16> f = es::simd<float, 16>(qb.template select<16, 4>(i)) * s16 + m16;
            b.template select<16, 2>((2 * w + i / 2) * 32 + (i & 1)) = es::simd<sycl::half, 16>(f);
        }
    }
}

// Shared V6 Q6_K main loop. W: the weight of this output (group base), tile0: the work-group's first
// 16-column tile, X: FP16 rows with pitch x_pitch (already offset to the group's K range). Call right after
// slm_init<SLM>(). Returns false (nothing to store) for threads whose rows start at or past M.
template<int WN>
struct Q6KV6Core {
    static constexpr int WM = kWm, NT = 2, RP = 4, TN = 2 * WN, THREADS = WM * WN;
    static constexpr uint32_t K16 = 512u;            // 16 K x 16 columns of FP16 VNNI
    static constexpr uint32_t TILE_STAGE = 4u * K16;  // 64 K per stage
    static constexpr uint32_t STAGE = TN * TILE_STAGE;
    static constexpr uint32_t SLM = 2u * STAGE;
    static_assert(WN == 1 || WN == 2 || WN == 4 || WN == 8);
    static_assert(THREADS == 2 * TN, "one (tile, 16-K half) unpack unit per thread");
    static_assert(SLM <= 64u * 1024u);

    struct Unit {
        sycl::ext::intel::esimd::simd<uint32_t, 64> ql0, ql1, qh;
        sycl::ext::intel::esimd::simd<uint32_t, 16> sc;
        sycl::ext::intel::esimd::simd<uint16_t, 16> d;
    };

    static inline bool run(int lane, int tile0, int row0, const uint8_t* W, const sycl::half* X, int M, int K,
                           int x_pitch, sycl::ext::intel::esimd::simd<float, 128> (&acc)[NT][RP])
        SYCL_ESIMD_FUNCTION {
        namespace dp = dense_kquant_iq4xs_dpas;
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        using hf = sycl::half;
        const int tn = lane % WN, nb = K / 256, stages = K / 64;
        const bool active = row0 < M;
        const unsigned mh = unsigned(M - 1), xw = unsigned(K * 2 - 1), xpitch = unsigned(x_pitch * 2 - 1);
        // Unpack unit: tile t of the work-group, 16-K half h of every 32-K quarter.
        const int t = lane >> 1, h = lane & 1;
        const uint32_t* tsrc = reinterpret_cast<const uint32_t*>(W + size_t(tile0 + t) * size_t(nb) * kTileBytes);

        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            #pragma unroll
            for (int r = 0; r < RP; ++r) acc[nt][r] = 0.0f;

        // Stage s: block s >> 2, 128-K half H = (s >> 1) & 1, quarter pair P = s & 1 (quarters 2P, 2P + 1).
        auto load_unit = [&](int s, Unit& u) SYCL_ESIMD_FUNCTION {
            const uint32_t* src = tsrc + size_t(s >> 2) * kTileWords;
            const int H = (s >> 1) & 1, P = s & 1;
            u.ql0 = dp::load_stream_cached<uint32_t, 64>(src + kQlWord + H * 256 + h * 64);
            u.ql1 = dp::load_stream_cached<uint32_t, 64>(src + kQlWord + H * 256 + 128 + h * 64);
            u.qh = dp::load_stream_cached<uint32_t, 64>(src + kQhWord + H * 128 + h * 64);
            u.sc = dp::load_stream_cached<uint32_t, 16>(src + kScWord + (2 * H + P) * 16);
            u.d = dp::load_stream_cached<uint16_t, 16>(reinterpret_cast<const uint16_t*>(src) + kDHalf);
        };
        auto store_unit = [&](int s, uint32_t buf, Unit& u) SYCL_ESIMD_FUNCTION {
            const uint32_t P = uint32_t(s & 1);
            const es::simd<float, 16> d = es::simd<float, 16>(u.d.template bit_cast_view<hf>());
            es::simd<int8_t, 64> scb = u.sc.template bit_cast_view<int8_t>();
            #pragma unroll
            for (int sel = 0; sel < 2; ++sel) {
                // Quarter q = 2P + sel: ql byte l (+32 for odd q), nibble 4P, qh bits 2q; scale 8H + 2q + h.
                const es::simd<float, 16> s16 = es::simd<float, 16>(scb.template select<16, 4>(2 * sel + h)) * d;
                es::simd<hf, 256> bw;
                unpack_q6k_scaled_vnni_16(sel ? u.ql1 : u.ql0, u.qh, 4u * P, 4u * P + 2u * uint32_t(sel), s16, bw);
                es::simd<uint32_t, 128> w = bw.template bit_cast_view<uint32_t>();
                const uint32_t off = buf + uint32_t(t) * TILE_STAGE + uint32_t(sel * 2 + h) * K16;
                es::slm_block_store<uint32_t, 64>(off, w.template select<64, 1>(0));
                es::slm_block_store<uint32_t, 64>(off + 256u, w.template select<64, 1>(64));
            }
        };
        auto compute = [&](int s, uint32_t buf) SYCL_ESIMD_FUNCTION {
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                es::simd<hf, 512> a =
                    esx::lsc_load_2d<hf, 16, 32, 1, false, false>(X, xw, mh, xpitch, s * 64 + kk * 16, row0);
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
            Unit u;
            load_unit(0, u);
            store_unit(0, 0u, u);
        }
        es::barrier();
        #pragma nounroll
        for (int s = 0; s + 1 < stages; ++s) {
            const uint32_t cur = uint32_t(s & 1) * STAGE;
            Unit u;
            load_unit(s + 1, u);
            if (active) compute(s, cur);
            store_unit(s + 1, STAGE - cur, u);
            es::barrier();
        }
        if (!active) return false;
        compute(stages - 1, uint32_t((stages - 1) & 1) * STAGE);
        return true;
    }

    // FP32 store of the 32 x 32 tile at (row0, col0) into Y [M, pitch] (columns relative to Y; width n).
    static inline void store_f32(float* Y, int n, int pitch, int M, int col0, int row0,
                                 sycl::ext::intel::esimd::simd<float, 128> (&acc)[NT][RP]) SYCL_ESIMD_FUNCTION {
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        const unsigned mh = unsigned(M - 1), yw = unsigned(n * 4 - 1), yp = unsigned(pitch * 4 - 1);
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            #pragma unroll
            for (int r = 0; r < RP; ++r) {
                const int row = row0 + r * 8;
                if (row >= M) continue;
                if (row + 8 <= M)
                    esx::lsc_store_2d<float, 16, 8>(Y, yw, mh, yp, unsigned(col0 + nt * 16), unsigned(row), acc[nt][r]);
                else
                    for (int i = 0; i < M - row; ++i)
                        es::block_store<float, 16>(Y + size_t(row + i) * pitch + col0 + nt * 16,
                                                   acc[nt][r].template select<16, 1>(i * 16));
            }
    }

    // FP16 store (clamped to +-65504, then RTE) of the same tile into YH [M, pitch].
    static inline void store_f16(sycl::half* YH, int n, int pitch, int M, int col0, int row0,
                                 sycl::ext::intel::esimd::simd<float, 128> (&acc)[NT][RP]) SYCL_ESIMD_FUNCTION {
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        using hf = sycl::half;
        const unsigned mh = unsigned(M - 1), hw = unsigned(n * 2 - 1), hp = unsigned(pitch * 2 - 1);
        #pragma unroll
        for (int r = 0; r < RP; ++r) {
            const int row = row0 + r * 8;
            if (row >= M) continue;
            #pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                es::simd<hf, 128> hv = es::min(es::max(acc[nt][r], -65504.0f), 65504.0f);
                if (row + 8 <= M)
                    esx::lsc_store_2d<hf, 16, 8>(YH, hw, mh, hp, unsigned(col0 + nt * 16), unsigned(row), hv);
                else
                    for (int i = 0; i < M - row; ++i)
                        es::block_store<hf, 16>(YH + size_t(row + i) * pitch + col0 + nt * 16,
                                                hv.template select<16, 1>(i * 16));
            }
        }
    }
};

// Dense (G = 1, FP32 Y) or grouped wo_a (G = 8, FP16 YH, optional FP32 Y).
template<int WN, bool GROUPED>
struct EsimdDsv41Q6KPrefillV6Kernel {
    using Core = Q6KV6Core<WN>;
    static constexpr int THREADS = Core::THREADS;

    const uint8_t* W;
    const sycl::half* X;
    float* Y;
    sycl::half* YH;
    int M, N, K, x_pitch, y_pitch;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        es::slm_init<Core::SLM>();
        const int lane = int(it.get_local_id(0)), tn = lane % WN, tm = lane / WN;
        const int ntiles = N / 16, n_wg = ntiles / Core::TN;
        int gn = int(it.get_group(0)), g = 0;
        if constexpr (GROUPED) {
            g = gn / n_wg;
            gn %= n_wg;
        }
        const int tile0 = gn * Core::TN;
        const int row0 = (int(it.get_group(1)) * Core::WM + tm) * 32;
        const uint8_t* wg = W + size_t(g) * size_t(ntiles) * size_t(K / 256) * kTileBytes;
        es::simd<float, 128> acc[Core::NT][Core::RP];
        if (!Core::run(lane, tile0, row0, wg, X + size_t(g) * K, M, K, x_pitch, acc)) return;
        const int col0 = (tile0 + 2 * tn) * 16;
        if (Y) Core::store_f32(Y + size_t(g) * N, N, y_pitch, M, col0, row0, acc);
        if constexpr (GROUPED) Core::store_f16(YH + size_t(g) * N, N, y_pitch, M, col0, row0, acc);
    }
};

template<int WN, bool GROUPED>
inline sycl::event launch_q6k_v6_c1(sycl::queue& q, const uint8_t* W, const sycl::half* X, float* Y, sycl::half* YH,
                                    int M, int N, int K, int G, int x_pitch, int y_pitch,
                                    ProfEmitFn emit = nullptr) {
    using Kernel = EsimdDsv41Q6KPrefillV6Kernel<WN, GROUPED>;
    const size_t n_wg = size_t(N / (32 * WN)) * size_t(G);
    const size_t m_wg = (size_t(M) + kRowsWg - 1) / kRowsWg;
    const sycl::nd_range<2> grid({n_wg * Kernel::THREADS, m_wg}, {size_t(Kernel::THREADS), 1});
    const sycl::event ev = q.parallel_for(grid, Kernel{W, X, Y, YH, M, N, K, x_pitch, y_pitch});
    return emit ? emit(ev) : ev;
}

// One C1 launch. Dense: G = 1, x_pitch = K, y_pitch = N, YH = null. Grouped wo_a: G = 8 with YH (Y optional),
// pitches 8 * K and 8 * N. wn = 0 picks c1_wn. Throws on invalid arguments.
inline sycl::event launch_dsv41_q6k_v6(sycl::queue& q, const void* Wv, const sycl::half* X, float* Y, sycl::half* YH,
                                       int M, int N, int K, int G, int x_pitch, int y_pitch, int wn = 0,
                                       ProfEmitFn emit = nullptr) {
    const auto* W = static_cast<const uint8_t*>(Wv);
    if (!wn) wn = c1_wn(N, M, G);
    if (!q.is_in_order() || !valid_v6_io(W, X, Y, YH, M, N, K, G, x_pitch, y_pitch) || !wn_ok(N, wn))
        throw std::invalid_argument("DSV41 Q6_K V6 invalid launch arguments");
    auto go = [&]<bool GR>() {
        switch (wn) {
            case 8: return launch_q6k_v6_c1<8, GR>(q, W, X, Y, YH, M, N, K, G, x_pitch, y_pitch, emit);
            case 4: return launch_q6k_v6_c1<4, GR>(q, W, X, Y, YH, M, N, K, G, x_pitch, y_pitch, emit);
            case 2: return launch_q6k_v6_c1<2, GR>(q, W, X, Y, YH, M, N, K, G, x_pitch, y_pitch, emit);
            default: return launch_q6k_v6_c1<1, GR>(q, W, X, Y, YH, M, N, K, G, x_pitch, y_pitch, emit);
        }
    };
    return G == 8 ? go.template operator()<true>() : go.template operator()<false>();
}

// Same arguments and bits as launch_dsv41_q6k_v6; C2 wave-split row chunks where the V6 rule applies.
inline sycl::event launch_dsv41_q6k_v6_c2(sycl::queue& q, const void* W, const sycl::half* X, float* Y,
                                          sycl::half* YH, int M, int N, int K, int G, int x_pitch, int y_pitch,
                                          int wn = 0, ProfEmitFn emit = nullptr) {
    const int rows = c2_rows_per_launch(N, M, G);
    if (!rows) return launch_dsv41_q6k_v6(q, W, X, Y, YH, M, N, K, G, x_pitch, y_pitch, wn, emit);
    if (!wn) wn = c1_wn(N, M, G);
    if (!q.is_in_order() || !valid_v6_io(W, X, Y, YH, M, N, K, G, x_pitch, y_pitch) || !wn_ok(N, wn))
        throw std::invalid_argument("DSV41 Q6_K V6 C2 invalid launch arguments");
    sycl::event ev;
    for (int r0 = 0; r0 < M; r0 += rows) {
        const size_t r = size_t(r0);
        ev = launch_dsv41_q6k_v6(q, W, X + r * size_t(x_pitch), Y ? Y + r * size_t(y_pitch) : nullptr,
                                 YH ? YH + r * size_t(y_pitch) : nullptr, M - r0 < rows ? M - r0 : rows, N, K, G,
                                 x_pitch, y_pitch, wn, emit);
    }
    return ev;
}

#endif  // !B70_SHARED_HOST_ONLY && !B70_XE_LPG

#ifndef B70_SHARED_HOST_ONLY
// emit: the caller's profiling hook (::b70::prof_emit).
// Graph entry: false (nothing launched) unless q6k_v6_cfg enables (N, K, G, M) and the I/O is valid.
inline bool try_launch_dsv41_q6k_v6_c2(sycl::queue& q, const void* W, const sycl::half* X, float* Y, sycl::half* YH,
                                       int M, int N, int K, int G, int x_pitch, int y_pitch,
                                       ProfEmitFn emit = nullptr) {
#ifdef B70_XE_LPG
    (void)q; (void)W; (void)X; (void)Y; (void)YH; (void)M; (void)N; (void)K; (void)G; (void)x_pitch; (void)y_pitch;
    (void)emit;
    return false;
#else
    const int cfg = q6k_v6_cfg(N, K, G, M);
    if (!cfg || !q.is_in_order() || !wn_ok(N, cfg_wn(cfg)) || !valid_v6_io(W, X, Y, YH, M, N, K, G, x_pitch, y_pitch))
        return false;
    if (cfg_c2(cfg)) launch_dsv41_q6k_v6_c2(q, W, X, Y, YH, M, N, K, G, x_pitch, y_pitch, cfg_wn(cfg), emit);
    else launch_dsv41_q6k_v6(q, W, X, Y, YH, M, N, K, G, x_pitch, y_pitch, cfg_wn(cfg), emit);
    return true;
#endif
}
#else
template<class Queue>
inline bool try_launch_dsv41_q6k_v6_c2(Queue&, const void*, const void*, float*, void*, int, int, int, int, int, int,
                                       std::nullptr_t = nullptr) {
    return false;
}
#endif

}  // namespace b70::dsv41_q6k_v6
