#pragma once
// Wave-21R Track A: Balanced Q6_K FP16-XMX V6 kernels for the DeepSeek-V4.1 attention QKV projections
// (Unsloth DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS keeps wq_a / wkv / wq_b in GGML_Q6_K) at the Balanced
// prefill buckets M = 256 / 512. Opt-in, not wired into the graph.
//
// 1. Dual QKV (try_launch_dsv41_q6k_dual_qkv_prefill_v6): wq_a (N = 1280) and wkv (N = 512), K = 5120, in
//    one launch over the shared FP16 X_hf [M, 5120]. The 1792 output columns are 56 panels of 32: panels
//    0..39 read W_qa and store qa, 40..55 read W_kv and store kv_raw. WN in {1, 2, 4} divides 40 and 16, so
//    no work-group straddles the two weights. Every tile runs dsv41_q6k_v6::Q6KV6Core unchanged, so qa /
//    kv_raw are bit-identical to launch_dsv41_q6k_v6 on each weight alone.
// 2. wq_b + forward RoPE (try_launch_dsv41_q6k_wqb_rope_prefill_v6): the V6 wq_b GEMM (N = 32768, K = 1280)
//    with the RoPE of dsv41_attn::rope_last64_inplace_f32 applied to the FP32 accumulators before the store
//    (same tile mapping and epilogue as the Q5_K kernel in deepseek41_q5k_qkv_v6.hpp; see there). cos / sin
//    come from the shared dsv41_qkv_v6::Dsv41RopeCsTableKernel / launch_dsv41_rope_cs_table (reused, not
//    copied: both headers can be included in one TU without duplicate kernel names). Bit-identical
//    (memcmp == 0) to launch_dsv41_q6k_v6_c2(wq_b) followed by rope_last64_inplace_f32(q, Y, pos0, nullptr,
//    M, 64, 512, ratio, true, true).
//
// Numerics: V6 Q6_K Balanced (see xe2_dsv41_q6k_prefill_v6.hpp; precondition |d * sc| * 32 <= 65504).
// Gates: test_dsv41_w21r_q6k_prefill_v6_gpu.{cpp,py} (Card 4).

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

#ifndef B70_SHARED_HOST_ONLY
#include "device.hpp"
#endif
#include "deepseek41_q5k_qkv_v6.hpp"
#include "xe2_dsv41_q6k_prefill_v6.hpp"

namespace b70::dsv41_q6k_qkv_v6 {

namespace v6 = ::b70::dsv41_q6k_v6;
namespace shared = ::b70::dsv41_qkv_v6;  // shapes, RoPE table, argument rules

inline constexpr uint32_t kTileBytes = v6::kTileBytes;  // 3360 B
inline constexpr size_t kMax2d = v6::kMax2d;
inline constexpr int kEmbd = shared::kEmbd, kQLora = shared::kQLora, kHeads = shared::kHeads;
inline constexpr int kHeadDim = shared::kHeadDim, kQDim = shared::kQDim;
inline constexpr int kRopeDim = shared::kRopeDim, kRopePairs = shared::kRopePairs, kCsPitch = shared::kCsPitch;
inline constexpr int kNqa = shared::kNqa, kNkv = shared::kNkv, kNqkv = shared::kNqkv;
inline constexpr int kQaPanels = shared::kQaPanels, kKvPanels = shared::kKvPanels, kQkvPanels = shared::kQkvPanels;
inline constexpr int kRowsWg = v6::kRowsWg;
inline constexpr long kResidentThreads = v6::kResidentThreads;
static_assert(kQkvPanels == 56 && kQaPanels == 40 && kKvPanels == 16 && kRowsWg == shared::kRowsWg);

using shared::dual_c2_rows_per_launch;
using shared::dual_threads;
using shared::dual_wn_ok;
using shared::rope_cs_floats;
using shared::valid_rope_args;

// 0 = keep the shipped wq_a / wkv route (M8 DPAS on FP32 X), else WN * 10 + C (C = 1 one launch, 2 = C2).
// Enabled iff both independent Card-4 processes measure >= 1.10x for FP16 pack + dual vs the shipped
// route (cold rotational A B B A). C2 never applies at the Balanced buckets (448 / 896 threads). WN 1 won
// the Card-4 screen at both buckets; smoke run 2026-12-16: M = 256 2.64x, M = 512 4.13x.
inline constexpr int cfg_dual_qkv(int M) noexcept {
    if (M == 256 || M == 512) return 11;
    return 0;
}
inline constexpr int cfg_wn(int cfg) noexcept { return cfg / 10; }
inline constexpr bool cfg_c2(int cfg) noexcept { return cfg % 10 == 2; }

inline size_t dual_w_bytes(int N) noexcept { return size_t(N / 16) * size_t(kEmbd / 256) * kTileBytes; }

// W_qa [1280 x 5120] / W_kv [512 x 5120] repacked Q6_K, X_hf FP16 [M, 5120], qa FP32 [M, 1280], kv_raw FP32
// [M, 512]. All bases 64-byte aligned; outputs may not overlap each other or any input (weights may alias).
inline bool valid_dual_qkv_io(const void* w_qa, const void* w_kv, const void* x_hf, const void* qa, const void* kv,
                              int M) noexcept {
    if (!w_qa || !w_kv || !x_hf || !qa || !kv || M < 1 || size_t(M) > kMax2d) return false;
    if ((uintptr_t(w_qa) | uintptr_t(w_kv) | uintptr_t(x_hf) | uintptr_t(qa) | uintptr_t(kv)) & 63u) return false;
    const void* ptr[] = {w_qa, w_kv, x_hf, qa, kv};
    const size_t len[] = {dual_w_bytes(kNqa), dual_w_bytes(kNkv), size_t(M) * kEmbd * 2u, size_t(M) * kNqa * 4u,
                          size_t(M) * kNkv * 4u};
    for (int i = 0; i < 5; ++i)
        if (len[i] > UINTPTR_MAX - uintptr_t(ptr[i])) return false;
    for (int o = 3; o < 5; ++o)
        for (int a = 0; a < 5; ++a)
            if (a != o && v6::ranges_overlap(ptr[o], len[o], ptr[a], len[a])) return false;
    return true;
}

// wq_b runs at the V6 c1_wn width (8 for N = 32768 at every M); C2 never splits wq_b (see the Q5_K header).
inline constexpr int wqb_wn(int M) noexcept { return v6::c1_wn(kQDim, M, 1); }
inline constexpr int wqb_c2_rows_per_launch(int M) noexcept { return v6::c2_rows_per_launch(kQDim, M, 1); }

// 0 = keep V6(wq_b) + rope_last64_inplace_f32, else 81 (WN 8, C1). Enabled iff both Card-4 processes
// measure >= 1.08x for table + fused launch vs V6 + RoPE (cold rotational A B B A). Smoke run 2026-12-16:
// M = 256 1.128x, M = 512 1.136x (5.4x / 6.3x vs the shipped MT wq_b + RoPE).
inline constexpr int cfg_wqb_rope(int M) noexcept {
    if (M == 256 || M == 512) return 81;
    return 0;
}

inline size_t wqb_w_bytes() noexcept { return size_t(kQDim / 16) * size_t(kQLora / 256) * kTileBytes; }

// W_qb [32768 x 1280] repacked Q6_K, X_hf FP16 [M, 1280], Y FP32 [M, 32768], rope_cs FP32 [M, 64].
inline bool valid_wqb_rope_io(const void* w, const void* x_hf, const void* y, const void* cs, int M) noexcept {
    if (!w || !x_hf || !y || !cs || M < 1 || size_t(M) > kMax2d) return false;
    if ((uintptr_t(w) | uintptr_t(x_hf) | uintptr_t(y) | uintptr_t(cs)) & 63u) return false;
    const void* ptr[] = {w, x_hf, y, cs};
    const size_t len[] = {wqb_w_bytes(), size_t(M) * kQLora * 2u, size_t(M) * size_t(kQDim) * 4u,
                          rope_cs_floats(M) * 4u};
    for (int i = 0; i < 4; ++i)
        if (len[i] > UINTPTR_MAX - uintptr_t(ptr[i])) return false;
    for (int o = 2; o < 4; ++o)
        for (int a = 0; a < 4; ++a)
            if (a != o && v6::ranges_overlap(ptr[o], len[o], ptr[a], len[a])) return false;
    return true;
}

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)

// Dual QKV: work-group gn covers panels [gn * WN, gn * WN + WN) of the 56; the first 40 are wq_a.
template<int WN>
struct EsimdDsv41Q6KDualQkvV6Kernel {
    using Core = v6::Q6KV6Core<WN>;
    static constexpr int THREADS = Core::THREADS;
    static_assert(WN == 1 || WN == 2 || WN == 4);
    static_assert(kQaPanels % WN == 0 && kKvPanels % WN == 0, "no work-group straddles W_qa / W_kv");

    const uint8_t* WQA;
    const uint8_t* WKV;
    const sycl::half* X;
    float* YQA;
    float* YKV;
    int M;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        es::slm_init<Core::SLM>();
        const int lane = int(it.get_local_id(0)), tn = lane % WN, tm = lane / WN;
        const int panel0 = int(it.get_group(0)) * WN;
        const bool kv = panel0 >= kQaPanels;  // uniform per work-group
        const int tile0 = (kv ? panel0 - kQaPanels : panel0) * 2;
        const int row0 = (int(it.get_group(1)) * Core::WM + tm) * 32;
        es::simd<float, 128> acc[Core::NT][Core::RP];
        if (!Core::run(lane, tile0, row0, kv ? WKV : WQA, X, M, kEmbd, kEmbd, acc)) return;
        const int n = kv ? kNkv : kNqa;
        Core::store_f32(kv ? YKV : YQA, n, n, M, (tile0 + 2 * tn) * 16, row0, acc);
    }
};

// wq_b + forward RoPE on the last 64 columns of every 512-column head.
template<int WN>
struct EsimdDsv41Q6KWqbRopeV6Kernel {
    using Core = v6::Q6KV6Core<WN>;
    static constexpr int THREADS = Core::THREADS;
    static_assert(WN == 1 || WN == 2 || WN == 4 || WN == 8);
    static_assert(kHeadDim % (32 * WN) == 0, "a work-group never straddles a head");

    const uint8_t* W;
    const sycl::half* X;
    float* Y;
    const float* CS;  // [M, 64]: c for pairs 0..31, then s
    int M;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        es::slm_init<Core::SLM>();
        const int lane = int(it.get_local_id(0)), tn = lane % WN, tm = lane / WN;
        const int tile0 = int(it.get_group(0)) * Core::TN;
        const int row0 = (int(it.get_group(1)) * Core::WM + tm) * 32;
        es::simd<float, 128> acc[Core::NT][Core::RP];
        if (!Core::run(lane, tile0, row0, W, X, M, kQLora, kQLora, acc)) return;
        const int panel = tile0 / 2 + tn;
        const int pih = panel % (kHeadDim / 32);
        if (pih >= (kHeadDim - kRopeDim) / 32) {
            // Pairs 16h .. 16h + 15 of rows row0 .. row0 + 31. detail::rotate: x' = x c - y s, y' = x s + y c.
            const int h = pih - (kHeadDim - kRopeDim) / 32;
            const unsigned mh = unsigned(M - 1), cw = unsigned(kCsPitch * 4 - 1);
            // Products pass through an XOR with a run-time zero (M >= 1, so M >> 31 == 0) so the ESIMD backend
            // cannot contract them into mad (it does so even under -ffp-contract=off): each product is rounded
            // on its own, as in detail::rotate. XOR 0 is the identity on every bit pattern.
            const uint32_t zero = uint32_t(M) >> 31;
            auto rounded = [zero](es::simd<float, 64> v) SYCL_ESIMD_FUNCTION {
                es::simd<uint32_t, 64> b = v.template bit_cast_view<uint32_t>();
                b ^= zero;
                return es::simd<float, 64>(b.template bit_cast_view<float>());
            };
            #pragma unroll
            for (int r = 0; r < Core::RP; ++r) {
                const int row = row0 + r * 8;
                if (row >= M) continue;  // rows past M are never stored
                es::simd<float, 128> cb = esx::lsc_load_2d<float, 16, 8>(CS, cw, mh, cw, h * 16, row);
                es::simd<float, 128> sb = esx::lsc_load_2d<float, 16, 8>(CS, cw, mh, cw, kRopePairs + h * 16, row);
                #pragma unroll
                for (int nt = 0; nt < Core::NT; ++nt) {
                    // Element (i, j) of c / s: row i, pair 16h + 8nt + j.
                    const es::simd<float, 64> c =
                        cb.template bit_cast_view<float, 8, 16>().template select<8, 1, 8, 1>(0, nt * 8);
                    const es::simd<float, 64> s =
                        sb.template bit_cast_view<float, 8, 16>().template select<8, 1, 8, 1>(0, nt * 8);
                    const es::simd<float, 64> x = acc[nt][r].template select<64, 2>(0);
                    const es::simd<float, 64> y = acc[nt][r].template select<64, 2>(1);
                    const es::simd<float, 64> xc = rounded(x * c), ys = rounded(y * s);
                    const es::simd<float, 64> xs = rounded(x * s), yc = rounded(y * c);
                    acc[nt][r].template select<64, 2>(0) = xc - ys;
                    acc[nt][r].template select<64, 2>(1) = xs + yc;
                }
            }
        }
        Core::store_f32(Y, kQDim, kQDim, M, (tile0 + 2 * tn) * 16, row0, acc);
    }
};

template<class Kernel>
inline sycl::nd_range<2> q6k_qkv_grid(size_t n_wg, int M) {
    const size_t m_wg = (size_t(M) + kRowsWg - 1) / kRowsWg;
    return sycl::nd_range<2>({n_wg * Kernel::THREADS, m_wg}, {size_t(Kernel::THREADS), 1});
}

// Explicit dual launch (the gate screens WN with it). Throws on invalid arguments.
inline sycl::event launch_dsv41_q6k_dual_qkv_v6(sycl::queue& q, const void* W_qa, const void* W_kv,
                                                const sycl::half* X_hf, float* qa, float* kv_raw, int M, int wn,
                                                bool c2) {
    if (!q.is_in_order() || !dual_wn_ok(wn) || !valid_dual_qkv_io(W_qa, W_kv, X_hf, qa, kv_raw, M))
        throw std::invalid_argument("DSV41 Q6_K dual QKV V6 invalid launch arguments");
    const auto* wa = static_cast<const uint8_t*>(W_qa);
    const auto* wk = static_cast<const uint8_t*>(W_kv);
    const int rows = c2 ? dual_c2_rows_per_launch(M) : 0;
    const int step = rows ? rows : M;
    sycl::event ev;
    for (int r0 = 0; r0 < M; r0 += step) {
        const size_t r = size_t(r0);
        const int m = M - r0 < step ? M - r0 : step;
        const sycl::half* x = X_hf + r * kEmbd;
        float* ya = qa + r * kNqa;
        float* yk = kv_raw + r * kNkv;
        auto go = [&]<int WN>() {
            using Kernel = EsimdDsv41Q6KDualQkvV6Kernel<WN>;
            ev = ::b70::prof_emit(q.parallel_for(q6k_qkv_grid<Kernel>(size_t(kQkvPanels / WN), m),
                                                 Kernel{wa, wk, x, ya, yk, m}));
        };
        switch (wn) {
            case 4: go.template operator()<4>(); break;
            case 2: go.template operator()<2>(); break;
            default: go.template operator()<1>(); break;
        }
    }
    return ev;
}

// Explicit fused wq_b + RoPE launch with a ready rope_cs table (shared::launch_dsv41_rope_cs_table for the
// same pos0, M and ratio). Throws on invalid arguments.
inline sycl::event launch_dsv41_q6k_wqb_rope_v6(sycl::queue& q, const void* W_qb, const sycl::half* X_hf, float* Y,
                                                const float* rope_cs, int M) {
    if (!q.is_in_order() || !valid_wqb_rope_io(W_qb, X_hf, Y, rope_cs, M) || wqb_wn(M) != 8)
        throw std::invalid_argument("DSV41 Q6_K wq_b RoPE V6 invalid launch arguments");
    using Kernel = EsimdDsv41Q6KWqbRopeV6Kernel<8>;
    const auto* w = static_cast<const uint8_t*>(W_qb);
    const int rows = wqb_c2_rows_per_launch(M);
    const int step = rows ? rows : M;
    sycl::event ev;
    for (int r0 = 0; r0 < M; r0 += step) {
        const size_t r = size_t(r0);
        const int m = M - r0 < step ? M - r0 : step;
        ev = ::b70::prof_emit(q.parallel_for(q6k_qkv_grid<Kernel>(size_t(kQDim / (32 * 8)), m),
                                             Kernel{w, X_hf + r * kQLora, Y + r * size_t(kQDim),
                                                    rope_cs + r * kCsPitch, m}));
    }
    return ev;
}

#endif  // !B70_SHARED_HOST_ONLY && !B70_XE_LPG

#ifndef B70_SHARED_HOST_ONLY
// Graph entry: false (nothing launched) unless cfg_dual_qkv(M) is enabled and the shapes / I/O are valid.
// Replaces wq_a + wkv; X_hf is the plain FP16 pack of the attention input.
inline bool try_launch_dsv41_q6k_dual_qkv_prefill_v6(sycl::queue& q, const void* W_qa, const void* W_kv,
                                                     const sycl::half* X_hf, float* qa, float* kv_raw, int M,
                                                     int N_qa, int N_kv, int K) {
#ifdef B70_XE_LPG
    (void)q; (void)W_qa; (void)W_kv; (void)X_hf; (void)qa; (void)kv_raw; (void)M; (void)N_qa; (void)N_kv; (void)K;
    return false;
#else
    const int cfg = cfg_dual_qkv(M);
    if (!cfg || N_qa != kNqa || N_kv != kNkv || K != kEmbd || !q.is_in_order() || !dual_wn_ok(cfg_wn(cfg)) ||
        !valid_dual_qkv_io(W_qa, W_kv, X_hf, qa, kv_raw, M))
        return false;
    launch_dsv41_q6k_dual_qkv_v6(q, W_qa, W_kv, X_hf, qa, kv_raw, M, cfg_wn(cfg), cfg_c2(cfg));
    return true;
#endif
}

// Graph entry: false (nothing launched) unless cfg_wqb_rope(M) is enabled and the shapes / I/O / RoPE
// arguments are valid. Builds rope_cs [M, 64] (caller scratch) and launches the fused GEMM.
inline bool try_launch_dsv41_q6k_wqb_rope_prefill_v6(sycl::queue& q, const void* W_qb, const sycl::half* X_hf,
                                                     float* Y, float* rope_cs, int pos0, int M, int ratio, int N,
                                                     int K) {
#ifdef B70_XE_LPG
    (void)q; (void)W_qb; (void)X_hf; (void)Y; (void)rope_cs; (void)pos0; (void)M; (void)ratio; (void)N; (void)K;
    return false;
#else
    const int cfg = cfg_wqb_rope(M);
    if (!cfg || N != kQDim || K != kQLora || !q.is_in_order() || cfg_wn(cfg) != wqb_wn(M) ||
        !valid_rope_args(pos0, M, ratio) || !valid_wqb_rope_io(W_qb, X_hf, Y, rope_cs, M))
        return false;
    shared::launch_dsv41_rope_cs_table(q, rope_cs, pos0, M, ratio);
    launch_dsv41_q6k_wqb_rope_v6(q, W_qb, X_hf, Y, rope_cs, M);
    return true;
#endif
}
#else
template<class Queue>
inline bool try_launch_dsv41_q6k_dual_qkv_prefill_v6(Queue&, const void*, const void*, const void*, float*, float*,
                                                     int, int, int, int) {
    return false;
}
template<class Queue>
inline bool try_launch_dsv41_q6k_wqb_rope_prefill_v6(Queue&, const void*, const void*, float*, float*, int, int, int,
                                                     int, int) {
    return false;
}
#endif

}  // namespace b70::dsv41_q6k_qkv_v6
