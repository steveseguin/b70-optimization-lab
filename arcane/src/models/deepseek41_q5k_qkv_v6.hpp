#pragma once
// Wave-21P Track A: Balanced Q5_K FP16-XMX V6 kernels for the DeepSeek-V4.1 attention QKV projections
// (the qkv_proj_s stage of deepseek41_graph.hpp attention()) at the Balanced prefill buckets M = 256 / 512.
// Opt-in, not wired into the graph.
//
// 1. Dual QKV (try_launch_dsv41_q5k_dual_qkv_prefill_v6): wq_a (N = 1280, K = 5120 -> FP32 qa [M, 1280])
//    and wkv (N = 512, K = 5120 -> FP32 kv_raw [M, 512]) in one launch over the shared FP16 X_hf [M, 5120]
//    (no per-32 input sums are read, so a plain FP16 pack is enough). The 1792 output columns are 56 panels
//    of 32: panels 0..39 read W_qa and store qa, panels 40..55 read W_kv and store kv_raw. WN in {1, 2, 4}
//    divides both 40 and 16, so no work-group straddles the two weights (8 does not divide 56).
//    Every output tile runs the V6 C1 arithmetic of xe2_dsv41_q5k_prefill_v6.hpp unchanged (same SLM
//    fold, same K order), so qa / kv_raw are bit-identical to launch_dsv41_q5k_v6 on each weight alone.
//
// 2. wq_b + forward RoPE (try_launch_dsv41_q5k_wqb_rope_prefill_v6): the V6 C1 wq_b GEMM (N = 32768 =
//    64 heads x 512, K = 1280) with the RoPE of dsv41_attn::rope_last64_inplace_f32 applied to the FP32
//    accumulators before the store. A V6 thread owns a 32-row x 32-column tile, acc[nt][r] = rows
//    row0 + 8r .. + 7, columns col0 + 16nt .. + 15 (element 16i + c, the 8 x 16 DPAS layout the 2D store
//    writes). Panel p = col0 / 32 of head p / 16: panel_in_head 0..13 is stored unchanged; 14 holds RoPE
//    pairs 0..15 (columns 448..479) and 15 holds pairs 16..31 (480..511); pair 16h + 8nt + j sits in
//    elements (i, 2j) / (i, 2j + 1) of acc[nt][r].
//    cos / sin: the ESIMD backend has no bit-exact equivalent of sycl::cos / sycl::sin, so a small SPMD
//    kernel with the RopeLast64F32FastKernel properties and expressions (Rope::angle, sycl::cos(theta) *
//    magnitude, sycl::sin(theta) * magnitude) writes c / s per (row, pair) to a caller-provided table
//    rope_cs [M, 64] (c[32] | s[32]), and the epilogue computes x * c - y * s, x * s + y * c in FP32 with
//    every product rounded on its own (the operations of detail::rotate; see the epilogue for why the
//    products are kept out of mad contraction explicitly). The result is bit-identical (memcmp == 0) to
//    launch_dsv41_q5k_v6_c2(wq_b) followed by rope_last64_inplace_f32(q, Y, pos0, nullptr, M, 64, 512,
//    ratio, true, true). The table depends only on (pos0, M, ratio): a caller can build it once per
//    forward and ratio and pass it to launch_dsv41_q5k_wqb_rope_v6 directly.
//
// Numerics: V6 Balanced (cosine vs FP32 >= 0.99995); NOT bit-identical to V2-V5. Precondition as V6:
// |d * sc * 31| and |dmin * mn| below 65504. Gates: test_dsv41_w21p_q5k_qkv_v6_gpu.{cpp,py} (Card 4).

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

#include "xe2_dsv41_q5k_prefill_v6.hpp"
#ifndef B70_SHARED_HOST_ONLY
#include "device.hpp"
#include "xe2_dsv41_attn.hpp"
#endif

namespace b70::dsv41_qkv_v6 {

namespace v6 = ::b70::dsv41_q5k_v6;

inline constexpr uint32_t kTileBytes = v6::kTileBytes;  // 16 columns x 256 K of repacked Q5_K, 2816 B
inline constexpr size_t kMax2d = v6::kMax2d;
inline constexpr int kEmbd = 5120, kQLora = 1280, kHeads = 64, kHeadDim = 512, kQDim = kHeads * kHeadDim;
inline constexpr int kRopeDim = 64, kRopePairs = kRopeDim / 2, kCsPitch = 2 * kRopePairs;  // rope_cs row: c | s
inline constexpr int kNqa = kQLora, kNkv = kHeadDim, kNqkv = kNqa + kNkv;
inline constexpr int kQaPanels = kNqa / 32, kKvPanels = kNkv / 32, kQkvPanels = kQaPanels + kKvPanels;
inline constexpr int kWm = v6::kWm, kRowsWg = v6::kRowsWg;
inline constexpr long kResidentThreads = v6::kResidentThreads;
static_assert(kQkvPanels == 56 && kQaPanels == 40 && kKvPanels == 16);
static_assert(kHeadDim % 32 == 0 && kRopeDim == 64 && kHeadDim - kRopeDim == 14 * 32);

// ---- Dual QKV -----------------------------------------------------------------------------------------
// One thread per 32 x 32 output tile across both weights.
inline constexpr long dual_threads(int M) noexcept { return M < 1 ? 0 : (long(M) + 31) / 32 * kQkvPanels; }
inline constexpr bool dual_wn_ok(int wn) noexcept {
    return (wn == 1 || wn == 2 || wn == 4) && kQaPanels % wn == 0 && kKvPanels % wn == 0;
}
// C2 rows per launch (a multiple of 128), or 0 for one launch: the V6 rule (split only between one and
// 1.5 waves of resident threads). The dual launch has 448 threads at M = 256 and 896 at M = 512, so the
// Balanced buckets never split; C2 first applies at M = 1153.
inline constexpr int dual_c2_rows_per_launch(int M) noexcept {
    const long t = dual_threads(M);
    if (t <= kResidentThreads || t > kResidentThreads + kResidentThreads / 2) return 0;
    const int rows = ((M + 1) / 2 + kRowsWg - 1) / kRowsWg * kRowsWg;
    return rows < M ? rows : 0;
}

// Launch configuration: 0 = keep the shipped wq_a / wkv dispatch, else WN * 10 + C (C = 1 one launch,
// 2 = C2 wave split). Exact Balanced buckets only; a bucket is enabled iff both independent Card-4
// processes of test_dsv41_w21p_q5k_qkv_v6_gpu measure >= 1.10x for FP16 pack + dual vs the graph route
// pack+sum + wq_a + wkv (cold 40-slot rotational A B B A). WN from the Card-4 screen; C2 never applies
// here (one wave). Card-4 gate 2026-12-16, two processes: M = 256 WN 2 2.009x / 2.011x (vs V6 wq_a + M8
// DPAS wkv), M = 512 WN 1 1.938x / 1.946x (vs V5 wq_a + V6 wkv).
inline constexpr int cfg_dual_qkv(int M) noexcept {
    if (M == 256) return 21;
    if (M == 512) return 11;
    return 0;
}
inline constexpr int cfg_wn(int cfg) noexcept { return cfg / 10; }
inline constexpr bool cfg_c2(int cfg) noexcept { return cfg % 10 == 2; }

inline size_t dual_w_bytes(int N) noexcept { return size_t(N / 16) * size_t(kEmbd / 256) * kTileBytes; }

// I/O for one dual launch: W_qa [1280 x 5120] and W_kv [512 x 5120] repacked Q5_K, X_hf FP16 [M, 5120],
// qa FP32 [M, 1280], kv_raw FP32 [M, 512]. All bases 64-byte aligned; neither output may overlap the other
// or any input (the two weights may alias: both are read-only).
inline bool valid_dual_qkv_io(const void* w_qa, const void* w_kv, const void* x_hf, const void* qa,
                              const void* kv, int M) noexcept {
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

// ---- wq_b + RoPE ----------------------------------------------------------------------------------------
// wq_b runs V6 C1 at the c1_wn width (8 for N = 32768 at every M). C2 never splits wq_b: one launch has
// ceil(M / 32) * 1024 threads, which is in (2048, 3072] only for M = 65..96, and there the half-height
// chunk (128 rows) already covers M.
inline constexpr int wqb_wn(int M) noexcept { return v6::c1_wn(kQDim, M, 1); }
inline constexpr int wqb_c2_rows_per_launch(int M) noexcept { return v6::c2_rows_per_launch(kQDim, M, 1); }

// 0 = keep V6(wq_b) + rope_last64_inplace_f32, else WN * 10 + C as above. Enabled iff both Card-4
// processes measure >= 1.08x for table + fused launch vs V6 + RoPE (cold 40-slot rotational A B B A).
// Card-4 gate 2026-12-16, two processes: M = 256 1.105x / 1.109x (on); M = 512 1.074x / 1.070x (off: the
// fused launch is ~670 us either way, but V6 + RoPE measured 717 us there against 772 us in a one-process
// smoke run). The in-place RoPE pass after the GEMM touches 64-column slices of a Y that no longer fits in
// L2; the fused epilogue rotates in registers instead.
inline constexpr int cfg_wqb_rope(int M) noexcept {
    if (M == 256) return 81;
    return 0;
}

inline constexpr bool valid_rope_args(int pos0, int M, int ratio) noexcept {
    return M >= 1 && pos0 >= 0 && pos0 <= std::numeric_limits<int32_t>::max() - M && ratio >= 0 && ratio <= 2;
}
inline size_t wqb_w_bytes() noexcept { return size_t(kQDim / 16) * size_t(kQLora / 256) * kTileBytes; }
inline constexpr size_t rope_cs_floats(int M) noexcept { return M < 1 ? 0 : size_t(M) * kCsPitch; }

// I/O for one fused wq_b launch: W_qb [32768 x 1280] repacked Q5_K, X_hf FP16 [M, 1280], Y FP32 [M, 32768],
// rope_cs FP32 [M, 64] (written by the table kernel, read by the GEMM). All bases 64-byte aligned; Y and
// rope_cs may not overlap each other or any input.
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

// Per-(row, pair) cos / sin of the forward RoPE, computed exactly as RopeLast64F32FastKernel does
// (same properties, same expressions): rope_cs[m * 64 + pair] = c, rope_cs[m * 64 + 32 + pair] = s.
struct Dsv41RopeCsTableKernel {
    float* cs;
    int pos0;
    dsv41_attn::detail::Rope rope;
    int M;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const int m = static_cast<int>(it.get_group(0));
        if (m >= M) return;
        const int pair = static_cast<int>(it.get_local_linear_id());
        const int pos = pos0 + m;
        const float theta = rope.angle(pos, pair);
        const float c = sycl::cos(theta) * rope.magnitude;
        const float s = sycl::sin(theta) * rope.magnitude;
        cs[size_t(m) * kCsPitch + pair] = c;
        cs[size_t(m) * kCsPitch + kRopePairs + pair] = s;
    }
};

// Shared V6 C1 main loop (xe2_dsv41_q5k_prefill_v6.hpp EsimdDsv41Q5KPrefillV6Kernel, dense G = 1): the
// work-group stages its 2 * WN 16-column tiles per 64-K stage into SLM as scaled FP16 VNNI and every
// thread chains DPAS over the whole K for its 32 x 32 tile. Must be called right after slm_init<SLM>().
template<int WN>
struct QkvV6Core {
    static constexpr int WM = kWm, NT = 2, RP = 4, TN = 2 * WN, THREADS = WM * WN;
    static constexpr uint32_t K16 = 512u;            // 16 K x 16 columns of FP16 VNNI
    static constexpr uint32_t TILE_STAGE = 4u * K16;  // 64 K per stage
    static constexpr uint32_t STAGE = TN * TILE_STAGE;
    static constexpr uint32_t SLM = 2u * STAGE;
    static_assert(THREADS == 2 * TN, "one (tile, K-half) unpack unit per thread");
    static_assert(SLM <= 64u * 1024u);

    // W: repacked weight of this work-group's output, tile0: its first 16-column tile, X: FP16 [M, K].
    // Returns false (nothing to store) for threads whose rows start at or past M.
    static inline bool run(int lane, int tile0, int row0, const uint8_t* W, const sycl::half* X, int M, int K,
                           sycl::ext::intel::esimd::simd<float, 128> (&acc)[NT][RP]) SYCL_ESIMD_FUNCTION {
        namespace dp = dense_kquant_iq4xs_dpas;
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        using hf = sycl::half;
        const int tn = lane % WN, nb = K / 256, stages = K / 64;
        const bool active = row0 < M;
        const unsigned mh = unsigned(M - 1), xw = unsigned(K * 2 - 1);
        const int t = lane >> 1, h = lane & 1;
        const uint32_t* tsrc =
            reinterpret_cast<const uint32_t*>(W + size_t(tile0 + t) * size_t(nb) * kTileBytes);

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
                es::simd<hf, 512> a =
                    esx::lsc_load_2d<hf, 16, 32, 1, false, false>(X, xw, mh, xw, s * 64 + kk * 16, row0);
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
        if (!active) return false;
        compute(stages - 1, uint32_t((stages - 1) & 1) * STAGE);
        return true;
    }

    // The V6 FP32 store (full 8-row blocks by 2D store, the M tail row by row).
    static inline void store(float* Y, int N, int M, int col0, int row0,
                             sycl::ext::intel::esimd::simd<float, 128> (&acc)[NT][RP]) SYCL_ESIMD_FUNCTION {
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        const unsigned mh = unsigned(M - 1), yw = unsigned(N * 4 - 1);
        #pragma unroll
        for (int nt = 0; nt < NT; ++nt)
            #pragma unroll
            for (int r = 0; r < RP; ++r) {
                const int row = row0 + r * 8;
                if (row >= M) continue;
                if (row + 8 <= M)
                    esx::lsc_store_2d<float, 16, 8>(Y, yw, mh, yw, unsigned(col0 + nt * 16), unsigned(row), acc[nt][r]);
                else
                    for (int i = 0; i < M - row; ++i)
                        es::block_store<float, 16>(Y + size_t(row + i) * N + col0 + nt * 16,
                                                   acc[nt][r].template select<16, 1>(i * 16));
            }
    }
};

// Dual QKV: work-group gn covers panels [gn * WN, gn * WN + WN) of the 56; the first 40 are wq_a.
template<int WN>
struct EsimdDsv41Q5KDualQkvV6Kernel {
    using Core = QkvV6Core<WN>;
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
        if (!Core::run(lane, tile0, row0, kv ? WKV : WQA, X, M, kEmbd, acc)) return;
        Core::store(kv ? YKV : YQA, kv ? kNkv : kNqa, M, (tile0 + 2 * tn) * 16, row0, acc);
    }
};

// wq_b + forward RoPE on the last 64 columns of every 512-column head.
template<int WN>
struct EsimdDsv41Q5KWqbRopeV6Kernel {
    using Core = QkvV6Core<WN>;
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
        if (!Core::run(lane, tile0, row0, W, X, M, kQLora, acc)) return;
        const int panel = tile0 / 2 + tn;
        const int pih = panel % (kHeadDim / 32);
        if (pih >= (kHeadDim - kRopeDim) / 32) {
            // Pairs 16h .. 16h + 15 of rows row0 .. row0 + 31. detail::rotate: x' = x c - y s, y' = x s + y c.
            const int h = pih - (kHeadDim - kRopeDim) / 32;
            const unsigned mh = unsigned(M - 1), cw = unsigned(kCsPitch * 4 - 1);
            // The ESIMD backend contracts a product feeding an add / sub into mad even under
            // -ffp-contract=off (Card-4 diagnosis 2026-12-16: the plain epilogue matched fma(x, c, -(y s))
            // on every pair, the SPMD reference matched separately rounded products on every pair). Each
            // product therefore passes through an XOR with a run-time zero (M >= 1 is validated on the host,
            // so M >> 31 == 0), which the compiler cannot fold: every product is rounded on its own, as in
            // detail::rotate. XOR 0 is the identity on every bit pattern, NaN included.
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
                es::simd<float, 128> sb =
                    esx::lsc_load_2d<float, 16, 8>(CS, cw, mh, cw, kRopePairs + h * 16, row);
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
        Core::store(Y, kQDim, M, (tile0 + 2 * tn) * 16, row0, acc);
    }
};

template<class Kernel>
inline sycl::nd_range<2> qkv_v6_grid(size_t n_wg, int M) {
    const size_t m_wg = (size_t(M) + kRowsWg - 1) / kRowsWg;
    return sycl::nd_range<2>({n_wg * Kernel::THREADS, m_wg}, {size_t(Kernel::THREADS), 1});
}

// Fills rope_cs [M, 64] for rows pos0 .. pos0 + M - 1. Throws on invalid arguments.
inline sycl::event launch_dsv41_rope_cs_table(sycl::queue& q, float* rope_cs, int pos0, int M, int ratio) {
    if (!q.is_in_order() || !rope_cs || (uintptr_t(rope_cs) & 63u) || !valid_rope_args(pos0, M, ratio))
        throw std::invalid_argument("DSV41 RoPE cos/sin table invalid launch arguments");
    const auto rope = dsv41_attn::detail::resolve_rope(ratio);
    return ::b70::prof_emit(q.parallel_for(sycl::nd_range<1>{size_t(M) * size_t(kRopePairs), size_t(kRopePairs)},
                                           Dsv41RopeCsTableKernel{rope_cs, pos0, rope, M}));
}

// Explicit dual launch (the gate screens WN and C1 / C2 with it). Throws on invalid arguments.
inline sycl::event launch_dsv41_q5k_dual_qkv_v6(sycl::queue& q, const void* W_qa, const void* W_kv,
                                                const sycl::half* X_hf, float* qa, float* kv_raw, int M, int wn,
                                                bool c2) {
    if (!q.is_in_order() || !dual_wn_ok(wn) || !valid_dual_qkv_io(W_qa, W_kv, X_hf, qa, kv_raw, M))
        throw std::invalid_argument("DSV41 Q5_K dual QKV V6 invalid launch arguments");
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
            using Kernel = EsimdDsv41Q5KDualQkvV6Kernel<WN>;
            ev = ::b70::prof_emit(q.parallel_for(qkv_v6_grid<Kernel>(size_t(kQkvPanels / WN), m),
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

// Explicit fused wq_b + RoPE launch with a ready rope_cs table (launch_dsv41_rope_cs_table for the same
// pos0, M and ratio). WN = wqb_wn(M); C2 is the V6 rule (never splits wq_b). Throws on invalid arguments.
inline sycl::event launch_dsv41_q5k_wqb_rope_v6(sycl::queue& q, const void* W_qb, const sycl::half* X_hf, float* Y,
                                                const float* rope_cs, int M) {
    if (!q.is_in_order() || !valid_wqb_rope_io(W_qb, X_hf, Y, rope_cs, M) || wqb_wn(M) != 8)
        throw std::invalid_argument("DSV41 Q5_K wq_b RoPE V6 invalid launch arguments");
    using Kernel = EsimdDsv41Q5KWqbRopeV6Kernel<8>;
    const auto* w = static_cast<const uint8_t*>(W_qb);
    const int rows = wqb_c2_rows_per_launch(M);
    const int step = rows ? rows : M;
    sycl::event ev;
    for (int r0 = 0; r0 < M; r0 += step) {
        const size_t r = size_t(r0);
        const int m = M - r0 < step ? M - r0 : step;
        ev = ::b70::prof_emit(q.parallel_for(qkv_v6_grid<Kernel>(size_t(kQDim / (32 * 8)), m),
                                             Kernel{w, X_hf + r * kQLora, Y + r * size_t(kQDim),
                                                    rope_cs + r * kCsPitch, m}));
    }
    return ev;
}

#endif  // !B70_SHARED_HOST_ONLY && !B70_XE_LPG

#ifndef B70_SHARED_HOST_ONLY
// Graph entry: false (nothing launched) unless cfg_dual_qkv(M) is enabled and the shapes / I/O are
// valid. Replaces pack+sum + wq_a + wkv; X_hf is the plain FP16 pack of the attention input.
inline bool try_launch_dsv41_q5k_dual_qkv_prefill_v6(sycl::queue& q, const void* W_qa, const void* W_kv,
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
    launch_dsv41_q5k_dual_qkv_v6(q, W_qa, W_kv, X_hf, qa, kv_raw, M, cfg_wn(cfg), cfg_c2(cfg));
    return true;
#endif
}

// Graph entry: false (nothing launched) unless cfg_wqb_rope(M) is enabled and the shapes / I/O / RoPE
// arguments are valid. Builds rope_cs [M, 64] (caller scratch) and launches the fused GEMM; Y then equals
// V6(wq_b) followed by rope_last64_inplace_f32(q, Y, pos0, nullptr, M, 64, 512, ratio, true, true).
inline bool try_launch_dsv41_q5k_wqb_rope_prefill_v6(sycl::queue& q, const void* W_qb, const sycl::half* X_hf,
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
    launch_dsv41_rope_cs_table(q, rope_cs, pos0, M, ratio);
    launch_dsv41_q5k_wqb_rope_v6(q, W_qb, X_hf, Y, rope_cs, M);
    return true;
#endif
}
#else
// Host-only builds have no SYCL queue type; any queue-like argument gets the no-launch stubs.
template<class Queue>
inline bool try_launch_dsv41_q5k_dual_qkv_prefill_v6(Queue&, const void*, const void*, const void*, float*, float*,
                                                     int, int, int, int) {
    return false;
}
template<class Queue>
inline bool try_launch_dsv41_q5k_wqb_rope_prefill_v6(Queue&, const void*, const void*, float*, float*, int, int, int,
                                                     int, int) {
    return false;
}
#endif

}  // namespace b70::dsv41_qkv_v6
