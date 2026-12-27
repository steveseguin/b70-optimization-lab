#pragma once
// Wave-28G: FP16 MLA DPAS of DeepSeek-V4.1 for wide launches. Both kernels keep the per-query arithmetic of H32_SPLIT_SLM
// and change only which work-group runs which query. A B70 holds 64 work-groups of 32 threads at a time.
//
// Prefill, any M >= 17: xe2_dsv41_mla_qtile.hpp fixes M to 256 or 512 and gives each work-group 8 queries. Here a
// work-group runs Dsv41MlaQTilePrefillKernel::run_query over up to 16 consecutive queries, with the rows cut into 32
// blocks (64 per started 512 rows) of two 32-head work-groups, so a launch fills whole waves. Bits equal H32_SPLIT_SLM.
//
// Wide decode step, M >= kWideWholeMinM slots: xe2_dsv41_wide_attn.hpp runs slices of 16 slots one after the other, and
// a whole-token slice fills only half the card. One launch over all slots needs neither the slices nor split-K, whose
// partials are 8 x 128 KiB per slot. Bits equal the M = 1 whole-token kernel, not split-K (relL2 about 1e-5).
//
// There is no INT8 here despite the file name. INT8 keys fail the accuracy gate (cos 0.977 at |Q| = 1e3), and INT8
// values cannot reach 1.15x: the kernel without any P * V work is only 1.12x faster than QM8_BLOCK.
//
// B70_DSV41_MLA_FAST=0 restores QM8_BLOCK at M = 256 / 512, H32_SPLIT_SLM elsewhere, and split-K in every wide step.
//
// Wave-28M, wide steps of 17..32 slots: the only reader of the output is the INT8 wo_a, one group of 8 heads x 512 dims per
// row. A work-group holds 4 whole groups, so its epilogue rounds them itself (dsv41_q8p_int8::Rows, lossy): a quarter of
// the FP32 bytes and no second pass. The attention arithmetic and its full 16-bit K / V are unchanged. The same epilogue
// in the ragged prefill kernel lost (MLA + wo_a 0.93-0.99x up to M = 256, 1.0x at 512), so prefill keeps FP16 rows.
//
// Wave-28P, wide steps: the attention reads the rings in place (WideDirectKernel), so 8 MiB of window copies per layer and
// three of five launches go away. Equal bits; B70_DSV41_MLA_PREFETCH=0 restores the staged launches. Prefill is unchanged:
// prefetch, cache hints, gather, a register tile mask and two barriers a tile instead of three all lost there (0.84-0.99x).
//
// Wave-28Q, prefill of 32 rows and more (use_h64): RaggedH64Kernel, equal bits. B70_DSV41_MLA_RAGGED_H64=0 restores
// RaggedPrefillKernel everywhere. 16 heads x 32 dims per
// thread (another sum order) was no faster at the same tile count, and a fourth barrier per step cost about 10%.
//
// Wave-28U, wide steps of 17..32 slots with INT8 rows: WideDirectH64Kernel, the same step on the rings, equal bits.
// B70_DSV41_MLA_WIDE_H64=0 restores WideDirectKernel. The FP16 output keeps WideDirectKernel at every width.
//
// Wave-29B: with one work-group per slot, WideDirectH64Kernel<true> stores the new ring row itself after its last read of the
// ring, which saves the WriteRingFromKvKernel launch. Equal bits; B70_DSV41_MLA_FUSE_RING=0 restores that launch.
//
// Wave-29E: SPLIT_P = false in both H64 kernels rounds the softmax weights to one FP16 instead of an FP16 pair (Q stays a
// pair, K / V stay FP16). A quarter of the DPAS and half of the P traffic go away: 1.05-1.07x. Lossy, relL2 about 2e-4 on the
// attention output, far below the INT8 rounding of the wo_a input that follows. B70_DSV41_MLA_SINGLE_P=0 restores the pair.
// Loading the rows of the next step before P * V lost with either P (0.94-0.96x with the pair).
//
// Wave-29G: SPLIT_Q = false, on top of SPLIT_P = false, also rounds Q to one FP16: half of the score DPAS go away, another
// 1.06-1.08x. Lossy, relL2 about 4e-4 on the attention output for |Q| near 1, and about 3e-3 at |Q| = 1e3, where an FP16 step
// of Q moves a score by a good part of 1. Rounding Q * scale instead has the same speed and is no closer.
// B70_DSV41_MLA_SINGLE_Q=0 restores the pair of Q; B70_DSV41_MLA_SINGLE_P=0 restores both pairs.
//
// Wave-29M: Q_HF = true, on top of the single Q, reads rotated queries that wq_b already stored as FP16 (half of the bytes, equal
// bits), and out_sx = nullptr leaves out the block sums, which only a Q5_K wo_a reads. A kernel of the FP32 queries can not read
// such rows, so with q_hf set the launchers below throw where they would otherwise decline or pick another kernel.
// The MLA alone is 1.13-1.14x at 256 .. 512 rows and 1.03-1.05x at 17 .. 32. B70_DSV41_MLA_Q_HF=0 restores FP32 queries and the sums.
//
// Wave-31 (--kv fp4): FP4 = true in the two H64 kernels reads the compressed rows from an FP4 slab and dequantizes them to FP16
// on their way into the K and V tiles. Only the default forms exist (single P and Q, fused ring row); with anything else the
// launchers return false before they submit a kernel, and the callers take attend_and_update_window_dpas(_wide).
//
// Wave-32 / 35: wide steps of 33..128 slots run as 2..4 launches of 17..32 (17 + 16 at 33), at::wide32_even_slice. Every kernel
// keeps kWideKernelSlots slots. FP16 rows start where one launch would put them; for INT8 rows see Wave-34.
//
// Wave-34, INT8 rows of 33..128 slots: all launches write into one woa_rows(attn, M), so wo_a and wo_b run once over all rows
// and read their weights once. B70_DSV41_WIDE64_WOA_ONCE=0 restores one block per slice (woa_wide_rows). The rows and scales
// have equal bits either way; wo_a / wo_b do not, since up to 32 rows they are other kernels (try_wo_ab_prequant).
//
// Wave-48A, prefill with single P and Q (the default): RaggedH64V3Kernel, equal bits. The largest cost of RaggedH64Kernel was the
// K / V format conversion, not the row loads. B70_DSV41_MLA_RAGGED_H64_V3=0 restores RaggedH64Kernel<false, false, ...>.
// Moving the row loads and the K store of RaggedH64Kernel into split barriers, with nothing else changed, gave 0.99-1.02x.
#include "xe2_dsv41_mla_qtile.hpp"
#include "xe2_dsv41_wide_attn.hpp"
#include "deepseek41_q8p_int8_fast.hpp"
#include <cstdlib>

namespace b70::dsv41_mla_fast {
// B70_DSV41_MLA_RAGGED_H64_V3 (Wave-48A). Only the string "0" turns it off.
inline bool ragged_h64_v3_enabled() noexcept {
#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)
    return false;
#else
    static const bool on = [] {
        const char* s = std::getenv("B70_DSV41_MLA_RAGGED_H64_V3");
        return !(s && s[0] == '0' && s[1] == '\0');
    }();
    return on;
#endif
}
}  // namespace b70::dsv41_mla_fast

#if !defined(B70_XE_LPG) && !defined(B70_SHARED_HOST_ONLY)
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <utility>

namespace b70::dsv41_mla_fast {

namespace at = ::b70::dsv41_attn;
inline constexpr int kMinRows = 17, kMaxQm = 16, kWaveBlocks = 32;

constexpr int blocks_for(int M) {
    const int64_t span = int64_t(kWaveBlocks) * kMaxQm;
    const int64_t b = ((int64_t(M) + span - 1) / span) * kWaveBlocks;
    return int(b < M ? b : M);
}
constexpr int block_begin(int M, int blocks, int b) { return int(int64_t(M) * b / blocks); }
static_assert(blocks_for(17) == 17 && blocks_for(275) == 32 && blocks_for(512) == 32 && blocks_for(513) == 64);
static_assert(block_begin(513, 64, 64) == 513 && block_begin(275, 32, 1) == 8);

// Where RaggedH64Kernel beats RaggedPrefillKernel (cold L2). Below 32 rows it leaves cores idle; a lone row past a whole
// round of 32 loses at 33 and 65; with few compressed keys the setup of a query needs 256 rows to pay off.
constexpr bool use_h64(int M, int selected) {
    return M >= 256 || (M >= 32 && selected >= 256 && (M % kWaveBlocks != 1 || M > 96));
}
static_assert(!use_h64(31, 512) && use_h64(32, 512) && !use_h64(33, 512) && !use_h64(65, 512) && use_h64(274, 0));

// The INT8 wo_a input at the front of the [M, 32768] FP32 attention buffer, a quarter of it (rows_bytes(M, 4096, 8)).
inline dsv41_q8p_int8::Rows woa_rows(void* attn, int M) noexcept {
    return dsv41_q8p_int8::rows_at(attn, M, dsv41_q8p_int8::kOIn, dsv41_q8p_int8::kOGroups);
}

struct RaggedPrefillKernel {
    using Base = at::qtile_detail::Dsv41MlaQTilePrefillKernel<kMaxQm, false>;
    Base b;
    int M, blocks;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace es = at::es;
        es::slm_init<Base::SLM_TOTAL_BYTES>();
        const int group = int(it.get_group(0)), tid = int(it.get_local_id(1));
        const int block = group >> 1, qg = tid >> 3, ds = tid & 7;
        const int h0 = (group & 1) * Base::H_PER_WG + qg * Base::RC;
        const int m0 = block_begin(M, blocks, block), nq = block_begin(M, blocks, block + 1) - m0;

        // Inverse-RoPE table: thread tid owns pair tid of every query, with the operation order of the H32 epilogue.
        for (int q = 0; q < nq; ++q) {
            float theta = float(b.pos0 + m0 + q);
            for (int j = 0; j < tid; ++j) theta *= b.rope.theta_step;
            float a = theta;
            if (b.rope.yarn) {
                const float y = (float(tid) - b.rope.low) / (b.rope.high - b.rope.low);
                const float ramp = 1.0f - (y < 0.0f ? 0.0f : (y > 1.0f ? 1.0f : y));
                a = (theta * (1.0f / 16.0f)) * (1.0f - ramp) + theta * ramp;
            }
            const uint32_t off = Base::SLM_ROPE_OFF + uint32_t((q * 32 + tid) * 4);
            es::slm_scalar_store<float>(off, sycl::cos(a) * b.rope.magnitude);
            es::slm_scalar_store<float>(off + kMaxQm * 128u, -sycl::sin(a) * b.rope.magnitude);
        }
        es::barrier();
        for (int q = 0; q < nq; ++q) b.run_query(m0 + q, q, tid, qg, ds, h0);
    }
};

// Wave-28Q: the ragged prefill attention with all 64 heads of a query in one 64-thread work-group and two 16-key tiles
// per step. A tile is loaded and packed once per query, not once per 32 heads, and the row loads per thread and the
// barriers per key are halved. The two tiles of a step go through softmax and P * V one after the other, so the FP32
// operations and their order are those of H32_SPLIT_SLM: equal bits.
//
// SLM (all 128 KiB): K[2], V[2], scores[head][8 dim slices][2][16]. Thread h is the only reader of the scores of head h,
// so it writes P, alpha, then 1 / l and one inverse-RoPE pair over slices 0..3 of them without another barrier.
// SPLIT_P, SPLIT_Q: P or Q as an FP16 pair (hi + lo); see Wave-29E and Wave-29G above. Q_HF, SX: Wave-29M.
template <bool SPLIT_P, bool SPLIT_Q = true, bool Q_HF = false, bool SX = true, bool FP4 = false>
struct RaggedH64Kernel {
    static_assert(!(SPLIT_Q && Q_HF) && (SX || !SPLIT_Q));
    using QT = std::conditional_t<Q_HF, sycl::half, float>;
    static constexpr int PW = SPLIT_P ? 32 : 16;   // halves of P per tile
    static constexpr int TH = 64, DS = 8, BK = 16, NT = 2, LT = TH / NT, RD = 8;
    static constexpr uint32_t TILE = 16384u, V_OFF = NT * TILE, S_OFF = 2 * V_OFF, CELL = NT * 64u, HEAD = DS * CELL;
    static constexpr uint32_t SLM = S_OFF + TH * HEAD;
    static_assert(at::kHeads == TH && at::kHeadDim == 512 && LT * RD * 2 == at::kHeadDim && SLM == 131072u);
    static_assert(at::kHeadDim * 2 == 4 * 256 && at::kCompRowHalfs * 2 == 5 * 256);   // row units of 256 bytes
    const QT* q_rot;
    const float* sinks;
    const sycl::half* win;
    at::detail::CompSrc<FP4> comp;
    const int32_t* topk;
    int pos0, prev, ratio, selected;
    float scale;
    at::detail::Rope rope;
    sycl::half* out_hf;
    float* out_sx;
    int M, blocks;

    struct Step {   // one pair of tiles; rows are the 16 rows of this thread's tile
        at::es::simd<int32_t, 16> valid[NT];
        bool any[NT];
        at::es::simd<uint32_t, RD> rows[16];
    };

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    static constexpr uint32_t cell(int head, int slice) { return S_OFF + uint32_t(head) * HEAD + uint32_t(slice) * CELL; }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        at::es::slm_init<SLM>();
        const int block = int(it.get_group(0)), tid = int(it.get_local_id(1)), m1 = block_begin(M, blocks, block + 1);
        #pragma unroll 1
        for (int m = block_begin(M, blocks, block); m < m1; ++m) run_query(m, tid);
    }

    // Eight FP16 query rows [head][512] from head h0 on, dims ds * 64 .. + 63, as four DPAS operands.
    static ESIMD_INLINE void load_q_hf(const sycl::half* q_m, int h0, int ds,
                                       at::es::simd<sycl::half, 128> (&q)[4]) SYCL_ESIMD_FUNCTION {
        namespace es = at::es;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            es::simd<sycl::half, 64> v = es::block_load<sycl::half, 64>(q_m + size_t(h0 + r) * at::kHeadDim + ds * 64,
                                                                        es::properties{es::alignment<64>});
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) q[dt].template select<16, 1>(r * 16) = v.template select<16, 1>(dt * 16);
        }
    }

    // Dims [lt * 16, lt * 16 + 16) of the FP4 rows ids, zeros where vm is 0.
    static ESIMD_INLINE void load_fp4(const at::detail::Fp4Comp& c, const at::es::simd<int32_t, 16>& ids,
                                      const at::es::simd<int32_t, 16>& vm, int lt,
                                      at::es::simd<uint32_t, RD> (&rows)[16]) SYCL_ESIMD_FUNCTION {
        namespace es = at::es;
        namespace kf = ::b70::dsv41_kv_fp4;
        es::simd<uint64_t, 16> id64 = es::simd<uint64_t, 16>(es::simd<uint32_t, 16>(ids));
        id64.merge(0ull, vm == 0);
        kf::load_comp_rows16(c.data, c.scale, id64 * uint64_t(kf::kCompDataBytes), id64 * uint64_t(kf::kCompScaleBytes),
                             vm != 0, lt, rows);
    }

    // First step at or after t with a visible key; tiles if there is none. Uniform across the work-group.
    ESIMD_INLINE int fetch(Step& s, int t, int tiles, int n_raw, int len, int visible, const sycl::half* raw,
                           const int32_t* ids_m, int tid) const SYCL_ESIMD_FUNCTION {
        namespace es = at::es;
        constexpr auto a4 = es::properties{es::alignment<4>};
        const es::simd<int32_t, 16> lane(0, 1);
        const int mine = tid / LT;
        es::simd<int32_t, 16> ids[NT];
        #pragma unroll 1
        for (; t < tiles; t += NT) {
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int u = t + n, tb = (u - n_raw) * BK;
                if (u < n_raw) {
                    s.valid[n] = es::simd<int32_t, 16>(lane < (len - u * BK));
                    s.any[n] = true;
                } else {
                    ids[n] = -1;
                    if (tb + 16 <= selected) ids[n] = es::block_load<int32_t, 16>(ids_m + tb, a4);
                    else {
                        #pragma unroll 1
                        for (int k = 0; k < selected - tb; ++k) ids[n][k] = ids_m[tb + k];
                    }
                    const es::simd_mask<16> ok = (ids[n] >= 0) & (ids[n] < visible);
                    s.valid[n] = es::simd<int32_t, 16>(ok);
                    s.any[n] = ok.any();
                }
            }
            if (s.any[0] | s.any[1]) break;
        }
        if (t >= tiles) return tiles;
        const int u = t + mine;
        const es::simd<int32_t, 16> vm = mine ? s.valid[1] : s.valid[0];
        const bool is_comp = (u >= n_raw && (mine ? s.any[1] : s.any[0]));
        if constexpr (FP4) {
            if (is_comp) {
                load_fp4(comp, mine ? ids[1] : ids[0], vm, tid % LT, s.rows);
                return t;
            }
        }
        const char* base;
        es::simd<uint64_t, 16> offs;
        if (is_comp) {
            if constexpr (!FP4) base = reinterpret_cast<const char*>(comp + size_t((tid % LT) * RD * 2));
            offs = es::simd<uint64_t, 16>(es::simd<uint32_t, 16>(mine ? ids[1] : ids[0])) * uint64_t(at::kCompRowHalfs * 2);
        } else {   // a tile without a visible key loads window row 0 and masks it
            base = reinterpret_cast<const char*>(raw + size_t(u < n_raw ? u * BK : 0) * at::kHeadDim + size_t((tid % LT) * RD * 2));
            offs = es::simd<uint64_t, 16>(es::simd<uint32_t, 16>(lane)) * uint64_t(at::kHeadDim * 2);
        }
        offs.merge(0ull, vm == 0);   // an invalid key loads row 0, which exists, and is masked
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            const auto* cell = reinterpret_cast<const uint32_t*>(base + uint64_t(offs[k]));
            s.rows[k] = es::block_load<uint32_t, RD>(cell, a4) & (0u - uint32_t(vm[k]));
        }
        return t;
    }

    ESIMD_INLINE void run_query(int m, int tid) const SYCL_ESIMD_FUNCTION {
        namespace es = at::es;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        namespace dd = at::dpas_detail;
        using hf = sycl::half;
        constexpr auto a4 = es::properties{es::alignment<4>};
        const int ds = tid % DS, h0 = tid - ds, lt = tid % LT;
        const uint32_t load_off = uint32_t(tid / LT) * TILE;
        const int pos = pos0 + m, visible = ratio ? (pos + 1) / ratio : 0;
        const int len = (pos + 1 < at::kSwa) ? (pos + 1) : at::kSwa;
        const hf* raw = win + size_t(prev + m + 1 - len) * at::kHeadDim;
        const int32_t* ids_m = selected ? topk + size_t(m) * selected : nullptr;
        const QT* q_m = q_rot + size_t(m) * at::kHeads * at::kHeadDim;

        es::simd<hf, 128> q_hi[4], q_lo[SPLIT_Q ? 4 : 1];
        es::simd<float, 128> acc[4];
        if constexpr (Q_HF) load_q_hf(q_m, h0, ds, q_hi);
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            acc[dt] = 0.0f;
            if constexpr (Q_HF) continue;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const es::simd<float, 16> qf =
                    es::block_load<float, 16>(reinterpret_cast<const float*>(q_m) + size_t(h0 + r) * at::kHeadDim + ds * 64 + dt * 16, a4);
                const es::simd<hf, 16> qh(qf);
                q_hi[dt].template select<16, 1>(r * 16) = qh;
                if constexpr (SPLIT_Q) q_lo[dt].template select<16, 1>(r * 16) = es::simd<hf, 16>(qf - es::simd<float, 16>(qh));
            }
        }
        const float sink = sinks[tid];
        float m_run = sink;
        float l_run = ((std::bit_cast<uint32_t>(sink) & 0x7f800000u) != 0x7f800000u) ? 1.0f : 0.0f;

        const int n_raw = (len + BK - 1) / BK, tiles = n_raw + (selected + BK - 1) / BK;
        Step s;
        int t = fetch(s, 0, tiles, n_raw, len, visible, raw, ids_m, tid);
        if (t < tiles) dd::store_chunk_to_slm<true>(s.rows, lt, load_off);
        #pragma unroll 1
        while (t < tiles) {
            es::barrier();   // K is stored; P and V of the previous step are read
            dd::store_chunk_to_slm<false>(s.rows, lt, V_OFF + load_off);
            es::simd<int32_t, 16> valid[NT] = {s.valid[0], s.valid[1]};
            const bool any[NT] = {s.any[0], s.any[1]};
            {
                es::simd<float, 128> sc[NT];
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    sc[n] = 0.0f;
                    #pragma unroll
                    for (int dt = 0; dt < 4; ++dt) {
                        const es::simd<hf, 256> kb =
                            es::slm_block_load<hf, 256>(uint32_t(n) * TILE + uint32_t(ds * 4 + dt) * 512u);
                        sc[n] = xmx::dpas<8, 8, float>(sc[n], kb, q_hi[dt]);
                        if constexpr (SPLIT_Q) sc[n] = xmx::dpas<8, 8, float>(sc[n], kb, q_lo[dt]);
                    }
                }
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    es::simd<float, 32> x;
                    x.template select<16, 1>(0) = sc[0].template select<16, 1>(r * 16);
                    x.template select<16, 1>(16) = sc[1].template select<16, 1>(r * 16);
                    es::slm_block_store<float, 32>(cell(h0 + r, ds), x);
                }
            }
            es::barrier();   // scores are stored, K is read
            {
                es::simd<float, 32> sum = 0.0f;
                #pragma unroll
                for (int d = 0; d < DS; ++d) sum += es::slm_block_load<float, 32>(cell(tid, d));
                sum *= scale;
                es::simd<hf, NT * PW> p = hf(0.0f);   // [tile][hi, lo][16], or [tile][16]
                es::simd<float, NT> alpha = 1.0f;
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    if (!any[n]) continue;
                    const es::simd<int32_t, 16> vm = valid[n];
                    es::simd<float, 16> sn = sum.template select<16, 1>(n * 16);
                    sn.merge(-std::numeric_limits<float>::infinity(), vm == 0);
                    const float bm = es::hmax<float>(sn), nm = (bm > m_run) ? bm : m_run;
                    const float al = (l_run > 0.0f) ? ((m_run == nm) ? 1.0f : sycl::exp(m_run - nm)) : 0.0f;
                    es::simd<float, 16> diff = sn - nm;
                    diff.merge(-88.0f, vm == 0);
                    es::simd<float, 16> pf = es::exp(diff);
                    pf.merge(0.0f, vm == 0);
                    l_run = l_run * al + es::reduce<float>(pf, std::plus<>{});
                    m_run = nm;
                    alpha[n] = al;
                    const es::simd<hf, 16> ph(pf);
                    p.template select<16, 1>(n * PW) = ph;
                    if constexpr (SPLIT_P)
                        p.template select<16, 1>(n * PW + 16) = es::simd<hf, 16>(pf - es::simd<float, 16>(ph));
                }
                es::slm_block_store<hf, NT * PW>(cell(tid, 0), p);
                es::slm_block_store<float, NT>(cell(tid, 1), alpha, a4);
            }
            es::barrier();   // P, alpha and V are stored
            {
                es::simd<hf, 128> p_hi[NT], p_lo[SPLIT_P ? NT : 1];
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    es::simd<hf, NT * PW> p = es::slm_block_load<hf, NT * PW>(cell(h0 + r, 0));
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        p_hi[n].template select<16, 1>(r * 16) = p.template select<16, 1>(n * PW);
                        if constexpr (SPLIT_P)
                            p_lo[n].template select<16, 1>(r * 16) = p.template select<16, 1>(n * PW + 16);
                    }
                }
                const es::simd<uint32_t, 8> at8 = es::simd<uint32_t, 8>(0u, 1u) * HEAD + cell(h0, 1);
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    if (!any[n]) continue;
                    const es::simd<float, 8> al = es::slm_gather<float, 8>(es::simd<uint32_t, 8>(at8 + uint32_t(n) * 4u));
                    if ((al != 1.0f).any()) {
                        #pragma unroll
                        for (int dt = 0; dt < 4; ++dt)
                            #pragma unroll
                            for (int r = 0; r < 8; ++r) acc[dt].template select<16, 1>(r * 16) *= float(al[r]);
                    }
                    #pragma unroll
                    for (int dt = 0; dt < 4; ++dt) {
                        const es::simd<hf, 256> vb =
                            es::slm_block_load<hf, 256>(V_OFF + uint32_t(n) * TILE + uint32_t(ds * 4 + dt) * 512u);
                        acc[dt] = xmx::dpas<8, 8, float>(acc[dt], vb, p_hi[n]);
                        if constexpr (SPLIT_P) acc[dt] = xmx::dpas<8, 8, float>(acc[dt], vb, p_lo[n]);
                    }
                }
            }
            t = fetch(s, t + NT, tiles, n_raw, len, visible, raw, ids_m, tid);
            if (t < tiles) dd::store_chunk_to_slm<true>(s.rows, lt, load_off);
        }

        // 1 / l of head tid, and inverse-RoPE pair tid in the operation order of the H32 epilogue.
        es::slm_scalar_store<float>(cell(tid, 2), (l_run > 0.0f) ? (1.0f / l_run) : 0.0f);
        if (tid < 32) {
            float theta = float(pos);
            #pragma unroll 1
            for (int j = 0; j < tid; ++j) theta *= rope.theta_step;
            float a = theta;
            if (rope.yarn) {
                const float y = (float(tid) - rope.low) / (rope.high - rope.low);
                const float ramp = 1.0f - (y < 0.0f ? 0.0f : (y > 1.0f ? 1.0f : y));
                a = (theta * (1.0f / 16.0f)) * (1.0f - ramp) + theta * ramp;
            }
            es::simd<float, 2> cs;
            cs[0] = sycl::cos(a) * rope.magnitude;
            cs[1] = -sycl::sin(a) * rope.magnitude;
            es::slm_block_store<float, 2>(cell(tid, 3), cs, a4);
        }
        es::barrier();

        const es::simd<uint32_t, 32> pair(0u, 1u);
        const es::simd<uint32_t, 8> head(0u, 1u);
        const es::simd<float, 8> inv = es::slm_gather<float, 8>(es::simd<uint32_t, 8>(head * HEAD + cell(h0, 2)));
        es::simd<float, 32> c, sn;
        if (ds == DS - 1) {
            c = es::slm_gather<float, 32>(es::simd<uint32_t, 32>(pair * HEAD + cell(0, 3)));
            sn = es::slm_gather<float, 32>(es::simd<uint32_t, 32>(pair * HEAD + (cell(0, 3) + 4u)));
        }
        es::simd<float, 16> sums;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            es::simd<float, 64> v;
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt)
                v.template select<16, 1>(dt * 16) = acc[dt].template select<16, 1>(r * 16) * float(inv[r]);
            if (ds == DS - 1) {
                const es::simd<float, 32> x = v.template select<32, 2>(0), y = v.template select<32, 2>(1);
                v.template select<32, 2>(0) = x * c - y * sn;
                v.template select<32, 2>(1) = x * sn + y * c;
            }
            hf* const dst = out_hf + (size_t(m) * at::kHeads + h0 + r) * at::kHeadDim + ds * 64;
            if constexpr (SX) sums.template select<2, 1>(2 * r) = dd::pack_hf_sum64(dst, v);
            else {   // the rounding of pack_hf_sum64
                const es::simd<float, 64> x = es::min<float>(es::max<float>(v, -65504.0f), 65504.0f);
                es::block_store<hf, 64>(dst, es::simd<hf, 64>(x), es::properties{es::alignment<64>});
            }
        }
        if constexpr (SX) {
            const es::simd<uint32_t, 16> i(0u, 1u);
            es::scatter<float, 16>(out_sx + (size_t(m) * at::kHeads + h0) * 16 + ds * 2,
                                   es::simd<uint32_t, 16>((i >> 1) * 64u + (i & 1u) * 4u), sums);
        }
    }
};

// Wave-48A: RaggedH64Kernel<false, false, Q_HF, SX, FP4> with equal bits and far fewer instructions per step.
//  - K: one gather of 16 rows x 8 dwords already has the K layout, so K needs no transpose.
//  - V: the tile is kept as V^T [dim][16 keys] and is the second DPAS operand; P is the first, in pairs of keys, which one SLM
//    gather over the heads returns. V^T is 16 moves away from the K tile, so its rows need no registers across P * V.
//  - A thread takes 16 heads x 64 dims x one tile of Q * K^T and 16 heads x 32 dims of P * V, which halves the K and V loads
//    from SLM. Every score is still the sum of 8 slices of 64 dims in the same order, every output the same chain over the keys.
//  - The rows of the next step are gathered between signal and wait of the score barrier, and their K is stored before the P barrier.
//  - FP16 queries come from four 2D loads without moves.
// SLM keeps the 128 KiB and the offsets of RaggedH64Kernel. The part of head h is scores[2 tiles][8 slices][16 keys]; thread h, the
// only reader of its scores, then writes P [2][16] at 0, alpha [2] at 64, 1 / l at 72 and an inverse-RoPE pair at 76.
template <bool Q_HF = false, bool SX = true, bool FP4 = false>
struct RaggedH64V3Kernel {
    using V1 = RaggedH64Kernel<false, false, Q_HF, SX, FP4>;
    using QT = typename V1::QT;
    static constexpr int TH = V1::TH, NT = V1::NT, BK = V1::BK, LT = V1::LT;
    static constexpr uint32_t TILE = V1::TILE, V_OFF = V1::V_OFF, HEAD = V1::HEAD, SLM = V1::SLM;
    static constexpr uint32_t ALPHA = 64, INV_L = 72, ROPE = 76;
    static constexpr int kMaxCompRows = 1 << 21;   // byte offsets of compressed rows are 32-bit
    static_assert(SLM == 131072u && uint64_t(kMaxCompRows) * at::kCompRowHalfs * 2 < (uint64_t(1) << 32));
    V1 a;

    struct Step {   // one pair of tiles; k is this thread's chunk of its tile, [8 dim pairs][16 keys][2 dims]
        at::es::simd<int32_t, 16> valid[NT];
        bool any[NT];
        at::es::simd<uint32_t, 128> k;
    };

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    static constexpr uint32_t head_at(int h) { return V1::S_OFF + uint32_t(h) * HEAD; }

    // es::barrier() in two halves. Everything before signal() is visible to the group after wait().
    static ESIMD_INLINE void signal() SYCL_ESIMD_FUNCTION {
        namespace es = at::es;
        namespace esx = sycl::ext::intel::experimental::esimd;
        es::fence<es::memory_kind::local, es::fence_flush_op::none, es::fence_scope::group>();
        esx::split_barrier<esx::split_barrier_action::signal>();
    }
    static ESIMD_INLINE void wait() SYCL_ESIMD_FUNCTION {
        namespace esx = sycl::ext::intel::experimental::esimd;
        esx::split_barrier<esx::split_barrier_action::wait>();
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        at::es::slm_init<SLM>();
        const int block = int(it.get_group(0)), tid = int(it.get_local_id(1)), m1 = block_begin(a.M, a.blocks, block + 1);
        #pragma unroll 1
        for (int m = block_begin(a.M, a.blocks, block); m < m1; ++m) run_query(m, tid);
    }

    // Query dims ds * 64 .. + 63 of heads h0 .. h0 + 15 as FP16: q[8 heads][16 dims].
    static ESIMD_INLINE void load_q(const QT* q_m, int h0, int ds, at::es::simd<sycl::half, 128> (&q)[2][4]) SYCL_ESIMD_FUNCTION {
        namespace es = at::es;
        using hf = sycl::half;
        constexpr unsigned pitch = at::kHeadDim * sizeof(QT) - 1;
        const QT* const p = q_m + size_t(h0) * at::kHeadDim;
        if constexpr (Q_HF) {
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {   // four loads: blocks of 16 registers for a whole query fragment the file and spill
                es::simd<uint32_t, 128> x = es::load_2d<uint32_t, 8, 16>(reinterpret_cast<const uint32_t*>(p), pitch, 15u, pitch,
                                                                         ds * 32 + dt * 8, 0);
                #pragma unroll
                for (int g = 0; g < 2; ++g) q[g][dt] = x.template bit_cast_view<hf>().template select<128, 1>(g * 128);
            }
        } else {
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                es::simd<float, 256> x = es::load_2d<float, 16, 16>(p, pitch, 15u, pitch, ds * 64 + dt * 16, 0);
                #pragma unroll
                for (int g = 0; g < 2; ++g) q[g][dt] = es::simd<hf, 128>(es::simd<float, 128>(x.template select<128, 1>(g * 128)));
            }
        }
    }

    // RaggedH64Kernel::fetch, but the rows arrive in the K layout. Zeros for a key that is not visible, which is not read.
    ESIMD_INLINE int fetch(Step& s, int t, int tiles, int n_raw, int len, int visible, const sycl::half* raw,
                           const int32_t* ids_m, int tid) const SYCL_ESIMD_FUNCTION {
        namespace es = at::es;
        constexpr auto a4 = es::properties{es::alignment<4>};
        const es::simd<int32_t, 16> lane(0, 1);
        const int mine = tid / LT, dim = (tid % LT) * 16;
        es::simd<int32_t, 16> ids[NT];
        #pragma unroll 1
        for (; t < tiles; t += NT) {
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int u = t + n, tb = (u - n_raw) * BK;
                if (u < n_raw) {
                    s.valid[n] = es::simd<int32_t, 16>(lane < (len - u * BK));
                    s.any[n] = true;
                } else {
                    ids[n] = -1;
                    if (tb + 16 <= a.selected) ids[n] = es::block_load<int32_t, 16>(ids_m + tb, a4);
                    else {
                        #pragma unroll 1
                        for (int k = 0; k < a.selected - tb; ++k) ids[n][k] = ids_m[tb + k];
                    }
                    const es::simd_mask<16> ok = (ids[n] >= 0) & (ids[n] < visible);
                    s.valid[n] = es::simd<int32_t, 16>(ok);
                    s.any[n] = ok.any();
                }
            }
            if (s.any[0] | s.any[1]) break;
        }
        if (t >= tiles) {
            s.k = 0u;   // otherwise the old chunk stays live over the whole step, which spills
            return tiles;
        }
        const int u = t + mine;
        const es::simd<int32_t, 16> vm = mine ? s.valid[1] : s.valid[0];
        if (!(mine ? s.any[1] : s.any[0])) {
            s.k = 0u;
            return t;
        }
        const sycl::half* base;
        es::simd<uint32_t, 16> offs;
        if (u >= n_raw) {
            const es::simd<int32_t, 16> id = mine ? ids[1] : ids[0];
            if constexpr (FP4) {
                es::simd<uint32_t, 8> rows[16];
                V1::load_fp4(a.comp, id, vm, tid % LT, rows);
                s.k = at::dpas_detail::transpose_vnni_k(rows);
                return t;
            } else base = a.comp + dim;
            offs = es::simd<uint32_t, 16>(id) * uint32_t(at::kCompRowHalfs * 2);
        } else {
            base = raw + size_t(u * BK) * at::kHeadDim + dim;
            offs = es::simd<uint32_t, 16>(lane) * uint32_t(at::kHeadDim * 2);
        }
        s.k = es::gather<uint32_t, 128, 8>(reinterpret_cast<const uint32_t*>(base), offs, vm != 0, es::simd<uint32_t, 128>(0u));
        return t;
    }

    // The V^T chunk [16 dims][16 keys] from the K chunk of the same rows.
    static ESIMD_INLINE void store_v(uint32_t k_at) SYCL_ESIMD_FUNCTION {
        namespace es = at::es;
        es::simd<sycl::half, 256> v, k = es::slm_block_load<sycl::half, 256>(k_at);
        #pragma unroll
        for (int d = 0; d < 16; ++d)
            v.template select<16, 1>(d * 16) = k.template select<16, 2>((d >> 1) * 32 + (d & 1));
        es::slm_block_store<sycl::half, 256>(V_OFF + k_at, v);
    }

    // Sum over 32 dims per head in the order of pack_hf_sum64: x[i] + x[i + 16], then adjacent pairs. Depth first, for few registers.
    template <int D, int N>
    static ESIMD_INLINE at::es::simd<float, 16> block_sum(at::es::simd<float, 128> (&x)[4]) SYCL_ESIMD_FUNCTION {
        if constexpr (N == 1) return x[D >> 3].template select<16, 1>((D & 7) * 16) + x[2 + (D >> 3)].template select<16, 1>((D & 7) * 16);
        else {
            const at::es::simd<float, 16> lo = block_sum<D, N / 2>(x);
            return lo + block_sum<D + N / 2, N / 2>(x);
        }
    }

    ESIMD_INLINE void run_query(int m, int tid) const SYCL_ESIMD_FUNCTION {
        namespace es = at::es;
        namespace esx = sycl::ext::intel::experimental::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        using hf = sycl::half;
        constexpr auto a4 = es::properties{es::alignment<4>};
        // Heads h0 .. h0 + 15; scores: slice ds of tile kt; P * V: dims dv * 32 .. + 31.
        const int h0 = tid & ~15, ds = tid & 7, kt = (tid >> 3) & 1, dv = tid & 15;
        const uint32_t my_k = uint32_t(tid) * 512u;   // tile tid / LT, chunk tid % LT
        static_assert(TILE == LT * 512u);
        const int pos = a.pos0 + m, visible = a.ratio ? (pos + 1) / a.ratio : 0;
        const int len = (pos + 1 < at::kSwa) ? (pos + 1) : at::kSwa;
        const hf* raw = a.win + size_t(a.prev + m + 1 - len) * at::kHeadDim;
        const int32_t* ids_m = a.selected ? a.topk + size_t(m) * a.selected : nullptr;

        es::simd<hf, 128> qh[2][4];
        load_q(a.q_rot + size_t(m) * at::kHeads * at::kHeadDim, h0, ds, qh);
        es::simd<float, 128> acc[4];   // [8 dims][16 heads]
        #pragma unroll
        for (int i = 0; i < 4; ++i) acc[i] = 0.0f;
        const auto row = [&](int d) SYCL_ESIMD_FUNCTION { return acc[d >> 3].template select<16, 1>((d & 7) * 16); };
        const float sink = a.sinks[tid];
        float m_run = sink;
        float l_run = ((std::bit_cast<uint32_t>(sink) & 0x7f800000u) != 0x7f800000u) ? 1.0f : 0.0f;

        const int n_raw = (len + BK - 1) / BK, tiles = n_raw + (a.selected + BK - 1) / BK;
        const es::simd<uint32_t, 16> lane(0u, 1u);
        const es::simd<uint32_t, 16> heads = lane * HEAD + head_at(h0);
        Step s;
        int t = fetch(s, 0, tiles, n_raw, len, visible, raw, ids_m, tid);
        if (t < tiles) {
            es::slm_block_store<uint32_t, 128>(my_k, s.k);
            es::barrier();
        }
        #pragma unroll 1
        while (t < tiles) {   // K of this step is stored; P and V of the previous step are read
            store_v(my_k);
            const es::simd<int32_t, 16> valid[NT] = {s.valid[0], s.valid[1]};
            const bool any[NT] = {s.any[0], s.any[1]};
            {
                es::simd<float, 128> sc[2];
                sc[0] = 0.0f;
                sc[1] = 0.0f;
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    const es::simd<hf, 256> kb = es::slm_block_load<hf, 256>(uint32_t(kt) * TILE + uint32_t(ds * 4 + dt) * 512u);
                    sc[0] = xmx::dpas<8, 8, float>(sc[0], kb, qh[0][dt]);
                    sc[1] = xmx::dpas<8, 8, float>(sc[1], kb, qh[1][dt]);
                }
                #pragma unroll
                for (int r = 0; r < 16; ++r)
                    es::slm_block_store<float, 16>(head_at(h0 + r) + uint32_t(kt * 512 + ds * 64),
                                                   es::simd<float, 16>(sc[r >> 3].template select<16, 1>((r & 7) * 16)));
            }
            signal();   // scores and V are stored, K is read
            const int next = fetch(s, t + NT, tiles, n_raw, len, visible, raw, ids_m, tid);
            wait();
            if (next < tiles) es::slm_block_store<uint32_t, 128>(my_k, s.k);
            {
                es::simd<hf, NT * 16> p = hf(0.0f);
                es::simd<float, NT> alpha = 1.0f;
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    if (!any[n]) continue;
                    es::simd<float, 128> x = es::slm_block_load<float, 128>(head_at(tid) + uint32_t(n) * 512u);
                    es::simd<float, 16> sn = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < 8; ++d) sn += x.template select<16, 1>(d * 16);
                    sn *= a.scale;
                    const es::simd<int32_t, 16> vm = valid[n];
                    sn.merge(-std::numeric_limits<float>::infinity(), vm == 0);
                    const float bm = es::hmax<float>(sn), nm = (bm > m_run) ? bm : m_run;
                    const float al = (l_run > 0.0f) ? ((m_run == nm) ? 1.0f : sycl::exp(m_run - nm)) : 0.0f;
                    es::simd<float, 16> diff = sn - nm;
                    diff.merge(-88.0f, vm == 0);
                    es::simd<float, 16> pf = es::exp(diff);
                    pf.merge(0.0f, vm == 0);
                    l_run = l_run * al + es::reduce<float>(pf, std::plus<>{});
                    m_run = nm;
                    alpha[n] = al;
                    p.template select<16, 1>(n * 16) = es::simd<hf, 16>(pf);
                }
                es::slm_block_store<hf, NT * 16>(head_at(tid), p);
                es::slm_block_store<float, NT>(head_at(tid) + ALPHA, alpha, a4);
            }
            es::barrier();   // P, alpha and K of the next step are stored, scores are read
            {
                es::simd<float, NT * 16> alpha = es::slm_gather<float, NT * 16, NT>(es::simd<uint32_t, 16>(heads + ALPHA));
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const es::simd<float, 16> al = alpha.template select<16, 1>(n * 16);
                    if (any[n] && (al != 1.0f).any()) {
                        #pragma unroll
                        for (int d = 0; d < 32; ++d) row(d) *= al;
                    }
                    es::simd<hf, 256> p;   // [8 key pairs][16 heads][2 keys]
                    p.template bit_cast_view<uint32_t>() =
                        es::slm_gather<uint32_t, 128, 8>(es::simd<uint32_t, 16>(heads + uint32_t(n) * 32u));
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        es::simd<hf, 256> v = es::slm_block_load<hf, 256>(V_OFF + uint32_t(n) * TILE + uint32_t(dv * 2 + i) * 512u);
                        if (n == NT - 1 && i == 1) signal();   // P and V are read
                        if (!any[n]) continue;
                        acc[i * 2] = xmx::dpas<8, 8, float>(acc[i * 2], p, es::simd<hf, 128>(v.template select<128, 1>(0)));
                        acc[i * 2 + 1] = xmx::dpas<8, 8, float>(acc[i * 2 + 1], p, es::simd<hf, 128>(v.template select<128, 1>(128)));
                    }
                }
            }
            wait();
            t = next;
        }

        // 1 / l of head tid, and inverse-RoPE pair tid in the operation order of the H32 epilogue.
        es::slm_block_store<float, 1>(head_at(tid) + INV_L, es::simd<float, 1>((l_run > 0.0f) ? (1.0f / l_run) : 0.0f), a4);
        if (tid < 32) {
            float theta = float(pos);
            #pragma unroll 1
            for (int j = 0; j < tid; ++j) theta *= a.rope.theta_step;
            float ang = theta;
            if (a.rope.yarn) {
                const float y = (float(tid) - a.rope.low) / (a.rope.high - a.rope.low);
                const float ramp = 1.0f - (y < 0.0f ? 0.0f : (y > 1.0f ? 1.0f : y));
                ang = (theta * (1.0f / 16.0f)) * (1.0f - ramp) + theta * ramp;
            }
            es::simd<float, 2> cs;
            cs[0] = sycl::cos(ang) * a.rope.magnitude;
            cs[1] = -sycl::sin(ang) * a.rope.magnitude;
            es::slm_block_store<float, 2>(head_at(tid) + ROPE, cs, a4);
        }
        es::barrier();

        const es::simd<float, 16> inv = es::slm_gather<float, 16>(es::simd<uint32_t, 16>(heads + INV_L));
        #pragma unroll
        for (int d = 0; d < 32; ++d) row(d) *= inv;
        if (dv >= 14) {   // dims 448 .. 511
            es::simd<float, 32> cs = es::slm_gather<float, 32, 2>(es::simd<uint32_t, 16>(lane * HEAD + (head_at((dv & 1) * 16) + ROPE)));
            #pragma unroll
            for (int j = 0; j < 16; ++j) {   // RaggedH64Kernel compiles x * sn + y * c to this fma; here the other product would be fused
                const es::simd<float, 16> x = row(2 * j), y = row(2 * j + 1), c = float(cs[j]), sn = float(cs[16 + j]);
                row(2 * j) = x * c - y * sn;
                row(2 * j + 1) = esx::fma<float, 16>(sn, x, es::simd<float, 16>(y * c));
            }
        }
        if constexpr (SX) {
            es::scatter<float, 16>(a.out_sx + (size_t(m) * at::kHeads + h0) * 16 + dv, es::simd<uint32_t, 16>(lane * 64u),
                                   block_sum<0, 16>(acc));
        }
        es::simd<uint32_t, 128> w[2];   // [8 dim pairs][16 heads]
        #pragma unroll
        for (int d = 0; d < 32; ++d) {
            const es::simd<float, 16> x = es::min<float>(es::max<float>(es::simd<float, 16>(row(d)), -65504.0f), 65504.0f);
            w[d >> 4].template bit_cast_view<hf>().template select<16, 2>(((d & 15) >> 1) * 32 + (d & 1)) = es::simd<hf, 16>(x);
        }
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            es::simd<uint32_t, 16> line;
            line.template select<8, 1>(0) = w[0].template select<8, 16>(r);
            line.template select<8, 1>(8) = w[1].template select<8, 16>(r);
            es::block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(a.out_hf + (size_t(m) * at::kHeads + h0 + r) * at::kHeadDim + dv * 32),
                                          line, es::properties{es::alignment<64>});
        }
    }
};

// One query of a 32-head work-group with INT8 wo_a rows as output. attend() is Dsv41MlaQTilePrefillKernel::run_query
// <GATHER = false> up to the normalization; only the source addresses are arguments.
struct WoaInt8Query {
    using Base = at::dpas_detail::GroupedMlaDpasKernel<4, false, true, true, true>;
    static constexpr int RC = 8, BK = 16, D_SLICES = 8, RD = Base::ROW_DWORDS;
    static constexpr uint32_t ROPE_OFF = Base::SLM_TOTAL_BYTES, SLM = ROPE_OFF + 256u;   // [32] cos, then [32] -sin
    static constexpr uint32_t MAX_OFF = Base::SLM_SCORE_OFF;   // 32 x |max|; the scores are dead after the last tile
    static_assert(SLM <= 55488u && Base::WG_THREADS == 32 && RD == 8 && at::kHeads == 64 && at::kHeadDim == 512);
    const float* sinks;
    float scale;
    at::detail::Rope rope;
    int ratio, M, mp;    // mp = pad32(M)
    int8_t* y;           // [M, 8 groups, 4096], odd K blocks negated
    float* ys;           // [8, mp]
    // Wave-34: this launch owns rows [m0, m0 + M) of an output of total_M rows; y, ys and mp are those of all rows.
    int m0 = 0, total_M = 0;   // total_M = 0: M

    // The scale of launch row m, group g. The last row of the output clears the padding: the last 32-row tile of a ragged M
    // loads all 32 scales.
    ESIMD_INLINE void store_scale(int m, int g, float v) const SYCL_ESIMD_FUNCTION {
        const int i = m0 + m, n = total_M ? total_M : M;
        float* row = ys + size_t(g) * mp;
        row[i] = v;
        if (i == n - 1) {
            #pragma unroll 1
            for (int j = n; j < mp; ++j) row[j] = 0.0f;
        }
    }
    ESIMD_INLINE int8_t* codes(int m, int ds, int h0) const SYCL_ESIMD_FUNCTION {
        return y + (size_t(m0 + m) * at::kHeads + h0) * at::kHeadDim + ds * 64;
    }

    // Thread tid owns pair tid, in the operation order of the H32 epilogue.
    ESIMD_INLINE void rope_entry(int tid, int pos) const SYCL_ESIMD_FUNCTION {
        float theta = float(pos);
        for (int j = 0; j < tid; ++j) theta *= rope.theta_step;
        float a = theta;
        if (rope.yarn) {
            const float t = (float(tid) - rope.low) / (rope.high - rope.low);
            const float ramp = 1.0f - (t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t));
            a = (theta * (1.0f / 16.0f)) * (1.0f - ramp) + theta * ramp;
        }
        const uint32_t off = ROPE_OFF + uint32_t(tid * 4);
        at::es::slm_scalar_store<float>(off, sycl::cos(a) * rope.magnitude);
        at::es::slm_scalar_store<float>(off + 128u, -sycl::sin(a) * rope.magnitude);
    }

    // qp: [64, 512] FP32 query; raw: its len = min(pos + 1, kSwa) window rows; m: output row.
    ESIMD_INLINE void run(const float* qp, const sycl::half* raw, const sycl::half* comp, const int32_t* topk, int sel,
                          int pos, int m, int tid, int h_wg) const SYCL_ESIMD_FUNCTION {
        namespace es = at::es;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        namespace dd = at::dpas_detail;
        using hf = sycl::half;
        constexpr auto a4 = es::properties{es::alignment<4>};
        constexpr auto a64 = es::properties{es::alignment<64>};
        const int qg = tid >> 3, ds = tid & 7, h0 = h_wg * 32 + qg * RC;
        const int visible = ratio ? (pos + 1) / ratio : 0;
        const int len = (pos + 1 < at::kSwa) ? (pos + 1) : at::kSwa;

        es::simd<hf, RC * 16> q_hi[4], q_lo[4];
        es::simd<float, RC * 16> acc[4];
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            acc[dt] = 0.0f;
            #pragma unroll
            for (int r = 0; r < RC; ++r) {
                const es::simd<float, 16> qf =
                    es::block_load<float, 16>(qp + size_t(h0 + r) * at::kHeadDim + ds * 64 + dt * 16, a4);
                const es::simd<hf, 16> qh(qf);
                q_hi[dt].template select<16, 1>(r * 16) = qh;
                q_lo[dt].template select<16, 1>(r * 16) = es::simd<hf, 16>(qf - es::simd<float, 16>(qh));
            }
        }
        const float sink = sinks[h0 + ds];
        float m_run = sink;
        float l_run = ((std::bit_cast<uint32_t>(sink) & 0x7f800000u) != 0x7f800000u) ? 1.0f : 0.0f;

        const int n_raw = (len + BK - 1) / BK, tiles = n_raw + (sel + BK - 1) / BK;
        const es::simd<int32_t, 16> lane(0, 1);
        #pragma unroll 1
        for (int t = 0; t < tiles; ++t) {
            const bool is_raw = t < n_raw;
            const int tb = (is_raw ? t : t - n_raw) * BK;
            es::simd<int32_t, 16> vmask;
            es::simd<uint32_t, 16> byte_off;
            const hf* base;
            if (is_raw) {
                vmask = es::simd<int32_t, 16>(lane < (len - tb));
                base = raw + size_t(tb) * at::kHeadDim;
                byte_off = es::simd<uint32_t, 16>(lane) * uint32_t(at::kHeadDim * 2);
            } else {
                es::simd<int32_t, 16> ids(-1);
                if (tb + 16 <= sel) ids = es::block_load<int32_t, 16>(topk + tb, a4);
                else for (int k = 0; k < sel - tb; ++k) ids[k] = topk[tb + k];
                const es::simd_mask<16> ok = (ids >= 0) & (ids < visible);
                if (!ok.any()) continue;   // uniform across the work-group
                vmask = es::simd<int32_t, 16>(ok);
                base = comp;
                es::simd<int32_t, 16> safe = ids;
                safe.merge(0, !ok);
                byte_off = es::simd<uint32_t, 16>(safe) * uint32_t(at::kCompRowHalfs * 2);
            }
            if (tid == 0) es::slm_block_store<int32_t, 16>(Base::SLM_MASK_OFF, vmask);
            es::simd<uint32_t, RD> rows[16];
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                const auto* row = reinterpret_cast<const uint32_t*>(reinterpret_cast<const char*>(base) + uint32_t(byte_off[k]));
                rows[k] = vmask[k] ? es::block_load<uint32_t, RD>(row + tid * RD, a4) : es::simd<uint32_t, RD>(0u);
            }
            dd::store_chunk_to_slm<true>(rows, tid, Base::SLM_K_OFF);
            es::barrier();
            dd::store_chunk_to_slm<false>(rows, tid, Base::SLM_V_OFF);
            {
                es::simd<float, RC * 16> sc = 0.0f;
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    const es::simd<hf, 256> kb = es::slm_block_load<hf, 256>(Base::SLM_K_OFF + uint32_t((ds * 4 + dt) * 512));
                    sc = xmx::dpas<8, RC, float>(sc, kb, q_hi[dt]);
                    sc = xmx::dpas<8, RC, float>(sc, kb, q_lo[dt]);
                }
                #pragma unroll
                for (int r = 0; r < RC; ++r)
                    es::slm_block_store<float, 16>(Base::SLM_SCORE_OFF + uint32_t(((qg * RC + r) * D_SLICES + ds) * 64),
                                                   sc.template select<16, 1>(r * 16));
            }
            es::barrier();
            {
                es::simd<float, 16> s = 0.0f;
                const uint32_t so = Base::SLM_SCORE_OFF + uint32_t(tid * D_SLICES * 64);
                #pragma unroll
                for (int d = 0; d < D_SLICES; ++d) s += es::slm_block_load<float, 16>(so + uint32_t(d * 64));
                s *= scale;
                const es::simd<int32_t, 16> vm = es::slm_block_load<int32_t, 16>(Base::SLM_MASK_OFF);
                es::simd<hf, 16> p_hi(hf(0.0f)), p_lo(hf(0.0f));
                float alpha = 1.0f;
                if ((vm != 0).any()) {
                    s.merge(-std::numeric_limits<float>::infinity(), vm == 0);
                    const float bm = es::hmax<float>(s), nm = (bm > m_run) ? bm : m_run;
                    alpha = (l_run > 0.0f) ? ((m_run == nm) ? 1.0f : sycl::exp(m_run - nm)) : 0.0f;
                    es::simd<float, 16> diff = s - nm;
                    diff.merge(-88.0f, vm == 0);
                    es::simd<float, 16> p = es::exp(diff);
                    p.merge(0.0f, vm == 0);
                    l_run = l_run * alpha + es::reduce<float>(p, std::plus<>{});
                    m_run = nm;
                    p_hi = es::simd<hf, 16>(p);
                    p_lo = es::simd<hf, 16>(p - es::simd<float, 16>(p_hi));
                }
                es::slm_block_store<hf, 16>(Base::SLM_PHI_OFF + uint32_t(tid * 32), p_hi);
                es::slm_block_store<hf, 16>(Base::SLM_PLO_OFF + uint32_t(tid * 32), p_lo);
                es::slm_scalar_store<float>(Base::SLM_ALPHA_OFF + uint32_t(tid * 4), alpha);
            }
            es::barrier();
            {
                const es::simd<float, 8> al = es::slm_block_load<float, 8>(Base::SLM_ALPHA_OFF + uint32_t(qg * 32));
                const es::simd<hf, RC * 16> p_hi = es::slm_block_load<hf, RC * 16>(Base::SLM_PHI_OFF + uint32_t(qg * 256));
                const es::simd<hf, RC * 16> p_lo = es::slm_block_load<hf, RC * 16>(Base::SLM_PLO_OFF + uint32_t(qg * 256));
                #pragma unroll
                for (int r = 0; r < RC; ++r) {
                    const float a = al[r];
                    if (a != 1.0f) {
                        #pragma unroll
                        for (int dt = 0; dt < 4; ++dt) acc[dt].template select<16, 1>(r * 16) *= a;
                    }
                }
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    const es::simd<hf, 256> vb = es::slm_block_load<hf, 256>(Base::SLM_V_OFF + uint32_t((ds * 4 + dt) * 512));
                    acc[dt] = xmx::dpas<8, RC, float>(acc[dt], vb, p_hi);
                    acc[dt] = xmx::dpas<8, RC, float>(acc[dt], vb, p_lo);
                }
            }
        }
        es::barrier();
        es::slm_scalar_store<float>(Base::SLM_ALPHA_OFF + uint32_t(tid * 4), (l_run > 0.0f) ? (1.0f / l_run) : 0.0f);
        es::barrier();

        // Normalize, inverse RoPE of dims 448..511, largest |x| as bits (NaN > Inf > every number).
        const es::simd<float, 8> inv_l = es::slm_block_load<float, 8>(Base::SLM_ALPHA_OFF + uint32_t(qg * 32));
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt)
            #pragma unroll
            for (int r = 0; r < RC; ++r) acc[dt].template select<16, 1>(r * 16) *= float(inv_l[r]);
        if (ds == 7) {
            const es::simd<float, 32> c = es::slm_block_load<float, 32>(ROPE_OFF);
            const es::simd<float, 32> s = es::slm_block_load<float, 32>(ROPE_OFF + 128u);
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                const es::simd<float, 64> c8 = c.template replicate_vs_w_hs<8, 0, 8, 1>(dt * 8);
                const es::simd<float, 64> s8 = s.template replicate_vs_w_hs<8, 0, 8, 1>(dt * 8);
                const es::simd<float, 64> a = acc[dt].template select<64, 2>(0), b = acc[dt].template select<64, 2>(1);
                acc[dt].template select<64, 2>(0) = a * c8 - b * s8;
                acc[dt].template select<64, 2>(1) = a * s8 + b * c8;
            }
        }
        es::simd<uint32_t, 128> u = 0u;
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const es::simd<uint32_t, 128> b = acc[dt].template bit_cast_view<uint32_t>();
            u = es::max<uint32_t>(u, es::simd<uint32_t, 128>(b & 0x7fffffffu));
        }
        es::slm_block_store<uint32_t, 1>(MAX_OFF + uint32_t(tid) * 4u, es::simd<uint32_t, 1>(es::hmax<uint32_t>(u)), a4);
        es::barrier();
        const uint32_t top = es::hmax<uint32_t>(es::slm_block_load<uint32_t, 8>(MAX_OFF + uint32_t(qg) * 32u, a4));

        // The rounding rules of dsv41_q8p_int8::QuantKernel.
        const bool nan = top > 0x7f800000u;
        const float mag = sycl::bit_cast<float>(std::min(top, dsv41_q8p_int8::kHalfMaxBits));
        const bool zero = nan || mag < 1e-30f;
        const float inv = zero ? 0.0f : 127.0f / mag;
        if (ds == 0) store_scale(m, h0 / RC, nan ? sycl::bit_cast<float>(0x7fc00000u) : zero ? 0.0f : mag * (1.0f / 127.0f));
        int8_t* out = codes(m, ds, h0);
        #pragma unroll
        for (int r = 0; r < RC; ++r) {
            es::simd<int8_t, 64> b = int8_t(0);
            if (!zero) {
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    const es::simd<float, 16> f =
                        es::rnde<float>(es::simd<float, 16>(acc[dt].template select<16, 1>(r * 16) * (dt < 2 ? inv : -inv)));
                    b.template select<16, 1>(dt * 16) = es::simd<int8_t, 16>(es::simd<float, 16>(es::min(es::max(f, -127.0f), 127.0f)));
                }
            }
            es::block_store<int8_t, 64>(out + r * at::kHeadDim, b, a64);
        }
    }
};

// Whole call like attend_and_update_window_qtile: stage the window, attend, update the ring. Any M >= 17; false below.
// blocks is for benchmarks: 0 picks blocks_for(M), otherwise every block must get 1 .. 16 rows. single_q needs single_p.
// q_hf (Wave-29M): FP16 queries [M, 32768] in place of q_rot, which is null then; the call runs RaggedH64Kernel<false, false, true>
// or throws. out_sx may be null, also with q_rot, when the wo_a behind it reads no block sums; the same rule holds.
inline bool q_hf_ragged_ok(const sycl::queue& q, const sycl::half* q_hf, int M, bool h64, bool single_p, bool single_q) {
    return dsv41_q8p_int8::al64(q_hf) && M >= 256 && h64 && single_p && single_q && use_h64(M, 0) && q.is_in_order() &&
           q.get_device().get_info<sycl::info::device::local_mem_size>() >= RaggedH64Kernel<true>::SLM;
}
inline bool try_attend_and_update_window(
    sycl::queue& q, at::RawWindowCache& raw_cache, const float* q_rot, const float* kv_rot, const float* sinks,
    const at::CompRows& comp_rows, const int32_t* topk_sorted, int k_sel, int pos0, int M, int ratio,
    sycl::half* scratch_win, sycl::half* out_hf, float* out_sx, int blocks = 0, bool h64 = true, bool single_p = false,
    bool single_q = false, const sycl::half* q_hf = nullptr) {
    using namespace at::qtile_detail;
    const bool strict = q_hf || !out_sx;
    if (strict) {
        at::detail::require(!q_hf || !q_rot, "DSV41 MLA fast takes FP32 or FP16 queries, not both");
        at::detail::require(q_hf_ragged_ok(q, q_hf ? q_hf : reinterpret_cast<const sycl::half*>(q_rot), M, h64, single_p, single_q),
                            "DSV41 MLA fast can not run FP16 queries or skip the block sums here");
    }
    if (M < kMinRows) return false;
    if (!blocks) blocks = blocks_for(M);
    at::detail::require(blocks >= 1 && blocks <= M && (int64_t(M) + blocks - 1) / blocks <= kMaxQm,
                        "DSV41 MLA fast invalid block count");
    const int selected = ratio ? k_sel : 0;
    const bool fp4 = comp_rows.is_fp4();
    if (fp4 && !strict && !(h64 && single_p && single_q && use_h64(M, selected) &&
                            q.get_device().get_info<sycl::info::device::local_mem_size>() >= RaggedH64Kernel<true>::SLM))
        return false;
    const auto mis64 = [](const void* p) { return reinterpret_cast<uintptr_t>(p) % 64 != 0; };
    const void* const queries = q_hf ? static_cast<const void*>(q_hf) : q_rot;
    if (mis64(queries) || (selected && mis64(topk_sorted)) || mis64(out_hf) || mis64(out_sx)) {
        at::detail::require(!strict, "DSV41 MLA fast misaligned buffer");
        return false;
    }
    auto* ring = raw_cache.ring_f16;
    const void* const comp_ptr = fp4 ? static_cast<const void*>(comp_rows.fp4) : comp_rows.f16;
    // M = 256 stands in for the row count, whose range is checked here; everything else is the qtile contract.
    if (const char* why = pos0 > INT32_MAX - M ? "DSV41 MLA fast invalid token range"
            : qtile_invalid_reason(256, 8, std::min(pos0, INT32_MAX - 256), ratio, k_sel, q.is_in_order(), queries, kv_rot,
                                   sinks, selected ? comp_ptr : nullptr, selected ? topk_sorted : nullptr, ring,
                                   scratch_win, out_hf, out_sx ? static_cast<const void*>(out_sx) : out_hf))
        throw std::invalid_argument(why);
    const int n_comp = selected ? at::detail::end_pos(pos0, M) / ratio : 0;
    const size_t n = size_t(M) * at::kHeads * at::kHeadDim;
    at::detail::check_buffers({{ring, at::kSwa * at::kHeadDim}, {scratch_win, (size_t(M) + at::kSwa) * at::kHeadDim},
                               {out_hf, n}, {out_sx, out_sx ? n / 32 : 0}},
                              {{q_rot, q_hf ? 0 : n}, {q_hf, q_hf ? n : 0}, {kv_rot, size_t(M) * at::kHeadDim}, {sinks, at::kHeads},
                               at::detail::comp_span(comp_rows, size_t(n_comp)), {topk_sorted, size_t(M) * selected}});
    const int prev = std::min(pos0, at::kSwa - 1), retained = std::min(M, at::kSwa);
    const auto rows = [&](int n_rows, const auto& kernel) {
        q.parallel_for(sycl::nd_range<1>{(size_t(n_rows) * 8 + 31) / 32 * 32, 32}, kernel);
    };
    rows(prev + M, at::dpas_detail::StageWindowEsimdKernel{ring, kv_rot, scratch_win, pos0, prev, prev + M});
    const float scale = 1.0f / std::sqrt(float(at::kHeadDim));
    const auto rope = at::detail::resolve_rope(ratio);
    const auto* comp = selected ? comp_rows.f16 : nullptr;
    const auto* topk = selected ? topk_sorted : nullptr;
    const auto launch_h64 = [&]<bool Q_HF, bool SX, bool FP4>(const RaggedH64Kernel<false, false, Q_HF, SX, FP4>& v1) {
        using V3 = RaggedH64V3Kernel<Q_HF, SX, FP4>;
        const sycl::nd_range<2> range{{size_t(blocks), size_t(V3::TH)}, {1, size_t(V3::TH)}};
        if (ragged_h64_v3_enabled() && n_comp <= V3::kMaxCompRows) q.parallel_for(range, RaggedH64V3Kernel<Q_HF, SX, FP4>{v1});
        else q.parallel_for(range, v1);
    };
    if (strict || fp4) {
        const auto launch = [&]<bool Q_HF, bool SX, bool FP4>(const auto* qp) {
            using K = RaggedH64Kernel<false, false, Q_HF, SX, FP4>;
            launch_h64(K{qp, sinks, scratch_win, at::detail::comp_src<FP4>(selected ? comp_rows : at::CompRows{}), topk, pos0, prev, ratio, selected, scale, rope, out_hf, out_sx,
                         M, blocks});
        };
        const auto go = [&]<bool Q_HF, bool SX>(const auto* qp) {
            if (fp4) launch.template operator()<Q_HF, SX, true>(qp);
            else launch.template operator()<Q_HF, SX, false>(qp);
        };
        if (!strict) launch.template operator()<false, true, true>(q_rot);   // FP4 only
        else if (!q_hf) go.template operator()<false, false>(q_rot);
        else if (out_sx) go.template operator()<true, true>(q_hf);
        else go.template operator()<true, false>(q_hf);
    } else if (h64 && use_h64(M, selected) &&
        q.get_device().get_info<sycl::info::device::local_mem_size>() >= RaggedH64Kernel<true>::SLM) {
        const auto go = [&]<bool SPLIT_P, bool SPLIT_Q>() {
            using K = RaggedH64Kernel<SPLIT_P, SPLIT_Q>;
            const K k{q_rot, sinks, scratch_win, comp, topk, pos0, prev, ratio, selected, scale, rope, out_hf, out_sx, M, blocks};
            if constexpr (!SPLIT_P && !SPLIT_Q) launch_h64(k);
            else q.parallel_for(sycl::nd_range<2>{{size_t(blocks), K::TH}, {1, K::TH}}, k);
        };
        if (single_p && single_q) go.template operator()<false, false>();
        else if (single_p) go.template operator()<false, true>();
        else go.template operator()<true, true>();
    } else {
        using K = RaggedPrefillKernel;
        q.parallel_for(sycl::nd_range<2>{{size_t(blocks) * 2, K::Base::WG_THREADS}, {1, K::Base::WG_THREADS}},
                       K{{q_rot, sinks, scratch_win, comp, topk, pos0, prev, ratio, selected, scale, rope, out_hf, out_sx},
                         M, blocks});
    }
    rows(retained, at::dpas_detail::UpdateRingEsimdKernel{scratch_win, ring, pos0, prev, M, retained});
    return true;
}

// Slots of one kernel. 33..128 slots take 2..4 launches.
inline constexpr int kWideKernelSlots = 32;
static_assert(kWideKernelSlots == at::kWide32Slots);

// B70_DSV41_WIDE64_WOA_ONCE (Wave-34). Only the string "0" turns it off. Writable in code, so that tests can compare both, but
// never between the MLA of a step and its wo_a: above kWideKernelSlots slots it is the layout of the INT8 rows for their writer
// (attend_wide_slices) and their reader (project_woa_int8). On: woa_rows(attn, M); off: woa_wide_rows(attn, M, i).
inline bool& woa_once_enabled() noexcept {
    static bool on = [] {
        const char* e = std::getenv("B70_DSV41_WIDE64_WOA_ONCE");
        return !(e && e[0] == '0' && e[1] == '\0');
    }();
    return on;
}

// One work-group per (slot, 32 heads). Base::run sees the slot as token 0, as in GroupedMlaDpasWideKernel.
struct WideWholeKernel {
    using Base = at::dpas_detail::GroupedMlaDpasKernel<4, false, true, true, true>;
    static constexpr int kSlots = kWideKernelSlots;
    const float *queries, *sinks;
    const int32_t* topk;
    const sycl::half* scratch;
    sycl::half* out_hf;
    float* out_sx;
    int ratio;
    float scale;
    at::detail::Rope rope;
    uintptr_t comp_base;             // address of minimum slot allocation; slot m starts at comp_base + 64 * comp_off[m]
    uint32_t comp_off[kWideKernelSlots]{};
    uint32_t pos_sel[kWideKernelSlots]{};      // pos << 10 | k_sel
    static_assert(at::kTopK < 1024);

    // a[m] with one vector compare. A 31-way wide_detail::select_arg needs a per-thread memory buffer.
    template <size_t... I>
    static ESIMD_INLINE uint32_t pick(const uint32_t* a, int m, std::index_sequence<I...>) {
        at::es::simd<uint32_t, kSlots> v;
        ((v.template select<1, 1>(I) = a[I]), ...);
        v.merge(0u, at::es::simd<int32_t, kSlots>(0, 1) != m);
        return at::es::reduce<uint32_t>(v, std::plus<>{});
    }

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        at::es::slm_init<Base::SLM_TOTAL_BYTES>();
        namespace w = at::wide_detail;
        constexpr auto all = std::make_index_sequence<kSlots>{};
        const int m = int(it.get_group(1)), ps = int(pick(pos_sel, m, all)), p = ps >> 10, sel = ps & 1023;
        const size_t ms = size_t(m);
        const auto* comp =
            sel ? reinterpret_cast<const sycl::half*>(comp_base + uintptr_t(pick(comp_off, m, all)) * 64) : nullptr;
        const Base b{queries + ms * w::width, sinks, scratch + ms * w::window, comp,
                     sel ? topk + ms * at::kTopK : nullptr, nullptr, p, std::min(p, at::kSwa - 1), ratio, sel, scale,
                     rope, out_hf + ms * w::width, out_sx + ms * (w::width / 32)};
        b.template run<false>(it, 1, nullptr, nullptr);
    }
};

// The same launch with INT8 wo_a rows. Slot m writes row m.
struct WideWholeWoaInt8Kernel {
    WoaInt8Query a;
    WideWholeKernel k;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        at::es::slm_init<WoaInt8Query::SLM>();
        namespace w = at::wide_detail;
        constexpr auto all = std::make_index_sequence<WideWholeKernel::kSlots>{};
        const int m = int(it.get_group(1)), tid = int(it.get_local_id(1));
        const int ps = int(WideWholeKernel::pick(k.pos_sel, m, all)), pos = ps >> 10, sel = ps & 1023;
        const auto* comp = sel ? reinterpret_cast<const sycl::half*>(
                                     k.comp_base + uintptr_t(WideWholeKernel::pick(k.comp_off, m, all)) * 64) : nullptr;
        a.rope_entry(tid, pos);
        at::es::barrier();
        a.run(k.queries + size_t(m) * w::width, k.scratch + size_t(m) * w::window, comp,
              sel ? k.topk + size_t(m) * at::kTopK : nullptr, sel,
              pos, m, tid, int(it.get_group(0)));
    }
};

// Wave-28P. The tile loop of WoaInt8Query::run on the ring itself, same arithmetic in the same order, so equal bits. Row p of
// the window is ring row p % kSwa (read only here); the row of pos is not in the ring yet and comes from kv, rounded as
// StageWindowWideEsimdKernel does. FETCH: one gather per tile in K-VNNI order, and L1 / L2 prefetch of the next tile. It wins
// 1.05-1.2x at 13..16 and at 32 slots, loses up to 10% at 17..20 and ties in between.
template <bool FETCH>
struct DirectTiles {
    using Base = at::dpas_detail::GroupedMlaDpasKernel<4, false, true, true, true>;
    using hf = sycl::half;
    static constexpr int RC = 8, BK = 16, D_SLICES = 8, RD = Base::ROW_DWORDS;
    static_assert(RD == 8 && Base::WG_THREADS == 32);

    const float *qp, *sinks, *kv;   // [64, 512] query; kv: the FP32 row of pos
    const hf *ring, *comp;
    const int32_t* topk;
    int sel, pos, ratio;
    float scale;

    static ESIMD_INLINE at::es::simd<uint32_t, RD> load(const hf* row, int tid) {
        return at::es::block_load<uint32_t, RD>(reinterpret_cast<const uint32_t*>(row + tid * 16),
                                                at::es::properties{at::es::alignment<4>});
    }

    // Dims [tid * 16, tid * 16 + 16) of the row of pos.
    ESIMD_INLINE at::es::simd<uint32_t, RD> newest(int tid) const {
        at::es::simd<hf, 16> h(at::es::block_load<float, 16>(kv + tid * 16, at::es::properties{at::es::alignment<4>}));
        return h.template bit_cast_view<uint32_t>();
    }

    // Thread tid fetches 256 of the 1024 K / V bytes of rows tid / 4 and tid / 4 + 8 of tile t. An address is formed only
    // from an id inside the selection and the visible rows.
    ESIMD_INLINE void prefetch(int t, int n_raw, int visible, int first, int len, int tid) const {
        namespace xe = sycl::ext::intel::experimental::esimd;
        const bool is_raw = t < n_raw;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int j = (is_raw ? t : t - n_raw) * BK + (tid >> 2) + i * 8;
            const hf* row;
            if (is_raw) {
                if (j >= len - 1) continue;
                row = ring + size_t((first + j) & (at::kSwa - 1)) * at::kHeadDim;
            } else {
                if (j >= sel) continue;
                const int id = topk[j];
                if (id < 0 || id >= visible) continue;
                row = comp + size_t(id) * at::kCompRowHalfs;
            }
            static_assert((at::kSwa & (at::kSwa - 1)) == 0);
            xe::lsc_prefetch<uint32_t, 64, xe::lsc_data_size::default_size, xe::cache_hint::cached, xe::cache_hint::cached>(
                reinterpret_cast<const uint32_t*>(row + (tid & 3) * 128));
        }
    }

    ESIMD_INLINE void run(int tid, int h0, at::es::simd<float, RC * 16> (&acc)[4], at::es::simd<float, 8>& inv_l) const {
        namespace es = at::es;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        namespace dd = at::dpas_detail;
        constexpr auto a4 = es::properties{es::alignment<4>};
        const int qg = tid >> 3, ds = tid & 7;
        const int visible = ratio ? (pos + 1) / ratio : 0;
        const int len = (pos + 1 < at::kSwa) ? (pos + 1) : at::kSwa, first = pos + 1 - len;

        es::simd<hf, RC * 16> q_hi[4], q_lo[4];
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            acc[dt] = 0.0f;
            #pragma unroll
            for (int r = 0; r < RC; ++r) {
                const es::simd<float, 16> qf =
                    es::block_load<float, 16>(qp + size_t(h0 + r) * at::kHeadDim + ds * 64 + dt * 16, a4);
                const es::simd<hf, 16> qh(qf);
                q_hi[dt].template select<16, 1>(r * 16) = qh;
                q_lo[dt].template select<16, 1>(r * 16) = es::simd<hf, 16>(qf - es::simd<float, 16>(qh));
            }
        }
        const float sink = sinks[h0 + ds];
        float m_run = sink;
        float l_run = ((std::bit_cast<uint32_t>(sink) & 0x7f800000u) != 0x7f800000u) ? 1.0f : 0.0f;

        const int n_raw = (len + BK - 1) / BK, tiles = n_raw + (sel + BK - 1) / BK;
        const es::simd<int32_t, 16> lane(0, 1);
        #pragma unroll 1
        for (int t = 0; t < tiles; ++t) {
            const bool is_raw = t < n_raw;
            const int tb = (is_raw ? t : t - n_raw) * BK;
            // Both load forms are written out: sharing the key / address code cost the block loads 10-20%.
            uint32_t bits;                       // valid keys of the tile, the same in every thread
            es::simd<uint32_t, RD> rows[16];
            if constexpr (FETCH) {
                es::simd<uint64_t, 16> off;
                const int n = len - tb;
                if (is_raw) {
                    bits = n >= BK ? 0xffffu : (1u << n) - 1u;
                    const es::simd<uint32_t, 16> j = (lane + (first + tb)) & (at::kSwa - 1);
                    off = es::simd<uint64_t, 16>(j * uint32_t(at::kHeadDim * 2));
                } else {
                    es::simd<int32_t, 16> ids(-1);
                    if (tb + 16 <= sel) ids = es::block_load<int32_t, 16>(topk + tb, a4);
                    else for (int k = 0; k < sel - tb; ++k) ids[k] = topk[tb + k];
                    const es::simd_mask<16> ok = (ids >= 0) & (ids < visible);
                    bits = es::pack_mask(ok);
                    if (!bits) continue;
                    ids.merge(0, !ok);
                    off = es::simd<uint64_t, 16>(es::simd<uint32_t, 16>(ids)) * uint32_t(at::kCompRowHalfs * 2);
                }
                off += uint32_t(tid * RD * 4);
                const es::simd_mask<16> on = es::unpack_mask<16>(bits);
                const auto* base = reinterpret_cast<const uint32_t*>(is_raw ? ring : comp);
                es::simd<uint32_t, 16 * RD> kb = es::gather<uint32_t, 16 * RD, RD>(base, off, on);
                if (bits != 0xffffu) {
                    #pragma unroll
                    for (int j = 0; j < RD; ++j) kb.template select<16, 1>(j * 16).merge(0u, !on);
                }
                if (is_raw && n <= BK) {
                    const es::simd<uint32_t, RD> now = newest(tid);
                    #pragma unroll
                    for (int j = 0; j < RD; ++j) kb.template select<16, 1>(j * 16).merge(uint32_t(now[j]), lane == n - 1);
                }
                es::slm_block_store<uint32_t, 16 * RD>(Base::SLM_K_OFF + uint32_t(tid * 512), kb);
                #pragma unroll
                for (int k = 0; k < 16; ++k) rows[k] = kb.template select<RD, 16>(k);
            } else {
            if (is_raw) {
                const int n = len - tb;
                bits = n >= BK ? 0xffffu : (1u << n) - 1u;
                const auto at_key = [&](int k) SYCL_ESIMD_FUNCTION {
                    return ring + size_t((first + tb + k) & (at::kSwa - 1)) * at::kHeadDim;
                };
                if (n >= BK) {
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) rows[k] = load(at_key(k), tid);
                } else {
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) rows[k] = k < n ? load(at_key(k), tid) : es::simd<uint32_t, RD>(0u);
                }
                if (n <= BK) {
                    const es::simd<uint32_t, RD> now = newest(tid);
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) rows[k].merge(now, es::simd_mask<RD>(uint16_t(k == n - 1)));
                }
            } else {
                es::simd<int32_t, 16> ids(-1);
                if (tb + 16 <= sel) ids = es::block_load<int32_t, 16>(topk + tb, a4);
                else for (int k = 0; k < sel - tb; ++k) ids[k] = topk[tb + k];
                bits = es::pack_mask(es::simd_mask<16>((ids >= 0) & (ids < visible)));
                if (!bits) continue;   // uniform across the work-group
                if (bits == 0xffffu) {
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) rows[k] = load(comp + size_t(int(ids[k])) * at::kCompRowHalfs, tid);
                } else {
                    #pragma unroll
                    for (int k = 0; k < 16; ++k)
                        rows[k] = (bits >> k & 1u) ? load(comp + size_t(int(ids[k])) * at::kCompRowHalfs, tid)
                                                   : es::simd<uint32_t, RD>(0u);
                }
            }
            }
            if (tid == 0) {
                es::simd<int32_t, 16> v = 0;
                v.merge(1, es::unpack_mask<16>(bits));
                es::slm_block_store<int32_t, 16>(Base::SLM_MASK_OFF, v);
            }
            if constexpr (!FETCH) dd::store_chunk_to_slm<true>(rows, tid, Base::SLM_K_OFF);
            es::barrier();
            dd::store_chunk_to_slm<false>(rows, tid, Base::SLM_V_OFF);
            if constexpr (FETCH)
                if (t + 1 < tiles) prefetch(t + 1, n_raw, visible, first, len, tid);
            {
                es::simd<float, RC * 16> sc = 0.0f;
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    const es::simd<hf, 256> kb = es::slm_block_load<hf, 256>(Base::SLM_K_OFF + uint32_t((ds * 4 + dt) * 512));
                    sc = xmx::dpas<8, RC, float>(sc, kb, q_hi[dt]);
                    sc = xmx::dpas<8, RC, float>(sc, kb, q_lo[dt]);
                }
                #pragma unroll
                for (int r = 0; r < RC; ++r)
                    es::slm_block_store<float, 16>(Base::SLM_SCORE_OFF + uint32_t(((qg * RC + r) * D_SLICES + ds) * 64),
                                                   sc.template select<16, 1>(r * 16));
            }
            es::barrier();
            {
                es::simd<float, 16> s = 0.0f;
                const uint32_t so = Base::SLM_SCORE_OFF + uint32_t(tid * D_SLICES * 64);
                #pragma unroll
                for (int d = 0; d < D_SLICES; ++d) s += es::slm_block_load<float, 16>(so + uint32_t(d * 64));
                s *= scale;
                const es::simd_mask<16> off = es::slm_block_load<int32_t, 16>(Base::SLM_MASK_OFF) == 0;   // never all
                s.merge(-std::numeric_limits<float>::infinity(), off);
                const float bm = es::hmax<float>(s), nm = (bm > m_run) ? bm : m_run;
                const float alpha = (l_run > 0.0f) ? ((m_run == nm) ? 1.0f : sycl::exp(m_run - nm)) : 0.0f;
                es::simd<float, 16> diff = s - nm;
                diff.merge(-88.0f, off);
                es::simd<float, 16> p = es::exp(diff);
                p.merge(0.0f, off);
                l_run = l_run * alpha + es::reduce<float>(p, std::plus<>{});
                m_run = nm;
                const es::simd<hf, 16> p_hi(p), p_lo(p - es::simd<float, 16>(p_hi));
                es::slm_block_store<hf, 16>(Base::SLM_PHI_OFF + uint32_t(tid * 32), p_hi);
                es::slm_block_store<hf, 16>(Base::SLM_PLO_OFF + uint32_t(tid * 32), p_lo);
                es::slm_scalar_store<float>(Base::SLM_ALPHA_OFF + uint32_t(tid * 4), alpha);
            }
            es::barrier();
            {
                const es::simd<float, 8> al = es::slm_block_load<float, 8>(Base::SLM_ALPHA_OFF + uint32_t(qg * 32));
                const es::simd<hf, RC * 16> p_hi = es::slm_block_load<hf, RC * 16>(Base::SLM_PHI_OFF + uint32_t(qg * 256));
                const es::simd<hf, RC * 16> p_lo = es::slm_block_load<hf, RC * 16>(Base::SLM_PLO_OFF + uint32_t(qg * 256));
                #pragma unroll
                for (int r = 0; r < RC; ++r) {
                    const float a = al[r];
                    if (a != 1.0f) {
                        #pragma unroll
                        for (int dt = 0; dt < 4; ++dt) acc[dt].template select<16, 1>(r * 16) *= a;
                    }
                }
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    const es::simd<hf, 256> vb = es::slm_block_load<hf, 256>(Base::SLM_V_OFF + uint32_t((ds * 4 + dt) * 512));
                    acc[dt] = xmx::dpas<8, RC, float>(acc[dt], vb, p_hi);
                    acc[dt] = xmx::dpas<8, RC, float>(acc[dt], vb, p_lo);
                }
            }
        }
        es::barrier();
        es::slm_scalar_store<float>(Base::SLM_ALPHA_OFF + uint32_t(tid * 4), (l_run > 0.0f) ? (1.0f / l_run) : 0.0f);
        es::barrier();
        inv_l = es::slm_block_load<float, 8>(Base::SLM_ALPHA_OFF + uint32_t(qg * 32));
    }
};

// The end of WoaInt8Query::run: dims [ds * 64, ds * 64 + 64) of heads h0 .. h0 + 7 as INT8. top: the largest |x| of the
// group as bits.
ESIMD_INLINE void store_int8_rows(const WoaInt8Query& a, at::es::simd<float, 128> (&acc)[4], uint32_t top, int m,
                                  int ds, int h0) SYCL_ESIMD_FUNCTION {
    namespace es = at::es;
    constexpr int RC = WoaInt8Query::RC;
    constexpr auto a64 = es::properties{es::alignment<64>};
    const bool nan = top > 0x7f800000u;
    const float mag = sycl::bit_cast<float>(std::min(top, dsv41_q8p_int8::kHalfMaxBits));
    const bool zero = nan || mag < 1e-30f;
    const float inv = zero ? 0.0f : 127.0f / mag;
    if (ds == 0) a.store_scale(m, h0 / RC, nan ? sycl::bit_cast<float>(0x7fc00000u) : zero ? 0.0f : mag * (1.0f / 127.0f));
    int8_t* out = a.codes(m, ds, h0);
    #pragma unroll
    for (int r = 0; r < RC; ++r) {
        es::simd<int8_t, 64> b = int8_t(0);
        if (!zero) {
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                const es::simd<float, 16> f =
                    es::rnde<float>(es::simd<float, 16>(acc[dt].template select<16, 1>(r * 16) * (dt < 2 ? inv : -inv)));
                b.template select<16, 1>(dt * 16) = es::simd<int8_t, 16>(es::simd<float, 16>(es::min(es::max(f, -127.0f), 127.0f)));
            }
        }
        es::block_store<int8_t, 64>(out + r * at::kHeadDim, b, a64);
    }
}

// The epilogue of WoaInt8Query::run: normalize, inverse RoPE of dims 448..511, INT8 rows.
ESIMD_INLINE void store_woa_int8(const WoaInt8Query& a, at::es::simd<float, 128> (&acc)[4],
                                 const at::es::simd<float, 8>& inv_l, int m, int tid, int h0) SYCL_ESIMD_FUNCTION {
    namespace es = at::es;
    constexpr int RC = WoaInt8Query::RC;
    constexpr uint32_t MAX_OFF = WoaInt8Query::MAX_OFF;
    constexpr auto a4 = es::properties{es::alignment<4>};
    const int qg = tid >> 3, ds = tid & 7;
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt)
        #pragma unroll
        for (int r = 0; r < RC; ++r) acc[dt].template select<16, 1>(r * 16) *= float(inv_l[r]);
    if (ds == 7) {
        const es::simd<float, 32> c = es::slm_block_load<float, 32>(WoaInt8Query::ROPE_OFF);
        const es::simd<float, 32> s = es::slm_block_load<float, 32>(WoaInt8Query::ROPE_OFF + 128u);
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const es::simd<float, 64> c8 = c.template replicate_vs_w_hs<8, 0, 8, 1>(dt * 8);
            const es::simd<float, 64> s8 = s.template replicate_vs_w_hs<8, 0, 8, 1>(dt * 8);
            const es::simd<float, 64> x = acc[dt].template select<64, 2>(0), y = acc[dt].template select<64, 2>(1);
            acc[dt].template select<64, 2>(0) = x * c8 - y * s8;
            acc[dt].template select<64, 2>(1) = x * s8 + y * c8;
        }
    }
    es::simd<uint32_t, 128> u = 0u;
    #pragma unroll
    for (int dt = 0; dt < 4; ++dt) {
        const es::simd<uint32_t, 128> b = acc[dt].template bit_cast_view<uint32_t>();
        u = es::max<uint32_t>(u, es::simd<uint32_t, 128>(b & 0x7fffffffu));
    }
    es::slm_block_store<uint32_t, 1>(MAX_OFF + uint32_t(tid) * 4u, es::simd<uint32_t, 1>(es::hmax<uint32_t>(u)), a4);
    es::barrier();
    const uint32_t top = es::hmax<uint32_t>(es::slm_block_load<uint32_t, 8>(MAX_OFF + uint32_t(qg) * 32u, a4));
    store_int8_rows(a, acc, top, m, ds, h0);
}

// Every ring by one base address and 32-bit offsets in units of 64 bytes.
struct WideRings {
    uintptr_t base;
    uint32_t off[WideWholeKernel::kSlots]{};
    ESIMD_INLINE sycl::half* at_slot(int m) const {
        return reinterpret_cast<sycl::half*>(
            base + uintptr_t(WideWholeKernel::pick(off, m, std::make_index_sequence<WideWholeKernel::kSlots>{})) * 64);
    }
};

// WideWholeKernel (INT8 = false) and WideWholeWoaInt8Kernel without the staged window copy: the rows before pos are read from
// the ring itself and the row of pos from kv. WriteRingFromKvKernel stores that row afterwards.
template <bool INT8, bool FETCH>
struct WideDirectKernel {
    using Pack = RaggedPrefillKernel::Base;
    WoaInt8Query a;
    WideWholeKernel k;
    const float* kv;
    WideRings rings;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    // The table of Pack::store_packed for query 0, as in RaggedPrefillKernel.
    ESIMD_INLINE void rope_entry(int tid, int pos) const {
        float theta = float(pos);
        for (int j = 0; j < tid; ++j) theta *= k.rope.theta_step;
        float x = theta;
        if (k.rope.yarn) {
            const float t = (float(tid) - k.rope.low) / (k.rope.high - k.rope.low);
            const float ramp = 1.0f - (t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t));
            x = (theta * (1.0f / 16.0f)) * (1.0f - ramp) + theta * ramp;
        }
        const uint32_t off = Pack::SLM_ROPE_OFF + uint32_t(tid * 4);
        at::es::slm_scalar_store<float>(off, sycl::cos(x) * k.rope.magnitude);
        at::es::slm_scalar_store<float>(off + kMaxQm * 128u, -sycl::sin(x) * k.rope.magnitude);
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace es = at::es;
        namespace w = at::wide_detail;
        if constexpr (INT8) es::slm_init<WoaInt8Query::SLM>();
        else es::slm_init<Pack::SLM_TOTAL_BYTES>();
        constexpr auto all = std::make_index_sequence<WideWholeKernel::kSlots>{};
        const int m = int(it.get_group(1)), tid = int(it.get_local_id(1));
        const int h0 = int(it.get_group(0)) * 32 + (tid >> 3) * 8;
        const int ps = int(WideWholeKernel::pick(k.pos_sel, m, all)), pos = ps >> 10, sel = ps & 1023;
        const auto* comp = sel ? reinterpret_cast<const sycl::half*>(
                                     k.comp_base + uintptr_t(WideWholeKernel::pick(k.comp_off, m, all)) * 64) : nullptr;
        if constexpr (INT8) a.rope_entry(tid, pos);
        else rope_entry(tid, pos);
        es::barrier();
        es::simd<float, 128> acc[4];
        es::simd<float, 8> inv_l;
        DirectTiles<FETCH>{k.queries + size_t(m) * w::width, k.sinks, kv + size_t(m) * at::kHeadDim, rings.at_slot(m), comp,
                 sel ? k.topk + size_t(m) * at::kTopK : nullptr, sel, pos, k.ratio, k.scale}.run(tid, h0, acc, inv_l);
        if constexpr (INT8) store_woa_int8(a, acc, inv_l, m, tid, h0);
        else Pack{nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 0, 0, 0.0f, k.rope, k.out_hf, k.out_sx}
                 .store_packed(m, 0, h0, tid & 7, inv_l, acc);
    }
};

// Wave-28U: WideDirectKernel<true> with the 64 heads of a slot in one 64-thread work-group and two 16-key tiles per step, the
// step and the SLM layout of RaggedH64Kernel. The rows come from the ring and from kv as in DirectTiles. The prefetch of the
// next step is worth 4-6%. Equal bits. FUSE_RING: the row of pos goes to the ring too, so no two slots may share a ring.
// Q_HF: Wave-29M.
template <bool FUSE_RING, bool SPLIT_P, bool SPLIT_Q = true, bool Q_HF = false, bool FP4 = false>
struct WideDirectH64Kernel {
    static_assert(!(SPLIT_Q && Q_HF));
    struct None {};
    using H = RaggedH64Kernel<SPLIT_P, SPLIT_Q>;
    static constexpr int PW = H::PW;
    using Step = typename H::Step;
    using hf = sycl::half;
    static constexpr int BK = H::BK, NT = H::NT, LT = H::LT, RD = H::RD, DS = H::DS;
    static_assert((at::kSwa & (at::kSwa - 1)) == 0);
    WoaInt8Query a;
    WideWholeKernel k;   // Q_HF: k.queries holds the address of FP16 rows
    const float* kv;
    WideRings rings;
    // FP4: k.comp_base / k.comp_off lead to the slabs, whose latent scales start here.
    // Windows icx only honors this on the device. Kernel argument layouts must match.
#ifndef _WIN32
    [[no_unique_address]]
#endif
    std::conditional_t<FP4, size_t, None> scale_off{};

    struct Slot {
        const hf* ring;
        at::detail::CompSrc<FP4> comp;
        const float* kv;
        const int32_t* ids;
        int sel, visible, len, first, n_raw, tiles;
    };

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    // RaggedH64Kernel::fetch on the ring: window row p is ring row p % kSwa, and the last one, not yet written, is kv.
    static ESIMD_INLINE int fetch(Step& s, int t, const Slot& c, int tid) SYCL_ESIMD_FUNCTION {
        namespace es = at::es;
        constexpr auto a4 = es::properties{es::alignment<4>};
        const es::simd<int32_t, 16> lane(0, 1);
        const int mine = tid / LT, col = (tid % LT) * RD * 2;
        es::simd<int32_t, 16> ids[NT];
        #pragma unroll 1
        for (; t < c.tiles; t += NT) {
            #pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int u = t + n, tb = (u - c.n_raw) * BK;
                if (u < c.n_raw) {
                    s.valid[n] = es::simd<int32_t, 16>(lane < (c.len - u * BK));
                    s.any[n] = true;
                } else {
                    ids[n] = -1;
                    if (tb + 16 <= c.sel) ids[n] = es::block_load<int32_t, 16>(c.ids + tb, a4);
                    else {
                        #pragma unroll 1
                        for (int j = 0; j < c.sel - tb; ++j) ids[n][j] = c.ids[tb + j];
                    }
                    const es::simd_mask<16> ok = (ids[n] >= 0) & (ids[n] < c.visible);
                    s.valid[n] = es::simd<int32_t, 16>(ok);
                    s.any[n] = ok.any();
                }
            }
            if (s.any[0] | s.any[1]) break;
        }
        if (t >= c.tiles) return c.tiles;
        const int u = t + mine;
        const es::simd<int32_t, 16> vm = mine ? s.valid[1] : s.valid[0];
        const bool is_comp = u >= c.n_raw && (mine ? s.any[1] : s.any[0]);
        if constexpr (FP4) {
            if (is_comp) {
                H::load_fp4(c.comp, mine ? ids[1] : ids[0], vm, tid % LT, s.rows);
                return t;
            }
        }
        const char* base;
        es::simd<uint64_t, 16> offs;
        if (is_comp) {
            if constexpr (!FP4) base = reinterpret_cast<const char*>(c.comp + col);
            offs = es::simd<uint64_t, 16>(es::simd<uint32_t, 16>(mine ? ids[1] : ids[0])) * uint64_t(at::kCompRowHalfs * 2);
        } else {   // a tile without a visible key loads ring rows and masks them
            base = reinterpret_cast<const char*>(c.ring + col);
            const es::simd<uint32_t, 16> row = (lane + (c.first + u * BK)) & (at::kSwa - 1);
            offs = es::simd<uint64_t, 16>(row) * uint64_t(at::kHeadDim * 2);
        }
        offs.merge(0ull, vm == 0);   // an invalid key loads row 0, which exists, and is masked
        #pragma unroll
        for (int j = 0; j < 16; ++j) {
            const auto* cell = reinterpret_cast<const uint32_t*>(base + uint64_t(offs[j]));
            s.rows[j] = es::block_load<uint32_t, RD>(cell, a4) & (0u - uint32_t(vm[j]));
        }
        if (u == c.n_raw - 1) {
            es::simd<hf, 16> h(es::block_load<float, 16>(c.kv + col, a4));
            const es::simd<uint32_t, RD> now = h.template bit_cast_view<uint32_t>();
            const int newest = c.len - 1 - u * BK;
            #pragma unroll
            for (int j = 0; j < 16; ++j) s.rows[j].merge(now, es::simd_mask<RD>(uint16_t(j == newest)));
        }
        return t;
    }

    // L1 / L2 prefetch of the rows of step t: 512 of the 16 KiB of this thread's tile. An address is formed only from an id
    // inside the selection and the visible rows.
    static ESIMD_INLINE void prefetch(int t, const Slot& c, int tid) SYCL_ESIMD_FUNCTION {
        namespace xe = sycl::ext::intel::experimental::esimd;
        const int u = t + tid / LT, lt = tid % LT;
        if (u >= c.tiles) return;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int j = (lt >> 2) + i * 8;
            const hf* row;
            if (u < c.n_raw) {
                if (u * BK + j >= c.len - 1) continue;
                row = c.ring + size_t((c.first + u * BK + j) & (at::kSwa - 1)) * at::kHeadDim;
            } else {
                const int at_id = (u - c.n_raw) * BK + j;
                if (at_id >= c.sel) continue;
                const int id = c.ids[at_id];
                if (id < 0 || id >= c.visible) continue;
                if constexpr (FP4) {   // 256 bytes of codes by four threads, 32 bytes of scales by the first of them
                    xe::lsc_prefetch<uint32_t, 16, xe::lsc_data_size::default_size, xe::cache_hint::cached, xe::cache_hint::cached>(
                        reinterpret_cast<const uint32_t*>(c.comp.data + size_t(id) * 256 + (lt & 3) * 64));
                    if (!(lt & 3))
                        xe::lsc_prefetch<uint32_t, 8, xe::lsc_data_size::default_size, xe::cache_hint::cached, xe::cache_hint::cached>(
                            reinterpret_cast<const uint32_t*>(c.comp.scale + size_t(id) * 32));
                    continue;
                } else row = c.comp + size_t(id) * at::kCompRowHalfs;
            }
            xe::lsc_prefetch<uint32_t, 64, xe::lsc_data_size::default_size, xe::cache_hint::cached, xe::cache_hint::cached>(
                reinterpret_cast<const uint32_t*>(row + (lt & 3) * 128));
        }
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = at::es;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        namespace dd = at::dpas_detail;
        es::slm_init<H::SLM>();
        constexpr auto a4 = es::properties{es::alignment<4>};
        constexpr auto all = std::make_index_sequence<WideWholeKernel::kSlots>{};
        constexpr uint32_t HEAD = H::HEAD, TILE = H::TILE, V_OFF = H::V_OFF;
        const int m = int(it.get_group(0)), tid = int(it.get_local_id(0));
        const int ps = int(WideWholeKernel::pick(k.pos_sel, m, all)), pos = ps >> 10;
        const int ds = tid % DS, h0 = tid - ds, lt = tid % LT;
        const uint32_t load_off = uint32_t(tid / LT) * TILE;
        Slot c;
        c.sel = ps & 1023;
        if constexpr (FP4) {
            const auto* p = c.sel ? reinterpret_cast<const uint8_t*>(
                                        k.comp_base + uintptr_t(WideWholeKernel::pick(k.comp_off, m, all)) * 64)
                                  : nullptr;
            c.comp = p ? dsv41_attn::detail::CompSrc<true>{p, p + scale_off}
                       : dsv41_attn::detail::CompSrc<true>{nullptr, nullptr};
        } else
        c.comp = c.sel ? reinterpret_cast<const hf*>(k.comp_base + uintptr_t(WideWholeKernel::pick(k.comp_off, m, all)) * 64)
                       : nullptr;
        c.ring = rings.at_slot(m);
        c.kv = kv + size_t(m) * at::kHeadDim;
        c.ids = c.sel ? k.topk + size_t(m) * at::kTopK : nullptr;
        c.visible = k.ratio ? (pos + 1) / k.ratio : 0;
        c.len = (pos + 1 < at::kSwa) ? (pos + 1) : at::kSwa;
        c.first = pos + 1 - c.len;
        c.n_raw = (c.len + BK - 1) / BK;
        c.tiles = c.n_raw + (c.sel + BK - 1) / BK;

        es::simd<hf, 128> q_hi[4], q_lo[SPLIT_Q ? 4 : 1];
        es::simd<float, 128> acc[4];
        if constexpr (Q_HF) {
            H::load_q_hf(reinterpret_cast<const hf*>(k.queries) + size_t(m) * at::wide_detail::width, h0, ds, q_hi);
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) acc[dt] = 0.0f;
        } else {
            const float* q_m = k.queries + size_t(m) * at::wide_detail::width;
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                acc[dt] = 0.0f;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const es::simd<float, 16> qf =
                        es::block_load<float, 16>(q_m + size_t(h0 + r) * at::kHeadDim + ds * 64 + dt * 16, a4);
                    const es::simd<hf, 16> qh(qf);
                    q_hi[dt].template select<16, 1>(r * 16) = qh;
                    if constexpr (SPLIT_Q) q_lo[dt].template select<16, 1>(r * 16) = es::simd<hf, 16>(qf - es::simd<float, 16>(qh));
                }
            }
        }
        const float sink = k.sinks[tid];
        float m_run = sink;
        float l_run = ((std::bit_cast<uint32_t>(sink) & 0x7f800000u) != 0x7f800000u) ? 1.0f : 0.0f;

        Step s;
        int t = fetch(s, 0, c, tid);   // there is always the row of pos
        dd::store_chunk_to_slm<true>(s.rows, lt, load_off);
        #pragma unroll 1
        while (t < c.tiles) {
            es::barrier();   // K is stored; P and V of the previous step are read
            dd::store_chunk_to_slm<false>(s.rows, lt, V_OFF + load_off);
            prefetch(t + NT, c, tid);
            es::simd<int32_t, 16> valid[NT] = {s.valid[0], s.valid[1]};
            const bool any[NT] = {s.any[0], s.any[1]};
            {
                es::simd<float, 128> sc[NT];
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    sc[n] = 0.0f;
                    #pragma unroll
                    for (int dt = 0; dt < 4; ++dt) {
                        const es::simd<hf, 256> kb =
                            es::slm_block_load<hf, 256>(uint32_t(n) * TILE + uint32_t(ds * 4 + dt) * 512u);
                        sc[n] = xmx::dpas<8, 8, float>(sc[n], kb, q_hi[dt]);
                        if constexpr (SPLIT_Q) sc[n] = xmx::dpas<8, 8, float>(sc[n], kb, q_lo[dt]);
                    }
                }
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    es::simd<float, 32> x;
                    x.template select<16, 1>(0) = sc[0].template select<16, 1>(r * 16);
                    x.template select<16, 1>(16) = sc[1].template select<16, 1>(r * 16);
                    es::slm_block_store<float, 32>(H::cell(h0 + r, ds), x);
                }
            }
            es::barrier();   // scores are stored, K is read
            {
                es::simd<float, 32> sum = 0.0f;
                #pragma unroll
                for (int d = 0; d < DS; ++d) sum += es::slm_block_load<float, 32>(H::cell(tid, d));
                sum *= k.scale;
                es::simd<hf, NT * PW> p = hf(0.0f);   // [tile][hi, lo][16], or [tile][16]
                es::simd<float, NT> alpha = 1.0f;
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    if (!any[n]) continue;
                    const es::simd<int32_t, 16> vm = valid[n];
                    es::simd<float, 16> sn = sum.template select<16, 1>(n * 16);
                    sn.merge(-std::numeric_limits<float>::infinity(), vm == 0);
                    const float bm = es::hmax<float>(sn), nm = (bm > m_run) ? bm : m_run;
                    const float al = (l_run > 0.0f) ? ((m_run == nm) ? 1.0f : sycl::exp(m_run - nm)) : 0.0f;
                    es::simd<float, 16> diff = sn - nm;
                    diff.merge(-88.0f, vm == 0);
                    es::simd<float, 16> pf = es::exp(diff);
                    pf.merge(0.0f, vm == 0);
                    l_run = l_run * al + es::reduce<float>(pf, std::plus<>{});
                    m_run = nm;
                    alpha[n] = al;
                    const es::simd<hf, 16> ph(pf);
                    p.template select<16, 1>(n * PW) = ph;
                    if constexpr (SPLIT_P)
                        p.template select<16, 1>(n * PW + 16) = es::simd<hf, 16>(pf - es::simd<float, 16>(ph));
                }
                es::slm_block_store<hf, NT * PW>(H::cell(tid, 0), p);
                es::slm_block_store<float, NT>(H::cell(tid, 1), alpha, a4);
            }
            es::barrier();   // P, alpha and V are stored
            {
                es::simd<hf, 128> p_hi[NT], p_lo[SPLIT_P ? NT : 1];
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    es::simd<hf, NT * PW> p = es::slm_block_load<hf, NT * PW>(H::cell(h0 + r, 0));
                    #pragma unroll
                    for (int n = 0; n < NT; ++n) {
                        p_hi[n].template select<16, 1>(r * 16) = p.template select<16, 1>(n * PW);
                        if constexpr (SPLIT_P)
                            p_lo[n].template select<16, 1>(r * 16) = p.template select<16, 1>(n * PW + 16);
                    }
                }
                const es::simd<uint32_t, 8> at8 = es::simd<uint32_t, 8>(0u, 1u) * HEAD + H::cell(h0, 1);
                #pragma unroll
                for (int n = 0; n < NT; ++n) {
                    if (!any[n]) continue;
                    const es::simd<float, 8> al = es::slm_gather<float, 8>(es::simd<uint32_t, 8>(at8 + uint32_t(n) * 4u));
                    if ((al != 1.0f).any()) {
                        #pragma unroll
                        for (int dt = 0; dt < 4; ++dt)
                            #pragma unroll
                            for (int r = 0; r < 8; ++r) acc[dt].template select<16, 1>(r * 16) *= float(al[r]);
                    }
                    #pragma unroll
                    for (int dt = 0; dt < 4; ++dt) {
                        const es::simd<hf, 256> vb =
                            es::slm_block_load<hf, 256>(V_OFF + uint32_t(n) * TILE + uint32_t(ds * 4 + dt) * 512u);
                        acc[dt] = xmx::dpas<8, 8, float>(acc[dt], vb, p_hi[n]);
                        if constexpr (SPLIT_P) acc[dt] = xmx::dpas<8, 8, float>(acc[dt], vb, p_lo[n]);
                    }
                }
            }
            t = fetch(s, t + NT, c, tid);
            if (t < c.tiles) dd::store_chunk_to_slm<true>(s.rows, lt, load_off);
        }

        // 1 / l of head tid and inverse-RoPE pair tid, as in RaggedH64Kernel; then the epilogue of store_woa_int8.
        es::slm_scalar_store<float>(H::cell(tid, 2), (l_run > 0.0f) ? (1.0f / l_run) : 0.0f);
        if (tid < 32) {
            const auto& rope = k.rope;
            float theta = float(pos);
            #pragma unroll 1
            for (int j = 0; j < tid; ++j) theta *= rope.theta_step;
            float x = theta;
            if (rope.yarn) {
                const float y = (float(tid) - rope.low) / (rope.high - rope.low);
                const float ramp = 1.0f - (y < 0.0f ? 0.0f : (y > 1.0f ? 1.0f : y));
                x = (theta * (1.0f / 16.0f)) * (1.0f - ramp) + theta * ramp;
            }
            es::simd<float, 2> cs;
            cs[0] = sycl::cos(x) * rope.magnitude;
            cs[1] = -sycl::sin(x) * rope.magnitude;
            es::slm_block_store<float, 2>(H::cell(tid, 3), cs, a4);
        }
        es::barrier();
        if constexpr (FUSE_RING) {   // every thread of the slot is past its last fetch
            if (tid < at::kHeadDim / 64) {
                constexpr auto a64 = es::properties{es::alignment<64>};
                const es::simd<hf, 64> v(es::block_load<float, 64>(c.kv + tid * 64, a64));
                es::block_store<hf, 64>(rings.at_slot(m) + size_t(pos % at::kSwa) * at::kHeadDim + tid * 64, v, a64);
            }
        }
        const es::simd<uint32_t, 8> head = es::simd<uint32_t, 8>(0u, 1u) * HEAD;
        const es::simd<float, 8> inv = es::slm_gather<float, 8>(es::simd<uint32_t, 8>(head + H::cell(h0, 2)));
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt)
            #pragma unroll
            for (int r = 0; r < 8; ++r) acc[dt].template select<16, 1>(r * 16) *= float(inv[r]);
        if (ds == DS - 1) {
            const es::simd<uint32_t, 32> pair = es::simd<uint32_t, 32>(0u, 1u) * HEAD + H::cell(0, 3);
            const es::simd<float, 32> cs = es::slm_gather<float, 32>(pair);
            const es::simd<float, 32> sn = es::slm_gather<float, 32>(es::simd<uint32_t, 32>(pair + 4u));
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                const es::simd<float, 64> c8 = cs.template replicate_vs_w_hs<8, 0, 8, 1>(dt * 8);
                const es::simd<float, 64> s8 = sn.template replicate_vs_w_hs<8, 0, 8, 1>(dt * 8);
                const es::simd<float, 64> x = acc[dt].template select<64, 2>(0), y = acc[dt].template select<64, 2>(1);
                acc[dt].template select<64, 2>(0) = x * c8 - y * s8;
                acc[dt].template select<64, 2>(1) = x * s8 + y * c8;
            }
        }
        es::simd<uint32_t, 128> mx = 0u;
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const es::simd<uint32_t, 128> b = acc[dt].template bit_cast_view<uint32_t>();
            mx = es::max<uint32_t>(mx, es::simd<uint32_t, 128>(b & 0x7fffffffu));
        }
        es::slm_scalar_store<uint32_t>(H::cell(tid, 4), es::hmax<uint32_t>(mx));   // slices 4 .. 7 are dead
        es::barrier();
        const uint32_t top = es::hmax<uint32_t>(es::slm_gather<uint32_t, 8>(es::simd<uint32_t, 8>(head + H::cell(h0, 4))));
        store_int8_rows(a, acc, top, m, ds, h0);
    }
};

struct WriteRingFromKvKernel {
    const float* kv;
    WideRings rings;
    uint32_t pos_sel[WideWholeKernel::kSlots]{};
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = at::es;
        constexpr auto a64 = es::properties{es::alignment<64>};
        const int m = int(it.get_group(0)), d = int(it.get_local_id(0)) * 64;
        const int pos = int(WideWholeKernel::pick(pos_sel, m, std::make_index_sequence<WideWholeKernel::kSlots>{}) >> 10);
        const es::simd<sycl::half, 64> v(es::block_load<float, 64>(kv + size_t(m) * at::kHeadDim + d, a64));
        es::block_store<sycl::half, 64>(rings.at_slot(m) + size_t(pos % at::kSwa) * at::kHeadDim + d, v, a64);
    }
};

// Card-4 crossover against split-K S = 8; see the Wave-28G report.
inline constexpr int kWideWholeMinM = 13;

constexpr bool direct_fetch(int M) { return M <= at::kKernelMaxSlots || M == kWideKernelSlots; }   // Card-4 crossover


// WideDirectH64Kernel against WideDirectKernel, cold L2: 1.00-1.02x at 17..20 slots, 1.08-1.12x at 22..31, 1.18x at 32.
// M is the whole batch, so every slice takes it, the 16 slots of a batch of 33 too.
constexpr bool use_wide_h64(int M) { return M >= 17 && M <= at::kMaxWideSlots; }

// False: a ring or kv is not 64-byte aligned, or the rings are more than 256 GiB apart. The caller then stages the windows.
inline bool find_rings(const at::WideAttnSlots& slots, int M, const float* kv, WideRings& r) {
    if (M <= 0 || M > kWideKernelSlots) return false;
    uintptr_t lo = UINTPTR_MAX, hi = 0;
    for (int m = 0; m < M; ++m) {
        const auto p = reinterpret_cast<uintptr_t>(slots.ring_f16[m]);
        if (p % 64) return false;
        lo = std::min(lo, p);
        hi = std::max(hi, p);
    }
    if (reinterpret_cast<uintptr_t>(kv) % 64 || (hi - lo) / 64 > UINT32_MAX) return false;
    r.base = lo;
    for (int m = 0; m < M; ++m) r.off[m] = uint32_t((reinterpret_cast<uintptr_t>(slots.ring_f16[m]) - lo) / 64);
    return true;
}

// No two of the M rings overlap. check_wide_batch throws on such slots already; the fused store relies on it, so ask again.
inline bool rings_disjoint(const WideRings& r, int M) {
    constexpr uint64_t kUnits = uint64_t(at::kSwa) * at::kHeadDim * sizeof(sycl::half) / 64;
    if (M < 1 || M > WideWholeKernel::kSlots) return false;
    uint32_t off[WideWholeKernel::kSlots];
    std::copy_n(r.off, M, off);
    std::sort(off, off + M);
    for (int m = 1; m < M; ++m)
        if (off[m] - off[m - 1] < kUnits) return false;
    return true;
}

// Address of the compressed rows of slot m: its FP4 slab, or its FP16 rows.
inline uintptr_t slot_comp(const at::WideAttnSlots& s, int m) {
    return s.fp4.on() ? reinterpret_cast<uintptr_t>(s.fp4.slab[m]) : reinterpret_cast<uintptr_t>(s.comp_rows_f16[m]);
}

// Wave-29M: try_attend_wide with FP16 queries q_hf will run WideDirectH64Kernel<true, false, false, true>. Reads only the rings,
// positions and compressed rows of the slots, not k_sel, so it can be asked before the top-k of the block is known.
// batch: only for the slices of 33 or more slots, the slots of the whole batch.
inline bool q_hf_wide_ok(const sycl::queue& q, const at::WideAttnSlots& slots, const sycl::half* q_hf, const float* kv,
                         int M, int ratio, bool direct, bool h64, bool fuse_ring, bool single_p, bool single_q, int batch = 0) {
    if (M > kWideKernelSlots) {
        if (M > at::kMaxWideSlots || batch || !q_hf || !kv) return false;
        uintptr_t ring[at::kMaxWideSlots];   // the slices only see their own rings
        for (int m = 0; m < M; ++m) ring[m] = reinterpret_cast<uintptr_t>(slots.ring_f16[m]);
        std::sort(ring, ring + M);
        for (int m = 1; m < M; ++m)
            if (ring[m] - ring[m - 1] < size_t(at::wide_detail::window) * sizeof(sycl::half)) return false;
        for (int i = 0; i < at::wide32_slice_count(M); ++i) {
            const at::WideSlice x = at::wide32_even_slice(M, i);
            if (!q_hf_wide_ok(q, at::shift_wide_slots(slots, x), q_hf + size_t(x.first) * at::wide_detail::width,
                              kv + size_t(x.first) * at::kHeadDim, x.count, ratio, direct, h64, fuse_ring, single_p, single_q, M))
                return false;
        }
        return true;
    }
    if (!dsv41_q8p_int8::al64(q_hf) || !kv || !q.is_in_order() || !use_wide_h64(batch ? batch : M) ||
        ratio < 0 || ratio > 2 || !direct || !h64 || !fuse_ring || !single_p || !single_q ||
        q.get_device().get_info<sycl::info::device::local_mem_size>() < RaggedH64Kernel<true>::SLM)
        return false;
    uintptr_t lo = UINTPTR_MAX, hi = 0;
    for (int m = 0; m < M; ++m) {
        if (!slots.ring_f16[m] || slots.pos[m] < 0 || slots.pos[m] >= (1 << 21)) return false;
        if (const auto p = slot_comp(slots, m); ratio && p) {
            if (p % 64) return false;
            lo = std::min(lo, p);
            hi = std::max(hi, p);
        }
    }
    WideRings r{};
    return !(hi > lo && (hi - lo) / 64 > UINT32_MAX) && find_rings(slots, M, kv, r) && rings_disjoint(r, M);
}
// wide_detail::check_wide_batch, whose query span is FP32, for FP16 queries. hf: M rows of hf_pitch halves.
inline void check_wide_q_hf(const at::WideAttnSlots& slots, const sycl::half* q_hf, const float* kv, const float* sinks,
                            const int32_t* topk, int M, int ratio, sycl::half* scratch, sycl::half* hf, float* sx,
                            size_t hf_pitch = size_t(at::wide_detail::width)) {
    namespace w = at::wide_detail;
    const size_t n = size_t(M) * w::width;
    w::Buffers b;
    b.add({scratch, size_t(M) * w::window}, true, 4);
    b.add({hf, size_t(M) * hf_pitch}, true, 64);
    b.add({sx, sx || hf_pitch == size_t(w::width) ? n / 32 : 0}, true, 64);
    b.add({q_hf, n}, false, 64);
    b.add({kv, size_t(M) * at::kHeadDim}, false);
    b.add({sinks, size_t(at::kHeads)}, false);
    int extent = 0;
    for (int m = 0; m < M; ++m) {
        const int pos = slots.pos[m], sel = slots.k_sel[m], nc = slots.n_comp[m];
        w::check_count(pos, nc, ratio);
        at::detail::require(slots.prev[m] == std::min(pos, at::kSwa - 1) && sel >= 0 && sel <= std::min(nc, at::kTopK),
                            "Invalid wide window or selection length");
        b.add({slots.ring_f16[m], w::window}, true, 4);
        if (sel) {
            b.add(at::detail::comp_span(w::slot_rows(slots, slots.fp4, m), size_t(nc)), false, 4);
            extent = m * at::kTopK + sel;
        }
    }
    b.add({topk, size_t(extent)}, false);
    b.check();
}

// One launch of M <= kWideKernelSlots rows. batch: the slots of the whole step, M unless this is one of its slices; the
// kernel choice follows it. Of a slice, the caller has checked the spans of the whole batch. submit = false stops before
// the first launch and returns what the call would: false means that nothing was submitted. whole: the INT8 rows of the whole
// batch, of which this slice writes [m0, m0 + M); by default the block of a batch of M rows at out_hf.
inline bool attend_wide_launch(sycl::queue& q, const at::WideAttnSlots& slots, const float* queries, const float* kv,
                               const float* sinks, const int32_t* topk, int M, int ratio, sycl::half* scratch,
                               sycl::half* out_hf, float* out_sx, int min_m, bool woa_int8, bool direct, bool h64,
                               bool fuse_ring, bool single_p, bool single_q, const sycl::half* q_hf, int batch, bool submit,
                               const dsv41_q8p_int8::Rows& whole = {}, int m0 = 0) {
    namespace w = at::wide_detail;
    const bool slice = batch != M;
    if (q_hf)   // covers every return of false below
        at::detail::require(!queries && out_hf && woa_int8 && batch >= min_m &&
                                q_hf_wide_ok(q, slots, q_hf, kv, M, ratio, direct, h64, fuse_ring, single_p, single_q,
                                             slice ? batch : 0) &&
                                std::all_of(slots.k_sel, slots.k_sel + M, [](int k) { return k >= 0; }),
                            "DSV41 wide MLA can not run FP16 queries here");
    if (batch < min_m || !out_hf) return false;
    w::check_shape(q, M, ratio);
    at::detail::require(M <= kWideKernelSlots, "DSV41 wide MLA slice above 32 slots");
    const bool fp4 = slots.fp4.on();
    if (fp4 && !q_hf &&
        !(direct && h64 && fuse_ring && single_p && single_q && woa_int8 && use_wide_h64(batch) &&
          q.get_device().get_info<sycl::info::device::local_mem_size>() >= RaggedH64Kernel<true>::SLM))
        return false;
    if (q_hf && !slice) check_wide_q_hf(slots, q_hf, kv, sinks, topk, M, ratio, scratch, out_hf, out_sx);
    uintptr_t lo = UINTPTR_MAX, hi = 0;
    for (int m = 0; m < M; ++m) {
        if (slots.pos[m] < 0 || slots.pos[m] >= (1 << 21) || slots.k_sel[m] < 0) return false;
        if (slots.k_sel[m]) {
            const auto p = slot_comp(slots, m);
            if (p % 64) return false;
            lo = std::min(lo, p);
            hi = std::max(hi, p);
        }
    }
    if (hi > lo && (hi - lo) / 64 > UINT32_MAX) return false;
    if (!q_hf && !slice) w::check_wide_batch(slots, queries, kv, sinks, topk, M, ratio, scratch, nullptr, out_hf, out_sx, nullptr, 0);
    WideWholeKernel k{q_hf ? reinterpret_cast<const float*>(q_hf) : queries, sinks, topk, scratch, out_hf, out_sx, ratio,
                      1.0f / std::sqrt(float(at::kHeadDim)), at::detail::resolve_rope(ratio), hi ? lo : 0};
    for (int m = 0; m < M; ++m) {
        if (slots.k_sel[m]) k.comp_off[m] = uint32_t((slot_comp(slots, m) - lo) / 64);
        k.pos_sel[m] = uint32_t(slots.pos[m]) << 10 | uint32_t(slots.k_sel[m]);
    }
    using B = WideWholeKernel::Base;
    const sycl::nd_range<2> range{{B::WGs_PER_TOKEN, size_t(M) * B::WG_THREADS}, {1, B::WG_THREADS}};
    const auto make_woa = [&]() {
        const bool once = whole.x != nullptr;
        const auto y = once ? whole : woa_rows(out_hf, M);
        return WoaInt8Query{sinks, k.scale, k.rope, ratio, M, int(dsv41_q8p_int8::pad32(once ? batch : M)), y.x, y.scale,
                            once ? m0 : 0, once ? batch : 0};
    };
    WideRings rings{};
    if (q_hf || fp4) {
        constexpr size_t TH = RaggedH64Kernel<true>::TH;
        const bool rings_ok = find_rings(slots, M, kv, rings) && rings_disjoint(rings, M);
        at::detail::require(rings_ok || !q_hf, "DSV41 wide MLA invalid rings");
        if (!rings_ok) return false;
        if (!submit) return true;
        const sycl::nd_range<1> slots64{size_t(M) * TH, TH};
        const size_t scale_off = fp4 ? ::b70::dsv41_kv_fp4::Fp4SlabLayout(size_t(slots.fp4.rows)).comp_scale_offset : 0;
        if (!fp4) q.parallel_for(slots64, WideDirectH64Kernel<true, false, false, true>{make_woa(), k, kv, rings});
        else if (q_hf) q.parallel_for(slots64, WideDirectH64Kernel<true, false, false, true, true>{make_woa(), k, kv, rings, scale_off});
        else q.parallel_for(slots64, WideDirectH64Kernel<true, false, false, false, true>{make_woa(), k, kv, rings, scale_off});
        return true;
    }
    if (!submit) return true;
    if (direct && find_rings(slots, M, kv, rings)) {
        // The attention reads the rings and nothing writes them until it is done (in-order queue).
        const auto go = [&]<bool FETCH>() {
            if (woa_int8) q.parallel_for(range, WideDirectKernel<true, FETCH>{make_woa(), k, kv, rings});
            else q.parallel_for(range, WideDirectKernel<false, FETCH>{WoaInt8Query{}, k, kv, rings});
        };
        if (h64 && woa_int8 && use_wide_h64(batch) &&
            q.get_device().get_info<sycl::info::device::local_mem_size>() >= RaggedH64Kernel<true>::SLM) {
            constexpr size_t TH = RaggedH64Kernel<true>::TH;
            const sycl::nd_range<1> slots64{size_t(M) * TH, TH};
            const auto go64 = [&]<bool FUSE_RING>() {
                if (single_p && single_q)
                    q.parallel_for(slots64, WideDirectH64Kernel<FUSE_RING, false, false>{make_woa(), k, kv, rings});
                else if (single_p) q.parallel_for(slots64, WideDirectH64Kernel<FUSE_RING, false>{make_woa(), k, kv, rings});
                else q.parallel_for(slots64, WideDirectH64Kernel<FUSE_RING, true>{make_woa(), k, kv, rings});
            };
            if (fuse_ring && rings_disjoint(rings, M)) {
                go64.template operator()<true>();
                return true;
            }
            go64.template operator()<false>();
        } else if (direct_fetch(M)) go.template operator()<true>();
        else go.template operator()<false>();
        WriteRingFromKvKernel wr{kv, rings};
        std::copy(std::begin(k.pos_sel), std::end(k.pos_sel), std::begin(wr.pos_sel));
        q.parallel_for(sycl::nd_range<1>{size_t(M) * 8, 8}, wr);
        return true;
    }
    const auto each_slice = [&](const auto& f) {
        for (int i = 0; i < at::wide_slice_count(M); ++i) {
            const at::WideSlice x = at::wide_slice(M, i);
            f(x, at::slice_wide_slots(slots, x), scratch + size_t(x.first) * w::window);
        }
    };
    each_slice([&](at::WideSlice x, const at::KernelWideAttnSlots& s, sycl::half* win) {
        const int rows = *std::max_element(s.prev, s.prev + x.count) + 1;
        q.parallel_for(sycl::nd_range<2>{{size_t(x.count), size_t((rows + 3) / 4) * 32}, {1, 32}},
                       w::StageWindowWideEsimdKernel{s, kv + size_t(x.first) * at::kHeadDim, win});
    });
    if (woa_int8) q.parallel_for(range, WideWholeWoaInt8Kernel{make_woa(), k});
    else q.parallel_for(range, k);
    each_slice([&](at::WideSlice x, const at::KernelWideAttnSlots& s, sycl::half* win) {
        q.parallel_for(sycl::nd_range<1>{size_t(x.count) * 8, 8}, w::UpdateRingWideEsimdKernel{s, win});
    });
    return true;
}

// 33..128 slots: the slices at::wide32_even_slice, each one attend_wide_launch. Row m of the output starts at
// out_hf + m * w::width, or at out_f32 + m * w::width when out_f32 is non-null (FP32 storage); INT8 rows with woa_once_enabled()
// are woa_rows(out, M) instead, inside the first M * 32 KiB + 32 * pad32(M) B of that buffer. Everything that can decline or throw does so
// before the first launch.
inline bool attend_wide_slices(sycl::queue& q, const at::WideAttnSlots& slots, const float* queries, const float* kv,
                               const float* sinks, const int32_t* topk, int M, int ratio, sycl::half* scratch,
                               sycl::half* out_hf, float* out_sx, int min_m, bool woa_int8, bool direct,
                               bool h64, bool fuse_ring, bool single_p, bool single_q, const sycl::half* q_hf,
                               float* out_f32 = nullptr) {
    namespace w = at::wide_detail;
    if (!q_hf && (M < min_m || (!out_hf && !out_f32))) return false;
    w::check_shape(q, M, ratio);
    if (!q_hf && (!queries || !kv || !scratch)) return false;
    if (q_hf)   // of the whole batch: two slices could share a ring
        at::detail::require(!queries && (out_hf || out_f32) && kv && scratch &&
                                q_hf_wide_ok(q, slots, q_hf, kv, M, ratio, direct, h64, fuse_ring, single_p, single_q),
                            "DSV41 wide MLA can not run FP16 queries here");
    const auto slice_out = [&](size_t first) -> sycl::half* {
        if (out_f32) return reinterpret_cast<sycl::half*>(out_f32 + first * w::width);
        return out_hf + first * w::width;
    };
    const auto whole = woa_int8 && woa_once_enabled() ? woa_rows(slice_out(0), M) : dsv41_q8p_int8::Rows{};
    const auto run = [&](bool submit) {
        for (int i = 0; i < at::wide32_slice_count(M); ++i) {
            const at::WideSlice x = at::wide32_even_slice(M, i);
            const size_t first = size_t(x.first);
            if (!attend_wide_launch(q, at::shift_wide_slots(slots, x), queries ? queries + first * w::width : nullptr,
                                    kv + first * at::kHeadDim, sinks, topk ? topk + first * at::kTopK : nullptr, x.count, ratio,
                                    scratch + first * w::window, slice_out(first),
                                    out_sx ? out_sx + first * (w::width / 32) : nullptr, min_m, woa_int8, direct, h64, fuse_ring,
                                    single_p, single_q, q_hf ? q_hf + first * w::width : nullptr, M, submit, whole, x.first)) {
                at::detail::require(!submit, "DSV41 wide MLA declined a checked slice");
                return false;
            }
        }
        return true;
    };
    if (!run(false)) return false;
    if (q_hf) check_wide_q_hf(slots, q_hf, kv, sinks, topk, M, ratio, scratch,
                              out_f32 ? reinterpret_cast<sycl::half*>(out_f32) : out_hf, out_sx,
                              out_f32 ? 2 * size_t(w::width) : size_t(w::width));
    else if (out_f32)
        w::check_wide_batch(slots, queries, kv, sinks, topk, M, ratio, scratch, out_f32, nullptr, nullptr, nullptr, 0);
    else w::check_wide_batch(slots, queries, kv, sinks, topk, M, ratio, scratch, nullptr, out_hf, out_sx, nullptr, 0);
    return run(true);
}

// attend_and_update_window_dpas_wide(H32_SPLIT_SLM, fused pack, no split-K) in one attention launch, 2..4 above 32 slots.
// With q_hf, queries is null and the call runs the FP16-query kernel or throws. INT8 rows (woa_int8): woa_rows(out_hf, M);
// above 32 slots without woa_once_enabled(), woa_rows(out_hf + first * 32768 halves, count) for each at::wide32_even_slice.
inline bool try_attend_wide(sycl::queue& q, const at::WideAttnSlots& slots, const float* queries, const float* kv,
                            const float* sinks, const int32_t* topk, int M, int ratio, sycl::half* scratch,
                            sycl::half* out_hf, float* out_sx, int min_m = kWideWholeMinM, bool woa_int8 = false,
                            bool direct = false, bool h64 = false, bool fuse_ring = false, bool single_p = false,
                            bool single_q = false, const sycl::half* q_hf = nullptr) {
    if (M > kWideKernelSlots)
        return attend_wide_slices(q, slots, queries, kv, sinks, topk, M, ratio, scratch, out_hf, out_sx,
                                  min_m, woa_int8, direct, h64, fuse_ring, single_p, single_q, q_hf);
    return attend_wide_launch(q, slots, queries, kv, sinks, topk, M, ratio, scratch, out_hf, out_sx, min_m, woa_int8, direct,
                              h64, fuse_ring, single_p, single_q, q_hf, M, true);
}

// Without woa_once_enabled(): block i of the INT8 rows that try_attend_wide_woa_int8 leaves in attn, for its rows
// at::wide32_even_slice(M, i), with their own scales [8 groups][pad32(count)]. Each block starts where the FP32 rows of its
// slice would, and takes about a quarter of their bytes.
inline dsv41_q8p_int8::Rows woa_wide_rows(float* attn, int M, int i) noexcept {
    const at::WideSlice x = at::wide32_even_slice(M, i);
    return woa_rows(attn + size_t(x.first) * at::wide_detail::width, x.count);
}

// attn: the 64-byte aligned [M, 32768] FP32 attention buffer; it receives woa_rows(attn, M), or above 32 slots without
// woa_once_enabled() the blocks woa_wide_rows(attn, M, i).
inline bool try_attend_wide_woa_int8(sycl::queue& q, const at::WideAttnSlots& slots, const float* queries, const float* kv,
                                     const float* sinks, const int32_t* topk, int M, int ratio, sycl::half* scratch,
                                     float* attn, bool direct = false, bool h64 = false, bool fuse_ring = false,
                                     bool single_p = false, bool single_q = false, const sycl::half* q_hf = nullptr) {
    if (M < kMinRows || M > (1 << 20) || !dsv41_q8p_int8::al64(attn) ||
        size_t(M) * (at::kHeads * at::kHeadDim) * sizeof(float) > UINTPTR_MAX - reinterpret_cast<uintptr_t>(attn)) {
        at::detail::require(!q_hf, "DSV41 wide MLA can not run FP16 queries here");
        return false;
    }
    if (M > kWideKernelSlots)
        return attend_wide_slices(q, slots, queries, kv, sinks, topk, M, ratio, scratch, nullptr,
                                  nullptr, kMinRows, true, direct, h64, fuse_ring, single_p,
                                  single_q, q_hf, attn);
    return try_attend_wide(q, slots, queries, kv, sinks, topk, M, ratio, scratch, reinterpret_cast<sycl::half*>(attn),
                           attn + size_t(M) * (at::kHeads * at::kHeadDim / 2), kMinRows, true, direct, h64, fuse_ring, single_p,
                           single_q, q_hf);
}

} // namespace b70::dsv41_mla_fast
#endif
