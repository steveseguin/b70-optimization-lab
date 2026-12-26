#pragma once
// DeepSeek-V4.1 Balanced Flash-MLA. Each group shares the same 16 KV rows across
// 16, 32 or 64 heads of one token, keeping the reduction order independent of batch size.
//
// Wave-22E: attend_window_tree_dpas runs the same kernels for a DSpark DDTree verify (M <= 8 nodes). Node m at depth
// d sits at pos0 + d and sees, tile by tile, exactly the window, compressed rows, split-K ranges and de-RoPE position of
// the last row of its branch's linear rollout, so every node is 0-ULP against attend_and_update_window_dpas run on
// that branch. raw_cache.ring_f16 is read only; commit_window_tree_path writes the accepted branch from tree_win_f16.
#include "xe2_dsv41_attn.hpp"
#include "xe2_dsv41_tree_attn.hpp"

namespace b70::dsv41_attn {

enum class MlaDpasVariant : int {
    H16_SHARED_SLM = 1, // split both Q and P into high and residual halves
    H16_Q2P1_OPT   = 2, // split Q only
    // 3 remains invalid for existing callers.
    H32_SHARED_SLM = 4,
    H32_SPLIT_SLM  = 5,
    H64_SHARED_SLM = 6,
    H32_Q2P1       = 7,
    H64_Q2P1       = 8,
    AUTO_FAST      = 9,
    // 10 remains invalid for existing callers.
    // Wave-20Z. Lossy versus the Q2P2 variants above: P (and for Q1, Q) are
    // single FP16 operands. Q1 rescales each head of Q by an exact power of two
    // into the FP16 normal range and folds the inverse into the softmax scale.
    H32_SPLIT_Q2P1  = 11,
    H32_SPLIT_Q1P1  = 12,
    H64_SHARED_Q1P1 = 13,
    AUTO_FAST_V2    = 14,
    // Wave-21A. Exact Q2P2 with 64 heads per WG and split K / V SLM: the P / alpha
    // staging aliases the dead K tile and the tile mask stays in registers.
    H64_SPLIT_SLM   = 15,
};

namespace dpas_detail {
// Wave-20Z AUTO_FAST_V2 dispatch (Card 4 ABBA, whole call with fused pack, 128 SWA
// + 512 scattered selected, pos 1536 / 7680; test_dsv41_w20z_mla_fast_gpu). No
// variant reached the 1.10x bar: Q2P1 1.00-1.02x, Q1P1 1.03-1.07x (and fails
// cos >= 0.99995 at |Q| = 1e3), H64 Q1P1 0.86x at M <= 6 and 1.05-1.07x above.
// So every M stays on H32_SPLIT_SLM.
constexpr MlaDpasVariant auto_fast_v2(int M) {
    using V = MlaDpasVariant;
    (void)M;
    return V::H32_SPLIT_SLM;
}

constexpr MlaDpasVariant resolve_variant(MlaDpasVariant variant, int M) {
    using V = MlaDpasVariant;
    if (variant == V::AUTO_FAST) {
        // Card 5 ABBA, 128 SWA + 512 selected. Keep H16 for unmeasured sizes.
        switch (M) {
        case 1: case 6: case 16: case 64: case 256: case 512: return V::H32_SPLIT_SLM;
        default: return V::H16_SHARED_SLM;
        }
    }
    if (variant == V::H16_SHARED_SLM || variant == V::H16_Q2P1_OPT ||
        (variant >= V::H32_SHARED_SLM && variant <= V::H64_Q2P1)) return variant;
    if (variant >= V::H32_SPLIT_Q2P1 && variant <= V::H64_SHARED_Q1P1) return variant;
    if (variant == V::AUTO_FAST_V2) return auto_fast_v2(M);
    if (variant == V::H64_SPLIT_SLM) return variant;
    throw std::invalid_argument("DSV41 invalid MLA DPAS variant");
}

// Resolved variants whose kernel may write the fused (FP16, per-32 sum) pack.
constexpr bool supports_fused_pack(MlaDpasVariant v) {
    using V = MlaDpasVariant;
    return v == V::H32_SPLIT_SLM || v == V::H32_SPLIT_Q2P1 || v == V::H32_SPLIT_Q1P1 ||
           v == V::H64_SHARED_Q1P1 || v == V::H64_SPLIT_SLM;
}

// Resolved variants with exact Q2P2 arithmetic; split-K (H32 split Q2P2 partials)
// only replaces these, so it never silently changes a lossy request.
constexpr bool is_exact_q2p2(MlaDpasVariant v) {
    using V = MlaDpasVariant;
    return v == V::H16_SHARED_SLM || v == V::H32_SHARED_SLM || v == V::H32_SPLIT_SLM ||
           v == V::H64_SHARED_SLM || v == V::H64_SPLIT_SLM;
}

// Wave-21A split-K flash decoding. (token, split) partial slots in MlaSplitKScratch.
inline constexpr int kSplitKMaxSlots = 64;

// Splits per token for M tokens whose first token sees total_tiles 16-key tiles;
// 0 means "use the whole-token kernel". S = min(8, 64 / M, total_tiles / 4), S >= 2.
constexpr int splitk_splits(int M, int total_tiles) {
    if (M < 1 || M > 16 || total_tiles < 16) return 0;
    int s = 8;
    if (kSplitKMaxSlots / M < s) s = kSplitKMaxSlots / M;
    if (total_tiles / 4 < s) s = total_tiles / 4;
    return s >= 2 ? s : 0;
}

// 16-key tiles seen by token pos (raw SWA window + selected compressed rows).
constexpr int mla_total_tiles(int pos, int selected) {
    const int len = (pos + 1 < kSwa) ? (pos + 1) : kSwa;
    return (len + 15) / 16 + (selected + 15) / 16;
}

// Q1 per-head exponent from the largest |q| bit pattern (sign cleared): the
// scaled maximum q * 2^-e lands in [2^14, 2^15), inside FP16's normal range.
// Clamped to [-114, 126] so 2^-e and scale * 2^e stay finite FP32 normals.
// A zero (or FP32 subnormal) maximum gives the low clamp or 0 for exact zero.
constexpr int q1_head_exponent(uint32_t max_abs_bits) {
    if (max_abs_bits == 0u) return 0;
    const int e = int((max_abs_bits >> 23) & 0xffu) - 127 - 14;
    return e < -114 ? -114 : (e > 126 ? 126 : e);
}

// Wave-22E tree verify: resolved variants with a GroupedMlaTreeDpasKernel instantiation. Every Balanced default and
// AUTO_FAST_V2 width resolves to H32_SPLIT_SLM; other requests fall back to attend_window_tree in the graph.
constexpr bool tree_dpas_supported(MlaDpasVariant resolved) { return resolved == MlaDpasVariant::H32_SPLIT_SLM; }
} // namespace dpas_detail

#ifdef B70_SHARED_HOST_ONLY
// Host-only builds have no queue: the tree verify is device work only.
template <class Queue, class... A>
inline void attend_window_tree_dpas(Queue&, A&&...) {
    throw std::logic_error("DSV41 tree MLA DPAS needs a SYCL build");
}
#endif
} // namespace b70::dsv41_attn

#ifndef B70_SHARED_HOST_ONLY
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>

namespace b70::dsv41_attn {

namespace es = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

namespace dpas_detail {

// Vectorized ESIMD stage of previous SWA ring slots + current M FP32 kv_rot rows into scratch_win_f16.
// 8 threads per 512-dim row (64 elements/thread).
struct StageWindowEsimdKernel {
    static constexpr int ELEMS_PER_THREAD = 64;
    static constexpr int THREADS_PER_ROW = kHeadDim / ELEMS_PER_THREAD; // 8

    const sycl::half* ring_f16;
    const float* kv_rot_dev;
    sycl::half* scratch_win_f16;
    int pos0;
    int prev;
    int total_rows;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const size_t idx = it.get_global_linear_id();
        const int row = idx / THREADS_PER_ROW;
        if (row >= total_rows) return;
        const int d = (idx % THREADS_PER_ROW) * ELEMS_PER_THREAD;
        constexpr auto a4 = es::properties{es::alignment<4>};

        es::simd<sycl::half, 64> out_h;
        if (row < prev) {
            const int slot = (pos0 - prev + row) % kSwa;
            auto raw = es::block_load<uint32_t, 32>(
                reinterpret_cast<const uint32_t*>(ring_f16 + static_cast<size_t>(slot) * kHeadDim + d), a4);
            out_h = raw.template bit_cast_view<sycl::half>();
        } else {
            const float* src = kv_rot_dev + static_cast<size_t>(row - prev) * kHeadDim + d;
            const es::simd<float, 32> f0 = es::block_load<float, 32>(src, a4);
            const es::simd<float, 32> f1 = es::block_load<float, 32>(src + 32, a4);
            out_h.template select<32, 1>(0) = es::simd<sycl::half, 32>(f0);
            out_h.template select<32, 1>(32) = es::simd<sycl::half, 32>(f1);
        }
        es::block_store<sycl::half, 64>(
            scratch_win_f16 + static_cast<size_t>(row) * kHeadDim + d, out_h, a4);
    }
};

// Vectorized ESIMD ring update from scratch_win_f16 tail -> ring_f16.
struct UpdateRingEsimdKernel {
    static constexpr int ELEMS_PER_THREAD = 64;
    static constexpr int THREADS_PER_ROW = kHeadDim / ELEMS_PER_THREAD; // 8

    const sycl::half* scratch_win_f16;
    sycl::half* ring_f16;
    int pos0;
    int prev;
    int M;
    int retained;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const size_t idx = it.get_global_linear_id();
        const int row = idx / THREADS_PER_ROW;
        if (row >= retained) return;
        const int d = (idx % THREADS_PER_ROW) * ELEMS_PER_THREAD;
        constexpr auto a4 = es::properties{es::alignment<4>};

        const int m = M - retained + row;
        const int slot = (pos0 + m) % kSwa;
        const auto raw = es::block_load<uint32_t, 32>(
            reinterpret_cast<const uint32_t*>(scratch_win_f16 + static_cast<size_t>(prev + m) * kHeadDim + d), a4);
        es::block_store<uint32_t, 32>(
            reinterpret_cast<uint32_t*>(ring_f16 + static_cast<size_t>(slot) * kHeadDim + d), raw, a4);
    }
};

// Wave-22E tree stage: StageWindowEsimdKernel's rows (prev ring rows, then the M FP16 tree rows) plus a copy of the M
// tree rows in tree_win_f16 for commit_window_tree_path. Same RTE conversion, so both copies are the linear stage's bits.
struct StageTreeWindowEsimdKernel {
    static constexpr int ELEMS_PER_THREAD = 64;
    static constexpr int THREADS_PER_ROW = kHeadDim / ELEMS_PER_THREAD; // 8

    const sycl::half* ring_f16;
    const float* kv_rot_dev;
    sycl::half* scratch_win_f16;
    sycl::half* tree_win_f16;
    int pos0;
    int prev;
    int total_rows;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const size_t idx = it.get_global_linear_id();
        const int row = idx / THREADS_PER_ROW;
        if (row >= total_rows) return;
        const int d = (idx % THREADS_PER_ROW) * ELEMS_PER_THREAD;
        constexpr auto a4 = es::properties{es::alignment<4>};

        es::simd<sycl::half, 64> out_h;
        if (row < prev) {
            const int slot = (pos0 - prev + row) % kSwa;
            auto raw = es::block_load<uint32_t, 32>(
                reinterpret_cast<const uint32_t*>(ring_f16 + static_cast<size_t>(slot) * kHeadDim + d), a4);
            out_h = raw.template bit_cast_view<sycl::half>();
        } else {
            const float* src = kv_rot_dev + static_cast<size_t>(row - prev) * kHeadDim + d;
            const es::simd<float, 32> f0 = es::block_load<float, 32>(src, a4);
            const es::simd<float, 32> f1 = es::block_load<float, 32>(src + 32, a4);
            out_h.template select<32, 1>(0) = es::simd<sycl::half, 32>(f0);
            out_h.template select<32, 1>(32) = es::simd<sycl::half, 32>(f1);
            es::block_store<sycl::half, 64>(
                tree_win_f16 + static_cast<size_t>(row - prev) * kHeadDim + d, out_h, a4);
        }
        es::block_store<sycl::half, 64>(
            scratch_win_f16 + static_cast<size_t>(row) * kHeadDim + d, out_h, a4);
    }
};

// Wave-22E tree window for GroupedMlaDpasKernel::run<SPLITK, true>. Node m (one token slot of the launch) has depth
// d = depths[4m..4m+3] and ancestor mask masks[8m..8m+7] (tree_pack_depths / tree_pack_masks). Its raw window is the
// linear rollout's: rows j < len - (d + 1) are the staged ring rows ending at scratch row prev, then path[0..d] (the
// ancestors in depth order) at scratch rows prev + path[k]. A selected compressed row id >= base_comp is the tree_comp
// row of the ancestor at depth id * ratio + ratio - 1 - pos0 (Dsv41TreeCompAttnKernel's mapping) when tree_comp is set.
// FP4 (Wave-31): the compressed rows and tree_comp are planes of FP4 slabs.
template <bool FP4 = false>
struct DpasTreeWinT {
    detail::CompSrc<FP4> tree_comp{};
    uint64_t masks = 0;
    uint32_t depths = 0;
    int base_comp = 0;
};
using DpasTreeWin = DpasTreeWinT<>;

// Transpose 16 rows x W uint32_t (16 keys x 2W FP16 dims) into SLM_K VNNI layout:
// kb[p * 16 + k] = r[k][p] for p in 0..W-1, k in 0..15.
// Uses <= 2-GRF QWord stride-2 + contiguous 16B DWord moves so both stock spir64 JIT IGC and AOT IGC 2.43.9 are exact.
template<int W>
ESIMD_INLINE es::simd<uint32_t, 16 * W> transpose_vnni_k(es::simd<uint32_t, W> r[16]) {
    es::simd<uint64_t, W> t64[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        es::simd<uint32_t, 2 * W> t;
        t.template select<W, 2>(0) = r[2 * j];
        t.template select<W, 2>(1) = r[2 * j + 1];
        t64[j] = t.template bit_cast_view<uint64_t>();
    }

    es::simd<uint64_t, 2 * W> u[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        u[q].template select<W, 2>(0) = t64[2 * q];
        u[q].template select<W, 2>(1) = t64[2 * q + 1];
    }

    es::simd<uint32_t, 16 * W> kb;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        auto u32 = u[q].template bit_cast_view<uint32_t>();
        #pragma unroll
        for (int p = 0; p < W; ++p) {
            kb.template select<4, 1>(16 * p + 4 * q) = u32.template select<4, 1>(4 * p);
        }
    }
    return kb;
}

// Pack 16 rows x 8 uint32_t (16 keys x 16 FP16 dims) into SLM_V VNNI layout:
// vb[p * 32 + 2*d + 0/1] = V[2*p / 2*p+1, d] for p in 0..7, d in 0..15.
ESIMD_INLINE es::simd<sycl::half, 256> pack_16x8_u32_to_vnni_v(es::simd<uint32_t, 8> r[16]) {
    es::simd<sycl::half, 256> vb;
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        vb.template select<16, 2>(p * 32 + 0) = r[2 * p].template bit_cast_view<sycl::half>();
        vb.template select<16, 2>(p * 32 + 1) = r[2 * p + 1].template bit_cast_view<sycl::half>();
    }
    return vb;
}

// H16/H32 own two/one whole 512-byte tiles. H64 neighbors each own
// half a tile, contiguous for K but interleaved by key pair for V.
template <bool WRITE_K, int W>
ESIMD_INLINE void store_chunk_to_slm(es::simd<uint32_t, W> rows[16], int tid, uint32_t base) {
    static_assert(W == 16 || W == 8 || W == 4);
    if constexpr (W == 4) {
        if constexpr (WRITE_K) {
            es::slm_block_store<uint32_t, 64>(base + tid * 256, transpose_vnni_k(rows));
        } else {
            const uint32_t off = base + (tid / 2) * 512 + (tid & 1) * 32;
            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                es::simd<sycl::half, 16> pair;
                pair.template select<8, 2>(0) = rows[2 * p].template bit_cast_view<sycl::half>();
                pair.template select<8, 2>(1) = rows[2 * p + 1].template bit_cast_view<sycl::half>();
                es::slm_block_store<sycl::half, 16>(off + p * 64, pair);
            }
        }
    } else {
        #pragma unroll
        for (int t = 0; t < W / 8; ++t) {
            const uint32_t off = base + (tid * (W / 8) + t) * 512;
            es::simd<uint32_t, 8> r[16];
            #pragma unroll
            for (int k = 0; k < 16; ++k) r[k] = rows[k].template select<8, 1>(t * 8);
            if constexpr (WRITE_K) {
                es::slm_block_store<uint32_t, 128>(off, transpose_vnni_k(r));
            } else {
                es::slm_block_store<sycl::half, 256>(off, pack_16x8_u32_to_vnni_v(r));
            }
        }
    }
}

// Wave-20Q. Clamped round-to-nearest-even FP16 store of 64 consecutive dims plus
// the two FP32 per-32 sums of the unclamped values, in PackF16SumKernel<false> /
// host_block_sum32 order: x[i] + x[i + 16], then adjacent pairs (2i, 2i + 1).
// Returns {sum(dims 0..31), sum(dims 32..63)}.
ESIMD_INLINE es::simd<float, 2> pack_hf_sum64(sycl::half* dst, es::simd<float, 64> v) {
    constexpr auto a4 = es::properties{es::alignment<4>};
    const es::simd<float, 64> c = es::min<float>(es::max<float>(v, -65504.0f), 65504.0f);
    es::block_store<sycl::half, 64>(dst, es::simd<sycl::half, 64>(c), a4);
    es::simd<float, 32> t;
    t.template select<16, 1>(0) = v.template select<16, 1>(0) + v.template select<16, 1>(16);
    t.template select<16, 1>(16) = v.template select<16, 1>(32) + v.template select<16, 1>(48);
    es::simd<float, 16> t16 = t.template select<16, 2>(0) + t.template select<16, 2>(1);
    es::simd<float, 8> t8 = t16.template select<8, 2>(0) + t16.template select<8, 2>(1);
    es::simd<float, 4> t4 = t8.template select<4, 2>(0) + t8.template select<4, 2>(1);
    return t4.template select<2, 2>(0) + t4.template select<2, 2>(1);
}

// PACK_HF_SX (H32_SPLIT_SLM and Wave-20Z 11..13): write [M, 32768] clamped FP16 and [M, 1024]
// FP32 per-32 sums instead of FP32, bit-identical to the FP32 epilogue followed
// by PackF16SumKernel<false>.
// FP4 (Wave-31, H32_SPLIT_SLM only): the compressed rows are dequantized to FP16 on their way into the K and V tiles;
// everything after the row loads is the FP16 kernel.
template <int H_GROUPS, bool SHARE_KV_SLM, bool Q_EXACT2, bool P_EXACT2, bool PACK_HF_SX = false, bool FP4 = false>
struct GroupedMlaDpasKernel {
    static constexpr bool kFp4 = FP4;
    static constexpr int RC = 8;
    static constexpr int D_SLICES = 8; // 8 * 64 = 512 dims
    static constexpr int BK = 16;
    static constexpr int H_PER_WG = H_GROUPS * RC;
    static constexpr int WG_THREADS = H_GROUPS * D_SLICES;
    static constexpr int WGs_PER_TOKEN = kHeads / H_PER_WG;
    static constexpr int ROW_DWORDS = kHeadDim / (2 * WG_THREADS);

    static constexpr uint32_t SLM_K_OFF = 0u;
    static constexpr uint32_t SLM_K_BYTES = 32u * 512u; // 16,384 B
    static constexpr uint32_t SLM_V_OFF = SHARE_KV_SLM ? SLM_K_OFF : SLM_K_BYTES;
    static constexpr uint32_t SLM_SCORE_OFF = SLM_V_OFF + SLM_K_BYTES;
    static constexpr uint32_t SLM_SCORE_BYTES = static_cast<uint32_t>(H_GROUPS) * 4096u;
    // H64_SPLIT_SLM: K + V + scores fill all 64 KiB, so P hi / P lo / alpha live in
    // the K tile (dead after the Q*K^T barrier, rewritten only after the end-of-tile
    // barrier) and the 16 tile-valid flags stay in a register.
    static constexpr bool ALIAS_P = (H_GROUPS == 8 && !SHARE_KV_SLM);
    static constexpr uint32_t SLM_PHI_OFF = ALIAS_P ? SLM_K_OFF : SLM_SCORE_OFF + SLM_SCORE_BYTES;
    static constexpr uint32_t SLM_PHI_BYTES = static_cast<uint32_t>(H_GROUPS) * 256u;
    static constexpr uint32_t SLM_PLO_OFF = SLM_PHI_OFF + SLM_PHI_BYTES;
    static constexpr uint32_t SLM_ALPHA_OFF = SLM_PLO_OFF + (P_EXACT2 ? SLM_PHI_BYTES : 0u);
    static constexpr uint32_t SLM_ALPHA_BYTES = static_cast<uint32_t>(H_GROUPS) * 32u;
    static constexpr uint32_t SLM_MASK_OFF = SLM_ALPHA_OFF + SLM_ALPHA_BYTES;
    static constexpr uint32_t SLM_MASK_BYTES = 64u; // 16 x int32_t valid flags
    static constexpr uint32_t SLM_TOTAL_BYTES =
        ALIAS_P ? (SLM_SCORE_OFF + SLM_SCORE_BYTES) : (SLM_MASK_OFF + SLM_MASK_BYTES);
    static_assert(!ALIAS_P || SLM_MASK_OFF <= SLM_K_OFF + SLM_K_BYTES, "aliased P / alpha must fit in SLM_K");
    static_assert(!ALIAS_P || SLM_TOTAL_BYTES == 65536u);

    static_assert(kHeads % H_PER_WG == 0, "kHeads must be divisible by H_PER_WG");
    static_assert(H_GROUPS == 2 || H_GROUPS == 4 || H_GROUPS == 8);
    static_assert(ROW_DWORDS * WG_THREADS * 2 == kHeadDim);
    static_assert(kHeadDim == 512 && kCompRowHalfs >= kHeadDim && kCompRowHalfs % 2 == 0);
    static_assert(SLM_TOTAL_BYTES <= 64u * 1024u, "MLA SLM budget exceeded");
    static_assert(!FP4 || (H_GROUPS == 4 && !SHARE_KV_SLM && Q_EXACT2 && P_EXACT2), "FP4 rows: H32_SPLIT_SLM only");

    const float* q_rot_dev;
    const float* attn_sinks_dev;
    const sycl::half* scratch_win_f16;
    detail::CompSrc<FP4> comp_rows;
    const int32_t* topk_sorted_dev;
    float* attn_derope_out_dev;
    int pos0;
    int prev;
    int ratio;
    int selected;
    float scale;
    detail::Rope rope;
    sycl::half* attn_out_hf_dev;
    float* attn_out_sx_dev;

    // Fused FP16 pack: H32 split Q2P2 / Q2P1 / Q1P1, H64 shared Q1P1 and H64 split Q2P2 only.
    static_assert(!PACK_HF_SX || (H_GROUPS == 4 && !SHARE_KV_SLM && (Q_EXACT2 || !P_EXACT2)) ||
                  (H_GROUPS == 8 && SHARE_KV_SLM && !Q_EXACT2 && !P_EXACT2) ||
                  (H_GROUPS == 8 && !SHARE_KV_SLM && Q_EXACT2 && P_EXACT2),
                  "fused FP16 pack is qualified on H32_SPLIT_SLM, H64_SPLIT_SLM and the Wave-20Z variants only");
    // Q1 per-head max exchange reuses the score area before the first tile.
    static_assert(H_GROUPS * 64u * 4u <= SLM_SCORE_BYTES);

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM_TOTAL_BYTES>();
        run<false>(it, 1, nullptr, nullptr);
    }

    // SPLITK (Wave-21A partial): WG group = (m * n_splits + split) * WGs_PER_TOKEN + h_wg
    // runs tiles [split * T / n_splits, (split + 1) * T / n_splits) and writes the
    // unnormalized accumulator plus (running max, running sum) to slot m * n_splits + split.
    // Only split 0 starts from the attention sink.
    // TREE (Wave-22E): token slot m is tree node m at depth d (DpasTreeWin); every per-token quantity (position,
    // visibility, window length, tile count, split range, row addresses, de-RoPE angle) is the one of row d of the
    // node's branch rollout. TREE = false is the linear kernel unchanged (d = m).
    template <bool SPLITK, bool TREE = false>
    ESIMD_INLINE void run(sycl::nd_item<2> it, int n_splits, float* part_o, float* part_ml,
                          DpasTreeWinT<FP4> tw = {}) const {
        using hf = sycl::half;
        constexpr auto a4 = es::properties{es::alignment<4>};

        const size_t group = it.get_group(0);
        const int tid = static_cast<int>(it.get_local_id(1));
        const int slot = static_cast<int>(group / WGs_PER_TOKEN);
        const int m = SPLITK ? slot / n_splits : slot;
        const int split = SPLITK ? slot % n_splits : 0;
        const int h_wg = group % WGs_PER_TOKEN;

        const int qg = tid >> 3;
        const int ds = tid & 7;
        const int h0 = h_wg * H_PER_WG + qg * RC;

        // Depth of this token in its (linear or tree) rollout, and the tree path packed 3 bits per depth.
        int d = m;
        uint32_t path = 0u;
        if constexpr (TREE) {
            d = static_cast<int>((tw.depths >> (4 * m)) & 15u);
            const uint32_t anc = static_cast<uint32_t>(tw.masks >> (8 * m)) & 0xffu;
            int n_path = 0;
            #pragma unroll
            for (int b = 0; b < kMaxTreeM; ++b) {
                if ((anc >> b) & 1u) {
                    path |= static_cast<uint32_t>(b) << (3 * n_path);
                    ++n_path;
                }
            }
        }
        (void)path;

        const int pos = pos0 + d;
        const int visible = ratio ? (pos + 1) / ratio : 0;
        const int len = (pos + 1 < kSwa) ? (pos + 1) : kSwa;
        const int hist = len - (d + 1);  // ring rows in the window (TREE only reads it)
        (void)hist;

        const sycl::half* raw_base = scratch_win_f16 + static_cast<size_t>(prev + d + 1 - len) * kHeadDim;
        const int32_t* topk_m = selected ? (topk_sorted_dev + static_cast<size_t>(m) * selected) : nullptr;
        const float* q_m = q_rot_dev + static_cast<size_t>(m) * kHeads * kHeadDim;

        // Preload Q[8 heads, 64 dims] per (qg, ds) in hi + lo FP16 for near-FP32 DPAS precision
        es::simd<hf, RC * 16> q_hi[4], q_lo[4];
        es::simd<float, RC * 16> acc[4];
        float head_scale = scale;
        if constexpr (Q_EXACT2) {
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                acc[dt] = 0.0f;
                const int d = ds * 64 + dt * 16;
                #pragma unroll
                for (int r = 0; r < RC; ++r) {
                    const float* q_ptr = q_m + static_cast<size_t>(h0 + r) * kHeadDim + d;
                    const es::simd<float, 16> qf = es::block_load<float, 16>(q_ptr, a4);
                    const es::simd<hf, 16> qh(qf);
                    q_hi[dt].template select<16, 1>(r * 16) = qh;
                    q_lo[dt].template select<16, 1>(r * 16) = es::simd<hf, 16>(qf - es::simd<float, 16>(qh));
                }
            }
        } else {
            head_scale = load_q1(q_m, h0, qg, ds, q_hi, acc);
        }

        // Thread ds in Q-group qg owns softmax state for head h0 + ds (1-to-1)
        const float sink = attn_sinks_dev[h0 + ds];
        float my_m_run = sink;
        float my_l_run = ((std::bit_cast<uint32_t>(sink) & 0x7f800000u) != 0x7f800000u) ? 1.0f : 0.0f;
        if constexpr (SPLITK) {
            if (split != 0) {
                my_m_run = -std::numeric_limits<float>::infinity();
                my_l_run = 0.0f;
            }
        }

        const int n_raw_tiles = (len + BK - 1) / BK;
        const int n_comp_tiles = (selected + BK - 1) / BK;
        const int total_tiles = n_raw_tiles + n_comp_tiles;
        const int t_begin = SPLITK ? (split * total_tiles) / n_splits : 0;
        const int t_end = SPLITK ? ((split + 1) * total_tiles) / n_splits : total_tiles;

        for (int t_idx = t_begin; t_idx < t_end; ++t_idx) {
            const bool is_raw = (t_idx < n_raw_tiles);
            const int tile_base = is_raw ? (t_idx * BK) : ((t_idx - n_raw_tiles) * BK);

            // Compute row addresses & validity once for all 16 keys of this tile
            int32_t valid_flag[16];
            const uint32_t* row_ptrs[16];
            es::simd<int32_t, 16> comp_ids;   // FP4: the rows of a compressed tile
            if (is_raw) {
                const int n_rem = len - tile_base;
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    if (k < n_rem) {
                        valid_flag[k] = 1;
                        if constexpr (TREE) {
                            const int j = tile_base + k;
                            const int srow = (j < hist) ? (prev - hist + j)
                                                        : (prev + static_cast<int>((path >> (3 * (j - hist))) & 7u));
                            row_ptrs[k] = reinterpret_cast<const uint32_t*>(
                                scratch_win_f16 + static_cast<size_t>(srow) * kHeadDim);
                        } else {
                            row_ptrs[k] = reinterpret_cast<const uint32_t*>(
                                raw_base + static_cast<size_t>(tile_base + k) * kHeadDim);
                        }
                    } else {
                        valid_flag[k] = 0;
                        row_ptrs[k] = nullptr;
                    }
                }
            } else {
                es::simd<int32_t, 16> ids(-1);
                if (tile_base + 16 <= selected) {
                    ids = es::block_load<int32_t, 16>(topk_m + tile_base, a4);
                } else {
                    const int n_rem = selected - tile_base;
                    for (int k = 0; k < n_rem; ++k) ids[k] = topk_m[tile_base + k];
                }
                // All work-items see the same IDs, including -1 tail padding.
                // Skip uniformly before touching SLM or entering any tile barrier.
                if constexpr (H_GROUPS > 2) {
                    if (!((ids >= 0) & (ids < visible)).any()) continue;
                }
                if constexpr (FP4) comp_ids = ids;
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const int32_t id = ids[k];
                    if (id >= 0 && id < visible) {
                        valid_flag[k] = 1;
                        if constexpr (FP4) {
                            row_ptrs[k] = nullptr;
                        } else if constexpr (TREE) {
                            // id < visible keeps the ancestor depth id * ratio + ratio - 1 - pos0 <= d.
                            const sycl::half* row = (tw.tree_comp && id >= tw.base_comp)
                                ? tw.tree_comp + static_cast<size_t>(
                                      (path >> (3 * (id * ratio + ratio - 1 - pos0))) & 7u) * kCompRowHalfs
                                : comp_rows + static_cast<size_t>(id) * kCompRowHalfs;
                            row_ptrs[k] = reinterpret_cast<const uint32_t*>(row);
                        } else {
                            row_ptrs[k] = reinterpret_cast<const uint32_t*>(
                                comp_rows + static_cast<size_t>(id) * kCompRowHalfs);
                        }
                    } else {
                        valid_flag[k] = 0;
                        row_ptrs[k] = nullptr;
                    }
                }
            }

            es::simd<int32_t, 16> tile_vmask;
            if constexpr (ALIAS_P) {
                #pragma unroll
                for (int k = 0; k < 16; ++k) tile_vmask[k] = valid_flag[k];
            } else if (tid == 0) {
                es::simd<int32_t, 16> vmask;
                #pragma unroll
                for (int k = 0; k < 16; ++k) vmask[k] = valid_flag[k];
                es::slm_block_store<int32_t, 16>(SLM_MASK_OFF, vmask);
            }

            // 1. Each thread loads 32, 16 or 8 dimensions once for both K and V.
            es::simd<uint32_t, ROW_DWORDS> r_wide[16];
            const int d_u32 = tid * ROW_DWORDS;
            const auto load_rows = [&]() SYCL_ESIMD_FUNCTION {
                #pragma unroll
                for (int k = 0; k < 16; ++k) {
                    r_wide[k] = row_ptrs[k]
                        ? es::block_load<uint32_t, ROW_DWORDS>(row_ptrs[k] + d_u32, a4)
                        : es::simd<uint32_t, ROW_DWORDS>(0u);
                }
            };
            if constexpr (FP4) {
                if (is_raw) load_rows();
                else load_fp4_rows<TREE>(comp_ids, visible, path, tw, tid, r_wide);
            } else load_rows();
            store_chunk_to_slm<true>(r_wide, tid, SLM_K_OFF);
            es::barrier();
            // In split mode this barrier also retires the previous tile's V reads.
            // Publish V alongside scores so the loaded rows die before DPAS.
            if constexpr (!SHARE_KV_SLM) store_chunk_to_slm<false>(r_wide, tid, SLM_V_OFF);

            // 2. Q * K^T via xmx::dpas<8, 8, float>
            {
                es::simd<float, RC * 16> sc = 0.0f;
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    const int tile = ds * 4 + dt;
                    const es::simd<hf, 256> kb = es::slm_block_load<hf, 256>(
                        SLM_K_OFF + static_cast<uint32_t>(tile * 512));
                    sc = xmx::dpas<8, RC, float>(sc, kb, q_hi[dt]);
                    if constexpr (Q_EXACT2) sc = xmx::dpas<8, RC, float>(sc, kb, q_lo[dt]);
                }
                #pragma unroll
                for (int r = 0; r < RC; ++r) {
                    const uint32_t off = SLM_SCORE_OFF +
                        static_cast<uint32_t>(((qg * RC + r) * D_SLICES + ds) * 16 * 4);
                    es::slm_block_store<float, 16>(off, sc.template select<16, 1>(r * 16));
                }
            }
            es::barrier();

            // 3. Shared mode can overwrite K now. Update the online softmax.
            if constexpr (SHARE_KV_SLM) store_chunk_to_slm<false>(r_wide, tid, SLM_V_OFF);

            {
                es::simd<float, 16> s_vec = 0.0f;
                const uint32_t s_base = SLM_SCORE_OFF +
                    static_cast<uint32_t>((qg * RC + ds) * D_SLICES * 16 * 4);
                #pragma unroll
                for (int d_it = 0; d_it < D_SLICES; ++d_it) {
                    s_vec += es::slm_block_load<float, 16>(s_base + static_cast<uint32_t>(d_it * 16 * 4));
                }
                s_vec *= head_scale;

                es::simd<int32_t, 16> vmask;
                if constexpr (ALIAS_P) vmask = tile_vmask;
                else vmask = es::slm_block_load<int32_t, 16>(SLM_MASK_OFF);
                const bool any_valid = (vmask != 0).any();
                es::simd<hf, 16> p_hi_row(hf(0.0f));
                es::simd<hf, 16> p_lo_row(hf(0.0f));
                float alpha = 1.0f;

                // A fully masked tile leaves the running max, sum and accumulator unchanged.
                if (any_valid) {
                    s_vec.merge(-std::numeric_limits<float>::infinity(), vmask == 0);
                    const float block_max = es::hmax<float>(s_vec);
                    const float new_max = (block_max > my_m_run) ? block_max : my_m_run;
                    alpha = (my_l_run > 0.0f)
                        ? ((my_m_run == new_max) ? 1.0f : sycl::exp(my_m_run - new_max))
                        : 0.0f;
                    es::simd<float, 16> diff = s_vec - new_max;
                    diff.merge(-88.0f, vmask == 0);
                    es::simd<float, 16> p_vec = es::exp(diff);
                    p_vec.merge(0.0f, vmask == 0);
                    my_l_run = my_l_run * alpha + es::reduce<float>(p_vec, std::plus<>{});
                    my_m_run = new_max;
                    p_hi_row = es::simd<hf, 16>(p_vec);
                    if constexpr (P_EXACT2) {
                        p_lo_row = es::simd<hf, 16>(p_vec - es::simd<float, 16>(p_hi_row));
                    }
                }
                es::slm_block_store<hf, 16>(SLM_PHI_OFF + static_cast<uint32_t>((qg * RC + ds) * 32), p_hi_row);
                if constexpr (P_EXACT2) {
                    es::slm_block_store<hf, 16>(SLM_PLO_OFF + static_cast<uint32_t>((qg * RC + ds) * 32), p_lo_row);
                }
                es::slm_scalar_store<float>(SLM_ALPHA_OFF + static_cast<uint32_t>((qg * RC + ds) * 4), alpha);
            }
            es::barrier();

            // 4. P * V via xmx::dpas<8, 8, float>
            {
                const es::simd<float, 8> alphas = es::slm_block_load<float, 8>(
                    SLM_ALPHA_OFF + static_cast<uint32_t>(qg * 32));
                const es::simd<hf, RC * 16> p_hi = es::slm_block_load<hf, RC * 16>(
                    SLM_PHI_OFF + static_cast<uint32_t>(qg * 256));
                es::simd<hf, RC * 16> p_lo;
                if constexpr (P_EXACT2) {
                    p_lo = es::slm_block_load<hf, RC * 16>(SLM_PLO_OFF + static_cast<uint32_t>(qg * 256));
                }

                #pragma unroll
                for (int r = 0; r < RC; ++r) {
                    const float a = alphas[r];
                    if (a != 1.0f) {
                        #pragma unroll
                        for (int dt = 0; dt < 4; ++dt) acc[dt].template select<16, 1>(r * 16) *= a;
                    }
                }

                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    const int tile = ds * 4 + dt;
                    const es::simd<hf, 256> vb = es::slm_block_load<hf, 256>(
                        SLM_V_OFF + static_cast<uint32_t>(tile * 512));
                    acc[dt] = xmx::dpas<8, RC, float>(acc[dt], vb, p_hi);
                    if constexpr (P_EXACT2) acc[dt] = xmx::dpas<8, RC, float>(acc[dt], vb, p_lo);
                }
            }
            // Split mode can start the next K and mask writes while P*V finishes,
            // except H64 split, whose P / alpha staging lives in the next K tile.
            if constexpr (SHARE_KV_SLM || ALIAS_P) es::barrier();
        }
        if constexpr (SPLITK) {
            // Unnormalized partial: heads h0..h0+7, dims ds*64..+63; thread ds owns
            // (m, l) of head h0 + ds. No SLM writes follow, so no barrier.
            float* po = part_o + static_cast<size_t>(slot) * kHeads * kHeadDim;
            #pragma unroll
            for (int r = 0; r < RC; ++r) {
                float* dst = po + static_cast<size_t>(h0 + r) * kHeadDim + ds * 64;
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt)
                    es::block_store<float, 16>(dst + dt * 16, acc[dt].template select<16, 1>(r * 16), a4);
            }
            float* pml = part_ml + (static_cast<size_t>(slot) * kHeads + h0 + ds) * 2;
            pml[0] = my_m_run;
            pml[1] = my_l_run;
            return;
        }
        // Protect the final alpha reads before writing normalization factors
        // (H64 split already ended every tile on a barrier).
        if constexpr (!SHARE_KV_SLM && !ALIAS_P) es::barrier();

        // 5. Epilogue: normalize + fused inverse YaRN RoPE on ds == 7 (dims 448..511)
        const float inv_l = (my_l_run > 0.0f) ? (1.0f / my_l_run) : 0.0f;
        es::slm_scalar_store<float>(SLM_ALPHA_OFF + static_cast<uint32_t>((qg * RC + ds) * 4), inv_l);
        es::barrier();

        const es::simd<float, 8> invs = es::slm_block_load<float, 8>(
            SLM_ALPHA_OFF + static_cast<uint32_t>(qg * 32));
        if constexpr (PACK_HF_SX) {
            store_packed(m, pos, h0, ds, invs, acc);
            return;
        } else {
        float* out_m = attn_derope_out_dev + static_cast<size_t>(m) * kHeads * kHeadDim;

        if (ds < 7) {
            #pragma unroll
            for (int r = 0; r < RC; ++r) {
                const float inv = invs[r];
                float* out_h = out_m + static_cast<size_t>(h0 + r) * kHeadDim + ds * 64;
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    es::block_store<float, 16>(out_h + dt * 16, acc[dt].template select<16, 1>(r * 16) * inv, a4);
                }
            }
        } else {
            // Compute 32 inverse-RoPE angles once for this token
            es::simd<float, 32> c32, neg_s32;
            float theta = static_cast<float>(pos);
            for (int p = 0; p < 32; ++p) {
                float a = theta;
                if (rope.yarn) {
                    const float y = (static_cast<float>(p) - rope.low) / (rope.high - rope.low);
                    const float ramp = 1.0f - (y < 0.0f ? 0.0f : (y > 1.0f ? 1.0f : y));
                    a = (theta * (1.0f / 16.0f)) * (1.0f - ramp) + theta * ramp;
                }
                c32[p] = sycl::cos(a) * rope.magnitude;
                neg_s32[p] = -sycl::sin(a) * rope.magnitude;
                theta *= rope.theta_step;
            }

            #pragma unroll
            for (int r = 0; r < RC; ++r) {
                const float inv = invs[r];
                float* out_h = out_m + static_cast<size_t>(h0 + r) * kHeadDim + 448;
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    es::simd<float, 16> v = acc[dt].template select<16, 1>(r * 16) * inv;
                    const es::simd<float, 8> c8 = c32.template select<8, 1>(dt * 8);
                    const es::simd<float, 8> s8 = neg_s32.template select<8, 1>(dt * 8);
                    const es::simd<float, 8> x = v.template select<8, 2>(0);
                    const es::simd<float, 8> y = v.template select<8, 2>(1);
                    v.template select<8, 2>(0) = x * c8 - y * s8;
                    v.template select<8, 2>(1) = x * s8 + y * c8;
                    es::block_store<float, 16>(out_h + dt * 16, v, a4);
                }
            }
        }
        }
    }

    // The 16 dims of this thread for the compressed rows ids[0..15]; a row outside [0, visible) gives zeros.
    template <bool TREE>
    ESIMD_INLINE void load_fp4_rows(es::simd<int32_t, 16> ids, int visible, uint32_t path, const DpasTreeWinT<FP4>& tw,
                                    int tid, es::simd<uint32_t, ROW_DWORDS> (&rows)[16]) const {
#ifdef B70_XE_LPG   // no caller: caches refuse FP4 there
        (void)ids; (void)visible; (void)path; (void)tw; (void)tid; (void)rows;
#else
        namespace kf = dsv41_kv_fp4;
        const es::simd_mask<16> ok = (ids >= 0) & (ids < visible);
        ids.merge(es::simd<int32_t, 16>(0), ids < 0);
        const es::simd<uint64_t, 16> id64 = es::convert<uint64_t>(ids);
        es::simd<uint64_t, 16> data_off = id64 * uint64_t(kf::kCompDataBytes);
        es::simd<uint64_t, 16> scale_off = id64 * uint64_t(kf::kCompScaleBytes);
        if constexpr (TREE) {
            if (tw.tree_comp.data) {
                // The tree slab, as (wrapping) offsets from the committed one.
                const es::simd_mask<16> in_tree = ids >= tw.base_comp;
                const es::simd<uint32_t, 16> shift = es::simd<uint32_t, 16>((ids * ratio + (ratio - 1 - pos0)) * 3) & 31u;
                const es::simd<uint32_t, 16> node = (es::simd<uint32_t, 16>(path) >> shift) & 7u;
                const es::simd<uint64_t, 16> node64 = es::convert<uint64_t>(node);
                const uint64_t d_delta = reinterpret_cast<uint64_t>(tw.tree_comp.data) - reinterpret_cast<uint64_t>(comp_rows.data);
                const uint64_t s_delta = reinterpret_cast<uint64_t>(tw.tree_comp.scale) - reinterpret_cast<uint64_t>(comp_rows.scale);
                data_off.merge(node64 * uint64_t(kf::kCompDataBytes) + d_delta, in_tree);
                scale_off.merge(node64 * uint64_t(kf::kCompScaleBytes) + s_delta, in_tree);
            }
        }
        kf::load_comp_rows16(comp_rows.data, comp_rows.scale, data_off, scale_off, ok, tid, rows);
#endif
    }

    // Q1: one FP16 operand per Q element. Each head r is scaled by an exact
    // 2^-e_r (e_r from the head's max |q| over all 512 dims, reduced across the
    // 8 D_SLICES through the score area) before rounding, so FP16 subnormals and
    // overflow are avoided; thread ds returns scale * 2^e_ds for its own head.
    ESIMD_INLINE float load_q1(const float* q_m, int h0, int qg, int ds, es::simd<sycl::half, RC * 16> (&q_hi)[4],
                               es::simd<float, RC * 16> (&acc)[4]) const {
        constexpr auto a4 = es::properties{es::alignment<4>};
        es::simd<float, RC * 16> qf[4];
        es::simd<uint32_t, RC * 16> mx(0u);
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            acc[dt] = 0.0f;
            #pragma unroll
            for (int r = 0; r < RC; ++r) {
                qf[dt].template select<16, 1>(r * 16) = es::block_load<float, 16>(
                    q_m + static_cast<size_t>(h0 + r) * kHeadDim + ds * 64 + dt * 16, a4);
            }
            const es::simd<uint32_t, RC * 16> bits =
                qf[dt].template bit_cast_view<uint32_t>() & 0x7fffffffu;
            mx = es::max<uint32_t>(mx, bits);
        }
        // Lanes r * 16 + j -> r.
        using U64 = es::simd<uint32_t, 64>;
        using U32 = es::simd<uint32_t, 32>;
        using U16 = es::simd<uint32_t, 16>;
        using U8 = es::simd<uint32_t, RC>;
        U64 m64 = es::max<uint32_t>(U64(mx.template select<64, 2>(0)), U64(mx.template select<64, 2>(1)));
        U32 m32 = es::max<uint32_t>(U32(m64.template select<32, 2>(0)), U32(m64.template select<32, 2>(1)));
        U16 m16 = es::max<uint32_t>(U16(m32.template select<16, 2>(0)), U16(m32.template select<16, 2>(1)));
        const U8 m8 = es::max<uint32_t>(U8(m16.template select<8, 2>(0)), U8(m16.template select<8, 2>(1)));
        es::slm_block_store<uint32_t, RC>(SLM_SCORE_OFF + static_cast<uint32_t>((qg * D_SLICES + ds) * RC * 4), m8);
        es::barrier();
        es::simd<uint32_t, D_SLICES * RC> all =
            es::slm_block_load<uint32_t, D_SLICES * RC>(SLM_SCORE_OFF + static_cast<uint32_t>(qg * D_SLICES * RC * 4));
        U8 g = all.template select<RC, 1>(0);
        #pragma unroll
        for (int s = 1; s < D_SLICES; ++s) g = es::max<uint32_t>(g, U8(all.template select<RC, 1>(s * RC)));
        // Vector form of q1_head_exponent: clamp(exp_field - 141, -114, 126), 0 for zero.
        es::simd<int32_t, RC> e = es::simd<int32_t, RC>(g >> 23) - 141;
        e = es::max<int32_t>(es::min<int32_t>(e, 126), -114);
        e.merge(es::simd<int32_t, RC>(0), g == 0u);
        // 2^-e and 2^e as FP32 bit patterns; both exponent fields stay in [1, 254].
        U8 down_bits = U8((127 - e) << 23);
        U8 up_bits = U8((127 + e) << 23);
        const es::simd<float, RC> down = down_bits.template bit_cast_view<float>();
        const es::simd<float, RC> up = up_bits.template bit_cast_view<float>();
        #pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            #pragma unroll
            for (int r = 0; r < RC; ++r) {
                q_hi[dt].template select<16, 1>(r * 16) =
                    es::simd<sycl::half, 16>(qf[dt].template select<16, 1>(r * 16) * down[r]);
            }
        }
        return scale * up[ds];
    }

    // Same arithmetic as the FP32 epilogue above (normalize, then inverse RoPE on
    // dims 448..511), gathered per head into 64 dims before pack_hf_sum64.
    ESIMD_INLINE void store_packed(int m, int pos, int h0, int ds, const es::simd<float, 8>& invs,
                                   es::simd<float, RC * 16> (&acc)[4]) const {
        constexpr int kBlocksPerToken = kHeads * kHeadDim / 32;
        sycl::half* hf_m = attn_out_hf_dev + static_cast<size_t>(m) * kHeads * kHeadDim;
        es::simd<float, 2 * RC> sums;
        if (ds < 7) {
            #pragma unroll
            for (int r = 0; r < RC; ++r) {
                const float inv = invs[r];
                es::simd<float, 64> v;
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    v.template select<16, 1>(dt * 16) = acc[dt].template select<16, 1>(r * 16) * inv;
                }
                sums.template select<2, 1>(2 * r) =
                    pack_hf_sum64(hf_m + static_cast<size_t>(h0 + r) * kHeadDim + ds * 64, v);
            }
        } else {
            es::simd<float, 32> c32, neg_s32;
            float theta = static_cast<float>(pos);
            for (int p = 0; p < 32; ++p) {
                float a = theta;
                if (rope.yarn) {
                    const float y = (static_cast<float>(p) - rope.low) / (rope.high - rope.low);
                    const float ramp = 1.0f - (y < 0.0f ? 0.0f : (y > 1.0f ? 1.0f : y));
                    a = (theta * (1.0f / 16.0f)) * (1.0f - ramp) + theta * ramp;
                }
                c32[p] = sycl::cos(a) * rope.magnitude;
                neg_s32[p] = -sycl::sin(a) * rope.magnitude;
                theta *= rope.theta_step;
            }

            #pragma unroll
            for (int r = 0; r < RC; ++r) {
                const float inv = invs[r];
                es::simd<float, 64> v64;
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt) {
                    es::simd<float, 16> v = acc[dt].template select<16, 1>(r * 16) * inv;
                    const es::simd<float, 8> c8 = c32.template select<8, 1>(dt * 8);
                    const es::simd<float, 8> s8 = neg_s32.template select<8, 1>(dt * 8);
                    const es::simd<float, 8> x = v.template select<8, 2>(0);
                    const es::simd<float, 8> y = v.template select<8, 2>(1);
                    v.template select<8, 2>(0) = x * c8 - y * s8;
                    v.template select<8, 2>(1) = x * s8 + y * c8;
                    v64.template select<16, 1>(dt * 16) = v;
                }
                sums.template select<2, 1>(2 * r) =
                    pack_hf_sum64(hf_m + static_cast<size_t>(h0 + r) * kHeadDim + 448, v64);
            }
        }
        // Head h0 + r owns sums [16 * (h0 + r) + 2 * ds, + 1]: one scatter per thread.
        const es::simd<uint32_t, 2 * RC> lane(0u, 1u);
        const es::simd<uint32_t, 2 * RC> byte_off = (lane >> 1) * (16u * 4u) + (lane & 1u) * 4u;
        float* sx = attn_out_sx_dev + static_cast<size_t>(m) * kBlocksPerToken +
                    static_cast<size_t>(h0) * 16 + static_cast<size_t>(ds) * 2;
        es::scatter<float, 2 * RC>(sx, byte_off, sums);
    }
};

// Wave-21A split-K flash decoding, partial pass: H32_SPLIT_SLM (exact Q2P2) math over
// one contiguous tile range per (token, split, 32-head group).
template <bool FP4 = false>
struct MlaSplitKPartialKernelT {
    using Base = GroupedMlaDpasKernel<4, false, true, true, false, FP4>;
    Base base;
    float* partial_o;   // [slot, kHeads, kHeadDim] unnormalized
    float* partial_ml;  // [slot, kHeads, 2] (running max, running sum)
    int n_splits;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<Base::SLM_TOTAL_BYTES>();
        base.template run<true>(it, n_splits, partial_o, partial_ml);
    }
};

using MlaSplitKPartialKernel = MlaSplitKPartialKernelT<>;

// Merge pass: one thread per (token, head, 64-dim slice). Splits merge in index
// order 0..S-1; empty splits (l == 0, m == -inf) are skipped, an all-empty head
// writes 0 like the whole-token kernel. Normalize, inverse YaRN RoPE on dims
// 448..511, then FP32 or the fused FP16 + per-32 sum pack (pack_hf_sum64).
template <bool PACK_HF_SX>
struct MlaSplitKMergeKernel {
    static constexpr int WG_THREADS = 64;
    static constexpr int D_SLICES = kHeadDim / 64;
    const float* partial_o;
    const float* partial_ml;
    float* attn_derope_out_dev;
    sycl::half* attn_out_hf_dev;
    float* attn_out_sx_dev;
    int pos0;
    int n_splits;
    detail::Rope rope;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>
        };
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { run<false>(it, 0u); }

    // TREE (Wave-22E): token m is tree node m at pos0 + depths[4m..4m+3]; TREE = false is the linear merge.
    template <bool TREE>
    ESIMD_INLINE void run(sycl::nd_item<1> it, uint32_t depths) const {
        constexpr auto a4 = es::properties{es::alignment<4>};
        const size_t gid = it.get_global_linear_id();
        const int ds = static_cast<int>(gid % D_SLICES);
        const int h = static_cast<int>((gid / D_SLICES) % kHeads);
        const int m = static_cast<int>(gid / (D_SLICES * kHeads));
        const int pos = TREE ? pos0 + static_cast<int>((depths >> (4 * m)) & 15u) : pos0 + m;

        float mg = -std::numeric_limits<float>::infinity();
        for (int s = 0; s < n_splits; ++s) {
            const size_t i = ((static_cast<size_t>(m) * n_splits + s) * kHeads + h) * 2;
            const float ms = partial_ml[i], ls = partial_ml[i + 1];
            if (ls > 0.0f && ms > mg) mg = ms;
        }
        es::simd<float, 64> o = 0.0f;
        float lg = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            const size_t slot = static_cast<size_t>(m) * n_splits + s;
            const float ms = partial_ml[(slot * kHeads + h) * 2], ls = partial_ml[(slot * kHeads + h) * 2 + 1];
            if (ls > 0.0f) {
                const float w = (ms == mg) ? 1.0f : sycl::exp(ms - mg);
                const float* src = partial_o + (slot * kHeads + h) * kHeadDim + ds * 64;
                es::simd<float, 64> a;
                #pragma unroll
                for (int dt = 0; dt < 4; ++dt)
                    a.template select<16, 1>(dt * 16) = es::block_load<float, 16>(src + dt * 16, a4);
                o += a * w;
                lg += ls * w;
            }
        }
        const float inv = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
        es::simd<float, 64> v = o * inv;
        if (ds == D_SLICES - 1) {
            es::simd<float, 32> c32, neg_s32;
            float theta = static_cast<float>(pos);
            for (int p = 0; p < 32; ++p) {
                float a = theta;
                if (rope.yarn) {
                    const float y = (static_cast<float>(p) - rope.low) / (rope.high - rope.low);
                    const float ramp = 1.0f - (y < 0.0f ? 0.0f : (y > 1.0f ? 1.0f : y));
                    a = (theta * (1.0f / 16.0f)) * (1.0f - ramp) + theta * ramp;
                }
                c32[p] = sycl::cos(a) * rope.magnitude;
                neg_s32[p] = -sycl::sin(a) * rope.magnitude;
                theta *= rope.theta_step;
            }
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt) {
                es::simd<float, 16> u = v.template select<16, 1>(dt * 16);
                const es::simd<float, 8> c8 = c32.template select<8, 1>(dt * 8);
                const es::simd<float, 8> s8 = neg_s32.template select<8, 1>(dt * 8);
                const es::simd<float, 8> x = u.template select<8, 2>(0);
                const es::simd<float, 8> y = u.template select<8, 2>(1);
                u.template select<8, 2>(0) = x * c8 - y * s8;
                u.template select<8, 2>(1) = x * s8 + y * c8;
                v.template select<16, 1>(dt * 16) = u;
            }
        }
        const size_t off = (static_cast<size_t>(m) * kHeads + h) * kHeadDim + ds * 64;
        if constexpr (PACK_HF_SX) {
            const es::simd<float, 2> sums = pack_hf_sum64(attn_out_hf_dev + off, v);
            const es::simd<uint32_t, 2> byte_off(0u, 4u);
            es::scatter<float, 2>(attn_out_sx_dev + off / 32, byte_off, sums);
        } else {
            #pragma unroll
            for (int dt = 0; dt < 4; ++dt)
                es::block_store<float, 16>(attn_derope_out_dev + off + dt * 16, v.template select<16, 1>(dt * 16), a4);
        }
    }
};

// ---- Wave-22E tree verify kernels (DSpark DDTree, M <= 8) -----------------------------------------------------------
inline auto tree_dpas_props() {
    return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
}

// Whole-node kernel: GroupedMlaDpasKernel's arithmetic over each node's branch window (DpasTreeWin).
template <int H_GROUPS, bool SHARE_KV_SLM, bool Q_EXACT2, bool P_EXACT2, bool PACK_HF_SX = false, bool FP4 = false>
struct GroupedMlaTreeDpasKernel {
    using Base = GroupedMlaDpasKernel<H_GROUPS, SHARE_KV_SLM, Q_EXACT2, P_EXACT2, PACK_HF_SX, FP4>;
    Base base;
    DpasTreeWinT<FP4> tw;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return tree_dpas_props(); }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<Base::SLM_TOTAL_BYTES>();
        base.template run<false, true>(it, 1, nullptr, nullptr, tw);
    }
};

// Split-K partial pass over each node's branch window (H32_SPLIT_SLM, exact Q2P2), slot m * n_splits + split.
template <bool FP4 = false>
struct MlaSplitKTreePartialKernelT {
    using Base = GroupedMlaDpasKernel<4, false, true, true, false, FP4>;
    Base base;
    float* partial_o;
    float* partial_ml;
    int n_splits;
    DpasTreeWinT<FP4> tw;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return tree_dpas_props(); }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<Base::SLM_TOTAL_BYTES>();
        base.template run<true, true>(it, n_splits, partial_o, partial_ml, tw);
    }
};

using MlaSplitKTreePartialKernel = MlaSplitKTreePartialKernelT<>;

// Split-K merge with node m de-RoPEd at pos0 + depth[m].
template <bool PACK_HF_SX>
struct MlaSplitKTreeMergeKernel {
    MlaSplitKMergeKernel<PACK_HF_SX> base;
    uint32_t depths;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return tree_dpas_props(); }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL { base.template run<true>(it, depths); }
};

} // namespace dpas_detail

// Wave-21A split-K partials: kSplitKMaxSlots (token, split) slots of 64 heads x 512
// unnormalized FP32 dims plus (max, sum) per head: 8 MiB + 32 KiB. Explicit
// allocate / free like RawWindowCache.
struct MlaSplitKScratch {
    static constexpr int kMaxSplitSlots = dpas_detail::kSplitKMaxSlots;
    static constexpr size_t kPartialOFloats = size_t(kMaxSplitSlots) * kHeads * kHeadDim;
    static constexpr size_t kPartialMLFloats = size_t(kMaxSplitSlots) * kHeads * 2;
    float* d_partial_o = nullptr;
    float* d_partial_ml = nullptr;
    size_t vram_bytes = 0;

    void allocate(sycl::queue& q) {
        detail::ordered(q);
        detail::require(!d_partial_o && !d_partial_ml && !vram_bytes, "DSV41 split-K scratch already allocated");
        d_partial_o = sycl::aligned_alloc_device<float>(64, kPartialOFloats, q);
        d_partial_ml = sycl::aligned_alloc_device<float>(64, kPartialMLFloats, q);
        if (!d_partial_o || !d_partial_ml) { free(q); throw std::bad_alloc(); }
        vram_bytes = (kPartialOFloats + kPartialMLFloats) * sizeof(float);
    }
    void free(sycl::queue& q) noexcept {
        try {
            q.wait();
            if (d_partial_o) sycl::free(d_partial_o, q);
            if (d_partial_ml) sycl::free(d_partial_ml, q);
        } catch (...) {}
        d_partial_o = nullptr;
        d_partial_ml = nullptr;
        vram_bytes = 0;
    }
};

// FP4 compressed rows always take H32_SPLIT_SLM, whatever the variant: at least as exact, and split-K as for that variant.
inline void attend_and_update_window_dpas(
    sycl::queue& q, RawWindowCache& raw_cache, const float* q_rot_dev, const float* kv_rot_dev,
    const float* attn_sinks_dev, const CompRows& comp_rows, const int32_t* topk_sorted_dev,
    int k_sel, int pos0, int M, int ratio, sycl::half* scratch_win_f16, float* attn_derope_out_dev,
    MlaDpasVariant variant = MlaDpasVariant::H16_SHARED_SLM,
    sycl::half* attn_out_hf_dev = nullptr, float* attn_out_sx_dev = nullptr,
    MlaSplitKScratch* splitk_ws = nullptr, bool enable_splitk = false) {
    detail::ordered(q);
    variant = dpas_detail::resolve_variant(variant, M);
    const bool fp4 = comp_rows.is_fp4();
#ifdef B70_XE_LPG
    detail::require(!fp4, "DSV41 FP4 KV is not supported on Xe-LPG");
#endif
    if (fp4) variant = MlaDpasVariant::H32_SPLIT_SLM;
    const int end = detail::end_pos(pos0, M);
    detail::require(ratio >= 0 && ratio <= 2 && k_sel >= 0 && k_sel <= kTopK,
                    "DSV41 invalid attention arguments");
    // Exactly one output: FP32 attn_derope_out_dev, or the fused (FP16, per-32 sum)
    // pair that the Q5_K wo_a prefill consumes (H32_SPLIT_SLM or Wave-20Z fused-pack variants).
    const bool pack = attn_out_hf_dev || attn_out_sx_dev;
    detail::require(bool(attn_out_hf_dev) == bool(attn_out_sx_dev),
                    "DSV41 MLA fused pack needs both FP16 output and sums");
    detail::require(pack != bool(attn_derope_out_dev),
                    "DSV41 MLA DPAS needs exactly one of FP32 output or fused FP16 output");
    detail::require(!pack || dpas_detail::supports_fused_pack(variant),
                    "DSV41 MLA fused FP16 pack requires H32_SPLIT_SLM, H64_SPLIT_SLM or a Wave-20Z H32 split / H64 Q1P1 variant");
    const auto aligned64 = [](const void* p) { return reinterpret_cast<uintptr_t>(p) % 64 == 0; };
    detail::require(!pack || (aligned64(attn_out_hf_dev) && aligned64(attn_out_sx_dev)),
                    "DSV41 MLA fused FP16 pack requires 64-byte aligned outputs");
    const int selected = ratio ? k_sel : 0;
    const int n_comp = selected ? end / ratio : 0;
    const size_t n = size_t(M) * kHeads * kHeadDim;
    // Wave-21A split-K: M <= 16 and >= 16 tiles on the first token, exact Q2P2
    // requests only. Otherwise the whole-token kernel below runs unchanged.
    detail::require(!enable_splitk || (splitk_ws && splitk_ws->d_partial_o && splitk_ws->d_partial_ml),
                    "DSV41 MLA split-K needs an allocated MlaSplitKScratch");
    const int n_splits = (enable_splitk && dpas_detail::is_exact_q2p2(variant))
        ? dpas_detail::splitk_splits(M, dpas_detail::mla_total_tiles(pos0, selected)) : 0;
    detail::require(M * n_splits <= MlaSplitKScratch::kMaxSplitSlots, "DSV41 MLA split-K slots exceeded");
    const size_t split_o_n = n_splits ? size_t(M) * size_t(n_splits) * kHeads * kHeadDim : 0;
    const size_t split_ml_n = n_splits ? size_t(M) * size_t(n_splits) * kHeads * 2 : 0;
    auto* ring = raw_cache.ring_f16;
    detail::check_buffers({{ring, kSwa * kHeadDim}, {scratch_win_f16, (size_t(M) + kSwa) * kHeadDim},
                           {attn_derope_out_dev, pack ? 0 : n}, {attn_out_hf_dev, pack ? n : 0},
                           {attn_out_sx_dev, pack ? n / 32 : 0},
                           {splitk_ws ? splitk_ws->d_partial_o : nullptr, split_o_n},
                           {splitk_ws ? splitk_ws->d_partial_ml : nullptr, split_ml_n}},
                          {{q_rot_dev, n}, {kv_rot_dev, size_t(M) * kHeadDim}, {attn_sinks_dev, kHeads},
                           detail::comp_span(comp_rows, size_t(n_comp)),
                           {topk_sorted_dev, size_t(M) * selected}});

    // check_buffers enforces natural alignment (4 bytes for float and int32_t).
    // FP16 block transfers also use alignment<4>, with even row and chunk strides.
    const auto aligned4 = [](const sycl::half* p) { return reinterpret_cast<uintptr_t>(p) % 4 == 0; };
    detail::require(aligned4(ring) && aligned4(scratch_win_f16) && (!n_comp || aligned4(comp_rows.f16)),
                    "DSV41 MLA DPAS requires 4-byte aligned FP16 buffers");

    // Stage [pos0 - prev, pos0) before any ring writes, then append M current rows.
    const int prev = std::min(pos0, kSwa - 1);
    const int total_stage_rows = prev + M;
    if (total_stage_rows > 0) {
        const size_t stage_threads = size_t(total_stage_rows) * dpas_detail::StageWindowEsimdKernel::THREADS_PER_ROW;
        constexpr size_t kStageWG = 32;
        const size_t padded = ((stage_threads + kStageWG - 1) / kStageWG) * kStageWG;
        q.parallel_for(
            sycl::nd_range<1>{padded, kStageWG},
            dpas_detail::StageWindowEsimdKernel{ring, kv_rot_dev, scratch_win_f16, pos0, prev, total_stage_rows});
    }

    const float scale = 1.0f / std::sqrt(float(kHeadDim));
    const detail::Rope rope = detail::resolve_rope(ratio);

    if (n_splits) {
        const auto partial = [&]<bool FP4>() {
            using P = dpas_detail::MlaSplitKPartialKernelT<FP4>;
            using B = typename P::Base;
            q.parallel_for(
                sycl::nd_range<2>{sycl::range<2>{size_t(M) * n_splits * B::WGs_PER_TOKEN, B::WG_THREADS},
                                  sycl::range<2>{1, B::WG_THREADS}},
                P{B{q_rot_dev, attn_sinks_dev, scratch_win_f16, detail::comp_src<FP4>(comp_rows), topk_sorted_dev, nullptr,
                    pos0, prev, ratio, selected, scale, rope, nullptr, nullptr},
                  splitk_ws->d_partial_o, splitk_ws->d_partial_ml, n_splits});
        };
        if (fp4) partial.template operator()<true>();
        else partial.template operator()<false>();
        constexpr int kMergeWG = dpas_detail::MlaSplitKMergeKernel<false>::WG_THREADS;
        const sycl::nd_range<1> merge_range{size_t(M) * kHeads * (kHeadDim / 64), kMergeWG};
        if (pack) {
            q.parallel_for(merge_range, dpas_detail::MlaSplitKMergeKernel<true>{
                splitk_ws->d_partial_o, splitk_ws->d_partial_ml, nullptr, attn_out_hf_dev, attn_out_sx_dev,
                pos0, n_splits, rope});
        } else {
            q.parallel_for(merge_range, dpas_detail::MlaSplitKMergeKernel<false>{
                splitk_ws->d_partial_o, splitk_ws->d_partial_ml, attn_derope_out_dev, nullptr, nullptr,
                pos0, n_splits, rope});
        }
    }

    auto launch = [&]<int H_GROUPS, bool SHARE_KV_SLM, bool Q_EXACT2, bool P_EXACT2, bool PACK = false, bool FP4 = false>() {
        using K = dpas_detail::GroupedMlaDpasKernel<H_GROUPS, SHARE_KV_SLM, Q_EXACT2, P_EXACT2, PACK, FP4>;
        const size_t n_wgs = static_cast<size_t>(M) * K::WGs_PER_TOKEN;
        q.parallel_for(
            sycl::nd_range<2>{sycl::range<2>{n_wgs, K::WG_THREADS}, sycl::range<2>{1, K::WG_THREADS}},
            K{q_rot_dev, attn_sinks_dev, scratch_win_f16, detail::comp_src<FP4>(comp_rows), topk_sorted_dev,
              attn_derope_out_dev, pos0, prev, ratio, selected, scale, rope,
              PACK ? attn_out_hf_dev : nullptr, PACK ? attn_out_sx_dev : nullptr});
    };

    using V = MlaDpasVariant;
    if (!n_splits) switch (variant) {
    case V::H16_SHARED_SLM: launch.template operator()<2, true, true, true>(); break;
    case V::H16_Q2P1_OPT:   launch.template operator()<2, true, true, false>(); break;
    case V::H32_SHARED_SLM: launch.template operator()<4, true, true, true>(); break;
    case V::H32_SPLIT_SLM:
        if (fp4 && pack) launch.template operator()<4, false, true, true, true, true>();
        else if (fp4) launch.template operator()<4, false, true, true, false, true>();
        else if (pack) launch.template operator()<4, false, true, true, true>();
        else launch.template operator()<4, false, true, true>();
        break;
    case V::H64_SHARED_SLM: launch.template operator()<8, true, true, true>(); break;
    case V::H32_Q2P1:       launch.template operator()<4, true, true, false>(); break;
    case V::H64_Q2P1:       launch.template operator()<8, true, true, false>(); break;
    case V::H32_SPLIT_Q2P1:
        if (pack) launch.template operator()<4, false, true, false, true>();
        else launch.template operator()<4, false, true, false>();
        break;
    case V::H32_SPLIT_Q1P1:
        if (pack) launch.template operator()<4, false, false, false, true>();
        else launch.template operator()<4, false, false, false>();
        break;
    case V::H64_SHARED_Q1P1:
        if (pack) launch.template operator()<8, true, false, false, true>();
        else launch.template operator()<8, true, false, false>();
        break;
    case V::H64_SPLIT_SLM:
        if (pack) launch.template operator()<8, false, true, true, true>();
        else launch.template operator()<8, false, true, true>();
        break;
    case V::AUTO_FAST:
    case V::AUTO_FAST_V2:   throw std::logic_error("unresolved MLA DPAS variant");
    }

    // Write each slot only once even for chunks longer than the ring.
    const int retained = std::min(M, kSwa);
    if (retained > 0) {
        const size_t upd_threads = size_t(retained) * dpas_detail::UpdateRingEsimdKernel::THREADS_PER_ROW;
        constexpr size_t kUpdWG = 32;
        const size_t padded = ((upd_threads + kUpdWG - 1) / kUpdWG) * kUpdWG;
        q.parallel_for(
            sycl::nd_range<1>{padded, kUpdWG},
            dpas_detail::UpdateRingEsimdKernel{scratch_win_f16, ring, pos0, prev, M, retained});
    }
}

// Wave-22E: Balanced DDTree verify on the XMX MLA (tree.M = 1..8 nodes, node m at pos0 + depth[m]).
// Same inputs and outputs as attend_and_update_window_dpas with M = tree.M, plus the tree:
//   q_rot_dev / attn_derope_out_dev [M, 64, 512] (or the fused [M, 32768] FP16 + [M, 1024] sums), kv_rot_dev [M, 512],
//   topk_sorted_dev [M, k_sel] (ratio > 0), node m's row of each.
//   scratch_win_f16: prev = min(pos0, 127) ring rows, then the M FP16 node rows ([prev + M, 512]).
//   tree_win_f16: the M FP16 node rows again ([M, 512]); keep them for commit_window_tree_path.
//   tree_comp_rows (optional, stage_compressed_tree_source): compressed rows >= pos0 / ratio come from the node's own
//   ancestor; comp_rows then only needs the committed rows [0, pos0 / ratio). Both are FP16 rows, or both FP4 slabs.
// raw_cache.ring_f16 is never written. Split-K follows attend_and_update_window_dpas (same S for M <= 8), so node m is
// 0-ULP against that function run on its branch (root -> m) with the same variant, k_sel, split-K setting and rows.
inline void attend_window_tree_dpas(
    sycl::queue& q, RawWindowCache& raw_cache, const float* q_rot_dev, const float* kv_rot_dev,
    const float* attn_sinks_dev, const CompRows& comp_rows, const int32_t* topk_sorted_dev,
    int k_sel, int pos0, const Dsv41TreeMask& tree, int ratio, sycl::half* scratch_win_f16,
    sycl::half* tree_win_f16, float* attn_derope_out_dev,
    MlaDpasVariant variant = MlaDpasVariant::H32_SPLIT_SLM,
    sycl::half* attn_out_hf_dev = nullptr, float* attn_out_sx_dev = nullptr,
    MlaSplitKScratch* splitk_ws = nullptr, bool enable_splitk = false,
    const CompRows& tree_comp_rows = {}) {
    detail::ordered(q);
    detail::require(tree_mask_valid(tree), "DSV41 invalid tree mask");
    const int M = tree.M;
    const bool fp4 = comp_rows.is_fp4() || tree_comp_rows.is_fp4();
#ifdef B70_XE_LPG
    detail::require(!fp4, "DSV41 FP4 KV is not supported on Xe-LPG");
#endif
    detail::require(!fp4 || (comp_rows.is_fp4() && !tree_comp_rows.f16), "DSV41 tree MLA mixes FP4 and FP16 compressed rows");
    variant = dpas_detail::resolve_variant(variant, M);
    if (fp4) variant = MlaDpasVariant::H32_SPLIT_SLM;
    detail::require(dpas_detail::tree_dpas_supported(variant), "DSV41 tree MLA DPAS supports H32_SPLIT_SLM only");
    const int end = detail::end_pos(pos0, tree_max_depth(tree) + 1);
    detail::require(ratio >= 0 && ratio <= 2 && k_sel >= 0 && k_sel <= kTopK, "DSV41 invalid attention arguments");
    const bool pack = attn_out_hf_dev || attn_out_sx_dev;
    detail::require(bool(attn_out_hf_dev) == bool(attn_out_sx_dev),
                    "DSV41 MLA fused pack needs both FP16 output and sums");
    detail::require(pack != bool(attn_derope_out_dev),
                    "DSV41 MLA DPAS needs exactly one of FP32 output or fused FP16 output");
    detail::require(!pack || dpas_detail::supports_fused_pack(variant), "DSV41 MLA fused FP16 pack variant");
    const auto aligned64 = [](const void* p) { return reinterpret_cast<uintptr_t>(p) % 64 == 0; };
    detail::require(!pack || (aligned64(attn_out_hf_dev) && aligned64(attn_out_sx_dev)),
                    "DSV41 MLA fused FP16 pack requires 64-byte aligned outputs");
    const int selected = ratio ? k_sel : 0;
    const bool tree_comp = selected && tree_comp_rows;
    const int base_comp = selected ? pos0 / ratio : 0;
    const int n_comp = selected ? (tree_comp ? base_comp : end / ratio) : 0;
    const size_t n = size_t(M) * kHeads * kHeadDim;
    detail::require(!enable_splitk || (splitk_ws && splitk_ws->d_partial_o && splitk_ws->d_partial_ml),
                    "DSV41 MLA split-K needs an allocated MlaSplitKScratch");
    const int n_splits = (enable_splitk && dpas_detail::is_exact_q2p2(variant))
        ? dpas_detail::splitk_splits(M, dpas_detail::mla_total_tiles(pos0, selected)) : 0;
    detail::require(M * n_splits <= MlaSplitKScratch::kMaxSplitSlots, "DSV41 MLA split-K slots exceeded");
    const size_t split_o_n = n_splits ? size_t(M) * size_t(n_splits) * kHeads * kHeadDim : 0;
    const size_t split_ml_n = n_splits ? size_t(M) * size_t(n_splits) * kHeads * 2 : 0;
    const sycl::half* ring = raw_cache.ring_f16;
    detail::require(ring && raw_cache.vram_bytes == size_t(kSwa) * kHeadDim * sizeof(sycl::half),
                    "DSV41 uninitialized window");
    const int prev = std::min(pos0, kSwa - 1);
    const int total_stage_rows = prev + M;
    detail::check_buffers({{scratch_win_f16, size_t(total_stage_rows) * kHeadDim},
                           {tree_win_f16, size_t(M) * kHeadDim},
                           {attn_derope_out_dev, pack ? 0 : n}, {attn_out_hf_dev, pack ? n : 0},
                           {attn_out_sx_dev, pack ? n / 32 : 0},
                           {splitk_ws ? splitk_ws->d_partial_o : nullptr, split_o_n},
                           {splitk_ws ? splitk_ws->d_partial_ml : nullptr, split_ml_n}},
                          {{ring, size_t(kSwa) * kHeadDim}, {q_rot_dev, n}, {kv_rot_dev, size_t(M) * kHeadDim},
                           {attn_sinks_dev, kHeads}, detail::comp_span(comp_rows, size_t(n_comp)),
                           {topk_sorted_dev, size_t(M) * selected},
                           detail::comp_span(tree_comp_rows, tree_comp ? size_t(M) : 0)});
    const auto aligned4 = [](const sycl::half* p) { return reinterpret_cast<uintptr_t>(p) % 4 == 0; };
    detail::require(aligned4(ring) && aligned4(scratch_win_f16) && aligned4(tree_win_f16) &&
                    (!n_comp || aligned4(comp_rows.f16)) && (!tree_comp || aligned4(tree_comp_rows.f16)),
                    "DSV41 MLA DPAS requires 4-byte aligned FP16 buffers");

    {
        using S = dpas_detail::StageTreeWindowEsimdKernel;
        const size_t stage_threads = size_t(total_stage_rows) * S::THREADS_PER_ROW;
        constexpr size_t kStageWG = 32;
        const size_t padded = ((stage_threads + kStageWG - 1) / kStageWG) * kStageWG;
        q.parallel_for(sycl::nd_range<1>{padded, kStageWG},
                       S{ring, kv_rot_dev, scratch_win_f16, tree_win_f16, pos0, prev, total_stage_rows});
    }

    const float scale = 1.0f / std::sqrt(float(kHeadDim));
    const detail::Rope rope = detail::resolve_rope(ratio);
    const uint32_t depths = tree_pack_depths(tree);
    const auto tree_win = [&]<bool FP4>() {
        return dpas_detail::DpasTreeWinT<FP4>{tree_comp ? detail::comp_src<FP4>(tree_comp_rows) : detail::CompSrc<FP4>{},
                                              tree_pack_masks(tree), depths, base_comp};
    };

    if (n_splits) {
        const auto partial = [&]<bool FP4>() {
            using P = dpas_detail::MlaSplitKTreePartialKernelT<FP4>;
            using B = typename P::Base;
            q.parallel_for(
                sycl::nd_range<2>{sycl::range<2>{size_t(M) * n_splits * B::WGs_PER_TOKEN, B::WG_THREADS},
                                  sycl::range<2>{1, B::WG_THREADS}},
                P{B{q_rot_dev, attn_sinks_dev, scratch_win_f16, detail::comp_src<FP4>(comp_rows), topk_sorted_dev, nullptr,
                    pos0, prev, ratio, selected, scale, rope, nullptr, nullptr},
                  splitk_ws->d_partial_o, splitk_ws->d_partial_ml, n_splits, tree_win.template operator()<FP4>()});
        };
        if (fp4) partial.template operator()<true>();
        else partial.template operator()<false>();
        constexpr int kMergeWG = dpas_detail::MlaSplitKMergeKernel<false>::WG_THREADS;
        const sycl::nd_range<1> merge_range{size_t(M) * kHeads * (kHeadDim / 64), kMergeWG};
        if (pack) {
            q.parallel_for(merge_range, dpas_detail::MlaSplitKTreeMergeKernel<true>{
                {splitk_ws->d_partial_o, splitk_ws->d_partial_ml, nullptr, attn_out_hf_dev, attn_out_sx_dev,
                 pos0, n_splits, rope}, depths});
        } else {
            q.parallel_for(merge_range, dpas_detail::MlaSplitKTreeMergeKernel<false>{
                {splitk_ws->d_partial_o, splitk_ws->d_partial_ml, attn_derope_out_dev, nullptr, nullptr,
                 pos0, n_splits, rope}, depths});
        }
        return;
    }

    auto launch = [&]<int H_GROUPS, bool SHARE_KV_SLM, bool Q_EXACT2, bool P_EXACT2, bool PACK, bool FP4>() {
        using K = dpas_detail::GroupedMlaTreeDpasKernel<H_GROUPS, SHARE_KV_SLM, Q_EXACT2, P_EXACT2, PACK, FP4>;
        using B = typename K::Base;
        const size_t n_wgs = static_cast<size_t>(M) * B::WGs_PER_TOKEN;
        q.parallel_for(
            sycl::nd_range<2>{sycl::range<2>{n_wgs, B::WG_THREADS}, sycl::range<2>{1, B::WG_THREADS}},
            K{B{q_rot_dev, attn_sinks_dev, scratch_win_f16, detail::comp_src<FP4>(comp_rows), topk_sorted_dev,
                PACK ? nullptr : attn_derope_out_dev, pos0, prev, ratio, selected, scale, rope,
                PACK ? attn_out_hf_dev : nullptr, PACK ? attn_out_sx_dev : nullptr},
              tree_win.template operator()<FP4>()});
    };
    // tree_dpas_supported: H32_SPLIT_SLM only (exact Q2P2, split K / V SLM).
    if (fp4 && pack) launch.template operator()<4, false, true, true, true, true>();
    else if (fp4) launch.template operator()<4, false, true, true, false, true>();
    else if (pack) launch.template operator()<4, false, true, true, true, false>();
    else launch.template operator()<4, false, true, true, false, false>();
}

} // namespace b70::dsv41_attn

#endif // B70_SHARED_HOST_ONLY
