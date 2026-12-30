// Include guards, not #pragma once: the host-only check compiles this file by itself with -Werror.
#ifndef B70_LFM3_Q8P_MOE_HPP
#define B70_LFM3_Q8P_MOE_HPP
// models/lfm3_q8p_moe.hpp — Wave-LFM1: LFM2.5 MoE (lfm2moe) experts and tied token embedding as planar GGML_Q8_0_P.
//
// Layout of one [N, K] matrix (a 2D weight, or one expert of a bank), N * (K / 32) * 34 bytes, as many as in Q8_0:
//   codes   int8  [N, K]       at row * K + b * 32
//   scales  FP16  [N, K / 32]  at N * K + (row * (K / 32) + b) * 2
// from Q8_0 blocks { FP16 scale, int8[32] }. This is GGML_Q8_0_P of gguf.hpp, the layout that RepackQ8ToPlanarKernel in
// xe2_gemv.hpp writes and launch_gemm reads. A bank is its experts one behind the other, each with its own two planes.
//
//   M = 1             Lfm3MoeQ8PGateUpActM1Kernel, Lfm3MoeQ8PDownReduceM1Kernel          exact FP32
//   M >= 2            Lfm3MoeQ8PPlanKernelT sorts the (token, k) pairs by expert into tiles, on the GPU, then
//     exact           tiles of up to 8 pairs
//                     Lfm3MoeQ8PGateUpActExactKernel, Lfm3MoeQ8PDownReduceExactKernel    the bits of M = 1 for every row
//     DPAS, M >= 8    tiles of up to 16 pairs, so that a load of weights serves two DPAS of 8 rows
//                     Lfm3MoeQ8PQuantXKernel, Lfm3MoeQ8PGateUpActDpasKernel, Lfm3MoeQ8PDownDpasKernel,
//                     Lfm3MoeQ8PReduceKernel                                             s8 x s8 -> s32, not lossless
//
// Exact is the arithmetic of the scalar Q8_0 kernels of launch_moe_ffn: 16 lanes, lane l takes elements 2 l and 2 l + 1 of a
// block, acc = fma(d, w0 * x0 + w1 * x1, acc) with both products rounded, the lanes add up as a halving tree, and
// act = gate / (1 + exp(-gate)) * up. The experts of a token add up in the order of k.
// DPAS: one s8 plane per activation block misses relL2 4e-4 by far, so a block of 32 is rounded to 16 bits and split into two
// s8 planes: D = (w . hi) * 256 + w . lo, in s32 without overflow. The weights stay as they are.
#include "gguf.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

namespace b70::lfm3::q8p_moe {

// ---------------------------------------------------------------------------------------------------------------------
// Layout and limits (no SYCL)
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr size_t kBlockBytes = 34;   // of Q8_0: FP16 scale, 32 codes

constexpr size_t q8p_code_offset(int K, size_t row, size_t block) noexcept { return row * size_t(K) + block * 32; }
constexpr size_t q8p_scale_offset(int N, int K, size_t row, size_t block) noexcept {
    return size_t(N) * size_t(K) + (row * size_t(K / 32) + block) * 2;
}
// Bytes of one matrix, 0 for a shape without a layout. Two positive ints cannot overflow 64 bits here: 2^31 * 2^26 * 34 < 2^63.
constexpr size_t q8p_expert_bytes(int N, int K) noexcept {
    static_assert(sizeof(size_t) == 8);
    return N > 0 && K > 0 && K % 32 == 0 ? size_t(N) * size_t(K / 32) * kBlockBytes : 0;
}
constexpr bool q8p_moe_supported(uint32_t wtype, int n_experts, int N, int K) noexcept {
    if (wtype != GGML_Q8_0 || n_experts <= 0 || N <= 0 || K <= 0 || K % 64 != 0) return false;
    return q8p_expert_bytes(N, K) <= size_t(std::numeric_limits<int64_t>::max()) / size_t(n_experts);
}
constexpr bool q8p_embed_supported(uint32_t wtype, int vocab, int K) noexcept { return q8p_moe_supported(wtype, 1, vocab, K); }

constexpr void copy_bytes(const uint8_t* src, uint8_t* dst, size_t n) noexcept {
    if (std::is_constant_evaluated()) {
        for (size_t i = 0; i < n; ++i) dst[i] = src[i];
    } else {
        std::memcpy(dst, src, n);
    }
}
// Q8_0 <-> Q8_0_P, bit for bit. src and dst must not overlap. false, with dst untouched, for a shape without a layout.
constexpr bool pack_q8_0_to_q8_0_p_cpu(const uint8_t* src, uint8_t* dst, int N, int K) noexcept {
    if (!src || !dst || src == dst || !q8p_expert_bytes(N, K)) return false;
    const size_t nb = size_t(K / 32);
    for (size_t r = 0; r < size_t(N); ++r)
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t* const block = src + (r * nb + b) * kBlockBytes;
            copy_bytes(block, dst + q8p_scale_offset(N, K, r, b), 2);
            copy_bytes(block + 2, dst + q8p_code_offset(K, r, b), 32);
        }
    return true;
}
constexpr bool unpack_q8_0_p_to_q8_0_cpu(const uint8_t* src, uint8_t* dst, int N, int K) noexcept {
    if (!src || !dst || src == dst || !q8p_expert_bytes(N, K)) return false;
    const size_t nb = size_t(K / 32);
    for (size_t r = 0; r < size_t(N); ++r)
        for (size_t b = 0; b < nb; ++b) {
            uint8_t* const block = dst + (r * nb + b) * kBlockBytes;
            copy_bytes(src + q8p_scale_offset(N, K, r, b), block, 2);
            copy_bytes(src + q8p_code_offset(K, r, b), block + 2, 32);
        }
    return true;
}
constexpr bool layout_self_test() noexcept {
    constexpr int N = 2, K = 64;
    constexpr size_t bytes = q8p_expert_bytes(N, K);
    uint8_t raw[bytes] = {}, planar[bytes] = {}, back[bytes] = {};
    for (size_t i = 0; i < bytes; ++i) raw[i] = uint8_t(i * 37 + 11);
    if (!pack_q8_0_to_q8_0_p_cpu(raw, planar, N, K) || !unpack_q8_0_p_to_q8_0_cpu(planar, back, N, K)) return false;
    for (size_t i = 0; i < bytes; ++i)
        if (back[i] != raw[i]) return false;
    // Block 1 of row 1 is the fourth of the source: codes at 1 * 64 + 32, scale at 2 * 64 + 3 * 2.
    return planar[96] == raw[3 * 34 + 2] && planar[127] == raw[3 * 34 + 33] && planar[134] == raw[3 * 34] && planar[135] == raw[3 * 34 + 1];
}
static_assert(layout_self_test(), "GGML_Q8_0_P: [N, K] int8 codes, then [N, K / 32] FP16 scales");
static_assert(q8p_expert_bytes(1536, 2048) == 3342336);

inline constexpr int kMaxTopK = 16, kMaxExperts = 256;
inline constexpr int kMaxPairs = 1024;    // (token, k) of one plan. try_launch_moe_q8p splits a longer M.
inline constexpr int kTileHits = 8;       // exact: pairs of one expert that a thread takes at once
inline constexpr int kDpasHalfHits = 8;   // rows of one DPAS
inline constexpr int kDpasTileHits = 2 * kDpasHalfHits;   // DPAS: pairs that share a load of weights
inline constexpr int kDpasMinRows = 8;    // below, balanced and speed run the exact kernels, too

// Shapes that the kernels below read. Both dimensions in 64s keep every row, expert and activation on a cache line.
constexpr bool q8p_moe_launchable(int top_k, int ff_exp, int n_embd, int n_experts) noexcept {
    return top_k > 0 && top_k <= kMaxTopK && n_experts > 0 && n_experts <= kMaxExperts && ff_exp > 0 && ff_exp % 64 == 0 &&
           ff_exp <= 16384 && n_embd > 0 && n_embd % 64 == 0 && n_embd <= 16384;
}
// 2D loads need rows of at least 64 bytes of scales, on both sides of the FFN.
constexpr bool q8p_moe_dpas_shape(int ff_exp, int n_embd) noexcept {
    return ff_exp >= 1024 && ff_exp % 256 == 0 && n_embd >= 1024 && n_embd % 256 == 0;
}
constexpr int chunk_rows(int M, int top_k) noexcept { return std::min(M, kMaxPairs / top_k); }
// Dwords of a tile in the plan: expert, hits, one dword per hit, rounded up to cache lines.
template <int TILE_HITS>
inline constexpr int kTileDwords = (TILE_HITS + 2 + 15) / 16 * 16;
static_assert(kTileDwords<kTileHits> == 16 && kTileDwords<kDpasTileHits> == 32);
// Every expert, and the ids out of range as one more, can end in a tile that is not full.
template <int TILE_HITS>
constexpr int max_tiles_for(int pairs, int n_experts) noexcept { return std::min(pairs, pairs / TILE_HITS + n_experts + 1); }
constexpr int max_tiles(int pairs, int n_experts) noexcept { return max_tiles_for<kTileHits>(pairs, n_experts); }
constexpr int max_dpas_tiles(int pairs, int n_experts) noexcept { return max_tiles_for<kDpasTileHits>(pairs, n_experts); }
// Bytes of the plan: a line for the number of tiles, then the tiles.
template <int TILE_HITS>
constexpr size_t plan_bytes(int pairs, int n_experts) noexcept {
    return 64 + size_t(max_tiles_for<TILE_HITS>(pairs, n_experts)) * size_t(kTileDwords<TILE_HITS>) * 4;
}
// Rounded x: 64 bytes per block of 32 (high bytes, low bytes), then one FP32 step per block.
constexpr size_t record_bytes(int K) noexcept { return (size_t(K) * 2 + size_t(K / 32) * 4 + 63) & ~size_t(63); }

// Scratch of try_launch_moe_q8p for up to max_m rows: the plan, and for DPAS the rounded x and the FP32 output of every pair.
// 0 for a shape that it refuses.
constexpr size_t q8p_moe_scratch_bytes(int max_m, int top_k, int n_experts, int ff_exp, int n_embd, bool exact_only = false) noexcept {
    if (max_m <= 0 || !q8p_moe_launchable(top_k, ff_exp, n_embd, n_experts)) return 0;
    const int rows = chunk_rows(max_m, top_k), pairs = rows * top_k;
    if (exact_only || max_m < kDpasMinRows || !q8p_moe_dpas_shape(ff_exp, n_embd)) return plan_bytes<kTileHits>(pairs, n_experts);
    return plan_bytes<kDpasTileHits>(pairs, n_experts) + size_t(rows) * record_bytes(n_embd) + size_t(pairs) * size_t(n_embd) * 4;
}
static_assert(q8p_moe_scratch_bytes(256, 4, 64, 1536, 2048, true) == 12416);
static_assert(q8p_moe_scratch_bytes(256, 4, 64, 1536, 2048) == 9519296);

}   // namespace b70::lfm3::q8p_moe

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
#include "device.hpp"   // prof_emit

#include <cmath>
#include <functional>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/sycl.hpp>

namespace b70::lfm3::q8p_moe {

namespace es  = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using hf = sycl::half;

struct SimtProps {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
};
struct EsimdProps {   // no sub_group_size: an ESIMD kernel is one lane per thread
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }
};
// ESIMD flushes denormals by default and SIMT code does not.
#define B70_LFM3_Q8P_SIMT_FP                                                                                \
    [[__sycl_detail__::add_ir_attributes_function("sycl-floating-point-control",                            \
                                                  sycl::ext::intel::experimental::fp_mode::round_to_nearest | \
                                                      sycl::ext::intel::experimental::fp_mode::denorm_allow)]]

// ---------------------------------------------------------------------------------------------------------------------
// Load time: Q8_0 -> Q8_0_P in place
// ---------------------------------------------------------------------------------------------------------------------
struct Lfm3RepackQ80PKernel : SimtProps {   // a sub-group per block, a lane per two codes
    const uint8_t* src;
    uint8_t* dst;
    size_t blocks, codes;   // codes: N * K
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const size_t b = it.get_group(0) * 8 + sg.get_group_linear_id();
        if (b >= blocks) return;
        const size_t lane = sg.get_local_linear_id();
        const uint16_t* const in = reinterpret_cast<const uint16_t*>(src + b * kBlockBytes);
        reinterpret_cast<uint16_t*>(dst + b * 32)[lane] = in[1 + lane];
        if (lane == 0) reinterpret_cast<uint16_t*>(dst + codes)[b] = in[0];
    }
};

// `count` matrices of [N, K], one at a time through tmp. false before any byte has changed; an error on the way throws and
// leaves wtype alone. tmp belongs to the caller, who frees it after the load, so it is not added to total_vram_bytes.
inline bool repack_matrices_inplace(sycl::queue& q, sycl::context& ctx, uint8_t* dev_ptr, uint32_t& wtype, int count, int N, int K,
                                    uint8_t*& tmp_ptr, size_t& tmp_cap, size_t vram_limit, size_t total_vram_bytes) {
    if (!dev_ptr || !q.is_in_order() || !q8p_moe_supported(wtype, count, N, K)) return false;
    const size_t bytes = q8p_expert_bytes(N, K), blocks = size_t(N) * size_t(K / 32);
    if (!tmp_ptr || tmp_cap < bytes) {
        if (!vram_alloc_fits(vram_limit, total_vram_bytes, bytes)) return false;
        if (tmp_ptr) {
            q.wait_and_throw();
            sycl::free(tmp_ptr, ctx);
        }
        tmp_ptr = nullptr;   // malloc_device may throw, and the caller's guard frees tmp_ptr
        tmp_cap = 0;
        tmp_ptr = sycl::malloc_device<uint8_t>(bytes, q.get_device(), ctx);
        if (!tmp_ptr) return false;
        tmp_cap = bytes;
    }
    for (int e = 0; e < count; ++e) {
        uint8_t* const w = dev_ptr + size_t(e) * bytes;
        Lfm3RepackQ80PKernel k;
        k.src = w, k.dst = tmp_ptr, k.blocks = blocks, k.codes = size_t(N) * size_t(K);
        q.parallel_for(sycl::nd_range<1>((blocks + 7) / 8 * 128, 128), k);
        q.memcpy(w, tmp_ptr, bytes);
    }
    q.wait_and_throw();
    wtype = GGML_Q8_0_P;
    return true;
}
inline bool repack_q8_0_expert_bank_inplace(sycl::queue& q, sycl::context& ctx, uint8_t* dev_ptr, uint32_t& wtype, int n_experts, int N, int K,
                                            uint8_t*& tmp_ptr, size_t& tmp_cap, size_t vram_limit, size_t& total_vram_bytes) {
    return repack_matrices_inplace(q, ctx, dev_ptr, wtype, n_experts, N, K, tmp_ptr, tmp_cap, vram_limit, total_vram_bytes);
}
inline bool repack_q8_0_tied_embed_inplace(sycl::queue& q, sycl::context& ctx, uint8_t* dev_ptr, uint32_t& wtype, int vocab, int K,
                                           uint8_t*& tmp_ptr, size_t& tmp_cap, size_t vram_limit, size_t& total_vram_bytes) {
    if (!q8p_embed_supported(wtype, vocab, K)) return false;
    return repack_matrices_inplace(q, ctx, dev_ptr, wtype, 1, vocab, K, tmp_ptr, tmp_cap, vram_limit, total_vram_bytes);
}

// ---------------------------------------------------------------------------------------------------------------------
// Token embedding
// ---------------------------------------------------------------------------------------------------------------------
struct InlineIds8 { int32_t ids[8] = {}; };   // tokens as kernel arguments

struct EmbedLookupQ80PKernel : SimtProps {
    const uint8_t* w;
    const int32_t* tokens;   // null: `few`
    InlineIds8 few;
    float* out;
    int vocab, K;
    void operator()(sycl::nd_item<2> it) const {
        const int m = int(it.get_global_id(0));
        const size_t k = it.get_global_id(1);
        // Constant indices: a variable one would move the ids to private memory.
        const int32_t t = tokens ? tokens[m]
                          : m == 0 ? few.ids[0] : m == 1 ? few.ids[1] : m == 2 ? few.ids[2] : m == 3 ? few.ids[3]
                          : m == 4 ? few.ids[4] : m == 5 ? few.ids[5] : m == 6 ? few.ids[6] : few.ids[7];
        float y = 0.0f;
        if (t >= 0 && t < vocab) {
            const hf d = reinterpret_cast<const hf*>(w + size_t(vocab) * size_t(K))[size_t(t) * size_t(K / 32) + k / 32];
            y = float(reinterpret_cast<const int8_t*>(w)[size_t(t) * size_t(K) + k]) * float(d);   // -0.0f stays, as in EmbedLookupKernel
        }
        out[size_t(m) * size_t(K) + k] = y;
    }
};
// d_tokens == nullptr reads inline_ids, for M <= 8.
inline sycl::event launch_embed_lookup_q8p(sycl::queue& q, const uint8_t* w_q8p, const int32_t* d_tokens, float* d_out, int M, int vocab, int K,
                                           InlineIds8 inline_ids = {}) {
    if (!w_q8p || !d_out || M <= 0 || (!d_tokens && M > 8) || !q8p_embed_supported(GGML_Q8_0, vocab, K))
        throw std::invalid_argument("launch_embed_lookup_q8p: unsupported arguments");
    EmbedLookupQ80PKernel k;
    k.w = w_q8p, k.tokens = d_tokens, k.few = inline_ids, k.out = d_out, k.vocab = vocab, k.K = K;
    return prof_emit(q.parallel_for(sycl::nd_range<2>({size_t(M), size_t(K)}, {1, 64}), k));
}

// ---------------------------------------------------------------------------------------------------------------------
// Exact FP32 arithmetic
// ---------------------------------------------------------------------------------------------------------------------
using V16 = es::simd<float, 16>;
inline constexpr auto kLine = es::properties{es::alignment<64>};
inline constexpr auto kDword = es::properties{es::alignment<4>};

template <int P>   // P sums of 16 lanes: 0 .. 7 + 8 .. 15, then halves of that
ESIMD_INLINE es::simd<float, P> add_lanes(es::simd<float, P * 16>& acc) SYCL_ESIMD_FUNCTION {
    es::simd<float, P> out;
    #pragma unroll
    for (int p = 0; p < P; ++p) {
        es::simd<float, 8> v8 = acc.template select<8, 1>(p * 16) + acc.template select<8, 1>(p * 16 + 8);
        es::simd<float, 4> v4 = v8.template select<4, 1>(0) + v8.template select<4, 1>(4);
        es::simd<float, 2> v2 = v4.template select<2, 1>(0) + v4.template select<2, 1>(2);
        out.template select<1, 1>(p) = v2.template select<1, 1>(0) + v2.template select<1, 1>(1);
    }
    return out;
}
// -0.0f that the compiler does not know (every x is on a cache line). a * b as fma(a, b, -0.0f) is the rounded product and
// cannot fuse with the add behind it.
ESIMD_INLINE V16 minus_zero(const float* x) SYCL_ESIMD_FUNCTION {
    return V16(sycl::bit_cast<float>(0x80000000u | (uint32_t(reinterpret_cast<uintptr_t>(x)) & 63u)));
}
// sycl::exp of the SIMT kernels, bit for bit (es::exp is not); from muse_glimmer_int8_fast.hpp.
template <int N>
ESIMD_INLINE es::simd<float, N> exp_simt(es::simd<float, N> x) SYCL_ESIMD_FUNCTION {
    const es::simd<float, N> log2e = sycl::bit_cast<float>(0x3FB8AA3Bu);
    const es::simd<float, N> ln2hi = sycl::bit_cast<float>(0xBF317200u);
    const es::simd<float, N> ln2lo = sycl::bit_cast<float>(0xB5BFBE8Eu);
    const es::simd<float, N> w = es::trunc<float>(es::simd<float, N>(x * log2e));
    const es::simd<float, N> f = esx::fma(w, ln2lo, esx::fma(w, ln2hi, x));
    es::simd<float, N> r = es::exp2(w) * es::exp2(es::simd<float, N>(f * log2e));
    r.merge(es::simd<float, N>(0.0f), x < sycl::bit_cast<float>(0xC2D20000u));
    r.merge(es::simd<float, N>(INFINITY), x > sycl::bit_cast<float>(0x42D20000u));
    return r;
}
template <int N>
ESIMD_INLINE es::simd<float, N> swiglu(es::simd<float, N> g, es::simd<float, N> u) SYCL_ESIMD_FUNCTION {
    const es::simd<float, N> den = 1.0f + exp_simt<N>(es::simd<float, N>(-g));
    const es::simd<float, N> a = es::div_ieee(g, den);
    return a * u;   // -0.0f stays, as in MoeGateUpActScalarKernel
}

struct Row {   // one row of codes and its scales
    const uint8_t *q, *d;
};
ESIMD_INLINE Row row_of(const uint8_t* expert, int N, int K, int n) SYCL_ESIMD_FUNCTION {
    return {expert + size_t(n) * size_t(K), expert + size_t(N) * size_t(K) + size_t(n) * size_t(K / 32) * 2};
}
template <int G>   // G codes from k on, in bursts of 128 bytes, and their scales
ESIMD_INLINE void load_row(const Row& r, int k, es::simd<int8_t, G>& q, es::simd<hf, G / 32>& d) SYCL_ESIMD_FUNCTION {
    static_assert(G == 64 || G == 256);
    if constexpr (G == 256) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            es::simd<uint32_t, 32> v = es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t*>(r.q + k + i * 128), kLine);
            q.template select<128, 1>(i * 128) = v.template bit_cast_view<int8_t>();
        }
    } else {
        es::simd<uint32_t, 16> v = es::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(r.q + k), kLine);
        q = v.template bit_cast_view<int8_t>();
    }
    es::simd<uint32_t, G / 64> s = es::block_load<uint32_t, G / 64>(reinterpret_cast<const uint32_t*>(r.d + k / 16), kDword);
    d = s.template bit_cast_view<hf>();
}
// acc = fma(d, w0 * x0 + w1 * x1, acc)
ESIMD_INLINE V16 mac(V16 acc, V16 w0, V16 x0, V16 w1, V16 x1, float d, V16 mz) SYCL_ESIMD_FUNCTION {
    const V16 p0 = esx::fma(w0, x0, mz), p1 = esx::fma(w1, x1, mz);
    const V16 s = p0 + p1;
    return esx::fma(V16(d), s, acc);
}

template <int G>
ESIMD_INLINE void two_rows_step(const Row& a, const Row& b, const float* x, int k, V16 mz, es::simd<float, 32>& acc) SYCL_ESIMD_FUNCTION {
    es::simd<int8_t, G> qa, qb;
    es::simd<hf, G / 32> ha, hb;
    load_row<G>(a, k, qa, ha);
    load_row<G>(b, k, qb, hb);
    const es::simd<float, G / 32> da = ha, db = hb;
    #pragma unroll
    for (int i = 0; i < G; i += 64) {
        es::simd<float, 64> v = es::block_load<float, 64>(x + k + i, kLine);
        #pragma unroll
        for (int h = 0; h < 64; h += 32) {
            const V16 x0 = v.template select<16, 2>(h), x1 = v.template select<16, 2>(h + 1);
            const int at = i + h, blk = at / 32;
            acc.template select<16, 1>(0) = mac(acc.template select<16, 1>(0), V16(qa.template select<16, 2>(at)), x0,
                                                V16(qa.template select<16, 2>(at + 1)), x1, da[blk], mz);
            acc.template select<16, 1>(16) = mac(acc.template select<16, 1>(16), V16(qb.template select<16, 2>(at)), x0,
                                                 V16(qb.template select<16, 2>(at + 1)), x1, db[blk], mz);
        }
    }
}
// Two rows against one x.
ESIMD_INLINE es::simd<float, 2> two_rows(const Row& a, const Row& b, const float* x, int K) SYCL_ESIMD_FUNCTION {
    const V16 mz = minus_zero(x);
    es::simd<float, 32> acc = 0.0f;
    int k = 0;
    #pragma unroll 1
    for (; k + 256 <= K; k += 256) two_rows_step<256>(a, b, x, k, mz, acc);
    #pragma unroll 1
    for (; k < K; k += 64) two_rows_step<64>(a, b, x, k, mz, acc);
    return add_lanes<2>(acc);
}
template <int G>
ESIMD_INLINE void one_row_step(const Row& a, const float* x, int k, V16 mz, V16& acc) SYCL_ESIMD_FUNCTION {
    es::simd<int8_t, G> q;
    es::simd<hf, G / 32> h16;
    load_row<G>(a, k, q, h16);
    const es::simd<float, G / 32> d = h16;
    #pragma unroll
    for (int i = 0; i < G; i += 64) {
        es::simd<float, 64> v = es::block_load<float, 64>(x + k + i, kLine);
        #pragma unroll
        for (int h = 0; h < 64; h += 32)
            acc = mac(acc, V16(q.template select<16, 2>(i + h)), V16(v.template select<16, 2>(h)), V16(q.template select<16, 2>(i + h + 1)),
                      V16(v.template select<16, 2>(h + 1)), d[(i + h) / 32], mz);
    }
}

struct Weights {
    const uint8_t *gate, *up, *down;
    size_t bytes;   // of an expert, the same for all three
    int ff, E, n_experts;
};

// ---------------------------------------------------------------------------------------------------------------------
// M = 1: a thread per activation row and expert, then a thread per output row
// ---------------------------------------------------------------------------------------------------------------------
struct Lfm3MoeQ8PGateUpActM1Kernel : EsimdProps {
    Weights w;
    const float* x;
    const int32_t* ids;
    float* act;   // [slot][ff]
    B70_LFM3_Q8P_SIMT_FP void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int slot = int(it.get_global_id(0)), r = int(it.get_global_id(1));
        const int eid = es::block_load<int32_t, 1>(ids + slot, kDword)[0];
        es::simd<float, 1> y = 0.0f;
        if (eid >= 0 && eid < w.n_experts) {
            const size_t at = size_t(eid) * w.bytes;
            es::simd<float, 2> gu = two_rows(row_of(w.gate + at, w.ff, w.E, r), row_of(w.up + at, w.ff, w.E, r), x, w.E);
            y = swiglu<1>(es::simd<float, 1>(gu.template select<1, 1>(0)), es::simd<float, 1>(gu.template select<1, 1>(1)));
        }
        es::block_store<float, 1>(act + size_t(slot) * size_t(w.ff) + r, y, kDword);
    }
};
struct Lfm3MoeQ8PDownReduceM1Kernel : EsimdProps {
    Weights w;
    const float* act;
    const int32_t* ids;
    const float* wts;
    float* out;
    int top_k;
    B70_LFM3_Q8P_SIMT_FP void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        const int n = int(it.get_global_id(0));
        es::simd<float, 1> sum = 0.0f;
        #pragma unroll 1
        for (int s = 0; s < top_k; ++s) {
            const int eid = es::block_load<int32_t, 1>(ids + s, kDword)[0];
            if (eid < 0 || eid >= w.n_experts) continue;
            const Row row = row_of(w.down + size_t(eid) * w.bytes, w.E, w.ff, n);
            const float* const x = act + size_t(s) * size_t(w.ff);
            const V16 mz = minus_zero(x);
            V16 acc = 0.0f;
            int k = 0;
            #pragma unroll 1
            for (; k + 256 <= w.ff; k += 256) one_row_step<256>(row, x, k, mz, acc);
            #pragma unroll 1
            for (; k < w.ff; k += 64) one_row_step<64>(row, x, k, mz, acc);
            sum = esx::fma(es::block_load<float, 1>(wts + s, kDword), add_lanes<1>(acc), sum);
        }
        es::block_store<float, 1>(out + n, sum, kDword);
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// M >= 2: the plan
// ---------------------------------------------------------------------------------------------------------------------
// plan[0]: 16 dwords, the first one the number of tiles. Then a tile per kTileDwords: expert (-1: ids out of range), hits, and per
// hit token << 16 | slot, with slot = token * top_k + k ascending. One work-group; thread t counts the experts t, t + 64, ...
template <int TILE_HITS>
struct Lfm3MoeQ8PPlanKernelT : EsimdProps {
    static constexpr int kThreads = 64, kShift = TILE_HITS == 8 ? 3 : 4;
    static constexpr size_t kDwords = size_t(kTileDwords<TILE_HITS>);
    static_assert(TILE_HITS == 1 << kShift);
    static constexpr uint32_t COUNTS = kMaxPairs * 4, SLM = 8192;
    static_assert(COUNTS + (kMaxExperts + 16) * 4 <= SLM);
    const int32_t* ids;
    uint32_t* plan;
    int pairs, n_experts;
    uint32_t recip;   // slot * recip >> 16 == slot / top_k, for slot < 1024 and top_k <= 16
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        const int t = int(it.get_local_id(0)), buckets = n_experts + 1, groups = (pairs + 15) / 16;
        const es::simd<int32_t, 16> step(0, 1);
        if (t < groups) {
            const es::simd<uint32_t, 16> off(uint32_t(t) * 64u, 4u);
            const es::simd_mask<16> live = step + t * 16 < pairs;
            es::simd<int32_t, 16> e = es::gather<int32_t, 16>(ids, off, live);
            e.merge(es::simd<int32_t, 16>(n_experts), e < 0 | e >= n_experts);
            e.merge(es::simd<int32_t, 16>(-1), !live);
            es::slm_block_store<int32_t, 16>(uint32_t(t) * 64u, e, kLine);
        }
        es::barrier();
        #pragma unroll 1
        for (int b = t; b < buckets; b += kThreads) {
            uint32_t n = 0;
            #pragma unroll 1
            for (int g = 0; g < groups; ++g) n += es::cbit(hits(g, b));
            es::slm_block_store<uint32_t, 1>(COUNTS + uint32_t(b) * 4u, es::simd<uint32_t, 1>(n), kDword);
        }
        es::barrier();
        if (t == 0) {
            es::simd<uint32_t, 16> head = 0u;
            head[0] = tiles_before(buckets);
            es::block_store<uint32_t, 16>(plan, head, kLine);
        }
        #pragma unroll 1
        for (int b = t; b < buckets; b += kThreads) {
            const uint32_t n = es::slm_block_load<uint32_t, 1>(COUNTS + uint32_t(b) * 4u, kDword)[0];
            if (n == 0) continue;
            uint32_t* const rec = plan + 16 + size_t(tiles_before(b)) * kDwords;
            #pragma unroll 1
            for (uint32_t i = 0; i * TILE_HITS < n; ++i) {
                es::simd<uint32_t, 2> head;
                head[0] = b == n_experts ? 0xffffffffu : uint32_t(b);
                head[1] = n - i * TILE_HITS < uint32_t(TILE_HITS) ? n - i * TILE_HITS : uint32_t(TILE_HITS);
                es::block_store<uint32_t, 2>(rec + size_t(i) * kDwords, head, kDword);
            }
            uint32_t h = 0;
            #pragma unroll 1
            for (int g = 0; g < groups; ++g) {
                uint32_t m = hits(g, b);
                #pragma unroll 1
                while (m != 0) {
                    const uint32_t slot = uint32_t(g) * 16u + es::fbl(m);
                    m &= m - 1u;
                    const uint32_t token = (slot * recip) >> 16;
                    es::block_store<uint32_t, 1>(rec + size_t(h / TILE_HITS) * kDwords + 2 + h % TILE_HITS,
                                                 es::simd<uint32_t, 1>(token << 16 | slot), kDword);
                    ++h;
                }
            }
        }
    }
    ESIMD_INLINE uint32_t hits(int group, int bucket) const SYCL_ESIMD_FUNCTION {
        const es::simd<int32_t, 16> e = es::slm_block_load<int32_t, 16>(uint32_t(group) * 64u, kLine);
        return es::pack_mask(es::simd_mask<16>(e == bucket)) & 0xffffu;
    }
    ESIMD_INLINE uint32_t tiles_before(int bucket) const SYCL_ESIMD_FUNCTION {
        const es::simd<int32_t, 16> step(0, 1);
        uint32_t n = 0;
        #pragma unroll 1
        for (int b = 0; b < bucket; b += 16) {
            es::simd<uint32_t, 16> c = es::slm_block_load<uint32_t, 16>(COUNTS + uint32_t(b) * 4u, kLine);
            c = (c + uint32_t(TILE_HITS - 1)) >> kShift;
            c.merge(es::simd<uint32_t, 16>(0u), step + b >= bucket);
            n += es::reduce<uint32_t>(c, std::plus<>());
        }
        return n;
    }
};
using Lfm3MoeQ8PPlanKernel = Lfm3MoeQ8PPlanKernelT<kTileHits>;
using Lfm3MoeQ8PPlanDpasKernel = Lfm3MoeQ8PPlanKernelT<kDpasTileHits>;

ESIMD_INLINE uint32_t plan_tiles(const uint32_t* plan) SYCL_ESIMD_FUNCTION { return es::block_load<uint32_t, 1>(plan, kDword)[0]; }
ESIMD_INLINE es::simd<uint32_t, 16> plan_tile(const uint32_t* plan, uint32_t i) SYCL_ESIMD_FUNCTION {
    return es::block_load<uint32_t, 16>(plan + 16 + size_t(i) * 16, kLine);
}
using DpasTile = es::simd<uint32_t, kTileDwords<kDpasTileHits>>;
ESIMD_INLINE DpasTile dpas_tile(const uint32_t* plan, uint32_t i) SYCL_ESIMD_FUNCTION {
    return es::block_load<uint32_t, kTileDwords<kDpasTileHits>>(plan + 16 + size_t(i) * size_t(kTileDwords<kDpasTileHits>), kLine);
}

// ---------------------------------------------------------------------------------------------------------------------
// M >= 2, exact: 4 rows against the x of up to 8 hits
// ---------------------------------------------------------------------------------------------------------------------
using HitAcc = es::simd<float, kTileHits * 64>;    // [hit][row][lane]
using HitPtr = es::simd<uint64_t, kTileHits>;

template <int G>
ESIMD_INLINE void hit_step(const Row& r0, const Row& r1, const Row& r2, const Row& r3, const HitPtr& x, int cnt, int k, V16 mz,
                           HitAcc& acc) SYCL_ESIMD_FUNCTION {
    es::simd<float, G / 8> d;   // [row][block]
    {
        es::simd<hf, G / 8> h;
        auto scales = [&](const Row& r, int i) SYCL_ESIMD_FUNCTION {
            es::simd<uint32_t, G / 64> v = es::block_load<uint32_t, G / 64>(reinterpret_cast<const uint32_t*>(r.d + k / 16), kDword);
            h.template select<G / 32, 1>(i * (G / 32)) = v.template bit_cast_view<hf>();
        };
        scales(r0, 0), scales(r1, 1), scales(r2, 2), scales(r3, 3);
        d = h;
    }
    #pragma unroll
    for (int i = 0; i < G; i += 64) {
        es::simd<uint32_t, 64> q;
        auto codes = [&](const Row& r, int at) SYCL_ESIMD_FUNCTION {
            q.template select<16, 1>(at * 16) = es::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(r.q + k + i), kLine);
        };
        codes(r0, 0), codes(r1, 1), codes(r2, 2), codes(r3, 3);
        #pragma unroll
        for (int h = 0; h < 64; h += 32) {
            es::simd<float, 128> w;   // [row][even, odd][16]
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                w.template select<16, 1>(r * 32) = V16(q.template bit_cast_view<int8_t>().template select<16, 2>(r * 64 + h));
                w.template select<16, 1>(r * 32 + 16) = V16(q.template bit_cast_view<int8_t>().template select<16, 2>(r * 64 + h + 1));
            }
            #pragma unroll
            for (int c = 0; c < kTileHits; ++c) {
                if (c < cnt) {
                    const uint64_t xc = x[c];
                    es::simd<float, 32> v = es::block_load<float, 32>(reinterpret_cast<const float*>(xc) + k + i + h, kLine);
                    const V16 x0 = v.template select<16, 2>(0), x1 = v.template select<16, 2>(1);
                    #pragma unroll
                    for (int r = 0; r < 4; ++r)
                        acc.template select<16, 1>((c * 4 + r) * 16) =
                            mac(acc.template select<16, 1>((c * 4 + r) * 16), w.template select<16, 1>(r * 32), x0,
                                w.template select<16, 1>(r * 32 + 16), x1, d[r * (G / 32) + (i + h) / 32], mz);
                }
            }
        }
    }
}
ESIMD_INLINE es::simd<float, kTileHits * 4> four_rows(const Row& r0, const Row& r1, const Row& r2, const Row& r3, const float* x,
                                                     es::simd<uint32_t, kTileHits> index, int cnt, int K) SYCL_ESIMD_FUNCTION {
    const HitPtr ptr = HitPtr(index) * (uint64_t(K) * 4u) + uint64_t(reinterpret_cast<uintptr_t>(x));
    const V16 mz = minus_zero(x);
    HitAcc acc = 0.0f;
    int k = 0;
    #pragma unroll 1
    for (; k + 256 <= K; k += 256) hit_step<256>(r0, r1, r2, r3, ptr, cnt, k, mz, acc);
    #pragma unroll 1
    for (; k < K; k += 64) hit_step<64>(r0, r1, r2, r3, ptr, cnt, k, mz, acc);
    return add_lanes<kTileHits * 4>(acc);   // [hit][row]
}

struct Lfm3MoeQ8PGateUpActExactKernel : EsimdProps {   // a thread per tile and 2 activation rows
    Weights w;
    const float* x;
    const uint32_t* plan;
    float* act;
    B70_LFM3_Q8P_SIMT_FP void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const uint32_t tile = uint32_t(it.get_global_id(0));
        const int r = int(it.get_global_id(1)) * 2;
        if (tile >= plan_tiles(plan)) return;
        es::simd<uint32_t, 16> rec = plan_tile(plan, tile);
        const int eid = int(uint32_t(rec[0])), cnt = int(uint32_t(rec[1]));
        const es::simd<uint32_t, kTileHits> hit = rec.template select<kTileHits, 1>(2);
        es::simd<float, kTileHits * 2> y = 0.0f;
        if (eid >= 0) {
            const size_t at = size_t(eid) * w.bytes;
            const uint8_t *const g = w.gate + at, *const u = w.up + at;
            es::simd<float, kTileHits * 4> v =
                four_rows(row_of(g, w.ff, w.E, r), row_of(g, w.ff, w.E, r + 1), row_of(u, w.ff, w.E, r), row_of(u, w.ff, w.E, r + 1), x,
                          es::simd<uint32_t, kTileHits>(hit >> 16), cnt, w.E);
            es::simd<float, kTileHits * 2> gv, uv;
            #pragma unroll
            for (int c = 0; c < kTileHits; ++c) {
                gv.template select<2, 1>(c * 2) = v.template select<2, 1>(c * 4);
                uv.template select<2, 1>(c * 2) = v.template select<2, 1>(c * 4 + 2);
            }
            y = swiglu<kTileHits * 2>(gv, uv);
        }
        #pragma unroll
        for (int c = 0; c < kTileHits; ++c) {
            if (c < cnt) {
                const uint32_t slot = uint32_t(hit[c]) & 0xffffu;
                es::block_store<float, 2>(act + size_t(slot) * size_t(w.ff) + r, es::simd<float, 2>(y.template select<2, 1>(c * 2)), kDword);
            }
        }
    }
};
// A work-group has 8 output rows. Its threads take the tiles, 4 rows at a time, into SLM [slot][8] and add up tokens after that.
struct Lfm3MoeQ8PDownReduceExactKernel : EsimdProps {
    static constexpr int kThreads = 16, kRows = 8;
    static constexpr uint32_t SLM = kMaxPairs * kRows * 4;
    static_assert(SLM <= 32768);
    Weights w;
    const float* act;
    const uint32_t* plan;
    const int32_t* ids;
    const float* wts;
    float* out;
    int M, top_k;
    B70_LFM3_Q8P_SIMT_FP void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        const int t = int(it.get_local_id(0)), n0 = int(it.get_group(0)) * kRows;
        const uint32_t units = plan_tiles(plan) * 2u;
        #pragma unroll 1
        for (uint32_t i = uint32_t(t); i < units; i += kThreads) {
            es::simd<uint32_t, 16> rec = plan_tile(plan, i / 2u);
            const int eid = int(uint32_t(rec[0])), cnt = int(uint32_t(rec[1]));
            if (eid < 0) continue;
            const int half = int(i & 1u) * 4, n = n0 + half;
            const es::simd<uint32_t, kTileHits> slot = rec.template select<kTileHits, 1>(2) & 0xffffu;
            const uint8_t* const e = w.down + size_t(eid) * w.bytes;
            es::simd<float, kTileHits * 4> v = four_rows(row_of(e, w.E, w.ff, n), row_of(e, w.E, w.ff, n + 1), row_of(e, w.E, w.ff, n + 2),
                                                               row_of(e, w.E, w.ff, n + 3), act, slot, cnt, w.ff);
            #pragma unroll
            for (int c = 0; c < kTileHits; ++c)
                if (c < cnt)
                    es::slm_block_store<float, 4>(uint32_t(slot[c]) * (kRows * 4u) + uint32_t(half) * 4u,
                                                  es::simd<float, 4>(v.template select<4, 1>(c * 4)), es::properties{es::alignment<16>});
        }
        es::barrier();
        #pragma unroll 1
        for (int m = t; m < M; m += kThreads) {
            es::simd<float, kRows> sum = 0.0f;
            #pragma unroll 1
            for (int s = m * top_k; s < (m + 1) * top_k; ++s) {
                const int eid = es::block_load<int32_t, 1>(ids + s, kDword)[0];
                if (eid < 0 || eid >= w.n_experts) continue;
                const es::simd<float, kRows> v = es::slm_block_load<float, kRows>(uint32_t(s) * (kRows * 4u), es::properties{es::alignment<32>});
                sum = esx::fma(es::simd<float, kRows>(float(es::block_load<float, 1>(wts + s, kDword)[0])), v, sum);
            }
            es::block_store<float, kRows>(out + size_t(m) * size_t(w.E) + n0, sum, es::properties{es::alignment<32>});
        }
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// M >= 8, balanced and speed: s8 x s8 -> s32 DPAS
// ---------------------------------------------------------------------------------------------------------------------
// A block of 32 floats as q * step, |q| <= 32512, q = hi * 256 + lo. NaN and Inf move into the step and from there to the output.
ESIMD_INLINE void quantize_block(es::simd<float, 32> v, es::simd<int8_t, 64>& planes, es::simd<float, 1>& step) SYCL_ESIMD_FUNCTION {
    es::simd<uint32_t, 32> bits = v.template bit_cast_view<uint32_t>();
    bits &= 0x7fffffffu;
    es::simd<uint32_t, 16> m16 = es::max<uint32_t>(es::simd<uint32_t, 16>(bits.template select<16, 1>(0)), es::simd<uint32_t, 16>(bits.template select<16, 1>(16)));
    es::simd<uint32_t, 8> m8 = es::max<uint32_t>(es::simd<uint32_t, 8>(m16.template select<8, 1>(0)), es::simd<uint32_t, 8>(m16.template select<8, 1>(8)));
    es::simd<uint32_t, 4> m4 = es::max<uint32_t>(es::simd<uint32_t, 4>(m8.template select<4, 1>(0)), es::simd<uint32_t, 4>(m8.template select<4, 1>(4)));
    es::simd<uint32_t, 2> m2 = es::max<uint32_t>(es::simd<uint32_t, 2>(m4.template select<2, 1>(0)), es::simd<uint32_t, 2>(m4.template select<2, 1>(2)));
    const uint32_t a = m2[0], b = m2[1], m = a > b ? a : b;
    if (m < 0x10000000u || m >= 0x7f800000u) {   // below 2^-95: zero
        planes = int8_t(0);
        step = m >= 0x7f800000u ? sycl::bit_cast<float>(m) : 0.0f;
        return;
    }
    const es::simd<float, 1> top = sycl::bit_cast<float>(m);
    step = top * (1.0f / 32512.0f);
    const float inv = es::simd<float, 1>(32512.0f * es::inv(top))[0];
    const es::simd<int32_t, 32> q = es::rnde<float>(es::simd<float, 32>(v * inv));
    // es::inv is approximate: without the limits a |q| from 32640 on would wrap. hi first, then lo takes the rest and saturates.
    es::simd<int32_t, 32> hi = (q + 128) >> 8;
    hi = es::max<int32_t>(es::min<int32_t>(hi, 127), -127);
    planes.template select<32, 1>(0) = es::simd<int8_t, 32>(hi);
    planes.template select<32, 1>(32) = es::saturate<int8_t>(es::simd<int32_t, 32>(q - (hi << 8)));
}

struct Lfm3MoeQ8PQuantXKernel : EsimdProps {   // a thread per row and 256 K
    const float* x;
    uint8_t* rec;
    int K;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const size_t m = it.get_global_id(0), b = it.get_global_id(1);
        const float* const in = x + m * size_t(K) + b * 256;
        uint8_t* const out = rec + m * record_bytes(K);
        es::simd<float, 8> steps;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            es::simd<int8_t, 64> planes;
            es::simd<float, 1> step;
            quantize_block(es::block_load<float, 32>(in + i * 32, kLine), planes, step);
            es::block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(out + (b * 8 + i) * 64),
                                          es::simd<uint32_t, 16>(planes.template bit_cast_view<uint32_t>()), kLine);
            steps.template select<1, 1>(i) = step;
        }
        es::block_store<float, 8>(reinterpret_cast<float*>(out + size_t(K) * 2 + b * 32), steps, es::properties{es::alignment<32>});
    }
};

using HitSum = es::simd<float, kDpasHalfHits * 16>;   // [hit][16 rows], of half a tile
using HalfPtr = es::simd<uint64_t, kDpasHalfHits>;
using HalfPlane = es::simd<int8_t, kDpasHalfHits * 32>;   // [hit][32 K]
struct Surface {   // one expert matrix for 2D loads
    const uint32_t *q, *d;
    unsigned N, K;
};
ESIMD_INLINE Surface surface_of(const uint8_t* expert, int N, int K) SYCL_ESIMD_FUNCTION {
    return {reinterpret_cast<const uint32_t*>(expert), reinterpret_cast<const uint32_t*>(expert + size_t(N) * size_t(K)), unsigned(N), unsigned(K)};
}
ESIMD_INLINE es::simd<uint32_t, 64> scales_2d(const Surface& s, int n, int b256) SYCL_ESIMD_FUNCTION {   // [block pair][16 rows][2]
    return esx::lsc_load_2d<uint32_t, 4, 16, 1, true, false>(s.d, s.K / 16 - 1, s.N - 1, s.K / 16 - 1, b256 * 4, n);
}
ESIMD_INLINE V16 scales_of(es::simd<uint32_t, 64>& scales, int i) SYCL_ESIMD_FUNCTION {   // of the 16 rows, block i of 8
    return es::simd<hf, 16>(scales.template bit_cast_view<hf>().template select<16, 2>((i >> 1) * 32 + (i & 1)));
}
ESIMD_INLINE es::simd<int8_t, 512> codes_2d(const Surface& s, int n, int block) SYCL_ESIMD_FUNCTION {   // 16 rows, 32 K, as DPAS reads them
    es::simd<uint32_t, 128> v = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(s.q, s.K - 1, s.N - 1, s.K - 1, block * 8, n);
    return v.template bit_cast_view<int8_t>();
}
ESIMD_INLINE es::simd<float, 64> load_steps(const HalfPtr& ptr, int K, int b256) SYCL_ESIMD_FUNCTION {   // [hit][block]
    es::simd<float, 64> steps;
    #pragma unroll
    for (int c = 0; c < kDpasHalfHits; ++c) {
        const uint64_t p = ptr[c];
        steps.template select<8, 1>(c * 8) = es::block_load<float, 8>(reinterpret_cast<const float*>(p + uint64_t(K) * 2 + uint64_t(b256) * 32),
                                                                      es::properties{es::alignment<32>});
    }
    return steps;
}
ESIMD_INLINE void load_planes(const HalfPtr& ptr, int block, HalfPlane& hi, HalfPlane& lo) SYCL_ESIMD_FUNCTION {
    #pragma unroll
    for (int c = 0; c < kDpasHalfHits; ++c) {
        const uint64_t p = ptr[c];
        es::simd<uint32_t, 16> v = es::block_load<uint32_t, 16>(reinterpret_cast<const uint32_t*>(p + uint64_t(block) * 64), kLine);
        hi.template select<32, 1>(c * 32) = v.template bit_cast_view<int8_t>().template select<32, 1>(0);
        lo.template select<32, 1>(c * 32) = v.template bit_cast_view<int8_t>().template select<32, 1>(32);
    }
}
// 16 rows and 32 K of codes w with the scales d, times the two planes of 8 hits.
ESIMD_INLINE void dpas_half(const es::simd<int8_t, 512>& w, const V16& d, const HalfPlane& hi, const HalfPlane& lo,
                            const es::simd<float, kDpasHalfHits>& step, HitSum& acc) SYCL_ESIMD_FUNCTION {
    es::simd<int32_t, 128> D = xmx::dpas<8, kDpasHalfHits, int32_t>(w, hi);
    D <<= 8;
    D = xmx::dpas<8, kDpasHalfHits, int32_t, int32_t, int8_t, int8_t>(D, w, lo);
    es::simd<float, 128> f = D;
    #pragma unroll
    for (int c = 0; c < kDpasHalfHits; ++c) {
        const V16 ds = d * float(step[c]);
        acc.template select<16, 1>(c * 16) = esx::fma(V16(f.template select<16, 1>(c * 16)), ds, V16(acc.template select<16, 1>(c * 16)));
    }
}
// Rows n .. n + 15 of a, and of b with TWO, against the records of the hits: 0 .. 7 into a0 and b0, 8 .. 15 into a1 and b1. The codes of
// a block are loaded once for both halves. Without a hit 8 the second half costs neither loads nor DPAS, and a1 and b1 stay.
template <bool TWO>
ESIMD_INLINE void dpas_rows(const Surface& a, const Surface& b, int n, const uint8_t* rec, size_t stride, es::simd<uint32_t, kDpasTileHits> index,
                            bool second, HitSum& a0, HitSum& a1, HitSum& b0, HitSum& b1) SYCL_ESIMD_FUNCTION {
    const int K = int(a.K);
    const uint64_t base = uint64_t(reinterpret_cast<uintptr_t>(rec));
    const HalfPtr ptr0 = HalfPtr(index.template select<kDpasHalfHits, 1>(0)) * uint64_t(stride) + base;
    const HalfPtr ptr1 = HalfPtr(index.template select<kDpasHalfHits, 1>(kDpasHalfHits)) * uint64_t(stride) + base;
    #pragma unroll 1
    for (int b256 = 0; b256 < K / 256; ++b256) {
        es::simd<uint32_t, 64> sa = scales_2d(a, n, b256), sb;
        if constexpr (TWO) sb = scales_2d(b, n, b256);
        es::simd<float, 64> steps0 = load_steps(ptr0, K, b256);
        es::simd<float, 64> steps1 = 0.0f;
        if (second) steps1 = load_steps(ptr1, K, b256);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int block = b256 * 8 + i;
            const es::simd<int8_t, 512> wa = codes_2d(a, n, block);
            const V16 da = scales_of(sa, i);
            es::simd<int8_t, 512> wb;
            V16 db;
            if constexpr (TWO) wb = codes_2d(b, n, block), db = scales_of(sb, i);
            {
                HalfPlane hi, lo;
                load_planes(ptr0, block, hi, lo);
                const es::simd<float, kDpasHalfHits> step = steps0.template select<kDpasHalfHits, 8>(i);
                dpas_half(wa, da, hi, lo, step, a0);
                if constexpr (TWO) dpas_half(wb, db, hi, lo, step, b0);
            }
            if (second) {
                HalfPlane hi, lo;
                load_planes(ptr1, block, hi, lo);
                const es::simd<float, kDpasHalfHits> step = steps1.template select<kDpasHalfHits, 8>(i);
                dpas_half(wa, da, hi, lo, step, a1);
                if constexpr (TWO) dpas_half(wb, db, hi, lo, step, b1);
            }
        }
    }
}
// The hits of a tile. Places without one repeat the first, so that their loads stay valid; nothing of them is stored.
ESIMD_INLINE es::simd<uint32_t, kDpasTileHits> padded_hits(DpasTile rec, uint32_t cnt) SYCL_ESIMD_FUNCTION {
    const es::simd<uint32_t, kDpasTileHits> place(0u, 1u);
    es::simd<uint32_t, kDpasTileHits> hit = rec.template select<kDpasTileHits, 1>(2);
    hit.merge(es::simd<uint32_t, kDpasTileHits>(uint32_t(rec[2])), place >= cnt);
    return hit;
}

// A thread per tile and 16 activation rows. Two neighbours have the 32 rows that leave as one rounded block: each writes its activations
// into SLM [pair][hit][32 rows], and after the barrier the even one rounds and stores the even hits and the odd one the others.
// The act buffer holds a record per slot, ff * 4 bytes apart.
struct Lfm3MoeQ8PGateUpActDpasKernel : EsimdProps {
    static constexpr int kThreads = 8;   // all of one tile: they return together or meet at the barrier
    static constexpr uint32_t kHitBytes = 32 * 4, kPairBytes = kDpasTileHits * kHitBytes, SLM = kThreads / 2 * kPairBytes;
    static_assert(SLM == 8192);
    Weights w;
    const uint8_t* x_rec;
    const uint32_t* plan;
    float* act;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<SLM>();
        const uint32_t tile = uint32_t(it.get_global_id(0));
        const int part = int(it.get_global_id(1)), t = int(it.get_local_id(1)), odd = t & 1;
        if (tile >= plan_tiles(plan)) return;
        const DpasTile rec = dpas_tile(plan, tile);
        const int eid = int(uint32_t(rec[0])), cnt = int(uint32_t(rec[1]));
        if (eid < 0) return;   // Lfm3MoeQ8PReduceKernel skips these slots
        const uint32_t pair = uint32_t(t >> 1) * kPairBytes;
        {
            const es::simd<uint32_t, kDpasTileHits> token = padded_hits(rec, uint32_t(cnt)) >> 16;
            const size_t at = size_t(eid) * w.bytes;
            HitSum g0 = 0.0f, g1 = 0.0f, u0 = 0.0f, u1 = 0.0f;
            dpas_rows<true>(surface_of(w.gate + at, w.ff, w.E), surface_of(w.up + at, w.ff, w.E), part * 16, x_rec, record_bytes(w.E), token,
                            cnt > kDpasHalfHits, g0, g1, u0, u1);
            share_half(g0, u0, 0, cnt, pair + uint32_t(odd) * 64u);
            if (cnt > kDpasHalfHits) share_half(g1, u1, kDpasHalfHits, cnt, pair + uint32_t(odd) * 64u);
        }
        es::barrier();
        const size_t block = size_t(part >> 1);
        const uint32_t* const hits = plan + 16 + size_t(tile) * size_t(kTileDwords<kDpasTileHits>) + 2;
        #pragma unroll 1
        for (int c = odd; c < cnt; c += 2) {
            es::simd<int8_t, 64> planes;
            es::simd<float, 1> step;
            quantize_block(es::slm_block_load<float, 32>(pair + uint32_t(c) * kHitBytes, kLine), planes, step);
            const uint32_t slot = es::block_load<uint32_t, 1>(hits + c, kDword)[0] & 0xffffu;
            uint8_t* const out = reinterpret_cast<uint8_t*>(act + size_t(slot) * size_t(w.ff));
            es::block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(out + block * 64),
                                          es::simd<uint32_t, 16>(planes.template bit_cast_view<uint32_t>()), kLine);
            es::block_store<float, 1>(reinterpret_cast<float*>(out + size_t(w.ff) * 2 + block * 4), step, kDword);
        }
    }
    static ESIMD_INLINE void share_half(HitSum& g, HitSum& u, int first, int cnt, uint32_t to) SYCL_ESIMD_FUNCTION {
        #pragma unroll
        for (int c = 0; c < kDpasHalfHits; ++c)
            if (first + c < cnt)
                es::slm_block_store<float, 16>(to + uint32_t(first + c) * kHitBytes,
                                               swiglu<16>(V16(g.template select<16, 1>(c * 16)), V16(u.template select<16, 1>(c * 16))), kLine);
    }
};
struct Lfm3MoeQ8PDownDpasKernel : EsimdProps {   // a thread per tile and 16 output rows
    Weights w;
    const float* act;
    const uint32_t* plan;
    float* slots;   // [slot][E]
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const uint32_t tile = uint32_t(it.get_global_id(0));
        const int n = int(it.get_global_id(1)) * 16;
        if (tile >= plan_tiles(plan)) return;
        const DpasTile rec = dpas_tile(plan, tile);
        const int eid = int(uint32_t(rec[0])), cnt = int(uint32_t(rec[1]));
        if (eid < 0) return;
        es::simd<uint32_t, kDpasTileHits> slot = padded_hits(rec, uint32_t(cnt)) & 0xffffu;
        const Surface s = surface_of(w.down + size_t(eid) * w.bytes, w.E, w.ff);
        HitSum y0 = 0.0f, y1 = 0.0f;
        dpas_rows<false>(s, s, n, reinterpret_cast<const uint8_t*>(act), size_t(w.ff) * 4, slot, cnt > kDpasHalfHits, y0, y1, y0, y1);
        store_half(y0, slot.template select<kDpasHalfHits, 1>(0), cnt, n);
        if (cnt > kDpasHalfHits) store_half(y1, slot.template select<kDpasHalfHits, 1>(kDpasHalfHits), cnt - kDpasHalfHits, n);
    }
    ESIMD_INLINE void store_half(HitSum& y, es::simd<uint32_t, kDpasHalfHits> slot, int cnt, int n) const SYCL_ESIMD_FUNCTION {
        #pragma unroll
        for (int c = 0; c < kDpasHalfHits; ++c)
            if (c < cnt)
                es::block_store<float, 16>(slots + size_t(uint32_t(slot[c])) * size_t(w.E) + n, V16(y.template select<16, 1>(c * 16)), kLine);
    }
};
struct Lfm3MoeQ8PReduceKernel : EsimdProps {   // a thread per token and 64 columns
    const float* slots;
    const int32_t* ids;
    const float* wts;
    float* out;
    int top_k, E, n_experts;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const size_t m = it.get_global_id(0), n = it.get_global_id(1) * 64;
        es::simd<float, 64> sum = 0.0f;
        #pragma unroll 1
        for (size_t s = m * size_t(top_k); s < (m + 1) * size_t(top_k); ++s) {
            const int eid = es::block_load<int32_t, 1>(ids + s, kDword)[0];
            if (eid < 0 || eid >= n_experts) continue;
            const es::simd<float, 64> v = es::block_load<float, 64>(slots + s * size_t(E) + n, kLine);
            sum = esx::fma(es::simd<float, 64>(float(es::block_load<float, 1>(wts + s, kDword)[0])), v, sum);
        }
        es::block_store<float, 64>(out + m * size_t(E) + n, es::simd<float, 64>(sum + 0.0f), kLine);
    }
};
#undef B70_LFM3_Q8P_SIMT_FP

// ---------------------------------------------------------------------------------------------------------------------
// Entry
// ---------------------------------------------------------------------------------------------------------------------
// The routed FFN of launch_moe_ffn on GGML_Q8_0_P banks: d_out[m] = sum over k of wts[m][k] * down(silu(gate x) * up x), over the
// ids in 0 .. n_experts - 1. d_act has M * top_k * ff_exp floats, which are a work area behind DPAS. Everything is submitted to the
// in-order queue without a wait. false, with nothing submitted, for arguments that the kernels do not take: there is no other reader.
inline bool try_launch_moe_q8p(sycl::queue& q, const uint8_t* w_gate, const uint8_t* w_up, const uint8_t* w_down, const float* d_x,
                               const int32_t* d_exp_ids, const float* d_exp_wts, float* d_act, float* d_out, int M, int top_k, int ff_exp,
                               int n_embd, int n_experts, bool exact_only, void* scratch, size_t scratch_bytes) {
    auto on = [](const void* p, size_t a) { return p && reinterpret_cast<uintptr_t>(p) % a == 0; };
    if (M <= 0 || !q.is_in_order() || !q8p_moe_launchable(top_k, ff_exp, n_embd, n_experts)) return false;
    if (!on(w_gate, 64) || !on(w_up, 64) || !on(w_down, 64) || !on(d_x, 64) || !on(d_act, 64) || !on(d_out, 64) || !on(d_exp_ids, 4) ||
        !on(d_exp_wts, 4))
        return false;
    const Weights w{w_gate, w_up, w_down, q8p_expert_bytes(ff_exp, n_embd), ff_exp, n_embd, n_experts};
    const size_t FF = size_t(ff_exp), E = size_t(n_embd), T = size_t(top_k);
    auto launch = [&](auto range, const auto& k) { prof_emit(q.parallel_for(range, k)); };
    using R1 = sycl::nd_range<1>;
    using R2 = sycl::nd_range<2>;

    if (M == 1) {
        Lfm3MoeQ8PGateUpActM1Kernel g;
        g.w = w, g.x = d_x, g.ids = d_exp_ids, g.act = d_act;
        launch(R2({T, FF}, {1, 8}), g);
        Lfm3MoeQ8PDownReduceM1Kernel d;
        d.w = w, d.act = d_act, d.ids = d_exp_ids, d.wts = d_exp_wts, d.out = d_out, d.top_k = top_k;
        launch(R1(E, 8), d);
        return true;
    }

    const bool dpas = !exact_only && M >= kDpasMinRows && q8p_moe_dpas_shape(ff_exp, n_embd);
    if (!on(scratch, 64) || scratch_bytes < q8p_moe_scratch_bytes(M, top_k, n_experts, ff_exp, n_embd, !dpas)) return false;
    uint32_t* const plan = static_cast<uint32_t*>(scratch);
    const int step = chunk_rows(M, top_k);
    uint8_t* x_rec = nullptr;
    float* slots = nullptr;
    if (dpas) {   // an exact_only scratch ends behind the plan
        x_rec = static_cast<uint8_t*>(scratch) + plan_bytes<kDpasTileHits>(step * top_k, n_experts);
        slots = reinterpret_cast<float*>(x_rec + size_t(step) * record_bytes(n_embd));
    }

    for (size_t m0 = 0; m0 < size_t(M); m0 += size_t(step)) {   // size_t: M + step may not fit an int
        const int rows = int(std::min(size_t(step), size_t(M) - m0)), pairs = rows * top_k;
        const size_t first = m0 * T;
        const float* const x = d_x + m0 * E;
        const int32_t* const ids = d_exp_ids + first;
        const float* const wts = d_exp_wts + first;
        float *const act = d_act + first * FF, *const out = d_out + m0 * E;

        auto sort_pairs = [&](auto p) {
            p.ids = ids, p.plan = plan, p.pairs = pairs, p.n_experts = n_experts, p.recip = uint32_t((65536 + top_k - 1) / top_k);
            launch(R1(p.kThreads, p.kThreads), p);
        };
        if (!dpas) {
            sort_pairs(Lfm3MoeQ8PPlanKernel{});
            const size_t tiles = size_t(max_tiles(pairs, n_experts));
            Lfm3MoeQ8PGateUpActExactKernel g;
            g.w = w, g.x = x, g.plan = plan, g.act = act;
            launch(R2({tiles, FF / 2}, {1, 8}), g);
            using Down = Lfm3MoeQ8PDownReduceExactKernel;
            Down d;
            d.w = w, d.act = act, d.plan = plan, d.ids = ids, d.wts = wts, d.out = out, d.M = rows, d.top_k = top_k;
            launch(R1(E / Down::kRows * Down::kThreads, Down::kThreads), d);
            continue;
        }
        sort_pairs(Lfm3MoeQ8PPlanDpasKernel{});
        const size_t tiles = size_t(max_dpas_tiles(pairs, n_experts));
        Lfm3MoeQ8PQuantXKernel qx;
        qx.x = x, qx.rec = x_rec, qx.K = n_embd;
        launch(R2({size_t(rows), E / 256}, {1, 1}), qx);
        Lfm3MoeQ8PGateUpActDpasKernel g;
        g.w = w, g.x_rec = x_rec, g.plan = plan, g.act = act;
        launch(R2({tiles, FF / 16}, {1, size_t(g.kThreads)}), g);
        Lfm3MoeQ8PDownDpasKernel d;
        d.w = w, d.act = act, d.plan = plan, d.slots = slots;
        launch(R2({tiles, E / 16}, {1, 8}), d);
        Lfm3MoeQ8PReduceKernel r;
        r.slots = slots, r.ids = ids, r.wts = wts, r.out = out, r.top_k = top_k, r.E = n_embd, r.n_experts = n_experts;
        launch(R2({size_t(rows), E / 64}, {1, 4}), r);
    }
    return true;
}

}   // namespace b70::lfm3::q8p_moe
#endif
#endif   // B70_LFM3_Q8P_MOE_HPP
