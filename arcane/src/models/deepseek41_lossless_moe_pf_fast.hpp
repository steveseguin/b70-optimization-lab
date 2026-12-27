#pragma once
// Wave-33A/Wave-34B1. ESIMD grouped routed-expert prefill (gate/up with clamped SwiGLU, scaled down) of DeepSeek V4.1
// Lossless for IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ1_S. Every (hit, row) output has the bits of
// deepseek41_lossless_hits_mr.hpp: the lane map,
// the FP32 decode order, the per-lane fma chain, the sub-group reduction tree and the SwiGLU are the same.
//
// What changes is where the operands live. One thread owns four weight rows (gate + up of two output rows, or four down
// rows) and up to 12 hits of one expert (IQ3_XXS: 8), with all accumulators in registers, so every X register feeds four
// fma. It decodes a 256-column block once, in parts of 4 weights per lane (IQ3_XXS: 8), and reads the hits' columns
// straight from memory: the threads of a work-group share the hits, so the L1 serves them. There is no SLM stage for X and
// no barrier in the K loop; the only barrier follows the copy of the decode grid to SLM. An expert with more hits is cut
// into near-equal chunks, and its chunks run row block by row block next to each other, so the second read of a row comes
// from L2.
//
// Wave-47A (LlMoePfFastV2Kernel, B70_DSV41_LL_MOE_PF_V2, default on; "0" restores the kernel above): the same operands and
// fma order, but the threads of a work-group stage each X block in SLM once, already transposed, instead of gathering it
// from memory in every thread. All formats take 12 hits per thread, so gate/up and down always share one plan.
//
// try_launch_* return false before anything is submitted; the caller then runs its previous kernel.
// B70_DSV41_LL_MOE_PF_FAST=0 turns both off; format_pass_enabled() is the measured table of formats and passes.
#include "gguf.hpp"
#include "dsv41_ep.hpp"
#include "deepseek41_lossless_hits_mr.hpp"
#include "deepseek41_lossless_pf_fast.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <vector>

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG) && !defined(B70_NO_FMA) && !defined(INK_NO_FMA)
#define B70_DSV41_LL_MOE_PF_FAST_DEVICE 1
#endif

namespace b70::dsv41_ll_moe_pf_fast {

using EpHit = dsv41_ep::EpRankHit;

inline constexpr int kFf = 2304, kEmbd = 5120, kExperts = 64;
inline constexpr int kMaxM = 512, kMaxHits = 4096;
inline constexpr int kMaxGroup = 12;    // most hits per thread of any format, see group_hits()
inline constexpr int kMinGroupCap = 8;  // smallest group_hits()
inline constexpr int kWgThreads = 32;
static_assert(kMaxHits == dsv41_lossless_hits_mr::kMaxPrefillHits);

inline constexpr bool supported_format(uint32_t t) noexcept {
    return t == GGML_IQ2_XXS || t == GGML_IQ2_XS || t == GGML_IQ2_S || t == GGML_IQ3_XXS || t == GGML_IQ1_S;
}
// Hits per thread. IQ3_XXS visits columns 0,4,1,5,2,6,3,7, so it holds 8 weights per lane and row instead of 4.
inline constexpr int group_hits(uint32_t t) noexcept { return t == GGML_IQ3_XXS ? 8 : 12; }
static_assert(group_hits(GGML_IQ3_XXS) == kMinGroupCap && group_hits(GGML_IQ1_S) == kMaxGroup &&
              group_hits(GGML_IQ2_XS) == kMaxGroup);
// Card-4 NM=4 cold-DRAM ABBA vs hits_mr (301/301 spills=0, diff=0): all 32/32 cells win (1.068x-2.857x).
inline constexpr bool format_pass_enabled(uint32_t wtype, bool is_gate_up) noexcept {
    switch (wtype) {
        case GGML_IQ2_XXS: return is_gate_up ? true : true;
        case GGML_IQ2_XS:  return is_gate_up ? true : true;
        case GGML_IQ2_S:   return is_gate_up ? true : true;
        case GGML_IQ3_XXS: return is_gate_up ? true : true;
        case GGML_IQ1_S:   return is_gate_up ? true : true;
        default: return false;
    }
}
inline constexpr int block_bytes(uint32_t t) noexcept {
    return t == GGML_IQ2_XXS ? 66 : t == GGML_IQ2_XS ? 74 : t == GGML_IQ2_S ? 82 : t == GGML_IQ3_XXS ? 98
         : t == GGML_IQ1_S ? 50 : 0;
}
inline constexpr int grid_bytes(uint32_t t) noexcept {
    return t == GGML_IQ2_XXS ? 2048 : t == GGML_IQ2_XS ? 4096 : t == GGML_IQ2_S ? 8192
         : t == GGML_IQ3_XXS ? 1024 : t == GGML_IQ1_S ? 4096 : 0;
}
inline constexpr size_t row_bytes(uint32_t t, int K) noexcept { return size_t(K / 256) * size_t(block_bytes(t)); }

enum class Mode : int { automatic = 0, off = 1, on = 2 };
inline bool env_enabled() noexcept {
#if defined(B70_XE_LPG) || defined(B70_NO_FMA) || defined(INK_NO_FMA)
    return false;
#else
    static const bool on = [] {
        const char* s = std::getenv("B70_DSV41_LL_MOE_PF_FAST");
        return !(s && s[0] == '0' && s[1] == '\0');
    }();
    return on;
#endif
}
// Which kernel runs, not whether one does: both have the same bits, so this needs no HostCacheKey bit.
inline bool v2_env_enabled() noexcept {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG) || defined(B70_NO_FMA) || defined(INK_NO_FMA)
    return false;
#else
    static const bool v2_on = [] {
        const char* s = std::getenv("B70_DSV41_LL_MOE_PF_V2");
        return !(s && s[0] == '0' && s[1] == '\0');
    }();
    return v2_on;
#endif
}
inline Mode& mode_override() noexcept {
    static thread_local Mode mode = Mode::automatic;
    return mode;
}
// Thread-local A/B override for tests (nests; restores on exit).
class ModeScope {
public:
    explicit ModeScope(Mode mode) noexcept : prev_(mode_override()) { mode_override() = mode; }
    ~ModeScope() { mode_override() = prev_; }
    ModeScope(const ModeScope&) = delete;
    ModeScope& operator=(const ModeScope&) = delete;

private:
    Mode prev_;
};
inline bool enabled() noexcept {
#if defined(B70_XE_LPG) || defined(B70_NO_FMA) || defined(INK_NO_FMA)
    return false;
#else
    return mode_override() == Mode::automatic ? env_enabled() : mode_override() == Mode::on;
#endif
}
// Mode::on also takes the passes that format_pass_enabled() turns off.
inline bool pass_enabled(uint32_t wtype, bool is_gate_up) noexcept {
    return supported_format(wtype) && (mode_override() == Mode::on || format_pass_enabled(wtype, is_gate_up));
}
// A block takes this path only if both of its passes do; otherwise the caller runs both on its previous kernels.
inline bool supported_block(uint32_t gate, uint32_t up, uint32_t down) noexcept {
    return gate == up && pass_enabled(gate, true) && pass_enabled(down, false);
}

// Decoupled format-policy helpers for callers whose down projection is not fused. They do not replace try_launch_*:
// those launchers still enforce enabled(), queue, geometry, alignment and disjoint-range checks before submitting.
inline bool gate_up_pass_enabled(uint32_t gate, uint32_t up) noexcept {
    return gate == up && pass_enabled(gate, true);
}
inline bool down_pass_enabled(uint32_t down) noexcept {
    return pass_enabled(down, false);
}

// ---- Plan: hits sorted stably by expert, experts by falling hit count, each cut into chunks of <= cap hits. ----
struct Group {
    uint32_t expert_first;   // local expert | index of the chunk's first sorted hit << 16
    uint32_t count;          // hits of this chunk
    uint32_t chunk, chunks;  // position in, and number of, the expert's chunks (contiguous groups)
};
struct Hit {
    uint32_t token_slot;     // token | original hit index << 16
    float weight;
};
static_assert(sizeof(Group) == 16 && sizeof(Hit) == 8);
inline constexpr int kMaxGroups = kMaxHits / kMinGroupCap + kExperts;
inline constexpr size_t kHitOffset = size_t(kMaxGroups) * sizeof(Group);
inline constexpr size_t kMetaBytes = kHitOffset + size_t(kMaxHits) * sizeof(Hit);
static_assert(kMaxHits <= 65536 && kMaxM <= 65536);

inline bool hits_ok(const EpHit* hits, int n_hits, int M) noexcept {
    if (!hits || n_hits < 1 || n_hits > kMaxHits) return false;
    for (int i = 0; i < n_hits; ++i)
        if (hits[i].token_idx < 0 || hits[i].token_idx >= M || hits[i].local_expert < 0 ||
            hits[i].local_expert >= kExperts || !std::isfinite(hits[i].weight))
            return false;
    return true;
}
// Requires hits_ok() and cap >= kMinGroupCap. Returns the number of groups.
inline int build_plan(const EpHit* src, int n_hits, int cap, Group* groups, Hit* hits) noexcept {
    std::array<int, kExperts> count{}, first{}, order{};
    for (int i = 0; i < n_hits; ++i) ++count[size_t(src[i].local_expert)];
    for (int e = 0; e < kExperts; ++e) {   // stable insertion sort by falling count
        int at = e;
        for (; at > 0 && count[size_t(order[size_t(at - 1)])] < count[size_t(e)]; --at)
            order[size_t(at)] = order[size_t(at - 1)];
        order[size_t(at)] = e;
    }
    int n_groups = 0, base = 0;
    for (const int e : order) {
        const int n = count[size_t(e)];
        first[size_t(e)] = base;
        const int chunks = (n + cap - 1) / cap;
        for (int c = 0, at = base; c < chunks; ++c) {
            const int len = n / chunks + (c < n % chunks ? 1 : 0);
            groups[n_groups++] = Group{uint32_t(e) | uint32_t(at) << 16, uint32_t(len), uint32_t(c), uint32_t(chunks)};
            at += len;
        }
        base += n;
    }
    for (int i = 0; i < n_hits; ++i)
        hits[first[size_t(src[i].local_expert)]++] =
            Hit{uint32_t(src[i].token_idx) | uint32_t(i) << 16, src[i].weight};
    return n_groups;
}

// ---- Argument checks: no overflow, 4-byte alignment, the output disjoint from every input. ----
struct Range {
    const void* p;
    size_t bytes;
};
inline bool range_ok(const Range& r) noexcept {
    const uintptr_t a = reinterpret_cast<uintptr_t>(r.p);
    return a && !(a & 3u) && r.bytes && r.bytes <= UINTPTR_MAX - a;
}
inline bool disjoint(const Range& a, const Range& b) noexcept {
    const uintptr_t x = reinterpret_cast<uintptr_t>(a.p), y = reinterpret_cast<uintptr_t>(b.p);
    return x + a.bytes <= y || y + b.bytes <= x;
}
// One expert bank: stride >= rows * row bytes, a multiple of 4, and 64 strides fit size_t.
inline bool bank_ok(uint32_t type, const void* w, size_t stride, int rows, int K) noexcept {
    return supported_format(type) && !(stride & 3u) && stride >= size_t(rows) * row_bytes(type, K) &&
           stride <= std::numeric_limits<size_t>::max() / size_t(kExperts) && range_ok({w, stride * size_t(kExperts)});
}
inline bool gate_up_ok(bool in_order, uint32_t type, const void* gate, size_t gate_stride, const void* up, size_t up_stride,
                       const void* x, const void* act, const EpHit* hits, int n_hits, int M, int n_local, int FF, int K,
                       float limit) noexcept {
    if (!in_order || M < 1 || M > kMaxM || n_local != kExperts || FF != kFf || K != kEmbd || !(limit > 0.0f) ||
        !std::isfinite(limit) || !hits_ok(hits, n_hits, M) || !bank_ok(type, gate, gate_stride, FF, K) ||
        !bank_ok(type, up, up_stride, FF, K))
        return false;
    const Range in{x, size_t(M) * size_t(K) * 4u}, out{act, size_t(n_hits) * size_t(FF) * 4u};
    return range_ok(in) && range_ok(out) && disjoint(out, in) &&
           disjoint(out, {gate, gate_stride * size_t(kExperts)}) && disjoint(out, {up, up_stride * size_t(kExperts)});
}
// Also the caller's test, before it launches gate/up, that the down pass of the same hits will be accepted.
inline bool down_ok(bool in_order, uint32_t type, const void* down, size_t stride, const void* act, const void* out,
                    const EpHit* hits, int n_hits, int n_local, int E, int FF) noexcept {
    if (!in_order || n_local != kExperts || E != kEmbd || FF != kFf || !hits_ok(hits, n_hits, kMaxM) ||
        !bank_ok(type, down, stride, E, FF))
        return false;
    const Range in{act, size_t(n_hits) * size_t(FF) * 4u}, o{out, size_t(n_hits) * size_t(E) * 4u};
    const Range dw{down, stride * size_t(kExperts)};
    return range_ok(in) && range_ok(o) && disjoint(o, in) && disjoint(o, dw) && disjoint(in, dw);
}

#ifdef B70_DSV41_LL_MOE_PF_FAST_DEVICE
namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;

using U16 = es::simd<uint32_t, 16>;
using F16 = es::simd<float, 16>;

// Dwords of a normalized block: the 2-byte scale header in the upper half of dword 0, the payload from dword 1 on.
template <uint32_t T>
inline constexpr int kDw = (block_bytes(T) + 2) / 4;
static_assert(kDw<GGML_IQ2_XXS> == 17 && kDw<GGML_IQ2_XS> == 19 && kDw<GGML_IQ2_S> == 21 &&
              kDw<GGML_IQ3_XXS> == 25 && kDw<GGML_IQ1_S> == 13);

// Blocks are 2-byte aligned. Both cases read the kDw dwords from the block address rounded down to 4, which hold the whole
// block and at most 2 bytes of the same dword besides it. raw[0] stays 0. The caller loads all rows before it aligns one.
template <uint32_t T>
ESIMD_INLINE void load_raw(const uint8_t* p, es::simd<uint32_t, kDw<T> + 1>& raw) SYCL_ESIMD_FUNCTION {
    constexpr int DW = kDw<T>, HEAD = DW > 16 ? 16 : 8;
    constexpr int REST = DW - HEAD, TAIL = REST > 8 ? 16 : REST > 4 ? 8 : REST > 2 ? 4 : REST;   // may overlap the head
    static_assert(TAIL >= REST && TAIL <= DW);
    const uint32_t* d = reinterpret_cast<const uint32_t*>(reinterpret_cast<uintptr_t>(p) & ~uintptr_t(3));
    raw.template select<1, 1>(0) = 0u;
    raw.template select<HEAD, 1>(1) = es::block_load<uint32_t, HEAD>(d);
    raw.template select<TAIL, 1>(1 + DW - TAIL) = es::block_load<uint32_t, TAIL>(d + (DW - TAIL));
}
template <uint32_t T>
ESIMD_INLINE es::simd<uint32_t, kDw<T>> align_block(const uint8_t* p, es::simd<uint32_t, kDw<T> + 1>& raw)
    SYCL_ESIMD_FUNCTION {
    constexpr int DW = kDw<T>;
    const uint32_t left = (reinterpret_cast<uintptr_t>(p) & 2u) ? 0u : 16u;
    es::simd<uint32_t, DW> cur = raw.template select<DW, 1>(1), prev = raw.template select<DW, 1>(0);
    prev >>= 16u;
    prev >>= (16u - left);   // left == 0: nothing of the previous dword
    cur <<= left;
    return es::simd<uint32_t, DW>(cur | prev);
}

// Lane l belongs to the 32-column group l / 2.
ESIMD_INLINE U16 dup(es::simd<uint32_t, 8> v) SYCL_ESIMD_FUNCTION {
    U16 r;
    r.template select<8, 2>(0) = v;
    r.template select<8, 2>(1) = v;
    return r;
}

// Weights per lane and row that are decoded at once: 16 / kPart parts per block.
template <uint32_t T>
inline constexpr int kPart = T == GGML_IQ3_XXS ? 8 : 4;

// One weight row of a block, three registers. Column c = 0 .. 15 is relative to the lane's 16 columns.
template <uint32_t T>
struct Row {
    U16 a;       // IQ2: SLM byte addresses of the grid entries of columns 0-7 (low half) and 8-15 (high half);
                 // IQ3_XXS: grid index of columns 4 i .. 4 i + 3 in byte i; IQ1_S: 2-bit code of column c at bit 2 c
    U16 s;       // IQ2, IQ3: sign of column c at bit c; IQ1_S: delta - 1 as float bits
    F16 scale;   // db (IQ2, IQ3) or dl (IQ1_S)

    // odd = lane & 1.
    ESIMD_INLINE void prepare(es::simd<uint32_t, kDw<T>> d, U16 odd) SYCL_ESIMD_FUNCTION {
        auto half = d.template bit_cast_view<sycl::half>();
        es::simd<float, 1> head = half.template select<1, 1>(1);
        const float hd = head[0];
        const F16 df = hd;
        const U16 sh = odd * 16u;
        if constexpr (T == GGML_IQ1_S) {
            auto words = d.template bit_cast_view<uint16_t>();
            const U16 qh = dup(es::simd<uint32_t, 8>(words.template select<8, 1>(18)));
            const U16 lo = dup(d.template select<8, 1>(1)) >> sh, hi = qh >> U16(odd * 6u);
            a = codes(U16((lo & 255u) | ((hi & 7u) << 8u)));
            a |= codes(U16(((lo >> 8u) & 255u) | (((hi >> 3u) & 7u) << 8u))) << 16u;
            F16 off = -0.875f;
            off.merge(F16(-1.125f), (qh & 0x8000u) != 0u);
            s = U16(off.template bit_cast_view<uint32_t>());
            const U16 e = ((qh >> 12u) & 7u) * 2u + 1u;
            scale = df * F16(e);
        } else {
            U16 n;
            if constexpr (T == GGML_IQ2_XXS) {
                const U16 lo = dup(d.template select<8, 2>(1)) >> sh, sv = dup(d.template select<8, 2>(2));
                a = ((lo & 255u) << 3u) | (((lo >> 8u) & 255u) << 19u);
                s = signs14(sv, odd);
                n = sv >> 28u;
            } else if constexpr (T == GGML_IQ2_XS) {
                auto bytes = d.template bit_cast_view<uint8_t>();
                U16 q2 = dup(d.template select<8, 2>(1));
                q2.merge(dup(d.template select<8, 2>(2)), odd != 0u);
                // Two uint16_t codes per lane: 9-bit grid index + 7 sign bits. Each 64-bit grid entry is 8 bytes.
                a = ((q2 & 511u) << 3u) | (((q2 >> 16u) & 511u) << 19u);
                const U16 sv = ((q2 >> 9u) & 127u) | ((q2 >> 18u) & 0x3f80u);
                s = signs14(sv, U16(0u));
                n = (dup(es::simd<uint32_t, 8>(bytes.template select<8, 1>(17 * 4))) >> U16(odd * 4u)) & 15u;
            } else if constexpr (T == GGML_IQ2_S) {
                auto bytes = d.template bit_cast_view<uint8_t>();
                const U16 lo = dup(d.template select<8, 1>(1)) >> sh;
                const U16 hi = dup(es::simd<uint32_t, 8>(bytes.template select<8, 1>(17 * 4))) >> U16(odd * 4u);
                a = (((lo & 255u) | ((hi & 3u) << 8u)) << 3u) | ((((lo >> 8u) & 255u) | ((hi & 12u) << 6u)) << 19u);
                s = dup(d.template select<8, 1>(9)) >> sh;
                n = (dup(es::simd<uint32_t, 8>(bytes.template select<8, 1>(19 * 4))) >> U16(odd * 4u)) & 15u;
            } else {
                const U16 sv = dup(d.template select<8, 1>(17));
                a = U16(d.template select<16, 1>(1));
                s = signs14(sv, odd);
                n = sv >> 28u;
            }
            F16 f = F16(n);
            f = f + 0.5f;
            f = df * f;
            scale = f * (T == GGML_IQ3_XXS ? 0.5f : 0.25f);
        }
    }

    // Weights of columns P * kPart + j of every lane: w[j * 16 + lane].
    template <int P>
    ESIMD_INLINE void expand(es::simd<float, kPart<T> * 16>& w) SYCL_ESIMD_FUNCTION {
        if constexpr (T == GGML_IQ1_S) {
            const F16 off = s.template bit_cast_view<float>();
#pragma unroll
            for (int j = 0; j < kPart<T>; ++j) {
                F16 v = F16(U16((a >> uint32_t(2 * (P * kPart<T> + j))) & 3u));
                v = v + off;     // exact, so equal to float(code - 1) + delta
                w.template select<16, 1>(j * 16) = scale * v;
            }
        } else {
#pragma unroll
            for (int g = 0; g < kPart<T> / 4; ++g) {
                const int D = P * (kPart<T> / 4) + g;   // columns 4 D .. 4 D + 3
                U16 grid;
                if constexpr (T == GGML_IQ3_XXS) {
                    grid = es::slm_gather<uint32_t, 16>(U16(((a >> uint32_t(8 * D)) & 255u) << 2u));
                } else {
                    auto addr = a.template bit_cast_view<uint16_t>();
                    const U16 at = addr.template select<16, 2>(D >> 1);
                    grid = es::slm_gather<uint32_t, 16>(U16(at + uint32_t(4 * (D & 1))));
                }
                auto gb = grid.template bit_cast_view<uint8_t>();
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    F16 v = gb.template select<16, 4>(j);
                    v = scale * v;
                    auto bits = v.template bit_cast_view<uint32_t>();
                    bits ^= (s << uint32_t(31 - (4 * D + j))) & 0x80000000u;   // * (+-1.0f)
                    w.template select<16, 1>((g * 4 + j) * 16) = v;
                }
            }
        }
    }

private:
    // IQ1_S: the eight 2-bit codes of packed grid entry idx.
    ESIMD_INLINE static U16 codes(U16 idx) SYCL_ESIMD_FUNCTION {
        U16 c = es::slm_gather<uint32_t, 16>(U16((idx >> 1u) << 2u));
        c >>= U16((idx & 1u) << 4u);
        return U16(c & 0xffffu);
    }
    // Two 7-bit sign groups to 16 sign bits: ksigns_iq2xs[i] = i | parity(i) << 7.
    ESIMD_INLINE static U16 signs14(U16 sv, U16 odd) SYCL_ESIMD_FUNCTION {
        const U16 v = sv >> U16(odd * 14u);
        const U16 i0 = v & 127u, i1 = (v >> 7u) & 127u;
        const U16 p0 = es::cbit(i0), p1 = es::cbit(i1);
        return U16(i0 | ((p0 & 1u) << 7u) | (i1 << 8u) | ((p1 & 1u) << 15u));
    }
};

// Column (within the part) of the p-th weight in the order of visit_block.
template <uint32_t T>
inline constexpr int column(int p) noexcept {
    return T == GGML_IQ3_XXS ? (p >> 1) + 4 * (p & 1) : p;
}

inline constexpr int kTiers[] = {1, 2, 3, 4, 6, 8, 10, 12};   // hits a thread's code path is unrolled for
static_assert(kTiers[std::size(kTiers) - 1] == kMaxGroup && kTiers[5] == kMinGroupCap);

template <uint32_t T, bool GATE>
struct LlMoePfFastKernel {
    static constexpr int ROWS = GATE ? kFf : kEmbd, KD = GATE ? kEmbd : kFf, NB = KD / 256;
    static constexpr int NM = 4;                         // weight rows per thread: g0 g1 u0 u1, or d0 .. d3
    static constexpr int NR = GATE ? NM / 2 : NM;        // output rows per thread
    static constexpr int PW = kPart<T>, CAP = group_hits(T);
    static constexpr int XH = PW == 4 ? 2 : 1;           // hits whose X is in registers at once
    static constexpr int WGS = ROWS / (NR * kWgThreads); // work-groups per group of hits
    static constexpr int BB = block_bytes(T), GRID = grid_bytes(T);
    static_assert(KD % 256 == 0 && ROWS % (NR * kWgThreads) == 0 && GRID % (kWgThreads * 4) == 0);
    static_assert(sizeof(typename dsv41_lossless_hits_mr::detail::Grid<T>::Type) *
                  dsv41_lossless_hits_mr::detail::Grid<T>::N == size_t(GRID));

    const uint8_t *w0, *w1;   // gate and up, or down and null
    size_t stride0, stride1;
    const float* x;
    float* out;
    const Group* groups;
    const Hit* hits;
    const uint32_t* grid;
    float limit;
    float zero;               // + 0.0f, opaque to the compiler, which would otherwise drop the final addition

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return dsv41_ll_pf_fast::grf128(); }

    // Part P of block b: decode it for the four rows, then every hit's X registers feed all four.
    template <int P, int C>
    ESIMD_INLINE void part(Row<T> (&row)[NM], es::simd<uint32_t, 16> xoff, U16 lanes, int b,
                           es::simd<float, NM * 16> (&acc)[C]) const SYCL_ESIMD_FUNCTION {
        es::simd<float, PW * 16> w[NM];
#pragma unroll
        for (int m = 0; m < NM; ++m) row[m].template expand<P>(w[m]);
        const U16 col = lanes + uint32_t(b * 1024 + P * PW * 4);
#pragma unroll
        for (int c = 0; c < C; c += XH) {
            es::simd<float, PW * 16> xv[XH];
#pragma unroll
            for (int i = 0; i < XH; ++i)
                if (c + i < C) {
                    const uint32_t o = xoff[c + i];
                    const U16 at = col + o;
#pragma unroll
                    for (int g = 0; g < PW / 4; ++g)
                        xv[i].template select<64, 1>(g * 64) = es::gather<float, 64, 4>(x, U16(at + uint32_t(g * 16)));
                }
#pragma unroll
            for (int p = 0; p < PW; ++p)
#pragma unroll
                for (int i = 0; i < XH; ++i)
                    if (c + i < C)
#pragma unroll
                        for (int m = 0; m < NM; ++m)
                            acc[c + i].template select<16, 1>(m * 16) =
                                esx::fma(F16(w[m].template select<16, 1>(column<T>(p) * 16)),
                                         F16(xv[i].template select<16, 1>(column<T>(p) * 16)),
                                         F16(acc[c + i].template select<16, 1>(m * 16)));
        }
    }

    template <int C>
    ESIMD_INLINE void run(uint32_t expert, uint32_t first, uint32_t count, uint32_t row0) const SYCL_ESIMD_FUNCTION {
        const U16 lane(0u, 1u);
        // Lanes past the last hit repeat it; their results are never stored.
        const U16 at = (es::min<uint32_t>(lane, U16(count - 1u)) + first) * uint32_t(sizeof(Hit));
        es::simd<uint32_t, 32> rec = es::gather<uint32_t, 32, 2>(reinterpret_cast<const uint32_t*>(hits), at);
        const U16 slot = rec.template select<16, 1>(0) >> 16u;
        const U16 in = GATE ? U16(rec.template select<16, 1>(0) & 0xffffu) : slot;
        const U16 xoff = in * uint32_t(KD * 4);
        const size_t rb = size_t(NB) * BB;
        const uint8_t* p0 = w0 + size_t(expert) * stride0 + size_t(row0) * rb;
        const uint8_t* p1 = GATE ? w1 + size_t(expert) * stride1 + size_t(row0) * rb : p0 + 2 * rb;
        const U16 odd = lane & 1u, lanes = lane * 64u;
        es::simd<float, NM * 16> acc[C];
#pragma unroll
        for (int c = 0; c < C; ++c) acc[c] = 0.0f;
#pragma unroll 1
        for (int b = 0; b < NB; ++b) {
            Row<T> row[NM];
            {
                es::simd<uint32_t, kDw<T> + 1> raw[NM];
#pragma unroll
                for (int m = 0; m < NM; ++m) load_raw<T>((m < 2 ? p0 : p1) + size_t(m & 1) * rb + b * BB, raw[m]);
#pragma unroll
                for (int m = 0; m < NM; ++m)
                    row[m].prepare(align_block<T>((m < 2 ? p0 : p1) + size_t(m & 1) * rb + b * BB, raw[m]), odd);
            }
            part<0, C>(row, xoff, lanes, b, acc);
            part<1, C>(row, xoff, lanes, b, acc);
            if constexpr (PW == 4) {
                part<2, C>(row, xoff, lanes, b, acc);
                part<3, C>(row, xoff, lanes, b, acc);
            }
        }
        es::simd<float, NM * 16> v = 0.0f;   // [weight row][hit]
#pragma unroll
        for (int c = 0; c < C; ++c)
#pragma unroll
            for (int m = 0; m < NM; ++m)
                v[m * 16 + c] = dsv41_ll_pf_fast::reduce16(acc[c].template select<16, 1>(m * 16)) + zero;
        const es::simd_mask<16> live = lane < count;
        const U16 to = (slot * uint32_t(ROWS) + row0) * 4u;
        if constexpr (GATE) {
            const es::simd<float, 32> y = dsv41_ll_pf_fast::swiglu<32>(
                es::simd<float, 32>(v.template select<32, 1>(0)), es::simd<float, 32>(v.template select<32, 1>(32)), limit);
            es::scatter<float, 32, 2>(out, to, y, live);
        } else {
            es::simd<uint32_t, 16> wb = rec.template select<16, 1>(16);
            const F16 weight = wb.template bit_cast_view<float>();
#pragma unroll
            for (int m = 0; m < NM; ++m) v.template select<16, 1>(m * 16) = v.template select<16, 1>(m * 16) * weight;
            es::scatter<float, 64, 4>(out, to, v, live);
        }
    }
    template <int I>
    ESIMD_INLINE void dispatch(uint32_t expert, uint32_t first, uint32_t count, uint32_t row0) const SYCL_ESIMD_FUNCTION {
        constexpr int C = kTiers[I];
        if constexpr (C == CAP) {
            run<C>(expert, first, count, row0);
        } else {
            if (count <= uint32_t(C)) run<C>(expert, first, count, row0);
            else dispatch<I + 1>(expert, first, count, row0);
        }
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<uint32_t(GRID)>();
        const uint32_t tid = uint32_t(it.get_local_id(0)), wg = uint32_t(it.get_group(0));
        constexpr int PART = GRID / (kWgThreads * 4);   // dwords of the grid this thread copies
        es::slm_block_store<uint32_t, PART>(tid * uint32_t(PART * 4), es::block_load<uint32_t, PART>(grid + tid * PART));
        es::barrier();
        // The chunks of one expert take turns on each row block.
        const uint32_t g = wg / uint32_t(WGS);
        const es::simd<uint32_t, 4> self = es::block_load<uint32_t, 4>(reinterpret_cast<const uint32_t*>(groups + g));
        const uint32_t chunk = self[2], chunks = self[3], turn = chunk * uint32_t(WGS) + wg % uint32_t(WGS);
        const uint32_t block = turn / chunks, pick = turn - block * chunks;
        const es::simd<uint32_t, 4> rec =
            es::block_load<uint32_t, 4>(reinterpret_cast<const uint32_t*>(groups + (g - chunk + pick)));
        const uint32_t ef = rec[0], count = rec[1];
        dispatch<0>(ef & 0xffffu, ef >> 16, count, (block * uint32_t(kWgThreads) + tid) * uint32_t(NR));
    }
};

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG) && !defined(B70_NO_FMA) && !defined(INK_NO_FMA)
// Wave-47A. X block b of the group's hits lies in SLM buffer b & 1 as [hit][column 0 .. 15][lane]. Each of the first 2 C
// threads stages 8 lanes of one hit. At the top of block b every thread has
// staged block b and finished block b - 1, and signals; between signal and wait it loads and decodes its weights and loads
// the X of block b + 1, which then overwrites the buffer of block b - 1.
template <uint32_t T, bool GATE>
struct LlMoePfFastV2Kernel {
    static constexpr int ROWS = GATE ? kFf : kEmbd, KD = GATE ? kEmbd : kFf, NB = KD / 256;
    static constexpr int NM = 4, NR = GATE ? NM / 2 : NM;   // weight rows and output rows per thread, as in V1
    static constexpr int CAP = 12;                          // hits per thread, every format
    static constexpr int PW = kPart<T>, PARTS = 16 / PW;    // weights per lane and row decoded at once
    static constexpr bool EARLY = PW == 4;                  // decode part 0 before the wait; PW == 8 would spill
    static constexpr int WGS = ROWS / (NR * kWgThreads);
    static constexpr int BB = block_bytes(T), GRID = grid_bytes(T);
    static constexpr int XBUF = CAP * 1024;                 // bytes of one X buffer
    static_assert(KD % 256 == 0 && ROWS % (NR * kWgThreads) == 0 && GRID % (kWgThreads * 4) == 0);
    static_assert(CAP == kMaxGroup && CAP >= kMinGroupCap && 2 * CAP <= kWgThreads);

    const uint8_t *w0, *w1;   // gate and up, or down and null
    size_t stride0, stride1;
    const float* x;
    float* out;
    const Group* groups;
    const Hit* hits;
    const uint32_t* grid;
    float limit;
    float zero;               // as in V1

    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return dsv41_ll_pf_fast::grf128(); }

    // Weights of columns P * PW + j, bits as Row::expand. IQ1_S selects one of its three products (codes are 0, 1, 2); the
    // others give the sign to the scale (a select) instead of the product.
    // SEL = false is V1's xor: IQ3_XXS with CAP hits has no registers for the negated scales.
    template <int P, bool SEL>
    ESIMD_INLINE static void expand(Row<T>& row, es::simd<float, PW * 16>& w) SYCL_ESIMD_FUNCTION {
        if constexpr (T == GGML_IQ1_S) {
            const F16 off = row.s.template bit_cast_view<float>();
            const F16 v0 = row.scale * off, v1 = row.scale * F16(off + 1.0f), v2 = row.scale * F16(off + 2.0f);
#pragma unroll
            for (int j = 0; j < PW; ++j) {
                F16 v = v0;
                v.merge(v1, (row.a & (1u << uint32_t(2 * (P * PW + j)))) != 0u);
                v.merge(v2, (row.a & (2u << uint32_t(2 * (P * PW + j)))) != 0u);
                w.template select<16, 1>(j * 16) = v;
            }
        } else if constexpr (!SEL) {
            row.template expand<P>(w);
        } else {
#pragma unroll
            for (int g = 0; g < PW / 4; ++g) {
                const int D = P * (PW / 4) + g;   // columns 4 D .. 4 D + 3
                U16 word;
                if constexpr (T == GGML_IQ3_XXS) {
                    word = es::slm_gather<uint32_t, 16>(U16(((row.a >> uint32_t(8 * D)) & 255u) << 2u));
                } else {
                    auto addr = row.a.template bit_cast_view<uint16_t>();
                    const U16 at = addr.template select<16, 2>(D >> 1);
                    word = es::slm_gather<uint32_t, 16>(U16(at + uint32_t(4 * (D & 1))));
                }
                auto bytes = word.template bit_cast_view<uint8_t>();
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const F16 v = bytes.template select<16, 4>(j);
                    F16 scale = row.scale;
                    scale.merge(F16(-row.scale), (row.s & (1u << uint32_t(4 * D + j))) != 0u);
                    w.template select<16, 1>((g * 4 + j) * 16) = scale * v;
                }
            }
        }
    }
    template <int P, int C>
    ESIMD_INLINE static void expand_rows(Row<T> (&row)[NM], es::simd<float, PW * 16> (&w)[NM]) SYCL_ESIMD_FUNCTION {
#pragma unroll
        for (int m = 0; m < NM; ++m) expand<P, PW == 4 || C < CAP>(row[m], w[m]);
    }
    // Every hit's X registers of part P feed all four rows.
    template <int P, int C>
    ESIMD_INLINE static void mac(es::simd<float, PW * 16> (&w)[NM], int b, es::simd<float, NM * 16> (&acc)[C])
        SYCL_ESIMD_FUNCTION {
        // Hits whose X is in registers at once: 2 where they fit without spills.
        constexpr int XH = PW == 4 || (P == PARTS - 1 && C < CAP) ? 2 : 1;
        const uint32_t base = uint32_t(GRID) + uint32_t(b & 1) * uint32_t(XBUF) + uint32_t(P * PW * 64);
#pragma unroll
        for (int c = 0; c < C; c += XH) {
            es::simd<float, PW * 16> xv[XH];
#pragma unroll
            for (int i = 0; i < XH; ++i)
                if (c + i < C)
#pragma unroll
                    for (int g = 0; g < PW / 4; ++g)
                        xv[i].template select<64, 1>(g * 64) =
                            es::slm_block_load<float, 64>(base + uint32_t((c + i) * 1024 + g * 256));
#pragma unroll
            for (int p = 0; p < PW; ++p)
#pragma unroll
                for (int i = 0; i < XH; ++i)
                    if (c + i < C)
#pragma unroll
                        for (int m = 0; m < NM; ++m)
                            acc[c + i].template select<16, 1>(m * 16) =
                                esx::fma(F16(w[m].template select<16, 1>(column<T>(p) * 16)),
                                         F16(xv[i].template select<16, 1>(column<T>(p) * 16)),
                                         F16(acc[c + i].template select<16, 1>(m * 16)));
        }
    }
    ESIMD_INLINE static void load_x(const float* p, es::simd<float, 128>& v) SYCL_ESIMD_FUNCTION {
        v.template select<64, 1>(0) = es::block_load<float, 64>(p);
        v.template select<64, 1>(64) = es::block_load<float, 64>(p + 64);
    }
    ESIMD_INLINE static void store_x(uint32_t at, int b, es::simd<float, 128> v) SYCL_ESIMD_FUNCTION {
        es::slm_scatter<float, 128, 8>(U16(at + uint32_t(b & 1) * uint32_t(XBUF), 64u), v);
    }

    template <int C>
    ESIMD_INLINE void run(uint32_t tid, uint32_t expert, uint32_t first, uint32_t count, uint32_t row0) const
        SYCL_ESIMD_FUNCTION {
        // This thread stages lanes 8 h .. 8 h + 7 of hit c. Hits past the last one repeat it and are never stored.
        const uint32_t c0 = tid >> 1, h = tid & 1u;
        const bool stages = tid < uint32_t(2 * C);
        const float* mine = x;
        if (stages) {
            const uint32_t pick = first + (c0 < count ? c0 : count - 1u);
            const es::simd<uint32_t, 1> r = es::block_load<uint32_t, 1>(reinterpret_cast<const uint32_t*>(hits + pick));
            const uint32_t ts = r[0], in = GATE ? ts & 0xffffu : ts >> 16;
            mine = x + size_t(in) * size_t(KD) + h * 128u;
        }
        const uint32_t my_slm = uint32_t(GRID) + c0 * 1024u + h * 32u;
        const size_t rb = size_t(NB) * BB;
        const uint8_t* p0 = w0 + size_t(expert) * stride0 + size_t(row0) * rb;
        const uint8_t* p1 = GATE ? w1 + size_t(expert) * stride1 + size_t(row0) * rb : p0 + 2 * rb;
        if (stages) {
            es::simd<float, 128> v;
            load_x(mine, v);
            store_x(my_slm, 0, v);
        }
        es::simd<float, NM * 16> acc[C];
#pragma unroll
        for (int c = 0; c < C; ++c) acc[c] = 0.0f;
#pragma unroll 1
        for (int b = 0; b < NB; ++b) {
            es::fence<es::memory_kind::local, es::fence_flush_op::none, es::fence_scope::group>();
            esx::split_barrier<esx::split_barrier_action::signal>();
            const bool more = stages && b + 1 < NB;
            es::simd<float, 128> next;
            if (more) load_x(mine + (b + 1) * 256, next);
            Row<T> row[NM];
            {
                es::simd<uint32_t, kDw<T> + 1> raw[NM];
#pragma unroll
                for (int m = 0; m < NM; ++m) load_raw<T>((m < 2 ? p0 : p1) + size_t(m & 1) * rb + b * BB, raw[m]);
                const U16 odd = U16(0u, 1u) & 1u;
#pragma unroll
                for (int m = 0; m < NM; ++m)
                    row[m].prepare(align_block<T>((m < 2 ? p0 : p1) + size_t(m & 1) * rb + b * BB, raw[m]), odd);
            }
            es::simd<float, PW * 16> w[NM];
            if constexpr (EARLY) expand_rows<0, C>(row, w);
            esx::split_barrier<esx::split_barrier_action::wait>();
            if (more) store_x(my_slm, b + 1, next);
            if constexpr (!EARLY) expand_rows<0, C>(row, w);
            mac<0, C>(w, b, acc);
            expand_rows<1, C>(row, w);
            mac<1, C>(w, b, acc);
            if constexpr (PARTS == 4) {
                expand_rows<2, C>(row, w);
                mac<2, C>(w, b, acc);
                expand_rows<3, C>(row, w);
                mac<3, C>(w, b, acc);
            }
        }
        es::simd<float, NM * 16> v = 0.0f;   // [weight row][hit]
#pragma unroll
        for (int c = 0; c < C; ++c)
#pragma unroll
            for (int m = 0; m < NM; ++m)
                v[m * 16 + c] = dsv41_ll_pf_fast::reduce16(acc[c].template select<16, 1>(m * 16)) + zero;
        const U16 lane(0u, 1u);
        const U16 at = (es::min<uint32_t>(lane, U16(count - 1u)) + first) * uint32_t(sizeof(Hit));
        es::simd<uint32_t, 32> rec = es::gather<uint32_t, 32, 2>(reinterpret_cast<const uint32_t*>(hits), at);
        const U16 slot = rec.template select<16, 1>(0) >> 16u;
        const es::simd_mask<16> live = lane < count;
        const U16 to = (slot * uint32_t(ROWS) + row0) * 4u;
        if constexpr (GATE) {
            const es::simd<float, 32> y = dsv41_ll_pf_fast::swiglu<32>(
                es::simd<float, 32>(v.template select<32, 1>(0)), es::simd<float, 32>(v.template select<32, 1>(32)), limit);
            es::scatter<float, 32, 2>(out, to, y, live);
        } else {
            es::simd<uint32_t, 16> wb = rec.template select<16, 1>(16);
            const F16 weight = wb.template bit_cast_view<float>();
#pragma unroll
            for (int m = 0; m < NM; ++m) v.template select<16, 1>(m * 16) = v.template select<16, 1>(m * 16) * weight;
            es::scatter<float, 64, 4>(out, to, v, live);
        }
    }
    template <int I>
    ESIMD_INLINE void dispatch(uint32_t tid, uint32_t expert, uint32_t first, uint32_t count, uint32_t row0) const
        SYCL_ESIMD_FUNCTION {
        constexpr int C = kTiers[I];
        if constexpr (C == CAP) {
            run<C>(tid, expert, first, count, row0);
        } else {
            if (count <= uint32_t(C)) run<C>(tid, expert, first, count, row0);
            else dispatch<I + 1>(tid, expert, first, count, row0);
        }
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<uint32_t(GRID + 2 * XBUF)>();
        const uint32_t tid = uint32_t(it.get_local_id(0)), wg = uint32_t(it.get_group(0));
        constexpr int PART = GRID / (kWgThreads * 4);   // dwords of the grid this thread copies
        es::slm_block_store<uint32_t, PART>(tid * uint32_t(PART * 4), es::block_load<uint32_t, PART>(grid + tid * PART));
        if constexpr (EARLY) es::barrier();   // the first decode precedes the first wait
        // The chunks of one expert take turns on each row block, as in V1.
        const uint32_t g = wg / uint32_t(WGS);
        const es::simd<uint32_t, 4> self = es::block_load<uint32_t, 4>(reinterpret_cast<const uint32_t*>(groups + g));
        const uint32_t chunk = self[2], chunks = self[3], turn = chunk * uint32_t(WGS) + wg % uint32_t(WGS);
        const uint32_t block = turn / chunks, pick = turn - block * chunks;
        const es::simd<uint32_t, 4> rec =
            es::block_load<uint32_t, 4>(reinterpret_cast<const uint32_t*>(groups + (g - chunk + pick)));
        const uint32_t ef = rec[0], count = rec[1];
        dispatch<0>(tid, ef & 0xffffu, ef >> 16, count, (block * uint32_t(kWgThreads) + tid) * uint32_t(NR));
    }
};
#endif

// ---- Plan upload: a ring of pinned host slots and device slots. A slot is rewritten only after the last kernel that read it. ----
inline constexpr size_t kRing = 8;
struct Cache {
    sycl::context ctx;
    sycl::device dev;
    std::mutex mu;
    uint8_t *host = nullptr, *device = nullptr;
    std::array<std::optional<sycl::event>, kRing> busy{};
    size_t next = 0, last = 0;
    int last_groups = 0;                 // 0: no plan to reuse
    int last_cap = 0;                    // hits per group it was built for
    std::optional<sycl::queue> last_queue;
    std::vector<EpHit> last_hits;
    uint64_t uploads = 0, reuses = 0;    // read by the tests

    explicit Cache(sycl::queue& q) : ctx(q.get_context()), dev(q.get_device()) { last_hits.reserve(size_t(kMaxHits)); }
    Cache(const Cache&) = delete;
    Cache& operator=(const Cache&) = delete;
};
// Entries live until the process ends, like the plan cache of deepseek41_lossless_hits_mr.hpp.
inline Cache& cache(sycl::queue& q) {
    static std::mutex mu;
    static std::deque<Cache> entries;
    std::lock_guard<std::mutex> lock(mu);
    const sycl::context ctx = q.get_context();
    const sycl::device dev = q.get_device();
    for (auto& e : entries)
        if (e.ctx == ctx && e.dev == dev) return e;
    uint8_t* host = nullptr;
    uint8_t* device = nullptr;
    try {
        host = sycl::malloc_host<uint8_t>(kRing * kMetaBytes, ctx);
        device = sycl::malloc_device<uint8_t>(kRing * kMetaBytes, dev, ctx);
        if (!host || !device) throw std::bad_alloc();
        Cache& c = entries.emplace_back(q);
        c.host = host;
        c.device = device;
        return c;
    } catch (...) {
        if (host) sycl::free(host, ctx);
        if (device) sycl::free(device, ctx);
        throw;
    }
}
inline bool same_hits(const std::vector<EpHit>& a, const EpHit* b, int n) noexcept {
    if (a.size() != size_t(n)) return false;
    for (int i = 0; i < n; ++i)
        if (a[size_t(i)].token_idx != b[i].token_idx || a[size_t(i)].local_expert != b[i].local_expert ||
            std::memcmp(&a[size_t(i)].weight, &b[i].weight, sizeof(float)))
            return false;
    return true;
}

template <class Kernel, uint32_t T>
inline void submit_kernel(sycl::queue& q, const uint8_t* w0, size_t stride0, const uint8_t* w1, size_t stride1, const float* x,
                   float* out, const EpHit* hits, int n_hits, float limit) {
    namespace mrd = dsv41_lossless_hits_mr::detail;
    const auto* lut = iquant_detail::device_lut(q);
    if (!lut) throw std::bad_alloc();
    const uint16_t* packed = T == GGML_IQ1_S ? mrd::packed_iq1_lut(q) : nullptr;
    const auto* grid = reinterpret_cast<const uint32_t*>(mrd::Grid<T>::global(lut, packed));

    Cache& c = cache(q);
    std::lock_guard<std::mutex> lock(c.mu);
    // The down pass of a block reuses the plan its gate/up pass uploaded on the same in-order queue, unless the group size
    // of its format differs.
    if (c.last_groups && c.last_cap == Kernel::CAP && c.last_queue && *c.last_queue == q && same_hits(c.last_hits, hits, n_hits)) {
        ++c.reuses;
    } else {
        const size_t slot = c.next;
        c.next = (slot + 1) % kRing;
        c.last_groups = 0;
        if (c.busy[slot]) {
            c.busy[slot]->wait_and_throw();
            c.busy[slot].reset();
        }
        uint8_t* h = c.host + slot * kMetaBytes;
        const int n_groups = build_plan(hits, n_hits, Kernel::CAP, reinterpret_cast<Group*>(h),
                                        reinterpret_cast<Hit*>(h + kHitOffset));
        c.last_hits.assign(hits, hits + n_hits);
        c.busy[slot] = q.memcpy(c.device + slot * kMetaBytes, h, kHitOffset + size_t(n_hits) * sizeof(Hit));
        c.last = slot;
        c.last_queue = q;
        c.last_cap = Kernel::CAP;
        c.last_groups = n_groups;
        ++c.uploads;
    }
    const uint8_t* d = c.device + c.last * kMetaBytes;
    const size_t threads = size_t(c.last_groups) * size_t(Kernel::WGS) * size_t(kWgThreads);
    c.busy[c.last] = q.parallel_for(
        sycl::nd_range<1>(threads, size_t(kWgThreads)),
        Kernel{w0, w1, stride0, stride1, x, out, reinterpret_cast<const Group*>(d),
               reinterpret_cast<const Hit*>(d + kHitOffset), grid, limit, 0.0f});
}
#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG) && !defined(B70_NO_FMA) && !defined(INK_NO_FMA)
template <uint32_t T, bool GATE, class... A>
inline void submit(sycl::queue& q, const A&... a) {
    using KernelV2 = LlMoePfFastV2Kernel<T, GATE>;
    if (v2_env_enabled()) submit_kernel<KernelV2, T>(q, a...);
    else submit_kernel<LlMoePfFastKernel<T, GATE>, T>(q, a...);
}
#endif
template <bool GATE, class... A>
inline bool submit_type(sycl::queue& q, uint32_t type, const A&... a) {
    switch (type) {
        case GGML_IQ2_XXS: submit<GGML_IQ2_XXS, GATE>(q, a...); return true;
        case GGML_IQ2_XS:  submit<GGML_IQ2_XS, GATE>(q, a...); return true;
        case GGML_IQ2_S:   submit<GGML_IQ2_S, GATE>(q, a...); return true;
        case GGML_IQ3_XXS: submit<GGML_IQ3_XXS, GATE>(q, a...); return true;
        case GGML_IQ1_S:   submit<GGML_IQ1_S, GATE>(q, a...); return true;
        default: return false;
    }
}
#endif // B70_DSV41_LL_MOE_PF_FAST_DEVICE

#ifndef B70_SHARED_HOST_ONLY
// act_out[hit * FF + row] = SwiGLU(min(gate, limit), clamp(up, -limit, limit)); arguments as in
// mr::try_launch_dsv41_routed_hits_prefill_gate_up_clamp.
[[nodiscard]] inline bool try_launch_gate_up(sycl::queue& q, uint32_t type, const uint8_t* W_gate, size_t gate_stride,
                                             const uint8_t* W_up, size_t up_stride, const float* X, float* act_out,
                                             const EpHit* hits, int n_hits, int M, int n_local_experts, int FF, int K,
                                             float clamp_limit) {
#ifdef B70_DSV41_LL_MOE_PF_FAST_DEVICE
    if (!enabled() || !pass_enabled(type, true) ||
        q.has_property<sycl::ext::oneapi::property::queue::discard_events>() ||
        !gate_up_ok(q.is_in_order(), type, W_gate, gate_stride, W_up, up_stride, X, act_out, hits, n_hits, M, n_local_experts,
                    FF, K, clamp_limit))
        return false;
    return submit_type<true>(q, type, W_gate, gate_stride, W_up, up_stride, X, act_out, hits, n_hits, clamp_limit);
#else
    (void)q; (void)type; (void)W_gate; (void)gate_stride; (void)W_up; (void)up_stride; (void)X; (void)act_out; (void)hits;
    (void)n_hits; (void)M; (void)n_local_experts; (void)FF; (void)K; (void)clamp_limit;
    return false;
#endif
}
// out[hit * E + row] = down(act_in[hit]) * hit weight; arguments as in mr::try_launch_dsv41_routed_hits_prefill_down_scale.
[[nodiscard]] inline bool try_launch_down(sycl::queue& q, uint32_t type, const uint8_t* W_down, size_t stride,
                                          const float* act_in, float* out, const EpHit* hits, int n_hits,
                                          int n_local_experts, int E, int FF) {
#ifdef B70_DSV41_LL_MOE_PF_FAST_DEVICE
    if (!enabled() || !pass_enabled(type, false) ||
        q.has_property<sycl::ext::oneapi::property::queue::discard_events>() ||
        !down_ok(q.is_in_order(), type, W_down, stride, act_in, out, hits, n_hits, n_local_experts, E, FF))
        return false;
    return submit_type<false>(q, type, W_down, stride, static_cast<const uint8_t*>(nullptr), size_t(0), act_in, out, hits,
                              n_hits, 0.0f);
#else
    (void)q; (void)type; (void)W_down; (void)stride; (void)act_in; (void)out; (void)hits; (void)n_hits;
    (void)n_local_experts; (void)E; (void)FF;
    return false;
#endif
}
#endif
} // namespace b70::dsv41_ll_moe_pf_fast
