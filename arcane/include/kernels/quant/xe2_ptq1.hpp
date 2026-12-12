#pragma once
// kernels/quant/xe2_ptq1.hpp — Wave-16M/16W Track B: register-tiled PTQ1_0 dense-trit projection.
//
// Lossless tiles use the same arithmetic as ptq10::Ptq1M1Kernel / Ptq1PrefillKernel for every (row, token):
//   lane L owns features j = 8L .. 8L+7 of each 128-feature block;
//   partial = mac(partial, trit(j), x[j]) for t = 0..7 in order; acc = mac(acc, scale(block), partial)
//   for blocks 0..K/128-1 in order; y = reduce_over_group(sg, acc, plus); then + bias, then + Y.
// What changes is only how the operands reach the registers:
//   * one subgroup owns an R-row x T-token tile: each 28-byte weight block is loaded and decoded once and
//     reused across T tokens, and each activation vector is loaded once and reused across R rows
//     (the old M > 1 path re-read every activation for every output row);
//   * Wave-16W: eight subgroups (128 work-items) per work-group, each on its own row tile, instead of one;
//   * Wave-16W: the 28-byte block arrives as ONE coalesced dword load (lane L reads dword min(L, 6)) and is
//     distributed with select_from_group: lanes 0..14 receive their two byte-lane dwords, every lane the
//     scale dword. The old path issued three scattered dword loads per lane per block;
//   * Wave-16W: the base-3 digit is extracted two bytes per integer multiply (SWAR, decode8): the bytes of
//     a dword are split into even/odd 16-bit halves, so byte * 3^digit (<= 255 * 81 < 2^16) never carries
//     into the other half. q = (byte * 3^digit) mod 256 and trit = (3 q) >> 8 - 1 are the same integers as
//     ptq10::trit_at and decode_trit below (CPU-proven over all 256 bytes x every lane by
//     tests/test_ptq1_fast_cpu.py), so every float weight is identical. Lane 15 (features 120..127: bytes
//     24/25, digits 0..3) uses per-lane multipliers 0x00030001 / 0x001b0009 that place 3^d and 3^(d+1) in
//     the two halves of one product, so all 16 lanes run the same select-free instruction stream;
//   * Wave-16W: M >= 8 outside verify mode uses an R = 2 x T = 8 tile (half the weight passes of T = 4);
//   * Wave-16W: launch_ptq1_gate_up_swiglu computes a dense FFN's gate and up rows in one launch (2R weight
//     rows per subgroup, same per-row reduction as above) and writes SwiGLU(g, u) with the exact
//     xe2_ops.hpp launch_swiglu expression, removing two launches and the d_gate/d_up round trip.
// The trit value, the multiply-add order and the subgroup reduction are unchanged, so M = 1 == M = 4 ==
// M = 38 per row and B70_PTQ1_FAST=0 (the ptq10 path, unfused) is the bit-exact A/B control.

#include "gguf.hpp"
#include "platform.hpp"
#include "dispatch_m.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace b70 {
inline void launch_swiglu(sycl::queue&, const float*, const float*, float*, int, int, bool);
}

namespace b70::ptq1 {

inline bool fast_enabled() {
    static const bool on = env_flag("B70_PTQ1_FAST", true);
    return on;
}

// Wave-16W: one gate + up + SwiGLU launch for PTQ1_0 dense FFNs (needs the fast path; B70_PTQ1_FAST=0 turns
// it off with everything else, B70_PTQ1_FUSE_GU=0 alone restores the three-launch order).
inline bool fuse_gu_enabled() {
    static const bool on = fast_enabled() && env_flag("B70_PTQ1_FUSE_GU", true);
    return on;
}

// Byte-lane geometry of a 28-byte PTQ1_0 block (ptq10::trit_position): features 0..79 live in bytes 0..15
// (digit = j / 16), 80..119 in bytes 16..23 (digit = (j - 80) / 8), 120..127 in bytes 24..25
// (digit = (j - 120) / 2); bytes 26..27 hold the FP16 scale. For lane L (features 8L..8L+7):
//   L < 10       : bytes (L & 1) * 8 + t,  digit L / 2          -> dwords (L&1)*2, (L&1)*2 + 1
//   10 <= L < 15 : bytes 16 + t,           digit L - 10         -> dwords 4, 5
//   L == 15      : byte 24 + (t & 1),      digit t / 2          -> dword 6 (with the scale)
struct LaneGeom {
    uint32_t w0, w1;  // dword indices inside the block
    uint32_t pow3;    // 3^digit for lanes 0..14
    bool tail;        // lane 15
};

inline LaneGeom lane_geom(int lane) {
    LaneGeom g{};
    g.tail = lane == 15;
    if (lane < 10) {
        g.w0 = static_cast<uint32_t>(lane & 1) * 2u;
        g.w1 = g.w0 + 1u;
        const int d = lane / 2;
        g.pow3 = d == 0 ? 1u : (d == 1 ? 3u : (d == 2 ? 9u : (d == 3 ? 27u : 81u)));
    } else if (lane < 15) {
        g.w0 = 4u;
        g.w1 = 5u;
        const int d = lane - 10;
        g.pow3 = d == 0 ? 1u : (d == 1 ? 3u : (d == 2 ? 9u : (d == 3 ? 27u : 81u)));
    } else {
        g.w0 = 6u;
        g.w1 = 6u;
        g.pow3 = 1u;
    }
    return g;
}

// Reference decode (Wave-16M): feature t (0..7) of this lane, same integer result as
// ptq10::trit_at(blk, 8 * lane + t). decode8 below must agree with it for every byte and lane.
template <int t>
[[gnu::always_inline]] inline float decode_trit(const LaneGeom& g, uint32_t w0, uint32_t w1) {
    constexpr uint32_t tail_pow = t / 2 == 0 ? 1u : (t / 2 == 1 ? 3u : (t / 2 == 2 ? 9u : 27u));
    const uint32_t word = (t < 4 || g.tail) ? w0 : w1;
    const uint32_t shift = g.tail ? 8u * static_cast<uint32_t>(t & 1) : 8u * static_cast<uint32_t>(t & 3);
    const uint32_t byte = (word >> shift) & 0xffu;
    const uint32_t p = g.tail ? tail_pow : g.pow3;
    const uint32_t q = (byte * p) & 0xffu;
    return static_cast<float>(static_cast<int>((q * 3u) >> 8) - 1);
}

// Wave-16W per-lane decode constants (loop invariant).
//   lanes 0..14: mask 0x00ff00ff, both multipliers 3^digit -> halves hold (b0, b2) * p and (b1, b3) * p;
//   lane 15    : mask 0x000000ff, multipliers 0x00030001 (3^0 | 3^1 << 16) and 0x001b0009 (3^2 | 3^3 << 16)
//                -> one byte times two powers, i.e. features (t, t + 2) of the tail lane.
struct LaneDecode {
    uint32_t src_lo, src_hi;  // subgroup lanes holding this lane's two dwords after the coalesced load
    uint32_t mask;
    uint32_t p_lo, p_hi;
};

inline LaneDecode lane_decode(int lane) {
    const LaneGeom g = lane_geom(lane);
    LaneDecode d{};
    d.src_lo = g.w0;
    d.src_hi = g.w1;
    if (g.tail) {
        d.mask = 0x000000ffu;
        d.p_lo = 0x00030001u;
        d.p_hi = 0x001b0009u;
    } else {
        d.mask = 0x00ff00ffu;
        d.p_lo = g.pow3;
        d.p_hi = g.pow3;
    }
    return d;
}

// 3 * q for two bytes at once: low half 3 * q(even byte), high half 3 * q(odd-pair byte), q = byte * p mod 256.
[[gnu::always_inline]] inline uint32_t swar_q3(uint32_t bytes, uint32_t mask, uint32_t p) {
    return (((bytes & mask) * p) & 0x00ff00ffu) * 3u;
}

// (3 q) >> 8 of each half, as the float weight trit - 1. High half: 3 q << 16 < 2^26, so >> 24 needs no mask.
[[gnu::always_inline]] inline float trit_low(uint32_t q3) {
    return static_cast<float>(static_cast<int>((q3 >> 8) & 3u) - 1);
}
[[gnu::always_inline]] inline float trit_high(uint32_t q3) {
    return static_cast<float>(static_cast<int>(q3 >> 24) - 1);
}

// All eight weights of this lane for one block; w[t] == decode_trit<t>(lane_geom(lane), dword w0, dword w1).
[[gnu::always_inline]] inline void decode8(const LaneDecode& d, uint32_t lo, uint32_t hi, float (&w)[8]) {
    const uint32_t a = swar_q3(lo, d.mask, d.p_lo);        // t = 0 (low), 2 (high)
    const uint32_t b = swar_q3(lo >> 8, d.mask, d.p_lo);   // t = 1, 3
    const uint32_t c = swar_q3(hi, d.mask, d.p_hi);        // t = 4, 6
    const uint32_t e = swar_q3(hi >> 8, d.mask, d.p_hi);   // t = 5, 7
    w[0] = trit_low(a);
    w[1] = trit_low(b);
    w[2] = trit_high(a);
    w[3] = trit_high(b);
    w[4] = trit_low(c);
    w[5] = trit_low(e);
    w[6] = trit_high(c);
    w[7] = trit_high(e);
}

// Subgroups per work-group (128 work-items). Tile choice never changes the arithmetic.
inline constexpr int kWgSg = 8;

// R rows x T tokens per subgroup. GU: W is ffn_gate, W2 is ffn_up; the subgroup carries 2R weight rows
// (gate rows 0..R-1, up rows R..2R-1) and writes Y = SwiGLU(gate, up) for its R rows.
template <int R, int T, bool GU>
struct Ptq1TileKernel {
    const uint8_t* W;
    const uint8_t* W2;
    const float* X;
    float* Y;
    const float* bias;
    int N, K, M;
    bool add_to_y;
    size_t row_tiles;
    size_t row_groups;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const size_t wg = static_cast<size_t>(it.get_group(0));
        auto sg = it.get_sub_group();
        // Row groups fastest: neighbouring work-groups share the same activation tile in L1/L2.
        const size_t tile = (wg % row_groups) * static_cast<size_t>(kWgSg) +
                            static_cast<size_t>(sg.get_group_linear_id());
        run<false>(sg, tile, (wg / row_groups) * T, nullptr, 0);
    }

    // #336 keeps the lane-local FP32 dot, reduction and epilogue in one source of truth.
    template <bool Paired>
    void run(sycl::sub_group sg, size_t tile, size_t first_tok, float* q_gate, int hd) const {
        if (tile >= row_tiles) return;  // subgroup-uniform, no work-group barriers
        constexpr int NW = GU ? 2 * R : R;
        constexpr int step = Paired ? 2 : 1;
        static_assert(NW % step == 0);
        const size_t first_row = tile * static_cast<size_t>(R);
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const LaneDecode ld = lane_decode(lane);
        const size_t blocks = static_cast<size_t>(K / 128);
        const size_t last_row = static_cast<size_t>(N - 1), last_tok = static_cast<size_t>(M - 1);
        // Two independent 28-byte blocks in one SG16 load. Lanes 7/15 duplicate
        // the adjacent scale word, never reading a byte past the last block.
        const size_t own = static_cast<size_t>(sycl::min(Paired ? lane & 7 : lane, 6));
        const uint32_t* wrow[NW / step];
#pragma unroll
        for (int i = 0; i < NW / step; ++i) {
            const int r = i * step + (Paired ? lane / 8 : 0);
            const size_t row = sycl::min(first_row + static_cast<size_t>(r % R), last_row);
            const uint8_t* base = (GU && r >= R) ? W2 : W;
            wrow[i] = reinterpret_cast<const uint32_t*>(base + row * blocks * 28u) + own;
        }
        const float* xrow[T];
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const size_t tok = sycl::min(first_tok + static_cast<size_t>(k), last_tok);
            xrow[k] = X + tok * static_cast<size_t>(K) + static_cast<size_t>(lane) * 8u;
        }

        float acc[NW][T];
#pragma unroll
        for (int r = 0; r < NW; ++r)
#pragma unroll
            for (int k = 0; k < T; ++k) acc[r][k] = 0.0f;

        for (size_t b = 0; b < blocks; ++b) {
            float w[NW][8];
            float scale[NW];
#pragma unroll
            for (int i = 0; i < NW / step; ++i) {
                const uint32_t v = wrow[i][b * 7u];
#pragma unroll
                for (int half = 0; half < step; ++half) {
                    const int r = i * step + half;
                    const uint32_t src = 8u * half;
                    const uint32_t lo = sycl::select_from_group(sg, v, src + ld.src_lo);
                    const uint32_t hi = sycl::select_from_group(sg, v, src + ld.src_hi);
                    const uint32_t sw = sycl::group_broadcast(sg, v, src + 6u);
                    scale[r] = f16_bits_to_f32(static_cast<uint16_t>(sw >> 16));
                    decode8(ld, lo, hi, w[r]);
                }
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const sycl::float4* xp = reinterpret_cast<const sycl::float4*>(xrow[k] + b * 128u);
                const sycl::float4 xa = xp[0], xb = xp[1];
                const float x[8] = {xa[0], xa[1], xa[2], xa[3], xb[0], xb[1], xb[2], xb[3]};
#pragma unroll
                for (int r = 0; r < NW; ++r) {
                    float partial = 0.0f;
#pragma unroll
                    for (int t = 0; t < 8; ++t) partial = mac(partial, w[r][t], x[t]);
                    acc[r][k] = mac(acc[r][k], scale[r], partial);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const size_t row = first_row + static_cast<size_t>(r);
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const size_t tok = first_tok + static_cast<size_t>(k);
                const size_t out = tok * static_cast<size_t>(N) + row;
                const bool store = lane == 0 && row < static_cast<size_t>(N) && tok < static_cast<size_t>(M);
                if constexpr (GU) {
                    // Same values the unfused gate / up launches store (no bias, no accumulate), then the
                    // launch_swiglu expression unchanged.
                    const float g = sycl::reduce_over_group(sg, acc[r][k], sycl::plus<float>());
                    const float u = sycl::reduce_over_group(sg, acc[R + r][k], sycl::plus<float>());
                    if (store) Y[out] = (g / (1.0f + sycl::exp(-g))) * u;
                } else {
                    const float sum = sycl::reduce_over_group(sg, acc[r][k], sycl::plus<float>());
                    if (store) {
                        float value = sum;
                        if (bias) value += bias[row];
                        if (add_to_y) value += Y[out];
                        if (Paired && q_gate) {
                            // [token, head, Q then gate, channel], as in launch_split_q_gate.
                            const size_t head2 = row / hd;
                            const size_t dst = tok * (N / 2) + (head2 / 2) * hd + row % hd;
                            ((head2 & 1u) ? q_gate : Y)[dst] = value;
                        } else {
                            Y[out] = value;
                        }
                    }
                }
            }
        }
    }
};

template <int R, int T, bool GU>
inline void launch_tile(sycl::queue& q, const uint8_t* W, const uint8_t* W2, const float* X, float* Y,
                        int N, int K, int M, const float* bias, bool add_to_y) {
    constexpr size_t wg_items = static_cast<size_t>(kWgSg) * 16u;
    const size_t row_tiles = (static_cast<size_t>(N) + R - 1) / R;
    const size_t row_groups = (row_tiles + kWgSg - 1) / kWgSg;
    const size_t tok_tiles = (static_cast<size_t>(M) + T - 1) / T;
    if (tok_tiles != 0 && row_groups > std::numeric_limits<uint32_t>::max() / wg_items / tok_tiles)
        throw std::overflow_error("PTQ1_0 tile count overflow");
    const size_t groups = row_groups * tok_tiles;
    q.parallel_for(sycl::nd_range<1>(groups * wg_items, wg_items),
                   Ptq1TileKernel<R, T, GU>{W, W2, X, Y, bias, N, K, M, add_to_y, row_tiles, row_groups});
}

inline bool shape_ok(const uint8_t* W, const float* X, const float* Y, int N, int K, int M) {
    if (!W || !X || !Y || N <= 0 || M <= 0 || K <= 0 || K % 128 != 0) return false;
    // Dword weight loads and float4 activation loads need natural alignment (device allocations give it).
    return !(reinterpret_cast<uintptr_t>(W) & 3u) && !(reinterpret_cast<uintptr_t>(X) & 15u);
}

// #336. Both experiments are opt-in. FAST=0 remains the original reference.
inline bool attention_336_enabled() {
    static const bool on = fast_enabled() && env_flag("B70_PTQ1_ATTN_336", false);
    return on;
}
inline bool pair_336_enabled() {
    static const bool on = fast_enabled() && env_flag("B70_PTQ1_PAIR_336", false);
    return on;
}

struct Projection336 {
    const uint8_t* w;
    float* y;
    int n;
};

// A virtual concatenation of row tiles. Each projection keeps its own stride,
// so a short last tile never reads from the next matrix or needs zero padding.
template <int R, int T, bool GU>
struct Packed336 {
    Ptq1TileKernel<R, T, GU> first;
    Projection336 second, third;
    size_t second_tiles, third_tiles;
    float* q_gate;
    int hd;

    auto get(sycl::ext::oneapi::experimental::properties_tag tag) const { return first.get(tag); }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const size_t wg = it.get_group(0);
        const size_t tok = (wg / first.row_groups) * T;
        size_t tile = (wg % first.row_groups) * kWgSg + sg.get_group_linear_id();
        auto part = first;
        float* gate = q_gate;
        if constexpr (!GU) {
            if (tile >= first.row_tiles) {
                tile -= first.row_tiles;
                const bool last = tile >= second_tiles;
                if (last) tile -= second_tiles;
                const auto p = last ? third : second;
                part.W = p.w;
                part.W2 = nullptr;
                part.Y = p.y;
                part.bias = nullptr;
                part.N = p.n;
                part.add_to_y = false;
                part.row_tiles = last ? third_tiles : second_tiles;
                gate = nullptr;
            }
        }
        part.template run<true>(sg, tile, tok, gate, hd);
    }
};

// Verify blocks keep the same narrow tile family regardless of proposal count.
inline bool wide_tokens(int M) { return M >= 8 && !::b70::verify_mode_on(); }

// Internal to the validated in-order launch sites. No extra USM or repack.
template <bool GU>
inline void launch_packed_336(sycl::queue& q, const float* X, int M, int K,
                              Projection336 a, Projection336 b = {}, Projection336 c = {},
                              float* q_gate = nullptr, int hd = 0, const uint8_t* up = nullptr,
                              const float* bias = nullptr, bool add = false) {
    auto submit = [&]<int R, int T>() {
        auto tiles = [](int n) { return (static_cast<size_t>(n) + R - 1) / R; };
        const size_t count = tiles(a.n) + tiles(b.n) + tiles(c.n);
        const size_t groups = (count + kWgSg - 1) / kWgSg;
        const size_t tokens = (static_cast<size_t>(M) + T - 1) / T;
        constexpr size_t wg = kWgSg * 16;
        if (!tokens || !groups || groups > std::numeric_limits<uint32_t>::max() / wg / tokens)
            throw std::overflow_error("PTQ1_0 grouped tile count overflow");
        q.parallel_for(sycl::nd_range<1>(groups * tokens * wg, wg),
                       Packed336<R, T, GU>{{a.w, up, X, a.y, bias, a.n, K, M, add, tiles(a.n), groups},
                                            b, c, tiles(b.n), tiles(c.n), q_gate, hd});
    };
    if (M == 1) submit.template operator()<GU ? 2 : 4, 1>();
    else if (wide_tokens(M)) submit.template operator()<GU ? 1 : 2, 8>();
    else submit.template operator()<GU ? 2 : 4, 4>();
}

inline bool xmx_eligible(bool allow_xmx, int N, int K, int M) {
    static const bool enabled = env_flag("B70_PTQ1_XMX", true);
    constexpr int max_surface = 1 << 24;  // LSC 2D surface height and byte pitch
    return allow_xmx && !::b70::verify_mode_on() && fast_enabled() && enabled &&
           M >= 16 && M <= max_surface && N >= 16 && K > 0 && K % 128 == 0 &&
           K <= max_surface / static_cast<int>(sizeof(sycl::half));
}

// One ESIMD work-item computes 32 tokens x 16 output rows. P has a full,
// zero-padded final token tile from launch_xmx_split_x<1>.
struct EsimdPtq1XmxKernel {
    const uint8_t* W;
    const sycl::half* P;
    float* Y;
    const float* bias;
    int N, K, M;
    bool add_to_y;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<1>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        namespace xmx = sycl::ext::intel::esimd::xmx;
        constexpr int MT = 4;
        const int n0 = static_cast<int>(it.get_group(0)) * 16;
        const int m0 = static_cast<int>(it.get_group(1)) * 32;
        const int blocks = K / 128;
        const uint32_t row_bytes = static_cast<uint32_t>(blocks) * 28u;
        const auto* tile = reinterpret_cast<const uint32_t*>(W + static_cast<size_t>(n0) * row_bytes);
        es::simd<uint32_t, 16> lanes(0, 1);
        const auto valid = lanes < static_cast<uint32_t>(N - n0);
        const es::simd<uint32_t, 16> offsets = lanes * row_bytes;
        const unsigned pitch = static_cast<unsigned>(K) * 2u - 1;
        const unsigned height = static_cast<unsigned>((M + 31) / 32 * 32) - 1;
        es::simd<float, 128> acc[MT];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) acc[mt] = 0.0f;

        for (int b = 0; b < blocks; ++b) {
            es::simd<uint32_t, 16> words[7];
#pragma unroll
            for (int w = 0; w < 7; ++w)
                words[w] = es::gather<uint32_t, 16>(tile + b * 7 + w, offsets, valid);
            es::simd<uint16_t, 16> scale_bits = words[6] >> 16;
            const es::simd<sycl::half, 16> d = scale_bits.bit_cast_view<sycl::half>();
#pragma unroll
            for (int step = 0; step < 8; ++step) {
                es::simd<sycl::half, 256> b_vnni;
#pragma unroll
                for (int pair = 0; pair < 8; ++pair) {
                    const int j = step * 16 + pair * 2;
                    const int byte = j < 80 ? j % 16 : j < 120 ? 16 + j % 8 : 24;
                    const int digit = j < 80 ? j / 16 : j < 120 ? (j - 80) / 8 : (j - 120) / 2;
                    constexpr uint32_t powers[] = {1, 3, 9, 27, 81};
                    const auto bytes = words[byte / 4] >> (8 * (byte % 4));
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const auto q = ((bytes >> (8 * h)) * powers[digit]) & 255u;
                        const es::simd<int, 16> digit3 = (q * 3u) >> 8;
                        b_vnni.select<16, 2>(pair * 32 + h) = es::simd<sycl::half, 16>(digit3 - 1) * d;
                    }
                }
#pragma unroll
                for (int mt = 0; mt < MT; ++mt) {
                    const auto a = esx::lsc_load_2d<sycl::half, 16, 8, 1, false, false>(
                        P, pitch, height, pitch, b * 128 + step * 16, m0 + mt * 8);
                    acc[mt] = xmx::dpas<8, 8, float>(acc[mt], b_vnni, a);
                }
            }
        }

        const es::simd<uint32_t, 16> cols = lanes * static_cast<uint32_t>(sizeof(float));
        es::simd<float, 16> bv = 0.0f;
        if (bias) bv = es::gather<float, 16>(bias + n0, cols, valid);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int m = m0 + mt * 8 + r;
                if (m >= M) return;
                float* dst = Y + static_cast<size_t>(m) * N + n0;
                es::simd<float, 16> values = acc[mt].select<16, 1>(r * 16);
                if (bias) values += bv;
                if (add_to_y) values += es::gather<float, 16>(dst, cols, valid);
                es::scatter<float, 16>(dst, cols, values, valid);
            }
        }
    }
};

inline void launch_xmx(sycl::queue& q, const uint8_t* W, const sycl::half* packed, float* Y,
                       int N, int K, int M, const float* bias, bool add_to_y) {
    const sycl::range<2> tiles((static_cast<size_t>(N) + 15) / 16, (M + 31) / 32);
    q.parallel_for(sycl::nd_range<2>(tiles, sycl::range<2>(1, 1)),
                   EsimdPtq1XmxKernel{W, packed, Y, bias, N, K, M, add_to_y});
}

// Returns false (nothing launched) when the fast path does not apply; the caller then runs ptq10::launch_gemm.
inline bool try_launch_gemm(sycl::queue& q, const uint8_t* W, const float* X, float* Y,
                            int N, int K, int M, const float* bias, bool add_to_y, uint32_t type,
                            bool allow_xmx = false, const sycl::half* packed = nullptr) {
    if (type != GGML_PTQ1_0 || !fast_enabled()) return false;
    if (!q.is_in_order()) throw std::invalid_argument("PTQ1_0 kernels require an in-order SYCL queue");
    if (!shape_ok(W, X, Y, N, K, M)) return false;
    if (packed && xmx_eligible(allow_xmx, N, K, M)) {
        launch_xmx(q, W, packed, Y, N, K, M, bias, add_to_y);
        return true;
    }
    // O, SSM out and FFN down each consume a different X. Pair their rows,
    // never reuse another projection's transformed activations.
    if (add_to_y && pair_336_enabled()) {
        launch_packed_336<false>(q, X, M, K, {W, Y, N}, {}, {}, nullptr, 0, nullptr, bias, true);
        return true;
    }
    // Tile choice only changes which subgroup computes a (row, token); never the arithmetic.
    const bool wide_n = N >= 4096;
    if (M == 1) {
        if (wide_n) launch_tile<4, 1, false>(q, W, nullptr, X, Y, N, K, M, bias, add_to_y);
        else launch_tile<2, 1, false>(q, W, nullptr, X, Y, N, K, M, bias, add_to_y);
    } else if (wide_tokens(M)) {
        // Keep SIMT Lossless on <2, 8>: T=16 crosses 64 GRFs per thread and halves XeCore SIMT occupancy
        // (78.6 vs 127.8 tok/s on live B70 P256), whereas Balanced/Speed >= 16 takes EsimdPtq1XmxKernel (678+ tok/s).
        launch_tile<2, 8, false>(q, W, nullptr, X, Y, N, K, M, bias, add_to_y);
    } else {
        if (wide_n) launch_tile<4, 4, false>(q, W, nullptr, X, Y, N, K, M, bias, add_to_y);
        else launch_tile<2, 4, false>(q, W, nullptr, X, Y, N, K, M, bias, add_to_y);
    }
    return true;
}

// Wave-16W: act[m, i] = SwiGLU(gate[m, i], up[m, i]) for two [N, K] PTQ1_0 weights read with the same
// activations X [M, K]; act is [M, N]. Returns false (nothing launched) when the fused path does not
// apply; the caller then runs gate, up and launch_swiglu separately (bit-identical result).
inline bool launch_ptq1_gate_up_swiglu(sycl::queue& q, const uint8_t* Wgate, const uint8_t* Wup,
                                       const float* X, float* act, int N, int K, int M,
                                       bool allow_xmx = false, const sycl::half* packed = nullptr,
                                       float* gate = nullptr, float* up = nullptr) {
    if (!fuse_gu_enabled()) return false;
    if (!q.is_in_order()) throw std::invalid_argument("PTQ1_0 kernels require an in-order SYCL queue");
    if (!shape_ok(Wgate, X, act, N, K, M) || !shape_ok(Wup, X, act, N, K, M)) return false;
    if (gate && up && packed && xmx_eligible(allow_xmx, N, K, M) &&
        static_cast<size_t>(M) * N <= std::numeric_limits<int>::max() - 255) {
        launch_xmx(q, Wgate, packed, gate, N, K, M, nullptr, false);
        launch_xmx(q, Wup, packed, up, N, K, M, nullptr, false);
        ::b70::launch_swiglu(q, gate, up, act, M, N, false);
        return true;
    }
    if (pair_336_enabled()) {
        launch_packed_336<true>(q, X, M, K, {Wgate, act, N}, {}, {}, nullptr, 0, Wup);
        return true;
    }
    if (M == 1) launch_tile<2, 1, true>(q, Wgate, Wup, X, act, N, K, M, nullptr, false);
    else if (wide_tokens(M)) {
        launch_tile<1, 8, true>(q, Wgate, Wup, X, act, N, K, M, nullptr, false);
    }
    else launch_tile<2, 4, true>(q, Wgate, Wup, X, act, N, K, M, nullptr, false);
    return true;
}

} // namespace b70::ptq1
