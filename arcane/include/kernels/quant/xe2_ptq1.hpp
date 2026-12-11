#pragma once
// kernels/quant/xe2_ptq1.hpp — Wave-16M Track B: register-tiled PTQ1_0 dense-trit projection.
//
// Same arithmetic as ptq10::Ptq1M1Kernel / Ptq1PrefillKernel, bit for bit, for every (row, token):
//   lane L owns features j = 8L .. 8L+7 of each 128-feature block;
//   partial = mac(partial, trit(j), x[j]) for t = 0..7 in order; acc = mac(acc, scale(block), partial)
//   for blocks 0..K/128-1 in order; y = reduce_over_group(sg, acc, plus); then + bias, then + Y.
// What changes is only how the operands reach the registers:
//   * one subgroup owns an R-row x T-token tile: each 28-byte weight block is loaded and decoded once and
//     reused across T tokens, and each activation vector is loaded once and reused across R rows
//     (the old M > 1 path re-read every activation for every output row);
//   * the weight block arrives as three aligned dword loads per lane (bytes [w0], [w1], and the scale word)
//     instead of eight byte loads plus eight SLM LUT reads; the base-3 digit is extracted with the same
//     integer formula as ptq10::trit_at, so the decoded trit (and the float weight) is identical;
//   * activations arrive as two float4 loads per lane per token instead of eight scalar loads.
// The trit value, the multiply-add order and the subgroup reduction are unchanged, so M = 1 == M = 4 ==
// M = 38 per row and B70_PTQ1_FAST=0 (the ptq10 path) is the bit-exact A/B control.

#include "gguf.hpp"
#include "platform.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace b70::ptq1 {

inline bool fast_enabled() {
    static const bool on = env_flag("B70_PTQ1_FAST", true);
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

// Feature t (0..7) of this lane: same integer result as ptq10::trit_at(blk, 8 * lane + t).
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

template <int R, int T>
struct Ptq1TileKernel {
    const uint8_t* W;
    const float* X;
    float* Y;
    const float* bias;
    int N, K, M;
    bool add_to_y;
    size_t row_tiles;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const size_t job = static_cast<size_t>(it.get_group(0));
        // Row tiles fastest: neighbouring work-groups share the same activation tile in L1/L2.
        const size_t first_row = (job % row_tiles) * static_cast<size_t>(R);
        const size_t first_tok = (job / row_tiles) * static_cast<size_t>(T);
        auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const LaneGeom g = lane_geom(lane);
        const size_t blocks = static_cast<size_t>(K / 128);
        const size_t last_row = static_cast<size_t>(N - 1), last_tok = static_cast<size_t>(M - 1);

        const uint32_t* wrow[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const size_t row = sycl::min(first_row + static_cast<size_t>(r), last_row);
            wrow[r] = reinterpret_cast<const uint32_t*>(W + row * blocks * 28u);
        }
        const float* xrow[T];
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const size_t tok = sycl::min(first_tok + static_cast<size_t>(k), last_tok);
            xrow[k] = X + tok * static_cast<size_t>(K) + static_cast<size_t>(lane) * 8u;
        }

        float acc[R][T];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int k = 0; k < T; ++k) acc[r][k] = 0.0f;

        for (size_t b = 0; b < blocks; ++b) {
            float w[R][8];
            float scale[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t* blk = wrow[r] + b * 7u;
                const uint32_t lo = blk[g.w0], hi = blk[g.w1], sw = blk[6];
                scale[r] = f16_bits_to_f32(static_cast<uint16_t>(sw >> 16));
                w[r][0] = decode_trit<0>(g, lo, hi);
                w[r][1] = decode_trit<1>(g, lo, hi);
                w[r][2] = decode_trit<2>(g, lo, hi);
                w[r][3] = decode_trit<3>(g, lo, hi);
                w[r][4] = decode_trit<4>(g, lo, hi);
                w[r][5] = decode_trit<5>(g, lo, hi);
                w[r][6] = decode_trit<6>(g, lo, hi);
                w[r][7] = decode_trit<7>(g, lo, hi);
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const sycl::float4* xp = reinterpret_cast<const sycl::float4*>(xrow[k] + b * 128u);
                const sycl::float4 xa = xp[0], xb = xp[1];
                const float x[8] = {xa[0], xa[1], xa[2], xa[3], xb[0], xb[1], xb[2], xb[3]};
#pragma unroll
                for (int r = 0; r < R; ++r) {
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
                const float sum = sycl::reduce_over_group(sg, acc[r][k], sycl::plus<float>());
                const size_t tok = first_tok + static_cast<size_t>(k);
                if (lane == 0 && row < static_cast<size_t>(N) && tok < static_cast<size_t>(M)) {
                    const size_t out = tok * static_cast<size_t>(N) + row;
                    float value = sum;
                    if (bias) value += bias[row];
                    if (add_to_y) value += Y[out];
                    Y[out] = value;
                }
            }
        }
    }
};

template <int R, int T>
inline void launch_tile(sycl::queue& q, const uint8_t* W, const float* X, float* Y,
                        int N, int K, int M, const float* bias, bool add_to_y) {
    const size_t row_tiles = (static_cast<size_t>(N) + R - 1) / R;
    const size_t tok_tiles = (static_cast<size_t>(M) + T - 1) / T;
    if (tok_tiles != 0 && row_tiles > std::numeric_limits<uint32_t>::max() / 16u / tok_tiles)
        throw std::overflow_error("PTQ1_0 tile count overflow");
    const size_t groups = row_tiles * tok_tiles;
    q.parallel_for(sycl::nd_range<1>(groups * 16u, 16u),
                   Ptq1TileKernel<R, T>{W, X, Y, bias, N, K, M, add_to_y, row_tiles});
}

// Returns false (nothing launched) when the fast path does not apply; the caller then runs ptq10::launch_gemm.
inline bool try_launch_gemm(sycl::queue& q, const uint8_t* W, const float* X, float* Y,
                            int N, int K, int M, const float* bias, bool add_to_y, uint32_t type) {
    if (type != GGML_PTQ1_0 || !fast_enabled()) return false;
    if (!q.is_in_order()) throw std::invalid_argument("PTQ1_0 kernels require an in-order SYCL queue");
    if (!W || !X || !Y || N <= 0 || M <= 0 || K <= 0 || K % 128 != 0) return false;
    // Dword weight loads and float4 activation loads need natural alignment (device allocations give it).
    if ((reinterpret_cast<uintptr_t>(W) & 3u) || (reinterpret_cast<uintptr_t>(X) & 15u)) return false;
    // Tile choice only changes which subgroup computes a (row, token); never the arithmetic. B70 has
    // 2048 hardware threads: keep at least ~4096 subgroups in flight before widening the row tile.
    const size_t n = static_cast<size_t>(N);
    if (M == 1) {
        if (n / 4u >= 4096u) launch_tile<4, 1>(q, W, X, Y, N, K, M, bias, add_to_y);
        else launch_tile<2, 1>(q, W, X, Y, N, K, M, bias, add_to_y);
    } else {
        const size_t tok_tiles = (static_cast<size_t>(M) + 3u) / 4u;
        if ((n / 4u) * tok_tiles >= 4096u) launch_tile<4, 4>(q, W, X, Y, N, K, M, bias, add_to_y);
        else launch_tile<2, 4>(q, W, X, Y, N, K, M, bias, add_to_y);
    }
    return true;
}

} // namespace b70::ptq1
