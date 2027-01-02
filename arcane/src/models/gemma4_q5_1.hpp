#pragma once
// Gemma-4 Q5_1 projections: the MoE down-projection + weighted reduce, and the dense GEMV.
//
// Q5_K needs rows of a multiple of 256 values. Gemma-4 26B-A4B has 704-wide experts and a 2112-wide dense FFN, so
// llama-quantize falls back to Q5_1 for ffn_down_exps / ffn_down of those files and for nothing else. The kernels stay
// here, and not in xe2_gemv.hpp, because no other graph launches them.
//
// Arithmetic: each weight is the FP32 value of ggml_elem::q5_1 (q * d + m: the product is exact, the sum rounds once).
// Lane l of 16 accumulates elements l and l + 16 of every 32-value block in ascending order with fused multiply-adds.
// One sub-group owns one output row, so a row has the same bits at every M.

#include "ggml_types.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <limits>
#include <stdexcept>

#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace b70::gemma4_q5_1 {

inline constexpr int SG = 16;
inline constexpr int WG_SG = 8;
inline constexpr int BLOCK_ELEMS = 32;
inline constexpr int BLOCK_BYTES = 24;

// One lane's share of dot(row, x). wrow is 4-byte aligned: blocks are 24 bytes and the launchers check the base.
inline float dot_lane(const uint8_t* wrow, const float* x, int lane, int n_blocks) {
    float acc = 0.0f;
    for (int b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = wrow + static_cast<size_t>(b) * BLOCK_BYTES;
        const uint32_t dm = reinterpret_cast<const uint32_t*>(blk)[0];
        const uint32_t qh = reinterpret_cast<const uint32_t*>(blk)[1];
        const float d = f16_bits_to_f32(static_cast<uint16_t>(dm & 0xFFFFu));
        const float m = f16_bits_to_f32(static_cast<uint16_t>(dm >> 16));
        const uint32_t v = blk[8 + lane];
        const float q0 = static_cast<float>((v & 15u) | (((qh >> lane) & 1u) << 4));
        const float q1 = static_cast<float>((v >> 4) | (((qh >> (lane + 16)) & 1u) << 4));
        const int k0 = b * BLOCK_ELEMS + lane;
        acc = mac(acc, mac(m, d, q0), x[k0]);
        acc = mac(acc, mac(m, d, q1), x[k0 + 16]);
    }
    return acc;
}

// out[m, row] = sum_k wts[m, k] * dot(W[ids[m, k] - exp_lo][row], act[m, k]), k ascending over this rank's experts.
struct MoeDownReduceKernel {
    const uint8_t* W;
    const float* act;       // [M, top_k, FF]
    const int32_t* exp_ids; // [M, top_k]
    const float* exp_wts;   // [M, top_k]
    float* out;             // [M, E]
    size_t row_bytes, exp_bytes, total_rows;
    int n_blocks, top_k, E, FF, exp_lo, exp_hi;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const size_t idx = it.get_group(0) * WG_SG + sg.get_group_linear_id();
        if (idx >= total_rows) return;
        const size_t row = idx % static_cast<size_t>(E);
        const size_t m = idx / static_cast<size_t>(E);
        float lane_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const size_t slot = m * static_cast<size_t>(top_k) + static_cast<size_t>(k);
            const int eid = exp_ids[slot];
            if (eid < exp_lo || eid >= exp_hi) continue;
            const uint8_t* wrow = W + static_cast<size_t>(eid - exp_lo) * exp_bytes + row * row_bytes;
            lane_sum = mac(lane_sum, exp_wts[slot], dot_lane(wrow, act + slot * static_cast<size_t>(FF), lane, n_blocks));
        }
        const float sum = sycl::reduce_over_group(sg, lane_sum, sycl::plus<float>());
        if (lane == 0) out[idx] = sum;
    }
};

// y[m, row] = dot(W[row], x[m]).
struct GemvKernel {
    const uint8_t* W;
    const float* x; // [M, K]
    float* y;       // [M, N]
    size_t row_bytes, total_rows;
    int n_blocks, N, K;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const size_t idx = it.get_group(0) * WG_SG + sg.get_group_linear_id();
        if (idx >= total_rows) return;
        const size_t row = idx % static_cast<size_t>(N);
        const size_t m = idx / static_cast<size_t>(N);
        const float acc = dot_lane(W + row * row_bytes, x + m * static_cast<size_t>(K), lane, n_blocks);
        const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) y[idx] = sum;
    }
};

inline sycl::nd_range<1> row_range(size_t total_rows) {
    constexpr size_t wg = static_cast<size_t>(WG_SG) * SG;
    if (total_rows > (std::numeric_limits<size_t>::max() / SG) - WG_SG)
        throw std::overflow_error("Gemma-4 Q5_1 launch range overflows size_t");
    return {(total_rows + WG_SG - 1) / WG_SG * wg, wg};
}

inline void check_launch(const sycl::queue& q, const uint8_t* W, int K) {
    if (!q.is_in_order()) throw std::invalid_argument("Gemma-4 Q5_1 needs an in-order queue");
    if (K <= 0 || K % BLOCK_ELEMS != 0) throw std::invalid_argument("Gemma-4 Q5_1 rows must be whole 32-value blocks");
    if (!W || (reinterpret_cast<uintptr_t>(W) & 3u) != 0)
        throw std::invalid_argument("Gemma-4 Q5_1 weights must be non-null and 4-byte aligned");
}

inline sycl::event launch_moe_down_reduce(
    sycl::queue& q, const uint8_t* W, const float* act, const int32_t* exp_ids, const float* exp_wts, float* out,
    int M, int top_k, int E, int FF, int exp_lo, int exp_hi
) {
    check_launch(q, W, FF);
    if (M <= 0 || top_k <= 0 || E <= 0 || exp_lo < 0 || exp_hi <= exp_lo || !act || !exp_ids || !exp_wts || !out)
        throw std::invalid_argument("Invalid Gemma-4 Q5_1 MoE down-projection arguments");
    if (static_cast<size_t>(M) > std::numeric_limits<size_t>::max() / static_cast<size_t>(E))
        throw std::overflow_error("Gemma-4 Q5_1 MoE output row count overflows size_t");
    const size_t row_bytes = ggml_row_bytes(GGML_Q5_1, static_cast<uint64_t>(FF));
    if (row_bytes > std::numeric_limits<size_t>::max() / static_cast<size_t>(E))
        throw std::overflow_error("Gemma-4 Q5_1 MoE expert byte stride overflows size_t");
    const size_t total_rows = static_cast<size_t>(M) * static_cast<size_t>(E);
    return q.parallel_for(row_range(total_rows),
                          MoeDownReduceKernel{W, act, exp_ids, exp_wts, out, row_bytes, row_bytes * static_cast<size_t>(E),
                                              total_rows, FF / BLOCK_ELEMS, top_k, E, FF, exp_lo, exp_hi});
}

inline sycl::event launch_gemv(sycl::queue& q, const uint8_t* W, const float* x, float* y, int N, int K, int M) {
    check_launch(q, W, K);
    if (M <= 0 || N <= 0 || !x || !y) throw std::invalid_argument("Invalid Gemma-4 Q5_1 projection arguments");
    if (static_cast<size_t>(M) > std::numeric_limits<size_t>::max() / static_cast<size_t>(N))
        throw std::overflow_error("Gemma-4 Q5_1 output row count overflows size_t");
    const size_t total_rows = static_cast<size_t>(M) * static_cast<size_t>(N);
    return q.parallel_for(row_range(total_rows),
                          GemvKernel{W, x, y, ggml_row_bytes(GGML_Q5_1, static_cast<uint64_t>(K)), total_rows,
                                     K / BLOCK_ELEMS, N, K});
}

} // namespace b70::gemma4_q5_1
