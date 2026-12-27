#pragma once
#if !defined(_WIN32) || !defined(B70_XE_LPG)
#error "The Q6_K head experiment requires a Windows Xe-LPG target"
#endif

#include "xe2_gemv.hpp"

namespace b70::xe_lpg_qwen4 {

template<int Rows>
class Q6HeadKernel;

// One token, no bias, overwrite Y. Match launch_gemm_typed<GGML_Q6_K, 8>
// on this GGUF's output.weight, including lane mapping and FP32 accumulation.
template<int Rows>
void launch_q6_head(sycl::queue& q, const uint8_t* weights, const float* x, float* y, int n) {
    static_assert(Rows == 1 || Rows == 2 || Rows == 4);
    static_assert(B70_SG == 16);
    constexpr int K = 2048, blocks = K / 256;
    constexpr int groups = 8;
    constexpr int rows_per_group = groups * Rows;
    constexpr int workgroup_size = groups * B70_SG;
    constexpr size_t stride = blocks * 210;
    if (n < 1 || n > 248320) throw std::invalid_argument("Expected a Qwen4-35B output row count");
    const int workgroups = (n + rows_per_group - 1) / rows_per_group;
    prof_emit(q.parallel_for<Q6HeadKernel<Rows>>(
        sycl::nd_range<1>(size_t(workgroups) * workgroup_size, workgroup_size),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(B70_SG)]] {
            const auto sg = it.get_sub_group();
            const int lane = int(sg.get_local_linear_id());
            const int base = int(it.get_group(0)) * rows_per_group + int(sg.get_group_linear_id()) * Rows;
            if (base >= n) return;
            float acc[Rows] = {};
            for (int b = 0; b < blocks; ++b) {
                const uint8_t* blk[Rows];
                float scale[Rows];
                #pragma unroll
                for (int r = 0; r < Rows; ++r) {
                    const int row = base + r < n ? base + r : base;
                    blk[r] = weights + size_t(row) * stride + b * 210;
                    scale[r] = f16_bits_to_f32(rd_u16(blk[r] + 208));
                }
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const int l = lane + p * 16;
                        const float* v = x + b * 256 + half * 128 + l;
                        const float x1 = v[0], x2 = v[32], x3 = v[64], x4 = v[96];
                        #pragma unroll
                        for (int r = 0; r < Rows; ++r) {
                            const uint8_t* lo = blk[r] + half * 64 + l;
                            const uint8_t hi = blk[r][128 + half * 32 + l];
                            const int8_t* sc = reinterpret_cast<const int8_t*>(blk[r] + 192) + half * 8 + p;
                            const float d = scale[r];
                            const float w1 = d * float(sc[0]) * float(int((lo[0] & 15) | (((hi >> 0) & 3) << 4)) - 32);
                            const float w2 = d * float(sc[2]) * float(int((lo[32] & 15) | (((hi >> 2) & 3) << 4)) - 32);
                            const float w3 = d * float(sc[4]) * float(int((lo[0] >> 4) | (((hi >> 4) & 3) << 4)) - 32);
                            const float w4 = d * float(sc[6]) * float(int((lo[32] >> 4) | (((hi >> 6) & 3) << 4)) - 32);
                            acc[r] += w1*x1 + w2*x2 + w3*x3 + w4*x4;
                        }
                    }
                }
            }
            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const float total = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
                if (lane == 0 && base + r < n) y[base + r] = total + 0.0f;
            }
        }));
}

} // namespace b70::xe_lpg_qwen4
