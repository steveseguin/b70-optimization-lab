// SPDX-License-Identifier: MIT-0
//
// Portable Apple Metal (MSL 2.4+) GEMV consumer for ikc:layout/q8_0-planar@1.
//
// Layout contract (spec/ikc/layouts/q8_0_planar_v1.md):
//   qs     : [N][K] signed int8 codes at byte offset 0
//   scales : [N][K / 32] IEEE-754 binary16 scales at byte offset N * K
//   x      : [K] IEEE-754 binary32 activations
//   y      : [N] IEEE-754 binary32 outputs
//
// Launch configuration:
//   threadgroupsPerGrid   = MTLSize(N, 1, 1)
//   threadsPerThreadgroup = MTLSize(TG_SIZE, 1, 1)  (e.g. 64 or 128; K % 64 == 0)
//
// Zero framework dependencies — requires only standard <metal_stdlib> with
// hardware simd_sum reduction across each 32-lane SIMD group.

#include <metal_stdlib>
using namespace metal;

struct IkcQ8PlanarParams {
    int N;
    int K;
};

kernel void ikc_q8_0_planar_gemv_f32(
    device const char  *qs     [[buffer(0)]],
    device const half  *scales [[buffer(1)]],
    device const float *x      [[buffer(2)]],
    device float       *y      [[buffer(3)]],
    constant IkcQ8PlanarParams &params [[buffer(4)]],
    uint row                   [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint tg_size               [[threads_per_threadgroup]],
    uint simd_lane             [[thread_index_in_simdgroup]],
    uint simd_group            [[simdgroup_index_in_threadgroup]],
    uint num_simd_groups       [[simdgroups_per_threadgroup]]
) {
    if (int(row) >= params.N) {
        return;
    }

    const uint blocks_per_row = uint(params.K) >> 5; // K / 32
    device const char4  *row_q4 = reinterpret_cast<device const char4 *>(qs + ulong(row) * ulong(params.K));
    device const half   *row_s  = scales + ulong(row) * ulong(blocks_per_row);
    device const float4 *x4     = reinterpret_cast<device const float4 *>(x);

    float acc = 0.0f;
    for (uint b = tid; b < blocks_per_row; b += tg_size) {
        const float scale = float(row_s[b]);
        const uint base4 = b << 3; // 8 char4/float4 vectors = 32 elements
        float block_dot = 0.0f;
        for (uint v = 0u; v < 8u; ++v) {
            const float4 qf = float4(row_q4[base4 + v]);
            block_dot += dot(qf, x4[base4 + v]);
        }
        acc = fma(scale, block_dot, acc);
    }

    // Two-stage reduction: hardware simd_sum inside each SIMD group, then threadgroup merge.
    float sg_sum = simd_sum(acc);
    threadgroup float sg_totals[32];
    if (simd_lane == 0u) {
        sg_totals[simd_group] = sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (simd_group == 0u) {
        float val = (simd_lane < num_simd_groups) ? sg_totals[simd_lane] : 0.0f;
        float total = simd_sum(val);
        if (simd_lane == 0u) {
            y[row] = total;
        }
    }
}
