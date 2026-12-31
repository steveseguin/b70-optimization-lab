/* SPDX-License-Identifier: MIT-0 */
/*
 * Portable OpenCL C GEMV consumer for ikc:layout/q8_0-planar@1.
 *
 * Layout contract (spec/ikc/layouts/q8_0_planar_v1.md):
 *   qs     : [N][K] signed int8 codes at byte offset 0
 *   scales : [N][K / 32] IEEE-754 binary16 scales at byte offset N * K
 *   x      : [K] IEEE-754 binary32 activations
 *   y      : [N] IEEE-754 binary32 outputs
 *
 * Launch configuration:
 *   global_size = { N * WG_SIZE }
 *   local_size  = { WG_SIZE }   (power of two, e.g. 64 or 128; K % 64 == 0)
 *
 * Zero vendor-specific extensions required: uses pure OpenCL C 1.2/3.0
 * ushort->float half decoding so it compiles cleanly across Intel Xe (ocloc),
 * NVIDIA OpenCL, AMD ROCm/OpenCL, and PoCL.
 */

#ifndef IKC_Q8P_WG_SIZE
#define IKC_Q8P_WG_SIZE 64
#endif

static inline float ikc_fp16_bits_to_f32(ushort h) {
    uint sign = ((uint)(h & (ushort)0x8000u)) << 16;
    uint exp  = (uint)((h >> 10) & (ushort)0x1Fu);
    uint frac = (uint)(h & (ushort)0x03FFu);
    uint bits;
    if (exp == 0u) {
        if (frac == 0u) {
            bits = sign;
        } else {
            uint e = 113u; /* 127 - 14 */
            while ((frac & 0x0400u) == 0u) {
                frac <<= 1;
                e--;
            }
            frac &= 0x03FFu;
            bits = sign | (e << 23) | (frac << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    return as_float(bits);
}

__kernel void ikc_q8_0_planar_gemv_f32(
    __global const char *restrict qs,
    __global const ushort *restrict scales_f16,
    __global const float *restrict x,
    __global float *restrict y,
    const int N,
    const int K
) {
    const int row = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const int lsz = (int)get_local_size(0);
    if (row >= N) {
        return;
    }

    const int blocks_per_row = K >> 5;
    const __global char4 *row_q4 =
        (const __global char4 *)(qs + (size_t)row * (size_t)K);
    const __global ushort *row_s =
        scales_f16 + (size_t)row * (size_t)blocks_per_row;
    const __global float4 *x4 = (const __global float4 *)x;

    float acc = 0.0f;
    for (int b = lid; b < blocks_per_row; b += lsz) {
        const float scale = ikc_fp16_bits_to_f32(row_s[b]);
        const int base4 = b << 3; /* 8 float4/char4 vectors = 32 elements */
        float block_dot = 0.0f;
        #pragma unroll
        for (int v = 0; v < 8; ++v) {
            const char4 q = row_q4[base4 + v];
            const float4 xv = x4[base4 + v];
            block_dot = fma((float)q.s0, xv.s0, block_dot);
            block_dot = fma((float)q.s1, xv.s1, block_dot);
            block_dot = fma((float)q.s2, xv.s2, block_dot);
            block_dot = fma((float)q.s3, xv.s3, block_dot);
        }
        acc = fma(scale, block_dot, acc);
    }

    __local float scratch[IKC_Q8P_WG_SIZE];
    scratch[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (int stride = lsz >> 1; stride > 0; stride >>= 1) {
        if (lid < stride) {
            scratch[lid] += scratch[lid + stride];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        y[row] = scratch[0];
    }
}
