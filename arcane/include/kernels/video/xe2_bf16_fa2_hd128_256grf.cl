// Copyright (c) 2026 Arcane contributors.
// SPDX-License-Identifier: MIT-0
//
// xe2_bf16_fa2_hd128_256grf.cl — non-causal BF16 FlashAttention-2, HD=128, for BMG-G31 (Xe2).
// Layout is Q/K/V/O[M][heads][128], BF16 row-major.
// Winning Wave-60A BMG-G31 tile: BQ_SG=8 (32 GRFs Q + 64 GRFs O -> 160 GRFs headroom), NK=6 (BK=96 keys/step -> 6x fewer
// softmax/rescale passes than BK=16), WG=16 SGs (128 queries share K/V in L1, zero SLM, zero barriers, zero spills).
// Measured on Card 4 at M=19,348, H=56, HD=128: 147.84 ms (72.6 TF/s, 2.06x faster than ESIMD BidirAttn 304.68 ms).
//
// Compile to SPIR-V (requires ocloc 26.44+; deliberately no fast-math flags):
//   ocloc compile -file xe2_bf16_fa2_hd128_256grf.cl -device bmg_g31 \
//     -options "-cl-std=CL2.0 -ze-opt-large-register-file -DFA2_NK=6 -DFA2_WG_SGS=16" -out_dir <out>
// Runtime Level Zero creation flag: "-ze-opt-large-register-file" (with ZE_MODULE_FORMAT_IL_SPIRV).
//
// OpenCL 2D surface contract (verified on BMG-G31): width and pitch are bytes - 1; height is EXCLUSIVE row count (M_q/M_k).
// Out-of-bounds rows read as 0 and writes >= M_q are clipped by hardware. K-tail scores are masked before max/exp2.

#ifndef FA2_WG_SGS
#define FA2_WG_SGS 16
#endif
#ifndef FA2_NK
#define FA2_NK 6  // 6 * 16 = 96 keys per softmax/rescale step (0 spills at 256 GRFs on BMG-G31)
#endif

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void xe2_bf16_fa2_hd128_256grf(
    __global const ushort* restrict Q,
    __global const ushort* restrict K,
    __global const ushort* restrict V,
    __global ushort* restrict O,
    int M_q, int M_k, int heads, float scale_log2e)
{
    const int sg = (int)(get_local_id(0) / 16);
    const int m0 = ((int)get_group_id(0) * FA2_WG_SGS + sg) * 8;
    if (m0 >= M_q) return;
    const int head = (int)get_group_id(1);
    const int lane = (int)get_sub_group_local_id();
    const int row_bytes = heads * 256 - 1;

    __global const ushort* qh = Q + (size_t)head * 128;
    __global const ushort* kh = K + (size_t)head * 128;
    __global const ushort* vh = V + (size_t)head * 128;
    __global ushort* oh = O + (size_t)head * 128;

    ushort8 q[8];
    _Pragma("unroll")
    for (int t = 0; t < 8; ++t)
        intel_sub_group_2d_block_read_16b_8r16x1c(
            (__global void*)qh, row_bytes, M_q, row_bytes, (int2)(t * 16, m0),
            (__private ushort*)&q[t]);

    float8 acc[8];
    _Pragma("unroll")
    for (int t = 0; t < 8; ++t) acc[t] = (float8)(0.0f);
    float top[8], sum[8];
    _Pragma("unroll")
    for (int r = 0; r < 8; ++r) { top[r] = -1.0e38f; sum[r] = 0.0f; }

    for (int k0 = 0; k0 < M_k; k0 += FA2_NK * 16) {
        float8 s[FA2_NK];
        _Pragma("unroll")
        for (int b = 0; b < FA2_NK; ++b) s[b] = (float8)(0.0f);

        _Pragma("unroll")
        for (int b = 0; b < FA2_NK; ++b) {
            _Pragma("unroll")
            for (int t = 0; t < 8; ++t) {
                uint8 kt;
                intel_sub_group_2d_block_read_transpose_32b_16r8x1c(
                    (__global void*)kh, row_bytes, M_k, row_bytes, (int2)(t * 8, k0 + b * 16), (__private uint*)&kt);
                s[b] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(q[t]), as_int8(kt), s[b]);
            }
        }

        bool tail[FA2_NK];
        _Pragma("unroll")
        for (int b = 0; b < FA2_NK; ++b) {
            tail[b] = (k0 + b * 16 + lane >= M_k);
            s[b] *= scale_log2e;
            if (tail[b]) s[b] = (float8)(-1.0e38f);
        }

        float8 keep;
        bool rescale = false;
        _Pragma("unroll")
        for (int i = 0; i < 8; ++i) {
            float mx = s[0][i];
            _Pragma("unroll")
            for (int b = 1; b < FA2_NK; ++b) mx = fmax(mx, s[b][i]);
            const float largest = sub_group_reduce_max(mx);
            const float before = top[i];
            const float now = k0 == 0 ? largest : fmax(before, largest);
            const float shrink = k0 == 0 ? 0.0f : (now == before ? 1.0f : native_exp2(before - now));
            float total_v = 0.0f;
            _Pragma("unroll")
            for (int b = 0; b < FA2_NK; ++b) {
                float p = tail[b] ? 0.0f : native_exp2(s[b][i] - now);
                s[b][i] = p;
                total_v += p;
            }
            const float total = sub_group_reduce_add(total_v);
            keep[i] = shrink;
            sum[i] = sum[i] * shrink + total;
            top[i] = now;
            rescale = rescale || (k0 != 0 && shrink != 1.0f);
        }
        if (rescale) {
            _Pragma("unroll")
            for (int t = 0; t < 8; ++t) acc[t] *= keep;
        }

        ushort8 pb[FA2_NK];
        _Pragma("unroll")
        for (int b = 0; b < FA2_NK; ++b) pb[b] = intel_convert_bfloat168_as_ushort8(s[b]);

        _Pragma("unroll")
        for (int b = 0; b < FA2_NK; ++b) {
            _Pragma("unroll")
            for (int t = 0; t < 8; ++t) {
                uint8 vt;
                intel_sub_group_2d_block_read_transform_16b_16r16x1c(
                    (__global void*)vh, row_bytes, M_k, row_bytes, (int2)(t * 16, k0 + b * 16), (__private uint*)&vt);
                acc[t] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(pb[b]), as_int8(vt), acc[t]);
            }
        }
    }

    float8 inv;
    _Pragma("unroll")
    for (int i = 0; i < 8; ++i) inv[i] = 1.0f / sum[i];
    _Pragma("unroll")
    for (int t = 0; t < 8; ++t) {
        const ushort8 out = intel_convert_bfloat168_as_ushort8(acc[t] * inv);
        intel_sub_group_2d_block_write_16b_8r16x1c(
            (__global void*)oh, row_bytes, M_q, row_bytes, (int2)(t * 16, m0), (__private ushort*)&out);
    }
}
