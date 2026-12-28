// Copyright (c) 2026 Arcane contributors.
// SPDX-License-Identifier: MIT-0
//
// xe2_bf16_fa2_hd128_256grf.cl — non-causal BF16 FlashAttention-2, HD=128, for BMG-G31 (Xe2).
// Layout is Q/K/V/O[M][heads][128], BF16 row-major.
// BQ_SG=8, NK=6, WG=16 SGs. K32 transposed reads and V 2-column transformed reads halve LSC messages; the full K-loop
// is separated from its tail and softmax exponentials are vectorized across the eight query rows. No SLM or barriers.
//
// Compile to SPIR-V (requires ocloc 26.44+; deliberately no fast-math flags):
//   ocloc compile -file xe2_bf16_fa2_hd128_256grf.cl -device bmg_g31 \
//     -options "-cl-std=CL2.0 -ze-opt-large-register-file -DFA2_NK=6 -DFA2_WG_SGS=16" -out_dir <out>
// Runtime Level Zero creation flag: "-ze-opt-large-register-file" (with ZE_MODULE_FORMAT_IL_SPIRV).
//
// OpenCL 2D surface contract (verified on BMG-G31): width and pitch are bytes - 1; height is EXCLUSIVE row count (M_q/M_k).
// Out-of-bounds rows read as 0 and writes >= M_q are clipped by hardware. K-tail scores are masked only in the epilogue.

#ifndef FA2_WG_SGS
#define FA2_WG_SGS 16
#endif
#ifndef FA2_NK
#define FA2_NK 6  // 6 * 16 = 96 keys per softmax/rescale step (0 spills at 256 GRFs on BMG-G31)
#endif

// K32 transposed reads interleave the two 16-key fragments: .even and .odd select vector components within each lane
// (K0 in .even, K1 in .odd). V x2c reads return adjacent head-dimension fragments in lo/hi. IS_TAIL is a literal, so full
// blocks contain no tail work.
#define FA2_STEP(K0, IS_TAIL)                                                                                          \
{                                                                                                                      \
    float8 s[FA2_NK];                                                                                                  \
    _Pragma("unroll") for (int b = 0; b < FA2_NK; ++b) s[b] = (float8)(0.0f);                                        \
    _Pragma("unroll")                                                                                                  \
    for (int b = 0; b < FA2_NK; b += 2) {                                                                              \
        _Pragma("unroll")                                                                                              \
        for (int t = 0; t < 8; ++t) {                                                                                  \
            uint16 kt2;                                                                                                \
            intel_sub_group_2d_block_read_transpose_32b_32r8x1c(                                                       \
                (__global void*)kh, row_bytes, M_k, row_bytes, (int2)(t * 8, (K0) + b * 16),                         \
                (__private uint*)&kt2);                                                                                \
            s[b] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(q[t]), as_int8(kt2.even), s[b]);               \
            if (b + 1 < FA2_NK)                                                                                        \
                s[b + 1] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(q[t]), as_int8(kt2.odd), s[b + 1]);    \
        }                                                                                                              \
    }                                                                                                                  \
    bool tail[FA2_NK];                                                                                                 \
    _Pragma("unroll")                                                                                                  \
    for (int b = 0; b < FA2_NK; ++b) {                                                                                 \
        if (IS_TAIL) tail[b] = ((K0) + b * 16 + lane >= M_k);                                                          \
        s[b] *= scale_log2e;                                                                                           \
        if (IS_TAIL && tail[b]) s[b] = (float8)(-1.0e38f);                                                             \
    }                                                                                                                  \
    float8 keep, nowv;                                                                                                 \
    bool rescale = false;                                                                                              \
    _Pragma("unroll")                                                                                                  \
    for (int i = 0; i < 8; ++i) {                                                                                      \
        float mx = s[0][i];                                                                                            \
        _Pragma("unroll") for (int b = 1; b < FA2_NK; ++b) mx = fmax(mx, s[b][i]);                                     \
        const float largest = sub_group_reduce_max(mx);                                                                \
        const float before = top[i];                                                                                   \
        const float now = (K0) == 0 ? largest : fmax(before, largest);                                                 \
        const float shrink = (K0) == 0 ? 0.0f : (now == before ? 1.0f : native_exp2(before - now));                    \
        keep[i] = shrink;                                                                                              \
        top[i] = now;                                                                                                  \
        nowv[i] = now;                                                                                                 \
        rescale = rescale || ((K0) != 0 && shrink != 1.0f);                                                            \
    }                                                                                                                  \
    float8 total_v = (float8)(0.0f);                                                                                   \
    _Pragma("unroll")                                                                                                  \
    for (int b = 0; b < FA2_NK; ++b) {                                                                                 \
        float8 p;                                                                                                      \
        if (IS_TAIL && tail[b]) p = (float8)(0.0f);                                                                    \
        else p = native_exp2(s[b] - nowv);                                                                             \
        s[b] = p;                                                                                                      \
        total_v += p;                                                                                                  \
    }                                                                                                                  \
    _Pragma("unroll")                                                                                                  \
    for (int i = 0; i < 8; ++i) {                                                                                      \
        const float total = sub_group_reduce_add(total_v[i]);                                                          \
        sum[i] = sum[i] * keep[i] + total;                                                                             \
    }                                                                                                                  \
    if (rescale) {                                                                                                     \
        _Pragma("unroll") for (int t = 0; t < 8; ++t) acc[t] *= keep;                                                \
    }                                                                                                                  \
    ushort8 pb[FA2_NK];                                                                                                \
    _Pragma("unroll") for (int b = 0; b < FA2_NK; ++b) pb[b] = intel_convert_bfloat168_as_ushort8(s[b]);             \
    _Pragma("unroll")                                                                                                  \
    for (int b = 0; b < FA2_NK; ++b) {                                                                                 \
        _Pragma("unroll")                                                                                              \
        for (int t = 0; t < 8; t += 2) {                                                                               \
            uint16 vv2;                                                                                                \
            intel_sub_group_2d_block_read_transform_16b_16r16x2c(                                                      \
                (__global void*)vh, row_bytes, M_k, row_bytes, (int2)(t * 16, (K0) + b * 16),                        \
                (__private uint*)&vv2);                                                                                \
            acc[t] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(pb[b]), as_int8(vv2.lo), acc[t]);            \
            acc[t + 1] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(pb[b]), as_int8(vv2.hi), acc[t + 1]);    \
        }                                                                                                              \
    }                                                                                                                  \
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void xe2_bf16_fa2_hd128_256grf(
    __global const ushort* restrict Q,
    __global const ushort* restrict K,
    __global const ushort* restrict V,
    __global ushort* restrict O,
    int M_q, int M_k, int heads, float scale_log2e)
{
    if (M_q <= 0 || M_k <= 0 || heads <= 0) return;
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
            (__global void*)qh, row_bytes, M_q, row_bytes, (int2)(t * 16, m0), (__private ushort*)&q[t]);
    float8 acc[8];
    _Pragma("unroll") for (int t = 0; t < 8; ++t) acc[t] = (float8)(0.0f);
    float top[8], sum[8];
    _Pragma("unroll") for (int r = 0; r < 8; ++r) { top[r] = -1.0e38f; sum[r] = 0.0f; }

    int k0 = 0;
    for (; k0 <= M_k - FA2_NK * 16; k0 += FA2_NK * 16) FA2_STEP(k0, 0)
    if (k0 < M_k) FA2_STEP(k0, 1)

    float8 inv;
    _Pragma("unroll") for (int i = 0; i < 8; ++i) inv[i] = 1.0f / sum[i];
    _Pragma("unroll")
    for (int t = 0; t < 8; ++t) {
        const ushort8 out = intel_convert_bfloat168_as_ushort8(acc[t] * inv);
        intel_sub_group_2d_block_write_16b_8r16x1c(
            (__global void*)oh, row_bytes, M_q, row_bytes, (int2)(t * 16, m0), (__private ushort*)&out);
    }
}
