// Copyright (c) 2026 Arcane contributors.
// SPDX-License-Identifier: MIT-0
//
// xe2_bf16_xmx_256grf.cl — BMG-G31 (Xe2) 256-GRF BF16 XMX GEMM with L2 N-band super-tile swizzle.
// Hardware walks group_id(0) fastest; swizzling (gm, gn) by N-band width `swz` keeps W hot in L1/L2 (16 MiB)
// across M-tiles instead of thrashing wide N matrices.
//
// Compile to SPIR-V (requires ocloc 26.44+):
//   ocloc compile -file xe2_bf16_xmx_256grf.cl -device bmg_g31 \
//     -options "-cl-std=CL2.0 -ze-opt-large-register-file" -out_dir <out>
// Runtime Level Zero creation flag: "-ze-opt-large-register-file" (with ZE_MODULE_FORMAT_IL_SPIRV).

// Matches xe2_video_ops.hpp epilogue: bias add -> optional BF16-rounded GELU-tanh -> BF16 round.
static inline ushort epilogue_bf16(float v, float bv, int act) {
    v += bv;
    if (act == 1) {
        ushort ub = intel_convert_bfloat16_as_ushort(v);
        float x = as_float(((uint)ub) << 16);
        float z = (x + x * 0.044715f * x * x) * (2.0f * 0.7978845608028654f);
        float t = 1.0f - 2.0f / (exp(z) + 1.0f);
        v = x * 0.5f * (t + 1.0f);
    }
    return intel_convert_bfloat16_as_ushort(v);
}

// Swizzle linear group id (gx, gy) into (gm, gn) with N-band width = swz (e.g. 4 or 8).
// group_id(0) walks fast -> consecutive work-groups share the same N-band across M-tiles.
static inline void swizzle_nm(int num_m, int num_n, int swz, int* om, int* on) {
    const int linear = (int)get_group_id(1) * (int)get_num_groups(0) + (int)get_group_id(0);
    if (swz <= 0) {
        *om = linear % num_m;
        *on = linear / num_m;
        return;
    }
    const int band = linear / (num_m * swz);
    const int first_n = band * swz;
    const int width = min(swz, num_n - first_n);
    const int inside = linear - band * (num_m * swz);
    *on = first_n + (inside % width);
    *om = inside / width;
}

#define DEFINE_RM_SWZ(NAME, RB, CB) \
__attribute__((intel_reqd_sub_group_size(16))) \
__kernel void NAME( \
    __global const ushort* restrict A, \
    __global const ushort* restrict W, \
    __global const ushort* restrict bias, \
    __global ushort* restrict C, \
    int M, int N, int K, int act, int swz) \
{ \
    const int n_per_wg = (int)(get_local_size(0) / 16); \
    const int m_per_wg = (int)get_local_size(1); \
    const int num_m = (M + m_per_wg * RB * 8 - 1) / (m_per_wg * RB * 8); \
    const int num_n = (N + n_per_wg * CB * 16 - 1) / (n_per_wg * CB * 16); \
    int gm, gn; \
    swizzle_nm(num_m, num_n, swz, &gm, &gn); \
    if (gm >= num_m || gn >= num_n) return; \
    const int m0 = (gm * m_per_wg + (int)get_local_id(1)) * (RB * 8); \
    const int n0 = (gn * n_per_wg + (int)get_local_id(0) / 16) * (CB * 16); \
    if (m0 >= M || n0 >= N) return; \
    float8 acc[RB][CB]; \
    _Pragma("unroll") for (int r = 0; r < RB; ++r) \
        _Pragma("unroll") for (int c = 0; c < CB; ++c) acc[r][c] = (float8)(0.0f); \
    const int pitch = K * 2 - 1; \
    const int blocks = (K + 15) / 16; \
    int8 wt_cur[CB]; \
    _Pragma("unroll") for (int c = 0; c < CB; ++c) \
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c( \
            (__global void*)W, pitch, N, pitch, (int2)(0, n0 + c * 16), (__private uint*)&wt_cur[c]); \
    for (int b = 0; b < blocks; ++b) { \
        short8 at[RB]; \
        _Pragma("unroll") for (int r = 0; r < RB; ++r) \
            intel_sub_group_2d_block_read_16b_8r16x1c( \
                (__global void*)A, pitch, M, pitch, (int2)(b * 16, m0 + r * 8), (__private ushort*)&at[r]); \
        int8 wt_nxt[CB]; \
        if (b + 1 < blocks) { \
            _Pragma("unroll") for (int c = 0; c < CB; ++c) \
                intel_sub_group_2d_block_read_transpose_32b_16r8x1c( \
                    (__global void*)W, pitch, N, pitch, (int2)((b + 1) * 8, n0 + c * 16), (__private uint*)&wt_nxt[c]); \
        } \
        _Pragma("unroll") for (int c = 0; c < CB; ++c) \
            _Pragma("unroll") for (int r = 0; r < RB; ++r) \
                acc[r][c] = intel_sub_group_bf16_bf16_matrix_mad_k16(at[r], wt_cur[c], acc[r][c]); \
        if (b + 1 < blocks) { \
            _Pragma("unroll") for (int c = 0; c < CB; ++c) wt_cur[c] = wt_nxt[c]; \
        } \
    } \
    const int lane = (int)get_sub_group_local_id(); \
    _Pragma("unroll") for (int c = 0; c < CB; ++c) { \
        const int col = n0 + c * 16 + lane; \
        if (col < N) { \
            const float bv = bias ? as_float(((uint)bias[col]) << 16) : 0.0f; \
            _Pragma("unroll") for (int r = 0; r < RB; ++r) \
                _Pragma("unroll") for (int i = 0; i < 8; ++i) { \
                    const int row = m0 + r * 8 + i; \
                    if (row < M) C[(size_t)row * (size_t)N + (size_t)col] = epilogue_bf16(acc[r][c][i], bv, act); \
                } \
        } \
    } \
}

#define DEFINE_VN_SWZ(NAME, RB, CB) \
__attribute__((intel_reqd_sub_group_size(16))) \
__kernel void NAME( \
    __global const ushort* restrict A, \
    __global const ushort* restrict W, \
    __global const ushort* restrict bias, \
    __global ushort* restrict C, \
    int M, int N, int K, int act, int swz) \
{ \
    const int n_per_wg = (int)(get_local_size(0) / 16); \
    const int m_per_wg = (int)get_local_size(1); \
    const int num_m = (M + m_per_wg * RB * 8 - 1) / (m_per_wg * RB * 8); \
    const int num_n = (N + n_per_wg * CB * 16 - 1) / (n_per_wg * CB * 16); \
    int gm, gn; \
    swizzle_nm(num_m, num_n, swz, &gm, &gn); \
    if (gm >= num_m || gn >= num_n) return; \
    const int m0 = (gm * m_per_wg + (int)get_local_id(1)) * (RB * 8); \
    const int n0 = (gn * n_per_wg + (int)get_local_id(0) / 16) * (CB * 16); \
    if (m0 >= M || n0 >= N) return; \
    float8 acc[RB][CB]; \
    _Pragma("unroll") for (int r = 0; r < RB; ++r) \
        _Pragma("unroll") for (int c = 0; c < CB; ++c) acc[r][c] = (float8)(0.0f); \
    const int pitch = K * 2 - 1; \
    const int blocks = (K + 15) / 16; \
    const size_t tile_row_u32 = (size_t)blocks * 128; \
    __global const uint* W32 = (__global const uint*)W + (size_t)(n0 / 16) * tile_row_u32; \
    const int n_tiles_total = (N + 15) / 16; \
    const int n_tile0 = n0 / 16; \
    uint8 wt_cur[CB]; \
    _Pragma("unroll") for (int c = 0; c < CB; ++c) { \
        if (n_tile0 + c < n_tiles_total) \
            wt_cur[c] = intel_sub_group_block_read8(W32 + (size_t)c * tile_row_u32); \
        else \
            wt_cur[c] = (uint8)(0u); \
    } \
    for (int b = 0; b < blocks; ++b) { \
        short8 at[RB]; \
        _Pragma("unroll") for (int r = 0; r < RB; ++r) \
            intel_sub_group_2d_block_read_16b_8r16x1c( \
                (__global void*)A, pitch, M, pitch, (int2)(b * 16, m0 + r * 8), (__private ushort*)&at[r]); \
        uint8 wt_nxt[CB]; \
        if (b + 1 < blocks) { \
            _Pragma("unroll") for (int c = 0; c < CB; ++c) { \
                if (n_tile0 + c < n_tiles_total) \
                    wt_nxt[c] = intel_sub_group_block_read8(W32 + (size_t)c * tile_row_u32 + (size_t)(b + 1) * 128); \
                else \
                    wt_nxt[c] = (uint8)(0u); \
            } \
        } \
        _Pragma("unroll") for (int c = 0; c < CB; ++c) \
            _Pragma("unroll") for (int r = 0; r < RB; ++r) \
                acc[r][c] = intel_sub_group_bf16_bf16_matrix_mad_k16(at[r], as_int8(wt_cur[c]), acc[r][c]); \
        if (b + 1 < blocks) { \
            _Pragma("unroll") for (int c = 0; c < CB; ++c) wt_cur[c] = wt_nxt[c]; \
        } \
    } \
    const int lane = (int)get_sub_group_local_id(); \
    _Pragma("unroll") for (int c = 0; c < CB; ++c) { \
        const int col = n0 + c * 16 + lane; \
        if (col < N) { \
            const float bv = bias ? as_float(((uint)bias[col]) << 16) : 0.0f; \
            _Pragma("unroll") for (int r = 0; r < RB; ++r) \
                _Pragma("unroll") for (int i = 0; i < 8; ++i) { \
                    const int row = m0 + r * 8 + i; \
                    if (row < M) C[(size_t)row * (size_t)N + (size_t)col] = epilogue_bf16(acc[r][c][i], bv, act); \
                } \
        } \
    } \
}

DEFINE_RM_SWZ(rm_sg32x64_swz, 4, 4)
DEFINE_RM_SWZ(rm_sg64x32_swz, 8, 2)
DEFINE_VN_SWZ(vn_sg32x64_swz, 4, 4)
DEFINE_VN_SWZ(vn_sg64x32_swz, 8, 2)
