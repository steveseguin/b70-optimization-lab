/*
 * SPDX-License-Identifier: MIT-0
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy of
 * this software and associated documentation files (the "Software"), to deal in
 * the Software without restriction, including without limitation the rights to
 * use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
 * of the Software, and to permit persons to whom the Software is furnished to do
 * so.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 * -----------------------------------------------------------------------------
 * k5_s8x8_guard.h — Pure freestanding ISO C99 reference oracle for BACKLOG K5:
 *   1. Zero-repack s8 x s8 prefill 16r8x1c VNNI B-operand transpose layout
 *      packer/unpacker modeling intel_sub_group_2d_block_read_transpose_32b_16r8x1c
 *      (0 repack, 0 SLM, 0 B extra permanent weight VRAM) plus SIMD16 short8
 *      A-operand 8r16x1c tile model (intel-xpu-backend-for-triton#474).
 *   2. Exact integer s8 x s8 -> i32 (overflow-checked or saturating) -> FP64
 *      per-token / per-channel scaled dot & tile GEMM reference oracle.
 *   3. Local=512 (8x4 SGs) tile mapper with GROUP_SIZE_M L2 swizzle, explicit
 *      rejection of Local=256 (4x4 SGs, Trap #16), and bmg_g31 / bmg_g21
 *      alignment, L2-strip, and runtime wave-slot checks.
 *   4. Hard compile-time (K5_STATIC_ASSERT_GRF_WG) and runtime guards blocking
 *      grf_size == 256 && wg_size > 512 (SIMD16) (0x78000013 zeKernelCreate
 *      load crash, Trap #5), plus num_sg, slm_bytes == 0, spill == 0,
 *      extra_weight_vram_bytes == 0, short-A DPAS, W4A4, and FP64 .spv checks.
 *   5. Zero-heap IKCVEC2 binary pack parser & CRC-32C verifier.
 *
 * Freestanding contract:
 *   - Includes ONLY <limits.h>, <stddef.h>, <stdint.h>.
 *   - Zero heap allocation (no malloc/calloc/realloc/free).
 *   - Zero libm / libc undefined symbols under -ffreestanding -fno-stack-protector
 *     at -O0, -O2, and -O3.
 *   - Overflow-safe arithmetic and fail-closed validation: caller output buffers
 *     are left completely untouched on any error.
 *
 * Honesty note:
 *   - Hardware SKU table figures mirror the design blueprint; bmg_g21 / B65
 *     entries are marked is_silicon_verified = 0. Exact IGC built-in register
 *     lane permutations and LSC byte-pitch alignment rules are tagged
 *     [MODEL_ASSUMPTION] / [VERIFY_HDR] pending live SDK header verification.
 */

#ifndef K5_S8X8_GUARD_H_
#define K5_S8X8_GUARD_H_

#include <limits.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Compile-Time Guards (C99 / C11 / C++11+ / OpenCL C compatible)
 * ========================================================================= */

#define K5_PASTE_INNER_(a, b) a##b
#define K5_PASTE_(a, b) K5_PASTE_INNER_(a, b)

#if defined(__cplusplus) && (__cplusplus >= 201103L)
#define K5_STATIC_ASSERT_COND_(cond, name, msg) \
    static_assert((cond), msg)
#elif defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L)
#define K5_STATIC_ASSERT_COND_(cond, name, msg) \
    _Static_assert((cond), msg)
#else
/* In strict ISO C99, invoke at file scope to avoid unused-local-typedef warnings. */
#define K5_STATIC_ASSERT_COND_(cond, name, msg) \
    typedef char K5_PASTE_(k5_sa_, name)[(cond) ? 1 : -1]
#endif

/*
 * Hard Xe2 GRF/SIMD/WG load-crash guard:
 *   - grf_size must be 128 or 256
 *   - simd_size must be 16 (Xe2 Battlemage DPAS SIMD16)
 *   - wg_size > 0 and divisible by simd_size
 *   - grf_size == 256 => wg_size <= 512 (prevents 0x78000013 zeKernelCreate crash)
 *   - grf_size == 128 => wg_size <= 1024
 */
#define K5_GRF_WG_IS_VALID(grf_size, simd_size, wg_size)         \
    ((((grf_size) == 128) || ((grf_size) == 256)) &&             \
     ((simd_size) == 16) &&                                      \
     ((wg_size) > 0) &&                                          \
     (((wg_size) % (simd_size)) == 0) &&                         \
     (((grf_size) != 256) || ((wg_size) <= 512)) &&              \
     (((grf_size) != 128) || ((wg_size) <= 1024)))

#define K5_STATIC_ASSERT_GRF_WG_NAMED(name, grf_size, simd_size, wg_size) \
    K5_STATIC_ASSERT_COND_(                                               \
        K5_GRF_WG_IS_VALID((grf_size), (simd_size), (wg_size)),           \
        name,                                                             \
        "K5 Xe2 guard: invalid GRF/SIMD/WG (grf==256 && wg>512 causes 0x78000013)")

#define K5_STATIC_ASSERT_GRF_WG(grf_size, simd_size, wg_size) \
    K5_STATIC_ASSERT_GRF_WG_NAMED(K5_PASTE_(grf_wg_, __LINE__), \
                                  (grf_size), (simd_size), (wg_size))

/* Full K5 L2-strip prefill kernel compile-time contract (Local=512, 8x4 SGs, 0 SLM, 0 extra VRAM) */
#define K5_STATIC_ASSERT_PREFILL_KERNEL(name, grf_size, simd_size, wg_size, \
                                        num_sg, sg_m, sg_n, slm_bytes,      \
                                        extra_vram_bytes)                   \
    K5_STATIC_ASSERT_COND_(                                                 \
        K5_GRF_WG_IS_VALID((grf_size), (simd_size), (wg_size)) &&           \
        ((grf_size) == 256) &&                                              \
        ((wg_size) == 512) &&                                               \
        ((num_sg) == 32) &&                                                 \
        ((sg_m) == 8) &&                                                    \
        ((sg_n) == 4) &&                                                    \
        ((sg_m) * (sg_n) == (num_sg)) &&                                    \
        ((num_sg) * (simd_size) == (wg_size)) &&                            \
        ((slm_bytes) == 0) &&                                               \
        ((extra_vram_bytes) == 0),                                          \
        name,                                                               \
        "K5 prefill guard: requires 256-GRF, SIMD16, Local=512 (8x4=32 SGs), SLM=0, extra_VRAM=0")

/* =========================================================================
 * Constants
 * ========================================================================= */

#define K5_API_VERSION_MAJOR            1u
#define K5_API_VERSION_MINOR            0u

/* Xe2 Battlemage execution & register file constants */
#define K5_XE2_SIMD_WIDTH               16u
#define K5_XE2_GRF_BYTES                64u    /* 512 bits/GRF = 16 x i32 lanes */
#define K5_XE2_GRF128                   128u
#define K5_XE2_GRF256                   256u
#define K5_XE2_GRF128_MAX_WG            1024u
#define K5_XE2_GRF256_MAX_WG            512u   /* Trap #5: >512 crashes zeKernelCreate */
#define K5_XE2_GRF128_THREADS_PER_XC    64u
#define K5_XE2_GRF256_THREADS_PER_XC    32u
#define K5_ZE_ERR_LOAD_0X78000013       0x78000013u

/* Approved Local=512 (8x4 SGs) L2-strip DPAS prefill geometry */
#define K5_L512_SG_M                    8u
#define K5_L512_SG_N                    4u
#define K5_L512_NUM_SG                  32u
#define K5_L512_WG_SIZE                 512u
#define K5_L512_SG_TILE_M               32u
#define K5_L512_SG_TILE_N               32u
#define K5_L512_WG_TILE_M               256u   /* 8 * 32 */
#define K5_L512_WG_TILE_N               128u   /* 4 * 32 */
#define K5_L512_DPAS_TILES_M            4u     /* 32 / 8 */
#define K5_L512_DPAS_TILES_N            2u     /* 32 / 16 */
#define K5_L512_ACC_GRFS_256            64u    /* 4 * 2 * 8 GRFs */
#define K5_DEFAULT_GROUP_SIZE_M         8u
#define K5_MAX_GROUP_SIZE_M             64u

/* Rejected Local=256 (4x4 SGs) geometry (Trap #16) */
#define K5_L256_SG_M                    4u
#define K5_L256_SG_N                    4u
#define K5_L256_NUM_SG                  16u
#define K5_L256_WG_SIZE                 256u
#define K5_L256_EQUIV_ACC_GRFS_256      128u   /* Same 256x128 WG with 4x4 SGs */

/* Xe2 DPAS s8 x s8 (k=32) & 2D block IO tile dimensions */
#define K5_DPAS_M                       8u
#define K5_DPAS_N                       16u
#define K5_DPAS_K_I8                    32u

/* B-operand: intel_sub_group_2d_block_read_transpose_32b_16r8x1c (16N x 32K) */
#define K5_BLOCK_16R8X1C_ROWS           16u    /* N dimension per block read */
#define K5_BLOCK_16R8X1C_COLS_U32       8u     /* 8 x 32b words = 32 int8 K-elems */
#define K5_BLOCK_16R8X1C_K_BYTES        32u
#define K5_BLOCK_16R8X1C_WORDS          128u   /* 8 * 16 uint32_t */
#define K5_BLOCK_16R8X1C_BYTES          512u

/* A-operand: intel_sub_group_2d_block_read_16b_8r16x1c (8M x 32K, short8 SIMD16) */
#define K5_BLOCK_8R16X1C_ROWS           8u     /* M dimension per block read */
#define K5_BLOCK_8R16X1C_COLS_U16       16u    /* 16 x 16b words = 32 int8 K-elems */
#define K5_BLOCK_8R16X1C_K_BYTES        32u
#define K5_BLOCK_8R16X1C_WORDS          128u   /* 8 * 16 uint16_t */
#define K5_BLOCK_8R16X1C_BYTES          256u

/* Alignment & transient L2 strip budget [MODEL_ASSUMPTION / VERIFY_HDR] */
#define K5_LSC_2D_BASE_ALIGN            64u
#define K5_LSC_2D_PITCH_ALIGN           64u
#define K5_LSC_2D_MIN_PITCH             64u
#define K5_LSC_2D_K_GRAN_I8             4u     /* 32-bit element width along K */
#define K5_SCALE_ALIGN                  4u     /* float/int32 natural align */
#define K5_SCALE_F64_ALIGN              8u     /* double natural align */

#define K5_BMG_G31_L2_BYTES             (24u * 1024u * 1024u)
#define K5_BMG_G31_L2_STRIP_CAP_BYTES   (8u * 1024u * 1024u)   /* Spec §4.1: <= 8 MiB */
#define K5_BMG_G21_L2_BYTES             (18u * 1024u * 1024u)
#define K5_BMG_G21_L2_STRIP_CAP_BYTES   (6u * 1024u * 1024u)   /* [MODEL_ASSUMPTION] 1/3 L2 */

/* INT8 / INT32 exact product bounds */
#define K5_I8_MIN_VAL                   (-128)
#define K5_I8_MAX_VAL                   127
#define K5_I8_MAX_PROD_ABS              16384  /* (-128) * (-128) */

/* IKCVEC2 binary container constants */
#define K5_VEC_MAGIC_BYTES              8u
#define K5_VEC_VERSION                  2u
#define K5_VEC_ENDIAN_TAG               0x01020304u
#define K5_VEC_PACK_S8X8_PREFILL        105u   /* [MODEL_ASSUMPTION] K5 pack_id */
#define K5_VEC_HDR_BYTES                64u
#define K5_VEC_CASE_BYTES               64u
#define K5_VEC_ALIGN_BYTES              64u

#define K5_VEC_FLAG_HAS_SPARSE_INT      (1u << 0)
#define K5_VEC_FLAG_HAS_NEG_CONTROL     (1u << 1)

#define K5_CASE_FLAG_ODD_SHAPE          (1u << 0)
#define K5_CASE_FLAG_OVERFLOW_OR_INF    (1u << 1)
#define K5_CASE_FLAG_SPARSE_EXACT       (1u << 2)
#define K5_CASE_FLAG_UNALIGNED          (1u << 3)
#define K5_CASE_FLAG_NEG_CONTROL        (1u << 4)
#define K5_CASE_FLAG_SATURATE_I32       (1u << 5)

/* =========================================================================
 * Status Codes & Enumerations
 * ========================================================================= */

typedef enum k5_status {
    K5_OK                         = 0,
    K5_ERR_NULL_PTR               = -1,
    K5_ERR_INVALID_ARG            = -2,
    K5_ERR_BAD_TARGET             = -3,
    K5_ERR_BAD_SHAPE              = -4,
    K5_ERR_BAD_STRIDE             = -5,
    K5_ERR_BAD_ALIGN              = -6,
    K5_ERR_OVERFLOW               = -7,
    K5_ERR_INT32_OVERFLOW         = -8,
    K5_ERR_NONFINITE              = -9,
    K5_ERR_BUFFER_TOO_SMALL       = -10,
    K5_ERR_BAD_GRF_SIZE           = -11,
    K5_ERR_BAD_SIMD_SIZE          = -12,
    K5_ERR_BAD_WG_SIZE            = -13,
    K5_ERR_XE2_GRF256_WG512_CRASH = -14, /* 0x78000013 zeKernelCreate crash */
    K5_ERR_XE2_GRF128_WG1024      = -15,
    K5_ERR_BAD_NUM_SG             = -16,
    K5_ERR_LOCAL256_REJECTED      = -17, /* Trap #16: 4x4 SGs regresses DPAS */
    K5_ERR_BAD_SG_LAYOUT          = -18,
    K5_ERR_SLM_FORBIDDEN          = -19, /* K5 requires 0 B SLM */
    K5_ERR_SPILL_NONZERO          = -20,
    K5_ERR_EXTRA_VRAM_FORBIDDEN   = -21, /* K5 requires 0 B extra weight VRAM */
    K5_ERR_BAD_DPAS_A_OPERAND     = -22, /* Must use SIMD16 short8 A-operand */
    K5_ERR_W4A4_FORBIDDEN         = -23, /* Trap #13: uncalibrated W4A4 banned */
    K5_ERR_FP64_SPV_FORBIDDEN     = -24, /* Zero OpCapability Float64 in .spv */
    K5_ERR_L2_STRIP_TOO_LARGE     = -25,
    K5_ERR_OOB_TILE               = -26,
    K5_ERR_VEC_BAD_MAGIC          = -27,
    K5_ERR_VEC_BAD_CRC            = -28,
    K5_ERR_VEC_BAD_FORMAT         = -29,
    K5_ERR_VEC_MISMATCH           = -30
} k5_status_t;

typedef enum k5_target_sku {
    K5_TARGET_UNKNOWN      = 0u,
    K5_TARGET_BMG_G31_B70  = 1u, /* Arc Pro B70: 32 XC, 24 MiB L2, 608 GB/s */
    K5_TARGET_BMG_G31_B65  = 2u, /* Arc Pro B65: 20 XC, <=24 MiB L2 [UNVERIFIED_SILICON] */
    K5_TARGET_BMG_G21_B60  = 3u, /* Arc Pro B60: 20 XC, 18 MiB L2, 456 GB/s [UNVERIFIED_SILICON] */
    K5_TARGET_BMG_G21_B580 = 4u, /* Arc B580:    20 XC, 18 MiB L2, 456 GB/s [UNVERIFIED_SILICON] */
    K5_TARGET_BMG_G21_B50  = 5u  /* Arc Pro B50: 16 XC, <=18 MiB L2, 224 GB/s [UNVERIFIED_SILICON] */
} k5_target_sku_t;

typedef enum k5_align_mode {
    K5_ALIGN_ANY          = 0u, /* Byte-level oracle check (allows arbitrary unaligned tail) */
    K5_ALIGN_HW_2D_BLOCK  = 1u, /* 64 B base, >=64 B & 64 B-aligned pitch, K%4==0 [VERIFY_HDR] */
    K5_ALIGN_HW_FULL_TILE = 2u  /* HW_2D_BLOCK + M%256==0, N%128==0, K%32==0 */
} k5_align_mode_t;

typedef enum k5_acc_mode {
    K5_ACC_FAIL_CLOSED_I32 = 0u, /* Return K5_ERR_INT32_OVERFLOW if |acc| exceeds int32 */
    K5_ACC_SATURATE_I32    = 1u  /* Clamp to [INT32_MIN, INT32_MAX] and count saturations */
} k5_acc_mode_t;

typedef enum k5_vec_op {
    K5_VEC_OP_PACK_16R8X1C = 1u,
    K5_VEC_OP_DOT_S8S8_I32 = 2u,
    K5_VEC_OP_GEMM_S8S8_F64= 3u,
    K5_VEC_OP_TILE_MAP     = 4u,
    K5_VEC_OP_GUARD_CHECK  = 5u
} k5_vec_op_t;

/* =========================================================================
 * Structures
 * ========================================================================= */

typedef struct k5_target_info {
    uint32_t sku;                 /* k5_target_sku_t */
    uint32_t die_is_g31;          /* 1 = bmg_g31, 0 = bmg_g21 */
    uint32_t xe_core_count;
    uint32_t xmx_count;
    uint32_t l2_bytes;
    uint32_t l2_strip_cap_bytes;  /* Transient w_strip_to_i8 L2 cap [MODEL_ASSUMPTION] */
    uint64_t vram_bytes;
    uint32_t pin_bw_gbps;
    uint32_t is_silicon_verified; /* 1 = B70 silicon table; 0 = pending real SKU receipt */
} k5_target_info_t;

typedef struct k5_kernel_desc {
    uint32_t target;                  /* k5_target_sku_t */
    uint32_t grf_size;                /* Must be 128 or 256 (K5 prefill requires 256) */
    uint32_t simd_size;               /* Must be 16 */
    uint32_t wg_size;                 /* Must be 512 for K5 L2-strip prefill */
    uint32_t num_sg;                  /* Must match sg_m_count * sg_n_count and wg_size/simd_size */
    uint32_t sg_m_count;              /* Must be 8 (rejects Local=256 4x4) */
    uint32_t sg_n_count;              /* Must be 4 */
    uint32_t slm_bytes;               /* Must be 0 */
    uint32_t spill_bytes;             /* Must be 0 */
    uint32_t private_bytes;           /* Must be 0 */
    uint32_t scratch_bytes;           /* Must be 0 */
    uint64_t extra_weight_vram_bytes; /* Must be 0 */
    uint32_t uses_short_a_operand;    /* Must be 1 (SIMD16 DPAS short8 A-operand rule) */
    uint32_t uses_w4a4;               /* Must be 0 (Trap #13) */
    uint32_t uses_fp64_spv;           /* Must be 0 (no OpCapability Float64 in .spv) */
} k5_kernel_desc_t;

typedef struct k5_guard_report {
    int32_t  status;               /* k5_status_t */
    uint32_t ze_hazard_code;       /* K5_ZE_ERR_LOAD_0X78000013 if tripped, else 0 */
    uint32_t threads_per_xc;
    uint32_t wave_slots;           /* 0 if launch_wgs validation N/A or failed */
    uint32_t acc_grfs_per_sg;
    uint32_t headroom_grfs_per_sg;
    uint32_t k_fold_suggested;     /* 1 or 2 when launch_wgs provided */
} k5_guard_report_t;

typedef struct k5_tile_map_req {
    uint32_t target;       /* k5_target_sku_t */
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t group_size_m; /* 0 => K5_DEFAULT_GROUP_SIZE_M (8) */
    uint32_t sg_m_count;   /* Must be 8 (4 rejected as Local=256) */
    uint32_t sg_n_count;   /* Must be 4 */
    uint32_t wg_size;      /* Must be 512 */
    uint32_t simd_size;    /* Must be 16 */
    uint32_t grf_size;     /* Must be 256 */
    uint32_t pid;          /* Work-group linear id in [0, num_m_tiles * num_n_tiles) */
    uint32_t sg_id;        /* Sub-group linear id in [0, 32) */
    uint64_t lda_bytes;    /* Row stride of A_i8 [M, K] in bytes */
    uint64_t ldb_bytes;    /* Row stride of B_i8 [N, K] in bytes */
    uint64_t ldc_elems;    /* Row stride of C_out [M, N] in elements */
    uint64_t base_a_addr;  /* Byte address (or mock aligned address) of A_i8 */
    uint64_t base_b_addr;  /* Byte address of B_i8 */
    uint64_t base_c_addr;  /* Byte address of C_out */
    uint32_t align_mode;   /* k5_align_mode_t */
} k5_tile_map_req_t;

typedef struct k5_tile_map_out {
    uint32_t num_m_tiles;
    uint32_t num_n_tiles;
    uint32_t total_wgs;
    uint32_t tile_m;
    uint32_t tile_n;
    uint32_t sg_m;
    uint32_t sg_n;
    uint32_t m0;
    uint32_t n0;
    uint32_t valid_m;              /* Clamped rows in [0..32] owned by this SG */
    uint32_t valid_n;              /* Clamped cols in [0..32] owned by this SG */
    uint32_t is_tail_m;
    uint32_t is_tail_n;
    uint32_t wave_slots;
    uint32_t k_fold_suggested;
    uint32_t acc_grfs_per_sg;
    uint32_t headroom_grfs_per_sg;
} k5_tile_map_out_t;

/*
 * Register-major VNNI B-operand tile matching
 *   intel_sub_group_2d_block_read_transpose_32b_16r8x1c
 * covering [n0..n0+15, k0..k0+31] (16 rows x 8 uint32_t cols = 512 B).
 *
 * [MODEL_ASSUMPTION]: Logical layout is words[k_group * 16u + n_local], where
 *   - k_group in [0..7] selects K slice [4*k_group .. 4*k_group+3],
 *   - n_local in [0..15] corresponds to SIMD16 lane / B row (n0 + n_local),
 *   - byte b in [0..3] (little-endian) of the uint32_t word holds int8
 *     B[n0 + n_local, k0 + 4*k_group + b] (0 if out of bounds).
 */
typedef struct k5_vnni_b_16r8x1c {
    uint32_t words[K5_BLOCK_16R8X1C_WORDS];
} k5_vnni_b_16r8x1c_t;

/*
 * SIMD16 short8 A-operand tile matching
 *   intel_sub_group_2d_block_read_16b_8r16x1c
 * covering [m0..m0+7, k0..k0+31] (8 rows x 16 uint16_t cols = 256 B).
 *
 * [MODEL_ASSUMPTION]: Logical layout is words[m_local * 16u + k_pair], where
 *   - m_local in [0..7] selects row m0 + m_local (register index in short8),
 *   - k_pair in [0..15] corresponds to SIMD16 lane / K pair [2*k_pair, 2*k_pair+1],
 *   - low byte holds int8 A[m0 + m_local, k0 + 2*k_pair],
 *   - high byte holds int8 A[m0 + m_local, k0 + 2*k_pair + 1] (0 if OOB).
 */
typedef struct k5_vnni_a_8r16x1c {
    uint16_t words[K5_BLOCK_8R16X1C_WORDS];
} k5_vnni_a_8r16x1c_t;

typedef struct k5_l2_strip_plan {
    uint32_t n_strip;
    uint32_t K;
    uint64_t weights_i8_bytes;           /* 64 B-aligned n_strip * K */
    uint64_t scales_f32_bytes;           /* 64 B-aligned n_strip * 4 */
    uint64_t total_strip_bytes;          /* transient L2 scratch only */
    uint64_t permanent_extra_vram_bytes; /* always 0 */
    uint32_t fits_l2_cap;                /* 1 if <= target.l2_strip_cap_bytes */
} k5_l2_strip_plan_t;

typedef struct k5_gemm_stats {
    uint64_t saturated_cells;
    int64_t  min_acc_i64;
    int64_t  max_acc_i64;
    int64_t  max_abs_acc_i64;
} k5_gemm_stats_t;

typedef struct k5_vec_pack_hdr {
    uint32_t version;
    uint32_t endian_tag;
    uint32_t pack_id;
    uint32_t num_cases;
    uint32_t flags;
    uint32_t header_crc32c;
    uint64_t payload_bytes;
    uint64_t toc_offset;
} k5_vec_pack_hdr_t;

typedef struct k5_vec_case_entry {
    uint32_t case_id;
    uint32_t op;
    int32_t  expected_status;
    uint32_t shape_flags;
    uint64_t desc_offset;
    uint64_t input_offset;
    uint64_t input_bytes;
    uint64_t golden_offset;
    uint64_t golden_bytes;
    uint32_t golden_crc32c;
} k5_vec_case_entry_t;

typedef struct k5_vec_report {
    uint32_t cases_total;
    uint32_t cases_passed;
    uint32_t positive_cases;
    uint32_t negative_cases;
    uint32_t first_failed_case_id;
    int32_t  first_error_status;
} k5_vec_report_t;

/* =========================================================================
 * Utility, Target, Guard & Planner API
 * ========================================================================= */

const char *k5_status_str(k5_status_t st);

k5_status_t k5_target_get_info(uint32_t target_sku, k5_target_info_t *out_info);

/* Freestanding little-endian serialization helpers (zero strict-aliasing UB). */
uint32_t k5_rd_u32_le(const uint8_t *p);
int32_t  k5_rd_i32_le(const uint8_t *p);
uint64_t k5_rd_u64_le(const uint8_t *p);
double   k5_rd_f64_le(const uint8_t *p);

void k5_wr_u32_le(uint8_t *p, uint32_t v);
void k5_wr_i32_le(uint8_t *p, int32_t v);
void k5_wr_u64_le(uint8_t *p, uint64_t v);
void k5_wr_f64_le(uint8_t *p, double v);

/* CRC-32C (Castagnoli 0x82F63B78 reflected). Pass seed=0u for standard init. */
uint32_t k5_crc32c(uint32_t seed, const uint8_t *data, size_t len);

/* Saturating conversion from int64_t to int32_t. Sets *out_did_sat (0/1) if non-NULL. */
int32_t k5_i64_to_i32_sat(int64_t acc, uint32_t *out_did_sat);

/*
 * Runtime Xe2 GRF/SIMD/WG guard (blocks grf==256 && wg>512 0x78000013 crash).
 * Always sets out_ze_hazard (if non-NULL) to K5_ZE_ERR_LOAD_0X78000013 when tripped.
 */
k5_status_t k5_validate_grf_wg(uint32_t grf_size,
                               uint32_t simd_size,
                               uint32_t wg_size,
                               uint32_t *out_ze_hazard);

/* Runtime wave-slot & 2-K-slice/SG wave-folding helper (zero hardcoded G31). */
k5_status_t k5_compute_wave_slots(uint32_t target_sku,
                                  uint32_t grf_size,
                                  uint32_t simd_size,
                                  uint32_t wg_size,
                                  uint32_t launch_wgs,
                                  uint32_t *out_wave_slots,
                                  uint32_t *out_k_fold);

/* Full kernel descriptor guard (GRF/WG + Local=512 8x4 + num_sg + SLM=0 + spill=0 + extra VRAM=0). */
k5_status_t k5_validate_kernel_desc(const k5_kernel_desc_t *desc,
                                    uint32_t launch_wgs,
                                    k5_guard_report_t *out_report);

/* Transient w_strip_to_i8 L2 strip budget planner (0 B permanent weight VRAM). */
k5_status_t k5_plan_l2_strip(uint32_t target_sku,
                             uint32_t n_strip,
                             uint32_t K,
                             k5_l2_strip_plan_t *out_plan);

/* Local=512 (8x4 SGs) tile mapper with GROUP_SIZE_M swizzle & alignment checks. */
k5_status_t k5_tile_map(const k5_tile_map_req_t *req, k5_tile_map_out_t *out_map);

/* =========================================================================
 * 16r8x1c VNNI B-Operand & 8r16x1c A-Operand Layout API
 * ========================================================================= */

/* Pack one 16N x 32K tile directly from row-major B_i8[N, K] (HW zero-pad on OOB). */
k5_status_t k5_b_pack_16r8x1c_tile(const int8_t *B_i8,
                                   uint32_t N,
                                   uint32_t K,
                                   size_t ldb_bytes,
                                   uint32_t n0,
                                   uint32_t k0,
                                   uint32_t align_mode,
                                   uint64_t base_b_addr,
                                   k5_vnni_b_16r8x1c_t *out_tile);

/* Unpack one 16r8x1c tile back to row-major B_out[N, K] (clamped to valid region). */
k5_status_t k5_b_unpack_16r8x1c_tile(const k5_vnni_b_16r8x1c_t *tile,
                                     int8_t *B_out,
                                     uint32_t N,
                                     uint32_t K,
                                     size_t ldb_bytes,
                                     uint32_t n0,
                                     uint32_t k0);

/* Extract single int8 value at (n_local in 0..15, k_local in 0..31) from 16r8x1c tile. */
k5_status_t k5_b_extract_i8_16r8x1c(const k5_vnni_b_16r8x1c_t *tile,
                                    uint32_t n_local,
                                    uint32_t k_local,
                                    int8_t *out_val);

/* Full-matrix pack/unpack helpers (ORACLE-ONLY: production K5 keeps 0 B repack!). */
k5_status_t k5_b_pack_16r8x1c_matrix(const int8_t *B_i8,
                                     uint32_t N,
                                     uint32_t K,
                                     size_t ldb_bytes,
                                     k5_vnni_b_16r8x1c_t *out_tiles,
                                     size_t max_tiles,
                                     size_t *out_num_tiles);

k5_status_t k5_b_unpack_16r8x1c_matrix(const k5_vnni_b_16r8x1c_t *tiles,
                                       size_t num_tiles,
                                       int8_t *B_out,
                                       uint32_t N,
                                       uint32_t K,
                                       size_t ldb_bytes);

/* Pack/unpack one 8M x 32K A-operand tile (SIMD16 short8 representation). */
k5_status_t k5_a_pack_8r16x1c_tile(const int8_t *A_i8,
                                   uint32_t M,
                                   uint32_t K,
                                   size_t lda_bytes,
                                   uint32_t m0,
                                   uint32_t k0,
                                   uint32_t align_mode,
                                   uint64_t base_a_addr,
                                   k5_vnni_a_8r16x1c_t *out_tile);

k5_status_t k5_a_unpack_8r16x1c_tile(const k5_vnni_a_8r16x1c_t *tile,
                                     int8_t *A_out,
                                     uint32_t M,
                                     uint32_t K,
                                     size_t lda_bytes,
                                     uint32_t m0,
                                     uint32_t k0);

/* =========================================================================
 * Symmetric INT8 Quantization & s8 x s8 -> i32 -> FP64 Oracle API
 * ========================================================================= */

/*
 * Per-row symmetric INT8 quantization (models actq_i8_row / w_strip_to_i8):
 * scale[r] = absmax / 127.0 (1.0 when absmax == 0 or subnormal scale == 0),
 * output values clamped strictly to [-127, 127]. Rejects NaN / +/-Inf.
 */
k5_status_t k5_quant_rows_sym_i8_f64(const double *src,
                                     uint32_t rows,
                                     uint32_t K,
                                     size_t ld_src_elems,
                                     int8_t *dst_i8,
                                     size_t ld_dst_bytes,
                                     double *out_scales);

/* Exact int64_t dot product (zero signed int32 UB even at K > 131071 of -128*-128). */
k5_status_t k5_dot_s8s8_i64(const int8_t *a,
                            const int8_t *b,
                            uint32_t K,
                            int64_t *out_acc_i64);

/* Checked or saturating int32_t dot product (fail-closed by default). */
k5_status_t k5_dot_s8s8_i32(const int8_t *a,
                            const int8_t *b,
                            uint32_t K,
                            uint32_t acc_mode,
                            int32_t *out_acc_i32,
                            uint32_t *out_did_sat);

/* Single SIMD16 dpas.8x8 (8M x 16N, k=32) s8 x s8 -> i32 tile step. */
k5_status_t k5_dpas_8x8_s8s8_tile_i32(const k5_vnni_a_8r16x1c_t *a_tile,
                                      const k5_vnni_b_16r8x1c_t *b_tile,
                                      const int64_t *acc_in_i64,  /* [8*16] or NULL (=0) */
                                      uint32_t acc_mode,
                                      int64_t *acc_out_i64,       /* [8*16] exact int64 */
                                      int32_t *acc_out_i32,       /* [8*16] checked/sat */
                                      uint32_t *out_sat_count);

/*
 * Naive row-major s8 x s8 -> i32 -> FP64 reference GEMM:
 *   C_out[m, n] = (double)acc_i32(m, n) * a_scale[m] * b_scale[n]
 * Strictly fail-closed (two-pass validation guarantees C_out is untouched on error).
 */
k5_status_t k5_gemm_s8s8_ref_f64(const int8_t *A_i8,
                                 const int8_t *B_i8,
                                 const double *a_scale,
                                 const double *b_scale,
                                 uint32_t M,
                                 uint32_t N,
                                 uint32_t K,
                                 size_t lda_bytes,
                                 size_t ldb_bytes,
                                 size_t ldc_elems,
                                 uint32_t acc_mode,
                                 double *C_out,
                                 k5_gemm_stats_t *out_stats);

/*
 * Zero-repack 16r8x1c / 8r16x1c DPAS-tiled GEMM oracle (0 B permanent repack,
 * 0 SLM): packs tiles transiently on the stack inside the K-loop iteration,
 * matching spec §4.1 Tile-Inside-Loop rule. Must match k5_gemm_s8s8_ref_f64
 * bit-for-bit across all valid shapes, tails, and alignments.
 */
k5_status_t k5_gemm_s8s8_16r8x1c_f64(const int8_t *A_i8,
                                     const int8_t *B_i8,
                                     const double *a_scale,
                                     const double *b_scale,
                                     uint32_t M,
                                     uint32_t N,
                                     uint32_t K,
                                     size_t lda_bytes,
                                     size_t ldb_bytes,
                                     size_t ldc_elems,
                                     uint32_t align_mode,
                                     uint64_t base_a_addr,
                                     uint64_t base_b_addr,
                                     uint32_t acc_mode,
                                     double *C_out,
                                     k5_gemm_stats_t *out_stats);

/* =========================================================================
 * IKCVEC2 Binary Vector Pack Parser & Verifier API
 * ========================================================================= */

k5_status_t k5_vec_parse_header(const uint8_t *blob,
                                size_t blob_bytes,
                                uint32_t expected_pack_id,
                                k5_vec_pack_hdr_t *out_hdr);

k5_status_t k5_vec_parse_case(const uint8_t *blob,
                              size_t blob_bytes,
                              const k5_vec_pack_hdr_t *hdr,
                              uint32_t case_idx,
                              k5_vec_case_entry_t *out_case);

/*
 * Zero-heap verifier: parses header/TOC/CRCs and runs every case (positive and
 * fail-closed negative controls) through the K5 C99 oracle. Caller supplies
 * stack/static scratch buffers (zero malloc!).
 */
k5_status_t k5_vec_verify_pack(const uint8_t *blob,
                               size_t blob_bytes,
                               uint32_t expected_pack_id,
                               double *scratch_f64,
                               size_t scratch_f64_cap,
                               int8_t *scratch_i8,
                               size_t scratch_i8_cap,
                               k5_vec_report_t *out_report);

#ifdef __cplusplus
}
#endif

#endif /* K5_S8X8_GUARD_H_ */
