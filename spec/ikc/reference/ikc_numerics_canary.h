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
 * ikc_numerics_canary.h — IKC v2 Numerics, FP8/FP4 Tag & FTZ/TF32 Canary API
 * -----------------------------------------------------------------------------
 * Pure ISO C99, zero heap allocation, zero external dependencies (not even -lm).
 * All bit conversions use memcpy/unsigned integer arithmetic (strict-aliasing
 * clean and free of implementation-defined signed right shifts).
 */

#ifndef IKC_NUMERICS_CANARY_H
#define IKC_NUMERICS_CANARY_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define IKC_NUM_API_VERSION_MAJOR 2u
#define IKC_NUM_API_VERSION_MINOR 0u

/* Canonical block geometry */
#define IKC_NUM_MXFP4_BLOCK_ELEMS 32u
#define IKC_NUM_MXFP4_BLOCK_BYTES 17u /* 1B UE8M0 + 16B packed E2M1 */
#define IKC_NUM_NVFP4_BLOCK_ELEMS 16u
#define IKC_NUM_NVFP4_BLOCK_BYTES 9u  /* 1B FP8_E4M3FN + 8B packed E2M1 */

/* Sentinel & TF32 masks */
#define IKC_NUM_TF32_RZ_MASK      0xFFFFE000u
#define IKC_NUM_TF32_LOW13_MASK   0x00001FFFu
#define IKC_NUM_F32_EXP_MASK      0x7F800000u
#define IKC_NUM_F32_MANT_MASK     0x007FFFFFu
#define IKC_NUM_F32_MIN_SUBNORM   0x00000001u /* 2^-149 */
#define IKC_NUM_F32_MAX_SUBNORM   0x007FFFFFu /* (1 - 2^-23) * 2^-126 */
#define IKC_NUM_F16_SUBNORM_HALF  0x0200u     /* +0.5 * 2^-14 (E2M1 SWAR +0.5) */

/* =========================================================================
 * Fail-Closed Status Codes
 * ========================================================================= */

typedef enum ikc_num_status {
    IKC_NUM_OK                      =  0,
    IKC_NUM_ERR_NULL_PTR            = -1,
    IKC_NUM_ERR_INVALID_ARG         = -2,
    IKC_NUM_ERR_AMBIGUOUS_DTYPE     = -3, /* e.g., generic "fp8", "e4m3", "fp4" */
    IKC_NUM_ERR_UNKNOWN_DTYPE       = -4,
    IKC_NUM_ERR_DIALECT_MISMATCH    = -5, /* e.g., E4M3FN vs FNUZ, MXFP4 vs NVFP4 */
    IKC_NUM_ERR_SCALE_DTYPE_MISMATCH= -6,
    IKC_NUM_ERR_BLOCK_SIZE_MISMATCH = -7,
    IKC_NUM_ERR_GLOBAL_SCALE_RULE   = -8,
    IKC_NUM_ERR_NAN_SCALE_OR_CODE   = -9,
    IKC_NUM_ERR_FTZ_DETECTED        = -10,
    IKC_NUM_ERR_TF32_NAN_TO_INF     = -11,
    IKC_NUM_ERR_XE2_GRF256_WG512    = -12, /* 0x78000013 load crash guard */
    IKC_NUM_ERR_XE2_GRF128_WG1024   = -13,
    IKC_NUM_ERR_BUFFER_TOO_SMALL    = -14,
    IKC_NUM_ERR_RANGE_CLAMP_REQUIRED= -15  /* BF16 |x| > 32768 for sm_75 */
} ikc_num_status_t;

/* =========================================================================
 * Explicit Non-Ambiguous Data Types & Quant Descriptors
 * ========================================================================= */

typedef enum ikc_num_dtype {
    IKC_NUM_DTYPE_UNKNOWN      = 0,
    IKC_NUM_DTYPE_F32          = 1,
    IKC_NUM_DTYPE_F16          = 2,
    IKC_NUM_DTYPE_BF16         = 3,
    IKC_NUM_DTYPE_TF32         = 4,
    IKC_NUM_DTYPE_FP8_E4M3FN   = 10, /* OCP E4M3FN: bias=7, max=448, -0 at 0x80, NaN at 0x7F/0xFF */
    IKC_NUM_DTYPE_FP8_E4M3FNUZ = 11, /* CDNA3 FNUZ: bias=8, max=240, NO -0, NaN at 0x80 */
    IKC_NUM_DTYPE_FP8_E5M2     = 12, /* OCP E5M2: bias=15, Inf at 0x7C/0xFC */
    IKC_NUM_DTYPE_UE8M0        = 20, /* Unsigned E8M0 scale: 2^(e-127), 0xFF=NaN */
    IKC_NUM_DTYPE_MXFP4        = 30, /* OCP E2M1, block=32, scale=UE8M0, no global scale */
    IKC_NUM_DTYPE_NVFP4        = 31, /* NVIDIA E2M1, block=16, scale=FP8_E4M3FN, global F32 scale */
    IKC_NUM_DTYPE_FP8_AMBIGUOUS= 90,
    IKC_NUM_DTYPE_FP4_AMBIGUOUS= 91
} ikc_num_dtype_t;

typedef enum ikc_num_backend {
    IKC_NUM_BACKEND_UNKNOWN = 0,
    IKC_NUM_BACKEND_XE2     = 1, /* bmg_g21 / bmg_g31 */
    IKC_NUM_BACKEND_RDNA4   = 2, /* gfx1200 (OCP E4M3FN/E5M2, NOT FNUZ) */
    IKC_NUM_BACKEND_CDNA3   = 3, /* gfx942 (E4M3FNUZ) */
    IKC_NUM_BACKEND_SM75    = 4, /* TITAN RTX (no native BF16/FP8 TC) */
    IKC_NUM_BACKEND_SM120   = 5, /* Blackwell (OCP E4M3FN, NVFP4) */
    IKC_NUM_BACKEND_METAL   = 6
} ikc_num_backend_t;

typedef struct ikc_num_quant_desc {
    ikc_num_dtype_t dtype;
    ikc_num_dtype_t scale_dtype;
    uint32_t        block_size;
    uint8_t         has_global_scale;
    uint8_t         allow_nan_codes;
    uint8_t         reserved[2];
} ikc_num_quant_desc_t;

typedef enum ikc_num_tf32_class {
    IKC_TF32_ZERO             = 0,
    IKC_TF32_NORMAL           = 1,
    IKC_TF32_SUBNORMAL_FTZ    = 2, /* TF32 DPAS flushes subnormals to zero */
    IKC_TF32_INF              = 3,
    IKC_TF32_NAN_PRESERVED    = 4, /* NaN has non-zero payload bits in [22:13] */
    IKC_TF32_NAN_MUTATED_INF  = 5  /* Payload only in [12:0] -> RZ mutates to +/-Inf! */
} ikc_num_tf32_class_t;

typedef struct ikc_num_dual_chain_report {
    uint32_t sequential_bits;
    uint32_t dual_chain_bits;
    double   golden_f64;
    uint8_t  orders_differ;
    uint8_t  reserved[3];
} ikc_num_dual_chain_report_t;

/* =========================================================================
 * Status / Bit-Cast / Tag Parsing & Fail-Closed Validation
 * ========================================================================= */

const char *ikc_num_status_str(ikc_num_status_t st);
const char *ikc_num_dtype_str(ikc_num_dtype_t dt);

uint32_t ikc_num_f32_to_bits(float f);
float    ikc_num_bits_to_f32(uint32_t b);
uint64_t ikc_num_f64_to_bits(double d);
double   ikc_num_bits_to_f64(uint64_t b);

/* Rejects generic "fp8", "e4m3", "fp4", "e2m1" with IKC_NUM_ERR_AMBIGUOUS_DTYPE. */
ikc_num_status_t ikc_num_parse_dtype_tag(const char *tag, ikc_num_dtype_t *out_dtype);

/* Strictly refuses dialect mismatches (e.g. E4M3FN vs FNUZ, MXFP4 vs NVFP4). */
ikc_num_status_t ikc_num_validate_pair(ikc_num_dtype_t producer, ikc_num_dtype_t consumer);

/* Checks FP8/FP4 block_size, scale_dtype, and global-scale contract. */
ikc_num_status_t ikc_num_validate_quant_desc(const ikc_num_quant_desc_t *desc);

/* Checks known backend dialect compatibility (fail-closed without emulation). */
ikc_num_status_t ikc_num_validate_backend_dtype(ikc_num_backend_t backend,
                                                ikc_num_dtype_t dtype);

/* Xe2 launch guard: grf=256, simd=16 => wg<=512 (prevents 0x78000013).
 * Also rejects grf=128, simd=16 => wg>1024, and conservatively rejects
 * grf=256 && wg>512 if simd==0 (unspecified/unknown). */
ikc_num_status_t ikc_num_check_xe2_launch(uint32_t grf_count,
                                          uint32_t simd_size,
                                          uint32_t wg_size);

/* =========================================================================
 * Bit-Exact Scalar Codecs (FP8 E4M3FN / E4M3FNUZ / E5M2, E2M1, UE8M0, FP16)
 * ========================================================================= */

double   ikc_num_fp16_bits_to_f64(uint16_t h);
double   ikc_num_bf16_bits_to_f64(uint16_t b);
uint16_t ikc_num_f32_to_bf16_rne(float f, bool *out_exceeds_fp16_safe_32768);

bool   ikc_num_fp8_is_nan(uint8_t code, ikc_num_dtype_t fmt);
bool   ikc_num_fp8_is_neg_zero(uint8_t code, ikc_num_dtype_t fmt);
bool   ikc_num_fp8_is_subnormal(uint8_t code, ikc_num_dtype_t fmt);

ikc_num_status_t ikc_num_fp8_to_f64(uint8_t code, ikc_num_dtype_t fmt, double *out_val);
ikc_num_status_t ikc_num_e2m1_to_f64(uint8_t nibble, double *out_val);
ikc_num_status_t ikc_num_ue8m0_to_f64(uint8_t exp_byte, double *out_val);

/* Branchless SWAR unpackers matching spec_xe2_runtime_and_kernel_wins.md §4.2
 * implemented with pure unsigned ISO C99 bit ops (zero signed-shift UB). */
uint16_t ikc_num_swar_e2m1_to_fp16_scaled(uint8_t nibble);              /* value * 2^-14 */
uint16_t ikc_num_swar_e4m3fn_to_fp16_scaled(uint8_t c8, bool strict_nan); /* value * 2^-8 */

/* Block decoders (zero heap, caller provides out_f64[32] or out_f64[16]). */
ikc_num_status_t ikc_num_decode_mxfp4_block_f64(const uint8_t block[IKC_NUM_MXFP4_BLOCK_BYTES],
                                                double out_f64[IKC_NUM_MXFP4_BLOCK_ELEMS]);
ikc_num_status_t ikc_num_decode_nvfp4_block_f64(const uint8_t block[IKC_NUM_NVFP4_BLOCK_BYTES],
                                                float global_scale_f32,
                                                double out_f64[IKC_NUM_NVFP4_BLOCK_ELEMS]);

/* =========================================================================
 * TF32-RZ Truncation, FTZ Subnormal Canaries & Dual-Chain Ordering Probe
 * ========================================================================= */

uint32_t             ikc_num_f32_bits_to_tf32_rz(uint32_t f32_bits);
ikc_num_tf32_class_t ikc_num_tf32_rz_classify(uint32_t f32_bits, uint32_t *out_tf32_bits);

/* Verify a device/host output kept FP32 subnormal (0x00000001) non-zero. */
ikc_num_status_t ikc_num_check_ftz_canary_f32(uint32_t observed_min_subnorm_bits);

/* Verify a device/host SWAR FP16 +/-0.5 subnormal (0x0200) was not flushed. */
ikc_num_status_t ikc_num_check_ftz_canary_fp16_subnorm(uint16_t observed_fp16_bits);

/* Volatile host-side probe checking whether current CPU/FPU runtime flushes
 * binary32 subnormals (returns IKC_NUM_ERR_FTZ_DETECTED if FTZ/DAZ is active). */
ikc_num_status_t ikc_num_probe_host_ftz_f32(void);

/* Deterministic 4-element even/odd dual-chain vs sequential FP32 comparison.
 * Illustrates arXiv:2612.37941 dual-chain ordering divergence vs FP64 oracle. */
ikc_num_status_t ikc_num_dual_chain_probe(const float x[4],
                                          ikc_num_dual_chain_report_t *out_report);

#ifdef __cplusplus
}
#endif

#endif /* IKC_NUMERICS_CANARY_H */
