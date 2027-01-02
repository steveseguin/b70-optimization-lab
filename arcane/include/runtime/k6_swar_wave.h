/*
 * SPDX-License-Identifier: MIT-0
 *
 * k6_swar_wave.h — Pure ISO C99 freestanding reference oracle for K6:
 *   1. Branchless 3-op SWAR MXFP4 (E2M1, 8 nibbles / uint32_t) -> FP16/FP32
 *      bit unpackers with exact exponent-bias fold into UE8M0 block scale
 *      (32 elems/block, 0x00 = 2^-127, 0xFF = NaN per OCP MX).
 *   2. Branchless SWAR FP8 unpackers with explicit fail-closed dialect tags:
 *      E4M3FN (bias 7, 0x7F/0xFF = NaN, 0x80 = -0.0, no Inf) vs
 *      E4M3FNUZ (bias 8, 0x80 = NaN, no -0.0, no Inf).
 *      Missing, ambiguous, unknown, or mismatched tags leave output buffers
 *      100% untouched.
 *   3. Runtime xe_core_count 2-K-slice/SG wave-folding dispatch planner
 *      (32 B70, 20 B580/B65 Super, 16 B50, or arbitrary 1..1024 Xe-cores;
 *      zero hardcoded G31 32-core assumptions) with Xe2
 *      grf==256 && wg_size > 512 (0x78000013 load crash) guard.
 *
 * Freestanding contract: <stddef.h>, <stdint.h>, <limits.h> only.
 * Zero heap allocation, zero libm, strictly unsigned shifts (zero UB).
 * Distinct namespace: k6sw_ / K6SW_.
 */

#ifndef K6SW_SWAR_WAVE_H_
#define K6SW_SWAR_WAVE_H_

#include <limits.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Constants
 * ========================================================================= */

#define K6SW_API_VERSION                1u

/* OCP MXFP4 block layout (E2M1 elements + UE8M0 shared scale) */
#define K6SW_MXFP4_BLOCK_ELEMS          32u
#define K6SW_MXFP4_PACKED_BYTES         16u
#define K6SW_MXFP4_BLOCK_BYTES          17u  /* 1 B UE8M0 scale + 16 B packed E2M1 */
#define K6SW_MXFP4_CODES_PER_DWORD      8u
#define K6SW_MXFP4_DWORDS_PER_BLOCK     4u
#define K6SW_UE8M0_BIAS                 127
#define K6SW_UE8M0_NAN                  0xFFu

/* Exponent-bias fold deltas for scaled SWAR unpackers */
#define K6SW_E2M1_FP16_BIAS_FOLD        14   /* SWAR FP16 emits v * 2^-14; fold 2^+14 */
#define K6SW_E2M1_FP32_BIAS_FOLD        126  /* SWAR FP32 emits v * 2^-126; fold 2^+126 */
#define K6SW_E4M3FN_FP16_BIAS_FOLD      8    /* SWAR FP16 emits v * 2^-8; fold 2^+8 = 256 */
#define K6SW_E4M3FN_FP32_BIAS_FOLD      120  /* SWAR FP32 emits v * 2^-120; fold 2^+120 */
#define K6SW_E4M3FNUZ_FP16_BIAS_FOLD    7    /* SWAR FP16 emits v * 2^-7; fold 2^+7 = 128 */
#define K6SW_E4M3FNUZ_FP32_BIAS_FOLD    119  /* SWAR FP32 emits v * 2^-119; fold 2^+119 */

/* Canonical IEEE-754 quiet NaN & special bit patterns */
#define K6SW_FP16_QNAN                  0x7E00u
#define K6SW_FP32_QNAN                  0x7FC00000u
#define K6SW_FP32_POS_INF               0x7F800000u
#define K6SW_FP32_NEG_INF               0xFF800000u

/* Well-known runtime Xe-core counts (reference only; never hardcoded in logic) */
#define K6SW_XE_CORES_B70               32u
#define K6SW_XE_CORES_B580_B65S         20u
#define K6SW_XE_CORES_B50               16u

/* Wave-folding planner limits */
#define K6SW_MIN_XE_CORES               1u
#define K6SW_MAX_XE_CORES               1024u
#define K6SW_MAX_SG_PER_WG              64u
#define K6SW_MAX_WG_PER_XC              16u
#define K6SW_DEFAULT_K_SLICES_PER_SG    2u
#define K6SW_MAX_K_SLICES_PER_SG        2u
#define K6SW_DEFAULT_K_TILE             32u
#define K6SW_MAX_K_TILE                 65536u
#define K6SW_XE2_GRF256_MAX_WG          512u  /* Guards 0x78000013 zeKernelCreate crash */
#define K6SW_XE2_GRF128_MAX_WG          1024u

/* =========================================================================
 * Types & Status Codes
 * ========================================================================= */

typedef enum k6sw_status {
    K6SW_OK                    = 0,
    K6SW_ERR_NULL_PTR          = 1,
    K6SW_ERR_INVALID_ARG       = 2,
    K6SW_ERR_MISSING_DIALECT   = 3,
    K6SW_ERR_AMBIGUOUS_DIALECT = 4,
    K6SW_ERR_UNKNOWN_DIALECT   = 5,
    K6SW_ERR_DIALECT_MISMATCH  = 6,
    K6SW_ERR_NAN_SCALE         = 7,
    K6SW_ERR_BAD_XE_CORES      = 8,
    K6SW_ERR_BAD_K_DIM         = 9,
    K6SW_ERR_BAD_K_TILE        = 10,
    K6SW_ERR_BAD_GRF           = 11,
    K6SW_ERR_BAD_SIMD          = 12,
    K6SW_ERR_BAD_WG_SIZE       = 13,
    K6SW_ERR_XE2_GRF256_WG512  = 14,
    K6SW_ERR_XE2_GRF128_WG1024 = 15,
    K6SW_ERR_OVERFLOW          = 16,
    K6SW_ERR_OUT_OF_RANGE      = 17,
    K6SW_ERR_INVALID_PLAN      = 18
} k6sw_status_t;

/* Explicit FP8 dialect tags. Missing (0) and generic ambiguous (0xFE) fail closed. */
typedef enum k6sw_fp8_dialect {
    K6SW_FP8_DIALECT_NONE      = 0u,
    K6SW_FP8_DIALECT_E4M3FN    = 1u,    /* OCP E4M3FN: bias 7, 0x7F/0xFF=NaN, 0x80=-0.0 */
    K6SW_FP8_DIALECT_E4M3FNUZ  = 2u,    /* CDNA3 FNUZ: bias 8, 0x80=NaN, no -0.0 */
    K6SW_FP8_DIALECT_AMBIGUOUS = 0xFEu  /* Generic "fp8"/"e4m3": always rejected */
} k6sw_fp8_dialect_t;

/*
 * Exact bias-folded UE8M0 scale representation for scaled SWAR unpackers.
 *
 * When is_nan == 0:
 *   - scale_s1_bits * scale_s2_bits == 2^(e8m0 - 127 + bias_fold) EXACTLY as
 *     two strictly normal IEEE-754 binary32 powers of two for ALL e8m0 in [0..254].
 *     Multiplying a scaled SWAR E2M1 value by s1 then s2 NEVER overflows the
 *     intermediate factor, preserves +/-0.0, exact subnormals at e8m0=0, and only
 *     overflows to +/-Inf when the true mathematical product exceeds FP32 max.
 *   - When direct_valid == 1, scale_direct_bits alone equals
 *     2^(e8m0 - 127 + bias_fold) as a single normal FP32 power of two.
 *     (For FP16 fold +14: direct_valid=1 for e8m0 in [0..240];
 *      for FP32 fold +126: direct_valid=1 for e8m0 in [0..128].)
 * When is_nan == 1 (e8m0 == 0xFF):
 *   - scale_direct_bits, scale_s1_bits, and scale_s2_bits are K6SW_FP32_QNAN.
 */
typedef struct k6sw_folded_scale {
    int32_t  unbiased_exp;       /* e8m0 - 127 + bias_fold (0 when is_nan) */
    uint32_t scale_direct_bits;  /* Single FP32 power-of-2 bits if direct_valid */
    uint32_t scale_s1_bits;      /* Split normal FP32 power-of-2 factor #1 */
    uint32_t scale_s2_bits;      /* Split normal FP32 power-of-2 factor #2 */
    uint8_t  e8m0;               /* Raw UE8M0 scale byte */
    uint8_t  bias_fold;          /* +14 (FP16) or +126 (FP32) */
    uint8_t  direct_valid;       /* 1 if single-multiply factor is normal FP32 */
    uint8_t  is_nan;             /* 1 if e8m0 == 0xFF (OCP MX NaN scale) */
} k6sw_folded_scale_t;

typedef struct k6sw_wave_config {
    uint32_t xe_core_count;        /* Runtime Xe-cores: 1..1024 (required, != 0) */
    uint32_t sg_per_wg;            /* Subgroups per workgroup: 1..64 */
    uint32_t simd_size;            /* 16 or 32 (no silent default) */
    uint32_t grf_count;            /* 128 or 256 (no silent default) */
    uint32_t wg_per_xc_hint;       /* Resident WGs per Xe-core (0 => 1; max 16) */
    uint32_t max_k_slices_per_sg;  /* 0 => 2; allowed values: 1 or 2 */
    uint32_t k_dim;                /* Total K reduction dimension (> 0) */
    uint32_t k_tile;               /* Elements per K-slice tile (0 => 32; 1..65536) */
} k6sw_wave_config_t;

typedef struct k6sw_wave_plan {
    uint32_t xe_core_count;
    uint32_t sg_per_wg;
    uint32_t simd_size;
    uint32_t grf_count;
    uint32_t wg_per_xc;
    uint32_t wg_size;                   /* sg_per_wg * simd_size */
    uint32_t wave_wgs;                  /* xe_core_count * wg_per_xc */
    uint32_t active_sgs_per_wave;       /* wave_wgs * sg_per_wg */
    uint32_t max_k_slices_per_sg;       /* 1 or 2 */
    uint32_t effective_k_slices_per_sg; /* 1 if total_k_tiles <= wave_sgs else max */
    uint32_t slices_per_wave_cap;       /* active_sgs_per_wave * max_k_slices_per_sg */
    uint32_t k_dim;
    uint32_t k_tile;
    uint32_t tail_k_elems;              /* Size of final K tile: 1..k_tile */
    uint32_t num_waves;                 /* ceil(total_k_tiles / slices_per_wave_cap) */
    uint32_t last_wave_tiles;           /* Valid tiles in wave (num_waves - 1) */
    uint32_t last_wave_active_sgs;      /* Distinct SGs with >= 1 slice in last wave */
    uint32_t last_wave_dual_slice_sgs;  /* Distinct SGs with 2 slices in last wave */
    uint32_t wave_occupancy_bp;         /* Integer basis points [0..10000] */
    uint64_t total_k_tiles;             /* ceil(k_dim / k_tile) */
} k6sw_wave_plan_t;

typedef struct k6sw_k_slice {
    uint64_t tile_id;     /* Unique K-tile index in [0, total_k_tiles) */
    uint32_t wave;        /* Wave index in [0, num_waves) */
    uint32_t xe_core;     /* Target Xe-core in [0, xe_core_count) */
    uint32_t wg_in_xc;    /* Resident WG ordinal on xe_core in [0, wg_per_xc) */
    uint32_t sg_in_wg;    /* Subgroup ordinal in WG in [0, sg_per_wg) */
    uint32_t global_sg;   /* Linear SG ordinal in wave in [0, active_sgs_per_wave) */
    uint32_t slice_slot;  /* K-slice slot within SG: 0 or 1 (< max_k_slices_per_sg) */
    uint32_t k_start;     /* Inclusive K start element */
    uint32_t k_end;       /* Exclusive K end element (<= k_dim) */
} k6sw_k_slice_t;

/* =========================================================================
 * Status & Utility Helpers
 * ========================================================================= */

const char *k6sw_status_str(k6sw_status_t st);
const char *k6sw_fp8_dialect_str(k6sw_fp8_dialect_t dialect);

/* Strict IEEE-754 bit-exact FP16 -> FP32 bit expansion (preserves subnormals, -0.0). */
uint32_t k6sw_fp16_bits_to_fp32_bits(uint16_t fp16_bits);

/* Pure-integer IEEE-754 binary32 multiply by exact 2^exp2_delta with RNE subnormals. */
uint32_t k6sw_fp32_bits_mul_pow2(uint32_t fp32_bits, int32_t exp2_delta);

/* Byte-copy float <-> uint32_t helpers (strict aliasing safe, zero libm/string.h). */
uint32_t k6sw_f32_to_bits(float v);
float    k6sw_bits_to_f32(uint32_t b);

/* =========================================================================
 * 1. Branchless 3-Op SWAR MXFP4 (E2M1) + UE8M0 Exponent-Bias Fold
 * ========================================================================= */

/*
 * 2-code/dword SWAR MXFP4 -> packed FP16x2 scaled by 2^-14.
 * Input low byte holds nibble 0 at [3:0] and nibble 1 at [7:4].
 * Output dword holds lane 0 FP16 at [15:0] and lane 1 FP16 at [31:16].
 */
uint32_t k6sw_swar_mxfp4_pair_to_fp16x2_scaled(uint32_t pair_byte);

/*
 * Branchless 3-op SWAR MXFP4 (8 nibbles LSB-first in uint32_t) ->
 * 8 x FP16 bits scaled by 2^-14 (exact; +/-0.5 emitted as FP16 subnormals
 * 0x0200 / 0x8200). Pair with k6sw_ue8m0_fold_fp16_scale(e8m0, &fs).
 */
k6sw_status_t k6sw_swar_mxfp4_x8_to_fp16_scaled_bits(uint32_t packed_8,
                                                     uint16_t out_fp16[8]);

/*
 * Branchless 3-op SWAR MXFP4 (8 nibbles LSB-first in uint32_t) ->
 * 8 x FP32 bits scaled by 2^-126 (exact; +/-0.5 emitted as FP32 subnormals
 * 0x00400000 / 0x80400000). Pair with k6sw_ue8m0_fold_fp32_scale(e8m0, &fs).
 */
k6sw_status_t k6sw_swar_mxfp4_x8_to_fp32_scaled_bits(uint32_t packed_8,
                                                     uint32_t out_fp32[8]);

/* Compute exact bias-folded UE8M0 scale for FP16 SWAR (* 2^-14 -> fold +14). */
k6sw_status_t k6sw_ue8m0_fold_fp16_scale(uint8_t e8m0,
                                         k6sw_folded_scale_t *out_scale);

/* Compute exact bias-folded UE8M0 scale for FP32 SWAR (* 2^-126 -> fold +126). */
k6sw_status_t k6sw_ue8m0_fold_fp32_scale(uint8_t e8m0,
                                         k6sw_folded_scale_t *out_scale);

/*
 * Apply exact folded UE8M0 scale to 8 scaled FP16 bits -> 8 final FP32 bits.
 * Uses pure integer exponent arithmetic (FTZ-proof on host CPU).
 * Emits K6SW_FP32_QNAN for all 8 lanes when e8m0 == 0xFF.
 */
k6sw_status_t k6sw_mxfp4_apply_ue8m0_from_fp16_scaled(
    const uint16_t scaled_fp16[8],
    uint8_t e8m0,
    uint32_t out_fp32[8]);

/*
 * End-to-end 8-element SWAR MXFP4 unpack + UE8M0 scale fold -> 8 FP32 bits.
 * Emits K6SW_FP32_QNAN for all 8 lanes when e8m0 == 0xFF.
 */
k6sw_status_t k6sw_swar_mxfp4_x8_to_fp32_bits_ue8m0(uint32_t packed_8,
                                                    uint8_t e8m0,
                                                    uint32_t out_fp32[8]);

/*
 * Full OCP MXFP4 32-element block unpacker:
 *   block[0]     = UE8M0 scale byte (0x00 = 2^-127, 0xFF = NaN)
 *   block[1..16] = 16 packed bytes (32 E2M1 nibbles, low nibble first)
 * When reject_nan_scale != 0 and block[0] == 0xFF, returns K6SW_ERR_NAN_SCALE
 * and leaves out_fp32 completely untouched.
 */
k6sw_status_t k6sw_mxfp4_decode_block32_fp32_bits(
    const uint8_t block[K6SW_MXFP4_BLOCK_BYTES],
    uint32_t reject_nan_scale,
    uint32_t out_fp32[K6SW_MXFP4_BLOCK_ELEMS]);

/* =========================================================================
 * 2. Branchless SWAR FP8 Unpackers (Fail-Closed Dialect Enforcement)
 * ========================================================================= */

/* Validate dialect tag pair strictly; rejects NONE, AMBIGUOUS, unknown, mismatch. */
k6sw_status_t k6sw_validate_fp8_dialect(k6sw_fp8_dialect_t src_dialect,
                                        k6sw_fp8_dialect_t expected_dialect);

/*
 * Return exact FP32 power-of-two bias-fold scale factors for scaled SWAR FP8:
 *   E4M3FN:   FP16 fold = 2^+8  (256.0f, 0x43800000), FP32 fold = 2^+120 (0x7B800000)
 *   E4M3FNUZ: FP16 fold = 2^+7  (128.0f, 0x43000000), FP32 fold = 2^+119 (0x7B000000)
 * Leaves outputs untouched on invalid/missing/ambiguous dialect.
 */
k6sw_status_t k6sw_fp8_dialect_scale_bits(k6sw_fp8_dialect_t dialect,
                                          uint32_t *out_fp16_fold_f32_bits,
                                          uint32_t *out_fp32_fold_f32_bits);

/*
 * 2-code/dword SWAR FP8 unpack (bytes [7:0] and [15:8] of packed_2):
 * Returns packed FP16x2 scaled bits (* 2^-8 FN, * 2^-7 FNUZ) in *out_fp16x2.
 * Leaves *out_fp16x2 untouched on dialect error or NULL pointer.
 */
k6sw_status_t k6sw_swar_fp8_x2_to_fp16x2_scaled_bits(
    uint32_t packed_2,
    k6sw_fp8_dialect_t src_dialect,
    k6sw_fp8_dialect_t expected_dialect,
    uint32_t *out_fp16x2);

/* 4-code/dword SWAR FP8 -> 4 x FP16 scaled bits (* 2^-8 FN, * 2^-7 FNUZ). */
k6sw_status_t k6sw_swar_fp8_x4_to_fp16_scaled_bits(
    uint32_t packed_4,
    k6sw_fp8_dialect_t src_dialect,
    k6sw_fp8_dialect_t expected_dialect,
    uint16_t out_fp16[4]);

/* 4-code/dword branchless SWAR FP8 -> 4 x exact unscaled FP16 bits. */
k6sw_status_t k6sw_swar_fp8_x4_to_fp16_bits(
    uint32_t packed_4,
    k6sw_fp8_dialect_t src_dialect,
    k6sw_fp8_dialect_t expected_dialect,
    uint16_t out_fp16[4]);

/* 4-code/dword SWAR FP8 -> 4 x FP32 scaled bits (* 2^-120 FN, * 2^-119 FNUZ). */
k6sw_status_t k6sw_swar_fp8_x4_to_fp32_scaled_bits(
    uint32_t packed_4,
    k6sw_fp8_dialect_t src_dialect,
    k6sw_fp8_dialect_t expected_dialect,
    uint32_t out_fp32[4]);

/* 2-code/dword branchless SWAR FP8 -> 2 x exact unscaled FP32 bits. */
k6sw_status_t k6sw_swar_fp8_x2_to_fp32_bits(
    uint32_t packed_2,
    k6sw_fp8_dialect_t src_dialect,
    k6sw_fp8_dialect_t expected_dialect,
    uint32_t out_fp32[2]);

/* 4-code/dword branchless SWAR FP8 -> 4 x exact unscaled FP32 bits. */
k6sw_status_t k6sw_swar_fp8_x4_to_fp32_bits(
    uint32_t packed_4,
    k6sw_fp8_dialect_t src_dialect,
    k6sw_fp8_dialect_t expected_dialect,
    uint32_t out_fp32[4]);

/* =========================================================================
 * 3. Runtime xe_core_count 2-K-Slice/SG Wave-Folding Dispatch Planner
 * ========================================================================= */

/*
 * Standalone Xe2 launch guard (guards zeKernelCreate 0x78000013 crash):
 *   - grf_count must be 128 or 256
 *   - simd_size must be 16 or 32
 *   - wg_size must be > 0
 *   - grf_count == 256 && wg_size > 512 => K6SW_ERR_XE2_GRF256_WG512
 *     (conservatively enforced for both SIMD16 and SIMD32)
 *   - grf_count == 128 && wg_size > 1024 => K6SW_ERR_XE2_GRF128_WG1024
 */
k6sw_status_t k6sw_check_xe2_launch(uint32_t grf_count,
                                    uint32_t simd_size,
                                    uint32_t wg_size);

/*
 * Compute a wave-folded dispatch plan parameterized solely by runtime
 * cfg->xe_core_count (1..1024). Enforces <= 2 K-slices/SG cap, overflow checks,
 * and Xe2 grf/simd/wg_size guards. Leaves *out_plan untouched on any error.
 */
k6sw_status_t k6sw_wave_plan_dispatch(const k6sw_wave_config_t *cfg,
                                      k6sw_wave_plan_t *out_plan);

/*
 * Map a unique tile_id in [0, plan->total_k_tiles) to its exact
 * (wave, xe_core, wg_in_xc, sg_in_wg, global_sg, slice_slot, [k_start, k_end)).
 * Leaves *out_slice untouched on any error.
 */
k6sw_status_t k6sw_wave_map_tile(const k6sw_wave_plan_t *plan,
                                 uint64_t tile_id,
                                 k6sw_k_slice_t *out_slice);

/*
 * Inverse lookup: given (wave, global_sg, slice_slot) inside the plan bounds,
 * sets *out_valid = 1 and fills *out_slice if active, or *out_valid = 0 if the
 * slot is an idle tail slot in the last wave. Rejects OOB arguments or invalid
 * plan fail-closed leaving outputs untouched.
 */
k6sw_status_t k6sw_wave_lookup_slot(const k6sw_wave_plan_t *plan,
                                    uint32_t wave,
                                    uint32_t global_sg,
                                    uint32_t slice_slot,
                                    uint32_t *out_valid,
                                    k6sw_k_slice_t *out_slice);

#ifdef __cplusplus
}
#endif

#endif /* K6SW_SWAR_WAVE_H_ */
