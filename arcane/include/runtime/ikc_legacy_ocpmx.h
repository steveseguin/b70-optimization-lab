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
 * ikc_legacy_ocpmx.h — IKC v2 Reference Kit for Ticket I4 (Pure C99, Freestanding)
 * -----------------------------------------------------------------------------
 * Scope:
 *   - IKC-Q-GGUF-Legacy: Q4_K, Q5_0, Q5_1, Q6_K, Q8_0, Q8_1
 *     - Exact GGML canonical block layouts & FP64 reference decoders
 *     - Exact scale_min_k4 6-bit packer/unpacker
 *     - Q4_K -> MLX group_size=32 affine {scale, bias} transform (MLX#5131)
 *     - Planar SoA `soatile16` packers/unpackers & FP64 decoder (tail zero-padded)
 *   - IKC-IQ4-NL:
 *     - Canonical 16-entry `kvalues_iq4nl` table + 18 B / 32-elem decoder
 *     - Planar SoA `soatile16` packer/unpacker & FP64 decoder
 *   - IKC-OCP-MX & NVFP4:
 *     - Explicit FP8 dialects: E4M3FN vs E4M3FNUZ (CDNA3) vs E5M2
 *     - E2M1 FP4 & UE8M0 power-of-two exponent codecs (zero libm)
 *     - MXFP4 (E2M1 + UE8M0, gs=32), MXFP8 (E4M3FN/E5M2 + UE8M0, gs=32),
 *       NVFP4 (E2M1 + E4M3FN, gs=16 + FP32 global tensor scale)
 *     - 128x4 swizzled scale interleave packer/unpacker/verifier (2D & batched 3D)
 *       covering FlashInfer#4087 (row shuffle), FlashInfer#3604 (batched M%128!=0),
 *       and vllm-torchtpu#3895 (MoE K=2880 -> 2944 zero-padding)
 *   - IKCVEC2 binary pack header/case validator (strict little-endian, CRC32C)
 *
 * Invariants:
 *   - Pure freestanding ISO C99 (valid C++17 header), ONLY <stddef.h>/<stdint.h>.
 *   - ZERO heap allocation (no malloc/calloc/realloc/free).
 *   - ZERO libm dependency (0 undefined symbols under -ffreestanding -O2).
 *   - Explicit little-endian serialization; strict fail-closed validation.
 *   - Never mutates caller output buffers on error.
 *
 * Honesty & [MODEL_ASSUMPTION] notes:
 *   - All tolerance envelopes below are tagged `[MODEL_ASSUMPTION]` until
 *     replaced by signed native silicon receipts.
 *   - Canonical `xetile16_v0` lives in `spec/ikc/reference/ikc_xetile16.h`
 *     (spec: `spec/ikc/layouts/xetile16_v0.md`). The SoA planar tile format in
 *     this header is `soatile16` (an IKC-OCPMX-local SoA layout, NOT canonical
 *     `xetile16_v0`): 16-row separated field planes (32B/64B-aligned planes,
 *     exact byte bijection when N % 16 == 0, strict zero-filled tail rows when
 *     N % 16 != 0).
 *   - The 128x4 scale swizzle follows the documented FlashInfer CuTe-DSL /
 *     cuBLAS block-scaled layout:
 *     `[m_tile][k_tile][outer_m (32)][inner_m (4)][inner_k (4)]`.
 */

#ifndef IKC_LEGACY_OCPMX_H
#define IKC_LEGACY_OCPMX_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* C99-compatible compile-time assertion */
#define IKC_LO_STATIC_ASSERT(cond, tag) \
    typedef char ikc_lo_static_assert_##tag[(cond) ? 1 : -1]

/* =========================================================================
 * Constants
 * ========================================================================= */

#define IKC_LO_API_VERSION_MAJOR    2u
#define IKC_LO_API_VERSION_MINOR    0u

#define IKC_LO_POISON_U32           0x7FC01234u
#define IKC_LO_VEC_MAGIC_BYTES      8u          /* "IKCVEC2\0" */
#define IKC_LO_VEC_VERSION          2u
#define IKC_LO_VEC_ENDIAN_TAG       0x01020304u
#define IKC_LO_VEC_HDR_BYTES        64u
#define IKC_LO_VEC_ENTRY_BYTES      64u

/* Pack IDs (aligned with IKC v2 spec) */
#define IKC_PACK_ID_Q_GGUF_LEGACY   2u
#define IKC_PACK_ID_OCP_MX          3u

/* GGUF Legacy & IQ4_NL block geometry */
#define IKC_Q4K_BLOCK_ELEMS         256u
#define IKC_Q4K_BLOCK_BYTES         144u /* 2B d + 2B dmin + 12B scales + 128B qs */
#define IKC_Q5_0_BLOCK_ELEMS        32u
#define IKC_Q5_0_BLOCK_BYTES        22u  /* 2B d + 4B qh + 16B qs */
#define IKC_Q5_1_BLOCK_ELEMS        32u
#define IKC_Q5_1_BLOCK_BYTES        24u  /* 2B d + 2B m + 4B qh + 16B qs */
#define IKC_Q6K_BLOCK_ELEMS         256u
#define IKC_Q6K_BLOCK_BYTES         210u /* 128B ql + 64B qh + 16B scales + 2B d */
#define IKC_Q8_0_BLOCK_ELEMS        32u
#define IKC_Q8_0_BLOCK_BYTES        34u  /* 2B d + 32B qs */
#define IKC_Q8_1_BLOCK_ELEMS        32u
#define IKC_Q8_1_BLOCK_BYTES        36u  /* 2B d + 2B s + 32B qs */
#define IKC_IQ4NL_BLOCK_ELEMS       32u
#define IKC_IQ4NL_BLOCK_BYTES       18u  /* 2B d + 16B qs */

/* Planar soatile16 SoA tile height */
#define IKC_LO_SOATILE16_ROWS           16u

/* OCP-MX & NVFP4 geometry */
#define IKC_MX_BLOCK_ELEMS          32u
#define IKC_MXFP4_PACKED_BYTES      16u  /* 32 E2M1 nibbles */
#define IKC_MXFP4_BLOCK_BYTES       17u  /* 1B UE8M0 + 16B packed E2M1 */
#define IKC_MXFP8_BLOCK_BYTES       33u  /* 1B UE8M0 + 32B FP8 elems */
#define IKC_NVFP4_GROUP_ELEMS       16u
#define IKC_NVFP4_PACKED_BYTES      8u   /* 16 E2M1 nibbles */
#define IKC_NVFP4_BLOCK_BYTES       9u   /* 1B E4M3FN + 8B packed E2M1 */

/* 128x4 swizzled scale tile geometry */
#define IKC_MX_TILE_M               128u
#define IKC_MX_TILE_K               4u
#define IKC_MX_ATOM_OUTER_M         32u
#define IKC_MX_ATOM_INNER_M         4u
#define IKC_MX_ATOM_INNER_K         4u
#define IKC_MX_TILE_BYTES           512u /* 128 * 4 */

/* UE8M0 scale constants */
#define IKC_UE8M0_BIAS              127
#define IKC_UE8M0_NAN               0xFFu

/* Flags for soatile16 unpack / dequant */
#define IKC_LO_SOATILE_FLAG_STRICT_ZERO_PAD   (1u << 0)

/* Flags for OCP-MX / NVFP4 128x4 scale interleave & verification */
#define IKC_MX_FLAG_REQUIRE_ALIGNED_ROWS  (1u << 0) /* Reject rows % 128 != 0 */
#define IKC_MX_FLAG_REQUIRE_ALIGNED_K4    (1u << 1) /* Reject k_blocks % 4 != 0 */
#define IKC_MX_FLAG_ALLOW_NAN_SCALE       (1u << 2) /* Permit UE8M0=0xFF / E4M3FN NaN */
#define IKC_MX_FLAG_STRICT_ZERO_PAD       (1u << 3) /* Reject padding byte != expected */
#define IKC_MX_FLAG_ALLOW_NONFINITE_OUT   (1u << 4) /* Dequant: emit NaN/Inf instead of error */
#define IKC_MX_FLAG_USE_UE8M0_DOMAIN      (1u << 5) /* Scale bytes are UE8M0 (0xFF=NaN) */
#define IKC_MX_FLAG_USE_E4M3FN_DOMAIN     (1u << 6) /* Scale bytes are E4M3FN (0x7F/0xFF=NaN) */

/* =========================================================================
 * Status Codes (IKC v2 aligned; 0 == OK, negative == fail-closed error)
 * ========================================================================= */

typedef enum ikc_lo_status {
    IKC_LO_OK                   = 0,
    IKC_LO_ERR_INVALID_ARG      = -1,
    IKC_LO_ERR_UNSUPPORTED      = -2,
    IKC_LO_ERR_BAD_ALIGN        = -3,
    IKC_LO_ERR_BAD_DTYPE        = -4,
    IKC_LO_ERR_BUFFER_TOO_SMALL = -5,
    IKC_LO_ERR_NAN_POISON       = -6,
    IKC_LO_ERR_OOB_WRITE        = -7,
    IKC_LO_ERR_CRC_MISMATCH     = -8,
    IKC_LO_ERR_TOLERANCE        = -9,
    IKC_LO_ERR_OVERFLOW         = -10,
    IKC_LO_ERR_ALIASING         = -11,
    IKC_LO_ERR_BAD_PAD          = -12,
    IKC_LO_ERR_LAYOUT_MISMATCH  = -13,
    IKC_LO_ERR_BAD_HEADER       = -14,
    IKC_LO_ERR_BAD_MAGIC        = -15,
    IKC_LO_ERR_BAD_VERSION      = -16,
    IKC_LO_ERR_TRUNCATED        = -17
} ikc_lo_status_t;

const char *ikc_lo_status_str(ikc_lo_status_t st);

/* =========================================================================
 * Explicit Data Types, Layouts & Ops (No Ambiguous FP8/FP4 Aliases)
 * ========================================================================= */

typedef enum ikc_lo_dtype {
    IKC_LO_DTYPE_F32          = 0,
    IKC_LO_DTYPE_F16          = 1,
    IKC_LO_DTYPE_BF16         = 2,
    IKC_LO_DTYPE_F64          = 3,
    IKC_LO_DTYPE_I8           = 4,
    IKC_LO_DTYPE_I32          = 5,
    IKC_LO_DTYPE_FP8_E4M3FN   = 10, /* OCP E4M3FN: bias=7, max=448.0, NaN=0x7F/0xFF, -0=0x80 */
    IKC_LO_DTYPE_FP8_E4M3FNUZ = 11, /* CDNA3 FNUZ: bias=8, max=240.0, NaN=0x80, no -0 */
    IKC_LO_DTYPE_FP8_E5M2     = 12, /* IEEE-like E5M2: bias=15, max=57344.0, Inf/NaN at exp=31 */
    IKC_LO_DTYPE_Q4_K         = 20, /* 144 B / 256 weights */
    IKC_LO_DTYPE_Q5_0         = 21, /*  22 B /  32 weights */
    IKC_LO_DTYPE_Q5_1         = 22, /*  24 B /  32 weights */
    IKC_LO_DTYPE_Q6_K         = 23, /* 210 B / 256 weights */
    IKC_LO_DTYPE_Q8_0         = 24, /*  34 B /  32 weights */
    IKC_LO_DTYPE_Q8_1         = 25, /*  36 B /  32 weights */
    IKC_LO_DTYPE_IQ4_XS       = 26, /* 136 B / 256 weights (reserved enum; see ikc_iq_lut_ref) */
    IKC_LO_DTYPE_IQ4_NL       = 27, /*  18 B /  32 weights */
    IKC_LO_DTYPE_OCP_MXFP4    = 30, /* E2M1 (gs=32) + UE8M0 scale */
    IKC_LO_DTYPE_OCP_MXFP8    = 31, /* FP8_E4M3FN/E5M2 (gs=32) + UE8M0 scale */
    IKC_LO_DTYPE_NVFP4        = 32, /* E2M1 (gs=16) + E4M3FN scale + global FP32 scale */
    IKC_LO_DTYPE_UE8M0        = 34  /* Unsigned power-of-two scale (0xFF=NaN) */
} ikc_lo_dtype_t;

typedef enum ikc_layout {
    IKC_LO_LAYOUT_ROW_MAJOR           = 0,
    IKC_LO_LAYOUT_COL_MAJOR           = 1,
    IKC_LO_LAYOUT_GGML_RAW            = 2,
    IKC_LO_LAYOUT_SOATILE16_PLANAR     = 3, /* Local 16-row SoA planar tile (not canonical xetile16_v0) */
    IKC_LO_LAYOUT_MX_INTERLEAVE_128X4 = 4  /* [m_tile][k_tile][outer_m:32][inner_m:4][inner_k:4] */
} ikc_layout_t;

typedef enum ikc_op {
    IKC_OP_DEQUANT                 = 1,
    IKC_OP_SCALE_MIN_K4            = 20,
    IKC_OP_Q4K_TO_MLX_AFFINE       = 21,
    IKC_LO_OP_SOATILE16_REPACK         = 22,
    IKC_OP_MX_INTERLEAVE_128X4     = 30,
    IKC_OP_MX_DEINTERLEAVE_128X4   = 31,
    IKC_OP_MX_ROW_SHUFFLE_128X4    = 32,
    IKC_OP_MX_PAD_MOE_K            = 33,
    IKC_OP_MX_BATCHED_128X4        = 34
} ikc_op_t;

/* Canonical GGML IQ4_NL non-linear lookup table (16 entries). */
extern const int8_t ikc_kvalues_iq4nl[16];

const char *ikc_dtype_name(ikc_lo_dtype_t dtype);

/* Query block element count and block byte size for Q4_K/Q5_0/Q5_1/Q6_K/Q8_0/Q8_1/IQ4_NL. */
ikc_lo_status_t ikc_gguf_dtype_info(ikc_lo_dtype_t dtype,
                                 uint32_t *out_block_elems,
                                 uint32_t *out_block_bytes);

/*
 * Explicit enum bridge helpers (fail-closed, leave *out_* untouched on error):
 *  - ikc_lo_dtype_to_xetile16_type: maps to canonical xetile16_v0 type IDs
 *    (spec/ikc/layouts/xetile16_v0.md line 47, spec/ikc/reference/ikc_xetile16.h):
 *    Q4_K=12, Q6_K=14, IQ4_XS=23, OCP_MXFP4(MXFP4)=39, OCP_MXFP8(MXFP8)=44.
 *  - ikc_lo_dtype_to_ggml_type: maps to GGML type IDs
 *    (arcane/include/loaders/ggml_types.hpp):
 *    Q4_K=12, Q5_0=6, Q5_1=7, Q6_K=14, Q8_0=8, Q8_1=9, IQ4_NL=20,
 *    OCP_MXFP4(MXFP4)=39, OCP_MXFP8(MXFP8)=43.
 *
 * IMPORTANT: MXFP8 is type ID 44u in canonical xetile16_v0 but 43u in GGML.
 * The two namespaces differ and must never be interchanged.
 */
ikc_lo_status_t ikc_lo_dtype_to_xetile16_type(ikc_lo_dtype_t dt,
                                             uint32_t *out_type_id);
ikc_lo_status_t ikc_lo_dtype_to_ggml_type(ikc_lo_dtype_t dt,
                                         uint32_t *out_ggml_id);

/* =========================================================================
 * [MODEL_ASSUMPTION] Tolerance Envelopes
 * ========================================================================= */

typedef enum ikc_tol_profile {
    IKC_TOL_EXACT_INT_NO_FMA = 0, /* Host C99 dequant / repack / scale unpack */
    IKC_TOL_MLX_AFFINE_F16   = 1, /* Q4_K -> MLX FP16 {scale, bias} transform */
    IKC_TOL_OCP_MX_CPU_REF   = 2, /* OCP-MX / NVFP4 CPU FP64-vs-FP32 reference */
    IKC_TOL_PROFILE_COUNT    = 3
} ikc_tol_profile_t;

typedef struct ikc_tol_envelope {
    ikc_tol_profile_t profile;
    const char       *name;
    uint64_t          max_ulp;
    double            max_abs_err;
    double            max_rel_rms;
    double            min_sqnr_db;
    uint8_t           is_model_assumption; /* Always 1 until silicon receipts land */
} ikc_tol_envelope_t;

ikc_lo_status_t ikc_get_tol_envelope(ikc_tol_profile_t profile,
                                  ikc_tol_envelope_t *out_env);

/* =========================================================================
 * Pure-Integer Checksums & Scalar Float Codecs (Zero libm)
 * ========================================================================= */

uint32_t ikc_crc32c(uint32_t seed, const void *data, size_t bytes);

/* Explicit little-endian readers/writers */
uint16_t ikc_rd_u16_le(const uint8_t *p);
uint32_t ikc_rd_u32_le(const uint8_t *p);
uint64_t ikc_rd_u64_le(const uint8_t *p);
void     ikc_wr_u16_le(uint8_t *p, uint16_t v);
void     ikc_wr_u32_le(uint8_t *p, uint32_t v);
void     ikc_wr_u64_le(uint8_t *p, uint64_t v);

float    ikc_u32_to_f32_bits(uint32_t u);
uint32_t ikc_f32_to_u32_bits(float f);
double   ikc_u64_to_f64_bits(uint64_t u);
uint64_t ikc_f64_to_u64_bits(double d);

int      ikc_lo_f32_is_finite(float f);
int      ikc_lo_f64_is_finite(double d);

/* IEEE-754 binary16 */
int      ikc_fp16_is_finite(uint16_t h);
float    ikc_lo_fp16_to_f32(uint16_t h);
double   ikc_fp16_to_f64(uint16_t h);
uint16_t ikc_lo_f32_to_fp16_rne(float f);
uint16_t ikc_f64_to_fp16_rne(double d);

/* Explicit FP8 dialects (rejects unsupported dtypes fail-closed) */
ikc_lo_status_t ikc_fp8_decode_f64(uint8_t v, ikc_lo_dtype_t fp8_dtype,
                                uint32_t allow_nonfinite, double *out_val);
int          ikc_fp8_is_finite(uint8_t v, ikc_lo_dtype_t fp8_dtype);

/* FP4 E2M1 (nibble 0..15) */
double ikc_e2m1_to_f64(uint8_t nibble);
float  ikc_e2m1_to_f32(uint8_t nibble);

/* UE8M0 unsigned power-of-two scale (0x00=2^-127, 0xFE=2^+127, 0xFF=NaN) */
int    ikc_ue8m0_is_nan(uint8_t exp_u8);
double ikc_ue8m0_to_f64(uint8_t exp_u8);
float  ikc_ue8m0_to_f32(uint8_t exp_u8);

/* IQ4_NL lookup helper */
ikc_lo_status_t ikc_iq4nl_lookup(uint8_t nibble, int8_t *out_val);

/* =========================================================================
 * Q4_K scale_min_k4 & MLX Affine (group_size=32, MLX#5131)
 * ========================================================================= */

ikc_lo_status_t ikc_unpack_scale_min_k4(const uint8_t scales12[12],
                                     uint8_t sc_out[8],
                                     uint8_t mn_out[8]);

ikc_lo_status_t ikc_pack_scale_min_k4(const uint8_t sc[8],
                                   const uint8_t mn[8],
                                   uint8_t scales12_out[12]);

typedef struct ikc_q4k_mlx_affine {
    double   scale_f64[8];  /* d * sc[j] */
    double   bias_f64[8];   /* -(dmin * mn[j]) */
    uint16_t scale_f16[8];  /* RNE binary16 scale for MLX storage (5.0 bpw) */
    uint16_t bias_f16[8];   /* RNE binary16 bias  for MLX storage (5.0 bpw) */
    uint8_t  q[256];        /* Unpacked 4-bit unsigned codes in [0..15] */
} ikc_q4k_mlx_affine_t;

ikc_lo_status_t ikc_q4k_to_mlx_affine(const uint8_t block[IKC_Q4K_BLOCK_BYTES],
                                   ikc_q4k_mlx_affine_t *out);

ikc_lo_status_t ikc_mlx_affine_dequant_f64(const ikc_q4k_mlx_affine_t *aff,
                                        double dst256[IKC_Q4K_BLOCK_ELEMS]);

/* =========================================================================
 * GGML Legacy & IQ4_NL Single-Block / Matrix FP64 Reference Decoders
 * ========================================================================= */

ikc_lo_status_t ikc_dequant_q4k_block_f64(const uint8_t block[IKC_Q4K_BLOCK_BYTES],
                                       double dst256[IKC_Q4K_BLOCK_ELEMS]);
ikc_lo_status_t ikc_dequant_q5_0_block_f64(const uint8_t block[IKC_Q5_0_BLOCK_BYTES],
                                        double dst32[IKC_Q5_0_BLOCK_ELEMS]);
ikc_lo_status_t ikc_dequant_q5_1_block_f64(const uint8_t block[IKC_Q5_1_BLOCK_BYTES],
                                        double dst32[IKC_Q5_1_BLOCK_ELEMS]);
ikc_lo_status_t ikc_dequant_q6k_block_f64(const uint8_t block[IKC_Q6K_BLOCK_BYTES],
                                       double dst256[IKC_Q6K_BLOCK_ELEMS]);
ikc_lo_status_t ikc_dequant_q8_0_block_f64(const uint8_t block[IKC_Q8_0_BLOCK_BYTES],
                                        double dst32[IKC_Q8_0_BLOCK_ELEMS]);
ikc_lo_status_t ikc_dequant_q8_1_block_f64(const uint8_t block[IKC_Q8_1_BLOCK_BYTES],
                                        double dst32[IKC_Q8_1_BLOCK_ELEMS]);
ikc_lo_status_t ikc_dequant_iq4nl_block_f64(const uint8_t block[IKC_IQ4NL_BLOCK_BYTES],
                                         double dst32[IKC_IQ4NL_BLOCK_ELEMS]);

/* Compute expected Q8_1 partial sum s = d * sum(qs[0..31]) and abs error vs stored f16 s. */
ikc_lo_status_t ikc_q8_1_check_sum_f64(const uint8_t block[IKC_Q8_1_BLOCK_BYTES],
                                    double *out_expected_s,
                                    double *out_stored_s,
                                    double *out_abs_err);

ikc_lo_status_t ikc_ggml_raw_bytes(ikc_lo_dtype_t dtype,
                                uint32_t rows, uint32_t k,
                                size_t *out_bytes);

ikc_lo_status_t ikc_dequant_ggml_matrix_f64(ikc_lo_dtype_t dtype,
                                         uint32_t rows, uint32_t k,
                                         const uint8_t *src_ggml, size_t src_bytes,
                                         double *dst_f64, size_t dst_elems);

/* =========================================================================
 * Planar SoA `soatile16` Packers, Unpackers & FP64 Decoder
 * =========================================================================
 * Self-contained SoA tile layout per (tile_row, k_block) (NOT canonical xetile16_v0),
 * tile_row in [0..ceil(rows/16)), k_block in [0..K/block_elems).
 * Each tile stores 16 rows with separated field planes (every plane is
 * 32B-aligned; large code planes are 64B-aligned; total bytes per full tile
 * == 16 * block_bytes, zero expansion when rows % 16 == 0):
 *   Q4_K   (2304 B): [qs 2048 | scales 192 | d 32 | dmin 32]
 *   Q5_0   ( 352 B): [qs  256 | qh      64 | d 32]
 *   Q5_1   ( 384 B): [qs  256 | qh      64 | d 32 | m    32]
 *   Q6_K   (3360 B): [ql 2048 | qh    1024 | scales 256 | d 32]
 *   Q8_0   ( 544 B): [qs  512 | d       32]
 *   Q8_1   ( 576 B): [qs  512 | d       32 | s 32]
 *   IQ4_NL ( 288 B): [qs  256 | d       32]
 * When rows % 16 != 0, tail rows [rows .. ceil(rows/16)*16) are strictly 0x00.
 */

ikc_lo_status_t ikc_lo_soatile16_bytes(ikc_lo_dtype_t dtype,
                                uint32_t rows, uint32_t k,
                                size_t *out_bytes);

ikc_lo_status_t ikc_lo_soatile16_pack(ikc_lo_dtype_t dtype,
                               uint32_t rows, uint32_t k,
                               const uint8_t *src_ggml, size_t src_bytes,
                               uint8_t *dst_planar, size_t dst_bytes);

ikc_lo_status_t ikc_lo_soatile16_unpack(ikc_lo_dtype_t dtype,
                                 uint32_t rows, uint32_t k,
                                 const uint8_t *src_planar, size_t src_bytes,
                                 uint8_t *dst_ggml, size_t dst_bytes,
                                 uint32_t flags);

ikc_lo_status_t ikc_lo_soatile16_dequant_f64(ikc_lo_dtype_t dtype,
                                      uint32_t rows, uint32_t k,
                                      const uint8_t *src_planar, size_t src_bytes,
                                      double *dst_f64, size_t dst_elems,
                                      uint32_t flags);

/* =========================================================================
 * OCP-MX & NVFP4 128x4 Swizzled Scale Interleave & FP64 Decoders
 * =========================================================================
 * Tile layout (FlashInfer / CUTLASS CuTe-DSL 128x4):
 *   m_tiles = ceil(rows / 128), k_tiles = ceil(k_blocks / 4)
 *   idx(row, kb) = m_tile * k_tiles * 512 + k_tile * 512
 *                + outer_m * 16 + inner_m * 4 + inner_k
 *   where:
 *     m_tile  = row / 128
 *     k_tile  = kb / 4
 *     outer_m = row % 32
 *     inner_m = (row % 128) / 32
 *     inner_k = kb % 4
 */

ikc_lo_status_t ikc_mx_padded_rows(uint32_t rows, uint32_t *out_padded);
ikc_lo_status_t ikc_mx_padded_kblocks(uint32_t k_blocks, uint32_t *out_padded);
ikc_lo_status_t ikc_mx_swizzled_scale_bytes_2d(uint32_t rows, uint32_t k_blocks,
                                            size_t *out_bytes);
ikc_lo_status_t ikc_mx_swizzled_scale_bytes_3d(uint32_t batch, uint32_t rows,
                                            uint32_t k_blocks, size_t *out_bytes);
ikc_lo_status_t ikc_mx_swizzle_offset_128x4(uint32_t row, uint32_t k_blk,
                                         uint32_t k_tiles, size_t *out_offset);

ikc_lo_status_t ikc_ocp_mx_interleave_scales_128x4(uint32_t rows, uint32_t k_blocks,
                                                const uint8_t *src_rowmajor,
                                                size_t src_bytes,
                                                uint8_t *dst_swizzled,
                                                size_t dst_bytes,
                                                uint8_t pad_byte,
                                                uint32_t flags);

ikc_lo_status_t ikc_ocp_mx_deinterleave_scales_128x4(uint32_t rows, uint32_t k_blocks,
                                                  const uint8_t *src_swizzled,
                                                  size_t src_bytes,
                                                  uint8_t *dst_rowmajor,
                                                  size_t dst_bytes,
                                                  uint8_t expected_pad_byte,
                                                  uint32_t flags);

ikc_lo_status_t ikc_ocp_mx_interleave_scales_batched_128x4(uint32_t batch,
                                                        uint32_t rows,
                                                        uint32_t k_blocks,
                                                        const uint8_t *src_rowmajor,
                                                        size_t src_bytes,
                                                        uint8_t *dst_swizzled,
                                                        size_t dst_bytes,
                                                        uint8_t pad_byte,
                                                        uint32_t flags);

ikc_lo_status_t ikc_ocp_mx_deinterleave_scales_batched_128x4(uint32_t batch,
                                                          uint32_t rows,
                                                          uint32_t k_blocks,
                                                          const uint8_t *src_swizzled,
                                                          size_t src_bytes,
                                                          uint8_t *dst_rowmajor,
                                                          size_t dst_bytes,
                                                          uint8_t expected_pad_byte,
                                                          uint32_t flags);

/* FlashInfer#4087: validate permutation bijection, shuffle rows, and re-interleave. */
ikc_lo_status_t ikc_ocp_mx_shuffle_rows_scales_128x4(uint32_t rows, uint32_t k_blocks,
                                                  const uint8_t *src_rowmajor,
                                                  size_t src_bytes,
                                                  const uint32_t *row_perm,
                                                  uint8_t *dst_swizzled,
                                                  size_t dst_bytes,
                                                  uint8_t pad_byte,
                                                  uint32_t flags);

/* Negative-control verifier: distinguishes LAYOUT_MISMATCH, BAD_PAD, NAN_POISON, BAD_ALIGN. */
ikc_lo_status_t ikc_ocp_mx_verify_interleave_128x4(uint32_t rows, uint32_t k_blocks,
                                                const uint8_t *src_rowmajor,
                                                size_t src_bytes,
                                                const uint8_t *cand_swizzled,
                                                size_t cand_bytes,
                                                uint8_t expected_pad_byte,
                                                uint32_t flags,
                                                size_t *out_first_bad_offset);

/* vllm-torchtpu#3895: pad packed MXFP4/MXFP8 rows along K to multiple of pad_align_k
 * (e.g. K=2880 -> 2944). Zero-pads weights and writes scale_pad_byte (0x00) to new scale cols. */
ikc_lo_status_t ikc_ocp_mx_pad_moe_k(ikc_lo_dtype_t mx_dtype,
                                  uint32_t rows, uint32_t k_in, uint32_t k_pad,
                                  const uint8_t *src_weights, size_t src_w_bytes,
                                  const uint8_t *src_scales, size_t src_s_bytes,
                                  uint8_t *dst_weights, size_t dst_w_bytes,
                                  uint8_t *dst_scales, size_t dst_s_bytes,
                                  uint8_t scale_pad_byte, uint32_t flags);

/* FP64 Reference Decoders for OCP-MX & NVFP4 (split weights + scales) */
ikc_lo_status_t ikc_mxfp4_dequant_raw_block_f64(const uint8_t block[IKC_MXFP4_BLOCK_BYTES],
                                             uint32_t flags,
                                             double dst32[IKC_MX_BLOCK_ELEMS]);

ikc_lo_status_t ikc_mxfp4_dequant_f64(uint32_t rows, uint32_t k,
                                   const uint8_t *packed_e2m1, size_t packed_bytes,
                                   const uint8_t *scales_ue8m0, size_t scales_bytes,
                                   ikc_layout_t scale_layout,
                                   ikc_lo_dtype_t scale_dtype,
                                   uint32_t flags,
                                   double *dst_f64, size_t dst_elems);

ikc_lo_status_t ikc_mxfp8_dequant_f64(uint32_t rows, uint32_t k,
                                   ikc_lo_dtype_t elem_dtype,
                                   const uint8_t *elems_fp8, size_t elems_bytes,
                                   const uint8_t *scales_ue8m0, size_t scales_bytes,
                                   ikc_layout_t scale_layout,
                                   ikc_lo_dtype_t scale_dtype,
                                   uint32_t flags,
                                   double *dst_f64, size_t dst_elems);

ikc_lo_status_t ikc_nvfp4_dequant_f64(uint32_t rows, uint32_t k,
                                   const uint8_t *packed_e2m1, size_t packed_bytes,
                                   const uint8_t *scales_e4m3fn, size_t scales_bytes,
                                   ikc_layout_t scale_layout,
                                   ikc_lo_dtype_t scale_dtype,
                                   float tensor_scale_f32,
                                   uint32_t flags,
                                   double *dst_f64, size_t dst_elems);

/* =========================================================================
 * IKCVEC2 Binary Pack Header & TOC Parser (Strict Little-Endian, CRC32C)
 * ========================================================================= */

typedef struct ikc_vec_pack_hdr {
    uint8_t  magic[8];       /* "IKCVEC2\0" */
    uint32_t version;        /* 2 */
    uint32_t endian_tag;     /* 0x01020304u */
    uint32_t pack_id;        /* 2=Q_GGUF_LEGACY, 3=OCP_MX */
    uint32_t num_cases;
    uint32_t flags;          /* bit0: has_sparse_int, bit1: has_neg_control */
    uint32_t header_crc32c;  /* CRC32C over bytes [0..64) with field [28..32) zeroed */
    uint64_t payload_bytes;  /* Total bytes following 64B header up to toc_offset */
    uint64_t toc_offset;     /* Byte offset to ikc_vec_case_entry_t[num_cases] */
    uint8_t  reserved[16];   /* Must be zero */
} ikc_vec_pack_hdr_t;

IKC_LO_STATIC_ASSERT(sizeof(ikc_vec_pack_hdr_t) == IKC_LO_VEC_HDR_BYTES, vec_hdr_64b);

typedef struct ikc_vec_case_entry {
    uint32_t case_id;
    uint32_t op;
    int32_t  expected_status; /* 0 (IKC_LO_OK) or negative ikc_lo_status_t */
    uint32_t shape_flags;
    uint64_t desc_offset;
    uint64_t input_offset;
    uint64_t input_bytes;
    uint64_t golden_f64_offset;
    uint64_t golden_f64_bytes;
    uint32_t golden_crc32c;
    uint32_t reserved;       /* Must be zero */
} ikc_vec_case_entry_t;

IKC_LO_STATIC_ASSERT(sizeof(ikc_vec_case_entry_t) == IKC_LO_VEC_ENTRY_BYTES, vec_entry_64b);

ikc_lo_status_t ikc_vec_parse_header(const uint8_t *blob, size_t blob_bytes,
                                  ikc_vec_pack_hdr_t *out_hdr);

ikc_lo_status_t ikc_vec_parse_case(const uint8_t *blob, size_t blob_bytes,
                                const ikc_vec_pack_hdr_t *hdr, uint32_t idx,
                                ikc_vec_case_entry_t *out_entry);

ikc_lo_status_t ikc_vec_validate_pack(const uint8_t *blob, size_t blob_bytes,
                                   uint32_t expected_pack_id,
                                   ikc_vec_pack_hdr_t *out_hdr);

#ifdef __cplusplus
}
#endif

#endif /* IKC_LEGACY_OCPMX_H */
