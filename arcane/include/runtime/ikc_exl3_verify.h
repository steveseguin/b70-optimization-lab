/* SPDX-License-Identifier: MIT-0 */
/*
 * ikc_exl3_verify.h — Clean-room MIT-0 Reference Kit for BACKLOG Ticket I5:
 *   1. WHT128 (128-point Walsh-Hadamard transform: fast butterfly + FP64 ref)
 *   2. EXL3 (mul1) parameterized 2..8 bpw (+ fractional 1.50..8.00 bpw) trellis
 *      16x16 k-tile-major pack/unpack + fused QKV/gate+up slice validator
 *   3. MoE MUL_MAT_ID src[2] safe bounds / alignment / duplicate / dst-collision
 *      validation contract
 *   4. K8V4 / KRQ1 KV page descriptor (explicit LE wire format + CRC32C guard)
 *      and DFlash-2 / DBlaze 4-tap draft ABI descriptor (explicit LE + CRC32C)
 *   5. row=1 vs row=M speculative-verify argmax-flip contract checker
 *
 * Clean-room notice:
 *   Derived solely from public mathematical definitions (Sylvester-Hadamard
 *   transform, QTIP/trellis sliding-state coding concepts, IEEE-754 binary
 *   formats, CRC32C Castagnoli) and internal public-spec interface contracts.
 *   Zero copied GPL or external vendor implementation code.
 *   No unverified ExLlamaV3/xe-serve/b-line internal constants are fabricated:
 *   synthetic demo parameters are explicitly marked [MODEL_ASSUMPTION].
 *
 * Freestanding ISO C99 contract:
 *   - Includes ONLY <limits.h>, <stddef.h>, <stdint.h>.
 *   - Zero heap allocation (no malloc/calloc/realloc/free).
 *   - Zero libm / libc runtime dependency (nm -u clean under
 *     -ffreestanding -fno-stack-protector -O2).
 *   - C++17 clean via extern "C".
 */
#ifndef IKC_EXL3_VERIFY_H
#define IKC_EXL3_VERIFY_H

#include <limits.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Version, Limits, and Common Constants
 * ========================================================================= */

#define IKC5_API_VERSION_MAJOR        1u
#define IKC5_API_VERSION_MINOR        0u

#define IKC5_WHT_N                    128u
#define IKC5_WHT_STAGES               7u
/* Exact IEEE-754 binary64 rounding of 1.0 / sqrt(128.0) */
#define IKC5_INV_SQRT_128_BITS        UINT64_C(0x3fb6a09e667f3bcc)

#define IKC5_EXL3_TILE_SIDE           16u
#define IKC5_EXL3_TILE_ELEMS          256u
#define IKC5_EXL3_MIN_INT_BPW         2u
#define IKC5_EXL3_MAX_INT_BPW         8u
#define IKC5_EXL3_MIN_BPW_X100        150u
#define IKC5_EXL3_MAX_BPW_X100        800u
#define IKC5_EXL3_MAX_FUSED_SLICES    3u

/*
 * [MODEL_ASSUMPTION]: Public-domain golden-ratio odd multiplier used ONLY as a
 * synthetic clean-room test fixture. This is NOT an ExLlamaV3 vendor constant.
 * Production loaders MUST supply verified format constants via mul_const.
 */
#define IKC5_EXL3_SYNTH_MUL1_CONST    0x9E3779B1u
#define IKC5_EXL3_SYNTH_STATE_BITS    16u
#define IKC5_EXL3_SYNTH_MANT_BITS     12u
#define IKC5_EXL3_SYNTH_SCALE_BITS    UINT64_C(0x3f40000000000000) /* 2^-11 = 1/2048 */

/* Serialized descriptor wire sizes (explicit little-endian + CRC32C) */
#define IKC5_KV_PAGE_WIRE_BYTES       96u
#define IKC5_KV_PAGE_VERSION          1u
#define IKC5_DRAFT_4TAP_WIRE_BYTES    80u
#define IKC5_DRAFT_4TAP_VERSION       1u

/* Precision dtype identifiers (explicit, no ambiguous aliases) */
#define IKC5_DTYPE_FP16               1u
#define IKC5_DTYPE_BF16               2u
#define IKC5_DTYPE_FP32               3u

/* Bounds guards preventing absurd overflow/DoS inputs */
#define IKC5_KV_MAX_HEAD_DIM          2048u
#define IKC5_KV_MAX_PAGE_TOKENS       4096u
#define IKC5_KV_MAX_HEADS             512u
#define IKC5_DRAFT_MAX_BLOCK_SIZE     16u
#define IKC5_DRAFT_MAX_BATCH_GATE     64u
#define IKC5_DRAFT_MAX_LAYERS         1024u

/* =========================================================================
 * Status Codes (Fail-Closed)
 * ========================================================================= */

typedef enum ikc5_status {
    IKC5_OK                       = 0,
    IKC5_ERR_NULL                 = -1,
    IKC5_ERR_INVALID_ARG          = -2,
    IKC5_ERR_UNSUPPORTED_CODEBOOK = -3,
    IKC5_ERR_BAD_BPW              = -4,
    IKC5_ERR_BAD_ALIGN            = -5,
    IKC5_ERR_BUFFER_TOO_SMALL     = -6,
    IKC5_ERR_OVERFLOW             = -7,
    IKC5_ERR_OOB_EXPERT           = -8,
    IKC5_ERR_NEG_EXPERT           = -9,
    IKC5_ERR_DUP_TOKEN_EXPERT     = -10,
    IKC5_ERR_BAD_MAGIC            = -11,
    IKC5_ERR_BAD_VERSION          = -12,
    IKC5_ERR_BAD_FORMAT           = -13,
    IKC5_ERR_CRC_MISMATCH         = -14,
    IKC5_ERR_LAYOUT_OVERLAP       = -15,
    IKC5_ERR_NON_FINITE           = -16,
    IKC5_ERR_BAD_FUSED_SLICES     = -17,
    IKC5_ERR_DST_COLLISION        = -18
} ikc5_status_t;

const char *ikc5_status_str(ikc5_status_t st);

/* =========================================================================
 * IEEE-754 Bit Helpers, FP16/BF16 RNE, & CRC32C (Castagnoli)
 * ========================================================================= */

uint32_t ikc5_crc32c(uint32_t seed, const uint8_t *data, size_t len);

uint32_t ikc5_f32_to_bits(float v);
float    ikc5_bits_to_f32(uint32_t bits);
uint64_t ikc5_f64_to_bits(double v);
double   ikc5_bits_to_f64(uint64_t bits);

int      ikc5_f32_is_finite(float v);
int      ikc5_f64_is_finite(double v);
double   ikc5_f64_abs(double v);

uint16_t ikc5_f32_to_fp16_rne_bits(float v);
double   ikc5_fp16_bits_to_f64(uint16_t h);
uint16_t ikc5_f32_to_bf16_rne_bits(float v, uint8_t *out_gt_32768);
double   ikc5_bf16_bits_to_f64(uint16_t b);

/* Exact local IEEE-754 ULP of |x| in IKC5_DTYPE_{FP16,BF16,FP32}.
 * Returns 0.0 for invalid dtype or non-finite input. */
double   ikc5_local_ulp_f64(double x, uint32_t dtype);

/* =========================================================================
 * 1. Clean-Room WHT128 (Sylvester-Hadamard Transform, N = 128)
 * ========================================================================= */

/*
 * Fast 7-stage butterfly WHT128. Aliasing-safe (in == out permitted).
 * normalize == 0: exact unnormalized H_128 * x (involution: H(H(x)) = 128*x).
 * normalize != 0: orthonormal (H_128 / sqrt(128)) * x.
 * Fails closed on NULL or non-finite input without modifying out.
 */
ikc5_status_t ikc5_wht128_butterfly_f64(const double in[IKC5_WHT_N],
                                          double out[IKC5_WHT_N],
                                          int normalize);

/*
 * Direct O(N^2) mathematical reference: H[i,j] = (-1)^popcount(i & j).
 * Aliasing-safe. Independent oracle for butterfly validation.
 */
ikc5_status_t ikc5_wht128_naive_ref_f64(const double in[IKC5_WHT_N],
                                          double out[IKC5_WHT_N],
                                          int normalize);

/*
 * Unpack 128 sign bits (4x uint32_t, LSB-first) into {-1, +1}.
 * [MODEL_ASSUMPTION]: bit=0 -> +1, bit=1 -> -1 polarity convention.
 */
ikc5_status_t ikc5_wht128_unpack_sign_bits(const uint32_t packed_bits[4],
                                             int8_t out_sign_pm1[IKC5_WHT_N]);

/*
 * Apply suh (pre_sign != 0: WHT(s .* x)) or svh (pre_sign == 0: s .* WHT(x)).
 * Every sign_pm1[i] MUST be strictly -1 or +1 (fail-closed otherwise).
 */
ikc5_status_t ikc5_wht128_apply_signed_f64(const double in[IKC5_WHT_N],
                                             const int8_t sign_pm1[IKC5_WHT_N],
                                             int pre_sign,
                                             double out[IKC5_WHT_N],
                                             int normalize);

/* Computes max_i |WHT(WHT(x))[i] - 128 * x[i]| without modifying in. */
ikc5_status_t ikc5_wht128_check_involution_f64(const double in[IKC5_WHT_N],
                                                 double *out_max_abs_err);

/* =========================================================================
 * 2. EXL3 (mul1) Parameterized Trellis / Codebook 16x16 Reference
 * ========================================================================= */

typedef enum ikc5_exl3_codebook {
    IKC5_EXL3_CB_MUL1  = 0u, /* Supported clean-room mul1-style codebook */
    IKC5_EXL3_CB_MCG   = 1u, /* Unsupported -> fail closed */
    IKC5_EXL3_CB_3INST = 2u  /* Unsupported -> fail closed */
} ikc5_exl3_codebook_t;

typedef struct ikc5_exl3_mul1_cfg {
    uint32_t codebook_id;       /* MUST be IKC5_EXL3_CB_MUL1 (0) */
    uint32_t mul_const;         /* Odd 32-bit multiplier (caller-verified) */
    uint32_t state_bits;        /* Trellis window bits [8..16], typical 16 */
    uint32_t out_mant_bits;     /* Signed top-bit extraction [1..16] */
    double   scale;             /* Strictly positive finite output scale */
    uint32_t is_synthetic_demo; /* 1 for [MODEL_ASSUMPTION] demo config */
} ikc5_exl3_mul1_cfg_t;

typedef struct ikc5_exl3_fused_desc {
    uint32_t num_slices;                            /* 1=plain, 2=gate+up, 3=QKV */
    uint32_t total_n;                               /* sum(slice_n[0..num_slices-1]) */
    uint32_t align_n;                               /* e.g. 16 or 128 (WHT128 svh align) */
    uint32_t slice_n[IKC5_EXL3_MAX_FUSED_SLICES];
} ikc5_exl3_fused_desc_t;

typedef struct ikc5_exl3_fused_layout {
    uint32_t svh_offset[IKC5_EXL3_MAX_FUSED_SLICES];
    uint32_t tile_col_offset[IKC5_EXL3_MAX_FUSED_SLICES];
} ikc5_exl3_fused_layout_t;

/* Populates explicit [MODEL_ASSUMPTION] synthetic clean-room demo config. */
void ikc5_exl3_init_synth_mul1_cfg(ikc5_exl3_mul1_cfg_t *out_cfg);

/* Validates codebook_id (fails closed on mcg/3inst/unknown) & params. */
ikc5_status_t ikc5_exl3_validate_cfg(const ikc5_exl3_mul1_cfg_t *cfg);

/*
 * Computes total bits & packed byte size for one 16x16 (256-elem) tile.
 * [MODEL_ASSUMPTION]: For fractional bpw_x100 in [150..800], total_bits =
 * ceil(256 * bpw_x100 / 100) and byte count = ceil(total_bits / 8).
 * For integer bpw 2..8 (and 1.50, 2.50, etc.), sizes are exact multiples.
 */
ikc5_status_t ikc5_exl3_tile_bits_and_bytes(uint32_t bpw_x100,
                                            uint32_t *out_total_bits,
                                            size_t *out_bytes);

/* Integer 2..8 bpw exact LSB-first pack/unpack for 256 symbols. */
ikc5_status_t ikc5_exl3_pack_tile16x16_u8(uint32_t bpw,
                                          const uint8_t syms[IKC5_EXL3_TILE_ELEMS],
                                          uint8_t *out_tile,
                                          size_t out_tile_bytes);

ikc5_status_t ikc5_exl3_unpack_tile16x16_u8(uint32_t bpw,
                                            const uint8_t *tile,
                                            size_t tile_bytes,
                                            uint8_t out_syms[IKC5_EXL3_TILE_ELEMS]);

/*
 * Fractional 1.50..8.00 bpw variable-width step pack/unpack (256 steps).
 * Step i uses bit span [floor(i*total_bits/256), floor((i+1)*total_bits/256)).
 * Matches fixed integer bpw identically when total_bits = 256 * bpw.
 */
ikc5_status_t ikc5_exl3_pack_tile16x16_frac(uint32_t bpw_x100,
                                            const uint16_t syms[IKC5_EXL3_TILE_ELEMS],
                                            uint8_t *out_tile,
                                            size_t out_tile_bytes);

ikc5_status_t ikc5_exl3_unpack_tile16x16_frac(uint32_t bpw_x100,
                                              const uint8_t *tile,
                                              size_t tile_bytes,
                                              uint16_t out_syms[IKC5_EXL3_TILE_ELEMS]);

/* Decodes a single trellis state via multiplicative-hash top-bit signed map. */
ikc5_status_t ikc5_exl3_mul1_decode_sym_f64(const ikc5_exl3_mul1_cfg_t *cfg,
                                            uint32_t trellis_state,
                                            double *out_val);

/*
 * Decodes one 16x16 k-tile-major packed EXL3 (mul1) tile into FP64 weights.
 * Output ordering: out_16x16[row_k * 16 + col_n].
 */
ikc5_status_t ikc5_exl3_mul1_decode_tile16x16_f64(const ikc5_exl3_mul1_cfg_t *cfg,
                                                  uint32_t bpw_x100,
                                                  const uint8_t *tile_bytes,
                                                  size_t tile_bytes_len,
                                                  uint32_t initial_state,
                                                  double out_16x16[IKC5_EXL3_TILE_ELEMS]);

/* Validates fused QKV / gate+up slice partition and computes svh/tile offsets. */
ikc5_status_t ikc5_exl3_validate_fused_slices(const ikc5_exl3_fused_desc_t *desc,
                                              ikc5_exl3_fused_layout_t *out_layout);

/* Reference FP64 GEMM C[M,16] = A[M,16] @ W_k_major[16,16] (W indexed [k*16+n]). */
ikc5_status_t ikc5_exl3_tile16x16_gemm_f64(uint32_t m_rows,
                                           const double *a_mx16,
                                           const double w_16x16[IKC5_EXL3_TILE_ELEMS],
                                           double *c_mx16);

/* =========================================================================
 * 3. MoE MUL_MAT_ID src[2] Safe Bounds / Index Validation Contract
 * ========================================================================= */

typedef struct ikc5_mul_mat_id_desc {
    uint32_t num_tokens;               /* M >= 1 */
    uint32_t top_k;                    /* 1 <= top_k <= num_experts */
    uint32_t num_experts;              /* E >= 1 */
    uint32_t hidden_k;                 /* K >= 1, aligned to align_k */
    uint32_t out_n;                    /* N >= 1, aligned to align_n */
    uint32_t align_k;                  /* > 0 */
    uint32_t align_n;                  /* > 0 */
    uint64_t src2_elem_stride;         /* int32 elements between top_k slots (>= 1) */
    uint64_t src2_row_stride_bytes;    /* bytes between token rows (4-byte aligned) */
    uint64_t weight_row_stride_bytes;  /* bytes per weight row */
    uint64_t weight_expert_stride_bytes; /* bytes between experts in [K,N,E] slab */
    uint32_t weight_align_bytes;       /* power-of-two >= 1 (e.g. 16, 64, 4096) */
    uint64_t min_row_bytes;            /* minimum valid bytes per weight row */
    uint64_t min_expert_bytes;         /* minimum valid bytes per expert slab */
    uint64_t src2_total_bytes;         /* allocated byte size of src[2] */
    uint64_t weights_total_bytes;      /* allocated byte size of [K,N,E] weights */
    uint8_t  reject_duplicates;        /* 1 = fail closed on dup (token, expert) */
    uint8_t  allow_neg1_sentinel;      /* 0 = reject all <0; 1 = allow strictly -1 */
} ikc5_mul_mat_id_desc_t;

typedef struct ikc5_mul_mat_id_report {
    ikc5_status_t status;
    uint32_t      bad_token;
    uint32_t      bad_slot;
    int32_t       bad_expert_id;
    uint32_t      duplicate_count;
    uint32_t      masked_count;
    uint32_t      active_pairs;
    uint32_t      unique_experts_used; /* populated when seen_scratch != NULL */
    uint64_t      required_src2_bytes;
    uint64_t      required_weights_bytes;
} ikc5_mul_mat_id_report_t;

/*
 * Validates MoE MUL_MAT_ID geometry, strides, alignment, slab capacities, and
 * every int32 little-endian expert ID in src[2].
 * Uses caller-owned seen_scratch (size >= ceil(num_experts/8) bytes) for O(1)
 * duplicate + unique-expert tracking; if NULL, falls back to zero-heap O(top_k^2)
 * per-token duplicate detection (unique_experts_used left 0).
 * Reads src2_bytes byte-by-byte in LE order (never performs unaligned loads).
 */
ikc5_status_t ikc5_validate_mul_mat_id_src2(const ikc5_mul_mat_id_desc_t *desc,
                                            const uint8_t *src2_bytes,
                                            uint8_t *seen_scratch,
                                            size_t seen_scratch_bytes,
                                            ikc5_mul_mat_id_report_t *out_report);

/*
 * Validates optional destination output-row map (length = num_tokens * top_k)
 * catching duplicate destination-row overwrite collisions (e.g. src[2] routing
 * aliasing two active (token, slot) pairs into the same output buffer row).
 * Caller passes seen_dst_scratch of >= ceil(dst_rows/8) bytes (zero heap).
 * When allow_neg1_sentinel != 0, -1 marks skipped/masked slots.
 */
ikc5_status_t ikc5_validate_mul_mat_id_dst_map(uint32_t num_tokens,
                                               uint32_t top_k,
                                               uint32_t dst_rows,
                                               const int32_t *dst_row_map,
                                               uint8_t allow_neg1_sentinel,
                                               uint8_t *seen_dst_scratch,
                                               size_t seen_dst_scratch_bytes,
                                               uint32_t *out_bad_pair_idx);

/* =========================================================================
 * 4. K8V4 / KRQ1 KV Page Descriptor & DFlash-2 / DBlaze 4-Tap Draft ABI
 * ========================================================================= */

typedef enum ikc5_kv_format {
    IKC5_KV_FMT_FP16     = 1u, /* Lossless baseline: K=16b, V=16b */
    IKC5_KV_FMT_K8V4     = 2u, /* Opt-in Balanced: K=8b, V=4b */
    IKC5_KV_FMT_KRQ1     = 3u, /* Generic KRQ1 descriptor [MODEL_ASSUMPTION] */
    IKC5_KV_FMT_INT4_ROT = 4u  /* Opt-in Speed: rotated K=4b, V=4b */
} ikc5_kv_format_t;

#define IKC5_KV_FLAG_K_SCALES        (1u << 0)
#define IKC5_KV_FLAG_K_ZEROS         (1u << 1)
#define IKC5_KV_FLAG_V_SCALES        (1u << 2)
#define IKC5_KV_FLAG_V_ZEROS         (1u << 3)
#define IKC5_KV_FLAG_HADAMARD_ROT    (1u << 4)
#define IKC5_KV_FLAG_PRE_ROPE_MEAN   (1u << 5) /* PRO-KV */
#define IKC5_KV_FLAG_KEEP_L0_FP16    (1u << 6) /* KeepL0 */
#define IKC5_KV_FLAG_COW_PREFIX      (1u << 7) /* Copy-on-write shared prefix */
#define IKC5_KV_FLAG_KNOWN_MASK      0x000000FFu

typedef struct ikc5_kv_page_desc {
    uint32_t version;           /* MUST be IKC5_KV_PAGE_VERSION (1) */
    uint32_t format;            /* ikc5_kv_format_t */
    uint32_t flags;             /* IKC5_KV_FLAG_* bitmask */
    uint32_t layer_id;
    uint32_t page_id;
    uint32_t num_kv_heads;      /* [1..IKC5_KV_MAX_HEADS] */
    uint32_t head_dim;          /* [16..IKC5_KV_MAX_HEAD_DIM] */
    uint32_t page_tokens;       /* [1..IKC5_KV_MAX_PAGE_TOKENS] */
    uint32_t group_size;        /* 0 (unquantized) or 16/32/64/128 */
    uint32_t valid_tokens;      /* [0..page_tokens] */
    uint32_t k_bits;            /* FP16=16, K8V4=8, INT4_ROT=4, KRQ1=2..8 */
    uint32_t v_bits;            /* FP16=16, K8V4=4, INT4_ROT=4, KRQ1=2..8 */
    uint32_t scale_elem_bytes;  /* 0 (no scales/zeros) or 1/2/4 */
    uint32_t k_data_offset;     /* 16-byte aligned */
    uint32_t k_scale_offset;    /* 0 if !K_SCALES; aligned to scale_elem_bytes */
    uint32_t k_zero_offset;     /* 0 if !K_ZEROS; aligned to scale_elem_bytes */
    uint32_t v_data_offset;     /* 16-byte aligned */
    uint32_t v_scale_offset;    /* 0 if !V_SCALES; aligned to scale_elem_bytes */
    uint32_t v_zero_offset;     /* 0 if !V_ZEROS; aligned to scale_elem_bytes */
    uint32_t page_total_bytes;  /* slab byte capacity containing all regions */
    uint32_t reserved;          /* MUST be 0 */
    uint32_t crc32c;            /* Populated by serialize_le, verified on load */
} ikc5_kv_page_desc_t;

ikc5_status_t ikc5_kv_page_validate(const ikc5_kv_page_desc_t *desc);
ikc5_status_t ikc5_kv_page_serialize_le(const ikc5_kv_page_desc_t *desc,
                                        uint8_t out_wire[IKC5_KV_PAGE_WIRE_BYTES],
                                        uint32_t *out_crc32c);
ikc5_status_t ikc5_kv_page_deserialize_le(const uint8_t *wire,
                                          size_t wire_len,
                                          ikc5_kv_page_desc_t *out_desc);
ikc5_status_t ikc5_kv_page_metrics(const ikc5_kv_page_desc_t *desc,
                                   uint64_t *out_active_bytes,
                                   double *out_bytes_per_token,
                                   double *out_ratio_vs_fp16);

/* DFlash-2 / DBlaze 4-tap draft ABI descriptor */
typedef enum ikc5_drafter_kind {
    IKC5_DRAFTER_DFLASH2      = 1u,
    IKC5_DRAFTER_DBLAZE       = 2u,
    IKC5_DRAFTER_DBLAZE_P8    = 3u,
    IKC5_DRAFTER_GENERIC_4TAP = 4u
} ikc5_drafter_kind_t;

#define IKC5_DRAFT_FLAG_OWN_LM_HEAD        (1u << 0)
#define IKC5_DRAFT_FLAG_SHARED_KV_BORROW   (1u << 1)
#define IKC5_DRAFT_FLAG_SHARED_IDX_BORROW  (1u << 2)
#define IKC5_DRAFT_FLAG_MOE_TARGET         (1u << 3)
#define IKC5_DRAFT_FLAG_CONF_HEAD          (1u << 4)
#define IKC5_DRAFT_FLAG_KNOWN_MASK         0x0000001Fu

/* Non-fatal advisory warnings emitted by ikc5_draft_4tap_validate */
#define IKC5_DRAFT_WARN_LM4_PLE_DFLASH2    (1u << 0) /* -30% accept hazard (xe-serve#106) */
#define IKC5_DRAFT_WARN_MOE_TREE_FANOUT    (1u << 1) /* PlateauTree fanout check needed */
#define IKC5_DRAFT_WARN_HIGH_BATCH_GATE    (1u << 2) /* max_batch_gate > 4 Wide-MTP cliff */

typedef struct ikc5_draft_4tap_desc {
    uint32_t version;           /* MUST be IKC5_DRAFT_4TAP_VERSION (1) */
    uint32_t drafter_kind;      /* ikc5_drafter_kind_t */
    uint32_t flags;             /* IKC5_DRAFT_FLAG_* bitmask */
    uint32_t target_num_layers; /* [4..IKC5_DRAFT_MAX_LAYERS] */
    uint32_t tap_layers[4];     /* Strictly ascending, all < target_num_layers */
    uint32_t hidden_dim;        /* >= 64, multiple of 16 */
    uint32_t draft_block_size;  /* [1..IKC5_DRAFT_MAX_BLOCK_SIZE] */
    uint32_t max_batch_gate;    /* [1..IKC5_DRAFT_MAX_BATCH_GATE] */
    uint32_t tap_dtype;         /* IKC5_DTYPE_{FP16,BF16,FP32} */
    uint32_t tap_stride_bytes;  /* aligned to dtype bytes, >= hidden_dim*elem */
    uint32_t lm_head_vocab;     /* 0 if unspecified/shared, else >= 1 */
    uint32_t lm4_ple_active;    /* 0 or 1 */
    uint32_t conf_gate_x1000;   /* [0..1000], e.g. 850 for 0.85 */
    uint32_t reserved;          /* MUST be 0 */
    uint32_t crc32c;            /* Populated by serialize_le, verified on load */
} ikc5_draft_4tap_desc_t;

ikc5_status_t ikc5_draft_4tap_validate(const ikc5_draft_4tap_desc_t *desc,
                                       uint32_t *out_warnings);
ikc5_status_t ikc5_draft_4tap_serialize_le(const ikc5_draft_4tap_desc_t *desc,
                                           uint8_t out_wire[IKC5_DRAFT_4TAP_WIRE_BYTES],
                                           uint32_t *out_crc32c);
ikc5_status_t ikc5_draft_4tap_deserialize_le(const uint8_t *wire,
                                             size_t wire_len,
                                             ikc5_draft_4tap_desc_t *out_desc,
                                             uint32_t *out_warnings);

/* =========================================================================
 * 5. row=1 vs row=M Speculative-Verify Argmax-Flip Contract Checker
 * ========================================================================= */

typedef enum ikc5_flip_class {
    IKC5_FLIP_NONE_STABLE        = 0, /* Argmax matches & margin > precision_bound */
    IKC5_FLIP_NEAR_TIE_STABLE    = 1, /* Argmax matches, margin <= precision_bound */
    IKC5_FLIP_NEAR_TIE_EXACT     = 2, /* Flip with exact tie (margin == 0.0) */
    IKC5_FLIP_NEAR_TIE_PRECISION = 3, /* Flip & row=1 margin <= precision_bound */
    IKC5_FLIP_QUANT_COLLAPSE     = 4, /* verify_dtype cast of row=1 ties/flips top1 */
    IKC5_FLIP_HARD_DIVERGENCE    = 5, /* Flip & row=1 margin > precision_bound */
    IKC5_FLIP_NON_FINITE         = 6  /* NaN or Inf encountered in logits */
} ikc5_flip_class_t;

const char *ikc5_flip_class_str(ikc5_flip_class_t fc);

typedef struct ikc5_verify_parity_cfg {
    double   abs_margin_tol;          /* >= 0.0 finite floor, e.g. 1e-3 */
    double   rel_ulp_mult;            /* >= 0.0 finite mult on local ULP [MODEL_ASSUMPTION] */
    uint32_t verify_dtype;            /* IKC5_DTYPE_{FP16,BF16,FP32} */
    uint8_t  fail_on_near_tie_stable; /* 1 = fail fragile near-tie even without flip */
    uint8_t  fail_on_any_flip;        /* 1 = strict ndiff=0: any flip fails */
} ikc5_verify_parity_cfg_t;

typedef struct ikc5_verify_parity_report {
    ikc5_flip_class_t flip_class;
    uint8_t           passed;
    uint8_t           argmax_match;
    uint8_t           fp16_cast_would_flip_or_tie;
    uint8_t           bf16_cast_would_flip_or_tie;
    uint32_t          vocab_size;
    uint32_t          top1_idx_row1;
    uint32_t          top2_idx_row1;
    uint32_t          top1_idx_rowm;
    uint32_t          top2_idx_rowm;
    double            top1_val_row1;
    double            top2_val_row1;
    double            top1_val_rowm;
    double            top2_val_rowm;
    double            margin_row1;
    double            margin_rowm;
    double            rowm_gap_on_row1_top1; /* z_M[top1_M] - z_M[top1_1] */
    double            precision_bound;
    double            max_abs_logit_diff;
    double            top1_row1_delta;       /* |z_M[top1_1] - z_1[top1_1]| */
    double            top1_rowm_delta;       /* |z_M[top1_M] - z_1[top1_M]| */
} ikc5_verify_parity_report_t;

typedef struct ikc5_verify_batch_summary {
    uint32_t          num_rows;
    uint32_t          flip_count;
    uint32_t          near_tie_count;
    uint32_t          first_flip_row;        /* UINT32_MAX if none */
    ikc5_flip_class_t worst_class;
    double            min_margin_row1;
    double            max_abs_logit_diff;
    uint8_t           passed;
} ikc5_verify_batch_summary_t;

/*
 * Checks a single token position's row=1 vs row=M FP32 logits (vocab_size >= 2).
 * Tie-breaking: strictly lowest vocab index wins (val > best_val).
 * On structural error (NULL, vocab < 2, bad cfg), out_report is NOT modified.
 * On non-finite logits, returns IKC5_ERR_NON_FINITE and populates out_report
 * with flip_class = IKC5_FLIP_NON_FINITE and passed = 0.
 */
ikc5_status_t ikc5_check_verify_parity_f32(const ikc5_verify_parity_cfg_t *cfg,
                                           uint32_t vocab_size,
                                           const float *logits_row1,
                                           const float *logits_rowm,
                                           ikc5_verify_parity_report_t *out_report);

/*
 * Checks M rows of row=1 vs row=M logits (stride_elems >= vocab_size).
 * Fails closed on overflow, NULL, or invalid cfg without modifying out_summary
 * (except on IKC5_ERR_NON_FINITE, where worst_class = NON_FINITE, passed = 0).
 */
ikc5_status_t ikc5_check_verify_parity_batch_f32(const ikc5_verify_parity_cfg_t *cfg,
                                                 uint32_t num_rows,
                                                 uint32_t vocab_size,
                                                 size_t row1_stride_elems,
                                                 const float *logits_row1_base,
                                                 size_t rowm_stride_elems,
                                                 const float *logits_rowm_base,
                                                 ikc5_verify_batch_summary_t *out_summary);

#ifdef __cplusplus
}
#endif

#endif /* IKC_EXL3_VERIFY_H */
