/*
 * SPDX-License-Identifier: MIT-0
 *
 * k10_gpu_sampler.h — Pure ISO C99, zero-heap, zero-libm reference oracle for
 * K10: Zero-D2H GPU Grammar Bitmask + Sparse Penalties + Deterministic Top-64
 * 516 B Little-Endian D2H Readback Packet.
 *
 * Namespace: k10s_ / K10S_ (collision-free vs dmtp_gumbel_sampler_ref).
 *
 * Compilation contract:
 *   - Pure ISO C99 freestanding-safe (no <math.h>, <stdlib.h>, <string.h>, <stdio.h>).
 *   - Compile with -ffp-contract=off for exact cross-target 0-ULP IEEE-754 parity.
 *   - All API functions are fail-closed: on any non-K10S_OK status, destination
 *     output buffers remain completely untouched.
 */

#ifndef K10_GPU_SAMPLER_H
#define K10_GPU_SAMPLER_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Spec Constants ---- */
#define K10S_MAX_VOCAB          262144u
#define K10S_MAX_BITMASK_BYTES  32768u  /* 262,144 bits / 8 = 32 KiB */
#define K10S_MAX_SPARSE         4096u
#define K10S_TOP_K              64u

/* Exact 516 B D2H readback packet layout (little-endian SoA):
 *   bytes [  0 .. 255] : 64 * uint32_t token_ids
 *   bytes [256 .. 511] : 64 * uint32_t IEEE-754 binary32 logits
 *   bytes [512 .. 515] :  1 * uint32_t meta (valid_count | flags<<8 | ver<<16 | 0<<24)
 */
#define K10S_PKT_OFF_TOKENS     0u
#define K10S_PKT_OFF_LOGITS     256u
#define K10S_PKT_OFF_META       512u
#define K10S_PACKET_BYTES       516u

#define K10S_PACKET_VERSION     1u
#define K10S_TOKEN_PAD          0xFFFFFFFFu

/* Exact IEEE-754 binary32 bit patterns (no <math.h> required) */
#define K10S_BITS_POS_ZERO      0x00000000u
#define K10S_BITS_NEG_ZERO      0x80000000u
#define K10S_BITS_POS_INF       0x7F800000u
#define K10S_BITS_NEG_INF       0xFF800000u

/* Sparse entry flags (k10s_sparse_entry_t.flags) */
#define K10S_SPARSE_F_REPEAT    0x01u
#define K10S_SPARSE_F_FREQ      0x02u
#define K10S_SPARSE_F_PRES      0x04u
#define K10S_SPARSE_F_BIAS      0x08u
#define K10S_SPARSE_F_MASK      0x0Fu

/* Packet metadata flags (meta bits [8..15]) */
#define K10S_META_FLAG_MASK_ENABLED   0x01u
#define K10S_META_FLAG_SPARSE_APPLIED 0x02u
#define K10S_META_FLAG_PADDED         0x04u
#define K10S_META_FLAG_TRUNCATED      0x08u
#define K10S_META_FLAG_POS_INF_SEEN   0x10u
#define K10S_META_FLAG_NEG_INF_ALLOW  0x20u
#define K10S_META_FLAG_ALL            0x3Fu

/* Reference baseline full-vocab D2H size cited by BACKLOG_2027.md:99 (~600 KB/tok) */
#define K10S_BASELINE_D2H_BYTES 600000u

/* ---- Return Codes ---- */
typedef enum {
    K10S_OK = 0,
    K10S_ERR_NULL = 1,
    K10S_ERR_BAD_VOCAB = 2,
    K10S_ERR_BITMASK_LEN = 3,
    K10S_ERR_EMPTY_MASK = 4,
    K10S_ERR_BUF_TOO_SMALL = 5,
    K10S_ERR_SPARSE_OVERFLOW = 6,
    K10S_ERR_SPARSE_ORDER = 7,
    K10S_ERR_SPARSE_OOB = 8,
    K10S_ERR_BAD_FLAGS = 9,
    K10S_ERR_BAD_PENALTY = 10,
    K10S_ERR_NAN_LOGIT = 11,
    K10S_ERR_BAD_PACKET = 12
} k10s_status_t;

/* ---- Public Data Types ---- */

/* Global scalar penalty configuration.
 * - rep_penalty must be finite and strictly > 0.0f (1.0f = neutral).
 * - freq_penalty and presence_penalty must be finite (0.0f = neutral).
 */
typedef struct {
    float rep_penalty;
    float freq_penalty;
    float presence_penalty;
} k10s_params_t;

/* Sparse per-token modifier.
 * Caller array MUST be sorted in strictly ascending token_id order with
 * token_id < vocab_size. bias must be finite (set to 0.0f when unused).
 * Application order for allowed tokens:
 *   1. repeat   (if F_REPEAT && count > 0 && rep_penalty != 1.0f):
 *                 x = (x > 0.0f) ? (x / rep_penalty) : (x * rep_penalty)
 *   2. freq     (if F_FREQ && count > 0 && freq_penalty != 0.0f):
 *                 x = x - ((float)count * freq_penalty)
 *   3. presence (if F_PRES && count > 0 && presence_penalty != 0.0f):
 *                 x = x - presence_penalty
 *   4. bias     (if F_BIAS):
 *                 x = x + bias
 * Signed zero (-0.0f) is canonicalized to +0.0f (0x00000000u).
 */
typedef struct {
    uint32_t token_id;
    uint32_t count;
    uint32_t flags;
    float    bias;
} k10s_sparse_entry_t;

/* Host-decoded view of the 516 B little-endian D2H packet. */
typedef struct {
    uint32_t token_ids[K10S_TOP_K];
    uint32_t logit_bits[K10S_TOP_K];
    uint32_t meta;
    uint32_t valid_count;
    uint32_t flags;
    uint32_t version;
} k10s_packet_t;

/* ---- Public API ---- */

/* Neutral penalty parameters: { rep=1.0f, freq=0.0f, pres=0.0f }. */
k10s_params_t k10s_default_params(void);

/* Required bitmask bytes for vocab_size (0 if vocab_size == 0 or > K10S_MAX_VOCAB). */
size_t k10s_bitmask_bytes(uint32_t vocab_size);

/* Human-readable static string for status code (never NULL). */
const char *k10s_status_str(k10s_status_t st);

/* Validates scalar penalty parameters and sparse entry array fail-closed. */
k10s_status_t k10s_validate_sparse(uint32_t vocab_size,
                                   const k10s_sparse_entry_t *sparse,
                                   size_t n_sparse,
                                   const k10s_params_t *params);

/* Applies LSB-first grammar bitmask to FP32 logits: disallowed bits become
 * IEEE-754 -INFINITY (0xFF800000u); allowed logits preserve raw bits.
 * Supports out-of-place (non-overlapping) and exact in-place (logits_in == logits_out).
 * Fail-closed: rejects NULL, vocab_size 0 or > 262144, bitmask_bytes < ceil(vocab/8)
 * or > 32768, logits_count < vocab_size, all-zero mask over [0, vocab_size), and
 * any NaN logit — leaving logits_out and *out_allowed_count untouched.
 * out_allowed_count may be NULL.
 */
k10s_status_t k10s_logit_bitmask_f32(const float *logits_in,
                                     size_t logits_count,
                                     float *logits_out,
                                     size_t out_count,
                                     uint32_t vocab_size,
                                     const uint8_t *bitmask,
                                     size_t bitmask_bytes,
                                     uint32_t *out_allowed_count);

/* Applies optional bitmask (pass bitmask==NULL, bitmask_bytes==0 to disable) plus
 * up to 4,096 sparse repetition/frequency/presence penalties and logit_bias.
 * Disallowed tokens become 0xFF800000u (-INFINITY); allowed tokens canonicalize
 * -0.0f to +0.0f. Supports exact in-place (logits_in == logits_out) or
 * non-overlapping out-of-place buffers. Fail-closed on all errors.
 */
k10s_status_t k10s_apply_sparse_penalties_f32(const float *logits_in,
                                              size_t logits_count,
                                              float *logits_out,
                                              size_t out_count,
                                              uint32_t vocab_size,
                                              const uint8_t *bitmask,
                                              size_t bitmask_bytes,
                                              const k10s_sparse_entry_t *sparse,
                                              size_t n_sparse,
                                              const k10s_params_t *params);

/* Fused zero-heap K10 oracle: validates inputs, checks all logits for NaN,
 * applies optional grammar bitmask and up to 4,096 sparse penalties/bias,
 * selects deterministic top-64 (descending logit, -0.0 == +0.0, ascending
 * token_id tie-break), pads unused slots with (0xFFFFFFFFu, -INFINITY), and
 * serializes the exact 516 B little-endian D2H readback packet into out_packet
 * (bytes [0..515] only). Leaves out_packet untouched on any error.
 */
k10s_status_t k10s_sample_top64_packet(const float *logits,
                                       size_t logits_count,
                                       uint32_t vocab_size,
                                       const uint8_t *bitmask,
                                       size_t bitmask_bytes,
                                       const k10s_sparse_entry_t *sparse,
                                       size_t n_sparse,
                                       const k10s_params_t *params,
                                       uint8_t *out_packet,
                                       size_t out_packet_bytes);

/* Validates and decodes a >=516 B little-endian D2H readback packet.
 * Enforces version, reserved byte, flag consistency, non-NaN canonicalized
 * logits, ascending token_id tie-breaking, and exact padding sentinels.
 * Leaves out_decoded untouched on any error.
 */
k10s_status_t k10s_decode_packet_le(const uint8_t *packet,
                                    size_t packet_bytes,
                                    k10s_packet_t *out_decoded);

#ifdef __cplusplus
}
#endif

#endif /* K10_GPU_SAMPLER_H */
