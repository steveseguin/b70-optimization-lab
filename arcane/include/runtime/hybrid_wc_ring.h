/* SPDX-License-Identifier: MIT-0 */
/*
 * hybrid_wc_ring.h — Pure ISO C99 zero-heap reference oracle for H1:
 * Cross-vendor Tier-A ping-pong write-combining (WC) double-buffered ring.
 *
 * Design highlights:
 *   - Distinct namespace: hwcr_ / HWCR_
 *   - Zero dynamic allocation (caller owns 128 B-aligned slot buffers)
 *   - 128 B-aligned burst framing (8 x 16 B uint4-sized lanes) with explicit
 *     little-endian wire header (128 B) and zero-verified padding tail
 *   - 3-phase Dekker / acquire-release spin protocol with monotonic clock
 *     callback and <50 ms WDDM spin-timeout failsafe (default 45 ms)
 *   - Optional Q8_0 prefill activation compression codec for M >= 4
 *     (32 elements -> 2 B FP16 scale + 32 B INT8 = 34 B/block; raw FP32 path
 *     for M < 4 or safe fallback on extreme range / NaN / Inf in codec helper)
 *   - Castagnoli CRC-32C (0x1EDC6F41 / reflected 0x82F63B78) + monotonic
 *     64-bit sequence + non-zero ABA epoch nonce + echo verification
 *   - Strict fail-closed validation leaving caller output buffer untouched
 *
 * Threading modes:
 *   - C11 atomics (default when __STDC_VERSION__ >= 201112L and
 *     !__STDC_NO_ATOMICS__, or define HWCR_USE_C11_ATOMICS=1)
 *   - GCC/Clang builtins (define HWCR_USE_BUILTIN_ATOMICS=1 under C99)
 *   - Single-threaded ISO C99 volatile mode (default under -std=c99 -Wpedantic;
 *     NOT safe for concurrent threads or cross-device DMA/WC without atomics)
 *
 * Copyright (c) 2027 Arcane / H1 Reference Contributors
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 */

#ifndef HWCR_HYBRID_WC_RING_H
#define HWCR_HYBRID_WC_RING_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Compile-time atomic backend selection
 * ========================================================================= */
#if !defined(HWCR_USE_C11_ATOMICS) && !defined(HWCR_USE_BUILTIN_ATOMICS)
#  if defined(__STDC_VERSION__) && (__STDC_VERSION__ >= 201112L) && !defined(__STDC_NO_ATOMICS__)
#    define HWCR_USE_C11_ATOMICS 1
#  else
#    define HWCR_USE_C11_ATOMICS 0
#  endif
#endif

#if !defined(HWCR_USE_BUILTIN_ATOMICS)
#  define HWCR_USE_BUILTIN_ATOMICS 0
#endif

#if HWCR_USE_C11_ATOMICS
#  include <stdatomic.h>
typedef _Atomic uint32_t hwcr_atomic_u32_t;
typedef _Atomic uint64_t hwcr_atomic_u64_t;
#  define HWCR_ATOMIC_MODE_STR "c11-stdatomic"
#elif HWCR_USE_BUILTIN_ATOMICS
typedef uint32_t hwcr_atomic_u32_t;
typedef uint64_t hwcr_atomic_u64_t;
#  define HWCR_ATOMIC_MODE_STR "compiler-builtin-atomic"
#else
typedef volatile uint32_t hwcr_atomic_u32_t;
typedef volatile uint64_t hwcr_atomic_u64_t;
#  define HWCR_ATOMIC_MODE_STR "c99-single-threaded-volatile"
#endif

/* =========================================================================
 * Protocol constants & compile-time invariants
 * ========================================================================= */
#define HWCR_FRAME_MAGIC            0x48574331U /* ASCII "HWC1" */
#define HWCR_PROTO_VERSION          1U
#define HWCR_ALIGN_BYTES            128U
#define HWCR_LANE_BYTES             16U         /* uint4-equivalent lane */
#define HWCR_LANES_PER_BURST        8U          /* 8 x 16 B = 128 B */
#define HWCR_HEADER_BYTES           128U
#define HWCR_CTRL_BYTES             128U
#define HWCR_NUM_SLOTS              2U          /* double-buffered ping-pong */

#define HWCR_Q8_MIN_M               4U          /* Q8_0 triggers at M >= 4 */
#define HWCR_Q8_BLOCK_ELEMS         32U
#define HWCR_Q8_BLOCK_BYTES         34U         /* 2 B FP16 scale + 32 B INT8 */

#define HWCR_DEFAULT_TIMEOUT_NS     45000000ULL /* 45 ms (< 50 ms WDDM cap) */
#define HWCR_WDDM_CAP_TIMEOUT_NS    49000000ULL /* strict < 50 ms safety cap */

/* Wire directions */
#define HWCR_DIR_FWD                0U
#define HWCR_DIR_ECHO               1U

/* Wire codecs */
#define HWCR_CODEC_FP32_RAW         0U
#define HWCR_CODEC_Q8_0             1U

/* Wire flags */
#define HWCR_FLAG_NONE              0U
#define HWCR_FLAG_ECHO_REQ          (1U << 0)
#define HWCR_FLAG_ECHO_ACK          (1U << 1)
#define HWCR_FLAG_FALLBACK_RAW      (1U << 2)   /* Q8_0 fell back to FP32 raw */
#define HWCR_FLAG_NONFINITE_RAW     (1U << 3)   /* non-finite raw fallback */

/* Configuration flags */
#define HWCR_CFG_NONE                   0U
#define HWCR_CFG_ALLOW_EXTENDED_TIMEOUT (1U << 0)

/* Slot 3-phase Dekker/acquire-release state machine */
#define HWCR_PHASE_IDLE             0U  /* owned by Producer to claim */
#define HWCR_PHASE_WRITING          1U  /* Producer writing WC burst */
#define HWCR_PHASE_READY            2U  /* owned by Consumer to claim */
#define HWCR_PHASE_CONSUMING        3U  /* Consumer verifying & reading */

/* Error codes (0 = success, negative = fail-closed error) */
typedef enum hwcr_status {
    HWCR_OK                 =  0,
    HWCR_ERR_INVALID_ARG    = -1,
    HWCR_ERR_MISALIGNED     = -2,
    HWCR_ERR_BUF_TOO_SMALL  = -3,
    HWCR_ERR_OVERFLOW       = -4,
    HWCR_ERR_TRUNCATED      = -5,
    HWCR_ERR_BAD_MAGIC      = -6,
    HWCR_ERR_BAD_HEADER     = -7,
    HWCR_ERR_CRC_HEADER     = -8,
    HWCR_ERR_CRC_PAYLOAD    = -9,
    HWCR_ERR_BAD_PADDING    = -10,
    HWCR_ERR_SEQ_MISMATCH   = -11,
    HWCR_ERR_ABA_MISMATCH   = -12,
    HWCR_ERR_SLOT_MISMATCH  = -13,
    HWCR_ERR_NONFINITE      = -14,
    HWCR_ERR_RANGE          = -15,
    HWCR_ERR_TIMEOUT        = -16,
    HWCR_ERR_ECHO_MISMATCH  = -17
} hwcr_status_t;

/* Compile-time size invariants (ISO C99 safe) */
typedef char hwcr_chk_u32_size[(sizeof(uint32_t) == 4U) ? 1 : -1];
typedef char hwcr_chk_u64_size[(sizeof(uint64_t) == 8U) ? 1 : -1];
typedef char hwcr_chk_f32_size[(sizeof(float) == 4U) ? 1 : -1];
typedef char hwcr_chk_au32_size[(sizeof(hwcr_atomic_u32_t) == 4U) ? 1 : -1];
typedef char hwcr_chk_au64_size[(sizeof(hwcr_atomic_u64_t) == 8U) ? 1 : -1];

/* =========================================================================
 * Callbacks & configuration
 * ========================================================================= */

/* Monotonic clock callback returning nanoseconds. */
typedef uint64_t (*hwcr_clock_ns_fn)(void *ctx);

/* Optional hook invoked while spinning (e.g. CPU pause / yield / test hook). */
typedef void (*hwcr_spin_hook_fn)(uint64_t spin_iter, void *ctx);

typedef struct hwcr_config {
    uint64_t          timeout_ns;      /* 0 -> HWCR_DEFAULT_TIMEOUT_NS (45 ms) */
    uint64_t          max_spins;       /* 0 -> unlimited up to timeout_ns */
    uint64_t          session_epoch;   /* non-zero ABA epoch (0 -> default 1) */
    uint32_t          enable_q8_0;     /* non-zero enables Q8_0 when M >= 4 */
    uint32_t          cfg_flags;       /* HWCR_CFG_* bitmask */
    hwcr_clock_ns_fn  now_ns;          /* monotonic ns clock (NULL allowed only if max_spins > 0) */
    void             *clock_ctx;
    hwcr_spin_hook_fn spin_hook;       /* optional */
    void             *spin_ctx;
} hwcr_config_t;

/* Decoded representation of the 128-byte little-endian wire header.
 *
 * Wire layout (offsets in bytes, all integers little-endian):
 *   0..3    magic            (HWCR_FRAME_MAGIC = 0x48574331)
 *   4..5    version          (HWCR_PROTO_VERSION = 1)
 *   6..7    header_bytes     (HWCR_HEADER_BYTES = 128)
 *   8..15   seq              (1-based strictly monotonic sequence)
 *   16..23  aba_nonce        (non-zero epoch+seq ABA token)
 *   24..27  slot_id          (0 or 1; must equal (seq - 1) & 1)
 *   28..31  direction        (HWCR_DIR_FWD or HWCR_DIR_ECHO)
 *   32..35  codec            (HWCR_CODEC_FP32_RAW or HWCR_CODEC_Q8_0)
 *   36..39  flags            (HWCR_FLAG_* bitmask)
 *   40..43  m_tokens         (M >= 1)
 *   44..47  hidden_dim       (H >= 1)
 *   48..51  elem_count       (M * H)
 *   52..55  payload_bytes    (unpadded encoded byte length)
 *   56..59  burst_bytes      (aligned up to 128 B; pad bytes must be 0x00)
 *   60..63  q8_block_count   (0 for FP32_RAW, ceil(elem_count/32) for Q8_0)
 *   64..71  echo_seq         (0 on FWD; original 64-bit seq on ECHO)
 *   72..79  echo_aba_nonce   (0 on FWD; original 64-bit aba_nonce on ECHO)
 *   80..83  crc32c_payload   (Castagnoli CRC-32C over payload[0..payload_bytes-1])
 *   84..123 reserved[40]     (MUST be 0x00)
 *   124..127 crc32c_header   (Castagnoli CRC-32C over header[0..123])
 */
typedef struct hwcr_frame_header {
    uint32_t magic;
    uint16_t version;
    uint16_t header_bytes;
    uint64_t seq;
    uint64_t aba_nonce;
    uint32_t slot_id;
    uint32_t direction;
    uint32_t codec;
    uint32_t flags;
    uint32_t m_tokens;
    uint32_t hidden_dim;
    uint32_t elem_count;
    uint32_t payload_bytes;
    uint32_t burst_bytes;
    uint32_t q8_block_count;
    uint64_t echo_seq;
    uint64_t echo_aba_nonce;
    uint32_t crc32c_payload;
    uint32_t crc32c_header;
} hwcr_frame_header_t;

/* 128-byte cacheline/WC-isolated control block for a single slot.
 * Every control block occupies exactly 128 bytes to eliminate false sharing. */
typedef struct hwcr_slot_ctrl {
    hwcr_atomic_u32_t phase;        /* HWCR_PHASE_* */
    hwcr_atomic_u32_t prod_want;    /* Dekker Producer intent flag */
    hwcr_atomic_u32_t cons_want;    /* Dekker Consumer intent flag */
    hwcr_atomic_u32_t turn;         /* Dekker tie-breaker: 0=prod, 1=cons */
    hwcr_atomic_u64_t slot_seq;     /* Published frame sequence */
    hwcr_atomic_u64_t slot_aba;     /* Published frame ABA nonce */
    hwcr_atomic_u64_t ack_seq;      /* Last consumed/rejected sequence */
    hwcr_atomic_u64_t ack_aba;      /* Last consumed/rejected ABA nonce */
    hwcr_atomic_u32_t ack_status;   /* (uint32_t)(int32_t)hwcr_status_t */
    hwcr_atomic_u32_t reserved0;
    uint8_t           pad[72];      /* pad total size to exactly 128 bytes */
} hwcr_slot_ctrl_t;

typedef char hwcr_chk_ctrl_size[(sizeof(hwcr_slot_ctrl_t) == HWCR_CTRL_BYTES) ? 1 : -1];

/* Caller-owned backing memory for one unidirectional double-buffered channel.
 *
 * Required contiguous layout inside caller buffer (base MUST be 128 B aligned):
 *   offset 0:                         slot 0 ctrl    (128 B)
 *   offset 128:                       slot 1 ctrl    (128 B)
 *   offset 256:                       slot 0 header  (128 B)
 *   offset 384:                       slot 0 payload (slot_payload_cap, mult of 128 B)
 *   offset 384 + slot_payload_cap:    slot 1 header  (128 B)
 *   offset 512 + slot_payload_cap:    slot 1 payload (slot_payload_cap, mult of 128 B)
 */
typedef struct hwcr_channel {
    uint8_t          *base;
    size_t            total_bytes;
    size_t            slot_payload_cap;
    uint32_t          direction;
    uint64_t          next_prod_seq;
    uint64_t          next_cons_seq;
    uint64_t          last_sent_seq;
    uint64_t          last_sent_aba;
    hwcr_config_t     cfg;
    /* Derived 128 B-aligned pointers */
    hwcr_slot_ctrl_t *ctrl[HWCR_NUM_SLOTS];
    uint8_t          *hdr[HWCR_NUM_SLOTS];
    uint8_t          *payload[HWCR_NUM_SLOTS];
} hwcr_channel_t;

/* Bidirectional ping-pong ring pair (A->B forward, B->A echo). */
typedef struct hwcr_pingpong {
    hwcr_channel_t fwd;
    hwcr_channel_t echo;
} hwcr_pingpong_t;

/* Metadata returned by codec / recv calls */
typedef struct hwcr_codec_meta {
    uint32_t codec;
    uint32_t flags;
    uint32_t m_tokens;
    uint32_t hidden_dim;
    uint32_t elem_count;
    uint32_t payload_bytes;
    uint32_t burst_bytes;
    uint32_t q8_block_count;
} hwcr_codec_meta_t;

/* =========================================================================
 * Utility & oracle helpers
 * ========================================================================= */
const char *hwcr_status_str(hwcr_status_t st);
const char *hwcr_atomic_mode(void);

int hwcr_is_aligned_128(const void *ptr);
hwcr_status_t hwcr_round_up_128(size_t n, size_t *out);
hwcr_status_t hwcr_channel_required_bytes(size_t slot_payload_cap, size_t *out_bytes);

/* Castagnoli CRC-32C (RFC 3720 / iSCSI: "123456789" -> 0xE3069283) */
uint32_t hwcr_crc32c_update(uint32_t crc_init, const uint8_t *data, size_t len);
uint32_t hwcr_crc32c(const uint8_t *data, size_t len);

/* Pure ISO C99 IEEE-754 binary16 <-> binary32 helpers (zero libm) */
uint16_t hwcr_f32_to_f16(float x);
float    hwcr_f16_to_f32(uint16_t h);
int      hwcr_f32_is_finite(float x);
int      hwcr_f16_is_finite(uint16_t h);

/* Deterministic ABA nonce derivation (always non-zero) */
uint64_t hwcr_derive_aba_nonce(uint64_t session_epoch, uint64_t seq, uint32_t direction);

/* 128 B-aligned wire header serialize / deserialize / verify */
hwcr_status_t hwcr_header_encode(uint8_t out_hdr[HWCR_HEADER_BYTES],
                                 const hwcr_frame_header_t *hdr);
hwcr_status_t hwcr_header_decode_verify(const uint8_t raw_hdr[HWCR_HEADER_BYTES],
                                        hwcr_frame_header_t *out_hdr);

/* =========================================================================
 * Q8_0 prefill compression codec (M >= 4) & FP32 raw path
 * ========================================================================= */
hwcr_status_t hwcr_payload_size_fp32(uint32_t elem_count, uint32_t *out_bytes);
hwcr_status_t hwcr_payload_size_q8_0(uint32_t elem_count,
                                     uint32_t *out_blocks,
                                     uint32_t *out_bytes);

hwcr_status_t hwcr_q8_0_encode(const float *src,
                               uint32_t elem_count,
                               uint8_t *dst,
                               size_t dst_cap,
                               uint32_t *out_blocks,
                               uint32_t *out_bytes);

hwcr_status_t hwcr_q8_0_decode(const uint8_t *src,
                               size_t src_bytes,
                               uint32_t elem_count,
                               float *dst,
                               size_t dst_cap_elems);

/* Pack activations with automatic Q8_0 selection for M >= 4 when enabled.
 * If allow_nonfinite_fallback != 0, NaN/Inf falls back to HWCR_CODEC_FP32_RAW
 * with HWCR_FLAG_FALLBACK_RAW | HWCR_FLAG_NONFINITE_RAW (exact bit pattern
 * preserved). If allow_nonfinite_fallback == 0, NaN/Inf returns
 * HWCR_ERR_NONFINITE fail-closed. Finite values outside FP16 Q8_0 scale range
 * always fall back safely to HWCR_CODEC_FP32_RAW with HWCR_FLAG_FALLBACK_RAW.
 * Zero-pads burst tail bytes [payload_bytes .. burst_bytes - 1]. */
hwcr_status_t hwcr_codec_pack(const float *src,
                              uint32_t m_tokens,
                              uint32_t hidden_dim,
                              int enable_q8_0,
                              int allow_nonfinite_fallback,
                              uint8_t *dst_burst,
                              size_t dst_burst_cap,
                              hwcr_codec_meta_t *out_meta);

/* Unpack validated payload bytes into caller dst_elems (fail-closed: leaves
 * dst_elems untouched on any error). If allow_nonfinite == 0, rejects any
 * NaN/Inf in raw FP32 or Q8_0 scale/output with HWCR_ERR_NONFINITE. */
hwcr_status_t hwcr_codec_unpack(const uint8_t *src_burst,
                                size_t src_burst_cap,
                                const hwcr_codec_meta_t *meta,
                                int allow_nonfinite,
                                float *dst_elems,
                                size_t dst_cap_elems);

/* =========================================================================
 * Double-buffered WC ring channel & ping-pong API
 * ========================================================================= */
void hwcr_config_default(hwcr_config_t *cfg);

/* Initialize a channel over caller-owned 128 B-aligned memory.
 * Zeroes control blocks and slot headers (does not touch heap). */
hwcr_status_t hwcr_channel_init(hwcr_channel_t *ch,
                                uint8_t *aligned_mem,
                                size_t mem_bytes,
                                size_t slot_payload_cap,
                                uint32_t direction,
                                const hwcr_config_t *cfg);

/* Attach a peer endpoint (e.g. consumer thread/side) to an already-initialized
 * shared channel backing buffer WITHOUT re-zeroing slot control state. */
hwcr_status_t hwcr_channel_attach(hwcr_channel_t *ch,
                                  uint8_t *aligned_mem,
                                  size_t mem_bytes,
                                  size_t slot_payload_cap,
                                  uint32_t direction,
                                  const hwcr_config_t *cfg);

/* Producer send using 3-phase Dekker/acquire-release spin protocol.
 * If echo_seq/echo_aba_nonce are non-zero, encodes ECHO response metadata.
 * Strict mode: rejects NaN/Inf fail-closed before touching slot. */
hwcr_status_t hwcr_channel_send(hwcr_channel_t *ch,
                                const float *src_elems,
                                uint32_t m_tokens,
                                uint32_t hidden_dim,
                                uint32_t frame_flags,
                                uint64_t echo_seq,
                                uint64_t echo_aba_nonce,
                                hwcr_frame_header_t *out_hdr);

/* Consumer receive using 3-phase Dekker/acquire-release spin protocol.
 * Validates magic, version, header/payload CRC-32C, zero padding, slot_id,
 * direction, seq, aba_nonce, echo fields (if check_echo != 0), truncation,
 * alignment, and finiteness BEFORE writing a single byte to dst_elems.
 * Optional caller-owned 128 B-aligned scratch buffer enables single-read
 * anti-TOCTOU burst snapshot with zero heap. */
hwcr_status_t hwcr_channel_recv(hwcr_channel_t *ch,
                                uint64_t expected_seq,
                                uint64_t expected_aba_nonce,
                                int check_echo,
                                uint64_t expected_echo_seq,
                                uint64_t expected_echo_aba,
                                float *dst_elems,
                                size_t dst_cap_elems,
                                uint8_t *opt_scratch,
                                size_t opt_scratch_cap,
                                hwcr_frame_header_t *out_hdr);

/* Low-level validation helper for a single slot buffer (used internally and
 * by negative-case oracle tests). Leaves dst_elems untouched on error. */
hwcr_status_t hwcr_slot_validate_and_decode(const uint8_t *slot_hdr_128,
                                            const uint8_t *slot_payload,
                                            size_t slot_payload_cap,
                                            uint32_t expected_slot_id,
                                            uint32_t expected_direction,
                                            uint64_t expected_seq,
                                            uint64_t expected_aba_nonce,
                                            int check_echo,
                                            uint64_t expected_echo_seq,
                                            uint64_t expected_echo_aba,
                                            float *dst_elems,
                                            size_t dst_cap_elems,
                                            hwcr_frame_header_t *out_hdr);

/* Bidirectional ping-pong convenience wrappers */
hwcr_status_t hwcr_pingpong_init(hwcr_pingpong_t *pp,
                                 uint8_t *fwd_mem_128,
                                 size_t fwd_mem_bytes,
                                 uint8_t *echo_mem_128,
                                 size_t echo_mem_bytes,
                                 size_t slot_payload_cap,
                                 const hwcr_config_t *cfg);

hwcr_status_t hwcr_pingpong_send_fwd(hwcr_pingpong_t *pp,
                                     const float *src_elems,
                                     uint32_t m_tokens,
                                     uint32_t hidden_dim,
                                     hwcr_frame_header_t *out_fwd_hdr);

/* Receives forward frame into work_elems (caller-owned) and immediately echoes
 * it back on echo channel with echo_seq & echo_aba_nonce populated. */
hwcr_status_t hwcr_pingpong_recv_and_echo(hwcr_pingpong_t *pp,
                                          float *work_elems,
                                          size_t work_cap_elems,
                                          uint8_t *opt_scratch,
                                          size_t opt_scratch_cap,
                                          hwcr_frame_header_t *out_fwd_hdr,
                                          hwcr_frame_header_t *out_echo_hdr);

/* Receives echo frame and verifies echo_seq, echo_aba_nonce, HWCR_FLAG_ECHO_ACK,
 * and (if verify_payload_crc != 0) exact payload CRC-32C match against sent
 * forward header (when codec matches) or element count/dims match. */
hwcr_status_t hwcr_pingpong_recv_echo(hwcr_pingpong_t *pp,
                                      const hwcr_frame_header_t *sent_fwd_hdr,
                                      int verify_payload_crc,
                                      float *dst_elems,
                                      size_t dst_cap_elems,
                                      uint8_t *opt_scratch,
                                      size_t opt_scratch_cap,
                                      hwcr_frame_header_t *out_echo_hdr);

#ifdef __cplusplus
}
#endif

#endif /* HWCR_HYBRID_WC_RING_H */
