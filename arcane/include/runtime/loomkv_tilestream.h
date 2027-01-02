/* SPDX-License-Identifier: MIT-0 */
/*
 * loomkv_tilestream.h — Pure ISO C99 zero-heap reference oracle and simulator
 * for Backlog K11:
 *   1. LoomKV TileStream (lossless BF16 byte-split + 2-level 3-bit SG16
 *      register-swizzle codebook, NO SLM LUT)
 *   2. Fail-closed wire framing (magic, version, shape, tile_id, generation/ABA,
 *      FNV-1a64 payload digest, Castagnoli CRC-32C header check, raw fallback)
 *      with guaranteed atomic rollback leaving output buffer untouched on error
 *   3. Deferred batched store length table + 4-buffer (ord=1 COPY / ord=0 CCS)
 *      load-ring state machine preventing Store->Load blocking stalls
 *   4. FragPack 128x128 tile coordinate/stride mapper for Intel Xe2 dpas.8x8
 *
 * Distinct symbol namespace (`lkv_` / `LKV_`) avoids collisions with
 * `pro_kv_keepl0_ref` (`arc_loom_*`) and `bigrabbit_coda_vmm_ref` (`br_*`/`coda_*`).
 */
#ifndef LOOMKV_TILESTREAM_H
#define LOOMKV_TILESTREAM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Constants & Wire Format Parameters
 * ========================================================================= */
#define LKV_TS_MAGIC              0x53544B4Cu /* "LKTS" little-endian */
#define LKV_TS_VERSION            1u
#define LKV_CB_VERSION            1u

#define LKV_HEADER_BYTES          80u
#define LKV_SG16_LANES            16u
#define LKV_PRI_SYMBOLS           7u  /* primary codes 0..6; 7 = escape to sec */
#define LKV_SEC_SYMBOLS           7u  /* secondary codes 0..6; 7 = raw hi byte */
#define LKV_ESC_CODE              7u
#define LKV_CODE_BITS             3u

/* Header flags */
#define LKV_FLAG_RAW_FALLBACK     0x01u
#define LKV_FLAG_KNOWN_MASK       0x01u

/* Codec modes */
#define LKV_MODE_RAW_BF16         0u
#define LKV_MODE_BYTE_SPLIT_3BIT  1u

/* Tile limits (overflow-safe bounded dimensions; zero heap) */
#define LKV_MAX_TILE_ELEMS        1048576u /* up to 2 MiB raw BF16 per tile */

/* FragPack 128x128 geometry for Intel Xe2 dpas.8x8 */
#define LKV_FRAGPACK_DIM          128u
#define LKV_FRAGPACK_ELEMS        (LKV_FRAGPACK_DIM * LKV_FRAGPACK_DIM) /* 16384 */
#define LKV_FRAGPACK_RAW_BYTES    (LKV_FRAGPACK_ELEMS * 2u)             /* 32768 */
#define LKV_FRAGPACK_BLK_DIM      8u
#define LKV_FRAGPACK_BLK_ELEMS    (LKV_FRAGPACK_BLK_DIM * LKV_FRAGPACK_BLK_DIM) /* 64 */
#define LKV_FRAGPACK_BLOCKS_AXIS  (LKV_FRAGPACK_DIM / LKV_FRAGPACK_BLK_DIM)     /* 16 */
#define LKV_FRAGPACK_TOTAL_BLOCKS (LKV_FRAGPACK_BLOCKS_AXIS * LKV_FRAGPACK_BLOCKS_AXIS) /* 256 */

/* Deferred batched store length table & 4-buffer load ring */
#define LKV_LEN_TABLE_CAP         64u
#define LKV_RING_SLOTS            4u

/* =========================================================================
 * Fail-Closed Status Codes
 * ========================================================================= */
typedef enum lkv_status {
    LKV_OK                   =  0,
    LKV_ERR_INVALID_ARG      = -1,
    LKV_ERR_OVERFLOW         = -2,
    LKV_ERR_BUF_TOO_SMALL    = -3,
    LKV_ERR_BAD_MAGIC        = -4,
    LKV_ERR_BAD_VERSION      = -5,
    LKV_ERR_BAD_FLAGS        = -6,
    LKV_ERR_BAD_HEADER_CRC   = -7,
    LKV_ERR_BAD_DIGEST       = -8,
    LKV_ERR_TRUNCATED        = -9,
    LKV_ERR_TRAILING_BYTES   = -10,
    LKV_ERR_SHAPE_MISMATCH   = -11,
    LKV_ERR_TILE_ID_MISMATCH = -12,
    LKV_ERR_ABA_MISMATCH     = -13,
    LKV_ERR_CODEBOOK_INVALID = -14,
    LKV_ERR_CODEBOOK_MISMATCH= -15,
    LKV_ERR_CORRUPT_PAD      = -16,
    LKV_ERR_CORRUPT_STREAM   = -17,
    LKV_ERR_BOUNDS           = -18,
    LKV_ERR_TABLE_FULL       = -19,
    LKV_ERR_NOT_FOUND        = -20,
    LKV_ERR_STALL_HAZARD     = -21,
    LKV_ERR_RING_FULL        = -22,
    LKV_ERR_RING_EMPTY       = -23,
    LKV_ERR_RING_STATE       = -24,
    LKV_ERR_FENCE_ORDER      = -25
} lkv_status_t;

const char *lkv_status_str(int status);

/* =========================================================================
 * Integrity Primitives & BF16 Helpers (pure C99, zero heap)
 * ========================================================================= */
uint64_t lkv_fnv1a64(const void *data, size_t len);
uint32_t lkv_crc32c(const void *data, size_t len);
uint16_t lkv_fp32_to_bf16_rne(float f);
float    lkv_bf16_to_fp32(uint16_t b);

/* =========================================================================
 * 1. SG16 2-Level 3-Bit Register-Swizzle Codebook (NO SLM LUT)
 *
 * Single 16-lane SG16 register layout:
 *   lanes [ 0.. 6] : primary 3-bit symbols (0..6)
 *   lane  [     7] : reserved 0 (primary escape sentinel)
 *   lanes [ 8..14] : secondary 3-bit symbols (0..6)
 *   lane  [    15] : reserved 0 (raw-byte escape sentinel)
 *
 * All 14 active byte symbols are strictly distinct (unused slots filled with
 * distinct unused byte values), guaranteeing bijective unambiguous encode.
 * ========================================================================= */
typedef struct lkv_codebook {
    uint32_t version;
    uint8_t  sg16_lut[LKV_SG16_LANES];
    uint64_t digest64; /* FNV-1a64 over sg16_lut[0..15] */
} lkv_codebook_t;

/* Deterministic codebook builder from BF16 samples (counts high bytes only).
 * Uses stack-only uint32_t hist[256] (zero heap). */
int lkv_codebook_build(const uint16_t *bf16_samples, size_t count,
                       lkv_codebook_t *cb_out);

/* Validates version, sentinel zeros, uniqueness of 14 symbols, and digest64. */
int lkv_codebook_validate(const lkv_codebook_t *cb);

/* Branchless 16-lane register shuffle mirroring Xe2 sub_group_shuffle. */
uint8_t lkv_sg16_shuffle_u8(const uint8_t reg[LKV_SG16_LANES], uint32_t lane);

/* =========================================================================
 * 2. Fail-Closed Wire Framing Header & TileStream Codec
 *
 * Wire header layout (80 bytes, explicit little-endian, zero unaligned casts):
 *   [ 0.. 3] magic            (u32 = 0x53544B4C "LKTS")
 *   [ 4.. 5] version          (u16 = 1)
 *   [     6] flags            (u8  = LKV_FLAG_*)
 *   [     7] codec_mode       (u8  = LKV_MODE_*)
 *   [ 8..11] rows             (u32)
 *   [12..15] cols             (u32)
 *   [16..19] tile_id          (u32)
 *   [20..23] reserved0        (u32 = 0)
 *   [24..31] generation       (u64, ABA generation token)
 *   [32..35] raw_bytes        (u32 = rows * cols * 2)
 *   [36..39] packed_bytes     (u32 = LKV_HEADER_BYTES + payload_bytes)
 *   [40..43] sec_sym_count    (u32, 0 in raw fallback)
 *   [44..47] raw_hi_count     (u32, 0 in raw fallback)
 *   [48..63] cb_sg16[16]      (16B, full SG16 register codebook)
 *   [64..71] payload_digest64 (u64, FNV-1a64 over payload bytes)
 *   [72..75] reserved1        (u32 = 0)
 *   [76..79] header_crc32c    (u32, CRC-32C over header bytes [0..75])
 *
 * Compressed payload sub-streams (each zero-padded to 4-byte boundary):
 *   1. lo_bytes[elems]                        (LSB byte: mantissa + exp[0])
 *   2. pri_bits[ceil(elems * 3 / 8)]          (3-bit LSB-first primary codes)
 *   3. sec_bits[ceil(sec_sym_count * 3 / 8)]  (3-bit LSB-first secondary codes)
 *   4. raw_hi_bytes[raw_hi_count]             (escaped verbatim MSB bytes)
 *
 * Raw uncompressed fallback payload (when compressed_payload >= raw_bytes):
 *   verbatim little-endian uint16_t BF16 stream (raw_bytes bytes).
 *   Guarantees: packed_bytes <= raw_bytes + LKV_HEADER_BYTES always!
 * ========================================================================= */
typedef struct lkv_ts_header {
    uint32_t magic;
    uint16_t version;
    uint8_t  flags;
    uint8_t  codec_mode;
    uint32_t rows;
    uint32_t cols;
    uint32_t tile_id;
    uint32_t reserved0;
    uint64_t generation;
    uint32_t raw_bytes;
    uint32_t packed_bytes;
    uint32_t sec_sym_count;
    uint32_t raw_hi_count;
    uint8_t  cb_sg16[LKV_SG16_LANES];
    uint64_t payload_digest64;
    uint32_t reserved1;
    uint32_t header_crc32c;
} lkv_ts_header_t;

typedef struct lkv_ts_tile_desc {
    uint32_t rows;
    uint32_t cols;
    uint32_t tile_id;
    uint64_t generation;
} lkv_ts_tile_desc_t;

typedef struct lkv_ts_expected {
    uint8_t               check_shape;
    uint8_t               check_tile_id;
    uint8_t               check_generation;
    uint8_t               check_codebook;
    uint32_t              rows;
    uint32_t              cols;
    uint32_t              tile_id;
    uint64_t              generation;
    const lkv_codebook_t *codebook;
} lkv_ts_expected_t;

typedef struct lkv_ts_encode_stats {
    uint32_t raw_bytes;
    uint32_t packed_bytes;
    uint32_t payload_bytes;
    uint32_t pri_hits;
    uint32_t sec_hits;
    uint32_t raw_hi_escapes;
    uint8_t  used_raw_fallback;
} lkv_ts_encode_stats_t;

/* Exact upper bound for encoding a (rows x cols) BF16 tile (0 on overflow/invalid). */
size_t lkv_ts_max_encoded_bytes(uint32_t rows, uint32_t cols);

/* Encode a BF16 tile into out_buf.
 * If cb_opt is NULL, builds a deterministic per-tile codebook on stack.
 * If force_raw is non-zero, forces verbatim fallback mode.
 * Atomically checks capacity before writing any byte to out_buf. */
int lkv_ts_encode(const uint16_t *bf16_in,
                  const lkv_ts_tile_desc_t *desc,
                  const lkv_codebook_t *cb_opt,
                  int force_raw,
                  uint8_t *out_buf,
                  size_t out_cap,
                  size_t *out_len,
                  lkv_ts_encode_stats_t *stats_opt);

/* Parse and verify header only (CRC-32C, magic, version, flags, shape, lengths,
 * codebook integrity, optional expectations). Does not inspect payload bytes. */
int lkv_ts_inspect_header(const uint8_t *in_buf,
                          size_t in_len,
                          const lkv_ts_expected_t *expected_opt,
                          lkv_ts_header_t *hdr_out);

/* Fail-closed atomic decode: validates header, expectations (shape/tile_id/ABA/
 * codebook), FNV-1a64 payload digest, alignment/bit padding, and exact escape
 * stream counts in a read-only pre-pass BEFORE modifying a single byte of
 * bf16_out. On any error, bf16_out is guaranteed 100% untouched. */
int lkv_ts_decode(const uint8_t *in_buf,
                  size_t in_len,
                  const lkv_ts_expected_t *expected_opt,
                  uint16_t *bf16_out,
                  size_t out_cap_elems,
                  lkv_ts_header_t *hdr_out_opt);

/* =========================================================================
 * 3. Deferred Batched Store Length Table (Prevents Store->Load Stalls)
 * ========================================================================= */
typedef enum lkv_len_state {
    LKV_LEN_EMPTY     = 0,
    LKV_LEN_PENDING   = 1, /* GPU store issued; readback NOT yet flushed */
    LKV_LEN_COMMITTED = 2, /* batched readback complete; safe for COPY load */
    LKV_LEN_CONSUMED  = 3  /* consumed by load ring */
} lkv_len_state_t;

typedef struct lkv_len_entry {
    uint32_t tile_id;
    uint64_t generation;
    uint32_t raw_bytes;
    uint32_t packed_bytes;
    uint32_t sec_sym_count;
    uint32_t raw_hi_count;
    uint64_t store_batch_id;
    uint8_t  raw_fallback;
    uint8_t  state; /* lkv_len_state_t */
    uint16_t reserved;
} lkv_len_entry_t;

typedef struct lkv_store_len_table {
    lkv_len_entry_t entries[LKV_LEN_TABLE_CAP];
    uint32_t        count;
    uint32_t        pending_count;
    uint32_t        committed_count;
    uint64_t        current_batch_id;
    uint64_t        batches_flushed;
    uint64_t        readback_fences;     /* 1 per batch, NOT 1 per tile */
    uint64_t        stall_hazards_blocked;
    uint64_t        total_raw_bytes;
    uint64_t        total_packed_bytes;
} lkv_store_len_table_t;

void lkv_store_table_init(lkv_store_len_table_t *tbl);

/* Records a pending compressed-store length without reading back immediately. */
int lkv_store_table_record_pending(lkv_store_len_table_t *tbl,
                                   uint32_t tile_id,
                                   uint64_t generation,
                                   uint32_t raw_bytes,
                                   uint32_t packed_bytes,
                                   uint32_t sec_sym_count,
                                   uint32_t raw_hi_count,
                                   uint8_t  raw_fallback,
                                   uint32_t *slot_out);

/* Single deferred batched length readback fence covering all PENDING entries. */
int lkv_store_table_flush_batch(lkv_store_len_table_t *tbl,
                                uint32_t *flushed_count_out);

/* Queries committed entry for (tile_id, generation).
 * Returns LKV_ERR_STALL_HAZARD if entry is still PENDING (blocks Store->Load stall).
 * Returns LKV_ERR_ABA_MISMATCH if tile_id matches with stale generation. */
int lkv_store_table_query_committed(lkv_store_len_table_t *tbl,
                                    uint32_t tile_id,
                                    uint64_t expected_generation,
                                    lkv_len_entry_t *entry_out);

/* Marks a committed entry consumed and compacts/frees the slot for reuse. */
int lkv_store_table_mark_consumed(lkv_store_len_table_t *tbl,
                                  uint32_t tile_id,
                                  uint64_t expected_generation);

/* Resets consumed slots back to EMPTY to reclaim capacity cleanly. */
uint32_t lkv_store_table_reclaim_consumed(lkv_store_len_table_t *tbl);

/* =========================================================================
 * 4. 4-Buffer Load-Ring State Machine (ord=1 COPY / ord=0 CCS)
 *
 * Explicit per-slot transitions:
 *   FREE -> COPY_IN_FLIGHT (ord=1 enqueue, requires committed length entry)
 *        -> COPY_READY     (ord=1 copy fence complete)
 *        -> CCS_IN_FLIGHT  (ord=0 decode enqueue, strictly after COPY_READY)
 *        -> CCS_READY      (ord=0 decode fence complete)
 *        -> FREE           (consumer retire; zero leak)
 * ========================================================================= */
typedef enum lkv_engine_ord {
    LKV_ENGINE_CCS  = 0, /* ord=0 Compute Command Streamer */
    LKV_ENGINE_COPY = 1  /* ord=1 Async DMA Copy Engine */
} lkv_engine_ord_t;

typedef enum lkv_ring_slot_state {
    LKV_SLOT_FREE           = 0,
    LKV_SLOT_COPY_IN_FLIGHT = 1,
    LKV_SLOT_COPY_READY     = 2,
    LKV_SLOT_CCS_IN_FLIGHT  = 3,
    LKV_SLOT_CCS_READY      = 4
} lkv_ring_slot_state_t;

typedef struct lkv_ring_slot {
    uint8_t  state; /* lkv_ring_slot_state_t */
    uint8_t  raw_fallback;
    uint16_t slot_id;
    uint32_t tile_id;
    uint64_t generation;
    uint32_t raw_bytes;
    uint32_t packed_bytes;
    uint64_t copy_fence;
    uint64_t ccs_fence;
} lkv_ring_slot_t;

typedef struct lkv_load_ring {
    lkv_ring_slot_t slots[LKV_RING_SLOTS];
    uint32_t        head_copy;     /* next slot index to enqueue ord=1 COPY */
    uint32_t        tail_copy_fin; /* next slot index to complete ord=1 COPY */
    uint32_t        head_ccs;      /* next slot index to enqueue ord=0 CCS */
    uint32_t        tail_ccs_fin;  /* next slot index to complete ord=0 CCS */
    uint32_t        tail_retire;   /* next slot index to retire -> FREE */
    uint32_t        active_count;  /* slots != FREE (0..LKV_RING_SLOTS) */
    uint64_t        next_copy_fence;
    uint64_t        done_copy_fence;
    uint64_t        next_ccs_fence;
    uint64_t        done_ccs_fence;
    uint64_t        copy_enqueues;
    uint64_t        ccs_enqueues;
    uint64_t        tiles_retired;
    uint64_t        overlap_ticks; /* ticks with COPY and CCS concurrently in flight */
    uint64_t        stall_hazards_blocked;
    uint64_t        blocking_stalls;
} lkv_load_ring_t;

void lkv_load_ring_init(lkv_load_ring_t *ring);

/* Enqueues ord=1 COPY load using a committed entry from tbl.
 * Fails closed with LKV_ERR_STALL_HAZARD if store length is not yet flushed. */
int lkv_load_ring_enqueue_copy(lkv_load_ring_t *ring,
                               lkv_store_len_table_t *tbl,
                               uint32_t tile_id,
                               uint64_t expected_generation,
                               uint32_t *slot_out,
                               uint64_t *copy_fence_out);

/* Completes oldest in-flight ord=1 COPY fence in FIFO order. */
int lkv_load_ring_complete_copy(lkv_load_ring_t *ring,
                                uint64_t copy_fence);

/* Enqueues ord=0 CCS decode kernel strictly after COPY_READY. */
int lkv_load_ring_enqueue_ccs(lkv_load_ring_t *ring,
                              uint32_t *slot_out,
                              uint64_t *ccs_fence_out);

/* Completes oldest in-flight ord=0 CCS fence in FIFO order. */
int lkv_load_ring_complete_ccs(lkv_load_ring_t *ring,
                               uint64_t ccs_fence);

/* Retires oldest CCS_READY slot back to FREE (returning tile metadata). */
int lkv_load_ring_retire(lkv_load_ring_t *ring,
                         uint32_t *tile_id_out,
                         uint64_t *generation_out);

/* Records one simulated scheduler tick; increments overlap_ticks iff at least
 * one slot is COPY_IN_FLIGHT while another slot is CCS_IN_FLIGHT. */
void lkv_load_ring_sample_overlap(lkv_load_ring_t *ring);

/* Returns 1 iff all 4 slots are FREE, active_count==0, and fences drained. */
int lkv_load_ring_is_drained(const lkv_load_ring_t *ring);

/* Audits ring index consistency, slot counts, and fence monotonicity. */
int lkv_load_ring_audit(const lkv_load_ring_t *ring);

/* =========================================================================
 * 5. FragPack 128x128 Tile Coordinate/Stride Mapper (Xe2 dpas.8x8)
 * ========================================================================= */
typedef enum lkv_fragpack_mode {
    LKV_FRAGPACK_ROW_8X8     = 0, /* 8x8 blocked row-major (Q/A/C/D tiles) */
    LKV_FRAGPACK_VNNI_8X8    = 1, /* 8x8 blocked VNNI-pair along rows (K/B operand) */
    LKV_FRAGPACK_ROW_8X8_SWZ = 2  /* 8x8 blocked row-major w/ XOR col-block swizzle */
} lkv_fragpack_mode_t;

typedef struct lkv_fragpack_meta {
    uint32_t rows;               /* 128 */
    uint32_t cols;               /* 128 */
    uint32_t block_rows;         /* 8 */
    uint32_t block_cols;         /* 8 */
    uint32_t blocks_per_row;     /* 16 */
    uint32_t blocks_per_col;     /* 16 */
    uint32_t block_elems;        /* 64 */
    uint32_t total_elems;        /* 16384 */
    uint32_t block_stride_elems; /* 64 */
    uint32_t row_blk_stride_elems; /* 1024 */
    uint32_t elem_bytes;         /* 2 (BF16) */
    uint32_t tile_bytes;         /* 32768 */
    uint32_t mode;               /* lkv_fragpack_mode_t */
} lkv_fragpack_meta_t;

typedef struct lkv_fragpack_coord {
    uint32_t linear_idx;      /* [0..16383] */
    uint32_t byte_offset;     /* linear_idx * 2 */
    uint32_t block_row;       /* [0..15] */
    uint32_t block_col;       /* [0..15] (logical) */
    uint32_t phys_block_col;  /* [0..15] (swizzled in SWZ mode) */
    uint32_t block_id;        /* block_row * 16 + phys_block_col */
    uint32_t local_row;       /* [0..7] */
    uint32_t local_col;       /* [0..7] */
    uint32_t vnni_pair_idx;   /* local_row / 2 [0..3] */
    uint32_t vnni_half;       /* local_row & 1 [0..1] */
} lkv_fragpack_coord_t;

int lkv_fragpack_init_meta(lkv_fragpack_mode_t mode,
                           lkv_fragpack_meta_t *meta_out);

/* Maps logical (row, col) in [0..127]x[0..127] to FragPack linear index & dpas.8x8 metadata. */
int lkv_fragpack_map_fwd(lkv_fragpack_mode_t mode,
                         uint32_t row,
                         uint32_t col,
                         lkv_fragpack_coord_t *out);

/* Inverse map: linear index in [0..16383] -> logical (row, col). */
int lkv_fragpack_map_inv(lkv_fragpack_mode_t mode,
                         uint32_t linear_idx,
                         uint32_t *row_out,
                         uint32_t *col_out);

/* Out-of-place tile layout pack/unpack helpers (exact permutation, 0-ULP). */
int lkv_fragpack_pack_tile(lkv_fragpack_mode_t mode,
                           const uint16_t *row_major_in,
                           size_t in_elems,
                           uint16_t *frag_out,
                           size_t out_elems);

int lkv_fragpack_unpack_tile(lkv_fragpack_mode_t mode,
                             const uint16_t *frag_in,
                             size_t in_elems,
                             uint16_t *row_major_out,
                             size_t out_elems);

#ifdef __cplusplus
}
#endif

#endif /* LOOMKV_TILESTREAM_H */
