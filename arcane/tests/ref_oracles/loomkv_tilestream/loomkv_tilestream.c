/* SPDX-License-Identifier: MIT-0 */
/*
 * loomkv_tilestream.c — Pure ISO C99 zero-heap reference implementation for K11:
 *   - LoomKV TileStream lossless BF16 byte-split + 2-level 3-bit SG16 codebook
 *   - Fail-closed framing header (CRC-32C + FNV-1a64 + ABA) & atomic rollback
 *   - Deferred batched store length table & 4-buffer COPY/CCS load-ring machine
 *   - FragPack 128x128 Xe2 dpas.8x8 coordinate/stride mapper
 */
#include "loomkv_tilestream.h"

#include <string.h>

/* =========================================================================
 * Internal Helpers (explicit little-endian, overflow-safe, zero heap)
 * ========================================================================= */
static uint16_t lkv_rd_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t lkv_rd_u32_le(const uint8_t *p) {
    return ((uint32_t)p[0])       |
           ((uint32_t)p[1] << 8)  |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static uint64_t lkv_rd_u64_le(const uint8_t *p) {
    return ((uint64_t)lkv_rd_u32_le(p)) |
           ((uint64_t)lkv_rd_u32_le(p + 4) << 32);
}

static void lkv_wr_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static void lkv_wr_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static void lkv_wr_u64_le(uint8_t *p, uint64_t v) {
    lkv_wr_u32_le(p, (uint32_t)(v & 0xFFFFFFFFu));
    lkv_wr_u32_le(p + 4, (uint32_t)(v >> 32));
}

static uint64_t lkv_align4_u64(uint64_t n) {
    return (n + 3u) & ~((uint64_t)3u);
}

static uint64_t lkv_bits3_bytes_u64(uint32_t sym_count) {
    return (((uint64_t)sym_count * 3u) + 7u) >> 3;
}

static int lkv_shape_to_elems(uint32_t rows, uint32_t cols, uint32_t *elems_out) {
    if (rows == 0u || cols == 0u) {
        return LKV_ERR_INVALID_ARG;
    }
    if (rows > (LKV_MAX_TILE_ELEMS / cols)) {
        return LKV_ERR_OVERFLOW;
    }
    *elems_out = rows * cols;
    return LKV_OK;
}

static int lkv_compressed_payload_len(uint32_t elems,
                                      uint32_t sec_sym_count,
                                      uint32_t raw_hi_count,
                                      uint64_t *lo_off_out,
                                      uint64_t *pri_off_out,
                                      uint64_t *sec_off_out,
                                      uint64_t *raw_off_out,
                                      uint64_t *total_out) {
    uint64_t lo_bytes;
    uint64_t pri_bytes;
    uint64_t sec_bytes;
    uint64_t raw_hi_bytes;
    uint64_t off = 0u;

    if (sec_sym_count > elems || raw_hi_count > sec_sym_count) {
        return LKV_ERR_CORRUPT_STREAM;
    }
    lo_bytes     = lkv_align4_u64((uint64_t)elems);
    pri_bytes    = lkv_align4_u64(lkv_bits3_bytes_u64(elems));
    sec_bytes    = lkv_align4_u64(lkv_bits3_bytes_u64(sec_sym_count));
    raw_hi_bytes = lkv_align4_u64((uint64_t)raw_hi_count);

    if (lo_off_out)  *lo_off_out  = off;
    off += lo_bytes;
    if (pri_off_out) *pri_off_out = off;
    off += pri_bytes;
    if (sec_off_out) *sec_off_out = off;
    off += sec_bytes;
    if (raw_off_out) *raw_off_out = off;
    off += raw_hi_bytes;

    if (off > (uint64_t)(UINT32_MAX - LKV_HEADER_BYTES)) {
        return LKV_ERR_OVERFLOW;
    }
    if (total_out) *total_out = off;
    return LKV_OK;
}

static void lkv_pack_u3(uint8_t *dst, uint32_t sym_idx, uint32_t sym) {
    uint64_t total_bits = (uint64_t)sym_idx * 3u;
    size_t   byte_off   = (size_t)(total_bits >> 3);
    uint32_t bit_off    = (uint32_t)(total_bits & 7u);
    uint32_t v          = sym & 0x7u;

    dst[byte_off] = (uint8_t)(dst[byte_off] | (uint8_t)((v << bit_off) & 0xFFu));
    if (bit_off > 5u) {
        dst[byte_off + 1u] = (uint8_t)(dst[byte_off + 1u] |
                                       (uint8_t)(v >> (8u - bit_off)));
    }
}

static uint32_t lkv_unpack_u3(const uint8_t *src, uint32_t sym_idx) {
    uint64_t total_bits = (uint64_t)sym_idx * 3u;
    size_t   byte_off   = (size_t)(total_bits >> 3);
    uint32_t bit_off    = (uint32_t)(total_bits & 7u);
    uint32_t lo         = (uint32_t)src[byte_off] >> bit_off;
    uint32_t hi         = (bit_off > 5u)
                          ? ((uint32_t)src[byte_off + 1u] << (8u - bit_off))
                          : 0u;
    return (lo | hi) & 0x7u;
}

static int lkv_check_zero_pad(const uint8_t *buf, uint64_t used_len, uint64_t aligned_len) {
    uint64_t i;
    for (i = used_len; i < aligned_len; ++i) {
        if (buf[i] != 0u) {
            return LKV_ERR_CORRUPT_PAD;
        }
    }
    return LKV_OK;
}

static int lkv_check_u3_tail_zero(const uint8_t *buf, uint32_t sym_count) {
    uint64_t used_bytes = lkv_bits3_bytes_u64(sym_count);
    uint32_t used_bits  = (uint32_t)(((uint64_t)sym_count * 3u) & 7u);
    if (used_bytes > 0u && used_bits != 0u) {
        uint8_t mask = (uint8_t)(0xFFu << used_bits);
        if ((buf[used_bytes - 1u] & mask) != 0u) {
            return LKV_ERR_CORRUPT_PAD;
        }
    }
    return LKV_OK;
}

/* =========================================================================
 * Status Strings
 * ========================================================================= */
const char *lkv_status_str(int status) {
    switch (status) {
        case LKV_OK:                   return "LKV_OK";
        case LKV_ERR_INVALID_ARG:      return "LKV_ERR_INVALID_ARG";
        case LKV_ERR_OVERFLOW:         return "LKV_ERR_OVERFLOW";
        case LKV_ERR_BUF_TOO_SMALL:    return "LKV_ERR_BUF_TOO_SMALL";
        case LKV_ERR_BAD_MAGIC:        return "LKV_ERR_BAD_MAGIC";
        case LKV_ERR_BAD_VERSION:      return "LKV_ERR_BAD_VERSION";
        case LKV_ERR_BAD_FLAGS:        return "LKV_ERR_BAD_FLAGS";
        case LKV_ERR_BAD_HEADER_CRC:   return "LKV_ERR_BAD_HEADER_CRC";
        case LKV_ERR_BAD_DIGEST:       return "LKV_ERR_BAD_DIGEST";
        case LKV_ERR_TRUNCATED:        return "LKV_ERR_TRUNCATED";
        case LKV_ERR_TRAILING_BYTES:   return "LKV_ERR_TRAILING_BYTES";
        case LKV_ERR_SHAPE_MISMATCH:   return "LKV_ERR_SHAPE_MISMATCH";
        case LKV_ERR_TILE_ID_MISMATCH: return "LKV_ERR_TILE_ID_MISMATCH";
        case LKV_ERR_ABA_MISMATCH:     return "LKV_ERR_ABA_MISMATCH";
        case LKV_ERR_CODEBOOK_INVALID: return "LKV_ERR_CODEBOOK_INVALID";
        case LKV_ERR_CODEBOOK_MISMATCH:return "LKV_ERR_CODEBOOK_MISMATCH";
        case LKV_ERR_CORRUPT_PAD:      return "LKV_ERR_CORRUPT_PAD";
        case LKV_ERR_CORRUPT_STREAM:   return "LKV_ERR_CORRUPT_STREAM";
        case LKV_ERR_BOUNDS:           return "LKV_ERR_BOUNDS";
        case LKV_ERR_TABLE_FULL:       return "LKV_ERR_TABLE_FULL";
        case LKV_ERR_NOT_FOUND:        return "LKV_ERR_NOT_FOUND";
        case LKV_ERR_STALL_HAZARD:     return "LKV_ERR_STALL_HAZARD";
        case LKV_ERR_RING_FULL:        return "LKV_ERR_RING_FULL";
        case LKV_ERR_RING_EMPTY:       return "LKV_ERR_RING_EMPTY";
        case LKV_ERR_RING_STATE:       return "LKV_ERR_RING_STATE";
        case LKV_ERR_FENCE_ORDER:      return "LKV_ERR_FENCE_ORDER";
        default:                       return "LKV_ERR_UNKNOWN";
    }
}

/* =========================================================================
 * Integrity Primitives & BF16 Helpers
 * ========================================================================= */
uint64_t lkv_fnv1a64(const void *data, size_t len) {
    const uint8_t *p = (const uint8_t *)data;
    uint64_t h = 0xCBF29CE484222325ULL;
    size_t i;

    if (p == NULL && len > 0u) {
        return 0u;
    }
    for (i = 0u; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 0x100000001B3ULL;
    }
    return h;
}

/* Castagnoli CRC-32C (reversed poly 0x82F63B78u), 16-entry nibble table. */
uint32_t lkv_crc32c(const void *data, size_t len) {
    static const uint32_t tbl[16] = {
        0x00000000u, 0x105EC76Fu, 0x20BD8EDEu, 0x30E349B1u,
        0x417B1DBCu, 0x5125DAD3u, 0x61C69362u, 0x7198540Du,
        0x82F63B78u, 0x92A8FC17u, 0xA24BB5A6u, 0xB21572C9u,
        0xC38D26C4u, 0xD3D3E1ABu, 0xE330A81Au, 0xF36E6F75u
    };
    const uint8_t *p = (const uint8_t *)data;
    uint32_t crc = 0xFFFFFFFFu;
    size_t i;

    if (p == NULL && len > 0u) {
        return 0u;
    }
    for (i = 0u; i < len; ++i) {
        crc ^= (uint32_t)p[i];
        crc = tbl[crc & 0x0Fu] ^ (crc >> 4);
        crc = tbl[crc & 0x0Fu] ^ (crc >> 4);
    }
    return crc ^ 0xFFFFFFFFu;
}

uint16_t lkv_fp32_to_bf16_rne(float f) {
    uint32_t u = 0u;
    uint32_t bias;

    memcpy(&u, &f, sizeof(u));
    /* Preserve NaN class (force quiet bit so NaN never rounds to Inf). */
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return (uint16_t)((u >> 16) | 0x0040u);
    }
    bias = 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)((u + bias) >> 16);
}

float lkv_bf16_to_fp32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f = 0.0f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

/* =========================================================================
 * 1. SG16 2-Level 3-Bit Register-Swizzle Codebook (NO SLM LUT)
 * ========================================================================= */
uint8_t lkv_sg16_shuffle_u8(const uint8_t reg[LKV_SG16_LANES], uint32_t lane) {
    uint32_t acc = 0u;
    uint32_t idx = lane & 0xFu;
    uint32_t k;

    /* Pure 16-lane register scan/select: no data-dependent memory indexing. */
    for (k = 0u; k < LKV_SG16_LANES; ++k) {
        uint32_t mask = 0u - (uint32_t)(k == idx);
        acc |= ((uint32_t)reg[k]) & mask;
    }
    return (uint8_t)acc;
}

static void lkv_sg16_encode_hi(const uint8_t reg[LKV_SG16_LANES],
                               uint8_t hi,
                               uint32_t *pri_code_out,
                               uint32_t *sec_code_out,
                               uint32_t *is_sec_out,
                               uint32_t *is_raw_out) {
    uint32_t p_hit = 0u;
    uint32_t p_idx = LKV_ESC_CODE;
    uint32_t s_hit = 0u;
    uint32_t s_idx = LKV_ESC_CODE;
    uint32_t k;

    for (k = 0u; k < LKV_PRI_SYMBOLS; ++k) {
        uint32_t eq = (uint32_t)(reg[k] == hi);
        uint32_t m  = 0u - eq;
        p_idx = (p_idx & ~m) | (k & m);
        p_hit |= eq;
    }
    for (k = 0u; k < LKV_SEC_SYMBOLS; ++k) {
        uint32_t eq = (uint32_t)(reg[8u + k] == hi);
        uint32_t m  = 0u - eq;
        s_idx = (s_idx & ~m) | (k & m);
        s_hit |= eq;
    }

    *pri_code_out = p_idx;
    *sec_code_out = s_idx;
    *is_sec_out   = p_hit ^ 1u;
    *is_raw_out   = (*is_sec_out) & (s_hit ^ 1u);
}

static int lkv_sg16_lut_validate(const uint8_t lut[LKV_SG16_LANES]) {
    uint8_t seen[256];
    uint32_t k;

    if (lut[7] != 0u || lut[15] != 0u) {
        return LKV_ERR_CODEBOOK_INVALID;
    }
    memset(seen, 0, sizeof(seen));
    for (k = 0u; k < LKV_PRI_SYMBOLS; ++k) {
        uint8_t v = lut[k];
        if (seen[v] != 0u) {
            return LKV_ERR_CODEBOOK_INVALID;
        }
        seen[v] = 1u;
    }
    for (k = 0u; k < LKV_SEC_SYMBOLS; ++k) {
        uint8_t v = lut[8u + k];
        if (seen[v] != 0u) {
            return LKV_ERR_CODEBOOK_INVALID;
        }
        seen[v] = 1u;
    }
    return LKV_OK;
}

int lkv_codebook_build(const uint16_t *bf16_samples, size_t count,
                       lkv_codebook_t *cb_out) {
    uint32_t hist[256];
    uint8_t  used[256];
    uint8_t  top14[14];
    size_t   i;
    uint32_t r;

    if (cb_out == NULL || (bf16_samples == NULL && count > 0u)) {
        return LKV_ERR_INVALID_ARG;
    }

    memset(hist, 0, sizeof(hist));
    memset(used, 0, sizeof(used));
    memset(top14, 0, sizeof(top14));

    for (i = 0u; i < count; ++i) {
        uint8_t hi = (uint8_t)(bf16_samples[i] >> 8);
        if (hist[hi] < UINT32_MAX) {
            hist[hi] += 1u;
        }
    }

    /* Deterministic selection: descending frequency, ties broken ascending.
     * Unused slots still pick distinct unused byte values (bijection safe). */
    for (r = 0u; r < 14u; ++r) {
        uint32_t best_b = 0u;
        uint32_t best_c = 0u;
        int      found  = 0;
        uint32_t b;

        for (b = 0u; b < 256u; ++b) {
            if (used[b] != 0u) {
                continue;
            }
            if (!found || hist[b] > best_c) {
                best_b = b;
                best_c = hist[b];
                found  = 1;
            }
        }
        top14[r] = (uint8_t)best_b;
        used[best_b] = 1u;
    }

    cb_out->version = LKV_CB_VERSION;
    memset(cb_out->sg16_lut, 0, sizeof(cb_out->sg16_lut));
    for (r = 0u; r < LKV_PRI_SYMBOLS; ++r) {
        cb_out->sg16_lut[r] = top14[r];
    }
    cb_out->sg16_lut[7] = 0u;
    for (r = 0u; r < LKV_SEC_SYMBOLS; ++r) {
        cb_out->sg16_lut[8u + r] = top14[LKV_PRI_SYMBOLS + r];
    }
    cb_out->sg16_lut[15] = 0u;
    cb_out->digest64 = lkv_fnv1a64(cb_out->sg16_lut, LKV_SG16_LANES);
    return LKV_OK;
}

int lkv_codebook_validate(const lkv_codebook_t *cb) {
    uint64_t expected;
    int rc;

    if (cb == NULL) {
        return LKV_ERR_INVALID_ARG;
    }
    if (cb->version != LKV_CB_VERSION) {
        return LKV_ERR_CODEBOOK_INVALID;
    }
    rc = lkv_sg16_lut_validate(cb->sg16_lut);
    if (rc != LKV_OK) {
        return rc;
    }
    expected = lkv_fnv1a64(cb->sg16_lut, LKV_SG16_LANES);
    if (cb->digest64 != expected) {
        return LKV_ERR_CODEBOOK_INVALID;
    }
    return LKV_OK;
}

/* =========================================================================
 * 2. Fail-Closed Wire Framing Header & TileStream Codec
 * ========================================================================= */
static void lkv_serialize_header(uint8_t out[LKV_HEADER_BYTES],
                                 const lkv_ts_header_t *h) {
    uint32_t crc;

    memset(out, 0, LKV_HEADER_BYTES);
    lkv_wr_u32_le(out + 0,  h->magic);
    lkv_wr_u16_le(out + 4,  h->version);
    out[6] = h->flags;
    out[7] = h->codec_mode;
    lkv_wr_u32_le(out + 8,  h->rows);
    lkv_wr_u32_le(out + 12, h->cols);
    lkv_wr_u32_le(out + 16, h->tile_id);
    lkv_wr_u32_le(out + 20, h->reserved0);
    lkv_wr_u64_le(out + 24, h->generation);
    lkv_wr_u32_le(out + 32, h->raw_bytes);
    lkv_wr_u32_le(out + 36, h->packed_bytes);
    lkv_wr_u32_le(out + 40, h->sec_sym_count);
    lkv_wr_u32_le(out + 44, h->raw_hi_count);
    memcpy(out + 48, h->cb_sg16, LKV_SG16_LANES);
    lkv_wr_u64_le(out + 64, h->payload_digest64);
    lkv_wr_u32_le(out + 72, h->reserved1);
    crc = lkv_crc32c(out, 76u);
    lkv_wr_u32_le(out + 76, crc);
}

size_t lkv_ts_max_encoded_bytes(uint32_t rows, uint32_t cols) {
    uint32_t elems = 0u;
    if (lkv_shape_to_elems(rows, cols, &elems) != LKV_OK) {
        return 0u;
    }
    return (size_t)LKV_HEADER_BYTES + ((size_t)elems * 2u);
}

int lkv_ts_encode(const uint16_t *bf16_in,
                  const lkv_ts_tile_desc_t *desc,
                  const lkv_codebook_t *cb_opt,
                  int force_raw,
                  uint8_t *out_buf,
                  size_t out_cap,
                  size_t *out_len,
                  lkv_ts_encode_stats_t *stats_opt) {
    lkv_codebook_t local_cb;
    const lkv_codebook_t *cb = cb_opt;
    uint32_t elems = 0u;
    uint32_t raw_bytes;
    uint32_t pri_hits = 0u;
    uint32_t sec_sym_count = 0u;
    uint32_t raw_hi_count = 0u;
    uint64_t lo_off = 0u, pri_off = 0u, sec_off = 0u, raw_off = 0u;
    uint64_t comp_payload = 0u;
    uint64_t chosen_payload;
    uint64_t total_wire;
    int      use_raw;
    int      rc;
    uint32_t i;
    uint8_t *payload;
    lkv_ts_header_t hdr;

    if (bf16_in == NULL || desc == NULL || out_buf == NULL || out_len == NULL) {
        return LKV_ERR_INVALID_ARG;
    }
    rc = lkv_shape_to_elems(desc->rows, desc->cols, &elems);
    if (rc != LKV_OK) {
        return rc;
    }
    raw_bytes = elems * 2u;

    if (cb != NULL) {
        rc = lkv_codebook_validate(cb);
        if (rc != LKV_OK) {
            return rc;
        }
    } else {
        rc = lkv_codebook_build(bf16_in, (size_t)elems, &local_cb);
        if (rc != LKV_OK) {
            return rc;
        }
        cb = &local_cb;
    }

    if (!force_raw) {
        /* Pass 1: pure read-only count using branchless SG16 lookup. */
        for (i = 0u; i < elems; ++i) {
            uint8_t  hi = (uint8_t)(bf16_in[i] >> 8);
            uint32_t p_code = 0u, s_code = 0u, is_sec = 0u, is_raw = 0u;
            lkv_sg16_encode_hi(cb->sg16_lut, hi, &p_code, &s_code, &is_sec, &is_raw);
            pri_hits      += (is_sec ^ 1u);
            sec_sym_count += is_sec;
            raw_hi_count  += is_raw;
        }
        rc = lkv_compressed_payload_len(elems, sec_sym_count, raw_hi_count,
                                        &lo_off, &pri_off, &sec_off, &raw_off,
                                        &comp_payload);
        if (rc != LKV_OK) {
            return rc;
        }
        use_raw = (comp_payload >= (uint64_t)raw_bytes) ? 1 : 0;
    } else {
        use_raw = 1;
    }

    chosen_payload = use_raw ? (uint64_t)raw_bytes : comp_payload;
    total_wire     = (uint64_t)LKV_HEADER_BYTES + chosen_payload;
    if (total_wire > (uint64_t)UINT32_MAX) {
        return LKV_ERR_OVERFLOW;
    }
    if (out_cap < (size_t)total_wire) {
        return LKV_ERR_BUF_TOO_SMALL;
    }

    /* Pass 2: capacity verified; write payload then header. */
    payload = out_buf + LKV_HEADER_BYTES;
    if (use_raw) {
        sec_sym_count = 0u;
        raw_hi_count  = 0u;
        pri_hits      = 0u;
        for (i = 0u; i < elems; ++i) {
            lkv_wr_u16_le(payload + ((size_t)i * 2u), bf16_in[i]);
        }
    } else {
        uint8_t *lo_ptr  = payload + (size_t)lo_off;
        uint8_t *pri_ptr = payload + (size_t)pri_off;
        uint8_t *sec_ptr = payload + (size_t)sec_off;
        uint8_t *raw_ptr = payload + (size_t)raw_off;
        uint32_t sec_pos = 0u;
        uint32_t raw_pos = 0u;

        /* Zero entire payload region so all alignment & bit-tail pads are 0. */
        memset(payload, 0, (size_t)chosen_payload);

        for (i = 0u; i < elems; ++i) {
            uint16_t w  = bf16_in[i];
            uint8_t  lo = (uint8_t)(w & 0xFFu);
            uint8_t  hi = (uint8_t)(w >> 8);
            uint32_t p_code = 0u, s_code = 0u, is_sec = 0u, is_raw = 0u;

            lkv_sg16_encode_hi(cb->sg16_lut, hi, &p_code, &s_code, &is_sec, &is_raw);
            lo_ptr[i] = lo;
            lkv_pack_u3(pri_ptr, i, p_code);
            if (is_sec != 0u) {
                lkv_pack_u3(sec_ptr, sec_pos, s_code);
                sec_pos += 1u;
            }
            if (is_raw != 0u) {
                raw_ptr[raw_pos] = hi;
                raw_pos += 1u;
            }
        }
        /* Sanity check against Pass 1 (cannot differ with valid codebook). */
        if (sec_pos != sec_sym_count || raw_pos != raw_hi_count) {
            return LKV_ERR_CORRUPT_STREAM;
        }
    }

    memset(&hdr, 0, sizeof(hdr));
    hdr.magic            = LKV_TS_MAGIC;
    hdr.version          = (uint16_t)LKV_TS_VERSION;
    hdr.flags            = use_raw ? (uint8_t)LKV_FLAG_RAW_FALLBACK : 0u;
    hdr.codec_mode       = use_raw ? (uint8_t)LKV_MODE_RAW_BF16 : (uint8_t)LKV_MODE_BYTE_SPLIT_3BIT;
    hdr.rows             = desc->rows;
    hdr.cols             = desc->cols;
    hdr.tile_id          = desc->tile_id;
    hdr.reserved0        = 0u;
    hdr.generation       = desc->generation;
    hdr.raw_bytes        = raw_bytes;
    hdr.packed_bytes     = (uint32_t)total_wire;
    hdr.sec_sym_count    = sec_sym_count;
    hdr.raw_hi_count     = raw_hi_count;
    memcpy(hdr.cb_sg16, cb->sg16_lut, LKV_SG16_LANES);
    hdr.payload_digest64 = lkv_fnv1a64(payload, (size_t)chosen_payload);
    hdr.reserved1        = 0u;
    lkv_serialize_header(out_buf, &hdr);
    hdr.header_crc32c    = lkv_rd_u32_le(out_buf + 76);

    *out_len = (size_t)total_wire;
    if (stats_opt != NULL) {
        stats_opt->raw_bytes         = raw_bytes;
        stats_opt->packed_bytes      = (uint32_t)total_wire;
        stats_opt->payload_bytes     = (uint32_t)chosen_payload;
        stats_opt->pri_hits          = pri_hits;
        stats_opt->sec_hits          = use_raw ? 0u : (sec_sym_count - raw_hi_count);
        stats_opt->raw_hi_escapes    = raw_hi_count;
        stats_opt->used_raw_fallback = (uint8_t)use_raw;
    }
    return LKV_OK;
}

int lkv_ts_inspect_header(const uint8_t *in_buf,
                          size_t in_len,
                          const lkv_ts_expected_t *expected_opt,
                          lkv_ts_header_t *hdr_out) {
    lkv_ts_header_t h;
    uint32_t computed_crc;
    uint32_t elems = 0u;
    uint64_t expected_payload = 0u;
    int rc;

    if (in_buf == NULL || hdr_out == NULL) {
        return LKV_ERR_INVALID_ARG;
    }
    if (in_len < (size_t)LKV_HEADER_BYTES) {
        return LKV_ERR_TRUNCATED;
    }

    memset(&h, 0, sizeof(h));
    h.magic            = lkv_rd_u32_le(in_buf + 0);
    h.version          = lkv_rd_u16_le(in_buf + 4);
    h.flags            = in_buf[6];
    h.codec_mode       = in_buf[7];
    h.rows             = lkv_rd_u32_le(in_buf + 8);
    h.cols             = lkv_rd_u32_le(in_buf + 12);
    h.tile_id          = lkv_rd_u32_le(in_buf + 16);
    h.reserved0        = lkv_rd_u32_le(in_buf + 20);
    h.generation       = lkv_rd_u64_le(in_buf + 24);
    h.raw_bytes        = lkv_rd_u32_le(in_buf + 32);
    h.packed_bytes     = lkv_rd_u32_le(in_buf + 36);
    h.sec_sym_count    = lkv_rd_u32_le(in_buf + 40);
    h.raw_hi_count     = lkv_rd_u32_le(in_buf + 44);
    memcpy(h.cb_sg16, in_buf + 48, LKV_SG16_LANES);
    h.payload_digest64 = lkv_rd_u64_le(in_buf + 64);
    h.reserved1        = lkv_rd_u32_le(in_buf + 72);
    h.header_crc32c    = lkv_rd_u32_le(in_buf + 76);

    /* Explicit magic/version checks first for crisp diagnostics. */
    if (h.magic != LKV_TS_MAGIC) {
        return LKV_ERR_BAD_MAGIC;
    }
    if (h.version != (uint16_t)LKV_TS_VERSION) {
        return LKV_ERR_BAD_VERSION;
    }
    computed_crc = lkv_crc32c(in_buf, 76u);
    if (h.header_crc32c != computed_crc) {
        return LKV_ERR_BAD_HEADER_CRC;
    }
    if (h.reserved0 != 0u || h.reserved1 != 0u ||
        (h.flags & (uint8_t)~LKV_FLAG_KNOWN_MASK) != 0u) {
        return LKV_ERR_BAD_FLAGS;
    }

    rc = lkv_shape_to_elems(h.rows, h.cols, &elems);
    if (rc != LKV_OK) {
        return rc;
    }
    if (h.raw_bytes != elems * 2u || h.packed_bytes < LKV_HEADER_BYTES) {
        return LKV_ERR_CORRUPT_STREAM;
    }

    rc = lkv_sg16_lut_validate(h.cb_sg16);
    if (rc != LKV_OK) {
        return rc;
    }

    if (h.codec_mode == (uint8_t)LKV_MODE_RAW_BF16) {
        if ((h.flags & LKV_FLAG_RAW_FALLBACK) == 0u ||
            h.sec_sym_count != 0u || h.raw_hi_count != 0u) {
            return LKV_ERR_BAD_FLAGS;
        }
        expected_payload = (uint64_t)h.raw_bytes;
    } else if (h.codec_mode == (uint8_t)LKV_MODE_BYTE_SPLIT_3BIT) {
        if ((h.flags & LKV_FLAG_RAW_FALLBACK) != 0u) {
            return LKV_ERR_BAD_FLAGS;
        }
        rc = lkv_compressed_payload_len(elems, h.sec_sym_count, h.raw_hi_count,
                                        NULL, NULL, NULL, NULL, &expected_payload);
        if (rc != LKV_OK) {
            return rc;
        }
        if (expected_payload >= (uint64_t)h.raw_bytes) {
            return LKV_ERR_CORRUPT_STREAM;
        }
    } else {
        return LKV_ERR_BAD_FLAGS;
    }

    if ((uint64_t)h.packed_bytes != (uint64_t)LKV_HEADER_BYTES + expected_payload) {
        return LKV_ERR_CORRUPT_STREAM;
    }

    if (expected_opt != NULL) {
        if (expected_opt->check_shape &&
            (h.rows != expected_opt->rows || h.cols != expected_opt->cols)) {
            return LKV_ERR_SHAPE_MISMATCH;
        }
        if (expected_opt->check_tile_id && h.tile_id != expected_opt->tile_id) {
            return LKV_ERR_TILE_ID_MISMATCH;
        }
        if (expected_opt->check_generation && h.generation != expected_opt->generation) {
            return LKV_ERR_ABA_MISMATCH;
        }
        if (expected_opt->check_codebook) {
            if (expected_opt->codebook == NULL) {
                return LKV_ERR_INVALID_ARG;
            }
            rc = lkv_codebook_validate(expected_opt->codebook);
            if (rc != LKV_OK) {
                return rc;
            }
            if (memcmp(h.cb_sg16, expected_opt->codebook->sg16_lut,
                       LKV_SG16_LANES) != 0 ||
                lkv_fnv1a64(h.cb_sg16, LKV_SG16_LANES) !=
                    expected_opt->codebook->digest64) {
                return LKV_ERR_CODEBOOK_MISMATCH;
            }
        }
    }

    *hdr_out = h;
    return LKV_OK;
}

int lkv_ts_decode(const uint8_t *in_buf,
                  size_t in_len,
                  const lkv_ts_expected_t *expected_opt,
                  uint16_t *bf16_out,
                  size_t out_cap_elems,
                  lkv_ts_header_t *hdr_out_opt) {
    lkv_ts_header_t hdr;
    uint32_t elems;
    size_t   payload_len;
    const uint8_t *payload;
    uint64_t digest;
    int      rc;
    uint32_t i;

    if (in_buf == NULL || bf16_out == NULL) {
        return LKV_ERR_INVALID_ARG;
    }

    rc = lkv_ts_inspect_header(in_buf, in_len, expected_opt, &hdr);
    if (rc != LKV_OK) {
        return rc;
    }
    if (in_len < (size_t)hdr.packed_bytes) {
        return LKV_ERR_TRUNCATED;
    }
    if (in_len > (size_t)hdr.packed_bytes) {
        return LKV_ERR_TRAILING_BYTES;
    }

    elems = hdr.raw_bytes / 2u;
    if (out_cap_elems < (size_t)elems) {
        return LKV_ERR_BUF_TOO_SMALL;
    }

    payload     = in_buf + LKV_HEADER_BYTES;
    payload_len = (size_t)(hdr.packed_bytes - LKV_HEADER_BYTES);
    digest      = lkv_fnv1a64(payload, payload_len);
    if (digest != hdr.payload_digest64) {
        return LKV_ERR_BAD_DIGEST;
    }

    if (hdr.codec_mode == (uint8_t)LKV_MODE_RAW_BF16) {
        /* All checks passed; commit verbatim BF16 stream. */
        for (i = 0u; i < elems; ++i) {
            bf16_out[i] = lkv_rd_u16_le(payload + ((size_t)i * 2u));
        }
    } else {
        uint64_t lo_off = 0u, pri_off = 0u, sec_off = 0u, raw_off = 0u;
        uint64_t comp_len = 0u;
        uint64_t lo_used  = (uint64_t)elems;
        uint64_t pri_used = lkv_bits3_bytes_u64(elems);
        uint64_t sec_used = lkv_bits3_bytes_u64(hdr.sec_sym_count);
        uint64_t raw_used = (uint64_t)hdr.raw_hi_count;
        const uint8_t *lo_ptr;
        const uint8_t *pri_ptr;
        const uint8_t *sec_ptr;
        const uint8_t *raw_ptr;
        uint32_t pri_esc = 0u;
        uint32_t sec_esc = 0u;
        uint32_t sec_cur = 0u;
        uint32_t raw_cur = 0u;

        rc = lkv_compressed_payload_len(elems, hdr.sec_sym_count, hdr.raw_hi_count,
                                        &lo_off, &pri_off, &sec_off, &raw_off,
                                        &comp_len);
        if (rc != LKV_OK || comp_len != (uint64_t)payload_len) {
            return LKV_ERR_CORRUPT_STREAM;
        }

        lo_ptr  = payload + (size_t)lo_off;
        pri_ptr = payload + (size_t)pri_off;
        sec_ptr = payload + (size_t)sec_off;
        raw_ptr = payload + (size_t)raw_off;

        /* Verify all 4-byte alignment pads and 3-bit tail bits are zero. */
        if (lkv_check_zero_pad(lo_ptr,  lo_used,  lkv_align4_u64(lo_used))  != LKV_OK ||
            lkv_check_zero_pad(pri_ptr, pri_used, lkv_align4_u64(pri_used)) != LKV_OK ||
            lkv_check_zero_pad(sec_ptr, sec_used, lkv_align4_u64(sec_used)) != LKV_OK ||
            lkv_check_zero_pad(raw_ptr, raw_used, lkv_align4_u64(raw_used)) != LKV_OK ||
            lkv_check_u3_tail_zero(pri_ptr, elems) != LKV_OK ||
            lkv_check_u3_tail_zero(sec_ptr, hdr.sec_sym_count) != LKV_OK) {
            return LKV_ERR_CORRUPT_PAD;
        }

        /* Read-only pre-pass verifying exact escape counts (atomic rollback). */
        for (i = 0u; i < elems; ++i) {
            pri_esc += (uint32_t)(lkv_unpack_u3(pri_ptr, i) == LKV_ESC_CODE);
        }
        if (pri_esc != hdr.sec_sym_count) {
            return LKV_ERR_CORRUPT_STREAM;
        }
        for (i = 0u; i < hdr.sec_sym_count; ++i) {
            sec_esc += (uint32_t)(lkv_unpack_u3(sec_ptr, i) == LKV_ESC_CODE);
        }
        if (sec_esc != hdr.raw_hi_count) {
            return LKV_ERR_CORRUPT_STREAM;
        }

        /* Commit decoded BF16 tile via branchless SG16 register shuffle (NO SLM). */
        for (i = 0u; i < elems; ++i) {
            uint32_t p      = lkv_unpack_u3(pri_ptr, i);
            uint32_t is_sec = (uint32_t)(p == LKV_ESC_CODE);
            uint32_t s_cand = (sec_cur < hdr.sec_sym_count)
                              ? lkv_unpack_u3(sec_ptr, sec_cur)
                              : 0u;
            uint32_t is_raw = is_sec & (uint32_t)(s_cand == LKV_ESC_CODE);
            uint32_t r_cand = (raw_cur < hdr.raw_hi_count)
                              ? (uint32_t)raw_ptr[raw_cur]
                              : 0u;
            uint32_t pri_v  = (uint32_t)lkv_sg16_shuffle_u8(hdr.cb_sg16, p);
            uint32_t sec_v  = (uint32_t)lkv_sg16_shuffle_u8(hdr.cb_sg16, 8u + s_cand);
            uint32_t m_sec  = 0u - is_sec;
            uint32_t m_raw  = 0u - is_raw;
            uint32_t hi_v   = pri_v;

            hi_v = (hi_v & ~m_sec) | (sec_v & m_sec);
            hi_v = (hi_v & ~m_raw) | (r_cand & m_raw);
            sec_cur += is_sec;
            raw_cur += is_raw;

            bf16_out[i] = (uint16_t)(((hi_v & 0xFFu) << 8) | (uint32_t)lo_ptr[i]);
        }
    }

    if (hdr_out_opt != NULL) {
        *hdr_out_opt = hdr;
    }
    return LKV_OK;
}

/* =========================================================================
 * 3. Deferred Batched Store Length Table
 * ========================================================================= */
void lkv_store_table_init(lkv_store_len_table_t *tbl) {
    if (tbl == NULL) {
        return;
    }
    memset(tbl, 0, sizeof(*tbl));
    tbl->current_batch_id = 1u;
}

int lkv_store_table_record_pending(lkv_store_len_table_t *tbl,
                                   uint32_t tile_id,
                                   uint64_t generation,
                                   uint32_t raw_bytes,
                                   uint32_t packed_bytes,
                                   uint32_t sec_sym_count,
                                   uint32_t raw_hi_count,
                                   uint8_t  raw_fallback,
                                   uint32_t *slot_out) {
    uint32_t i;
    uint32_t free_slot = LKV_LEN_TABLE_CAP;

    if (tbl == NULL || raw_bytes == 0u || packed_bytes < LKV_HEADER_BYTES ||
        (uint64_t)packed_bytes > (uint64_t)raw_bytes + (uint64_t)LKV_HEADER_BYTES) {
        return LKV_ERR_INVALID_ARG;
    }

    /* Check duplicate live tile_id and locate first EMPTY slot. */
    for (i = 0u; i < LKV_LEN_TABLE_CAP; ++i) {
        lkv_len_entry_t *e = &tbl->entries[i];
        if ((e->state == (uint8_t)LKV_LEN_PENDING ||
             e->state == (uint8_t)LKV_LEN_COMMITTED) &&
            e->tile_id == tile_id) {
            return LKV_ERR_INVALID_ARG;
        }
        if (e->state == (uint8_t)LKV_LEN_EMPTY && free_slot == LKV_LEN_TABLE_CAP) {
            free_slot = i;
        }
    }
    if (free_slot == LKV_LEN_TABLE_CAP) {
        return LKV_ERR_TABLE_FULL;
    }

    memset(&tbl->entries[free_slot], 0, sizeof(tbl->entries[free_slot]));
    tbl->entries[free_slot].tile_id        = tile_id;
    tbl->entries[free_slot].generation     = generation;
    tbl->entries[free_slot].raw_bytes      = raw_bytes;
    tbl->entries[free_slot].packed_bytes   = packed_bytes;
    tbl->entries[free_slot].sec_sym_count  = sec_sym_count;
    tbl->entries[free_slot].raw_hi_count   = raw_hi_count;
    tbl->entries[free_slot].store_batch_id = tbl->current_batch_id;
    tbl->entries[free_slot].raw_fallback   = raw_fallback ? 1u : 0u;
    tbl->entries[free_slot].state          = (uint8_t)LKV_LEN_PENDING;

    tbl->count         += 1u;
    tbl->pending_count += 1u;

    if (slot_out != NULL) {
        *slot_out = free_slot;
    }
    return LKV_OK;
}

int lkv_store_table_flush_batch(lkv_store_len_table_t *tbl,
                                uint32_t *flushed_count_out) {
    uint32_t i;
    uint32_t flushed = 0u;

    if (tbl == NULL) {
        return LKV_ERR_INVALID_ARG;
    }
    for (i = 0u; i < LKV_LEN_TABLE_CAP; ++i) {
        lkv_len_entry_t *e = &tbl->entries[i];
        if (e->state == (uint8_t)LKV_LEN_PENDING) {
            e->state = (uint8_t)LKV_LEN_COMMITTED;
            tbl->pending_count      -= 1u;
            tbl->committed_count    += 1u;
            tbl->total_raw_bytes    += (uint64_t)e->raw_bytes;
            tbl->total_packed_bytes += (uint64_t)e->packed_bytes;
            flushed += 1u;
        }
    }
    if (flushed > 0u) {
        tbl->readback_fences  += 1u; /* exactly 1 batched fence for all flushed tiles */
        tbl->batches_flushed  += 1u;
        tbl->current_batch_id += 1u;
    }
    if (flushed_count_out != NULL) {
        *flushed_count_out = flushed;
    }
    return LKV_OK;
}

static int lkv_store_find_live(const lkv_store_len_table_t *tbl,
                               uint32_t tile_id,
                               uint32_t *idx_out) {
    uint32_t i;
    for (i = 0u; i < LKV_LEN_TABLE_CAP; ++i) {
        uint8_t st = tbl->entries[i].state;
        if ((st == (uint8_t)LKV_LEN_PENDING ||
             st == (uint8_t)LKV_LEN_COMMITTED) &&
            tbl->entries[i].tile_id == tile_id) {
            *idx_out = i;
            return LKV_OK;
        }
    }
    return LKV_ERR_NOT_FOUND;
}

int lkv_store_table_query_committed(lkv_store_len_table_t *tbl,
                                    uint32_t tile_id,
                                    uint64_t expected_generation,
                                    lkv_len_entry_t *entry_out) {
    uint32_t idx = 0u;
    int rc;
    const lkv_len_entry_t *e;

    if (tbl == NULL || entry_out == NULL) {
        return LKV_ERR_INVALID_ARG;
    }
    rc = lkv_store_find_live(tbl, tile_id, &idx);
    if (rc != LKV_OK) {
        return rc;
    }
    e = &tbl->entries[idx];
    if (e->generation != expected_generation) {
        return LKV_ERR_ABA_MISMATCH;
    }
    if (e->state == (uint8_t)LKV_LEN_PENDING) {
        tbl->stall_hazards_blocked += 1u;
        return LKV_ERR_STALL_HAZARD;
    }
    *entry_out = *e;
    return LKV_OK;
}

int lkv_store_table_mark_consumed(lkv_store_len_table_t *tbl,
                                  uint32_t tile_id,
                                  uint64_t expected_generation) {
    uint32_t idx = 0u;
    int rc;
    lkv_len_entry_t *e;

    if (tbl == NULL) {
        return LKV_ERR_INVALID_ARG;
    }
    rc = lkv_store_find_live(tbl, tile_id, &idx);
    if (rc != LKV_OK) {
        return rc;
    }
    e = &tbl->entries[idx];
    if (e->generation != expected_generation) {
        return LKV_ERR_ABA_MISMATCH;
    }
    if (e->state == (uint8_t)LKV_LEN_PENDING) {
        tbl->stall_hazards_blocked += 1u;
        return LKV_ERR_STALL_HAZARD;
    }
    e->state = (uint8_t)LKV_LEN_CONSUMED;
    tbl->committed_count -= 1u;
    return LKV_OK;
}

uint32_t lkv_store_table_reclaim_consumed(lkv_store_len_table_t *tbl) {
    uint32_t i;
    uint32_t reclaimed = 0u;

    if (tbl == NULL) {
        return 0u;
    }
    for (i = 0u; i < LKV_LEN_TABLE_CAP; ++i) {
        if (tbl->entries[i].state == (uint8_t)LKV_LEN_CONSUMED) {
            memset(&tbl->entries[i], 0, sizeof(tbl->entries[i]));
            tbl->count -= 1u;
            reclaimed  += 1u;
        }
    }
    return reclaimed;
}

/* =========================================================================
 * 4. 4-Buffer Load-Ring State Machine (ord=1 COPY / ord=0 CCS)
 * ========================================================================= */
void lkv_load_ring_init(lkv_load_ring_t *ring) {
    uint32_t i;
    if (ring == NULL) {
        return;
    }
    memset(ring, 0, sizeof(*ring));
    for (i = 0u; i < LKV_RING_SLOTS; ++i) {
        ring->slots[i].slot_id = (uint16_t)i;
        ring->slots[i].state   = (uint8_t)LKV_SLOT_FREE;
    }
    ring->next_copy_fence = 1u;
    ring->next_ccs_fence  = 1u;
}

int lkv_load_ring_enqueue_copy(lkv_load_ring_t *ring,
                               lkv_store_len_table_t *tbl,
                               uint32_t tile_id,
                               uint64_t expected_generation,
                               uint32_t *slot_out,
                               uint64_t *copy_fence_out) {
    lkv_len_entry_t entry;
    lkv_ring_slot_t *s;
    uint32_t idx;
    uint64_t fence;
    int rc;

    if (ring == NULL || tbl == NULL) {
        return LKV_ERR_INVALID_ARG;
    }
    if (ring->active_count >= LKV_RING_SLOTS) {
        return LKV_ERR_RING_FULL;
    }
    idx = ring->head_copy;
    if (idx >= LKV_RING_SLOTS) {
        return LKV_ERR_RING_STATE;
    }
    s = &ring->slots[idx];
    if (s->state != (uint8_t)LKV_SLOT_FREE) {
        return LKV_ERR_RING_FULL;
    }

    /* Fail closed if length entry is PENDING (prevents Store->Load stall) or stale ABA. */
    rc = lkv_store_table_query_committed(tbl, tile_id, expected_generation, &entry);
    if (rc != LKV_OK) {
        if (rc == LKV_ERR_STALL_HAZARD) {
            ring->stall_hazards_blocked += 1u;
        }
        return rc;
    }
    rc = lkv_store_table_mark_consumed(tbl, tile_id, expected_generation);
    if (rc != LKV_OK) {
        return rc;
    }

    fence = ring->next_copy_fence;
    ring->next_copy_fence += 1u;

    s->state        = (uint8_t)LKV_SLOT_COPY_IN_FLIGHT;
    s->raw_fallback = entry.raw_fallback;
    s->tile_id      = entry.tile_id;
    s->generation   = entry.generation;
    s->raw_bytes    = entry.raw_bytes;
    s->packed_bytes = entry.packed_bytes;
    s->copy_fence   = fence;
    s->ccs_fence    = 0u;

    ring->head_copy     = (idx + 1u) % LKV_RING_SLOTS;
    ring->active_count += 1u;
    ring->copy_enqueues += 1u;

    if (slot_out != NULL) {
        *slot_out = idx;
    }
    if (copy_fence_out != NULL) {
        *copy_fence_out = fence;
    }
    return LKV_OK;
}

int lkv_load_ring_complete_copy(lkv_load_ring_t *ring, uint64_t copy_fence) {
    lkv_ring_slot_t *s;

    if (ring == NULL || copy_fence == 0u) {
        return LKV_ERR_INVALID_ARG;
    }
    s = &ring->slots[ring->tail_copy_fin];
    if (s->state != (uint8_t)LKV_SLOT_COPY_IN_FLIGHT) {
        return LKV_ERR_RING_STATE;
    }
    if (s->copy_fence != copy_fence || copy_fence != ring->done_copy_fence + 1u) {
        return LKV_ERR_FENCE_ORDER;
    }

    s->state = (uint8_t)LKV_SLOT_COPY_READY;
    ring->done_copy_fence = copy_fence;
    ring->tail_copy_fin   = (ring->tail_copy_fin + 1u) % LKV_RING_SLOTS;
    return LKV_OK;
}

int lkv_load_ring_enqueue_ccs(lkv_load_ring_t *ring,
                              uint32_t *slot_out,
                              uint64_t *ccs_fence_out) {
    lkv_ring_slot_t *s;
    uint32_t idx;
    uint64_t fence;

    if (ring == NULL) {
        return LKV_ERR_INVALID_ARG;
    }
    idx = ring->head_ccs;
    s = &ring->slots[idx];
    if (s->state != (uint8_t)LKV_SLOT_COPY_READY) {
        return LKV_ERR_RING_STATE;
    }

    fence = ring->next_ccs_fence;
    ring->next_ccs_fence += 1u;

    s->state     = (uint8_t)LKV_SLOT_CCS_IN_FLIGHT;
    s->ccs_fence = fence;

    ring->head_ccs     = (idx + 1u) % LKV_RING_SLOTS;
    ring->ccs_enqueues += 1u;

    if (slot_out != NULL) {
        *slot_out = idx;
    }
    if (ccs_fence_out != NULL) {
        *ccs_fence_out = fence;
    }
    return LKV_OK;
}

int lkv_load_ring_complete_ccs(lkv_load_ring_t *ring, uint64_t ccs_fence) {
    lkv_ring_slot_t *s;

    if (ring == NULL || ccs_fence == 0u) {
        return LKV_ERR_INVALID_ARG;
    }
    s = &ring->slots[ring->tail_ccs_fin];
    if (s->state != (uint8_t)LKV_SLOT_CCS_IN_FLIGHT) {
        return LKV_ERR_RING_STATE;
    }
    if (s->ccs_fence != ccs_fence || ccs_fence != ring->done_ccs_fence + 1u) {
        return LKV_ERR_FENCE_ORDER;
    }

    s->state = (uint8_t)LKV_SLOT_CCS_READY;
    ring->done_ccs_fence = ccs_fence;
    ring->tail_ccs_fin   = (ring->tail_ccs_fin + 1u) % LKV_RING_SLOTS;
    return LKV_OK;
}

int lkv_load_ring_retire(lkv_load_ring_t *ring,
                         uint32_t *tile_id_out,
                         uint64_t *generation_out) {
    lkv_ring_slot_t *s;
    uint16_t saved_id;

    if (ring == NULL) {
        return LKV_ERR_INVALID_ARG;
    }
    if (ring->active_count == 0u) {
        return LKV_ERR_RING_EMPTY;
    }
    s = &ring->slots[ring->tail_retire];
    if (s->state != (uint8_t)LKV_SLOT_CCS_READY) {
        return LKV_ERR_RING_STATE;
    }

    if (tile_id_out != NULL) {
        *tile_id_out = s->tile_id;
    }
    if (generation_out != NULL) {
        *generation_out = s->generation;
    }

    saved_id = s->slot_id;
    memset(s, 0, sizeof(*s));
    s->slot_id = saved_id;
    s->state   = (uint8_t)LKV_SLOT_FREE;

    ring->tail_retire   = (ring->tail_retire + 1u) % LKV_RING_SLOTS;
    ring->active_count -= 1u;
    ring->tiles_retired += 1u;
    return LKV_OK;
}

void lkv_load_ring_sample_overlap(lkv_load_ring_t *ring) {
    uint32_t i;
    int has_copy = 0;
    int has_ccs  = 0;

    if (ring == NULL) {
        return;
    }
    for (i = 0u; i < LKV_RING_SLOTS; ++i) {
        if (ring->slots[i].state == (uint8_t)LKV_SLOT_COPY_IN_FLIGHT) {
            has_copy = 1;
        } else if (ring->slots[i].state == (uint8_t)LKV_SLOT_CCS_IN_FLIGHT) {
            has_ccs = 1;
        }
    }
    if (has_copy && has_ccs) {
        ring->overlap_ticks += 1u;
    }
}

int lkv_load_ring_is_drained(const lkv_load_ring_t *ring) {
    uint32_t i;
    if (ring == NULL) {
        return 0;
    }
    if (ring->active_count != 0u) {
        return 0;
    }
    if (ring->done_copy_fence + 1u != ring->next_copy_fence ||
        ring->done_ccs_fence + 1u != ring->next_ccs_fence) {
        return 0;
    }
    for (i = 0u; i < LKV_RING_SLOTS; ++i) {
        if (ring->slots[i].state != (uint8_t)LKV_SLOT_FREE) {
            return 0;
        }
    }
    return 1;
}

int lkv_load_ring_audit(const lkv_load_ring_t *ring) {
    uint32_t n_ccs_ready   = 0u;
    uint32_t n_ccs_flight  = 0u;
    uint32_t n_copy_ready  = 0u;
    uint32_t n_copy_flight = 0u;
    uint32_t n_free        = 0u;
    uint32_t k;
    uint32_t expected_idx;

    if (ring == NULL) {
        return LKV_ERR_INVALID_ARG;
    }
    if (ring->active_count > LKV_RING_SLOTS ||
        ring->head_copy >= LKV_RING_SLOTS ||
        ring->tail_copy_fin >= LKV_RING_SLOTS ||
        ring->head_ccs >= LKV_RING_SLOTS ||
        ring->tail_ccs_fin >= LKV_RING_SLOTS ||
        ring->tail_retire >= LKV_RING_SLOTS) {
        return LKV_ERR_RING_STATE;
    }
    if (ring->done_copy_fence >= ring->next_copy_fence ||
        ring->done_ccs_fence >= ring->next_ccs_fence) {
        return LKV_ERR_FENCE_ORDER;
    }

    for (k = 0u; k < LKV_RING_SLOTS; ++k) {
        uint8_t st = ring->slots[k].state;
        if (ring->slots[k].slot_id != (uint16_t)k) {
            return LKV_ERR_RING_STATE;
        }
        switch (st) {
            case LKV_SLOT_FREE:           n_free        += 1u; break;
            case LKV_SLOT_COPY_IN_FLIGHT: n_copy_flight += 1u; break;
            case LKV_SLOT_COPY_READY:     n_copy_ready  += 1u; break;
            case LKV_SLOT_CCS_IN_FLIGHT:  n_ccs_flight  += 1u; break;
            case LKV_SLOT_CCS_READY:      n_ccs_ready   += 1u; break;
            default:                      return LKV_ERR_RING_STATE;
        }
    }

    if (n_free + ring->active_count != LKV_RING_SLOTS) {
        return LKV_ERR_RING_STATE;
    }

    /* Check FIFO phase ordering walking forward from tail_retire. */
    for (k = 0u; k < LKV_RING_SLOTS; ++k) {
        uint32_t idx = (ring->tail_retire + k) % LKV_RING_SLOTS;
        uint8_t  expected_st;
        if (k < n_ccs_ready) {
            expected_st = (uint8_t)LKV_SLOT_CCS_READY;
        } else if (k < n_ccs_ready + n_ccs_flight) {
            expected_st = (uint8_t)LKV_SLOT_CCS_IN_FLIGHT;
        } else if (k < n_ccs_ready + n_ccs_flight + n_copy_ready) {
            expected_st = (uint8_t)LKV_SLOT_COPY_READY;
        } else if (k < ring->active_count) {
            expected_st = (uint8_t)LKV_SLOT_COPY_IN_FLIGHT;
        } else {
            expected_st = (uint8_t)LKV_SLOT_FREE;
        }
        if (ring->slots[idx].state != expected_st) {
            return LKV_ERR_RING_STATE;
        }
    }

    expected_idx = (ring->tail_retire + n_ccs_ready) % LKV_RING_SLOTS;
    if (ring->tail_ccs_fin != expected_idx) {
        return LKV_ERR_RING_STATE;
    }
    expected_idx = (ring->tail_ccs_fin + n_ccs_flight) % LKV_RING_SLOTS;
    if (ring->head_ccs != expected_idx) {
        return LKV_ERR_RING_STATE;
    }
    expected_idx = (ring->head_ccs + n_copy_ready) % LKV_RING_SLOTS;
    if (ring->tail_copy_fin != expected_idx) {
        return LKV_ERR_RING_STATE;
    }
    expected_idx = (ring->tail_copy_fin + n_copy_flight) % LKV_RING_SLOTS;
    if (ring->head_copy != expected_idx) {
        return LKV_ERR_RING_STATE;
    }
    return LKV_OK;
}

/* =========================================================================
 * 5. FragPack 128x128 Tile Coordinate/Stride Mapper (Xe2 dpas.8x8)
 * ========================================================================= */
static int lkv_fragpack_mode_valid(lkv_fragpack_mode_t mode) {
    return (mode == LKV_FRAGPACK_ROW_8X8 ||
            mode == LKV_FRAGPACK_VNNI_8X8 ||
            mode == LKV_FRAGPACK_ROW_8X8_SWZ);
}

int lkv_fragpack_init_meta(lkv_fragpack_mode_t mode,
                           lkv_fragpack_meta_t *meta_out) {
    if (meta_out == NULL || !lkv_fragpack_mode_valid(mode)) {
        return LKV_ERR_INVALID_ARG;
    }
    meta_out->rows                 = LKV_FRAGPACK_DIM;
    meta_out->cols                 = LKV_FRAGPACK_DIM;
    meta_out->block_rows           = LKV_FRAGPACK_BLK_DIM;
    meta_out->block_cols           = LKV_FRAGPACK_BLK_DIM;
    meta_out->blocks_per_row       = LKV_FRAGPACK_BLOCKS_AXIS;
    meta_out->blocks_per_col       = LKV_FRAGPACK_BLOCKS_AXIS;
    meta_out->block_elems          = LKV_FRAGPACK_BLK_ELEMS;
    meta_out->total_elems          = LKV_FRAGPACK_ELEMS;
    meta_out->block_stride_elems   = LKV_FRAGPACK_BLK_ELEMS;
    meta_out->row_blk_stride_elems = LKV_FRAGPACK_BLOCKS_AXIS * LKV_FRAGPACK_BLK_ELEMS;
    meta_out->elem_bytes           = 2u;
    meta_out->tile_bytes           = LKV_FRAGPACK_RAW_BYTES;
    meta_out->mode                 = (uint32_t)mode;
    return LKV_OK;
}

int lkv_fragpack_map_fwd(lkv_fragpack_mode_t mode,
                         uint32_t row,
                         uint32_t col,
                         lkv_fragpack_coord_t *out) {
    uint32_t br, bc, pbc, lr, lc, blk_id, in_blk;
    uint32_t vnni_pair, vnni_half;

    if (out == NULL || !lkv_fragpack_mode_valid(mode)) {
        return LKV_ERR_INVALID_ARG;
    }
    if (row >= LKV_FRAGPACK_DIM || col >= LKV_FRAGPACK_DIM) {
        return LKV_ERR_BOUNDS;
    }

    br = row >> 3;
    bc = col >> 3;
    lr = row & 7u;
    lc = col & 7u;
    vnni_pair = lr >> 1;
    vnni_half = lr & 1u;

    pbc    = (mode == LKV_FRAGPACK_ROW_8X8_SWZ) ? (bc ^ br) : bc;
    blk_id = (br * LKV_FRAGPACK_BLOCKS_AXIS) + pbc;

    if (mode == LKV_FRAGPACK_VNNI_8X8) {
        /* 2 BF16 rows packed into contiguous 32-bit VNNI pairs per column:
         * in_blk = vnni_pair * 16 + lc * 2 + vnni_half */
        in_blk = (vnni_pair * 16u) + (lc * 2u) + vnni_half;
    } else {
        in_blk = (lr * LKV_FRAGPACK_BLK_DIM) + lc;
    }

    out->linear_idx     = (blk_id * LKV_FRAGPACK_BLK_ELEMS) + in_blk;
    out->byte_offset    = out->linear_idx * 2u;
    out->block_row      = br;
    out->block_col      = bc;
    out->phys_block_col = pbc;
    out->block_id       = blk_id;
    out->local_row      = lr;
    out->local_col      = lc;
    out->vnni_pair_idx  = vnni_pair;
    out->vnni_half      = vnni_half;
    return LKV_OK;
}

int lkv_fragpack_map_inv(lkv_fragpack_mode_t mode,
                         uint32_t linear_idx,
                         uint32_t *row_out,
                         uint32_t *col_out) {
    uint32_t blk_id, in_blk, br, pbc, bc, lr, lc;

    if (row_out == NULL || col_out == NULL || !lkv_fragpack_mode_valid(mode)) {
        return LKV_ERR_INVALID_ARG;
    }
    if (linear_idx >= LKV_FRAGPACK_ELEMS) {
        return LKV_ERR_BOUNDS;
    }

    blk_id = linear_idx >> 6;
    in_blk = linear_idx & 63u;
    br     = blk_id >> 4;
    pbc    = blk_id & 15u;
    bc     = (mode == LKV_FRAGPACK_ROW_8X8_SWZ) ? (pbc ^ br) : pbc;

    if (mode == LKV_FRAGPACK_VNNI_8X8) {
        uint32_t vnni_pair = in_blk >> 4;
        uint32_t rem       = in_blk & 15u;
        uint32_t vnni_half = rem & 1u;
        lc = rem >> 1;
        lr = (vnni_pair << 1) | vnni_half;
    } else {
        lr = in_blk >> 3;
        lc = in_blk & 7u;
    }

    *row_out = (br << 3) | lr;
    *col_out = (bc << 3) | lc;
    return LKV_OK;
}

int lkv_fragpack_pack_tile(lkv_fragpack_mode_t mode,
                           const uint16_t *row_major_in,
                           size_t in_elems,
                           uint16_t *frag_out,
                           size_t out_elems) {
    uint32_t r, c;

    if (row_major_in == NULL || frag_out == NULL || !lkv_fragpack_mode_valid(mode)) {
        return LKV_ERR_INVALID_ARG;
    }
    if (in_elems < LKV_FRAGPACK_ELEMS || out_elems < LKV_FRAGPACK_ELEMS) {
        return LKV_ERR_BUF_TOO_SMALL;
    }
    for (r = 0u; r < LKV_FRAGPACK_DIM; ++r) {
        for (c = 0u; c < LKV_FRAGPACK_DIM; ++c) {
            lkv_fragpack_coord_t coord;
            int rc = lkv_fragpack_map_fwd(mode, r, c, &coord);
            if (rc != LKV_OK) {
                return rc;
            }
            frag_out[coord.linear_idx] = row_major_in[(r * LKV_FRAGPACK_DIM) + c];
        }
    }
    return LKV_OK;
}

int lkv_fragpack_unpack_tile(lkv_fragpack_mode_t mode,
                             const uint16_t *frag_in,
                             size_t in_elems,
                             uint16_t *row_major_out,
                             size_t out_elems) {
    uint32_t idx;

    if (frag_in == NULL || row_major_out == NULL || !lkv_fragpack_mode_valid(mode)) {
        return LKV_ERR_INVALID_ARG;
    }
    if (in_elems < LKV_FRAGPACK_ELEMS || out_elems < LKV_FRAGPACK_ELEMS) {
        return LKV_ERR_BUF_TOO_SMALL;
    }
    for (idx = 0u; idx < LKV_FRAGPACK_ELEMS; ++idx) {
        uint32_t r = 0u, c = 0u;
        int rc = lkv_fragpack_map_inv(mode, idx, &r, &c);
        if (rc != LKV_OK) {
            return rc;
        }
        row_major_out[(r * LKV_FRAGPACK_DIM) + c] = frag_in[idx];
    }
    return LKV_OK;
}
