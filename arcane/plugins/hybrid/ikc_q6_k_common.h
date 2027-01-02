/*
 * ikc_q6_k_common.h — shared GGML Q6_K super-block (block_q6_K) layout helpers
 * for the Hybrid ABI plugins and live tests.
 *
 * Pure C99 and C++ compatible; depends only on <stddef.h>, <stdint.h>, <string.h>.
 * Each 256-element super-block is 210 bytes, little-endian, matching GGML
 * block_q6_K and IKC_XETILE16_Q6_K (= 14) element count:
 *   bytes  [0..127] : uint8_t ql[128] (low 4 bits of 6-bit codes)
 *   bytes  [128..191]: uint8_t qh[64] (high 2 bits of 6-bit codes)
 *   bytes  [192..207]: int8_t scales[16] (signed 8-bit scales)
 *   bytes  [208..209]: uint16_t d (little-endian IEEE-754 FP16 super-scale)
 *
 * Dequantization matches GGML dequantize_row_q6_K four-quadrant mapping and
 * produces w = d_f32 * (float)(int8_t)scale * (float)(q6 - 32).
 */
#ifndef IKC_Q6_K_COMMON_H
#define IKC_Q6_K_COMMON_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define IKC_Q6_K_BLOCK_ELEMS 256u
#define IKC_Q6_K_BLOCK_BYTES 210u
#define IKC_Q6_K_MAX_K 32768u

/* IEEE-754 binary16 (uint16 bits) -> binary32 float: normals, subnormals,
 * signed zero, +-Inf and quiet NaN (payload preserved, quieted). */
static inline float ikc_q6_k_fp16_to_fp32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t bits;
    float out;
    if (e == 0u) {
        if (m == 0u) {
            bits = s;
        } else {
            int shift = 0;
            while ((m & 0x400u) == 0u) { m <<= 1; ++shift; }
            m &= 0x3FFu;
            bits = s | ((uint32_t)(127 - 14 - shift) << 23) | (m << 13);
        }
    } else if (e == 31u) {
        bits = s | 0x7F800000u | (m << 13);
        if (m) bits |= 0x00400000u;
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline int ikc_q6_k_shape_valid(uint32_t n, uint32_t k) {
    return n > 0u && k > 0u && (k % IKC_Q6_K_BLOCK_ELEMS) == 0u &&
           n <= IKC_Q6_K_MAX_K && k <= IKC_Q6_K_MAX_K;
}

/* Overflow-checked n * (k / 256) * 210 byte size. On failure *out_bytes = 0. */
static inline int ikc_q6_k_layer_bytes(uint32_t n, uint32_t k, size_t *out_bytes) {
    size_t rows, blocks;
    if (!out_bytes) return 0;
    *out_bytes = 0;
    if (!ikc_q6_k_shape_valid(n, k)) return 0;
    rows = (size_t)n;
    blocks = (size_t)(k / IKC_Q6_K_BLOCK_ELEMS);
    if (rows > SIZE_MAX / blocks) return 0;
    rows *= blocks;
    if (rows > SIZE_MAX / (size_t)IKC_Q6_K_BLOCK_BYTES) return 0;
    *out_bytes = rows * (size_t)IKC_Q6_K_BLOCK_BYTES;
    return 1;
}

/* Dequantize element col_in_block in [0, 255] of one 210-byte super-block. */
static inline float ikc_q6_k_dequant_elem(const uint8_t *blk210, uint32_t col_in_block) {
    uint32_t half, sub, l, is, ql_base, qh_base, q6, dh;
    size_t sc_idx;
    float d_f;
    int32_t q, scale;
    const int8_t *sc;
    if (!blk210 || col_in_block >= IKC_Q6_K_BLOCK_ELEMS) return 0.0f;
    dh = (uint32_t)blk210[208] | ((uint32_t)blk210[209] << 8);
    d_f = ikc_q6_k_fp16_to_fp32((uint16_t)dh);
    half = col_in_block >> 7;          /* n / 128 in {0, 1} */
    sub = (col_in_block >> 5) & 3u;    /* q1..q4 within the half */
    l = col_in_block & 31u;
    is = l >> 4;
    ql_base = 64u * half + ((sub & 1u) ? (l + 32u) : l);
    qh_base = 128u + 32u * half + l;
    if (sub == 0u) {
        q6 = ((uint32_t)blk210[ql_base] & 15u) | ((((uint32_t)blk210[qh_base] >> 0) & 3u) << 4);
        sc_idx = (size_t)(8u * half + is + 0u);
    } else if (sub == 1u) {
        q6 = ((uint32_t)blk210[ql_base] & 15u) | ((((uint32_t)blk210[qh_base] >> 2) & 3u) << 4);
        sc_idx = (size_t)(8u * half + is + 2u);
    } else if (sub == 2u) {
        q6 = ((uint32_t)blk210[ql_base] >> 4) | ((((uint32_t)blk210[qh_base] >> 4) & 3u) << 4);
        sc_idx = (size_t)(8u * half + is + 4u);
    } else {
        q6 = ((uint32_t)blk210[ql_base] >> 4) | ((((uint32_t)blk210[qh_base] >> 6) & 3u) << 4);
        sc_idx = (size_t)(8u * half + is + 6u);
    }
    sc = (const int8_t *)(blk210 + 192u);
    scale = (int32_t)sc[sc_idx];
    q = (int32_t)q6 - 32;
    return (d_f * (float)scale) * (float)q;
}

static inline uint32_t ikc_q6_k_prng32_(uint32_t *state) {
    uint32_t z = (*state += 0x9E3779B9u);
    z = (z ^ (z >> 16)) * 0x85EBCA6Bu;
    z = (z ^ (z >> 13)) * 0xC2B2AE35u;
    return z ^ (z >> 16);
}

/* Fill one row of `k_cols` Q6_K elements ((k_cols/256) super-blocks, i.e.
 * (k_cols/256)*210 bytes at dst) deterministically from layer_idx, k_cols, seed.
 * d is a small normal positive FP16 in ~6.1e-5..7.6e-5 so a Q6_K projection on
 * unit-RMS input has std ~0.55..0.65; scales are non-zero int8 in [-64..64]
 * with mixed signs, and ql/qh are pseudo-random across all four quadrants. */
static inline int ikc_q6_k_fill_row(uint8_t *dst, uint32_t layer_idx,
                                    uint32_t k_cols, uint32_t seed) {
    static const uint16_t d_choices[6] = {
        0x0400u, 0x0430u, 0x0460u, 0x0490u, 0x04C0u, 0x04F0u
    };
    uint32_t state, b, blocks, i;
    if (!dst || !ikc_q6_k_shape_valid(1u, k_cols)) return 0;
    state = (layer_idx * 0x9E3779B9u) ^ (k_cols * 0x85EBCA6Bu) ^
            (seed * 0xC2B2AE35u) ^ 0x6D2B79F5u;
    blocks = k_cols / IKC_Q6_K_BLOCK_ELEMS;
    for (b = 0; b < blocks; ++b) {
        uint8_t *blk = dst + (size_t)b * IKC_Q6_K_BLOCK_BYTES;
        uint16_t d;
        for (i = 0; i < 128u; ++i)
            blk[i] = (uint8_t)(ikc_q6_k_prng32_(&state) & 0xFFu);
        for (i = 0; i < 64u; ++i)
            blk[128u + i] = (uint8_t)(ikc_q6_k_prng32_(&state) & 0xFFu);
        for (i = 0; i < 16u; ++i) {
            uint32_t r = ikc_q6_k_prng32_(&state);
            int32_t mag = (int32_t)(r % 64u) + 1; /* 1..64 */
            if ((r >> 16) & 1u) mag = -mag;
            blk[192u + i] = (uint8_t)(int8_t)mag;
        }
        d = d_choices[ikc_q6_k_prng32_(&state) % 6u];
        blk[208] = (uint8_t)(d & 0xFFu);
        blk[209] = (uint8_t)(d >> 8);
    }
    return 1;
}

#endif /* IKC_Q6_K_COMMON_H */
