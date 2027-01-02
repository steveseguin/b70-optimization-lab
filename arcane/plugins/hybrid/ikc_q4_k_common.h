/*
 * ikc_q4_k_common.h — shared GGML Q4_K super-block (block_q4_K) layout helpers
 * for the Hybrid ABI plugins and live tests.
 *
 * Pure C99 and C++ compatible; depends only on <stddef.h>, <stdint.h>, <string.h>.
 * Each 256-element super-block is 144 bytes, little-endian, matching GGML
 * block_q4_K and IKC_XETILE16_Q4_K block size:
 *   bytes  [0..1]  : uint16_t FP16 d (super-scale)
 *   bytes  [2..3]  : uint16_t FP16 dmin (super-min)
 *   bytes  [4..15] : uint8_t scales[12] (packed 6-bit scales/mins for 8 groups)
 *   bytes [16..143]: uint8_t qs[128] (packed 4-bit unsigned codes)
 */
#ifndef IKC_Q4_K_COMMON_H
#define IKC_Q4_K_COMMON_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define IKC_Q4_K_BLOCK_ELEMS 256u
#define IKC_Q4_K_BLOCK_BYTES 144u
#define IKC_Q4_K_SUBBLOCK_ELEMS 32u
#define IKC_Q4_K_MAX_K 32768u

/* IEEE-754 binary16 (uint16 bits) -> binary32 float: normals, subnormals,
 * signed zero, +-Inf and quiet NaN (payload preserved, quieted). */
static inline float ikc_q4_k_fp16_to_fp32(uint16_t h) {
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

static inline int ikc_q4_k_shape_valid(uint32_t n, uint32_t k) {
    return n > 0u && k > 0u && (k % IKC_Q4_K_BLOCK_ELEMS) == 0u &&
           n <= IKC_Q4_K_MAX_K && k <= IKC_Q4_K_MAX_K;
}

/* Overflow-checked n * (k / 256) * 144 byte size. On failure *out_bytes = 0. */
static inline int ikc_q4_k_layer_bytes(uint32_t n, uint32_t k, size_t *out_bytes) {
    size_t rows, blocks;
    if (!out_bytes) return 0;
    *out_bytes = 0;
    if (!ikc_q4_k_shape_valid(n, k)) return 0;
    rows = (size_t)n;
    blocks = (size_t)(k / IKC_Q4_K_BLOCK_ELEMS);
    if (rows > SIZE_MAX / blocks) return 0;
    rows *= blocks;
    if (rows > SIZE_MAX / (size_t)IKC_Q4_K_BLOCK_BYTES) return 0;
    *out_bytes = rows * (size_t)IKC_Q4_K_BLOCK_BYTES;
    return 1;
}

static inline void ikc_q4_k_get_scale_min(const uint8_t sc[12], uint32_t g,
                                         uint32_t *scale_out, uint32_t *min_out) {
    uint32_t scale = 0, min = 0;
    if (g < 8u) {
        if (g < 4u) {
            scale = sc[g] & 63u;
            min = sc[g + 4u] & 63u;
        } else {
            scale = (sc[g + 4u] & 15u) | ((sc[g - 4u] >> 6) << 4);
            min = (sc[g + 4u] >> 4) | ((sc[g] >> 6) << 4);
        }
    }
    if (scale_out) *scale_out = scale;
    if (min_out) *min_out = min;
}

/* Dequantize element col_in_block in [0, 255] of one 144-byte super-block. */
static inline float ikc_q4_k_dequant_elem(const uint8_t *blk144, uint32_t col_in_block) {
    uint32_t d_bits, dmin_bits, g, l, scale, min, q;
    float d_f, dmin_f;
    if (!blk144 || col_in_block >= IKC_Q4_K_BLOCK_ELEMS) return 0.0f;
    d_bits = (uint32_t)blk144[0] | ((uint32_t)blk144[1] << 8);
    dmin_bits = (uint32_t)blk144[2] | ((uint32_t)blk144[3] << 8);
    d_f = ikc_q4_k_fp16_to_fp32((uint16_t)d_bits);
    dmin_f = ikc_q4_k_fp16_to_fp32((uint16_t)dmin_bits);
    ikc_q4_k_get_scale_min(blk144 + 4, col_in_block / IKC_Q4_K_SUBBLOCK_ELEMS, &scale, &min);
    g = col_in_block / IKC_Q4_K_SUBBLOCK_ELEMS;
    l = col_in_block % IKC_Q4_K_SUBBLOCK_ELEMS;
    q = ((uint32_t)blk144[16u + (g / 2u) * 32u + l] >> (4u * (g & 1u))) & 15u;
    return (d_f * (float)scale) * (float)q - (dmin_f * (float)min);
}

static inline uint32_t ikc_q4_k_prng32_(uint32_t *state) {
    uint32_t z = (*state += 0x9E3779B9u);
    z = (z ^ (z >> 16)) * 0x85EBCA6Bu;
    z = (z ^ (z >> 13)) * 0xC2B2AE35u;
    return z ^ (z >> 16);
}

/* Fill one row of `hidden` Q4_K elements ((hidden/256) super-blocks, i.e.
 * (hidden/256)*144 bytes at dst) deterministically from layer_idx, hidden, seed.
 * Weights use small normal positive FP16 d (0x0B00..0x0D80 ~ 0.00012..0.00034) and
 * dmin (0x0800..0x0B00 ~ 0.00006..0.00012) with 6-bit scales/mins in [1..63]/[0..63]
 * whose packed high-bit encodings (g >= 4) are always exercised (nonzero), and
 * 4-bit qs nibbles in [0..15]. Small d/dmin keep 8-layer activation gain modest
 * (no overflow or underflow). */
static inline int ikc_q4_k_fill_layer(uint8_t *dst, uint32_t layer_idx,
                                     uint32_t hidden, uint32_t seed) {
    static const uint16_t d_choices[6] = {
        0x0B00u, 0x0B80u, 0x0C00u, 0x0C80u, 0x0D00u, 0x0D80u
    };
    static const uint16_t dmin_choices[4] = {
        0x0800u, 0x0900u, 0x0A00u, 0x0B00u
    };
    uint32_t state, b, blocks;
    if (!dst || !ikc_q4_k_shape_valid(1u, hidden)) return 0;
    state = (layer_idx * 0x9E3779B9u) ^ (hidden * 0x85EBCA6Bu) ^
            (seed * 0xC2B2AE35u) ^ 0x51ED270Bu;
    blocks = hidden / IKC_Q4_K_BLOCK_ELEMS;
    for (b = 0; b < blocks; ++b) {
        uint8_t *blk = dst + (size_t)b * IKC_Q4_K_BLOCK_BYTES;
        uint8_t *sc = blk + 4;
        uint8_t *qs = blk + 16;
        uint16_t d, dmin;
        uint32_t r, s[8], m[8], g;
        r = ikc_q4_k_prng32_(&state);
        d = d_choices[r % 6u];
        dmin = dmin_choices[(r >> 8) % 4u];
        blk[0] = (uint8_t)(d & 0xFFu);
        blk[1] = (uint8_t)(d >> 8);
        blk[2] = (uint8_t)(dmin & 0xFFu);
        blk[3] = (uint8_t)(dmin >> 8);
        for (g = 0; g < 4u; ++g) {
            s[g] = 1u + (ikc_q4_k_prng32_(&state) % 63u);          /* 1..63 */
            s[g + 4u] = 16u + (ikc_q4_k_prng32_(&state) % 48u);    /* 16..63 (high bits set) */
            m[g] = ikc_q4_k_prng32_(&state) % 64u;                  /* 0..63 */
            m[g + 4u] = 16u + (ikc_q4_k_prng32_(&state) % 48u);    /* 16..63 (high bits set) */
        }
        for (g = 0; g < 4u; ++g) {
            sc[g] = (uint8_t)((s[g] & 63u) | ((s[g + 4u] >> 4) << 6));
            sc[g + 4u] = (uint8_t)((m[g] & 63u) | (((m[g + 4u] >> 4) & 3u) << 6));
            sc[g + 8u] = (uint8_t)((s[g + 4u] & 15u) | ((m[g + 4u] & 15u) << 4));
        }
        for (g = 0; g < (IKC_Q4_K_BLOCK_BYTES - 16u); ++g)
            qs[g] = (uint8_t)(ikc_q4_k_prng32_(&state) & 0xFFu);
    }
    return 1;
}

#endif /* IKC_Q4_K_COMMON_H */
