/* SPDX-License-Identifier: MIT-0 OR Apache-2.0 */
/*
 * Reference packer for xetile16_v0: a bijection on 16-bit halfwords in tiles of 16 rows x 256 columns.
 * C99, also valid C++. Specification: spec/ikc/layouts/xetile16_v0.md
 *
 * Halfwords are moved as byte pairs, so the packed bytes do not depend on host byte order. Data buffers may have any
 * alignment. All arguments are checked before any data or scratch write. Refused: null pointers, an unknown type, a bad
 * shape, short scratch, and ranges that overlap or wrap the address space.
 */
#ifndef IKC_XETILE16_H
#define IKC_XETILE16_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define IKC_XETILE16_Q4_0    UINT32_C(2)
#define IKC_XETILE16_Q2_K    UINT32_C(10)
#define IKC_XETILE16_Q3_K    UINT32_C(11)
#define IKC_XETILE16_Q4_K    UINT32_C(12)
#define IKC_XETILE16_Q6_K    UINT32_C(14)
#define IKC_XETILE16_IQ2_XXS UINT32_C(16)
#define IKC_XETILE16_IQ2_XS  UINT32_C(17)
#define IKC_XETILE16_IQ3_XXS UINT32_C(18)
#define IKC_XETILE16_IQ1_S   UINT32_C(19)
#define IKC_XETILE16_IQ3_S   UINT32_C(21)
#define IKC_XETILE16_IQ2_S   UINT32_C(22)
#define IKC_XETILE16_IQ4_XS  UINT32_C(23)
#define IKC_XETILE16_IQ1_M   UINT32_C(29)
#define IKC_XETILE16_MXFP4   UINT32_C(39)
#define IKC_XETILE16_Q2_0    UINT32_C(42)
#define IKC_XETILE16_MXFP8   UINT32_C(44)

#define IKC_XETILE16_ROWS 16
#define IKC_XETILE16_COLS 256
#define IKC_XETILE16_MAX_K INT32_C(1048576)
#define IKC_XETILE16_MAX_TILE_HW 2112 /* 16 rows x 132 halfwords (MXFP8) */
#define IKC_XETILE16_INVALID SIZE_MAX

typedef struct ikc_xetile16_pos {
    size_t row;
    size_t field;
} ikc_xetile16_pos;

/* Bytes of 256 columns of one row. 0 for an unknown type. */
static inline size_t ikc_xetile16_block_bytes_per_256(uint32_t type) {
    switch (type) {
        case IKC_XETILE16_Q4_0:    return 144; /* eight 18-byte blocks */
        case IKC_XETILE16_Q2_K:    return 84;
        case IKC_XETILE16_Q3_K:    return 110;
        case IKC_XETILE16_Q4_K:    return 144;
        case IKC_XETILE16_Q6_K:    return 210;
        case IKC_XETILE16_IQ2_XXS: return 66;
        case IKC_XETILE16_IQ2_XS:  return 74;
        case IKC_XETILE16_IQ3_XXS: return 98;
        case IKC_XETILE16_IQ1_S:   return 50;
        case IKC_XETILE16_IQ3_S:   return 110;
        case IKC_XETILE16_IQ2_S:   return 82;
        case IKC_XETILE16_IQ4_XS:  return 136;
        case IKC_XETILE16_IQ1_M:   return 56;
        case IKC_XETILE16_MXFP4:   return 136; /* eight 17-byte blocks */
        case IKC_XETILE16_Q2_0:    return 72;  /* four 18-byte blocks */
        case IKC_XETILE16_MXFP8:   return 264; /* eight 33-byte OCP E4M3+E8M0 blocks */
        default:                   return 0;
    }
}

static inline bool ikc_xetile16_supported_type(uint32_t type) {
    return ikc_xetile16_block_bytes_per_256(type) != 0;
}

static inline size_t ikc_xetile16_block_hw(uint32_t type) {
    return ikc_xetile16_block_bytes_per_256(type) / 2;
}

/* 32-bit words in one 16 x 256 tile. */
static inline size_t ikc_xetile16_tile_dw(uint32_t type) {
    return ikc_xetile16_block_hw(type) * 8;
}

/* 32-bit fields per row slice. The other block_hw - 2 * dword_fields halfwords form the tail. */
static inline size_t ikc_xetile16_dword_fields(uint32_t type) {
    switch (type) {
        case IKC_XETILE16_Q4_0:    return 32;
        case IKC_XETILE16_Q2_K:    return 21;
        case IKC_XETILE16_Q3_K:    return 27;
        case IKC_XETILE16_Q4_K:    return 36;
        case IKC_XETILE16_Q6_K:    return 52;
        case IKC_XETILE16_IQ2_XXS: return 16;
        case IKC_XETILE16_IQ2_XS:  return 18;
        case IKC_XETILE16_IQ3_XXS: return 24;
        case IKC_XETILE16_IQ1_S:   return 12;
        case IKC_XETILE16_IQ3_S:   return 27;
        case IKC_XETILE16_IQ2_S:   return 20;
        case IKC_XETILE16_IQ4_XS:  return 33;
        case IKC_XETILE16_IQ1_M:   return 14;
        case IKC_XETILE16_MXFP4:   return 34;
        case IKC_XETILE16_Q2_0:    return 16;
        case IKC_XETILE16_MXFP8:   return 66;
        default:                   return 0;
    }
}

/* First halfword of 32-bit field d within the row slice. IKC_XETILE16_INVALID for an unknown type or d out of range. */
static inline size_t ikc_xetile16_raw_field(uint32_t type, size_t d) {
    if (d >= ikc_xetile16_dword_fields(type)) return IKC_XETILE16_INVALID;
    switch (type) {
        case IKC_XETILE16_Q2_K:
            return d < 16 ? 8 + 2 * d : d < 20 ? 2 * (d - 16) : 40;
        case IKC_XETILE16_Q3_K:
            return d < 16 ? 16 + 2 * d : d < 24 ? 2 * (d - 16) : 48 + 2 * (d - 24);
        case IKC_XETILE16_Q4_K:
            return d < 32 ? 8 + 2 * d : d < 35 ? 2 + 2 * (d - 32) : 0;
        case IKC_XETILE16_IQ3_S:
            return d < 16 ? 1 + 2 * d : d < 24 ? 37 + 2 * (d - 16) : d < 26 ? 33 + 2 * (d - 24) : 53;
        case IKC_XETILE16_IQ2_XXS:
            return d < 8 ? 1 + 4 * d : 3 + 4 * (d - 8);
        case IKC_XETILE16_IQ2_XS:
        case IKC_XETILE16_IQ3_XXS:
        case IKC_XETILE16_IQ1_S:
        case IKC_XETILE16_IQ2_S:
            return 1 + 2 * d;
        case IKC_XETILE16_IQ4_XS:
            return d < 32 ? 4 + 2 * d : 2;
        case IKC_XETILE16_IQ1_M:
        case IKC_XETILE16_MXFP4:
        case IKC_XETILE16_Q6_K:
        case IKC_XETILE16_MXFP8:
            return 2 * d;
        case IKC_XETILE16_Q2_0:
        case IKC_XETILE16_Q4_0:
            return 9 * (d / 4) + 1 + 2 * (d % 4);
        default:
            return IKC_XETILE16_INVALID;
    }
}

/* Row and row-slice halfword that tile halfword i comes from. Both members are IKC_XETILE16_INVALID for an unknown type
 * or i >= 16 * block_hw(type). */
static inline ikc_xetile16_pos ikc_xetile16_raw_pos(uint32_t type, size_t i) {
    const size_t bhw = ikc_xetile16_block_hw(type);
    const size_t body = ikc_xetile16_dword_fields(type) * 32;
    ikc_xetile16_pos p;
    p.row = p.field = IKC_XETILE16_INVALID;
    if (i >= IKC_XETILE16_ROWS * bhw) return p;
    if (i < body) {
        p.row = (i % 32) / 2;
        p.field = ikc_xetile16_raw_field(type, i / 32) + i % 2;
        return p;
    }
    p.row = (i - body) % 16;
    p.field = (i - body) / 16;
    if (type == IKC_XETILE16_Q3_K || type == IKC_XETILE16_Q6_K) p.field = bhw - 1; /* IQ3_S has the same sizes as Q3_K, but its tail is field 0 */
    if (type == IKC_XETILE16_Q2_0 || type == IKC_XETILE16_Q4_0) p.field *= 9;
    return p;
}

/* True when raw_pos hits every (row, field) of the tile exactly once. */
static inline bool ikc_xetile16_bijective(uint32_t type) {
    bool seen[IKC_XETILE16_MAX_TILE_HW];
    const size_t bhw = ikc_xetile16_block_hw(type);
    const size_t n = IKC_XETILE16_ROWS * bhw;
    size_t i;
    if (n == 0 || n > IKC_XETILE16_MAX_TILE_HW) return false;
    memset(seen, 0, sizeof seen);
    for (i = 0; i < n; ++i) {
        const ikc_xetile16_pos p = ikc_xetile16_raw_pos(type, i);
        if (p.row >= IKC_XETILE16_ROWS || p.field >= bhw || seen[p.row * bhw + p.field]) return false;
        seen[p.row * bhw + p.field] = true;
    }
    return true;
}

static inline bool ikc_xetile16_valid_shape(uint32_t type, int32_t N, int32_t K) {
    return ikc_xetile16_supported_type(type) && N > 0 && N % IKC_XETILE16_ROWS == 0 && K > 0 &&
           K % IKC_XETILE16_COLS == 0 && K <= IKC_XETILE16_MAX_K;
}

/* Halfwords in one band of 16 rows, which is the scratch the in-place functions need. 0 for a bad type or K. */
static inline size_t ikc_xetile16_required_scratch_hw(uint32_t type, int32_t K) {
    if (!ikc_xetile16_valid_shape(type, IKC_XETILE16_ROWS, K)) return 0;
    return (size_t)(K / IKC_XETILE16_COLS) * IKC_XETILE16_ROWS * ikc_xetile16_block_hw(type);
}

/* True when [a, a + na) and [b, b + nb) share a byte or either range wraps. */
static inline bool ikc_xetile16_overlap_or_wrap(const void *a, uint64_t na, const void *b, uint64_t nb) {
    const uintptr_t pa = (uintptr_t)a, pb = (uintptr_t)b;
    if (na > (uint64_t)(UINTPTR_MAX - pa) || nb > (uint64_t)(UINTPTR_MAX - pb)) return true;
    if (na == 0 || nb == 0) return false;
    return pa < pb + (uintptr_t)nb && pb < pa + (uintptr_t)na;
}

/* map[i] is the raw-band halfword of halfword i of tile 0. Tile b adds b * block_hw. */
static inline void ikc_xetile16_band_map_(uint32_t type, int32_t K, uint32_t map[IKC_XETILE16_MAX_TILE_HW]) {
    const size_t bhw = ikc_xetile16_block_hw(type);
    const size_t row_hw = (size_t)(K / IKC_XETILE16_COLS) * bhw;
    size_t i;
    for (i = 0; i < IKC_XETILE16_ROWS * bhw; ++i) {
        const ikc_xetile16_pos p = ikc_xetile16_raw_pos(type, i);
        map[i] = (uint32_t)(p.row * row_hw + p.field);
    }
}

/* Unchecked move of one band between two buffers that do not overlap. */
static inline void ikc_xetile16_move_band_(uint32_t type, const uint8_t *src, uint8_t *dst, int32_t K,
                                           const uint32_t map[IKC_XETILE16_MAX_TILE_HW], bool inverse) {
    const size_t bhw = ikc_xetile16_block_hw(type);
    const size_t tile_hw = IKC_XETILE16_ROWS * bhw;
    const size_t tiles = (size_t)(K / IKC_XETILE16_COLS);
    size_t b, i;
    for (b = 0; b < tiles; ++b) {
        for (i = 0; i < tile_hw; ++i) {
            const size_t tiled = b * tile_hw + i;
            const size_t raw = b * bhw + map[i];
            memcpy(dst + 2 * (inverse ? raw : tiled), src + 2 * (inverse ? tiled : raw), 2);
        }
    }
}

static inline bool ikc_xetile16_convert_band_(uint32_t type, const void *src, void *dst, int32_t K, bool inverse) {
    uint32_t map[IKC_XETILE16_MAX_TILE_HW];
    const uint64_t bytes = (uint64_t)ikc_xetile16_required_scratch_hw(type, K) * 2;
    if (!src || !dst || bytes == 0 || ikc_xetile16_overlap_or_wrap(src, bytes, dst, bytes)) return false;
    ikc_xetile16_band_map_(type, K, map);
    ikc_xetile16_move_band_(type, (const uint8_t *)src, (uint8_t *)dst, K, map, inverse);
    return true;
}

/* One band of 16 rows. Each buffer holds 2 * required_scratch_hw(type, K) bytes; they must not overlap. */
static inline bool ikc_xetile16_pack_band_out_of_place(uint32_t type, const void *raw_band, void *packed_band,
                                                       int32_t K) {
    return ikc_xetile16_convert_band_(type, raw_band, packed_band, K, false);
}

static inline bool ikc_xetile16_unpack_band_out_of_place(uint32_t type, const void *packed_band, void *raw_band,
                                                         int32_t K) {
    return ikc_xetile16_convert_band_(type, packed_band, raw_band, K, true);
}

static inline bool ikc_xetile16_convert_inplace_(uint32_t type, void *data, int32_t N, int32_t K, uint16_t *scratch,
                                                 size_t scratch_hw, bool inverse) {
    uint32_t map[IKC_XETILE16_MAX_TILE_HW];
    uint8_t *p = (uint8_t *)data;
    size_t band;
    int32_t n;
    if (!data || !scratch || !ikc_xetile16_valid_shape(type, N, K)) return false;
    band = ikc_xetile16_required_scratch_hw(type, K);
    if (scratch_hw < band || scratch_hw > SIZE_MAX / 2) return false;
    if (ikc_xetile16_overlap_or_wrap(data, (uint64_t)(N / IKC_XETILE16_ROWS) * band * 2, scratch,
                                     (uint64_t)scratch_hw * 2))
        return false;
    ikc_xetile16_band_map_(type, K, map);
    for (n = 0; n < N / IKC_XETILE16_ROWS; ++n, p += band * 2) {
        memcpy(scratch, p, band * 2);
        ikc_xetile16_move_band_(type, (const uint8_t *)scratch, p, K, map, inverse);
    }
    return true;
}

/* data holds N * (K / 256) * block_bytes_per_256(type) bytes. scratch holds scratch_hw >= required_scratch_hw(type, K)
 * halfwords, all of them outside data. The scratch contents are undefined afterwards. */
static inline bool ikc_xetile16_pack_inplace(uint32_t type, void *data, int32_t N, int32_t K, uint16_t *scratch,
                                             size_t scratch_hw) {
    return ikc_xetile16_convert_inplace_(type, data, N, K, scratch, scratch_hw, false);
}

static inline bool ikc_xetile16_unpack_inplace(uint32_t type, void *data, int32_t N, int32_t K, uint16_t *scratch,
                                               size_t scratch_hw) {
    return ikc_xetile16_convert_inplace_(type, data, N, K, scratch, scratch_hw, true);
}

#endif /* IKC_XETILE16_H */
