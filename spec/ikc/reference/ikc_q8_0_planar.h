/* SPDX-License-Identifier: MIT-0 OR Apache-2.0 */
/*
 * Reference packer for ikc:layout/q8_0-planar@1 (alias q8_0_planar_v0). C99, also valid C++.
 * Specification: spec/ikc/layouts/q8_0_planar_v1.md
 *
 *   raw     [N][K/32] blocks of 34 bytes, row-major: 2-byte FP16 scale d, then 32 int8 codes qs
 *   packed  [N][K] codes at offset 0, then [N][K/32] scales at offset N * K
 *
 * Every function returns 1 on success and 0 on failure. All arguments are checked before any data buffer is written.
 * Refused: null pointers, a bad shape, size overflow, short scratch, and ranges that overlap or wrap the address space.
 * Buffers may have any alignment. Bytes are only copied, so NaN payloads, -0.0 and subnormal scales keep their bits.
 */
#ifndef IKC_Q8_0_PLANAR_H
#define IKC_Q8_0_PLANAR_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define IKC_Q8_0_PLANAR_BLOCK_ELEMS 32
#define IKC_Q8_0_PLANAR_SCALE_BYTES 2
#define IKC_Q8_0_PLANAR_BLOCK_BYTES 34
#define IKC_Q8_0_PLANAR_K_MULTIPLE 64

static inline int ikc_q8_0_planar_shape_valid(int32_t N, int32_t K) {
    return N > 0 && K > 0 && K % IKC_Q8_0_PLANAR_K_MULTIPLE == 0;
}

/* N * (K / 32) * bytes_per_block. On failure *out is 0. */
static inline int ikc_q8_0_planar_size_(int32_t N, int32_t K, size_t bytes_per_block, size_t *out) {
    size_t rows, cols;
    if (!out) return 0;
    *out = 0;
    if (!ikc_q8_0_planar_shape_valid(N, K)) return 0;
    rows = (size_t)N;
    cols = (size_t)K / IKC_Q8_0_PLANAR_BLOCK_ELEMS;
    if (rows > SIZE_MAX / cols || rows * cols > SIZE_MAX / bytes_per_block) return 0;
    *out = rows * cols * bytes_per_block;
    return 1;
}

/* Size of the packed buffer, and of the raw one. */
static inline int ikc_q8_0_planar_packed_bytes(int32_t N, int32_t K, size_t *out) {
    return ikc_q8_0_planar_size_(N, K, IKC_Q8_0_PLANAR_BLOCK_BYTES, out);
}

/* Size of the code plane, and the offset of the scale plane. */
static inline int ikc_q8_0_planar_qs_plane_bytes(int32_t N, int32_t K, size_t *out) {
    return ikc_q8_0_planar_size_(N, K, IKC_Q8_0_PLANAR_BLOCK_ELEMS, out);
}

static inline int ikc_q8_0_planar_scale_plane_bytes(int32_t N, int32_t K, size_t *out) {
    return ikc_q8_0_planar_size_(N, K, IKC_Q8_0_PLANAR_SCALE_BYTES, out);
}

/* Scratch for the in-place functions: N * K / 16 bytes. */
static inline int ikc_q8_0_planar_inplace_scratch_bytes(int32_t N, int32_t K, size_t *out) {
    return ikc_q8_0_planar_scale_plane_bytes(N, K, out);
}

/* 1 when [a, a + na) and [b, b + nb) share a byte or either range wraps. An empty range shares no byte. */
static inline int ikc_q8_0_planar_overlap_or_wrap(const void *a, size_t na, const void *b, size_t nb) {
    const uintptr_t pa = (uintptr_t)a, pb = (uintptr_t)b;
    if (na == 0 || nb == 0) return 0;
    if (na > UINTPTR_MAX - pa || nb > UINTPTR_MAX - pb) return 1;
    return pa < pb + nb && pb < pa + na;
}

/* raw and packed each hold packed_bytes(N, K) bytes and must not overlap. */
static inline int ikc_q8_0_planar_pack(const uint8_t *raw, uint8_t *packed, int32_t N, int32_t K) {
    size_t total, qs, b;
    if (!raw || !packed || !ikc_q8_0_planar_packed_bytes(N, K, &total) ||
        !ikc_q8_0_planar_qs_plane_bytes(N, K, &qs) || ikc_q8_0_planar_overlap_or_wrap(raw, total, packed, total))
        return 0;
    for (b = 0; b < total / IKC_Q8_0_PLANAR_BLOCK_BYTES; ++b) {
        const uint8_t *block = raw + b * IKC_Q8_0_PLANAR_BLOCK_BYTES;
        memcpy(packed + qs + b * IKC_Q8_0_PLANAR_SCALE_BYTES, block, IKC_Q8_0_PLANAR_SCALE_BYTES);
        memcpy(packed + b * IKC_Q8_0_PLANAR_BLOCK_ELEMS, block + IKC_Q8_0_PLANAR_SCALE_BYTES,
               IKC_Q8_0_PLANAR_BLOCK_ELEMS);
    }
    return 1;
}

static inline int ikc_q8_0_planar_unpack(const uint8_t *packed, uint8_t *raw, int32_t N, int32_t K) {
    size_t total, qs, b;
    if (!packed || !raw || !ikc_q8_0_planar_packed_bytes(N, K, &total) ||
        !ikc_q8_0_planar_qs_plane_bytes(N, K, &qs) || ikc_q8_0_planar_overlap_or_wrap(packed, total, raw, total))
        return 0;
    for (b = 0; b < total / IKC_Q8_0_PLANAR_BLOCK_BYTES; ++b) {
        uint8_t *block = raw + b * IKC_Q8_0_PLANAR_BLOCK_BYTES;
        memcpy(block, packed + qs + b * IKC_Q8_0_PLANAR_SCALE_BYTES, IKC_Q8_0_PLANAR_SCALE_BYTES);
        memcpy(block + IKC_Q8_0_PLANAR_SCALE_BYTES, packed + b * IKC_Q8_0_PLANAR_BLOCK_ELEMS,
               IKC_Q8_0_PLANAR_BLOCK_ELEMS);
    }
    return 1;
}

/* data holds packed_bytes(N, K) bytes. scratch holds scratch_bytes >= inplace_scratch_bytes(N, K) bytes, all of them
 * outside data. The scratch contents are undefined afterwards. */
static inline int ikc_q8_0_planar_pack_inplace(uint8_t *data, uint8_t *scratch, size_t scratch_bytes, int32_t N,
                                               int32_t K) {
    size_t total, qs, scales, b;
    if (!data || !scratch || !ikc_q8_0_planar_packed_bytes(N, K, &total) ||
        !ikc_q8_0_planar_qs_plane_bytes(N, K, &qs) || !ikc_q8_0_planar_inplace_scratch_bytes(N, K, &scales) ||
        scratch_bytes < scales || ikc_q8_0_planar_overlap_or_wrap(data, total, scratch, scratch_bytes))
        return 0;
    /* Ascending: codes move down from 34b + 2 to 32b, so no unread block is overwritten. */
    for (b = 0; b < total / IKC_Q8_0_PLANAR_BLOCK_BYTES; ++b) {
        const uint8_t *block = data + b * IKC_Q8_0_PLANAR_BLOCK_BYTES;
        memcpy(scratch + b * IKC_Q8_0_PLANAR_SCALE_BYTES, block, IKC_Q8_0_PLANAR_SCALE_BYTES);
        memmove(data + b * IKC_Q8_0_PLANAR_BLOCK_ELEMS, block + IKC_Q8_0_PLANAR_SCALE_BYTES,
                IKC_Q8_0_PLANAR_BLOCK_ELEMS);
    }
    memcpy(data + qs, scratch, scales);
    return 1;
}

static inline int ikc_q8_0_planar_unpack_inplace(uint8_t *data, uint8_t *scratch, size_t scratch_bytes, int32_t N,
                                                 int32_t K) {
    size_t total, qs, scales, b;
    if (!data || !scratch || !ikc_q8_0_planar_packed_bytes(N, K, &total) ||
        !ikc_q8_0_planar_qs_plane_bytes(N, K, &qs) || !ikc_q8_0_planar_inplace_scratch_bytes(N, K, &scales) ||
        scratch_bytes < scales || ikc_q8_0_planar_overlap_or_wrap(data, total, scratch, scratch_bytes))
        return 0;
    memcpy(scratch, data + qs, scales);
    /* Descending: codes move up from 32b to 34b + 2. */
    for (b = total / IKC_Q8_0_PLANAR_BLOCK_BYTES; b-- > 0;) {
        uint8_t *block = data + b * IKC_Q8_0_PLANAR_BLOCK_BYTES;
        memmove(block + IKC_Q8_0_PLANAR_SCALE_BYTES, data + b * IKC_Q8_0_PLANAR_BLOCK_ELEMS,
                IKC_Q8_0_PLANAR_BLOCK_ELEMS);
        memcpy(block, scratch + b * IKC_Q8_0_PLANAR_SCALE_BYTES, IKC_Q8_0_PLANAR_SCALE_BYTES);
    }
    return 1;
}

#endif /* IKC_Q8_0_PLANAR_H */
