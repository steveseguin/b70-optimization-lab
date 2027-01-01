/* SPDX-License-Identifier: MIT-0 */
/*
 * Standalone C99 external consumer example for the Inference Kernel Contract (IKC).
 *
 * Compiles with zero warnings under MSVC (/W4 /WX), GCC (-std=c99 -Wall -Wextra -Werror),
 * and Clang (-std=c99 -Wall -Wextra -Werror), using ONLY the two MIT-0/Apache-2.0
 * C99 reference headers in spec/ikc/reference/.
 *
 * Implements BOTH IKC external CLI contracts:
 *   1) `ikc.pyz check-layout --cmd`:
 *        ikc_consumer_example pack|unpack <TYPE> <N> <K> <in_path> <out_path>
 *   2) `ikc.pyz check-oracle --cmd`:
 *        ikc_consumer_example <ORACLE_ID> <M> <N> <K> <weights_packed> <acts_f32> <out_f32>
 */
#ifdef _MSC_VER
#ifndef _CRT_SECURE_NO_WARNINGS
#define _CRT_SECURE_NO_WARNINGS
#endif
#endif

#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "ikc_q8_0_planar.h"
#include "ikc_xetile16.h"

static uint16_t read_u16_le(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static float read_f32_le(const uint8_t *p) {
    uint32_t bits = read_u32_le(p);
    float val;
    memcpy(&val, &bits, sizeof(val));
    return val;
}

static void write_f32_le(uint8_t *p, float val) {
    uint32_t bits;
    memcpy(&bits, &val, sizeof(bits));
    p[0] = (uint8_t)(bits & 0xFFu);
    p[1] = (uint8_t)((bits >> 8) & 0xFFu);
    p[2] = (uint8_t)((bits >> 16) & 0xFFu);
    p[3] = (uint8_t)((bits >> 24) & 0xFFu);
}

static float fp16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp = (uint32_t)((h >> 10) & 0x1Fu);
    uint32_t frac = (uint32_t)(h & 0x03FFu);
    uint32_t bits;
    float out;
    if (exp == 0u) {
        if (frac == 0u) {
            bits = sign;
        } else {
            uint32_t e = 113u; /* 127 - 14 */
            while ((frac & 0x0400u) == 0u) {
                frac <<= 1;
                e--;
            }
            frac &= 0x03FFu;
            bits = sign | (e << 23) | (frac << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static float e8m0_to_f32(uint8_t e) {
    uint32_t bits;
    float out;
    if (e == 255u) {
        bits = 0x7FC00000u;
    } else if (e == 0u) {
        bits = 0x00400000u; /* 2^-127 */
    } else {
        bits = ((uint32_t)e) << 23;
    }
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static float e4m3fn_to_f32(uint8_t code) {
    uint32_t sign = ((uint32_t)(code & 0x80u)) << 24;
    uint32_t exp = (uint32_t)((code >> 3) & 0x0Fu);
    uint32_t man = (uint32_t)(code & 0x07u);
    uint32_t bits;
    float out;
    if (exp == 15u && man == 7u) {
        bits = sign | 0x7FC00000u;
    } else if (exp == 0u) {
        if (man == 0u) {
            bits = sign;
        } else {
            uint32_t e = 121u; /* 127 - 6 */
            while ((man & 0x08u) == 0u) {
                man <<= 1;
                e--;
            }
            man &= 0x07u;
            bits = sign | (e << 23) | (man << 20);
        }
    } else {
        bits = sign | ((exp + 120u) << 23) | (man << 20);
    }
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static int parse_positive_i32(const char *s, int32_t *out) {
    char *end = NULL;
    long v;
    if (!s || !s[0] || !out) {
        return 0;
    }
    errno = 0;
    v = strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v <= 0 || v > INT32_MAX) {
        return 0;
    }
    *out = (int32_t)v;
    return 1;
}

static uint8_t *read_exact_file(const char *path, size_t expected_bytes) {
    FILE *fp = fopen(path, "rb");
    uint8_t *buf = NULL;
    size_t got;
    int extra;
    if (!fp) {
        fprintf(stderr, "cannot open input file: %s\n", path);
        return NULL;
    }
    buf = (uint8_t *)malloc(expected_bytes ? expected_bytes : 1u);
    if (!buf) {
        fclose(fp);
        fprintf(stderr, "out of memory (%zu bytes)\n", expected_bytes);
        return NULL;
    }
    got = expected_bytes ? fread(buf, 1u, expected_bytes, fp) : 0u;
    extra = fgetc(fp);
    fclose(fp);
    if (got != expected_bytes || extra != EOF) {
        free(buf);
        fprintf(stderr, "size mismatch reading %s (expected %zu bytes)\n", path, expected_bytes);
        return NULL;
    }
    return buf;
}

static int write_exact_file(const char *path, const uint8_t *buf, size_t bytes) {
    FILE *fp = fopen(path, "wb");
    size_t wrote;
    if (!fp) {
        fprintf(stderr, "cannot open output file: %s\n", path);
        return 0;
    }
    wrote = bytes ? fwrite(buf, 1u, bytes, fp) : 0u;
    if (fclose(fp) != 0 || wrote != bytes) {
        fprintf(stderr, "failed writing %zu bytes to %s\n", bytes, path);
        return 0;
    }
    return 1;
}

static int lookup_xetile16_type(const char *name, uint32_t *out_type) {
    static const struct {
        const char *name;
        uint32_t id;
    } table[] = {
        {"Q4_0", IKC_XETILE16_Q4_0},
        {"Q2_K", IKC_XETILE16_Q2_K},
        {"Q3_K", IKC_XETILE16_Q3_K},
        {"Q4_K", IKC_XETILE16_Q4_K},
        {"Q6_K", IKC_XETILE16_Q6_K},
        {"IQ2_XXS", IKC_XETILE16_IQ2_XXS},
        {"IQ2_XS", IKC_XETILE16_IQ2_XS},
        {"IQ3_XXS", IKC_XETILE16_IQ3_XXS},
        {"IQ1_S", IKC_XETILE16_IQ1_S},
        {"IQ3_S", IKC_XETILE16_IQ3_S},
        {"IQ2_S", IKC_XETILE16_IQ2_S},
        {"IQ4_XS", IKC_XETILE16_IQ4_XS},
        {"IQ1_M", IKC_XETILE16_IQ1_M},
        {"MXFP4", IKC_XETILE16_MXFP4},
        {"Q2_0", IKC_XETILE16_Q2_0},
        {"MXFP8", IKC_XETILE16_MXFP8},
    };
    size_t i;
    for (i = 0; i < sizeof(table) / sizeof(table[0]); ++i) {
        if (strcmp(name, table[i].name) == 0) {
            *out_type = table[i].id;
            return 1;
        }
    }
    return 0;
}

/* Mode 1: `ikc.pyz check-layout --cmd` packer/unpacker */
static int run_layout_op(const char *op, const char *type_name, int32_t N, int32_t K,
                         const char *in_path, const char *out_path) {
    const int is_unpack = (strcmp(op, "unpack") == 0);
    if (!is_unpack && strcmp(op, "pack") != 0) {
        fprintf(stderr, "unknown layout op: %s\n", op);
        return 2;
    }

    if (strcmp(type_name, "Q8_0") == 0) {
        size_t total = 0;
        uint8_t *src = NULL;
        uint8_t *dst = NULL;
        int ok;
        if (!ikc_q8_0_planar_packed_bytes(N, K, &total)) {
            fprintf(stderr, "invalid Q8_0 shape %dx%d\n", (int)N, (int)K);
            return 2;
        }
        src = read_exact_file(in_path, total);
        if (!src) return 2;
        dst = (uint8_t *)malloc(total);
        if (!dst) {
            free(src);
            return 2;
        }
        ok = is_unpack ? ikc_q8_0_planar_unpack(src, dst, N, K)
                       : ikc_q8_0_planar_pack(src, dst, N, K);
        if (ok) {
            ok = write_exact_file(out_path, dst, total);
        }
        free(src);
        free(dst);
        return ok ? 0 : 2;
    } else {
        uint32_t tid = 0;
        size_t band_bytes, bands, total, b;
        uint8_t *src = NULL;
        uint8_t *dst = NULL;
        int ok = 1;
        if (!lookup_xetile16_type(type_name, &tid) || !ikc_xetile16_valid_shape(tid, N, K)) {
            fprintf(stderr, "invalid xetile16 type/shape %s %dx%d\n", type_name, (int)N, (int)K);
            return 2;
        }
        band_bytes = ikc_xetile16_required_scratch_hw(tid, K) * 2u;
        bands = (size_t)(N / IKC_XETILE16_ROWS);
        total = bands * band_bytes;
        src = read_exact_file(in_path, total);
        if (!src) return 2;
        dst = (uint8_t *)malloc(total);
        if (!dst) {
            free(src);
            return 2;
        }
        for (b = 0; b < bands && ok; ++b) {
            const uint8_t *sb = src + b * band_bytes;
            uint8_t *db = dst + b * band_bytes;
            ok = is_unpack ? (int)ikc_xetile16_unpack_band_out_of_place(tid, sb, db, K)
                           : (int)ikc_xetile16_pack_band_out_of_place(tid, sb, db, K);
        }
        if (ok) {
            ok = write_exact_file(out_path, dst, total);
        }
        free(src);
        free(dst);
        return ok ? 0 : 2;
    }
}

/* Mode 2a: Direct planar Q8_0 GEMV/GEMM kernel (reads packed planes directly) */
static int run_oracle_q8_planar(int32_t M, int32_t N, int32_t K,
                                const char *w_path, const char *x_path, const char *y_path) {
    size_t w_bytes = 0, qs_bytes = 0;
    size_t x_bytes = (size_t)M * (size_t)K * 4u;
    size_t y_bytes = (size_t)M * (size_t)N * 4u;
    uint8_t *w = NULL, *x_buf = NULL, *y_buf = NULL;
    int32_t m, n, b, i;
    int32_t blocks_per_row = K / 32;
    int ok;

    if (!ikc_q8_0_planar_packed_bytes(N, K, &w_bytes) ||
        !ikc_q8_0_planar_qs_plane_bytes(N, K, &qs_bytes)) {
        fprintf(stderr, "invalid Q8_0 planar oracle shape %dx%d\n", (int)N, (int)K);
        return 2;
    }
    w = read_exact_file(w_path, w_bytes);
    if (!w) return 2;
    x_buf = read_exact_file(x_path, x_bytes);
    if (!x_buf) {
        free(w);
        return 2;
    }
    y_buf = (uint8_t *)malloc(y_bytes);
    if (!y_buf) {
        free(w);
        free(x_buf);
        return 2;
    }

    for (m = 0; m < M; ++m) {
        const uint8_t *x_row = x_buf + (size_t)m * (size_t)K * 4u;
        for (n = 0; n < N; ++n) {
            const uint8_t *q_row = w + (size_t)n * (size_t)K;
            const uint8_t *s_row = w + qs_bytes + (size_t)n * (size_t)blocks_per_row * 2u;
            float acc = 0.0f;
            for (b = 0; b < blocks_per_row; ++b) {
                float scale = fp16_to_f32(read_u16_le(s_row + (size_t)b * 2u));
                float block_dot = 0.0f;
                for (i = 0; i < 32; ++i) {
                    int8_t q = (int8_t)q_row[(size_t)b * 32u + (size_t)i];
                    float xv = read_f32_le(x_row + ((size_t)b * 32u + (size_t)i) * 4u);
                    block_dot += (float)q * xv;
                }
                acc += scale * block_dot;
            }
            write_f32_le(y_buf + ((size_t)m * (size_t)N + (size_t)n) * 4u, acc);
        }
    }

    ok = write_exact_file(y_path, y_buf, y_bytes);
    free(w);
    free(x_buf);
    free(y_buf);
    return ok ? 0 : 2;
}

/* Mode 2b: Direct xetile16_v0 Q4_K GEMV kernel (reads coalesced 16x256 tiles directly) */
static int run_oracle_xetile16_q4_k(int32_t M, int32_t N, int32_t K,
                                    const char *w_path, const char *x_path, const char *y_path) {
    size_t band_bytes, bands, w_bytes, tiles_per_row;
    size_t x_bytes = (size_t)M * (size_t)K * 4u;
    size_t y_bytes = (size_t)M * (size_t)N * 4u;
    uint8_t *w = NULL, *x_buf = NULL, *y_buf = NULL;
    int32_t m, n;
    int ok;

    if (!ikc_xetile16_valid_shape(IKC_XETILE16_Q4_K, N, K)) {
        fprintf(stderr, "invalid xetile16 Q4_K oracle shape %dx%d\n", (int)N, (int)K);
        return 2;
    }
    band_bytes = ikc_xetile16_required_scratch_hw(IKC_XETILE16_Q4_K, K) * 2u;
    bands = (size_t)(N / IKC_XETILE16_ROWS);
    w_bytes = bands * band_bytes;
    tiles_per_row = (size_t)(K / IKC_XETILE16_COLS);

    w = read_exact_file(w_path, w_bytes);
    if (!w) return 2;
    x_buf = read_exact_file(x_path, x_bytes);
    if (!x_buf) {
        free(w);
        return 2;
    }
    y_buf = (uint8_t *)malloc(y_bytes);
    if (!y_buf) {
        free(w);
        free(x_buf);
        return 2;
    }

    for (m = 0; m < M; ++m) {
        const uint8_t *x_row = x_buf + (size_t)m * (size_t)K * 4u;
        for (n = 0; n < N; ++n) {
            const size_t band = (size_t)(n / 16);
            const size_t lane = (size_t)(n % 16);
            size_t t;
            float acc = 0.0f;
            for (t = 0; t < tiles_per_row; ++t) {
                const uint8_t *tile = w + (band * tiles_per_row + t) * (36u * 16u * 4u);
                const uint8_t *xt = x_row + t * 256u * 4u;
                uint32_t d_dmin = read_u32_le(tile + (35u * 16u + lane) * 4u);
                float d = fp16_to_f32((uint16_t)(d_dmin & 0xFFFFu));
                float dmin = fp16_to_f32((uint16_t)(d_dmin >> 16));
                uint8_t raw_sc[12];
                uint8_t sc[8], mn[8];
                int j, g, qword_idx, b;

                for (j = 0; j < 3; ++j) {
                    uint32_t sw = read_u32_le(tile + ((32u + (size_t)j) * 16u + lane) * 4u);
                    raw_sc[4 * j + 0] = (uint8_t)(sw & 0xFFu);
                    raw_sc[4 * j + 1] = (uint8_t)((sw >> 8) & 0xFFu);
                    raw_sc[4 * j + 2] = (uint8_t)((sw >> 16) & 0xFFu);
                    raw_sc[4 * j + 3] = (uint8_t)((sw >> 24) & 0xFFu);
                }
                for (j = 0; j < 4; ++j) {
                    sc[j] = (uint8_t)(raw_sc[j] & 63u);
                    mn[j] = (uint8_t)(raw_sc[j + 4] & 63u);
                }
                for (j = 4; j < 8; ++j) {
                    sc[j] = (uint8_t)((raw_sc[j + 4] & 0x0Fu) | ((raw_sc[j - 4] >> 6) << 4));
                    mn[j] = (uint8_t)((raw_sc[j + 4] >> 4) | ((raw_sc[j] >> 6) << 4));
                }

                for (g = 0; g < 4; ++g) {
                    float d1 = d * (float)sc[2 * g];
                    float m1 = dmin * (float)mn[2 * g];
                    float d2 = d * (float)sc[2 * g + 1];
                    float m2 = dmin * (float)mn[2 * g + 1];
                    const uint8_t *xg = xt + (size_t)g * 64u * 4u;
                    for (qword_idx = 0; qword_idx < 8; ++qword_idx) {
                        uint32_t qw = read_u32_le(
                            tile + ((size_t)(g * 8 + qword_idx) * 16u + lane) * 4u);
                        for (b = 0; b < 4; ++b) {
                            uint32_t byte_val = (qw >> (8 * b)) & 0xFFu;
                            float q_lo = (float)(byte_val & 0x0Fu);
                            float q_hi = (float)(byte_val >> 4);
                            size_t idx = (size_t)(qword_idx * 4 + b);
                            acc += (d1 * q_lo - m1) * read_f32_le(xg + idx * 4u);
                            acc += (d2 * q_hi - m2) * read_f32_le(xg + (idx + 32u) * 4u);
                        }
                    }
                }
            }
            write_f32_le(y_buf + ((size_t)m * (size_t)N + (size_t)n) * 4u, acc);
        }
    }

    ok = write_exact_file(y_path, y_buf, y_bytes);
    free(w);
    free(x_buf);
    free(y_buf);
    return ok ? 0 : 2;
}

/* Mode 2c: Direct xetile16_v0 Q4_0 GEMV kernel (reads coalesced 16x256 tiles directly) */
static int run_oracle_xetile16_q4_0(int32_t M, int32_t N, int32_t K,
                                    const char *w_path, const char *x_path, const char *y_path) {
    size_t band_bytes, bands, w_bytes, tiles_per_row;
    size_t x_bytes = (size_t)M * (size_t)K * 4u;
    size_t y_bytes = (size_t)M * (size_t)N * 4u;
    uint8_t *w = NULL, *x_buf = NULL, *y_buf = NULL;
    int32_t m, n;
    int ok;

    if (!ikc_xetile16_valid_shape(IKC_XETILE16_Q4_0, N, K)) {
        fprintf(stderr, "invalid xetile16 Q4_0 oracle shape %dx%d\n", (int)N, (int)K);
        return 2;
    }
    band_bytes = ikc_xetile16_required_scratch_hw(IKC_XETILE16_Q4_0, K) * 2u;
    bands = (size_t)(N / IKC_XETILE16_ROWS);
    w_bytes = bands * band_bytes;
    tiles_per_row = (size_t)(K / IKC_XETILE16_COLS);

    w = read_exact_file(w_path, w_bytes);
    if (!w) return 2;
    x_buf = read_exact_file(x_path, x_bytes);
    if (!x_buf) {
        free(w);
        return 2;
    }
    y_buf = (uint8_t *)malloc(y_bytes);
    if (!y_buf) {
        free(w);
        free(x_buf);
        return 2;
    }

    for (m = 0; m < M; ++m) {
        const uint8_t *x_row = x_buf + (size_t)m * (size_t)K * 4u;
        for (n = 0; n < N; ++n) {
            const size_t band = (size_t)(n / 16);
            const size_t lane = (size_t)(n % 16);
            size_t t;
            float acc = 0.0f;
            for (t = 0; t < tiles_per_row; ++t) {
                /* 72 halfwords * 16 rows * 2 bytes = 2304 bytes per tile:
                 *   dword fields 0..31 (2048 B): 8 sub-blocks * 4 dwords of qs[16]
                 *   tail halfwords 0..7 (256 B): 8 sub-block FP16 scales */
                const uint8_t *tile = w + (band * tiles_per_row + t) * (72u * 16u * 2u);
                const uint8_t *tail = tile + (32u * 16u * 4u);
                const uint8_t *xt = x_row + t * 256u * 4u;
                size_t sb, dw, b;
                for (sb = 0; sb < 8u; ++sb) {
                    float d = fp16_to_f32(read_u16_le(tail + (sb * 16u + lane) * 2u));
                    const uint8_t *xs = xt + sb * 32u * 4u;
                    float block_dot = 0.0f;
                    for (dw = 0; dw < 4u; ++dw) {
                        uint32_t qw = read_u32_le(tile + ((sb * 4u + dw) * 16u + lane) * 4u);
                        for (b = 0; b < 4u; ++b) {
                            uint32_t bv = (qw >> (8u * b)) & 0xFFu;
                            int32_t q_lo = (int32_t)(bv & 0x0Fu) - 8;
                            int32_t q_hi = (int32_t)(bv >> 4) - 8;
                            size_t idx = dw * 4u + b;
                            block_dot += (float)q_lo * read_f32_le(xs + idx * 4u);
                            block_dot += (float)q_hi * read_f32_le(xs + (idx + 16u) * 4u);
                        }
                    }
                    acc += d * block_dot;
                }
            }
            write_f32_le(y_buf + ((size_t)m * (size_t)N + (size_t)n) * 4u, acc);
        }
    }

    ok = write_exact_file(y_path, y_buf, y_bytes);
    free(w);
    free(x_buf);
    free(y_buf);
    return ok ? 0 : 2;
}

/* Mode 2d: Direct xetile16_v0 Q6_K GEMV kernel (reads coalesced 16x256 tiles directly) */
static int run_oracle_xetile16_q6_k(int32_t M, int32_t N, int32_t K,
                                    const char *w_path, const char *x_path, const char *y_path) {
    size_t band_bytes, bands, w_bytes, tiles_per_row;
    size_t x_bytes = (size_t)M * (size_t)K * 4u;
    size_t y_bytes = (size_t)M * (size_t)N * 4u;
    uint8_t *w = NULL, *x_buf = NULL, *y_buf = NULL;
    int32_t m, n;
    int ok;

    if (!ikc_xetile16_valid_shape(IKC_XETILE16_Q6_K, N, K)) {
        fprintf(stderr, "invalid xetile16 Q6_K oracle shape %dx%d\n", (int)N, (int)K);
        return 2;
    }
    band_bytes = ikc_xetile16_required_scratch_hw(IKC_XETILE16_Q6_K, K) * 2u;
    bands = (size_t)(N / IKC_XETILE16_ROWS);
    w_bytes = bands * band_bytes;
    tiles_per_row = (size_t)(K / IKC_XETILE16_COLS);

    w = read_exact_file(w_path, w_bytes);
    if (!w) return 2;
    x_buf = read_exact_file(x_path, x_bytes);
    if (!x_buf) {
        free(w);
        return 2;
    }
    y_buf = (uint8_t *)malloc(y_bytes);
    if (!y_buf) {
        free(w);
        free(x_buf);
        return 2;
    }

    for (m = 0; m < M; ++m) {
        const uint8_t *x_row = x_buf + (size_t)m * (size_t)K * 4u;
        for (n = 0; n < N; ++n) {
            const size_t band = (size_t)(n / 16);
            const size_t lane = (size_t)(n % 16);
            size_t t;
            float acc = 0.0f;
            for (t = 0; t < tiles_per_row; ++t) {
                /* 105 halfwords * 16 rows * 2 bytes = 3360 bytes per tile:
                 *   d=0..31: ql[128], d=32..47: qh[64], d=48..51: scales[16], tail: FP16 d */
                const uint8_t *tile = w + (band * tiles_per_row + t) * (105u * 16u * 2u);
                const uint8_t *xt = x_row + t * 256u * 4u;
                uint8_t ql[128], qh[64];
                int8_t sc[16];
                float d = fp16_to_f32(read_u16_le(tile + (52u * 16u * 4u) + lane * 2u));
                size_t idx, half, l;
                for (idx = 0; idx < 32u; ++idx) {
                    uint32_t v = read_u32_le(tile + (idx * 16u + lane) * 4u);
                    ql[4u * idx + 0u] = (uint8_t)(v & 0xFFu);
                    ql[4u * idx + 1u] = (uint8_t)((v >> 8) & 0xFFu);
                    ql[4u * idx + 2u] = (uint8_t)((v >> 16) & 0xFFu);
                    ql[4u * idx + 3u] = (uint8_t)((v >> 24) & 0xFFu);
                }
                for (idx = 0; idx < 16u; ++idx) {
                    uint32_t v = read_u32_le(tile + ((32u + idx) * 16u + lane) * 4u);
                    qh[4u * idx + 0u] = (uint8_t)(v & 0xFFu);
                    qh[4u * idx + 1u] = (uint8_t)((v >> 8) & 0xFFu);
                    qh[4u * idx + 2u] = (uint8_t)((v >> 16) & 0xFFu);
                    qh[4u * idx + 3u] = (uint8_t)((v >> 24) & 0xFFu);
                }
                for (idx = 0; idx < 4u; ++idx) {
                    uint32_t v = read_u32_le(tile + ((48u + idx) * 16u + lane) * 4u);
                    sc[4u * idx + 0u] = (int8_t)(v & 0xFFu);
                    sc[4u * idx + 1u] = (int8_t)((v >> 8) & 0xFFu);
                    sc[4u * idx + 2u] = (int8_t)((v >> 16) & 0xFFu);
                    sc[4u * idx + 3u] = (int8_t)((v >> 24) & 0xFFu);
                }
                for (half = 0; half < 2u; ++half) {
                    const uint8_t *qlp = ql + half * 64u;
                    const uint8_t *qhp = qh + half * 32u;
                    const int8_t *scp = sc + half * 8u;
                    const uint8_t *xh = xt + half * 128u * 4u;
                    for (l = 0; l < 32u; ++l) {
                        size_t is_idx = l / 16u;
                        int32_t q1 = (int32_t)((qlp[l] & 0x0Fu) | (((qhp[l] >> 0) & 3u) << 4)) - 32;
                        int32_t q2 = (int32_t)((qlp[l + 32u] & 0x0Fu) | (((qhp[l] >> 2) & 3u) << 4)) - 32;
                        int32_t q3 = (int32_t)((qlp[l] >> 4) | (((qhp[l] >> 4) & 3u) << 4)) - 32;
                        int32_t q4 = (int32_t)((qlp[l + 32u] >> 4) | (((qhp[l] >> 6) & 3u) << 4)) - 32;
                        acc += (d * (float)scp[is_idx + 0u] * (float)q1) * read_f32_le(xh + (l + 0u) * 4u);
                        acc += (d * (float)scp[is_idx + 2u] * (float)q2) * read_f32_le(xh + (l + 32u) * 4u);
                        acc += (d * (float)scp[is_idx + 4u] * (float)q3) * read_f32_le(xh + (l + 64u) * 4u);
                        acc += (d * (float)scp[is_idx + 6u] * (float)q4) * read_f32_le(xh + (l + 96u) * 4u);
                    }
                }
            }
            write_f32_le(y_buf + ((size_t)m * (size_t)N + (size_t)n) * 4u, acc);
        }
    }

    ok = write_exact_file(y_path, y_buf, y_bytes);
    free(w);
    free(x_buf);
    free(y_buf);
    return ok ? 0 : 2;
}

/* Mode 2e: Direct xetile16_v0 OCP MXFP8 GEMV kernel (reads coalesced 16x256 tiles directly) */
static int run_oracle_xetile16_mxfp8(int32_t M, int32_t N, int32_t K,
                                     const char *w_path, const char *x_path, const char *y_path) {
    size_t band_bytes, bands, w_bytes, tiles_per_row;
    size_t x_bytes = (size_t)M * (size_t)K * 4u;
    size_t y_bytes = (size_t)M * (size_t)N * 4u;
    uint8_t *w = NULL, *x_buf = NULL, *y_buf = NULL;
    int32_t m, n;
    int ok;

    if (!ikc_xetile16_valid_shape(IKC_XETILE16_MXFP8, N, K)) {
        fprintf(stderr, "invalid xetile16 MXFP8 oracle shape %dx%d\n", (int)N, (int)K);
        return 2;
    }
    band_bytes = ikc_xetile16_required_scratch_hw(IKC_XETILE16_MXFP8, K) * 2u;
    bands = (size_t)(N / IKC_XETILE16_ROWS);
    w_bytes = bands * band_bytes;
    tiles_per_row = (size_t)(K / IKC_XETILE16_COLS);

    w = read_exact_file(w_path, w_bytes);
    if (!w) return 2;
    x_buf = read_exact_file(x_path, x_bytes);
    if (!x_buf) {
        free(w);
        return 2;
    }
    y_buf = (uint8_t *)malloc(y_bytes);
    if (!y_buf) {
        free(w);
        free(x_buf);
        return 2;
    }

    for (m = 0; m < M; ++m) {
        const uint8_t *x_row = x_buf + (size_t)m * (size_t)K * 4u;
        for (n = 0; n < N; ++n) {
            const size_t band = (size_t)(n / 16);
            const size_t lane = (size_t)(n % 16);
            size_t t;
            float acc = 0.0f;
            for (t = 0; t < tiles_per_row; ++t) {
                /* 66 dword fields * 16 rows * 4 bytes = 4224 bytes per tile (264 bytes/row) */
                const uint8_t *tile = w + (band * tiles_per_row + t) * (66u * 16u * 4u);
                const uint8_t *xt = x_row + t * 256u * 4u;
                uint8_t row_raw[264];
                size_t d, sb, i;
                for (d = 0; d < 66u; ++d) {
                    uint32_t v = read_u32_le(tile + (d * 16u + lane) * 4u);
                    row_raw[4u * d + 0u] = (uint8_t)(v & 0xFFu);
                    row_raw[4u * d + 1u] = (uint8_t)((v >> 8) & 0xFFu);
                    row_raw[4u * d + 2u] = (uint8_t)((v >> 16) & 0xFFu);
                    row_raw[4u * d + 3u] = (uint8_t)((v >> 24) & 0xFFu);
                }
                for (sb = 0; sb < 8u; ++sb) {
                    const uint8_t *blk = row_raw + sb * 33u;
                    const uint8_t *xs = xt + sb * 32u * 4u;
                    float scale = e8m0_to_f32(blk[0]);
                    float block_dot = 0.0f;
                    for (i = 0; i < 32u; ++i) {
                        block_dot += e4m3fn_to_f32(blk[1u + i]) * read_f32_le(xs + i * 4u);
                    }
                    acc += scale * block_dot;
                }
            }
            write_f32_le(y_buf + ((size_t)m * (size_t)N + (size_t)n) * 4u, acc);
        }
    }

    ok = write_exact_file(y_path, y_buf, y_bytes);
    free(w);
    free(x_buf);
    free(y_buf);
    return ok ? 0 : 2;
}

/* Mode 2f: Direct xetile16_v0 IQ4_XS GEMV kernel (reads coalesced 16x256 tiles directly) */
static int run_oracle_xetile16_iq4_xs(int32_t M, int32_t N, int32_t K,
                                      const char *w_path, const char *x_path, const char *y_path) {
    static const int8_t kvalues_iq4nl[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10,
           1,   13,  25,  38,  53,  69,  89, 113
    };
    size_t band_bytes, bands, w_bytes, tiles_per_row;
    size_t x_bytes = (size_t)M * (size_t)K * 4u;
    size_t y_bytes = (size_t)M * (size_t)N * 4u;
    uint8_t *w = NULL, *x_buf = NULL, *y_buf = NULL;
    int32_t m, n;
    int ok;

    if (!ikc_xetile16_valid_shape(IKC_XETILE16_IQ4_XS, N, K)) {
        fprintf(stderr, "invalid xetile16 IQ4_XS oracle shape %dx%d\n", (int)N, (int)K);
        return 2;
    }
    band_bytes = ikc_xetile16_required_scratch_hw(IKC_XETILE16_IQ4_XS, K) * 2u;
    bands = (size_t)(N / IKC_XETILE16_ROWS);
    w_bytes = bands * band_bytes;
    tiles_per_row = (size_t)(K / IKC_XETILE16_COLS);

    w = read_exact_file(w_path, w_bytes);
    if (!w) return 2;
    x_buf = read_exact_file(x_path, x_bytes);
    if (!x_buf) {
        free(w);
        return 2;
    }
    y_buf = (uint8_t *)malloc(y_bytes);
    if (!y_buf) {
        free(w);
        free(x_buf);
        return 2;
    }

    for (m = 0; m < M; ++m) {
        const uint8_t *x_row = x_buf + (size_t)m * (size_t)K * 4u;
        for (n = 0; n < N; ++n) {
            const size_t band = (size_t)(n / 16);
            const size_t lane = (size_t)(n % 16);
            size_t t;
            float acc = 0.0f;
            for (t = 0; t < tiles_per_row; ++t) {
                /* 68 halfwords * 16 rows * 2 bytes = 2176 bytes per tile:
                 *   d=0..31: qs[128], d=32: scales_l[4], tail hw 0: FP16 d, tail hw 1: scales_h */
                const uint8_t *tile = w + (band * tiles_per_row + t) * (68u * 16u * 2u);
                const uint8_t *tail = tile + (33u * 16u * 4u);
                const uint8_t *xt = x_row + t * 256u * 4u;
                float d = fp16_to_f32(read_u16_le(tail + lane * 2u));
                uint16_t scales_h = read_u16_le(tail + (16u + lane) * 2u);
                uint32_t scales_l_dw = read_u32_le(tile + (32u * 16u + lane) * 4u);
                uint8_t scales_l[4];
                size_t ib, dw, b;
                scales_l[0] = (uint8_t)(scales_l_dw & 0xFFu);
                scales_l[1] = (uint8_t)((scales_l_dw >> 8) & 0xFFu);
                scales_l[2] = (uint8_t)((scales_l_dw >> 16) & 0xFFu);
                scales_l[3] = (uint8_t)((scales_l_dw >> 24) & 0xFFu);
                for (ib = 0; ib < 8u; ++ib) {
                    int32_t ls = (int32_t)(((scales_l[ib / 2u] >> (4u * (ib & 1u))) & 0x0Fu) |
                                           (((scales_h >> (2u * ib)) & 3u) << 4));
                    float dl = d * (float)(ls - 32);
                    const uint8_t *xs = xt + ib * 32u * 4u;
                    float block_dot = 0.0f;
                    for (dw = 0; dw < 4u; ++dw) {
                        uint32_t qw = read_u32_le(tile + ((ib * 4u + dw) * 16u + lane) * 4u);
                        for (b = 0; b < 4u; ++b) {
                            uint32_t bv = (qw >> (8u * b)) & 0xFFu;
                            size_t idx = dw * 4u + b;
                            block_dot += (float)kvalues_iq4nl[bv & 0x0Fu] * read_f32_le(xs + idx * 4u);
                            block_dot += (float)kvalues_iq4nl[bv >> 4] * read_f32_le(xs + (idx + 16u) * 4u);
                        }
                    }
                    acc += dl * block_dot;
                }
            }
            write_f32_le(y_buf + ((size_t)m * (size_t)N + (size_t)n) * 4u, acc);
        }
    }

    ok = write_exact_file(y_path, y_buf, y_bytes);
    free(w);
    free(x_buf);
    free(y_buf);
    return ok ? 0 : 2;
}

int main(int argc, char **argv) {
    if (argc == 7 && (strcmp(argv[1], "pack") == 0 || strcmp(argv[1], "unpack") == 0)) {
        int32_t N = 0, K = 0;
        if (!parse_positive_i32(argv[3], &N) || !parse_positive_i32(argv[4], &K)) {
            fprintf(stderr, "invalid N/K dimensions\n");
            return 2;
        }
        return run_layout_op(argv[1], argv[2], N, K, argv[5], argv[6]);
    }
    if (argc == 8) {
        int32_t M = 0, N = 0, K = 0;
        if (!parse_positive_i32(argv[2], &M) ||
            !parse_positive_i32(argv[3], &N) ||
            !parse_positive_i32(argv[4], &K)) {
            fprintf(stderr, "invalid M/N/K dimensions\n");
            return 2;
        }
        if (strcmp(argv[1], "q8_0_planar_gemv_exact_v0") == 0 ||
            strcmp(argv[1], "q8_0_planar_gemv_fp32_v0") == 0 ||
            strcmp(argv[1], "q8_0_planar_gemm_m1_8_v0") == 0) {
            return run_oracle_q8_planar(M, N, K, argv[5], argv[6], argv[7]);
        }
        if (strcmp(argv[1], "xetile16_q4_k_gemv_fp32_v0") == 0) {
            return run_oracle_xetile16_q4_k(M, N, K, argv[5], argv[6], argv[7]);
        }
        if (strcmp(argv[1], "xetile16_q4_0_gemv_fp32_v0") == 0) {
            return run_oracle_xetile16_q4_0(M, N, K, argv[5], argv[6], argv[7]);
        }
        if (strcmp(argv[1], "xetile16_q6_k_gemv_fp32_v0") == 0) {
            return run_oracle_xetile16_q6_k(M, N, K, argv[5], argv[6], argv[7]);
        }
        if (strcmp(argv[1], "xetile16_mxfp8_gemv_fp32_v0") == 0) {
            return run_oracle_xetile16_mxfp8(M, N, K, argv[5], argv[6], argv[7]);
        }
        if (strcmp(argv[1], "xetile16_iq4_xs_gemv_fp32_v0") == 0) {
            return run_oracle_xetile16_iq4_xs(M, N, K, argv[5], argv[6], argv[7]);
        }
        fprintf(stderr, "unknown oracle_id: %s\n", argv[1]);
        return 2;
    }
    fprintf(stderr,
            "Usage:\n"
            "  %s pack|unpack <TYPE> <N> <K> <in> <out>\n"
            "  %s <ORACLE_ID> <M> <N> <K> <weights_packed> <acts_f32> <out_f32>\n",
            argv[0], argv[0]);
    return 2;
}
