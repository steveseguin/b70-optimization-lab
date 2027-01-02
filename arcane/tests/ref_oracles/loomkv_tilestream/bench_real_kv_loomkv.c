// SPDX-License-Identifier: MIT-0
//
// bench_real_kv_loomkv.c — Evaluate LoomKV TileStream (K11) on real B70 FP16 KV
// tensors dumped via Arcane --prefix-cache-dir (ARCPCKP1 v2 format).
//
// Reports two separate honest measurements for each model & tile shape:
//   1) FP16->BF16 (RNE) real KV: LoomKV's native lossless BF16 TileStream codec
//      (0-ULP BF16 roundtrip verified with memcmp == 0 on every tile).
//      Source KV cache in Arcane DenseGraph is FP16 (sycl::half); we also count
//      FP16 subnormals present in the source KV dump.
//   2) Raw FP16 KV bytes (diagnostic): LoomKV byte-split run on unmodified FP16
//      16-bit patterns (0-ULP byte-identical roundtrip verified with memcmp == 0).

#include "loomkv_tilestream.h"

#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint16_t read_u16_le(const uint8_t *p) {
    return (uint16_t)p[0] | (uint16_t)((uint16_t)p[1] << 8);
}

static uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static uint64_t read_u64_le(const uint8_t *p) {
    return (uint64_t)read_u32_le(p) | ((uint64_t)read_u32_le(p + 4) << 32);
}

static int parse_u32_pos(const char *s, uint32_t *out) {
    if (!s || s[0] < '0' || s[0] > '9') return -1;
    errno = 0;
    char *end = NULL;
    unsigned long v = strtoul(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v == 0ul || v > (unsigned long)UINT32_MAX) {
        return -1;
    }
    *out = (uint32_t)v;
    return 0;
}

// IEEE-754 binary16 -> binary32 -> bfloat16 (round-to-nearest-even).
static uint16_t fp16_to_bf16_rne(uint16_t h, uint64_t *subnorm_count) {
    uint32_t sign = ((uint32_t)(h >> 15) & 1u) << 31;
    uint32_t exp = (uint32_t)(h >> 10) & 0x1Fu;
    uint32_t mant = (uint32_t)h & 0x03FFu;
    uint32_t f32 = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            f32 = sign;
        } else {
            if (subnorm_count) (*subnorm_count)++;
            int32_t e = -14;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --e;
            }
            f32 = sign | ((uint32_t)(e + 127) << 23) | ((mant & 0x03FFu) << 13);
        }
    } else if (exp == 31u) {
        if (mant == 0u) {
            f32 = sign | 0x7F800000u;
        } else {
            // Quiet NaN (top 7 FP16 mantissa bits retained; low 3 bits dropped in BF16).
            f32 = sign | 0x7FC00000u | (mant << 13);
            return (uint16_t)(f32 >> 16);
        }
    } else {
        f32 = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    // Round FP32 -> BF16 (RNE)
    uint32_t lsb = (f32 >> 16) & 1u;
    uint32_t rounding_bias = 0x7FFFu + lsb;
    return (uint16_t)((f32 + rounding_bias) >> 16);
}

typedef struct {
    uint64_t tiles;
    uint64_t raw_bytes;
    uint64_t packed_bytes;
    uint64_t payload_bytes;
    uint64_t pri_syms;
    uint64_t sec_syms;
    uint64_t esc_syms;
    uint64_t total_syms;
    uint64_t raw_fallbacks;
    uint64_t roundtrip_errs;
} stats_t;

static void stats_add(stats_t *dst, const stats_t *src) {
    dst->tiles += src->tiles;
    dst->raw_bytes += src->raw_bytes;
    dst->packed_bytes += src->packed_bytes;
    dst->payload_bytes += src->payload_bytes;
    dst->pri_syms += src->pri_syms;
    dst->sec_syms += src->sec_syms;
    dst->esc_syms += src->esc_syms;
    dst->total_syms += src->total_syms;
    dst->raw_fallbacks += src->raw_fallbacks;
    dst->roundtrip_errs += src->roundtrip_errs;
}

static int eval_tile(const uint16_t *tile, uint32_t rows, uint32_t cols,
                     uint32_t tile_id, uint8_t *wire, size_t wire_cap,
                     uint16_t *rt, stats_t *st) {
    lkv_ts_tile_desc_t desc;
    memset(&desc, 0, sizeof(desc));
    desc.rows = rows;
    desc.cols = cols;
    desc.tile_id = tile_id;
    desc.generation = 1u;

    lkv_ts_encode_stats_t ts;
    memset(&ts, 0, sizeof(ts));
    size_t packed_len = 0;
    int rc = lkv_ts_encode(tile, &desc, NULL, 0, wire, wire_cap, &packed_len, &ts);
    if (rc != LKV_OK) {
        fprintf(stderr, "ERROR: lkv_ts_encode rc=%d (%s) tile=%u\n", rc, lkv_status_str(rc), tile_id);
        return -1;
    }

    lkv_ts_expected_t exp;
    memset(&exp, 0, sizeof(exp));
    exp.check_shape = 1u;
    exp.check_tile_id = 1u;
    exp.check_generation = 1u;
    exp.rows = rows;
    exp.cols = cols;
    exp.tile_id = tile_id;
    exp.generation = 1u;

    rc = lkv_ts_decode(wire, packed_len, &exp, rt, (size_t)rows * (size_t)cols, NULL);
    if (rc != LKV_OK) {
        fprintf(stderr, "ERROR: lkv_ts_decode rc=%d (%s) tile=%u\n", rc, lkv_status_str(rc), tile_id);
        return -1;
    }
    if (memcmp(tile, rt, (size_t)rows * (size_t)cols * 2u) != 0) {
        st->roundtrip_errs++;
        fprintf(stderr, "ERROR: roundtrip mismatch tile=%u\n", tile_id);
        return -1;
    }
    st->tiles++;
    st->raw_bytes += (uint64_t)ts.raw_bytes;
    st->packed_bytes += (uint64_t)ts.packed_bytes;
    st->payload_bytes += (uint64_t)ts.payload_bytes;
    st->pri_syms += (uint64_t)ts.pri_hits;
    st->sec_syms += (uint64_t)ts.sec_hits;
    st->esc_syms += (uint64_t)ts.raw_hi_escapes;
    st->total_syms += (uint64_t)rows * (uint64_t)cols;
    if (ts.used_raw_fallback) st->raw_fallbacks++;
    return 0;
}

static void print_stats(const char *label, const stats_t *st) {
    double wire_ratio = st->raw_bytes ? (double)st->packed_bytes / (double)st->raw_bytes : 0.0;
    double pay_ratio = st->raw_bytes ? (double)st->payload_bytes / (double)st->raw_bytes : 0.0;
    double pri_pct = st->total_syms ? 100.0 * (double)st->pri_syms / (double)st->total_syms : 0.0;
    double sec_pct = st->total_syms ? 100.0 * (double)st->sec_syms / (double)st->total_syms : 0.0;
    double esc_pct = st->total_syms ? 100.0 * (double)st->esc_syms / (double)st->total_syms : 0.0;
    printf("  %-26s tiles=%4llu raw=%9llu packed=%9llu wire=%.4fx payload=%.4fx pri=%.2f%% sec=%.2f%% esc=%.2f%% raw_fb=%llu err=%llu\n",
           label,
           (unsigned long long)st->tiles,
           (unsigned long long)st->raw_bytes,
           (unsigned long long)st->packed_bytes,
           wire_ratio, pay_ratio, pri_pct, sec_pct, esc_pct,
           (unsigned long long)st->raw_fallbacks,
           (unsigned long long)st->roundtrip_errs);
}

static int run_model(const char *name, const char *path, uint32_t n_layers, uint32_t kv_dim) {
    if (n_layers == 0u || kv_dim == 0u) {
        fprintf(stderr, "ERROR: n_layers and kv_dim must be > 0\n");
        return 1;
    }
    FILE *fp = fopen(path, "rb");
    if (!fp) {
        fprintf(stderr, "ERROR: cannot open %s\n", path);
        return 1;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fprintf(stderr, "ERROR: fseek END failed for %s\n", path);
        fclose(fp);
        return 1;
    }
    long fsz_l = ftell(fp);
    if (fsz_l < 128) {
        fclose(fp);
        fprintf(stderr, "ERROR: file too small or ftell failed for %s\n", path);
        return 1;
    }
    if (fseek(fp, 0, SEEK_SET) != 0) {
        fprintf(stderr, "ERROR: fseek SET failed for %s\n", path);
        fclose(fp);
        return 1;
    }
    size_t fsz = (size_t)fsz_l;
    uint8_t *buf = (uint8_t *)malloc(fsz);
    if (!buf) {
        fprintf(stderr, "ERROR: malloc(%zu) failed for %s\n", fsz, path);
        fclose(fp);
        return 1;
    }
    if (fread(buf, 1, fsz, fp) != fsz) {
        fprintf(stderr, "ERROR: fread(%zu) failed for %s\n", fsz, path);
        free(buf);
        fclose(fp);
        return 1;
    }
    fclose(fp);

    if (memcmp(buf, "ARCPCKP1", 8) != 0) {
        fprintf(stderr, "ERROR: bad magic in %s\n", path);
        free(buf);
        return 1;
    }
    uint32_t version = read_u32_le(buf + 8);
    uint32_t endian_tag = read_u32_le(buf + 12);
    uint32_t header_size = read_u32_le(buf + 16);
    if (version != 2u || endian_tag != 0x01020304u ||
        header_size < 128u || header_size > fsz - 32u) {
        fprintf(stderr, "ERROR: invalid version=%u endian=0x%08X header_size=%u in %s\n",
                version, endian_tag, header_size, path);
        free(buf);
        return 1;
    }
    uint32_t positions = read_u32_le(buf + header_size - 52u);
    uint64_t tokens_bytes = read_u64_le(buf + header_size - 48u);
    uint64_t payload_bytes = read_u64_le(buf + header_size - 40u);
    if (positions == 0u) {
        fprintf(stderr, "ERROR: positions == 0 in %s\n", path);
        free(buf);
        return 1;
    }
    // Overflow-safe check: expected_payload = 4 * positions * n_layers * kv_dim
    uint64_t p4 = 4ull * (uint64_t)positions;  // uint32_t * 4 fits in uint64_t
    if ((uint64_t)n_layers > UINT64_MAX / p4 ||
        (uint64_t)kv_dim > UINT64_MAX / (p4 * (uint64_t)n_layers)) {
        fprintf(stderr, "ERROR: payload size overflow for %s\n", path);
        free(buf);
        return 1;
    }
    uint64_t expected_payload = p4 * (uint64_t)n_layers * (uint64_t)kv_dim;
    uint64_t body_bytes = (uint64_t)fsz - 32ull - (uint64_t)header_size;
    if (tokens_bytes != (uint64_t)positions * 4ull ||
        tokens_bytes > body_bytes ||
        payload_bytes != body_bytes - tokens_bytes ||
        payload_bytes != expected_payload) {
        fprintf(stderr,
                "ERROR: layout mismatch in %s: pos=%u tok_b=%llu pay_b=%llu exp_pay=%llu fsz=%zu hdr=%u\n",
                path, positions, (unsigned long long)tokens_bytes,
                (unsigned long long)payload_bytes, (unsigned long long)expected_payload,
                fsz, header_size);
        free(buf);
        return 1;
    }

    const uint8_t *payload = buf + header_size + tokens_bytes;
    size_t mat_elems = (size_t)positions * (size_t)kv_dim;
    size_t mat_bytes = mat_elems * 2u;

    const uint32_t tile_shapes[2][2] = {{128u, 128u}, {512u, 128u}};
    size_t wire_cap = lkv_ts_max_encoded_bytes(512u, 128u);
    if (wire_cap == 0u) {
        fprintf(stderr, "ERROR: lkv_ts_max_encoded_bytes(512, 128) failed\n");
        free(buf);
        return 1;
    }
    uint16_t *tile_buf = (uint16_t *)malloc(512u * 128u * 2u);
    uint16_t *rt_buf = (uint16_t *)malloc(512u * 128u * 2u);
    uint8_t *wire_buf = (uint8_t *)malloc(wire_cap);
    if (!tile_buf || !rt_buf || !wire_buf) {
        fprintf(stderr, "ERROR: OOM allocating tile/wire buffers\n");
        free(tile_buf); free(rt_buf); free(wire_buf); free(buf);
        return 1;
    }

    uint64_t fp16_subnormals = 0;
    for (size_t i = 0; i < (size_t)(payload_bytes / 2ull); ++i) {
        uint16_t h = read_u16_le(payload + i * 2u);
        (void)fp16_to_bf16_rne(h, &fp16_subnormals);
    }
    printf("\n=== %s (positions=%u layers=%u kv_dim=%u payload=%llu B fp16_subnormals=%llu) ===\n",
           name, positions, n_layers, kv_dim,
           (unsigned long long)payload_bytes,
           (unsigned long long)fp16_subnormals);

    int shapes_evaluated = 0;
    for (int mode = 0; mode < 2; ++mode) {
        const char *mode_name = (mode == 0) ? "FP16->BF16(RNE)" : "RAW_FP16_BYTES";
        for (int si = 0; si < 2; ++si) {
            uint32_t th = tile_shapes[si][0];
            uint32_t tw = tile_shapes[si][1];
            if (positions < th || kv_dim < tw || (positions % th) != 0u || (kv_dim % tw) != 0u) {
                continue;
            }
            shapes_evaluated++;
            stats_t all_k = {0}, all_v = {0}, all_kv = {0};
            stats_t l0_k = {0}, l0_v = {0}, lmid_k = {0}, lmid_v = {0}, llast_k = {0}, llast_v = {0};
            uint32_t mid_l = n_layers / 2u;
            uint32_t last_l = n_layers - 1u;
            uint32_t tid = 1u;
            for (uint32_t l = 0; l < n_layers; ++l) {
                for (int is_v = 0; is_v < 2; ++is_v) {
                    const uint8_t *mat = payload + ((size_t)l * 2u + (size_t)is_v) * mat_bytes;
                    stats_t ls = {0};
                    for (uint32_t r0 = 0; r0 < positions; r0 += th) {
                        for (uint32_t c0 = 0; c0 < kv_dim; c0 += tw) {
                            for (uint32_t r = 0; r < th; ++r) {
                                const uint8_t *src = mat + ((size_t)(r0 + r) * kv_dim + c0) * 2u;
                                uint16_t *dst = tile_buf + (size_t)r * tw;
                                for (uint32_t c = 0; c < tw; ++c) {
                                    uint16_t h = read_u16_le(src + (size_t)c * 2u);
                                    dst[c] = (mode == 0) ? fp16_to_bf16_rne(h, NULL) : h;
                                }
                            }
                            if (eval_tile(tile_buf, th, tw, tid++, wire_buf, wire_cap, rt_buf, &ls) != 0) {
                                free(tile_buf); free(rt_buf); free(wire_buf); free(buf);
                                return 1;
                            }
                        }
                    }
                    if (!is_v) stats_add(&all_k, &ls); else stats_add(&all_v, &ls);
                    stats_add(&all_kv, &ls);
                    if (l == 0) { if (!is_v) l0_k = ls; else l0_v = ls; }
                    if (l == mid_l) { if (!is_v) lmid_k = ls; else lmid_v = ls; }
                    if (l == last_l) { if (!is_v) llast_k = ls; else llast_v = ls; }
                }
            }
            char lbl[64];
            printf("[%s %ux%u]\n", mode_name, th, tw);
            snprintf(lbl, sizeof(lbl), "ALL K (%u layers)", n_layers); print_stats(lbl, &all_k);
            snprintf(lbl, sizeof(lbl), "ALL V (%u layers)", n_layers); print_stats(lbl, &all_v);
            snprintf(lbl, sizeof(lbl), "ALL K+V (%u layers)", n_layers); print_stats(lbl, &all_kv);
            print_stats("L0 K", &l0_k);
            print_stats("L0 V", &l0_v);
            snprintf(lbl, sizeof(lbl), "L%u K", mid_l); print_stats(lbl, &lmid_k);
            snprintf(lbl, sizeof(lbl), "L%u V", mid_l); print_stats(lbl, &lmid_v);
            snprintf(lbl, sizeof(lbl), "L%u K", last_l); print_stats(lbl, &llast_k);
            snprintf(lbl, sizeof(lbl), "L%u V", last_l); print_stats(lbl, &llast_v);
        }
    }

    free(tile_buf);
    free(rt_buf);
    free(wire_buf);
    free(buf);

    if (shapes_evaluated == 0) {
        fprintf(stderr, "ERROR: no tile shape matched positions=%u kv_dim=%u for %s\n",
                positions, kv_dim, name);
        return 1;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 5 || ((argc - 1) % 4) != 0) {
        fprintf(stderr, "Usage: %s <name> <ckpt.arcpckp> <n_layers> <kv_dim> [...]\n", argv[0]);
        return 2;
    }
    int rc = 0;
    for (int i = 1; i < argc; i += 4) {
        uint32_t nl = 0, kd = 0;
        if (parse_u32_pos(argv[i + 2], &nl) != 0 || parse_u32_pos(argv[i + 3], &kd) != 0) {
            fprintf(stderr, "ERROR: invalid n_layers='%s' or kv_dim='%s'\n", argv[i + 2], argv[i + 3]);
            return 2;
        }
        rc |= run_model(argv[i], argv[i + 1], nl, kd);
    }
    return rc;
}
