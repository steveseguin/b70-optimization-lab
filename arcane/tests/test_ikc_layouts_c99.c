/* SPDX-License-Identifier: MIT-0 OR Apache-2.0 */
/*
 * Checks the C99 reference packers in spec/ikc/reference/ against every vector in tools/ikc/vectors/manifest.json,
 * then their refusals. Run from the repository root, or pass the vector directory:
 *
 *   gcc -std=c99 -Wall -Wextra -Werror -pedantic -O2 arcane/tests/test_ikc_layouts_c99.c -o /tmp/test_ikc_layouts_c99
 *   /tmp/test_ikc_layouts_c99 [tools/ikc/vectors]
 */
#include "../../spec/ikc/reference/ikc_q8_0_planar.h"
#include "../../spec/ikc/reference/ikc_xetile16.h"

#include <stdio.h>
#include <stdlib.h>

#define MAX_VECTOR_BYTES 65536
#define GUARD 0xA5

static const struct {
    const char *name;
    uint32_t type;
} kTypes[16] = {
    {"Q4_0", IKC_XETILE16_Q4_0},       {"Q2_K", IKC_XETILE16_Q2_K},     {"Q3_K", IKC_XETILE16_Q3_K},
    {"Q4_K", IKC_XETILE16_Q4_K},       {"Q6_K", IKC_XETILE16_Q6_K},     {"IQ2_XXS", IKC_XETILE16_IQ2_XXS},
    {"IQ2_XS", IKC_XETILE16_IQ2_XS},   {"IQ3_XXS", IKC_XETILE16_IQ3_XXS}, {"IQ1_S", IKC_XETILE16_IQ1_S},
    {"IQ3_S", IKC_XETILE16_IQ3_S},     {"IQ2_S", IKC_XETILE16_IQ2_S},   {"IQ4_XS", IKC_XETILE16_IQ4_XS},
    {"IQ1_M", IKC_XETILE16_IQ1_M},     {"MXFP4", IKC_XETILE16_MXFP4},   {"Q2_0", IKC_XETILE16_Q2_0},
    {"MXFP8", IKC_XETILE16_MXFP8},
};

static int g_checks, g_fails;

static void check(int ok, const char *what, const char *label) {
    ++g_checks;
    if (!ok) {
        ++g_fails;
        fprintf(stderr, "FAIL: %s [%s]\n", label, what);
    }
}

static FILE *open_rb(const char *path) {
#ifdef _MSC_VER
    FILE *f = NULL;
    return fopen_s(&f, path, "rb") == 0 ? f : NULL;
#else
    return fopen(path, "rb");
#endif
}

/* Reads a whole file of at most cap bytes. Returns 0 on any problem. */
static size_t read_file(const char *dir, const char *name, uint8_t *buf, size_t cap) {
    char path[1024];
    size_t n = 0;
    FILE *f;
    if (snprintf(path, sizeof path, "%s/%s", dir, name) >= (int)sizeof path) return 0;
    f = open_rb(path);
    if (!f) return 0;
    n = fread(buf, 1, cap, f);
    if (ferror(f) || fgetc(f) != EOF) n = 0;
    fclose(f);
    return n;
}

/* Finds "key": in the flat object [obj, end) and returns the start of its value. */
static const char *json_value(const char *obj, const char *end, const char *key) {
    char quoted[64];
    const char *p;
    snprintf(quoted, sizeof quoted, "\"%s\":", key);
    p = strstr(obj, quoted);
    if (!p || p >= end) return NULL;
    p += strlen(quoted);
    while (*p == ' ') ++p;
    return p;
}

static int json_string(const char *obj, const char *end, const char *key, char *out, size_t cap) {
    const char *p = json_value(obj, end, key);
    size_t n;
    if (!p || *p++ != '"') return 0;
    n = strcspn(p, "\"");
    if (n >= cap || p + n >= end) return 0;
    memcpy(out, p, n);
    out[n] = '\0';
    return 1;
}

static int32_t json_int(const char *obj, const char *end, const char *key) {
    const char *p = json_value(obj, end, key);
    return p ? (int32_t)strtol(p, NULL, 10) : -1;
}

static int all_guard(const uint8_t *p, size_t n) {
    while (n--)
        if (*p++ != GUARD) return 0;
    return 1;
}

/* Data sits at an odd address between guard bytes: guard, n data bytes, guard. */
static uint8_t g_raw[MAX_VECTOR_BYTES], g_packed[MAX_VECTOR_BYTES], g_out[MAX_VECTOR_BYTES + 2];
static uint16_t g_scratch[MAX_VECTOR_BYTES];

static void put(const uint8_t *data, size_t n) {
    memset(g_out, GUARD, n + 2);
    if (data) memcpy(g_out + 1, data, n);
}

static int holds(const uint8_t *want, size_t n) {
    return g_out[0] == GUARD && g_out[n + 1] == GUARD && memcmp(g_out + 1, want, n) == 0;
}

static void check_q8(const char *what, size_t n, int32_t N, int32_t K) {
    uint8_t *data = g_out + 1, *scratch = (uint8_t *)g_scratch + 1;
    size_t total = 0, qs = 0, scales = 0, need = 0;
    check(ikc_q8_0_planar_packed_bytes(N, K, &total) && total == n, what, "packed_bytes");
    check(ikc_q8_0_planar_qs_plane_bytes(N, K, &qs) && qs == (size_t)N * (size_t)K, what, "qs_plane_bytes");
    check(ikc_q8_0_planar_scale_plane_bytes(N, K, &scales) && qs + scales == n, what, "scale_plane_bytes");
    check(ikc_q8_0_planar_inplace_scratch_bytes(N, K, &need) && need == (size_t)N * (size_t)K / 16, what,
          "inplace_scratch_bytes");
    put(NULL, n);
    check(ikc_q8_0_planar_pack(g_raw, data, N, K) && holds(g_packed, n), what, "pack");
    put(NULL, n);
    check(ikc_q8_0_planar_unpack(g_packed, data, N, K) && holds(g_raw, n), what, "unpack");
    put(g_raw, n);
    memset(g_scratch, GUARD, need + 2);
    check(ikc_q8_0_planar_pack_inplace(data, scratch, need, N, K) && holds(g_packed, n), what, "pack_inplace");
    check(ikc_q8_0_planar_unpack_inplace(data, scratch, need, N, K) && holds(g_raw, n), what, "unpack_inplace");
    check(all_guard(scratch - 1, 1) && all_guard(scratch + need, 1), what, "scratch bounds");
}

static void check_xetile16(const char *what, uint32_t type, size_t n, int32_t N, int32_t K) {
    const size_t band = ikc_xetile16_required_scratch_hw(type, K);
    uint8_t *data = g_out + 1;
    size_t at;
    int ok = 1;
    check(ikc_xetile16_valid_shape(type, N, K), what, "valid_shape");
    check(band * 2 * (size_t)(N / 16) == n, what, "size");
    put(NULL, n);
    for (at = 0; at < n; at += band * 2)
        ok = ok && ikc_xetile16_pack_band_out_of_place(type, g_raw + at, data + at, K);
    check(ok && holds(g_packed, n), what, "pack_band_out_of_place");
    put(NULL, n);
    for (at = 0; at < n; at += band * 2)
        ok = ok && ikc_xetile16_unpack_band_out_of_place(type, g_packed + at, data + at, K);
    check(ok && holds(g_raw, n), what, "unpack_band_out_of_place");
    put(g_raw, n);
    memset(g_scratch, GUARD, band * 2 + 2);
    check(ikc_xetile16_pack_inplace(type, data, N, K, g_scratch, band) && holds(g_packed, n), what, "pack_inplace");
    check(ikc_xetile16_unpack_inplace(type, data, N, K, g_scratch, band) && holds(g_raw, n), what, "unpack_inplace");
    check(all_guard((uint8_t *)(g_scratch + band), 2), what, "scratch bounds");
}

static void check_vectors(const char *dir) {
    static uint8_t text[MAX_VECTOR_BYTES + 1];
    const size_t size = read_file(dir, "manifest.json", text, MAX_VECTOR_BYTES);
    const char *p = strstr((const char *)text, "\"vectors\"");
    int covered[16] = {0}, q8 = 0, i;
    check(size > 0 && p, dir, "manifest.json readable");
    if (!size || !p) return;
    while ((p = strchr(p, '{')) != NULL) {
        const char *end = strchr(p, '}');
        char layout[64], type[16], raw[128], packed[128], what[160];
        int32_t N, K;
        size_t n;
        if (!end || !json_string(p, end, "layout_id", layout, sizeof layout) ||
            !json_string(p, end, "type", type, sizeof type) || !json_string(p, end, "raw_file", raw, sizeof raw) ||
            !json_string(p, end, "packed_file", packed, sizeof packed)) {
            check(0, dir, "malformed manifest entry");
            return;
        }
        N = json_int(p, end, "rows");
        K = json_int(p, end, "cols");
        snprintf(what, sizeof what, "%s %s %ldx%ld", layout, type, (long)N, (long)K);
        n = read_file(dir, raw, g_raw, sizeof g_raw);
        check(n > 0 && n == read_file(dir, packed, g_packed, sizeof g_packed) &&
                  (long)n == (long)json_int(p, end, "raw_bytes") && (long)n == (long)json_int(p, end, "packed_bytes"),
              what, "vector files");
        if (strcmp(layout, "ikc:layout/q8_0-planar@1") == 0) {
            size_t want = 0;
            if (ikc_q8_0_planar_packed_bytes(N, K, &want) && want == n) {
                check_q8(what, n, N, K);
                ++q8;
            } else {
                check(0, what, "size");
            }
        } else {
            for (i = 0; i < 16 && strcmp(type, kTypes[i].name) != 0; ++i) {}
            if (strcmp(layout, "xetile16_v0") == 0 && i < 16 && ikc_xetile16_valid_shape(kTypes[i].type, N, K) &&
                (size_t)(N / 16) * ikc_xetile16_required_scratch_hw(kTypes[i].type, K) * 2 == n) {
                check_xetile16(what, kTypes[i].type, n, N, K);
                ++covered[i];
            } else {
                check(0, what, "unknown layout or type, or wrong size");
            }
        }
        p = end;
    }
    check(q8 > 0, "q8_0-planar", "has a vector");
    for (i = 0; i < 16; ++i) check(covered[i] > 0, kTypes[i].name, "has a vector");
}

static void check_q8_refusals(void) {
    static uint8_t a[272], b[272], before[272];
    static const int32_t shapes[][2] = {{0, 64}, {-1, 64}, {2, 0}, {2, -64}, {2, 32}, {2, 96}, {2, 63}};
    uint8_t *arena = g_out; /* 136 data bytes for 2 x 64, scratch 8 bytes */
    size_t i, out;
    for (i = 0; i < sizeof a; ++i) a[i] = b[i] = before[i] = (uint8_t)(i * 7 + 1);
    for (i = 0; i < sizeof shapes / sizeof shapes[0]; ++i) {
        const int32_t N = shapes[i][0], K = shapes[i][1];
        out = 9;
        check(!ikc_q8_0_planar_shape_valid(N, K), "q8_0-planar", "bad shape");
        check(!ikc_q8_0_planar_packed_bytes(N, K, &out) && out == 0, "q8_0-planar", "bad shape: size is 0");
        check(!ikc_q8_0_planar_pack(a, b, N, K) && !ikc_q8_0_planar_unpack(a, b, N, K) &&
                  !ikc_q8_0_planar_pack_inplace(b, a, sizeof a, N, K) &&
                  !ikc_q8_0_planar_unpack_inplace(b, a, sizeof a, N, K),
              "q8_0-planar", "bad shape: refused");
    }
    check(!ikc_q8_0_planar_packed_bytes(2, 64, NULL), "q8_0-planar", "null size output");
    check(!ikc_q8_0_planar_pack(NULL, b, 2, 64) && !ikc_q8_0_planar_pack(a, NULL, 2, 64) &&
              !ikc_q8_0_planar_unpack(NULL, b, 2, 64) && !ikc_q8_0_planar_unpack(a, NULL, 2, 64) &&
              !ikc_q8_0_planar_pack_inplace(NULL, a, 8, 2, 64) && !ikc_q8_0_planar_pack_inplace(b, NULL, 8, 2, 64) &&
              !ikc_q8_0_planar_unpack_inplace(NULL, a, 8, 2, 64) &&
              !ikc_q8_0_planar_unpack_inplace(b, NULL, 8, 2, 64),
          "q8_0-planar", "null pointers");
    check(!ikc_q8_0_planar_pack_inplace(b, a, 7, 2, 64) && !ikc_q8_0_planar_unpack_inplace(b, a, 7, 2, 64),
          "q8_0-planar", "short scratch");
    check(!ikc_q8_0_planar_pack_inplace(b, a, SIZE_MAX, 2, 64) &&
              !ikc_q8_0_planar_unpack_inplace(b, a, SIZE_MAX, 2, 64),
          "q8_0-planar", "scratch range wraps");
    check(memcmp(a, before, sizeof a) == 0 && memcmp(b, before, sizeof b) == 0, "q8_0-planar", "refusals write nothing");

    for (i = 0; i < 300; ++i) arena[i] = (uint8_t)i;
    check(!ikc_q8_0_planar_pack(arena, arena, 2, 64) && !ikc_q8_0_planar_pack(arena, arena + 135, 2, 64) &&
              !ikc_q8_0_planar_unpack(arena + 135, arena, 2, 64) &&
              !ikc_q8_0_planar_pack_inplace(arena, arena + 135, 8, 2, 64) &&
              !ikc_q8_0_planar_unpack_inplace(arena + 7, arena, 8, 2, 64),
          "q8_0-planar", "overlap refused");
    for (i = 0; i < 300 && arena[i] == (uint8_t)i; ++i) {}
    check(i == 300, "q8_0-planar", "overlap writes nothing");
    check(ikc_q8_0_planar_pack(arena, arena + 136, 2, 64), "q8_0-planar", "touching buffers accepted");
    check(ikc_q8_0_planar_pack_inplace(arena + 8, arena, 8, 2, 64), "q8_0-planar", "touching scratch accepted");
}

static void check_xetile16_refusals(void) {
    static const uint32_t bad_types[] = {0, 1, 8, 13, 20, 40, 41, 43, UINT32_MAX};
    static const int32_t shapes[][2] = {{0, 256},  {-16, 256}, {15, 256}, {17, 256},
                                        {16, 0},   {16, -256}, {16, 128}, {16, 257},
                                        {16, IKC_XETILE16_MAX_K + 256}};
    size_t i, k;
    for (i = 0; i < sizeof bad_types / sizeof bad_types[0]; ++i) {
        const uint32_t t = bad_types[i];
        const ikc_xetile16_pos p = ikc_xetile16_raw_pos(t, 0);
        check(!ikc_xetile16_supported_type(t) && !ikc_xetile16_block_bytes_per_256(t) && !ikc_xetile16_block_hw(t) &&
                  !ikc_xetile16_tile_dw(t) && !ikc_xetile16_dword_fields(t) && !ikc_xetile16_bijective(t) &&
                  !ikc_xetile16_valid_shape(t, 16, 256) && !ikc_xetile16_required_scratch_hw(t, 256) &&
                  ikc_xetile16_raw_field(t, 0) == IKC_XETILE16_INVALID && p.row == IKC_XETILE16_INVALID &&
                  p.field == IKC_XETILE16_INVALID,
              "xetile16", "unknown type");
        check(!ikc_xetile16_pack_band_out_of_place(t, g_raw, g_packed, 256) &&
                  !ikc_xetile16_pack_inplace(t, g_raw, 16, 256, g_scratch, MAX_VECTOR_BYTES),
              "xetile16", "unknown type refused");
    }
    for (k = 0; k < 16; ++k) {
        const uint32_t t = kTypes[k].type;
        const char *name = kTypes[k].name;
        const size_t band = ikc_xetile16_required_scratch_hw(t, 256), bytes = band * 2;
        uint8_t *bytes_out = g_out;
        uint8_t *in_scratch = (uint8_t *)g_scratch;
        check(ikc_xetile16_bijective(t), name, "bijective");
        check(ikc_xetile16_tile_dw(t) * 4 == bytes, name, "tile_dw");
        check(ikc_xetile16_raw_field(t, ikc_xetile16_dword_fields(t)) == IKC_XETILE16_INVALID &&
                  ikc_xetile16_raw_pos(t, band).row == IKC_XETILE16_INVALID,
              name, "index out of range");
        memset(g_out, GUARD, 2 * bytes);
        memset(g_scratch, GUARD, 2 * bytes);
        for (i = 0; i < sizeof shapes / sizeof shapes[0]; ++i)
            check(!ikc_xetile16_valid_shape(t, shapes[i][0], shapes[i][1]) &&
                      !ikc_xetile16_pack_inplace(t, g_out, shapes[i][0], shapes[i][1], g_scratch, MAX_VECTOR_BYTES) &&
                      !ikc_xetile16_unpack_inplace(t, g_out, shapes[i][0], shapes[i][1], g_scratch, MAX_VECTOR_BYTES),
                  name, "bad shape refused");
        for (i = 4; i < sizeof shapes / sizeof shapes[0]; ++i)
            check(!ikc_xetile16_required_scratch_hw(t, shapes[i][1]) &&
                      !ikc_xetile16_pack_band_out_of_place(t, g_raw, g_out, shapes[i][1]) &&
                      !ikc_xetile16_unpack_band_out_of_place(t, g_raw, g_out, shapes[i][1]),
                  name, "bad K refused");
        check(!ikc_xetile16_pack_inplace(t, NULL, 16, 256, g_scratch, band) &&
                  !ikc_xetile16_unpack_inplace(t, g_out, 16, 256, NULL, band) &&
                  !ikc_xetile16_pack_band_out_of_place(t, NULL, g_out, 256) &&
                  !ikc_xetile16_pack_band_out_of_place(t, g_raw, NULL, 256) &&
                  !ikc_xetile16_unpack_band_out_of_place(t, NULL, g_out, 256) &&
                  !ikc_xetile16_unpack_band_out_of_place(t, g_raw, NULL, 256),
              name, "null pointers");
        check(!ikc_xetile16_pack_inplace(t, g_out, 16, 256, g_scratch, band - 1) &&
                  !ikc_xetile16_unpack_inplace(t, g_out, 16, 256, g_scratch, band - 1),
              name, "short scratch");
        check(!ikc_xetile16_pack_inplace(t, g_out, 16, 256, g_scratch, SIZE_MAX) &&
                  !ikc_xetile16_pack_inplace(t, g_out, 16, 256, g_scratch, SIZE_MAX / 2),
              name, "scratch range wraps");
        check(!ikc_xetile16_pack_inplace(t, in_scratch, 16, 256, g_scratch, band) &&
                  !ikc_xetile16_unpack_inplace(t, in_scratch + bytes - 1, 16, 256, g_scratch, band) &&
                  !ikc_xetile16_pack_band_out_of_place(t, bytes_out, bytes_out, 256) &&
                  !ikc_xetile16_pack_band_out_of_place(t, bytes_out, bytes_out + bytes - 1, 256) &&
                  !ikc_xetile16_unpack_band_out_of_place(t, bytes_out + bytes - 1, bytes_out, 256),
              name, "overlap refused");
        check(all_guard(g_out, 2 * bytes) && all_guard(in_scratch, 2 * bytes), name, "refusals write nothing");
        check(ikc_xetile16_pack_band_out_of_place(t, bytes_out, bytes_out + bytes, 256) &&
                  ikc_xetile16_pack_inplace(t, in_scratch + bytes, 16, 256, g_scratch, band),
              name, "touching buffers accepted");
    }
}

int main(int argc, char **argv) {
    check_vectors(argc > 1 ? argv[1] : "tools/ikc/vectors");
    check_q8_refusals();
    check_xetile16_refusals();
    printf("ikc_layouts_c99: checks=%d fails=%d\n", g_checks, g_fails);
    return g_fails ? 1 : 0;
}
