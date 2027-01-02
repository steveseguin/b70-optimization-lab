/*
 * SPDX-License-Identifier: MIT-0
 *
 * test_k5_s8x8_guard.c — Hosted ISO C99 test harness for BACKLOG K5 reference oracle.
 * Note: k5_s8x8_guard.{h,c} itself is strictly freestanding (zero libc/libm/heap).
 */

#include "k5_s8x8_guard.h"

#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* File-scope compile-time guard checks (valid combos must compile silently). */
K5_STATIC_ASSERT_GRF_WG(256, 16, 512);
K5_STATIC_ASSERT_GRF_WG(256, 16, 256);
K5_STATIC_ASSERT_GRF_WG(128, 16, 1024);
K5_STATIC_ASSERT_GRF_WG(128, 16, 512);
K5_STATIC_ASSERT_GRF_WG_NAMED(k5_sa_valid_single_sg, 256, 16, 16);
K5_STATIC_ASSERT_PREFILL_KERNEL(k5_sa_prefill_l512, 256, 16, 512, 32, 8, 4, 0, 0);

static int g_checks = 0;
static int g_failures = 0;

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        g_checks++;                                                           \
        if (!(cond)) {                                                        \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
            g_failures++;                                                     \
        }                                                                     \
    } while (0)

static uint64_t rng_next(uint64_t *s) {
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 2685821657736338717ULL;
}

static int8_t rng_i8(uint64_t *s) {
    uint8_t u = (uint8_t)(rng_next(s) & 0xFFu);
    return (u >= 128u) ? (int8_t)((int32_t)u - 256) : (int8_t)u;
}

static double u64_to_f64(uint64_t bits) {
    double d;
    memcpy(&d, &bits, sizeof(d));
    return d;
}

static uint64_t f64_to_u64(double d) {
    uint64_t bits;
    memcpy(&bits, &d, sizeof(bits));
    return bits;
}

static void fill_canary_f64(double *buf, size_t n) {
    size_t i;
    for (i = 0u; i < n; ++i) {
        buf[i] = u64_to_f64(0x7FF80000DEADBEEFULL);
    }
}

static int check_canary_f64(const double *buf, size_t n) {
    size_t i;
    for (i = 0u; i < n; ++i) {
        if (f64_to_u64(buf[i]) != 0x7FF80000DEADBEEFULL) {
            return 0;
        }
    }
    return 1;
}

static uint8_t *read_entire_file(const char *path, size_t *out_len) {
    FILE *fp = fopen(path, "rb");
    long sz;
    uint8_t *buf;
    size_t rd;
    if (!fp) {
        return NULL;
    }
    if (fseek(fp, 0, SEEK_END) != 0) {
        fclose(fp);
        return NULL;
    }
    sz = ftell(fp);
    if (sz < 0) {
        fclose(fp);
        return NULL;
    }
    if (fseek(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return NULL;
    }
    buf = (uint8_t *)malloc((size_t)sz > 0u ? (size_t)sz : 1u);
    if (!buf) {
        fclose(fp);
        return NULL;
    }
    rd = ((size_t)sz > 0u) ? fread(buf, 1u, (size_t)sz, fp) : 0u;
    fclose(fp);
    if (rd != (size_t)sz) {
        free(buf);
        return NULL;
    }
    *out_len = (size_t)sz;
    return buf;
}

static void test_targets_and_guards(void) {
    k5_target_info_t info;
    k5_kernel_desc_t desc;
    k5_guard_report_t rep;
    uint32_t hazard = 0u;
    uint32_t ws = 0u;
    uint32_t kf = 0u;

    CHECK(k5_target_get_info(K5_TARGET_BMG_G31_B70, &info) == K5_OK, "B70 target info");
    CHECK(info.xe_core_count == 32u && info.die_is_g31 == 1u &&
          info.l2_bytes == 24u * 1024u * 1024u &&
          info.l2_strip_cap_bytes == 8u * 1024u * 1024u &&
          info.is_silicon_verified == 1u, "B70 constants");

    CHECK(k5_target_get_info(K5_TARGET_BMG_G31_B65, &info) == K5_OK &&
          info.xe_core_count == 20u && info.is_silicon_verified == 0u, "B65 constants");
    CHECK(k5_target_get_info(K5_TARGET_BMG_G21_B60, &info) == K5_OK &&
          info.die_is_g31 == 0u && info.xe_core_count == 20u &&
          info.l2_strip_cap_bytes == 6u * 1024u * 1024u &&
          info.is_silicon_verified == 0u, "B60 constants");
    CHECK(k5_target_get_info(K5_TARGET_BMG_G21_B580, &info) == K5_OK &&
          info.xe_core_count == 20u && info.pin_bw_gbps == 456u &&
          info.is_silicon_verified == 0u, "B580 constants");
    CHECK(k5_target_get_info(K5_TARGET_BMG_G21_B50, &info) == K5_OK &&
          info.xe_core_count == 16u && info.pin_bw_gbps == 224u &&
          info.is_silicon_verified == 0u, "B50 constants");
    CHECK(k5_target_get_info(K5_TARGET_UNKNOWN, &info) == K5_ERR_BAD_TARGET, "unknown SKU rejected");
    CHECK(k5_target_get_info(K5_TARGET_BMG_G31_B70, NULL) == K5_ERR_NULL_PTR, "null target info");

    /* Hard 0x78000013 guard */
    CHECK(k5_validate_grf_wg(256u, 16u, 512u, &hazard) == K5_OK && hazard == 0u, "grf=256 wg=512 allowed");
    CHECK(k5_validate_grf_wg(256u, 16u, 528u, &hazard) == K5_ERR_XE2_GRF256_WG512_CRASH &&
          hazard == K5_ZE_ERR_LOAD_0X78000013, "grf=256 wg=528 triggers 0x78000013");
    CHECK(k5_validate_grf_wg(256u, 16u, 1024u, &hazard) == K5_ERR_XE2_GRF256_WG512_CRASH &&
          hazard == K5_ZE_ERR_LOAD_0X78000013, "grf=256 wg=1024 triggers 0x78000013");
    CHECK(k5_validate_grf_wg(128u, 16u, 1024u, &hazard) == K5_OK && hazard == 0u, "grf=128 wg=1024 allowed");
    CHECK(k5_validate_grf_wg(128u, 16u, 1040u, &hazard) == K5_ERR_XE2_GRF128_WG1024, "grf=128 wg=1040 rejected");
    CHECK(k5_validate_grf_wg(192u, 16u, 512u, &hazard) == K5_ERR_BAD_GRF_SIZE, "bad grf rejected");
    CHECK(k5_validate_grf_wg(256u, 8u, 256u, &hazard) == K5_ERR_BAD_SIMD_SIZE, "SIMD8 rejected");
    CHECK(k5_validate_grf_wg(256u, 32u, 512u, &hazard) == K5_ERR_BAD_SIMD_SIZE, "SIMD32 rejected");
    CHECK(k5_validate_grf_wg(256u, 16u, 0u, &hazard) == K5_ERR_BAD_WG_SIZE, "wg=0 rejected");
    CHECK(k5_validate_grf_wg(256u, 16u, 500u, &hazard) == K5_ERR_BAD_WG_SIZE, "non-multiple wg rejected");

    /* Wave slots & wave folding */
    CHECK(k5_compute_wave_slots(K5_TARGET_BMG_G31_B70, 256u, 16u, 512u, 32u, &ws, &kf) == K5_OK &&
          ws == 32u && kf == 1u, "B70 256GRF WG512 32 slots");
    CHECK(k5_compute_wave_slots(K5_TARGET_BMG_G31_B70, 256u, 16u, 512u, 48u, &ws, &kf) == K5_OK &&
          ws == 32u && kf == 2u, "B70 48 WGs => k_fold=2");
    CHECK(k5_compute_wave_slots(K5_TARGET_BMG_G31_B70, 256u, 16u, 512u, 49u, &ws, &kf) == K5_OK &&
          ws == 32u && kf == 1u, "B70 49 WGs => k_fold=1");
    CHECK(k5_compute_wave_slots(K5_TARGET_BMG_G21_B580, 256u, 16u, 512u, 30u, &ws, &kf) == K5_OK &&
          ws == 20u && kf == 2u, "B580 20 slots k_fold=2");
    CHECK(k5_compute_wave_slots(K5_TARGET_BMG_G21_B50, 256u, 16u, 512u, 24u, &ws, &kf) == K5_OK &&
          ws == 16u && kf == 2u, "B50 16 slots k_fold=2");

    /* Full kernel descriptor guard */
    memset(&desc, 0, sizeof(desc));
    desc.target = K5_TARGET_BMG_G31_B70;
    desc.grf_size = 256u;
    desc.simd_size = 16u;
    desc.wg_size = 512u;
    desc.num_sg = 32u;
    desc.sg_m_count = 8u;
    desc.sg_n_count = 4u;
    desc.uses_short_a_operand = 1u;
    CHECK(k5_validate_kernel_desc(&desc, 40u, &rep) == K5_OK &&
          rep.wave_slots == 32u && rep.acc_grfs_per_sg == 64u &&
          rep.headroom_grfs_per_sg == 192u && rep.k_fold_suggested == 2u &&
          rep.ze_hazard_code == 0u, "valid K5 kernel desc");

    /* Negative kernel desc checks */
    {
        k5_kernel_desc_t bad = desc;
        bad.wg_size = 1024u; bad.num_sg = 64u; bad.sg_m_count = 8u; bad.sg_n_count = 8u;
        CHECK(k5_validate_kernel_desc(&bad, 32u, &rep) == K5_ERR_XE2_GRF256_WG512_CRASH &&
              rep.ze_hazard_code == K5_ZE_ERR_LOAD_0X78000013, "desc grf=256 wg=1024");

        bad = desc;
        bad.wg_size = 256u; bad.num_sg = 16u; bad.sg_m_count = 4u; bad.sg_n_count = 4u;
        CHECK(k5_validate_kernel_desc(&bad, 32u, &rep) == K5_ERR_LOCAL256_REJECTED, "desc Local=256 rejected");

        bad = desc;
        bad.grf_size = 128u;
        CHECK(k5_validate_kernel_desc(&bad, 32u, &rep) == K5_ERR_BAD_GRF_SIZE, "desc 128GRF rejected for K5 prefill");

        bad = desc;
        bad.num_sg = 16u;
        CHECK(k5_validate_kernel_desc(&bad, 32u, &rep) == K5_ERR_BAD_NUM_SG, "desc num_sg mismatch");

        bad = desc;
        bad.sg_m_count = 4u; bad.sg_n_count = 8u;
        CHECK(k5_validate_kernel_desc(&bad, 32u, &rep) == K5_ERR_BAD_SG_LAYOUT, "desc 4x8 layout rejected");

        bad = desc;
        bad.slm_bytes = 1u;
        CHECK(k5_validate_kernel_desc(&bad, 32u, &rep) == K5_ERR_SLM_FORBIDDEN, "desc non-zero SLM rejected");

        bad = desc;
        bad.spill_bytes = 4u;
        CHECK(k5_validate_kernel_desc(&bad, 32u, &rep) == K5_ERR_SPILL_NONZERO, "desc spill rejected");

        bad = desc;
        bad.private_bytes = 8u;
        CHECK(k5_validate_kernel_desc(&bad, 32u, &rep) == K5_ERR_SPILL_NONZERO, "desc private rejected");

        bad = desc;
        bad.scratch_bytes = 16u;
        CHECK(k5_validate_kernel_desc(&bad, 32u, &rep) == K5_ERR_SPILL_NONZERO, "desc scratch rejected");

        bad = desc;
        bad.extra_weight_vram_bytes = 1u;
        CHECK(k5_validate_kernel_desc(&bad, 32u, &rep) == K5_ERR_EXTRA_VRAM_FORBIDDEN, "desc extra VRAM rejected");

        bad = desc;
        bad.uses_short_a_operand = 0u;
        CHECK(k5_validate_kernel_desc(&bad, 32u, &rep) == K5_ERR_BAD_DPAS_A_OPERAND, "desc non-short A rejected");

        bad = desc;
        bad.uses_w4a4 = 1u;
        CHECK(k5_validate_kernel_desc(&bad, 32u, &rep) == K5_ERR_W4A4_FORBIDDEN, "desc W4A4 rejected");

        bad = desc;
        bad.uses_fp64_spv = 1u;
        CHECK(k5_validate_kernel_desc(&bad, 32u, &rep) == K5_ERR_FP64_SPV_FORBIDDEN, "desc FP64 .spv rejected");
    }

    /* L2 strip planner */
    {
        k5_l2_strip_plan_t lp;
        CHECK(k5_plan_l2_strip(K5_TARGET_BMG_G31_B70, 1024u, 4096u, &lp) == K5_OK &&
              lp.permanent_extra_vram_bytes == 0u && lp.fits_l2_cap == 1u, "B70 4 MiB L2 strip fits");
        CHECK(k5_plan_l2_strip(K5_TARGET_BMG_G21_B580, 1536u, 4096u, &lp) == K5_ERR_L2_STRIP_TOO_LARGE,
              "B580 >6 MiB L2 strip rejected");
        CHECK(k5_plan_l2_strip(K5_TARGET_BMG_G31_B70, UINT32_MAX, 4096u, &lp) == K5_ERR_L2_STRIP_TOO_LARGE,
              "L2 strip >8 MiB rejected");
        CHECK(k5_plan_l2_strip(K5_TARGET_BMG_G31_B70, UINT32_MAX, UINT32_MAX, &lp) == K5_ERR_OVERFLOW,
              "L2 strip uint64 overflow caught");
    }
}

static void test_16r8x1c_and_8r16x1c_layouts(void) {
    uint32_t r, c;
    int8_t buf[16 * 64];
    int8_t out[16 * 64];
    k5_vnni_b_16r8x1c_t btile;
    k5_vnni_a_8r16x1c_t atile;

    /* Exhaustive single-impulse permutation test over all 16 x 32 = 512 slots */
    for (r = 0u; r < 16u; ++r) {
        for (c = 0u; c < 32u; ++c) {
            uint32_t rr, cc;
            int ok = 1;
            memset(buf, 0, sizeof(buf));
            memset(out, 0x5A, sizeof(out));
            buf[r * 64u + c] = -128;
            if (k5_b_pack_16r8x1c_tile(buf, 16u, 32u, 64u, 0u, 0u,
                                       K5_ALIGN_HW_2D_BLOCK, 0x1000u, &btile) != K5_OK) {
                ok = 0;
            }
            if (k5_b_unpack_16r8x1c_tile(&btile, out, 16u, 32u, 64u, 0u, 0u) != K5_OK) {
                ok = 0;
            }
            for (rr = 0u; rr < 16u && ok; ++rr) {
                for (cc = 0u; cc < 32u && ok; ++cc) {
                    int8_t want = (rr == r && cc == c) ? -128 : 0;
                    int8_t ext = 1;
                    if (out[rr * 64u + cc] != want) ok = 0;
                    if (k5_b_extract_i8_16r8x1c(&btile, rr, cc, &ext) != K5_OK || ext != want) ok = 0;
                }
            }
            if (!ok) {
                CHECK(0, "16r8x1c single-impulse permutation failed");
                return;
            }
        }
    }
    CHECK(1, "16r8x1c exhaustive 512 single-impulse checks passed");

    /* Tail zero-padding check on unaligned 11x29 */
    memset(buf, 0x7E, sizeof(buf));
    for (r = 0u; r < 11u; ++r) {
        for (c = 0u; c < 29u; ++c) {
            buf[r * 32u + c] = (int8_t)((int32_t)((r * 29u + c) % 255u) - 128);
        }
    }
    CHECK(k5_b_pack_16r8x1c_tile(buf, 11u, 29u, 32u, 0u, 0u, K5_ALIGN_ANY, 3u, &btile) == K5_OK,
          "unaligned 11x29 16r8x1c pack");
    for (r = 0u; r < 16u; ++r) {
        for (c = 0u; c < 32u; ++c) {
            int8_t val = 0;
            CHECK(k5_b_extract_i8_16r8x1c(&btile, r, c, &val) == K5_OK, "extract valid/oob");
            if (r >= 11u || c >= 29u) {
                CHECK(val == 0, "16r8x1c OOB zero-filled");
            } else {
                CHECK(val == buf[r * 32u + c], "16r8x1c in-bounds exact");
            }
        }
    }

    /* Full-matrix oracle round-trip for odd shape 33x65 */
    {
        uint64_t rng = 0x123456789ABCDEF0ULL;
        const uint32_t N = 33u, K = 65u, ldb = 70u;
        int8_t src[33 * 70];
        int8_t dst[33 * 70];
        k5_vnni_b_16r8x1c_t tiles[3 * 3];
        size_t n_tiles = 0u;
        size_t i;
        for (i = 0u; i < sizeof(src); ++i) src[i] = rng_i8(&rng);
        memset(dst, 0x33, sizeof(dst));
        CHECK(k5_b_pack_16r8x1c_matrix(src, N, K, ldb, tiles, 9u, &n_tiles) == K5_OK && n_tiles == 9u,
              "full matrix 16r8x1c pack");
        CHECK(k5_b_unpack_16r8x1c_matrix(tiles, n_tiles, dst, N, K, ldb) == K5_OK,
              "full matrix 16r8x1c unpack");
        for (r = 0u; r < N; ++r) {
            CHECK(memcmp(src + r * ldb, dst + r * ldb, K) == 0, "matrix row exact");
        }
        CHECK(k5_b_pack_16r8x1c_matrix(src, N, K, ldb, tiles, 8u, &n_tiles) == K5_ERR_BUFFER_TOO_SMALL,
              "matrix pack too small");
    }

    /* 8r16x1c A-operand round-trip + tail zero-padding */
    memset(buf, 0x77, sizeof(buf));
    memset(out, 0x22, sizeof(out));
    for (r = 0u; r < 5u; ++r) {
        for (c = 0u; c < 19u; ++c) {
            buf[r * 24u + c] = (int8_t)((int32_t)((r * 19u + c) % 255u) - 128);
        }
    }
    CHECK(k5_a_pack_8r16x1c_tile(buf, 5u, 19u, 24u, 0u, 0u, K5_ALIGN_ANY, 5u, &atile) == K5_OK,
          "8r16x1c odd pack");
    CHECK(k5_a_unpack_8r16x1c_tile(&atile, out, 5u, 19u, 24u, 0u, 0u) == K5_OK,
          "8r16x1c odd unpack");
    for (r = 0u; r < 5u; ++r) {
        CHECK(memcmp(buf + r * 24u, out + r * 24u, 19u) == 0, "8r16x1c row exact");
    }
    CHECK(atile.words[5u * 16u] == 0u && atile.words[0u * 16u + 15u] == 0u, "8r16x1c OOB zero-filled");

    /* Canary untouched on error */
    memset(&btile, 0xA5, sizeof(btile));
    CHECK(k5_b_pack_16r8x1c_tile(buf, 16u, 32u, 16u, 0u, 0u, K5_ALIGN_ANY, 0x1000u, &btile) == K5_ERR_BAD_STRIDE,
          "16r8x1c bad stride");
    {
        size_t i;
        const uint8_t *p = (const uint8_t *)&btile;
        int untouched = 1;
        for (i = 0u; i < sizeof(btile); ++i) {
            if (p[i] != 0xA5u) untouched = 0;
        }
        CHECK(untouched, "16r8x1c output untouched on error");
    }
    CHECK(k5_b_pack_16r8x1c_tile(buf, 16u, 32u, 64u, 0u, 0u, K5_ALIGN_HW_2D_BLOCK, 0x1001u, &btile) == K5_ERR_BAD_ALIGN,
          "16r8x1c unaligned base");
    CHECK(k5_b_pack_16r8x1c_tile(buf, 16u, 32u, 48u, 0u, 0u, K5_ALIGN_HW_2D_BLOCK, 0x1000u, &btile) == K5_ERR_BAD_ALIGN,
          "16r8x1c unaligned pitch");
    CHECK(k5_b_pack_16r8x1c_tile(buf, 16u, 30u, 64u, 0u, 0u, K5_ALIGN_HW_2D_BLOCK, 0x1000u, &btile) == K5_ERR_BAD_SHAPE,
          "16r8x1c K%4!=0");
    CHECK(k5_b_pack_16r8x1c_tile(buf, 16u, 32u, 64u, 0u, 2u, K5_ALIGN_HW_2D_BLOCK, 0x1000u, &btile) == K5_ERR_BAD_ALIGN,
          "16r8x1c k0%4!=0");
    CHECK(k5_b_pack_16r8x1c_tile(buf, 16u, 32u, 64u, 16u, 0u, K5_ALIGN_ANY, 0x1000u, &btile) == K5_ERR_OOB_TILE,
          "16r8x1c n0 OOB");
}

static void test_quant_dot_dpas_and_gemm(void) {
    /* Exhaustive 256 x 256 single-element s8 x s8 */
    {
        int32_t a_i, b_i;
        int ok = 1;
        for (a_i = -128; a_i <= 127 && ok; ++a_i) {
            for (b_i = -128; b_i <= 127 && ok; ++b_i) {
                int8_t av = (int8_t)a_i;
                int8_t bv = (int8_t)b_i;
                int32_t got = 0;
                uint32_t sat = 1u;
                if (k5_dot_s8s8_i32(&av, &bv, 1u, K5_ACC_FAIL_CLOSED_I32, &got, &sat) != K5_OK ||
                    got != (a_i * b_i) || sat != 0u) {
                    ok = 0;
                }
            }
        }
        CHECK(ok, "exhaustive 65536 s8 x s8 products exact");
    }

    /* INT32 overflow & saturation boundary (-128 * -128 and -128 * 127) */
    {
        const uint32_t Kmax = 132105u;
        int8_t *a = (int8_t *)malloc(Kmax);
        int8_t *b = (int8_t *)malloc(Kmax);
        int32_t out32 = 12345;
        int64_t out64 = 0;
        uint32_t sat = 0u;
        CHECK(a != NULL && b != NULL, "alloc overflow vectors");
        memset(a, 0x80, Kmax); /* -128 */
        memset(b, 0x80, Kmax); /* -128 */
        CHECK(k5_dot_s8s8_i32(a, b, 131071u, K5_ACC_FAIL_CLOSED_I32, &out32, &sat) == K5_OK &&
              out32 == 131071 * 16384 && sat == 0u, "K=131071 just below INT32_MAX");
        out32 = 777;
        CHECK(k5_dot_s8s8_i32(a, b, 131072u, K5_ACC_FAIL_CLOSED_I32, &out32, &sat) == K5_ERR_INT32_OVERFLOW &&
              out32 == 777 && sat == 1u, "K=131072 fail-closed leaves out untouched");
        CHECK(k5_dot_s8s8_i32(a, b, 131072u, K5_ACC_SATURATE_I32, &out32, &sat) == K5_OK &&
              out32 == INT32_MAX && sat == 1u, "K=131072 saturates to INT32_MAX");
        CHECK(k5_dot_s8s8_i64(a, b, 131072u, &out64) == K5_OK && out64 == 2147483648LL,
              "K=131072 exact i64");

        memset(b, 0x7F, Kmax); /* +127 */
        CHECK(k5_dot_s8s8_i32(a, b, 132104u, K5_ACC_FAIL_CLOSED_I32, &out32, &sat) == K5_OK &&
              out32 == -2147482624 && sat == 0u, "K=132104 just above INT32_MIN");
        out32 = -777;
        CHECK(k5_dot_s8s8_i32(a, b, 132105u, K5_ACC_FAIL_CLOSED_I32, &out32, &sat) == K5_ERR_INT32_OVERFLOW &&
              out32 == -777 && sat == 1u, "K=132105 neg fail-closed");
        CHECK(k5_dot_s8s8_i32(a, b, 132105u, K5_ACC_SATURATE_I32, &out32, &sat) == K5_OK &&
              out32 == INT32_MIN && sat == 1u, "K=132105 saturates to INT32_MIN");
        free(a);
        free(b);
    }

    /* Symmetric quantization checks */
    {
        double src[3 * 5] = {
            0.0, 0.0, 0.0, 0.0, 0.0,
            -12.7, 0.0, 6.35, -3.175, 12.7,
            1e-323, -1e-323, 0.0, 0.0, 0.0
        };
        int8_t q[3 * 5];
        double sc[3];
        CHECK(k5_quant_rows_sym_i8_f64(src, 3u, 5u, 5u, q, 5u, sc) == K5_OK, "sym quant OK");
        CHECK(sc[0] == 1.0 && q[0] == 0 && q[4] == 0, "zero row scale=1.0");
        CHECK(q[5] == -127 && q[6] == 0 && q[9] == 127, "normal row clamped [-127,127]");
        CHECK(sc[2] == 1.0 && q[10] == 0 && q[11] == 0, "subnormal underflow guarded");
        src[7] = u64_to_f64(0x7FF8000000000001ULL);
        memset(q, 0x55, sizeof(q));
        CHECK(k5_quant_rows_sym_i8_f64(src, 3u, 5u, 5u, q, 5u, sc) == K5_ERR_NONFINITE &&
              q[0] == 0x55, "sym quant NaN leaves output untouched");
    }

    /* dpas.8x8 overflow fail-closed check (even when acc_out_i32 == NULL) */
    {
        k5_vnni_a_8r16x1c_t at;
        k5_vnni_b_16r8x1c_t bt;
        int64_t acc_in[8 * 16];
        int64_t acc_out[8 * 16];
        size_t i;
        memset(&at, 0, sizeof(at));
        memset(&bt, 0, sizeof(bt));
        for (i = 0u; i < 8u * 16u; ++i) {
            acc_in[i] = (int64_t)INT32_MAX;
            acc_out[i] = 99;
        }
        at.words[0] = 0x0001u;
        bt.words[0] = 0x00000001u;
        CHECK(k5_dpas_8x8_s8s8_tile_i32(&at, &bt, acc_in, K5_ACC_FAIL_CLOSED_I32,
                                        acc_out, NULL, NULL) == K5_ERR_INT32_OVERFLOW &&
              acc_out[0] == 99, "dpas fail-closed rejects overflow even with NULL i32 out");
    }

    /* GEMM parity: tiled 16r8x1c vs naive ref bit-for-bit across shapes */
    {
        static const struct {
            uint32_t M, N, K, lda, ldb, ldc, align;
        } shapes[] = {
            { 1u, 1u, 1u, 1u, 1u, 1u, K5_ALIGN_ANY },
            { 7u, 15u, 31u, 35u, 39u, 19u, K5_ALIGN_ANY },
            { 8u, 16u, 32u, 64u, 64u, 16u, K5_ALIGN_HW_2D_BLOCK },
            { 13u, 19u, 37u, 41u, 43u, 23u, K5_ALIGN_ANY },
            { 32u, 64u, 128u, 128u, 128u, 64u, K5_ALIGN_HW_2D_BLOCK },
            { 256u, 128u, 64u, 64u, 64u, 128u, K5_ALIGN_HW_FULL_TILE }
        };
        uint64_t rng = 0xCAFEBABE12345678ULL;
        size_t s;
        for (s = 0u; s < sizeof(shapes) / sizeof(shapes[0]); ++s) {
            uint32_t M = shapes[s].M, N = shapes[s].N, K = shapes[s].K;
            size_t lda = shapes[s].lda, ldb = shapes[s].ldb, ldc = shapes[s].ldc;
            int8_t *A = (int8_t *)malloc((size_t)M * lda);
            int8_t *B = (int8_t *)malloc((size_t)N * ldb);
            double *asc = (double *)malloc((size_t)M * sizeof(double));
            double *bsc = (double *)malloc((size_t)N * sizeof(double));
            double *cref = (double *)malloc((size_t)M * ldc * sizeof(double));
            double *ctile = (double *)malloc((size_t)M * ldc * sizeof(double));
            k5_gemm_stats_t sr, st;
            size_t i;
            uint32_t m;
            for (i = 0u; i < (size_t)M * lda; ++i) A[i] = rng_i8(&rng);
            for (i = 0u; i < (size_t)N * ldb; ++i) B[i] = rng_i8(&rng);
            for (m = 0u; m < M; ++m) asc[m] = ((double)((int32_t)m - 3)) * 0.03125;
            for (i = 0u; i < N; ++i) bsc[i] = ((double)((int32_t)i + 1)) * 0.015625;
            fill_canary_f64(cref, (size_t)M * ldc);
            fill_canary_f64(ctile, (size_t)M * ldc);

            CHECK(k5_gemm_s8s8_ref_f64(A, B, asc, bsc, M, N, K, lda, ldb, ldc,
                                       K5_ACC_FAIL_CLOSED_I32, cref, &sr) == K5_OK, "gemm ref OK");
            CHECK(k5_gemm_s8s8_16r8x1c_f64(A, B, asc, bsc, M, N, K, lda, ldb, ldc,
                                           shapes[s].align, 0x10000u, 0x20000u,
                                           K5_ACC_FAIL_CLOSED_I32, ctile, &st) == K5_OK, "gemm 16r8x1c OK");
            CHECK(memcmp(cref, ctile, (size_t)M * ldc * sizeof(double)) == 0,
                  "gemm 16r8x1c bit-exact vs ref (incl. padding canary untouched)");
            CHECK(sr.min_acc_i64 == st.min_acc_i64 && sr.max_acc_i64 == st.max_acc_i64 &&
                  sr.saturated_cells == st.saturated_cells, "gemm stats exact");

            /* Inject NaN scale and assert canary preserved */
            if (s == 2u) {
                fill_canary_f64(ctile, (size_t)M * ldc);
                asc[0] = u64_to_f64(0x7FF8000000000001ULL);
                CHECK(k5_gemm_s8s8_16r8x1c_f64(A, B, asc, bsc, M, N, K, lda, ldb, ldc,
                                               shapes[s].align, 0x10000u, 0x20000u,
                                               K5_ACC_FAIL_CLOSED_I32, ctile, NULL) == K5_ERR_NONFINITE &&
                      check_canary_f64(ctile, (size_t)M * ldc), "gemm NaN scale leaves C untouched");
                asc[0] = 1e200;
                bsc[0] = 1e200;
                A[0] = 1; B[0] = 1;
                CHECK(k5_gemm_s8s8_16r8x1c_f64(A, B, asc, bsc, M, N, K, lda, ldb, ldc,
                                               shapes[s].align, 0x10000u, 0x20000u,
                                               K5_ACC_FAIL_CLOSED_I32, ctile, NULL) == K5_ERR_NONFINITE &&
                      check_canary_f64(ctile, (size_t)M * ldc), "gemm fp64 overflow leaves C untouched");
            }

            free(A); free(B); free(asc); free(bsc); free(cref); free(ctile);
        }
    }
}

static void test_tile_mapper_bijectivity(void) {
    static const struct { uint32_t M, N, gm; } cases[] = {
        { 1u, 1u, 8u },
        { 256u, 128u, 8u },
        { 257u, 129u, 8u },
        { 1792u, 384u, 8u },   /* 7 x 3 */
        { 2048u, 1024u, 8u },  /* 8 x 8 */
        { 2304u, 1408u, 8u },  /* 9 x 11 */
        { 4352u, 640u, 4u }    /* 17 x 5, group_m=4 */
    };
    size_t ci;
    for (ci = 0u; ci < sizeof(cases) / sizeof(cases[0]); ++ci) {
        uint32_t M = cases[ci].M, N = cases[ci].N, gm = cases[ci].gm;
        uint32_t nm = (M + 255u) / 256u;
        uint32_t nn = (N + 127u) / 128u;
        uint32_t total = nm * nn;
        uint8_t *seen = (uint8_t *)calloc(total, 1u);
        uint32_t pid;
        uint64_t covered_cells = 0u;
        for (pid = 0u; pid < total; ++pid) {
            uint32_t sg;
            uint64_t wg_cells = 0u;
            for (sg = 0u; sg < 32u; ++sg) {
                k5_tile_map_req_t req;
                k5_tile_map_out_t out;
                memset(&req, 0, sizeof(req));
                req.target = (ci % 2u == 0u) ? K5_TARGET_BMG_G31_B70 : K5_TARGET_BMG_G21_B580;
                req.M = M; req.N = N; req.K = 64u;
                req.group_size_m = gm;
                req.sg_m_count = 8u; req.sg_n_count = 4u;
                req.wg_size = 512u; req.simd_size = 16u; req.grf_size = 256u;
                req.pid = pid; req.sg_id = sg;
                req.lda_bytes = 64u; req.ldb_bytes = 64u; req.ldc_elems = N;
                req.base_a_addr = 0x10000u; req.base_b_addr = 0x20000u; req.base_c_addr = 0x30000u;
                req.align_mode = K5_ALIGN_HW_2D_BLOCK;
                CHECK(k5_tile_map(&req, &out) == K5_OK, "tile_map OK");
                if (sg == 0u) {
                    uint32_t key = out.tile_m * nn + out.tile_n;
                    CHECK(out.tile_m < nm && out.tile_n < nn && seen[key] == 0u, "swizzle bijective");
                    seen[key] = 1u;
                }
                CHECK(out.acc_grfs_per_sg == 64u && out.headroom_grfs_per_sg == 192u, "64 acc GRFs");
                wg_cells += (uint64_t)out.valid_m * (uint64_t)out.valid_n;
            }
            covered_cells += wg_cells;
        }
        CHECK(covered_cells == (uint64_t)M * (uint64_t)N, "exact tile coverage == M*N");
        free(seen);
    }

    /* Check rejected Local=256 and bad align/stride/oob */
    {
        k5_tile_map_req_t req;
        k5_tile_map_out_t out;
        memset(&req, 0, sizeof(req));
        req.target = K5_TARGET_BMG_G31_B70;
        req.M = 512u; req.N = 512u; req.K = 64u;
        req.sg_m_count = 4u; req.sg_n_count = 4u;
        req.wg_size = 256u; req.simd_size = 16u; req.grf_size = 256u;
        req.lda_bytes = 64u; req.ldb_bytes = 64u; req.ldc_elems = 512u;
        req.align_mode = K5_ALIGN_HW_FULL_TILE;
        CHECK(k5_tile_map(&req, &out) == K5_ERR_LOCAL256_REJECTED, "tile_map rejects Local=256");

        req.sg_m_count = 8u; req.sg_n_count = 4u; req.wg_size = 512u;
        req.ldc_elems = 511u;
        CHECK(k5_tile_map(&req, &out) == K5_ERR_BAD_STRIDE, "tile_map rejects bad ldc");
        req.ldc_elems = 512u;
        req.base_a_addr = 0x1002u;
        CHECK(k5_tile_map(&req, &out) == K5_ERR_BAD_ALIGN, "tile_map rejects bad base_a");
        req.base_a_addr = 0x1000u;
        req.base_c_addr = 0x3002u;
        CHECK(k5_tile_map(&req, &out) == K5_ERR_BAD_ALIGN, "tile_map rejects bad base_c");
    }
}

static void test_l2_strip_boundary(void) {
    k5_l2_strip_plan_t lp;
    /* Exact 8 MiB on B70 (no extra bytes for scales -> exceeds cap by 64 B!) */
    CHECK(k5_plan_l2_strip(K5_TARGET_BMG_G31_B70, 2048u, 4096u, &lp) == K5_ERR_L2_STRIP_TOO_LARGE,
          "B70 8 MiB weights + 8 KiB scales exceeds 8 MiB cap");
    CHECK(k5_plan_l2_strip(K5_TARGET_BMG_G31_B70, 2046u, 4096u, &lp) == K5_OK &&
          lp.total_strip_bytes == 2046ULL * 4096ULL + 8192ULL &&
          lp.permanent_extra_vram_bytes == 0u, "B70 2046x4096 fits exactly inside 8 MiB");
}

static void test_ikcvec_packs(void) {
    static const char *packs[] = {
        "vectors/k5_16r8x1c_and_gemm_v2.ikcvec",
        "vectors/k5_tile_and_grf_guard_v2.ikcvec"
    };
    double scratch_f64[4096];
    int8_t scratch_i8[8192];
    size_t p;
    size_t total_vec_bytes = 0u;

    for (p = 0u; p < sizeof(packs) / sizeof(packs[0]); ++p) {
        size_t len = 0u;
        uint8_t *blob = read_entire_file(packs[p], &len);
        k5_vec_report_t rep;
        k5_status_t st;

        CHECK(blob != NULL, "read .ikcvec pack");
        if (!blob) continue;
        total_vec_bytes += len;

        st = k5_vec_verify_pack(blob, len, K5_VEC_PACK_S8X8_PREFILL,
                                scratch_f64, 4096u, scratch_i8, 8192u, &rep);
        if (st != K5_OK) {
            fprintf(stderr, "Pack %s failed case %u with %s (%d)\n",
                    packs[p], rep.first_failed_case_id,
                    k5_status_str(st), (int)st);
        }
        CHECK(st == K5_OK && rep.cases_passed == rep.cases_total &&
              rep.positive_cases > 0u && rep.negative_cases > 0u,
              ".ikcvec pack verified");

        /* Tamper negative controls */
        if (p == 1u) {
            blob[0] ^= 0x01u;
            CHECK(k5_vec_verify_pack(blob, len, K5_VEC_PACK_S8X8_PREFILL,
                                     scratch_f64, 4096u, scratch_i8, 8192u, &rep) == K5_ERR_VEC_BAD_MAGIC,
                  "tampered magic rejected");
            blob[0] ^= 0x01u;

            blob[28] ^= 0x80u;
            CHECK(k5_vec_verify_pack(blob, len, K5_VEC_PACK_S8X8_PREFILL,
                                     scratch_f64, 4096u, scratch_i8, 8192u, &rep) == K5_ERR_VEC_BAD_CRC,
                  "tampered header CRC rejected");
            blob[28] ^= 0x80u;

            CHECK(k5_vec_verify_pack(blob, len, 999u,
                                     scratch_f64, 4096u, scratch_i8, 8192u, &rep) == K5_ERR_VEC_BAD_FORMAT,
                  "wrong pack_id rejected");
            CHECK(k5_vec_verify_pack(blob, len - 1u, K5_VEC_PACK_S8X8_PREFILL,
                                     scratch_f64, 4096u, scratch_i8, 8192u, &rep) == K5_ERR_VEC_BAD_FORMAT,
                  "truncated pack rejected");

            /* Flip 1 bit in first golden byte of case 101 */
            {
                k5_vec_pack_hdr_t hdr;
                k5_vec_case_entry_t ce;
                CHECK(k5_vec_parse_header(blob, len, K5_VEC_PACK_S8X8_PREFILL, &hdr) == K5_OK, "parse hdr");
                CHECK(k5_vec_parse_case(blob, len, &hdr, 0u, &ce) == K5_OK, "parse case 0");
                blob[ce.golden_offset] ^= 0x01u;
                CHECK(k5_vec_verify_pack(blob, len, K5_VEC_PACK_S8X8_PREFILL,
                                         scratch_f64, 4096u, scratch_i8, 8192u, &rep) == K5_ERR_VEC_BAD_CRC,
                      "tampered golden CRC rejected");
                blob[ce.golden_offset] ^= 0x01u;
            }
        }
        free(blob);
    }
    CHECK(total_vec_bytes < 1024u * 1024u, "total .ikcvec bytes < 1 MiB");
}

int main(void) {
    test_targets_and_guards();
    test_l2_strip_boundary();
    test_16r8x1c_and_8r16x1c_layouts();
    test_quant_dot_dpas_and_gemm();
    test_tile_mapper_bijectivity();
    test_ikcvec_packs();

    if (g_failures != 0) {
        fprintf(stderr, "FAILED: %d/%d checks failed.\n", g_failures, g_checks);
        return 1;
    }
    printf("PASS: %d/%d checks passed (0 failures).\n", g_checks, g_checks);
    return 0;
}
