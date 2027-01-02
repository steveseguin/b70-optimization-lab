/* SPDX-License-Identifier: MIT-0 */
/*
 * Zero-heap standalone pure C99 self-test for ikc_core.h and ikc_conformance.h.
 */
#include "ikc_core.h"
#include "ikc_conformance.h"
#include "ikc_q8_0_planar.h"
#include "ikc_xetile16.h"

#include <stdio.h>

static int g_checks = 0;
static int g_fails = 0;

static void check(int cond, const char *label) {
    ++g_checks;
    if (!cond) {
        ++g_fails;
        fprintf(stderr, "FAIL: %s\n", label);
    }
}

static void test_version_and_status(void) {
    check(IKC_VERSION_MAJOR == 2 && IKC_VERSION_MINOR == 0 && IKC_VERSION_PATCH == 0,
          "version macros");
    check(IKC_ABI_VERSION == 2u, "abi version");
    check(strcmp(IKC_VERSION_STRING, "2.0.0") == 0, "version string");
    check(strcmp(ikc_status_str(IKC_OK), "ok") == 0, "status ok string");
    check(strcmp(ikc_status_str(IKC_ERR_NONFINITE), "non-finite value") == 0, "status nonfinite string");
    check(strcmp(ikc_status_str(9999), "unknown status") == 0, "status unknown string");
#ifdef IKC_HOST_ONLY
    check(IKC_CONFIG_HOST_ONLY == 1, "host_only flag enabled");
#else
    check(IKC_CONFIG_HOST_ONLY == 0, "host_only flag disabled");
#endif
#ifdef IKC_NO_FMA
    check(IKC_CONFIG_NO_FMA == 1, "no_fma flag enabled");
#else
    check(IKC_CONFIG_NO_FMA == 0, "no_fma flag disabled");
#endif
}

static void test_ieee_and_fma(void) {
    const float pos_zero = ikc_bits_to_f32(UINT32_C(0x00000000));
    const float neg_zero = ikc_bits_to_f32(UINT32_C(0x80000000));
    const float pos_inf = ikc_bits_to_f32(UINT32_C(0x7F800000));
    const float neg_inf = ikc_bits_to_f32(UINT32_C(0xFF800000));
    const float qnan = ikc_bits_to_f32(UINT32_C(0x7FC00001));
    const float one = 1.0f;
    const float one_plus_eps = ikc_bits_to_f32(ikc_f32_to_bits(1.0f) + 1u);
    const float min_sub = ikc_bits_to_f32(1u);
    const float neg_min_sub = ikc_bits_to_f32(UINT32_C(0x80000001));
    const float a = 1.0f + ikc_bits_to_f32(UINT32_C(0x39000000)); /* 1 + 2^-13 */
    const float b = 1.0f - ikc_bits_to_f32(UINT32_C(0x39000000)); /* 1 - 2^-13 */
    const float c = -1.0f;
    const float res_mul_add = ikc_mul_add_f32(a, b, c);
    uint32_t ulp = 99u;

    check(ikc_f32_is_finite(pos_zero) && ikc_f32_is_finite(neg_zero) && ikc_f32_is_finite(min_sub),
          "f32 finite basic");
    check(!ikc_f32_is_finite(pos_inf) && !ikc_f32_is_finite(neg_inf) && !ikc_f32_is_finite(qnan),
          "f32 nonfinite detection");
    check(ikc_f32_is_inf(pos_inf) && ikc_f32_is_inf(neg_inf) && !ikc_f32_is_inf(qnan),
          "f32 inf detection");
    check(ikc_f32_is_nan(qnan) && !ikc_f32_is_nan(pos_inf), "f32 nan detection");
    check(!ikc_f32_signbit(pos_zero) && ikc_f32_signbit(neg_zero), "f32 signbit zero");
    check(ikc_f32_to_bits(ikc_f32_abs(neg_inf)) == UINT32_C(0x7F800000), "f32 abs");

    check(ikc_f64_is_finite(0.0) && !ikc_f64_is_finite(ikc_bits_to_f64(UINT64_C(0x7FF0000000000000))),
          "f64 finite/inf");
    check(ikc_f64_is_inf(ikc_bits_to_f64(UINT64_C(0xFFF0000000000000))), "f64 neg inf");
    check(ikc_f64_is_nan(ikc_bits_to_f64(UINT64_C(0x7FF8000000000001))), "f64 nan");

    check(ikc_f32_ulp_diff(pos_zero, neg_zero, &ulp) == IKC_OK && ulp == 0u, "ulp +0 vs -0");
    check(ikc_f32_ulp_diff(one, one_plus_eps, &ulp) == IKC_OK && ulp == 1u, "ulp 1 vs 1+eps");
    check(ikc_f32_ulp_diff(min_sub, neg_min_sub, &ulp) == IKC_OK && ulp == 2u, "ulp across zero");
    check(ikc_f32_ulp_diff(qnan, one, &ulp) == IKC_ERR_NONFINITE && ulp == UINT32_MAX, "ulp nan reject");
    check(ikc_f32_ulp_diff(pos_inf, one, &ulp) == IKC_ERR_NONFINITE && ulp == UINT32_MAX, "ulp inf reject");
    check(ikc_f32_ulp_diff(one, one, NULL) == IKC_ERR_NULL, "ulp null reject");

#ifdef IKC_NO_FMA
    check(ikc_f32_to_bits(res_mul_add) == UINT32_C(0x00000000), "mul_add_f32 unfused under IKC_NO_FMA");
#else
    check(res_mul_add < 0.0f, "mul_add_f32 retains low bit without IKC_NO_FMA");
#endif
}

static void test_fp16_exhaustive_and_rne(void) {
    uint32_t raw;
    int roundtrip_ok = 1;
    int nan_ok = 1;
    for (raw = 0u; raw <= 0xFFFFu; ++raw) {
        const uint16_t h = (uint16_t)raw;
        const float f = ikc_fp16_to_f32(h);
        const uint16_t back = ikc_f32_to_fp16_rne(f);
        const uint16_t exp = (uint16_t)((h >> 10) & 0x1Fu);
        const uint16_t mant = (uint16_t)(h & 0x03FFu);
        if (exp == 0x1Fu && mant != 0u) {
            if (((back >> 10) & 0x1Fu) != 0x1Fu || (back & 0x03FFu) == 0u ||
                (back & 0x0200u) == 0u || (back & 0x8000u) != (h & 0x8000u)) {
                nan_ok = 0;
            }
        } else if (back != h) {
            roundtrip_ok = 0;
        }
    }
    check(roundtrip_ok, "fp16 exhaustive 65536 roundtrip");
    check(nan_ok, "fp16 exhaustive NaN quiet/sign preservation");

    /* Halfway normal ties-to-even: 1.0 (0x3C00), step = 2^-10, half = 2^-11 (bit 12 in binary32). */
    check(ikc_f32_to_fp16_rne(ikc_bits_to_f32(UINT32_C(0x3F801000))) == 0x3C00u,
          "fp16 RNE tie to even down");
    check(ikc_f32_to_fp16_rne(ikc_bits_to_f32(UINT32_C(0x3F801001))) == 0x3C01u,
          "fp16 RNE above half up");
    check(ikc_f32_to_fp16_rne(ikc_bits_to_f32(UINT32_C(0x3F803000))) == 0x3C02u,
          "fp16 RNE tie to even up");
    /* Overflow boundary: max finite = 65504 (0x7BFF), half step = 16 -> 65520 rounds to +Inf. */
    check(ikc_f32_to_fp16_rne(65519.0f) == 0x7BFFu, "fp16 max finite below half");
    check(ikc_f32_to_fp16_rne(65520.0f) == 0x7C00u, "fp16 overflow tie to inf");
    check(ikc_f32_to_fp16_rne(-65520.0f) == 0xFC00u, "fp16 neg overflow tie to -inf");
    /* Subnormal boundaries: min subnormal = 2^-24 (0x0001), half = 2^-25. */
    check(ikc_f32_to_fp16_rne(ikc_bits_to_f32(UINT32_C(0x33000000))) == 0x0000u,
          "fp16 2^-25 tie to +0");
    check(ikc_f32_to_fp16_rne(ikc_bits_to_f32(UINT32_C(0x33000001))) == 0x0001u,
          "fp16 2^-25 + eps rounds up to min subnormal");
    check(ikc_f32_to_fp16_rne(ikc_bits_to_f32(UINT32_C(0xB3000000))) == 0x8000u,
          "fp16 -2^-25 tie to -0");
    check(ikc_f32_to_fp16_rne(ikc_bits_to_f32(UINT32_C(0x33C00000))) == 0x0002u,
          "fp16 3*2^-25 tie to even subnormal 2");
    /* Max subnormal (0x03FF) + half -> min normal (0x0400). */
    check(ikc_f32_to_fp16_rne(ikc_fp16_to_f32(0x03FFu) + ikc_bits_to_f32(UINT32_C(0x33000000))) == 0x0400u,
          "fp16 subnormal carry to min normal");
    /* Inf and NaN edge cases. */
    check(ikc_f32_to_fp16_rne(ikc_bits_to_f32(UINT32_C(0x7F800000))) == 0x7C00u, "fp16 +inf");
    check(ikc_f32_to_fp16_rne(ikc_bits_to_f32(UINT32_C(0xFF800000))) == 0xFC00u, "fp16 -inf");
    check((ikc_f32_to_fp16_rne(ikc_bits_to_f32(UINT32_C(0x7F800001))) & 0x7E00u) == 0x7E00u,
          "fp16 snan becomes qnan");
}

static void test_bf16_exhaustive_and_rne(void) {
    uint32_t raw;
    int roundtrip_ok = 1;
    int nan_ok = 1;
    for (raw = 0u; raw <= 0xFFFFu; ++raw) {
        const uint16_t b = (uint16_t)raw;
        const float f = ikc_bf16_to_f32(b);
        const uint16_t back = ikc_f32_to_bf16_rne(f);
        const uint16_t exp = (uint16_t)((b >> 7) & 0xFFu);
        const uint16_t mant = (uint16_t)(b & 0x7Fu);
        if (exp == 0xFFu && mant != 0u) {
            if (((back >> 7) & 0xFFu) != 0xFFu || (back & 0x40u) == 0u ||
                (back & 0x8000u) != (b & 0x8000u)) {
                nan_ok = 0;
            }
        } else if (back != b) {
            roundtrip_ok = 0;
        }
    }
    check(roundtrip_ok, "bf16 exhaustive 65536 roundtrip");
    check(nan_ok, "bf16 exhaustive NaN quiet/sign preservation");

    check(ikc_f32_to_bf16_rne(ikc_bits_to_f32(UINT32_C(0x3F808000))) == 0x3F80u, "bf16 RNE tie even down");
    check(ikc_f32_to_bf16_rne(ikc_bits_to_f32(UINT32_C(0x3F808001))) == 0x3F81u, "bf16 RNE above half up");
    check(ikc_f32_to_bf16_rne(ikc_bits_to_f32(UINT32_C(0x3F818000))) == 0x3F82u, "bf16 RNE tie even up");
    check(ikc_f32_to_bf16_rne(ikc_bits_to_f32(UINT32_C(0x7F7E8000))) == 0x7F7Eu, "bf16 max-1 tie even");
    check(ikc_f32_to_bf16_rne(ikc_bits_to_f32(UINT32_C(0x7F7F8000))) == 0x7F80u, "bf16 max tie to inf");
    check(ikc_f32_to_bf16_rne(ikc_bits_to_f32(UINT32_C(0x7F7FFFFF))) == 0x7F80u, "bf16 max finite to inf");
    check(ikc_f32_to_bf16_rne(ikc_bits_to_f32(UINT32_C(0xFF800000))) == 0xFF80u, "bf16 -inf");
    check(ikc_f32_to_bf16_rne(ikc_bits_to_f32(UINT32_C(0x7F800001))) == 0x7FC0u, "bf16 snan to qnan");
    check(ikc_f32_to_bf16_rne(ikc_bits_to_f32(UINT32_C(0xFFFFFFFF))) == 0xFFFFu, "bf16 neg qnan");
}

static void test_tensor_and_layout_descriptors(void) {
    static const uint8_t buf[256] = {0};
    ikc_tensor_desc_t d;
    size_t total = 0, qs = 0, scales = 0, ref_total = 0, ref_qs = 0, ref_scales = 0, band_hw = 0;

    memset(&d, 0, sizeof(d));
    d.abi_version = IKC_ABI_VERSION;
    d.dtype = IKC_DTYPE_F32;
    d.layout_id = IKC_LAYOUT_ROW_MAJOR;
    d.rank = 2u;
    d.dims[0] = 4u;
    d.dims[1] = 8u;
    d.strides[0] = 8u;
    d.strides[1] = 1u;
    d.byte_offset = 0u;
    d.byte_size = 128u;
    d.alignment = 16u;
    check(ikc_tensor_validate_contiguous_row_major(&d, NULL) == IKC_OK, "valid row-major descriptor");

    d.alignment = 12u;
    check(ikc_tensor_validate(&d, NULL) == IKC_ERR_ALIGNMENT, "non-pow2 alignment rejected");
    d.alignment = 16u;
    d.byte_size = 127u;
    check(ikc_tensor_validate(&d, NULL) == IKC_ERR_BOUNDS, "short buffer rejected");
    d.byte_size = 128u;
    d.abi_version = 1u;
    check(ikc_tensor_validate(&d, NULL) == IKC_ERR_INVALID_ARG, "wrong abi version rejected");
    d.abi_version = IKC_ABI_VERSION;
    d.rank = 0u;
    check(ikc_tensor_validate(&d, NULL) == IKC_ERR_SHAPE, "rank 0 rejected");
    d.rank = IKC_MAX_RANK + 1u;
    check(ikc_tensor_validate(&d, NULL) == IKC_ERR_SHAPE, "rank > max rejected");
    d.rank = 2u;
    d.dims[0] = UINT64_MAX;
    d.strides[0] = 4u;
    check(ikc_tensor_validate(&d, NULL) == IKC_ERR_OVERFLOW, "stride overflow rejected");

    d.dims[0] = 4u;
    d.dims[1] = 8u;
    d.strides[0] = 10u;
    d.strides[1] = 1u;
    d.layout_id = IKC_LAYOUT_STRIDED;
    d.byte_size = 256u;
    d.alignment = 1u;
    check(ikc_tensor_validate(&d, buf) == IKC_OK, "valid strided descriptor");
    check(ikc_tensor_validate_contiguous_row_major(&d, buf) == IKC_ERR_INVALID_ARG,
          "strided fails contiguous check");

    d.alignment = 64u;
    d.byte_offset = ((size_t)1u << 6) - ((uintptr_t)buf & 63u);
    if (d.byte_offset == 64u) d.byte_offset = 0u;
    check(ikc_tensor_validate(&d, buf) == IKC_OK, "aligned base+offset accepted");
    d.byte_offset += 1u;
    check(ikc_tensor_validate(&d, buf) == IKC_ERR_ALIGNMENT, "misaligned base+offset rejected");

    check(ikc_range_overlap_or_wrap(buf, 16u, buf + 15u, 16u) == 1, "overlap detected");
    check(ikc_range_overlap_or_wrap(buf, 16u, buf + 16u, 16u) == 0, "touching allowed");
    check(ikc_range_overlap_or_wrap(buf, SIZE_MAX, buf + 8u, 4u) == 1, "wrap detected");

    /* Cross-check layout constants against ikc_q8_0_planar.h and ikc_xetile16.h. */
    check(IKC_LAYOUT_Q8_0_PLANAR_BLOCK_ELEMS == IKC_Q8_0_PLANAR_BLOCK_ELEMS &&
          IKC_LAYOUT_Q8_0_PLANAR_SCALE_BYTES == IKC_Q8_0_PLANAR_SCALE_BYTES &&
          IKC_LAYOUT_Q8_0_PLANAR_BLOCK_BYTES == IKC_Q8_0_PLANAR_BLOCK_BYTES &&
          IKC_LAYOUT_Q8_0_PLANAR_K_MULTIPLE == IKC_Q8_0_PLANAR_K_MULTIPLE,
          "q8_0_planar constants match reference header");
    check(ikc_q8_0_planar_desc_bytes(4, 128, &total, &qs, &scales) == IKC_OK &&
          ikc_q8_0_planar_packed_bytes(4, 128, &ref_total) &&
          ikc_q8_0_planar_qs_plane_bytes(4, 128, &ref_qs) &&
          ikc_q8_0_planar_scale_plane_bytes(4, 128, &ref_scales) &&
          total == ref_total && qs == ref_qs && scales == ref_scales,
          "q8_0_planar desc bytes match reference header");
    check(ikc_q8_0_planar_desc_bytes(4, 96, &total, NULL, NULL) == IKC_ERR_SHAPE,
          "q8_0_planar bad K rejected");

    check(IKC_LAYOUT_XETILE16_ROWS == IKC_XETILE16_ROWS &&
          IKC_LAYOUT_XETILE16_COLS == IKC_XETILE16_COLS &&
          IKC_LAYOUT_XETILE16_MAX_K == IKC_XETILE16_MAX_K &&
          IKC_LAYOUT_XETILE16_MAX_TILE_HW == IKC_XETILE16_MAX_TILE_HW &&
          IKC_LAYOUT_XETILE16_TYPE_MXFP8 == IKC_XETILE16_MXFP8 &&
          IKC_LAYOUT_XETILE16_TYPE_Q4_K == IKC_XETILE16_Q4_K,
          "xetile16 constants match reference header");
    check(ikc_xetile16_desc_bytes(IKC_LAYOUT_XETILE16_TYPE_MXFP8, 32, 512, &total, &band_hw) == IKC_OK &&
          band_hw == ikc_xetile16_required_scratch_hw(IKC_XETILE16_MXFP8, 512) &&
          total == band_hw * 4u,
          "xetile16 mxfp8 desc bytes match reference header");
    check(ikc_xetile16_desc_bytes(999u, 16, 256, &total, &band_hw) == IKC_ERR_UNSUPPORTED,
          "xetile16 unknown type rejected");
    check(ikc_xetile16_desc_bytes(IKC_LAYOUT_XETILE16_TYPE_Q4_K, 15, 256, &total, &band_hw) == IKC_ERR_SHAPE,
          "xetile16 bad N rejected");
}

static void test_conformance_evaluators(void) {
    const float ref_exact[4] = {0.0f, 1.0f, -2.5f, 4.0f};
    const float got_exact_ok[4] = {-0.0f, 1.0f, -2.5f, 4.0f};
    const float got_exact_1ulp[4] = {0.0f, ikc_bits_to_f32(ikc_f32_to_bits(1.0f) + 1u), -2.5f, 4.0f};
    const float got_nan[4] = {0.0f, ikc_bits_to_f32(UINT32_C(0x7FC00001)), -2.5f,
                              ikc_bits_to_f32(UINT32_C(0x7F800000))};
    const float got_bounded_ok[4] = {0.0f, 1.00005f, -2.49995f, 4.0f};
    const float got_bounded_bad[4] = {0.0f, 1.0f, -2.51f, 4.0f};
    const double ref_f64[4] = {0.0, 1.0, -2.5, 4.0};
    const int32_t tok_ref[5] = {10, 20, 30, 40, 50};
    const int32_t tok_bad[5] = {10, 20, 99, 40, 77};
    const float m1[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float m2_ok[8] = {1.00001f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    const float m4_ok[16] = {
        1.00002f, 2.0f, 3.0f, 4.0f, 5.00001f, 6.0f, 7.0f, 8.0f,
        9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f, 16.0f
    };
    const float m2_bad[8] = {1.0f, 2.5f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
    const float *batch_ok[3];
    const float *batch_bad[2];
    const size_t ms_ok[3] = {1u, 2u, 4u};
    const size_t ms_bad_order[2] = {2u, 2u};
    ikc_conformance_result_t r;

    batch_ok[0] = m1;
    batch_ok[1] = m2_ok;
    batch_ok[2] = m4_ok;
    batch_bad[0] = m1;
    batch_bad[1] = m2_bad;

    check(ikc_eval_f32_exact(got_exact_ok, ref_exact, 4u, 0u, &r) == IKC_OK &&
          r.passed == 1 && r.max_ulp == 0u && r.max_abs == 0.0 && r.nonfinite_count == 0u &&
          r.first_bad_idx == SIZE_MAX,
          "exact 0-ulp pass including -0 vs +0");
    check(ikc_eval_f32_exact(got_exact_1ulp, ref_exact, 4u, 0u, &r) == IKC_ERR_MISMATCH &&
          r.passed == 0 && r.max_ulp == 1u && r.first_bad_idx == 1u && r.mismatch_count == 1u,
          "exact 0-ulp rejects 1-ulp drift");
    check(ikc_eval_f32_exact(got_exact_1ulp, ref_exact, 4u, 1u, &r) == IKC_OK &&
          r.passed == 1 && r.max_ulp == 1u,
          "exact 1-ulp accepts 1-ulp drift");
    check(ikc_eval_f32_exact(got_nan, ref_exact, 4u, 0u, &r) == IKC_ERR_NONFINITE &&
          r.passed == 0 && r.nonfinite_count == 2u && r.first_bad_idx == 1u,
          "exact rejects NaN and Inf with exact count");

    check(ikc_eval_f32_bounded(got_bounded_ok, ref_exact, 4u, 1e-4, 1e-4, &r) == IKC_OK &&
          r.passed == 1 && r.nonfinite_count == 0u && r.max_abs <= 1e-4 && r.rel_l2 <= 1e-4,
          "bounded f32 pass");
    check(ikc_eval_f32_bounded_f64ref(got_bounded_ok, ref_f64, 4u, 1e-4, 1e-4, &r) == IKC_OK &&
          r.passed == 1 && r.nonfinite_count == 0u,
          "bounded f64ref pass");
    check(ikc_eval_f32_bounded(got_bounded_bad, ref_exact, 4u, 1e-3, 1.0, &r) == IKC_ERR_TOLERANCE &&
          r.passed == 0 && r.first_bad_idx == 2u && r.mismatch_count == 1u,
          "bounded max_abs fail");
    check(ikc_eval_f32_bounded(got_bounded_ok, ref_exact, 4u, 1.0, 1e-6, &r) == IKC_ERR_TOLERANCE &&
          r.passed == 0 && r.rel_l2 > 1e-6,
          "bounded rel_l2 fail");
    check(ikc_eval_f32_bounded_f64ref(got_nan, ref_f64, 4u, 1.0, 1.0, &r) == IKC_ERR_NONFINITE &&
          r.nonfinite_count == 2u && r.first_bad_idx == 1u,
          "bounded rejects NaN/Inf");
    check(ikc_eval_f32_bounded(got_exact_ok, ref_exact, 4u, -1.0, 1e-4, &r) == IKC_ERR_INVALID_ARG,
          "bounded rejects negative tolerance");
    check(ikc_eval_f32_bounded(NULL, ref_exact, 4u, 1e-4, 1e-4, &r) == IKC_ERR_NULL,
          "bounded rejects null input");

    check(ikc_eval_tokens_exact(tok_ref, tok_ref, 5u, &r) == IKC_OK &&
          r.passed == 1 && r.mismatch_count == 0u && r.first_bad_idx == SIZE_MAX,
          "tokens exact pass");
    check(ikc_eval_tokens_exact(tok_bad, tok_ref, 5u, &r) == IKC_ERR_MISMATCH &&
          r.passed == 0 && r.mismatch_count == 2u && r.first_bad_idx == 2u,
          "tokens exact mismatch");

    check(ikc_eval_batch_invariance_f32(batch_ok, ms_ok, 3u, 4u, 1e-4, &r) == IKC_OK &&
          r.passed == 1 && r.count == 12u,
          "batch M=1..4 invariance pass");
    check(ikc_eval_batch_invariance_f32(batch_bad, ms_ok, 2u, 4u, 1e-4, &r) == IKC_ERR_INVARIANCE &&
          r.passed == 0 && r.first_bad_idx == 1u && r.mismatch_count == 1u,
          "batch M=1..2 invariance fail");
    check(ikc_eval_batch_invariance_f32(batch_bad, ms_bad_order, 2u, 4u, 1e-4, &r) == IKC_ERR_INVALID_ARG,
          "batch invariance rejects non-increasing m_values");
    check(ikc_eval_batch_invariance_f32(batch_ok, ms_ok, 1u, 4u, 1e-4, &r) == IKC_ERR_INVALID_ARG,
          "batch invariance rejects num_batches < 2");
}

static void test_subgroup_reduce_canary(void) {
    const float qnan = ikc_bits_to_f32(UINT32_C(0x7FC00001));
    const float pos_inf = ikc_bits_to_f32(UINT32_C(0x7F800000));
    ikc_conformance_result_t r;

    check(ikc_expected_subgroup_canary_sum(0u) == 0.0f, "canary expected sum N=0");
    check(ikc_expected_subgroup_canary_sum(16u) == 136.0f, "canary expected sum N=16");
    check(ikc_expected_subgroup_canary_sum(32u) == 528.0f, "canary expected sum N=32");
    check(ikc_expected_subgroup_canary_sum(64u) == 2080.0f, "canary expected sum N=64");

    check(ikc_eval_subgroup_reduce_canary_f32(32u, 528.0f, &r) == IKC_OK &&
          r.passed == 1 && r.count == 1u && r.max_abs == 0.0 && r.max_ulp == 0u,
          "subgroup canary wave32 528 PASS");
    check(ikc_eval_subgroup_reduce_canary_f32(32u, 136.0f, &r) == IKC_ERR_MISMATCH &&
          r.passed == 0 && r.mismatch_count == 1u && r.first_bad_idx == 0u &&
          r.max_abs == 392.0,
          "subgroup canary wave32 half-wave 136 FAIL");
    check(ikc_eval_subgroup_reduce_canary_f32(16u, 136.0f, &r) == IKC_OK &&
          r.passed == 1 && r.max_abs == 0.0,
          "subgroup canary wave16 136 PASS");
    check(ikc_eval_subgroup_reduce_canary_f32(64u, 2080.0f, &r) == IKC_OK &&
          r.passed == 1 && r.max_abs == 0.0,
          "subgroup canary wave64 2080 PASS");
    check(ikc_eval_subgroup_reduce_canary_f32(32u, qnan, &r) == IKC_ERR_NONFINITE &&
          r.passed == 0 && r.nonfinite_count == 1u && r.first_bad_idx == 0u,
          "subgroup canary NaN FAIL");
    check(ikc_eval_subgroup_reduce_canary_f32(32u, pos_inf, &r) == IKC_ERR_NONFINITE &&
          r.passed == 0 && r.nonfinite_count == 1u,
          "subgroup canary +Inf FAIL");
    check(ikc_eval_subgroup_reduce_canary_f32(0u, 0.0f, &r) == IKC_ERR_INVALID_ARG &&
          r.passed == 0,
          "subgroup canary size 0 FAIL");
    check(ikc_eval_subgroup_reduce_canary_f32(32u, 528.0f, NULL) == IKC_ERR_NULL,
          "subgroup canary NULL out FAIL");
}

int main(void) {
    test_version_and_status();
    test_ieee_and_fma();
    test_fp16_exhaustive_and_rne();
    test_bf16_exhaustive_and_rne();
    test_tensor_and_layout_descriptors();
    test_conformance_evaluators();
    test_subgroup_reduce_canary();
    printf("ikc_selftest: checks=%d fails=%d host_only=%d no_fma=%d\n",
           g_checks, g_fails, IKC_CONFIG_HOST_ONLY, IKC_CONFIG_NO_FMA);
    return g_fails ? 1 : 0;
}
