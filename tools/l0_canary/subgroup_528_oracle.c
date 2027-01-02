/* SPDX-License-Identifier: MIT-0
 * subgroup_528_oracle.c — Pure C99 Subgroup Lane-Reduction Canary Reference Oracle
 *
 * Compile & run (strict C99 + ASan/UBSan):
 *   gcc -std=c99 -O2 -Wall -Wextra -Wpedantic -Werror -o subgroup_528_oracle subgroup_528_oracle.c -lm
 *   gcc -std=c99 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
 *       -Wall -Wextra -Wpedantic -Werror -o subgroup_528_oracle_asan subgroup_528_oracle.c -lm
 *
 * Usage:
 *   ./subgroup_528_oracle                     Run full built-in oracle self-tests
 *   ./subgroup_528_oracle --json              Run self-tests and emit JSON summary
 *   ./subgroup_528_oracle --check <sum> [--lanes <N>]
 *                                             Verify an observed sub_group_reduce_add(1..N) sum
 *                                             (default N=32, expected sum=528).
 *
 * Purpose:
 *   Validates expected lane-reduction sums across subgroup/wave widths (1..64),
 *   specifically asserting sub_group_reduce_add(1..32) == 528 and catching:
 *     - AMD-APP / PAL 3661.0 bug where wave-32 sub_group_reduce_add(1..32) returns 136
 *       (truncated to lanes 1..16, i.e. 16*17/2 = 136 instead of 32*33/2 = 528),
 *     - Arbitrary truncated-wave bugs (returning k*(k+1)/2 for any 1 <= k < N),
 *     - Dropped odd/even lanes, duplicated half-waves, off-by-one, and NaN/Inf.
 */

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SG_MAX_LANES 64u
#define SG_WAVE32_LANES 32u
#define SG_WAVE32_EXPECTED_SUM 528u
#define SG_PAL_3661_BUG_SUM 136u
#define SG_WAVE32_LDS_STRIDE 33u /* Bank-padded stride matching RDNA4 LDS canary */

typedef enum subgroup_canary_status {
    SG_CANARY_OK = 0,
    SG_CANARY_ERR_INVALID_ARGS = 1,
    SG_CANARY_ERR_NON_FINITE = 2,
    SG_CANARY_ERR_AMD_PAL_3661_TRUNC16 = 3,
    SG_CANARY_ERR_TRUNCATED_WAVE = 4,
    SG_CANARY_ERR_SUM_MISMATCH = 5
} subgroup_canary_status_t;

static int g_pass = 0;
static int g_fail = 0;

static void check_cond(int cond, const char *name) {
    if (cond) {
        g_pass++;
    } else {
        g_fail++;
        fprintf(stderr, "[FAIL] %s\n", name);
    }
}

static const char *status_name(subgroup_canary_status_t st) {
    switch (st) {
        case SG_CANARY_OK:
            return "OK";
        case SG_CANARY_ERR_INVALID_ARGS:
            return "INVALID_ARGS";
        case SG_CANARY_ERR_NON_FINITE:
            return "NON_FINITE";
        case SG_CANARY_ERR_AMD_PAL_3661_TRUNC16:
            return "AMD_PAL_3661_TRUNC16";
        case SG_CANARY_ERR_TRUNCATED_WAVE:
            return "TRUNCATED_WAVE";
        case SG_CANARY_ERR_SUM_MISMATCH:
            return "SUM_MISMATCH";
        default:
            return "UNKNOWN";
    }
}

/* Closed-form exact triangular sum: 1 + 2 + ... + n = n*(n+1)/2 (returns 0 on invalid/overflow). */
static uint64_t ref_expected_lane_sum_u64(uint32_t lane_count) {
    uint64_t n = (uint64_t)lane_count;
    if (lane_count == 0u || lane_count > SG_MAX_LANES) {
        return 0u;
    }
    return (n * (n + 1u)) / 2u;
}

/* Exact scalar integer reduction accumulated in int64_t (zero signed overflow UB). */
static int ref_subgroup_reduce_add_i32_exact(const int32_t *lanes, size_t count, int64_t *out_sum) {
    size_t i;
    int64_t acc = 0;
    if (lanes == NULL || out_sum == NULL || count == 0u || count > SG_MAX_LANES) {
        return 0;
    }
    for (i = 0u; i < count; ++i) {
        acc += (int64_t)lanes[i];
    }
    *out_sum = acc;
    return 1;
}

/* IEEE FP64 exact reference reduction. */
static int ref_subgroup_reduce_add_f64_exact(const double *lanes, size_t count, double *out_sum) {
    size_t i;
    double acc = 0.0;
    if (lanes == NULL || out_sum == NULL || count == 0u || count > SG_MAX_LANES) {
        return 0;
    }
    for (i = 0u; i < count; ++i) {
        acc += lanes[i];
    }
    *out_sum = acc;
    return 1;
}

/* Simulated bank-padded wave-32 LDS tree reduction (stride 33, matching OpenCL 1.2 safe path). */
static float ref_wave32_bank_padded_lds_reduce_f32(const float lanes[SG_WAVE32_LANES]) {
    float lds[SG_WAVE32_LDS_STRIDE];
    size_t i;
    size_t offset;
    for (i = 0u; i < SG_WAVE32_LANES; ++i) {
        lds[i] = lanes[i];
    }
    lds[SG_WAVE32_LANES] = 0.0f; /* Pad slot to mirror bank-padded layout */
    for (offset = SG_WAVE32_LANES / 2u; offset > 0u; offset /= 2u) {
        for (i = 0u; i < offset; ++i) {
            lds[i] += lds[i + offset];
        }
    }
    return lds[0];
}

/* Power-of-2 tree reduction simulator for wave widths 1, 2, 4, 8, 16, 32, 64. */
static int ref_wave_tree_reduce_f32(const float *lanes, size_t wave_size, float *out_sum) {
    float scratch[SG_MAX_LANES];
    size_t i;
    size_t offset;
    if (lanes == NULL || out_sum == NULL || wave_size == 0u || wave_size > SG_MAX_LANES) {
        return 0;
    }
    if ((wave_size & (wave_size - 1u)) != 0u) {
        return 0;
    }
    for (i = 0u; i < wave_size; ++i) {
        scratch[i] = lanes[i];
    }
    for (offset = wave_size / 2u; offset > 0u; offset /= 2u) {
        for (i = 0u; i < offset; ++i) {
            scratch[i] += scratch[i + offset];
        }
    }
    *out_sum = scratch[0];
    return 1;
}

/* Negative-control simulator: arbitrary truncated-wave reduction (uses only lanes[0..eff-1]). */
static float sim_buggy_truncated_wave_reduce_f32(
    const float *lanes,
    size_t wave_size,
    size_t effective_lanes
) {
    float acc = 0.0f;
    size_t limit;
    size_t i;
    if (lanes == NULL || wave_size == 0u) {
        return 0.0f;
    }
    limit = (effective_lanes < wave_size) ? effective_lanes : wave_size;
    for (i = 0u; i < limit; ++i) {
        acc += lanes[i];
    }
    return acc;
}

/* Negative-control simulator: AMD-APP / PAL 3661.0 wave-32 -> 16-lane truncation (returns 136). */
static float sim_buggy_pal_3661_reduce_f32(const float *lanes, size_t wave_size) {
    return sim_buggy_truncated_wave_reduce_f32(lanes, wave_size, 16u);
}

/* Verify observed sub_group_reduce_add(1..lane_count) against exact triangular expectation. */
static subgroup_canary_status_t verify_subgroup_canary_f64(
    double observed,
    uint32_t lane_count,
    char *diag,
    size_t diag_cap
) {
    uint64_t expected_u64;
    double expected;
    uint32_t k;

    if (lane_count == 0u || lane_count > SG_MAX_LANES) {
        if (diag != NULL && diag_cap > 0u) {
            snprintf(diag, diag_cap, "invalid lane_count=%u (supported 1..%u)", lane_count, SG_MAX_LANES);
        }
        return SG_CANARY_ERR_INVALID_ARGS;
    }
    if (!isfinite(observed)) {
        if (diag != NULL && diag_cap > 0u) {
            snprintf(diag, diag_cap, "non-finite observed reduction sum (lane_count=%u)", lane_count);
        }
        return SG_CANARY_ERR_NON_FINITE;
    }

    expected_u64 = ref_expected_lane_sum_u64(lane_count);
    expected = (double)expected_u64;

    /* Exact match required: integers <= 2080 are exactly representable in IEEE float32 & float64. */
    if (observed == expected) {
        if (diag != NULL && diag_cap > 0u) {
            snprintf(
                diag, diag_cap,
                "PASS lane_count=%u observed=%.17g expected=%.0f",
                lane_count, observed, expected
            );
        }
        return SG_CANARY_OK;
    }

    /* Specific AMD-APP / PAL 3661.0 signature: wave-32 reduction returning 136 (16-lane sum). */
    if (lane_count == SG_WAVE32_LANES && observed == (double)SG_PAL_3661_BUG_SUM) {
        if (diag != NULL && diag_cap > 0u) {
            snprintf(
                diag, diag_cap,
                "FAIL AMD_PAL_3661_TRUNC16: lane_count=32 observed=136 expected=528 (truncated to 16 lanes)"
            );
        }
        return SG_CANARY_ERR_AMD_PAL_3661_TRUNC16;
    }

    /* Detect arbitrary truncated-wave bugs matching sum(1..k) for 1 <= k < lane_count. */
    for (k = 1u; k < lane_count; ++k) {
        double trunc_sum = (double)ref_expected_lane_sum_u64(k);
        if (observed == trunc_sum) {
            if (diag != NULL && diag_cap > 0u) {
                snprintf(
                    diag, diag_cap,
                    "FAIL TRUNCATED_WAVE: lane_count=%u observed=%.0f expected=%.0f (matches sum 1..%u)",
                    lane_count, observed, expected, k
                );
            }
            return SG_CANARY_ERR_TRUNCATED_WAVE;
        }
    }

    if (diag != NULL && diag_cap > 0u) {
        snprintf(
            diag, diag_cap,
            "FAIL SUM_MISMATCH: lane_count=%u observed=%.17g expected=%.0f",
            lane_count, observed, expected
        );
    }
    return SG_CANARY_ERR_SUM_MISMATCH;
}

static subgroup_canary_status_t verify_subgroup_528_f32(
    float observed,
    char *diag,
    size_t diag_cap
) {
    return verify_subgroup_canary_f64((double)observed, SG_WAVE32_LANES, diag, diag_cap);
}

static void run_self_tests(void) {
    static const uint32_t widths[] = {1u, 2u, 4u, 8u, 16u, 32u, 64u};
    static const uint64_t expected_sums[] = {1u, 3u, 10u, 36u, 136u, 528u, 2080u};
    float lanes32_f32[SG_WAVE32_LANES];
    int32_t lanes32_i32[SG_WAVE32_LANES];
    double lanes32_f64[SG_WAVE32_LANES];
    float lanes64_f32[SG_MAX_LANES];
    double lanes64_f64[SG_MAX_LANES];
    char diag[256];
    int64_t i64_sum = 0;
    double f64_sum = 0.0;
    float f32_sum = 0.0f;
    size_t i;
    uint32_t k;
    uint32_t w;
    subgroup_canary_status_t st;

    for (i = 0u; i < SG_WAVE32_LANES; ++i) {
        lanes32_f32[i] = (float)(i + 1u);
        lanes32_i32[i] = (int32_t)(i + 1u);
        lanes32_f64[i] = (double)(i + 1u);
    }
    for (i = 0u; i < SG_MAX_LANES; ++i) {
        lanes64_f32[i] = (float)(i + 1u);
        lanes64_f64[i] = (double)(i + 1u);
    }

    /* 1. Core wave-32 == 528 checks across exact integer, FP64, bank-padded LDS, and tree reduce. */
    check_cond(ref_expected_lane_sum_u64(SG_WAVE32_LANES) == SG_WAVE32_EXPECTED_SUM,
               "wave32_closed_form_528");
    check_cond(ref_subgroup_reduce_add_i32_exact(lanes32_i32, SG_WAVE32_LANES, &i64_sum) && i64_sum == 528,
               "wave32_i32_exact_528");
    check_cond(ref_subgroup_reduce_add_f64_exact(lanes32_f64, SG_WAVE32_LANES, &f64_sum) && f64_sum == 528.0,
               "wave32_f64_exact_528");

    f32_sum = ref_wave32_bank_padded_lds_reduce_f32(lanes32_f32);
    st = verify_subgroup_528_f32(f32_sum, diag, sizeof(diag));
    check_cond(st == SG_CANARY_OK && f32_sum == 528.0f && f32_sum != 136.0f,
               "wave32_bank_padded_lds_528_not_136");

    check_cond(ref_wave_tree_reduce_f32(lanes32_f32, SG_WAVE32_LANES, &f32_sum) &&
               verify_subgroup_528_f32(f32_sum, diag, sizeof(diag)) == SG_CANARY_OK,
               "wave32_tree_reduce_528");

    /* 2. Power-of-two widths 1..64 exact sums. */
    for (w = 0u; w < (uint32_t)(sizeof(widths) / sizeof(widths[0])); ++w) {
        uint32_t width = widths[w];
        uint64_t exp_u64 = expected_sums[w];
        float tree_f32 = 0.0f;
        double exact_f64 = 0.0;
        int ok_w = 1;
        ok_w = ok_w && (ref_expected_lane_sum_u64(width) == exp_u64);
        ok_w = ok_w && ref_wave_tree_reduce_f32(lanes64_f32, width, &tree_f32);
        ok_w = ok_w && ref_subgroup_reduce_add_f64_exact(lanes64_f64, width, &exact_f64);
        ok_w = ok_w && (exact_f64 == (double)exp_u64);
        ok_w = ok_w && (verify_subgroup_canary_f64((double)tree_f32, width, diag, sizeof(diag)) == SG_CANARY_OK);
        check_cond(ok_w, "pow2_width_exact_sum");
    }

    /* 3. Negative control: AMD-APP / PAL 3661.0 truncated-16 bug (136 instead of 528). */
    f32_sum = sim_buggy_pal_3661_reduce_f32(lanes32_f32, SG_WAVE32_LANES);
    st = verify_subgroup_528_f32(f32_sum, diag, sizeof(diag));
    check_cond(f32_sum == 136.0f && st == SG_CANARY_ERR_AMD_PAL_3661_TRUNC16,
               "catch_amd_pal_3661_136_bug");

    /* 4. Negative controls: exhaustive truncated wave k = 1..31. */
    for (k = 1u; k < SG_WAVE32_LANES; ++k) {
        float trunc_v = sim_buggy_truncated_wave_reduce_f32(lanes32_f32, SG_WAVE32_LANES, k);
        subgroup_canary_status_t got_st = verify_subgroup_528_f32(trunc_v, diag, sizeof(diag));
        subgroup_canary_status_t want_st = (k == 16u)
            ? SG_CANARY_ERR_AMD_PAL_3661_TRUNC16
            : SG_CANARY_ERR_TRUNCATED_WAVE;
        check_cond(got_st == want_st, "catch_truncated_wave_k");
    }

    /* 5. Other wave-32 failure modes (zero, dropped odd/even, upper half, dup halves, off-by-one, over-wide). */
    {
        float odd_only = 0.0f;    /* 1+3+...+31 = 256 */
        float even_only = 0.0f;   /* 2+4+...+32 = 272 */
        float upper_half = 0.0f;  /* 17+...+32  = 392 */
        float dup_lower = 2.0f * 136.0f; /* 272 */
        float dup_upper = 2.0f * 392.0f; /* 784 */
        for (i = 0u; i < SG_WAVE32_LANES; ++i) {
            if ((i & 1u) == 0u) odd_only += lanes32_f32[i];
            else even_only += lanes32_f32[i];
            if (i >= 16u) upper_half += lanes32_f32[i];
        }
        check_cond(odd_only == 256.0f &&
                   verify_subgroup_528_f32(odd_only, diag, sizeof(diag)) == SG_CANARY_ERR_SUM_MISMATCH,
                   "catch_dropped_even_lanes_256");
        check_cond(even_only == 272.0f &&
                   verify_subgroup_528_f32(even_only, diag, sizeof(diag)) == SG_CANARY_ERR_SUM_MISMATCH,
                   "catch_dropped_odd_lanes_272");
        check_cond(upper_half == 392.0f &&
                   verify_subgroup_528_f32(upper_half, diag, sizeof(diag)) == SG_CANARY_ERR_SUM_MISMATCH,
                   "catch_upper_half_only_392");
        check_cond(verify_subgroup_528_f32(dup_lower, diag, sizeof(diag)) == SG_CANARY_ERR_SUM_MISMATCH,
                   "catch_dup_lower_half_272");
        check_cond(verify_subgroup_528_f32(dup_upper, diag, sizeof(diag)) == SG_CANARY_ERR_SUM_MISMATCH,
                   "catch_dup_upper_half_784");
        check_cond(verify_subgroup_528_f32(0.0f, diag, sizeof(diag)) == SG_CANARY_ERR_SUM_MISMATCH,
                   "catch_zero_sum");
        check_cond(verify_subgroup_528_f32(527.0f, diag, sizeof(diag)) == SG_CANARY_ERR_SUM_MISMATCH,
                   "catch_off_by_minus1_527");
        check_cond(verify_subgroup_528_f32(529.0f, diag, sizeof(diag)) == SG_CANARY_ERR_SUM_MISMATCH,
                   "catch_off_by_plus1_529");
        check_cond(verify_subgroup_528_f32(2080.0f, diag, sizeof(diag)) == SG_CANARY_ERR_SUM_MISMATCH,
                   "catch_wave64_overflow_2080");
        /* 32-lane sum observed on a 64-lane check must be flagged as TRUNCATED_WAVE. */
        check_cond(verify_subgroup_canary_f64(528.0, 64u, diag, sizeof(diag)) == SG_CANARY_ERR_TRUNCATED_WAVE,
                   "catch_wave64_truncated_to_32_lanes");
        /* Non-truncated wave-16 returning 136 is valid when lane_count == 16. */
        check_cond(verify_subgroup_canary_f64(136.0, 16u, diag, sizeof(diag)) == SG_CANARY_OK,
                   "wave16_136_valid_for_simd16");
    }

    /* 6. Non-finite guards & invalid argument guards. */
    check_cond(verify_subgroup_528_f32((float)NAN, diag, sizeof(diag)) == SG_CANARY_ERR_NON_FINITE,
               "catch_nan");
    check_cond(verify_subgroup_528_f32((float)HUGE_VAL, diag, sizeof(diag)) == SG_CANARY_ERR_NON_FINITE,
               "catch_pos_inf");
    check_cond(verify_subgroup_528_f32((float)(-HUGE_VAL), diag, sizeof(diag)) == SG_CANARY_ERR_NON_FINITE,
               "catch_neg_inf");
    check_cond(verify_subgroup_canary_f64(528.0, 0u, diag, sizeof(diag)) == SG_CANARY_ERR_INVALID_ARGS,
               "reject_zero_lanes");
    check_cond(verify_subgroup_canary_f64(528.0, SG_MAX_LANES + 1u, diag, sizeof(diag)) == SG_CANARY_ERR_INVALID_ARGS,
               "reject_gt64_lanes");
    check_cond(!ref_subgroup_reduce_add_i32_exact(NULL, 32u, &i64_sum), "reject_null_i32");
    check_cond(!ref_subgroup_reduce_add_f64_exact(NULL, 32u, &f64_sum), "reject_null_f64");
    check_cond(!ref_wave_tree_reduce_f32(lanes32_f32, 24u, &f32_sum), "reject_non_pow2_tree_reduce");

    /* 7. Non-trivial signed alternating wave-32 integer & float parity check. */
    {
        int32_t mixed_i32[SG_WAVE32_LANES];
        float mixed_f32[SG_WAVE32_LANES];
        double mixed_f64[SG_WAVE32_LANES];
        int64_t exp_mixed_i64 = 0;
        double got_mixed_f64 = 0.0;
        float got_mixed_lds = 0.0f;
        for (i = 0u; i < SG_WAVE32_LANES; ++i) {
            int32_t val = ((i & 1u) == 0u) ? (int32_t)(i * 7u + 3u) : -(int32_t)(i * 5u + 1u);
            mixed_i32[i] = val;
            mixed_f32[i] = (float)val;
            mixed_f64[i] = (double)val;
            exp_mixed_i64 += (int64_t)val;
        }
        got_mixed_lds = ref_wave32_bank_padded_lds_reduce_f32(mixed_f32);
        check_cond(ref_subgroup_reduce_add_i32_exact(mixed_i32, SG_WAVE32_LANES, &i64_sum) &&
                   ref_subgroup_reduce_add_f64_exact(mixed_f64, SG_WAVE32_LANES, &f64_sum) &&
                   i64_sum == exp_mixed_i64 &&
                   f64_sum == (double)exp_mixed_i64 &&
                   got_mixed_lds == (float)exp_mixed_i64,
                   "mixed_signed_wave32_lds_parity");
        /* Confirm buggy 16-lane PAL simulator diverges on mixed inputs too. */
        got_mixed_f64 = (double)sim_buggy_pal_3661_reduce_f32(mixed_f32, SG_WAVE32_LANES);
        check_cond(got_mixed_f64 != (double)exp_mixed_i64, "mixed_signed_pal3661_diverges");
    }
}

static int parse_double_strict(const char *s, double *out) {
    char *end = NULL;
    double v;
    if (s == NULL || *s == '\0') {
        return 0;
    }
    errno = 0;
    v = strtod(s, &end);
    if (end == s || *end != '\0') {
        return 0;
    }
    /* ERANGE on inf/huge is allowed so verify_subgroup_canary_f64 classifies Inf as NON_FINITE. */
    if (errno == ERANGE && v == 0.0) {
        return 0;
    }
    *out = v;
    return 1;
}

static int parse_u32_strict(const char *s, uint32_t *out) {
    char *end = NULL;
    unsigned long v;
    if (s == NULL || *s == '\0' || *s == '-') {
        return 0;
    }
    errno = 0;
    v = strtoul(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v > 0xFFFFFFFFUL) {
        return 0;
    }
    *out = (uint32_t)v;
    return 1;
}

int main(int argc, char **argv) {
    int emit_json = 0;
    int check_mode = 0;
    const char *obs_str = NULL;
    uint32_t lane_count = SG_WAVE32_LANES;
    int i;

    for (i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--json") == 0) {
            emit_json = 1;
        } else if (strcmp(argv[i], "--check") == 0) {
            if (i + 1 >= argc) {
                fprintf(stderr, "ERROR: --check requires a numeric argument\n");
                return (int)SG_CANARY_ERR_INVALID_ARGS;
            }
            check_mode = 1;
            obs_str = argv[++i];
        } else if (strcmp(argv[i], "--lanes") == 0) {
            if (i + 1 >= argc || !parse_u32_strict(argv[++i], &lane_count)) {
                fprintf(stderr, "ERROR: --lanes requires an integer in 1..%u\n", SG_MAX_LANES);
                return (int)SG_CANARY_ERR_INVALID_ARGS;
            }
        } else if (strcmp(argv[i], "--self-test") == 0) {
            check_mode = 0;
        } else {
            fprintf(stderr, "ERROR: unrecognized argument '%s'\n", argv[i]);
            return (int)SG_CANARY_ERR_INVALID_ARGS;
        }
    }

    if (check_mode) {
        double obs = 0.0;
        char diag[256];
        subgroup_canary_status_t st;
        if (!parse_double_strict(obs_str, &obs)) {
            fprintf(stderr, "ERROR: invalid numeric observation '%s'\n", obs_str);
            return (int)SG_CANARY_ERR_INVALID_ARGS;
        }
        st = verify_subgroup_canary_f64(obs, lane_count, diag, sizeof(diag));
        if (emit_json) {
            printf(
                "{\"status\":\"%s\",\"code\":%d,\"lane_count\":%u,\"expected_sum\":%llu,\"diagnostic\":\"%s\"}\n",
                status_name(st),
                (int)st,
                lane_count,
                (unsigned long long)ref_expected_lane_sum_u64(lane_count),
                diag
            );
        } else {
            printf("[%s] %s\n", status_name(st), diag);
        }
        return (int)st;
    }

    run_self_tests();

    if (emit_json) {
        printf(
            "{\"oracle\":\"subgroup_528_oracle\",\"passed\":%d,\"failed\":%d,\"wave32_expected\":%u,\"pal_3661_bug\":%u}\n",
            g_pass,
            g_fail,
            SG_WAVE32_EXPECTED_SUM,
            SG_PAL_3661_BUG_SUM
        );
    } else {
        printf("subgroup_528_oracle: %d/%d checks PASS (%d FAIL)\n",
               g_pass, g_pass + g_fail, g_fail);
    }
    return (g_fail == 0) ? 0 : 1;
}
