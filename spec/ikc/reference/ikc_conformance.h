/* SPDX-License-Identifier: MIT-0 */
/*
 * IKC v2 Conformance Evaluator single-header pure C99 SDK (also valid C++).
 * Zero heap allocation. Provides EXACT and BOUNDED oracle evaluators plus
 * batch M=1..N row-invariance checks matching tools/ikc/oracles.py.
 */
#ifndef IKC_CONFORMANCE_H
#define IKC_CONFORMANCE_H

#include "ikc_core.h"

#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif

enum ikc_oracle_class {
    IKC_ORACLE_EXACT = 0,
    IKC_ORACLE_BOUNDED = 1
};

typedef struct ikc_conformance_result_t {
    int32_t status;
    int32_t oracle_class;
    int32_t passed;
    size_t count;
    size_t nonfinite_count;
    size_t first_bad_idx;
    double max_abs;
    double rel_l2;
    uint32_t max_ulp;
    size_t mismatch_count;
} ikc_conformance_result_t;

static inline ikc_conformance_result_t ikc_conformance_result_init(int32_t oracle_class) {
    ikc_conformance_result_t res;
    res.status = IKC_ERR_INVALID_ARG;
    res.oracle_class = oracle_class;
    res.passed = 0;
    res.count = 0u;
    res.nonfinite_count = 0u;
    res.first_bad_idx = SIZE_MAX;
    res.max_abs = 0.0;
    res.rel_l2 = 0.0;
    res.max_ulp = 0u;
    res.mismatch_count = 0u;
    return res;
}

static inline ikc_status_t ikc_eval_f32_bounded_f64ref(
    const float *got, const double *ref, size_t n,
    double tol_max_abs, double tol_rel_l2, ikc_conformance_result_t *out) {
    ikc_conformance_result_t res = ikc_conformance_result_init(IKC_ORACLE_BOUNDED);
    double err_sq = 0.0;
    double ref_sq = 0.0;
    double denom = 1e-12;
    size_t i;
    if (!out) return IKC_ERR_NULL;
    *out = res;
    if (!got || !ref) {
        res.status = IKC_ERR_NULL;
        *out = res;
        return res.status;
    }
    if (n == 0u || !ikc_f64_is_finite(tol_max_abs) || tol_max_abs < 0.0 ||
        !ikc_f64_is_finite(tol_rel_l2) || tol_rel_l2 < 0.0) {
        res.status = IKC_ERR_INVALID_ARG;
        *out = res;
        return res.status;
    }
    res.count = n;
    for (i = 0u; i < n; ++i) {
        const float g = got[i];
        const double r = ref[i];
        double diff;
        float r_f32;
        uint32_t ulp = 0u;
        if (!ikc_f32_is_finite(g) || !ikc_f64_is_finite(r)) {
            ++res.nonfinite_count;
            ++res.mismatch_count;
            if (res.first_bad_idx == SIZE_MAX) res.first_bad_idx = i;
            continue;
        }
        diff = ikc_f64_abs((double)g - r);
        if (diff > res.max_abs) res.max_abs = diff;
        err_sq += diff * diff;
        ref_sq += r * r;
        r_f32 = (float)r;
        if (ikc_f32_is_finite(r_f32) && ikc_f32_ulp_diff(g, r_f32, &ulp) == IKC_OK) {
            if (ulp > res.max_ulp) res.max_ulp = ulp;
        } else {
            res.max_ulp = UINT32_MAX;
        }
        if (diff > tol_max_abs) {
            ++res.mismatch_count;
            if (res.first_bad_idx == SIZE_MAX) res.first_bad_idx = i;
        }
    }
    if (res.nonfinite_count > 0u) {
        res.status = IKC_ERR_NONFINITE;
        *out = res;
        return res.status;
    }
    denom = sqrt(ref_sq);
    if (denom < 1e-12) denom = 1e-12;
    res.rel_l2 = sqrt(err_sq) / denom;
    if (res.max_abs > tol_max_abs || res.rel_l2 > tol_rel_l2) {
        res.status = IKC_ERR_TOLERANCE;
        if (res.first_bad_idx == SIZE_MAX) res.first_bad_idx = 0u;
        *out = res;
        return res.status;
    }
    res.status = IKC_OK;
    res.passed = 1;
    *out = res;
    return IKC_OK;
}

static inline ikc_status_t ikc_eval_f32_bounded(
    const float *got, const float *ref, size_t n,
    double tol_max_abs, double tol_rel_l2, ikc_conformance_result_t *out) {
    ikc_conformance_result_t res = ikc_conformance_result_init(IKC_ORACLE_BOUNDED);
    double err_sq = 0.0;
    double ref_sq = 0.0;
    double denom = 1e-12;
    size_t i;
    if (!out) return IKC_ERR_NULL;
    *out = res;
    if (!got || !ref) {
        res.status = IKC_ERR_NULL;
        *out = res;
        return res.status;
    }
    if (n == 0u || !ikc_f64_is_finite(tol_max_abs) || tol_max_abs < 0.0 ||
        !ikc_f64_is_finite(tol_rel_l2) || tol_rel_l2 < 0.0) {
        res.status = IKC_ERR_INVALID_ARG;
        *out = res;
        return res.status;
    }
    res.count = n;
    for (i = 0u; i < n; ++i) {
        const float g = got[i];
        const float r = ref[i];
        double diff;
        uint32_t ulp = 0u;
        if (!ikc_f32_is_finite(g) || !ikc_f32_is_finite(r)) {
            ++res.nonfinite_count;
            ++res.mismatch_count;
            if (res.first_bad_idx == SIZE_MAX) res.first_bad_idx = i;
            continue;
        }
        diff = ikc_f64_abs((double)g - (double)r);
        if (diff > res.max_abs) res.max_abs = diff;
        err_sq += diff * diff;
        ref_sq += (double)r * (double)r;
        if (ikc_f32_ulp_diff(g, r, &ulp) == IKC_OK && ulp > res.max_ulp) {
            res.max_ulp = ulp;
        }
        if (diff > tol_max_abs) {
            ++res.mismatch_count;
            if (res.first_bad_idx == SIZE_MAX) res.first_bad_idx = i;
        }
    }
    if (res.nonfinite_count > 0u) {
        res.status = IKC_ERR_NONFINITE;
        *out = res;
        return res.status;
    }
    denom = sqrt(ref_sq);
    if (denom < 1e-12) denom = 1e-12;
    res.rel_l2 = sqrt(err_sq) / denom;
    if (res.max_abs > tol_max_abs || res.rel_l2 > tol_rel_l2) {
        res.status = IKC_ERR_TOLERANCE;
        if (res.first_bad_idx == SIZE_MAX) res.first_bad_idx = 0u;
        *out = res;
        return res.status;
    }
    res.status = IKC_OK;
    res.passed = 1;
    *out = res;
    return IKC_OK;
}

static inline ikc_status_t ikc_eval_f32_exact(
    const float *got, const float *ref, size_t n,
    uint32_t max_ulp, ikc_conformance_result_t *out) {
    ikc_conformance_result_t res = ikc_conformance_result_init(IKC_ORACLE_EXACT);
    double err_sq = 0.0;
    double ref_sq = 0.0;
    double denom = 1e-12;
    size_t i;
    if (!out) return IKC_ERR_NULL;
    *out = res;
    if (!got || !ref) {
        res.status = IKC_ERR_NULL;
        *out = res;
        return res.status;
    }
    if (n == 0u) {
        res.status = IKC_ERR_INVALID_ARG;
        *out = res;
        return res.status;
    }
    res.count = n;
    for (i = 0u; i < n; ++i) {
        const float g = got[i];
        const float r = ref[i];
        double diff;
        uint32_t ulp = 0u;
        if (!ikc_f32_is_finite(g) || !ikc_f32_is_finite(r)) {
            ++res.nonfinite_count;
            ++res.mismatch_count;
            if (res.first_bad_idx == SIZE_MAX) res.first_bad_idx = i;
            continue;
        }
        diff = ikc_f64_abs((double)g - (double)r);
        if (diff > res.max_abs) res.max_abs = diff;
        err_sq += diff * diff;
        ref_sq += (double)r * (double)r;
        (void)ikc_f32_ulp_diff(g, r, &ulp);
        if (ulp > res.max_ulp) res.max_ulp = ulp;
        if (ulp > max_ulp) {
            ++res.mismatch_count;
            if (res.first_bad_idx == SIZE_MAX) res.first_bad_idx = i;
        }
    }
    if (res.nonfinite_count > 0u) {
        res.status = IKC_ERR_NONFINITE;
        *out = res;
        return res.status;
    }
    denom = sqrt(ref_sq);
    if (denom < 1e-12) denom = 1e-12;
    res.rel_l2 = sqrt(err_sq) / denom;
    if (res.max_ulp > max_ulp) {
        res.status = IKC_ERR_MISMATCH;
        *out = res;
        return res.status;
    }
    res.status = IKC_OK;
    res.passed = 1;
    *out = res;
    return IKC_OK;
}

static inline ikc_status_t ikc_eval_tokens_exact(
    const int32_t *got, const int32_t *ref, size_t n, ikc_conformance_result_t *out) {
    ikc_conformance_result_t res = ikc_conformance_result_init(IKC_ORACLE_EXACT);
    double err_sq = 0.0;
    double ref_sq = 0.0;
    double denom = 1e-12;
    size_t i;
    if (!out) return IKC_ERR_NULL;
    *out = res;
    if (!got || !ref) {
        res.status = IKC_ERR_NULL;
        *out = res;
        return res.status;
    }
    if (n == 0u) {
        res.status = IKC_ERR_INVALID_ARG;
        *out = res;
        return res.status;
    }
    res.count = n;
    for (i = 0u; i < n; ++i) {
        const double diff = ikc_f64_abs((double)got[i] - (double)ref[i]);
        if (diff > res.max_abs) res.max_abs = diff;
        err_sq += diff * diff;
        ref_sq += (double)ref[i] * (double)ref[i];
        if (got[i] != ref[i]) {
            ++res.mismatch_count;
            if (res.first_bad_idx == SIZE_MAX) res.first_bad_idx = i;
        }
    }
    denom = sqrt(ref_sq);
    if (denom < 1e-12) denom = 1e-12;
    res.rel_l2 = sqrt(err_sq) / denom;
    if (res.mismatch_count > 0u) {
        res.status = IKC_ERR_MISMATCH;
        *out = res;
        return res.status;
    }
    res.status = IKC_OK;
    res.passed = 1;
    *out = res;
    return IKC_OK;
}

/*
 * Batch M=1..N row-invariance evaluator.
 * Compares adjacent batch sizes (m_values[b] prefix against m_values[b + 1])
 * across n_cols columns per row. Requires strictly increasing positive m_values.
 */
static inline ikc_status_t ikc_eval_batch_invariance_f32(
    const float *const *outputs_by_m, const size_t *m_values, size_t num_batches,
    size_t n_cols, double tol_max_abs, ikc_conformance_result_t *out) {
    ikc_conformance_result_t res = ikc_conformance_result_init(IKC_ORACLE_BOUNDED);
    size_t b;
    if (!out) return IKC_ERR_NULL;
    *out = res;
    if (!outputs_by_m || !m_values) {
        res.status = IKC_ERR_NULL;
        *out = res;
        return res.status;
    }
    if (num_batches < 2u || n_cols == 0u ||
        !ikc_f64_is_finite(tol_max_abs) || tol_max_abs < 0.0) {
        res.status = IKC_ERR_INVALID_ARG;
        *out = res;
        return res.status;
    }
    for (b = 0u; b < num_batches; ++b) {
        if (!outputs_by_m[b]) {
            res.status = IKC_ERR_NULL;
            *out = res;
            return res.status;
        }
        if (m_values[b] == 0u || (b > 0u && m_values[b] <= m_values[b - 1u])) {
            res.status = IKC_ERR_INVALID_ARG;
            *out = res;
            return res.status;
        }
    }
    for (b = 0u; b + 1u < num_batches; ++b) {
        size_t prefix = 0u;
        size_t i;
        if (!ikc_checked_mul_size(m_values[b], n_cols, &prefix)) {
            res.status = IKC_ERR_OVERFLOW;
            *out = res;
            return res.status;
        }
        res.count += prefix;
        for (i = 0u; i < prefix; ++i) {
            const float a = outputs_by_m[b][i];
            const float c = outputs_by_m[b + 1u][i];
            double diff;
            uint32_t ulp = 0u;
            if (!ikc_f32_is_finite(a) || !ikc_f32_is_finite(c)) {
                ++res.nonfinite_count;
                ++res.mismatch_count;
                if (res.first_bad_idx == SIZE_MAX) res.first_bad_idx = i;
                continue;
            }
            diff = ikc_f64_abs((double)a - (double)c);
            if (diff > res.max_abs) res.max_abs = diff;
            if (ikc_f32_ulp_diff(a, c, &ulp) == IKC_OK && ulp > res.max_ulp) {
                res.max_ulp = ulp;
            }
            if (diff > tol_max_abs) {
                ++res.mismatch_count;
                if (res.first_bad_idx == SIZE_MAX) res.first_bad_idx = i;
            }
        }
    }
    if (res.nonfinite_count > 0u) {
        res.status = IKC_ERR_NONFINITE;
        *out = res;
        return res.status;
    }
    if (res.mismatch_count > 0u) {
        res.status = IKC_ERR_INVARIANCE;
        *out = res;
        return res.status;
    }
    res.status = IKC_OK;
    res.passed = 1;
    *out = res;
    return IKC_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* IKC_CONFORMANCE_H */
