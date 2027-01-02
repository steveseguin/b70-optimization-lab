/*
 * k4_moe_streaming.c — Pure freestanding ISO C99 MIT-0 implementation for
 *                      BACKLOG ticket K4.
 *
 * SPDX-License-Identifier: MIT-0
 *
 * Uses ONLY <limits.h>, <stddef.h>, <stdint.h> (via k4_moe_streaming.h).
 * Zero heap, zero libc, zero libm.
 */

#include "k4_moe_streaming.h"

/* C99 compile-time format assertions (no <assert.h> or C11 _Static_assert). */
typedef char k4_chk_char_bit[(CHAR_BIT == 8) ? 1 : -1];
typedef char k4_chk_f32_size[(sizeof(float) == 4u) ? 1 : -1];
typedef char k4_chk_f64_size[(sizeof(double) == 8u) ? 1 : -1];
typedef char k4_chk_u64_size[(sizeof(uint64_t) == 8u) ? 1 : -1];

/* -------------------------------------------------------------------------
 * Freestanding integer & IEEE 754 bit helpers
 * ------------------------------------------------------------------------- */
static k4_status_t k4_add_u64(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a > UINT64_MAX - b) {
        return K4_ERR_OVERFLOW;
    }
    *out = a + b;
    return K4_OK;
}

static k4_status_t k4_sub_u64(uint64_t a, uint64_t b, uint64_t *out)
{
    if (b > a) {
        return K4_ERR_UNDERFLOW;
    }
    *out = a - b;
    return K4_OK;
}

static k4_status_t k4_mul_u64(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0ULL && b > UINT64_MAX / a) {
        return K4_ERR_OVERFLOW;
    }
    *out = a * b;
    return K4_OK;
}

static k4_status_t k4_div_ceil_u64(uint64_t num, uint64_t den, uint64_t *out)
{
    uint64_t q;
    if (den == 0ULL) {
        return K4_ERR_INVALID_ARG;
    }
    q = num / den;
    if ((num % den) != 0ULL) {
        if (q == UINT64_MAX) {
            return K4_ERR_OVERFLOW;
        }
        q += 1ULL;
    }
    *out = q;
    return K4_OK;
}

/* Overflow-free exact (q, r) modular add/double for mul-div without __int128. */
static k4_status_t k4_qr_add(
    uint64_t  aq,
    uint64_t  ar,
    uint64_t  bq,
    uint64_t  br,
    uint64_t  den,
    uint64_t *oq,
    uint64_t *or_out)
{
    uint64_t carry = 0ULL;
    uint64_t sum_r;
    uint64_t sum_q;

    if (ar >= den - br) {
        carry = 1ULL;
        sum_r = ar - (den - br);
    } else {
        sum_r = ar + br;
    }
    if (aq > UINT64_MAX - bq) {
        return K4_ERR_OVERFLOW;
    }
    sum_q = aq + bq;
    if (sum_q > UINT64_MAX - carry) {
        return K4_ERR_OVERFLOW;
    }
    *oq = sum_q + carry;
    *or_out = sum_r;
    return K4_OK;
}

/* Computes floor((num * factor) / den) or ceil((num * factor) / den)
 * overflow-free without 128-bit integer extensions. */
static k4_status_t k4_mul_div_u64(
    uint64_t  num,
    uint64_t  factor,
    uint64_t  den,
    int       round_up,
    uint64_t *out)
{
    uint64_t acc_q = 0ULL;
    uint64_t acc_r = 0ULL;
    uint64_t pow_q;
    uint64_t pow_r;
    uint64_t m = factor;
    k4_status_t st;

    if (den == 0ULL) {
        return K4_ERR_INVALID_ARG;
    }
    if (num == 0ULL || factor == 0ULL) {
        *out = 0ULL;
        return K4_OK;
    }

    pow_q = num / den;
    pow_r = num % den;

    while (m > 0ULL) {
        if ((m & 1ULL) != 0ULL) {
            st = k4_qr_add(acc_q, acc_r, pow_q, pow_r, den, &acc_q, &acc_r);
            if (st != K4_OK) {
                return st;
            }
        }
        m >>= 1u;
        if (m > 0ULL) {
            st = k4_qr_add(pow_q, pow_r, pow_q, pow_r, den, &pow_q, &pow_r);
            if (st != K4_OK) {
                return st;
            }
        }
    }

    if (round_up && acc_r != 0ULL) {
        if (acc_q == UINT64_MAX) {
            return K4_ERR_OVERFLOW;
        }
        acc_q += 1ULL;
    }
    *out = acc_q;
    return K4_OK;
}

static k4_status_t k4_mul_permille_floor_u64(
    uint64_t  val,
    uint64_t  permille,
    uint64_t *out)
{
    return k4_mul_div_u64(val, permille, K4_PERMILLE_ONE, 0, out);
}

static k4_status_t k4_mul_permille_ceil_u64(
    uint64_t  val,
    uint64_t  permille,
    uint64_t *out)
{
    return k4_mul_div_u64(val, permille, K4_PERMILLE_ONE, 1, out);
}

static uint64_t k4_align_down_u64(uint64_t val, uint64_t align)
{
    return (val / align) * align;
}

static uint64_t k4_min_u64(uint64_t a, uint64_t b)
{
    return (a < b) ? a : b;
}

static uint64_t k4_max_u64(uint64_t a, uint64_t b)
{
    return (a > b) ? a : b;
}

static int k4_f64_is_finite(double x)
{
    union {
        double   d;
        uint64_t u;
    } bits;
    bits.d = x;
    return (((bits.u >> 52u) & 0x7FFULL) != 0x7FFULL) ? 1 : 0;
}

static int k4_f32_is_finite(float x)
{
    union {
        float    f;
        uint32_t u;
    } bits;
    bits.f = x;
    return (((bits.u >> 23u) & 0xFFu) != 0xFFu) ? 1 : 0;
}

static double k4_f64_abs(double x)
{
    union {
        double   d;
        uint64_t u;
    } bits;
    bits.d = x;
    bits.u &= 0x7FFFFFFFFFFFFFFFULL;
    return bits.d;
}

static int k4_is_bool_flag(int v)
{
    return (v == 0 || v == 1) ? 1 : 0;
}

/* -------------------------------------------------------------------------
 * Status string table
 * ------------------------------------------------------------------------- */
const char *k4_status_str(k4_status_t status)
{
    switch (status) {
    case K4_OK:                    return "K4_OK";
    case K4_ERR_NULL_ARG:          return "K4_ERR_NULL_ARG";
    case K4_ERR_INVALID_ARG:       return "K4_ERR_INVALID_ARG";
    case K4_ERR_OVERFLOW:          return "K4_ERR_OVERFLOW";
    case K4_ERR_UNDERFLOW:         return "K4_ERR_UNDERFLOW";
    case K4_ERR_NON_FINITE:        return "K4_ERR_NON_FINITE";
    case K4_ERR_INSUFFICIENT_VRAM: return "K4_ERR_INSUFFICIENT_VRAM";
    case K4_ERR_INSUFFICIENT_RAM:  return "K4_ERR_INSUFFICIENT_RAM";
    case K4_ERR_ALREADY_ATTACHED:  return "K4_ERR_ALREADY_ATTACHED";
    case K4_ERR_NOT_ATTACHED:      return "K4_ERR_NOT_ATTACHED";
    case K4_ERR_INVALID_STATE:     return "K4_ERR_INVALID_STATE";
    default:                       return "K4_ERR_UNKNOWN";
    }
}

/* -------------------------------------------------------------------------
 * Subsystem 1: CPU-Resident MoE Combine (ik_llama PR 2901 pattern)
 * ------------------------------------------------------------------------- */
static k4_status_t k4_accum_step(
    k4_accum_mode_t mode,
    double         *sum,
    double         *comp,
    double          term)
{
    double t;

    if (!k4_f64_is_finite(term)) {
        return K4_ERR_NON_FINITE;
    }

    t = *sum + term;
    if (!k4_f64_is_finite(t)) {
        return K4_ERR_NON_FINITE;
    }

    if (mode == K4_ACCUM_FP64_NEUMAIER) {
        double delta;
        if (k4_f64_abs(*sum) >= k4_f64_abs(term)) {
            delta = (*sum - t) + term;
        } else {
            delta = (term - t) + *sum;
        }
        *comp += delta;
        if (!k4_f64_is_finite(*comp)) {
            return K4_ERR_NON_FINITE;
        }
    }

    *sum = t;
    return K4_OK;
}

static k4_status_t k4_accum_finalize(
    k4_accum_mode_t mode,
    double          sum,
    double          comp,
    double         *out)
{
    double total = sum;
    if (mode == K4_ACCUM_FP64_NEUMAIER) {
        total = sum + comp;
    }
    if (!k4_f64_is_finite(total)) {
        return K4_ERR_NON_FINITE;
    }
    *out = total;
    return K4_OK;
}

static k4_status_t k4_validate_combine_opts(
    const k4_combine_opts_t *opts,
    k4_combine_opts_t       *resolved)
{
    if (opts == NULL) {
        resolved->accum_mode = K4_ACCUM_FP64_NEUMAIER;
        resolved->require_nonneg_weights = 0;
        resolved->check_weight_sum = 0;
        resolved->weight_sum_tol = 0.0;
        return K4_OK;
    }

    if (opts->accum_mode != K4_ACCUM_FP64_SEQ &&
        opts->accum_mode != K4_ACCUM_FP64_NEUMAIER) {
        return K4_ERR_INVALID_ARG;
    }
    if (!k4_is_bool_flag(opts->require_nonneg_weights) ||
        !k4_is_bool_flag(opts->check_weight_sum)) {
        return K4_ERR_INVALID_ARG;
    }
    if (opts->check_weight_sum) {
        if (!k4_f64_is_finite(opts->weight_sum_tol) ||
            opts->weight_sum_tol < 0.0) {
            return K4_ERR_INVALID_ARG;
        }
    }

    resolved->accum_mode = opts->accum_mode;
    resolved->require_nonneg_weights = opts->require_nonneg_weights;
    resolved->check_weight_sum = opts->check_weight_sum;
    resolved->weight_sum_tol = opts->weight_sum_tol;
    return K4_OK;
}

static k4_status_t k4_zero_combine_stats(k4_combine_stats_t *s)
{
    if (s != NULL) {
        s->router_weight_sum = 0.0;
        s->max_abs_output = 0.0;
        s->zero_weight_skipped = 0u;
    }
    return K4_OK;
}

k4_status_t k4_moe_combine_f64_oracle(
    const double            *expert_outputs,
    const double            *router_weights,
    uint32_t                 active_experts,
    uint32_t                 hidden_dim,
    const double            *shared_output,
    double                   shared_weight,
    const k4_combine_opts_t *opts,
    double                  *out_sum,
    k4_combine_stats_t      *out_stats)
{
    k4_combine_opts_t cfg;
    uint64_t total_elems;
    uint32_t k;
    uint32_t d;
    uint32_t zero_skipped = 0u;
    double   w_sum = 0.0;
    double   w_comp = 0.0;
    double   w_total = 0.0;
    double   max_abs = 0.0;
    k4_status_t st;

    (void)k4_zero_combine_stats(out_stats);

    if (expert_outputs == NULL || router_weights == NULL || out_sum == NULL) {
        return K4_ERR_NULL_ARG;
    }
    if (active_experts == 0u || hidden_dim == 0u) {
        return K4_ERR_INVALID_ARG;
    }

    st = k4_mul_u64((uint64_t)active_experts, (uint64_t)hidden_dim, &total_elems);
    if (st != K4_OK || total_elems > (uint64_t)SIZE_MAX) {
        return K4_ERR_OVERFLOW;
    }

    st = k4_validate_combine_opts(opts, &cfg);
    if (st != K4_OK) {
        return st;
    }

    /* Validate all router weights upfront (fail-closed before accumulation). */
    for (k = 0u; k < active_experts; ++k) {
        double w = router_weights[k];
        if (!k4_f64_is_finite(w)) {
            return K4_ERR_NON_FINITE;
        }
        if (cfg.require_nonneg_weights && w < 0.0) {
            return K4_ERR_INVALID_ARG;
        }
        if (w == 0.0) {
            zero_skipped += 1u;
        }
        st = k4_accum_step(cfg.accum_mode, &w_sum, &w_comp, w);
        if (st != K4_OK) {
            return st;
        }
    }

    if (shared_output != NULL) {
        if (!k4_f64_is_finite(shared_weight)) {
            return K4_ERR_NON_FINITE;
        }
        if (cfg.require_nonneg_weights && shared_weight < 0.0) {
            return K4_ERR_INVALID_ARG;
        }
        st = k4_accum_step(cfg.accum_mode, &w_sum, &w_comp, shared_weight);
        if (st != K4_OK) {
            return st;
        }
    }

    st = k4_accum_finalize(cfg.accum_mode, w_sum, w_comp, &w_total);
    if (st != K4_OK) {
        return st;
    }

    if (cfg.check_weight_sum) {
        double err = k4_f64_abs(w_total - 1.0);
        if (!k4_f64_is_finite(err) || err > cfg.weight_sum_tol) {
            return K4_ERR_INVALID_ARG;
        }
    }

    /* Canonical accumulation order: k = 0..active_experts-1, then shared expert. */
    for (d = 0u; d < hidden_dim; ++d) {
        double acc = 0.0;
        double comp = 0.0;
        double res = 0.0;
        double abs_res;

        for (k = 0u; k < active_experts; ++k) {
            size_t idx = (size_t)k * (size_t)hidden_dim + (size_t)d;
            double x = expert_outputs[idx];
            double w = router_weights[k];

            /* Always validate finite input even when w == 0.0 (anti-poisoning). */
            if (!k4_f64_is_finite(x)) {
                return K4_ERR_NON_FINITE;
            }
            if (w == 0.0) {
                continue;
            }
            st = k4_accum_step(cfg.accum_mode, &acc, &comp, w * x);
            if (st != K4_OK) {
                return st;
            }
        }

        if (shared_output != NULL) {
            double sx = shared_output[d];
            if (!k4_f64_is_finite(sx)) {
                return K4_ERR_NON_FINITE;
            }
            if (shared_weight != 0.0) {
                st = k4_accum_step(cfg.accum_mode, &acc, &comp, shared_weight * sx);
                if (st != K4_OK) {
                    return st;
                }
            }
        }

        st = k4_accum_finalize(cfg.accum_mode, acc, comp, &res);
        if (st != K4_OK) {
            return st;
        }
        out_sum[d] = res;
        abs_res = k4_f64_abs(res);
        if (abs_res > max_abs) {
            max_abs = abs_res;
        }
    }

    if (out_stats != NULL) {
        out_stats->router_weight_sum = w_total;
        out_stats->max_abs_output = max_abs;
        out_stats->zero_weight_skipped = zero_skipped;
    }
    return K4_OK;
}

k4_status_t k4_moe_combine_f32_to_f64_oracle(
    const float             *expert_outputs,
    const float             *router_weights,
    uint32_t                 active_experts,
    uint32_t                 hidden_dim,
    const float             *shared_output,
    float                    shared_weight,
    const k4_combine_opts_t *opts,
    double                  *out_sum,
    k4_combine_stats_t      *out_stats)
{
    k4_combine_opts_t cfg;
    uint64_t total_elems;
    uint32_t k;
    uint32_t d;
    uint32_t zero_skipped = 0u;
    double   w_sum = 0.0;
    double   w_comp = 0.0;
    double   w_total = 0.0;
    double   max_abs = 0.0;
    k4_status_t st;

    (void)k4_zero_combine_stats(out_stats);

    if (expert_outputs == NULL || router_weights == NULL || out_sum == NULL) {
        return K4_ERR_NULL_ARG;
    }
    if (active_experts == 0u || hidden_dim == 0u) {
        return K4_ERR_INVALID_ARG;
    }

    st = k4_mul_u64((uint64_t)active_experts, (uint64_t)hidden_dim, &total_elems);
    if (st != K4_OK || total_elems > (uint64_t)SIZE_MAX) {
        return K4_ERR_OVERFLOW;
    }

    st = k4_validate_combine_opts(opts, &cfg);
    if (st != K4_OK) {
        return st;
    }

    for (k = 0u; k < active_experts; ++k) {
        float wf = router_weights[k];
        double w;
        if (!k4_f32_is_finite(wf)) {
            return K4_ERR_NON_FINITE;
        }
        w = (double)wf;
        if (cfg.require_nonneg_weights && w < 0.0) {
            return K4_ERR_INVALID_ARG;
        }
        if (w == 0.0) {
            zero_skipped += 1u;
        }
        st = k4_accum_step(cfg.accum_mode, &w_sum, &w_comp, w);
        if (st != K4_OK) {
            return st;
        }
    }

    if (shared_output != NULL) {
        double sw;
        if (!k4_f32_is_finite(shared_weight)) {
            return K4_ERR_NON_FINITE;
        }
        sw = (double)shared_weight;
        if (cfg.require_nonneg_weights && sw < 0.0) {
            return K4_ERR_INVALID_ARG;
        }
        st = k4_accum_step(cfg.accum_mode, &w_sum, &w_comp, sw);
        if (st != K4_OK) {
            return st;
        }
    }

    st = k4_accum_finalize(cfg.accum_mode, w_sum, w_comp, &w_total);
    if (st != K4_OK) {
        return st;
    }

    if (cfg.check_weight_sum) {
        double err = k4_f64_abs(w_total - 1.0);
        if (!k4_f64_is_finite(err) || err > cfg.weight_sum_tol) {
            return K4_ERR_INVALID_ARG;
        }
    }

    for (d = 0u; d < hidden_dim; ++d) {
        double acc = 0.0;
        double comp = 0.0;
        double res = 0.0;
        double abs_res;

        for (k = 0u; k < active_experts; ++k) {
            size_t idx = (size_t)k * (size_t)hidden_dim + (size_t)d;
            float xf = expert_outputs[idx];
            double w = (double)router_weights[k];

            if (!k4_f32_is_finite(xf)) {
                return K4_ERR_NON_FINITE;
            }
            if (w == 0.0) {
                continue;
            }
            st = k4_accum_step(cfg.accum_mode, &acc, &comp, w * (double)xf);
            if (st != K4_OK) {
                return st;
            }
        }

        if (shared_output != NULL) {
            float sxf = shared_output[d];
            double sw = (double)shared_weight;
            if (!k4_f32_is_finite(sxf)) {
                return K4_ERR_NON_FINITE;
            }
            if (sw != 0.0) {
                st = k4_accum_step(cfg.accum_mode, &acc, &comp, sw * (double)sxf);
                if (st != K4_OK) {
                    return st;
                }
            }
        }

        st = k4_accum_finalize(cfg.accum_mode, acc, comp, &res);
        if (st != K4_OK) {
            return st;
        }
        out_sum[d] = res;
        abs_res = k4_f64_abs(res);
        if (abs_res > max_abs) {
            max_abs = abs_res;
        }
    }

    if (out_stats != NULL) {
        out_stats->router_weight_sum = w_total;
        out_stats->max_abs_output = max_abs;
        out_stats->zero_weight_skipped = zero_skipped;
    }
    return K4_OK;
}

k4_status_t k4_moe_compare_f64(
    const double *ref,
    const double *cand,
    uint32_t      len,
    double       *out_max_abs_err,
    double       *out_max_rel_err)
{
    uint32_t i;
    double max_abs = 0.0;
    double max_rel = 0.0;

    if (ref == NULL || cand == NULL ||
        out_max_abs_err == NULL || out_max_rel_err == NULL) {
        return K4_ERR_NULL_ARG;
    }
    if (len == 0u) {
        return K4_ERR_INVALID_ARG;
    }

    for (i = 0u; i < len; ++i) {
        double r = ref[i];
        double c = cand[i];
        double diff;
        double denom;
        double rel;

        if (!k4_f64_is_finite(r) || !k4_f64_is_finite(c)) {
            return K4_ERR_NON_FINITE;
        }
        diff = k4_f64_abs(c - r);
        if (!k4_f64_is_finite(diff)) {
            return K4_ERR_NON_FINITE;
        }
        denom = k4_f64_abs(r);
        rel = (denom > 0.0) ? (diff / denom) : diff;
        if (!k4_f64_is_finite(rel)) {
            return K4_ERR_NON_FINITE;
        }
        if (diff > max_abs) {
            max_abs = diff;
        }
        if (rel > max_rel) {
            max_rel = rel;
        }
    }

    *out_max_abs_err = max_abs;
    *out_max_rel_err = max_rel;
    return K4_OK;
}

static void k4_zero_pcie_result(k4_pcie_accounting_result_t *r)
{
    r->provenance_tag = K4_PROVENANCE_MODEL_ASSUMPTION;
    r->pr2901_d2h_bytes_per_tl = 0ULL;
    r->pr2901_h2d_bytes_per_tl = 0ULL;
    r->pr2901_total_bytes_per_tl = 0ULL;
    r->gpu_comb_d2h_bytes_per_tl = 0ULL;
    r->gpu_comb_h2d_bytes_per_tl = 0ULL;
    r->gpu_comb_total_bytes_per_tl = 0ULL;
    r->gpu_stream_h2d_bytes_per_tl = 0ULL;
    r->pr2901_total_bytes = 0ULL;
    r->gpu_comb_total_bytes = 0ULL;
    r->gpu_stream_total_bytes = 0ULL;
    r->h2d_reduction_permille = 0ULL;
    r->total_reduction_permille = 0ULL;
    r->stream_vs_pr2901_permille = 0ULL;
}

k4_status_t k4_pcie_calc_moe_bytes(
    const k4_pcie_accounting_input_t *in,
    k4_pcie_accounting_result_t      *out)
{
    uint64_t vec_bytes;
    uint64_t route_elem_bytes;
    uint64_t route_meta_bytes;
    uint64_t weight_meta_bytes = 0ULL;
    uint64_t total_active_out;
    uint64_t pr_d2h;
    uint64_t pr_h2d;
    uint64_t pr_tot;
    uint64_t gc_d2h_vecs;
    uint64_t gc_d2h;
    uint64_t gc_h2d_vecs;
    uint64_t gc_h2d;
    uint64_t gc_tot;
    uint64_t gs_h2d;
    uint64_t tl_count;
    uint64_t pr_all;
    uint64_t gc_all;
    uint64_t gs_all;
    uint64_t h2d_ratio;
    uint64_t tot_ratio;
    uint64_t stream_ratio = 0ULL;
    k4_status_t st;

    if (in == NULL || out == NULL) {
        return K4_ERR_NULL_ARG;
    }
    k4_zero_pcie_result(out);

    if (in->top_k == 0u ||
        in->hidden_dim == 0u ||
        in->act_elem_bytes == 0u ||
        in->n_tokens == 0ULL ||
        in->n_layers == 0ULL ||
        in->naive_input_copies == 0u ||
        in->naive_input_copies > in->top_k ||
        in->miss_experts_per_layer > in->top_k ||
        !k4_is_bool_flag(in->gpu_applies_weights)) {
        return K4_ERR_INVALID_ARG;
    }

    st = k4_mul_u64((uint64_t)in->hidden_dim, (uint64_t)in->act_elem_bytes, &vec_bytes);
    if (st != K4_OK) {
        return st;
    }

    st = k4_add_u64((uint64_t)in->expert_id_bytes, (uint64_t)in->router_weight_bytes, &route_elem_bytes);
    if (st != K4_OK) {
        return st;
    }
    st = k4_mul_u64((uint64_t)in->top_k, route_elem_bytes, &route_meta_bytes);
    if (st != K4_OK) {
        return st;
    }
    if (in->gpu_applies_weights) {
        st = k4_mul_u64((uint64_t)in->top_k, (uint64_t)in->router_weight_bytes, &weight_meta_bytes);
        if (st != K4_OK) {
            return st;
        }
    }

    st = k4_add_u64((uint64_t)in->top_k, (uint64_t)in->n_shared_cpu_experts, &total_active_out);
    if (st != K4_OK) {
        return st;
    }

    /* PR 2901 CPU-resident combine: 1 hidden vector D2H + route meta, 1 combined vector H2D. */
    pr_h2d = vec_bytes;
    st = k4_add_u64(vec_bytes, route_meta_bytes, &pr_d2h);
    if (st != K4_OK) {
        return st;
    }
    st = k4_add_u64(pr_d2h, pr_h2d, &pr_tot);
    if (st != K4_OK) {
        return st;
    }

    /* Naive GPU-side combine of CPU-computed expert outputs. */
    st = k4_mul_u64((uint64_t)in->naive_input_copies, vec_bytes, &gc_d2h_vecs);
    if (st != K4_OK) {
        return st;
    }
    st = k4_add_u64(gc_d2h_vecs, route_meta_bytes, &gc_d2h);
    if (st != K4_OK) {
        return st;
    }
    st = k4_mul_u64(total_active_out, vec_bytes, &gc_h2d_vecs);
    if (st != K4_OK) {
        return st;
    }
    st = k4_add_u64(gc_h2d_vecs, weight_meta_bytes, &gc_h2d);
    if (st != K4_OK) {
        return st;
    }
    st = k4_add_u64(gc_d2h, gc_h2d, &gc_tot);
    if (st != K4_OK) {
        return st;
    }

    /* Raw expert weight streaming on cache miss. */
    st = k4_mul_u64((uint64_t)in->miss_experts_per_layer, in->expert_weight_bytes, &gs_h2d);
    if (st != K4_OK) {
        return st;
    }

    st = k4_mul_u64(in->n_tokens, in->n_layers, &tl_count);
    if (st != K4_OK) {
        return st;
    }
    st = k4_mul_u64(pr_tot, tl_count, &pr_all);
    if (st != K4_OK) {
        return st;
    }
    st = k4_mul_u64(gc_tot, tl_count, &gc_all);
    if (st != K4_OK) {
        return st;
    }
    st = k4_mul_u64(gs_h2d, tl_count, &gs_all);
    if (st != K4_OK) {
        return st;
    }

    st = k4_mul_div_u64(gc_h2d, K4_PERMILLE_ONE, pr_h2d, 0, &h2d_ratio);
    if (st != K4_OK) {
        return st;
    }
    st = k4_mul_div_u64(gc_tot, K4_PERMILLE_ONE, pr_tot, 0, &tot_ratio);
    if (st != K4_OK) {
        return st;
    }
    if (gs_h2d > 0ULL) {
        st = k4_mul_div_u64(gs_h2d, K4_PERMILLE_ONE, pr_tot, 0, &stream_ratio);
        if (st != K4_OK) {
            return st;
        }
    }

    out->provenance_tag = K4_PROVENANCE_MODEL_ASSUMPTION;
    out->pr2901_d2h_bytes_per_tl = pr_d2h;
    out->pr2901_h2d_bytes_per_tl = pr_h2d;
    out->pr2901_total_bytes_per_tl = pr_tot;
    out->gpu_comb_d2h_bytes_per_tl = gc_d2h;
    out->gpu_comb_h2d_bytes_per_tl = gc_h2d;
    out->gpu_comb_total_bytes_per_tl = gc_tot;
    out->gpu_stream_h2d_bytes_per_tl = gs_h2d;
    out->pr2901_total_bytes = pr_all;
    out->gpu_comb_total_bytes = gc_all;
    out->gpu_stream_total_bytes = gs_all;
    out->h2d_reduction_permille = h2d_ratio;
    out->total_reduction_permille = tot_ratio;
    out->stream_vs_pr2901_permille = stream_ratio;
    return K4_OK;
}

k4_status_t k4_pcie_roofline_ns(
    uint64_t  bytes,
    uint64_t  bw_mbps,
    uint64_t *out_ns)
{
    if (out_ns == NULL) {
        return K4_ERR_NULL_ARG;
    }
    *out_ns = 0ULL;
    if (bw_mbps == 0ULL) {
        return K4_ERR_INVALID_ARG;
    }
    return k4_mul_div_u64(bytes, 1000ULL, bw_mbps, 1, out_ns);
}

/* -------------------------------------------------------------------------
 * Subsystem 2: --ctx auto MoE-Residency Floor Calculator
 * ------------------------------------------------------------------------- */
uint64_t k4_card_reserve_mib(uint64_t total_vram_mib)
{
    return (total_vram_mib <= K4_SMALL_VRAM_CAP_MIB)
        ? K4_RESERVE_SMALL_VRAM_MIB
        : K4_RESERVE_LARGE_VRAM_MIB;
}

static void k4_zero_ctx_plan(k4_ctx_auto_plan_t *p)
{
    p->card_reserve_mib = 0ULL;
    p->usable_vram_mib = 0ULL;
    p->fixed_mib = 0ULL;
    p->after_dense_mib = 0ULL;
    p->reserved_moe_mib = 0ULL;
    p->kv_budget_mib = 0ULL;
    p->unallocated_mib = 0ULL;
    p->lazy_mmproj_saved_mib = 0ULL;
    p->ctx_tokens = 0ULL;
    p->expert_residency_permille = 0u;
    p->expert_floor_clamped = 0;
    p->all_experts_fit = 0;
}

k4_status_t k4_compute_ctx_auto_plan(
    const k4_ctx_auto_config_t *cfg,
    k4_ctx_auto_plan_t         *out)
{
    uint64_t total_bytes_check;
    uint64_t reserve_mib;
    uint64_t effective_free_mib;
    uint64_t mmproj_active_mib;
    uint64_t mmproj_saved_mib;
    uint64_t tmp;
    uint64_t usable_mib;
    uint64_t fixed_mib;
    uint64_t fixed_plus_kv_min;
    uint64_t after_dense_mib;
    uint32_t after_dense_permille;
    uint64_t floor_frac_mib = 0ULL;
    uint64_t share_mib = 0ULL;
    uint64_t raw_expert_floor;
    uint64_t reserved_moe_mib;
    uint64_t extra_kv_mib;
    uint64_t kv_budget_mib;
    uint64_t unallocated_mib = 0ULL;
    uint64_t kv_budget_bytes;
    uint64_t ctx_align;
    uint64_t ctx_raw;
    uint64_t ctx_tokens;
    uint64_t residency_pm = K4_PERMILLE_ONE;
    int      clamped = 0;
    k4_status_t st;

    if (cfg == NULL || out == NULL) {
        return K4_ERR_NULL_ARG;
    }
    k4_zero_ctx_plan(out);

    if (cfg->total_vram_mib == 0ULL ||
        cfg->bytes_per_kv_tok == 0ULL ||
        cfg->expert_floor_permille > (uint32_t)K4_PERMILLE_ONE ||
        cfg->expert_after_dense_permille > (uint32_t)K4_PERMILLE_ONE ||
        !k4_is_bool_flag(cfg->use_win11_dxgi) ||
        !k4_is_bool_flag(cfg->strict_expert_floor) ||
        !k4_is_bool_flag(cfg->mmproj_active)) {
        return K4_ERR_INVALID_ARG;
    }

    /* Guard against MiB values wrapping byte calculations (e.g. UINT64_MAX). */
    st = k4_mul_u64(cfg->total_vram_mib, K4_BYTES_PER_MIB, &total_bytes_check);
    if (st != K4_OK) {
        return st;
    }
    st = k4_mul_u64(cfg->mmproj_mib, K4_BYTES_PER_MIB, &total_bytes_check);
    if (st != K4_OK) {
        return st;
    }
    if (cfg->free_vram_mib > cfg->total_vram_mib) {
        return K4_ERR_INVALID_ARG;
    }

    effective_free_mib = cfg->free_vram_mib;
    if (cfg->use_win11_dxgi) {
        uint64_t dxgi_remaining_mib;
        st = k4_sub_u64(cfg->dxgi_budget_mib, cfg->dxgi_current_usage_mib, &dxgi_remaining_mib);
        if (st != K4_OK) {
            return st;
        }
        effective_free_mib = k4_min_u64(dxgi_remaining_mib, cfg->free_vram_mib);
    }

    reserve_mib = (cfg->reserve_override_mib > 0ULL)
        ? cfg->reserve_override_mib
        : k4_card_reserve_mib(cfg->total_vram_mib);
    if (reserve_mib > cfg->total_vram_mib) {
        return K4_ERR_INVALID_ARG;
    }

    mmproj_active_mib = cfg->mmproj_active ? cfg->mmproj_mib : 0ULL;
    mmproj_saved_mib  = cfg->mmproj_active ? 0ULL : cfg->mmproj_mib;

    st = k4_add_u64(reserve_mib, mmproj_active_mib, &tmp);
    if (st != K4_OK) {
        return st;
    }
    if (effective_free_mib < tmp) {
        return K4_ERR_INSUFFICIENT_VRAM;
    }
    usable_mib = effective_free_mib - tmp;

    st = k4_add_u64(cfg->dense_weights_mib, cfg->scratch_mib, &fixed_mib);
    if (st != K4_OK) {
        return st;
    }
    st = k4_add_u64(fixed_mib, cfg->lmhead_mib, &fixed_mib);
    if (st != K4_OK) {
        return st;
    }
    st = k4_add_u64(fixed_mib, cfg->mtp_opt_mib, &fixed_mib);
    if (st != K4_OK) {
        return st;
    }

    st = k4_add_u64(fixed_mib, cfg->kv_min_mib, &fixed_plus_kv_min);
    if (st != K4_OK) {
        return st;
    }
    if (usable_mib < fixed_plus_kv_min) {
        return K4_ERR_INSUFFICIENT_VRAM;
    }
    after_dense_mib = usable_mib - fixed_plus_kv_min;

    after_dense_permille = (cfg->expert_after_dense_permille > 0u)
        ? cfg->expert_after_dense_permille
        : K4_DEFAULT_EXPERT_AFTER_DENSE_PERMILLE;

    if (cfg->all_experts_mib > 0ULL) {
        st = k4_mul_permille_ceil_u64(
            cfg->all_experts_mib, (uint64_t)cfg->expert_floor_permille, &floor_frac_mib);
        if (st != K4_OK) {
            return st;
        }
        floor_frac_mib = k4_min_u64(cfg->all_experts_mib, floor_frac_mib);

        st = k4_mul_permille_floor_u64(
            after_dense_mib, (uint64_t)after_dense_permille, &share_mib);
        if (st != K4_OK) {
            return st;
        }

        raw_expert_floor = k4_min_u64(
            cfg->all_experts_mib, k4_max_u64(floor_frac_mib, share_mib));

        if (raw_expert_floor > after_dense_mib) {
            if (cfg->strict_expert_floor) {
                return K4_ERR_INSUFFICIENT_VRAM;
            }
            reserved_moe_mib = after_dense_mib;
            clamped = 1;
        } else {
            reserved_moe_mib = raw_expert_floor;
        }
    } else {
        reserved_moe_mib = 0ULL;
    }

    extra_kv_mib = after_dense_mib - reserved_moe_mib;
    st = k4_add_u64(cfg->kv_min_mib, extra_kv_mib, &kv_budget_mib);
    if (st != K4_OK) {
        return st;
    }

    ctx_align = (cfg->ctx_align > 0ULL) ? cfg->ctx_align : K4_DEFAULT_CTX_ALIGN;
    st = k4_mul_u64(kv_budget_mib, K4_BYTES_PER_MIB, &kv_budget_bytes);
    if (st != K4_OK) {
        return st;
    }
    ctx_raw = kv_budget_bytes / cfg->bytes_per_kv_tok;
    if (cfg->max_ctx_tokens > 0ULL && ctx_raw > cfg->max_ctx_tokens) {
        uint64_t capped_bytes;
        uint64_t capped_kv_mib;
        ctx_raw = cfg->max_ctx_tokens;
        ctx_tokens = k4_align_down_u64(ctx_raw, ctx_align);
        st = k4_mul_u64(ctx_tokens, cfg->bytes_per_kv_tok, &capped_bytes);
        if (st != K4_OK) {
            return st;
        }
        st = k4_div_ceil_u64(capped_bytes, K4_BYTES_PER_MIB, &capped_kv_mib);
        if (st != K4_OK) {
            return st;
        }
        if (capped_kv_mib < kv_budget_mib) {
            unallocated_mib = kv_budget_mib - capped_kv_mib;
            kv_budget_mib = capped_kv_mib;
        }
    } else {
        ctx_tokens = k4_align_down_u64(ctx_raw, ctx_align);
    }

    if (cfg->min_ctx_tokens > 0ULL && ctx_tokens < cfg->min_ctx_tokens) {
        return K4_ERR_INSUFFICIENT_VRAM;
    }

    if (cfg->all_experts_mib > 0ULL) {
        st = k4_mul_div_u64(
            reserved_moe_mib, K4_PERMILLE_ONE, cfg->all_experts_mib, 0, &residency_pm);
        if (st != K4_OK) {
            return st;
        }
    }

    out->card_reserve_mib = reserve_mib;
    out->usable_vram_mib = usable_mib;
    out->fixed_mib = fixed_mib;
    out->after_dense_mib = after_dense_mib;
    out->reserved_moe_mib = reserved_moe_mib;
    out->kv_budget_mib = kv_budget_mib;
    out->unallocated_mib = unallocated_mib;
    out->lazy_mmproj_saved_mib = mmproj_saved_mib;
    out->ctx_tokens = ctx_tokens;
    out->expert_residency_permille = (uint32_t)residency_pm;
    out->expert_floor_clamped = clamped;
    out->all_experts_fit = (reserved_moe_mib == cfg->all_experts_mib) ? 1 : 0;
    return K4_OK;
}

/* -------------------------------------------------------------------------
 * Subsystem 3: XCPU=0 PCIe-Link Decision Policy (+ Wave U / V3-GPU, XBUF, PLE)
 * ------------------------------------------------------------------------- */
static void k4_zero_link_decision(k4_link_policy_decision_t *d)
{
    d->link_class = K4_LINK_UNKNOWN;
    d->effective_bw_mbps = 0ULL;
    d->xcpu_mode = K4_XCPU_DEFAULT;
    d->use_pr2901_cpu_combine = 0;
    d->keep_wc_ring_off_narrow_link = 0;
    d->xbuf_enabled = 0;
    d->ple_warm_enabled = 0;
    d->moe_to_vram_permille = 0u;
    d->reason_flags = K4_REASON_NONE;
}

k4_status_t k4_xcpu_link_policy_eval(
    const k4_link_policy_input_t *in,
    k4_link_policy_decision_t    *out)
{
    uint64_t bw_thresh;
    uint64_t narrow_bw;
    uint64_t min_exp_bytes;
    uint64_t max_gpu_bw;
    uint32_t massive_ratio_pm;
    uint64_t eff_bw = 0ULL;
    uint64_t moe_ratio_pm = 0ULL;
    uint64_t xbuf_req_tier;
    uint64_t xbuf_req_ram;
    int      is_massive_host_moe = 0;
    int      xcpu = K4_XCPU_DEFAULT;
    uint32_t flags = K4_REASON_NONE;
    k4_link_class_t lclass = K4_LINK_UNKNOWN;
    k4_status_t st;

    if (in == NULL || out == NULL) {
        return K4_ERR_NULL_ARG;
    }
    k4_zero_link_decision(out);

    if (!k4_is_bool_flag(in->link_bw_known) ||
        !k4_is_bool_flag(in->experts_resident_in_ram) ||
        in->user_xcpu_override < -1 || in->user_xcpu_override > 1) {
        return K4_ERR_INVALID_ARG;
    }

    if (in->link_bw_known && (in->h2d_bw_mbps == 0ULL || in->d2h_bw_mbps == 0ULL)) {
        return K4_ERR_INVALID_ARG;
    }

    bw_thresh = (in->pcie_bw_threshold_mbps > 0ULL)
        ? in->pcie_bw_threshold_mbps
        : K4_DEFAULT_PCIE_BW_THRESHOLD_MBPS;
    narrow_bw = (in->narrow_bw_mbps > 0ULL)
        ? in->narrow_bw_mbps
        : K4_DEFAULT_NARROW_BW_MBPS;
    if (narrow_bw >= bw_thresh) {
        return K4_ERR_INVALID_ARG;
    }

    min_exp_bytes = (in->min_expert_bytes_for_xcpu > 0ULL)
        ? in->min_expert_bytes_for_xcpu
        : K4_DEFAULT_XCPU_MIN_EXPERT_BYTES;
    max_gpu_bw = (in->max_gpu_bw_for_xcpu_mbps > 0ULL)
        ? in->max_gpu_bw_for_xcpu_mbps
        : K4_DEFAULT_XCPU_MAX_GPU_DECODE_BW_MBPS;
    massive_ratio_pm = (in->massive_moe_ratio_permille > 0u)
        ? in->massive_moe_ratio_permille
        : K4_DEFAULT_MASSIVE_MOE_RATIO_PERMILLE;

    if (in->link_bw_known) {
        eff_bw = k4_min_u64(in->h2d_bw_mbps, in->d2h_bw_mbps);
        if (eff_bw <= narrow_bw) {
            lclass = K4_LINK_NARROW_CAPPED;
            flags |= K4_REASON_MEASURED_LINK_CAP;
            out->keep_wc_ring_off_narrow_link = 1;
            /* Wave U / V3-GPU lesson: nominal Gen4/5 x8/x16 slot capped at ~1.7 GB/s. */
            if (in->pcie_gen >= 4u && in->pcie_lanes >= 8u) {
                flags |= K4_REASON_PLATFORM_CAP_OVERRIDE;
            }
        } else if (eff_bw < bw_thresh) {
            lclass = K4_LINK_SLOW;
        } else {
            lclass = K4_LINK_FAST;
        }
    } else {
        lclass = K4_LINK_UNKNOWN;
        flags |= K4_REASON_LINK_UNKNOWN;
    }

    if (in->total_moe_bytes > 0ULL && in->usable_vram_mib > 0ULL) {
        uint64_t usable_bytes;
        st = k4_mul_u64(in->usable_vram_mib, K4_BYTES_PER_MIB, &usable_bytes);
        if (st != K4_OK) {
            return st;
        }
        st = k4_mul_div_u64(
            in->total_moe_bytes, K4_PERMILLE_ONE, usable_bytes, 0, &moe_ratio_pm);
        if (st == K4_ERR_OVERFLOW) {
            moe_ratio_pm = UINT32_MAX;
        } else if (st != K4_OK) {
            return st;
        }
        if (moe_ratio_pm >= (uint64_t)massive_ratio_pm && in->experts_resident_in_ram) {
            is_massive_host_moe = 1;
        }
    }

    if (in->user_xcpu_override == 0) {
        xcpu = 0;
        flags |= K4_REASON_USER_OVERRIDE;
    } else if (in->user_xcpu_override == 1) {
        xcpu = 1;
        flags |= K4_REASON_USER_OVERRIDE;
        if (lclass == K4_LINK_FAST) {
            flags |= K4_REASON_WARN_TRAP11_FAST_LINK;
        }
    } else if (in->expert_bytes == 0ULL && in->total_moe_bytes == 0ULL) {
        xcpu = 0;
        flags |= K4_REASON_DENSE_MODEL;
    } else if (lclass == K4_LINK_NARROW_CAPPED) {
        xcpu = 1;
    } else if (is_massive_host_moe && in->expert_bytes >= min_exp_bytes) {
        xcpu = 1;
        flags |= K4_REASON_MASSIVE_HOST_MOE;
    } else if (lclass == K4_LINK_SLOW) {
        int exp_ok = (in->expert_bytes >= min_exp_bytes) ? 1 : 0;
        int gpu_ok = (in->gpu_decode_bw_mbps <= max_gpu_bw) ? 1 : 0;
        if (!exp_ok) {
            flags |= K4_REASON_SMALL_EXPERT_SKIP;
        }
        if (!gpu_ok) {
            flags |= K4_REASON_FAST_GPU_SKIP;
        }
        if (exp_ok && gpu_ok) {
            xcpu = 1;
            flags |= K4_REASON_SLOW_LINK_SPEC_GATE;
        } else {
            xcpu = 0;
            flags |= K4_REASON_DEFAULT_GPU_COPY;
        }
    } else {
        /* Fast Gen4/5 x8/x16 link or unknown link defaults strictly to XCPU=0. */
        xcpu = 0;
        flags |= K4_REASON_DEFAULT_GPU_COPY;
    }

    /* XBUF (§5A.2): OS page-cache hybrid tier when free_ram >= max(16 GiB, tier + 8 GiB). */
    st = k4_add_u64(in->host_tier_mib, K4_XBUF_TIER_HEADROOM_MIB, &xbuf_req_tier);
    if (st == K4_OK) {
        xbuf_req_ram = k4_max_u64(K4_XBUF_MIN_FREE_RAM_MIB, xbuf_req_tier);
        if (in->free_ram_mib >= xbuf_req_ram) {
            out->xbuf_enabled = 1;
            flags |= K4_REASON_XBUF_ENABLED;
        }
    }

    /* PLE_WARM (§5A.2): background sequential reader if free_ram >= table_mib + 4 GiB. */
    if (in->ple_table_bytes > 0ULL) {
        uint64_t table_mib;
        uint64_t ple_req_ram;
        st = k4_div_ceil_u64(in->ple_table_bytes, K4_BYTES_PER_MIB, &table_mib);
        if (st == K4_OK) {
            st = k4_add_u64(table_mib, K4_PLE_WARM_HEADROOM_MIB, &ple_req_ram);
            if (st == K4_OK && in->free_ram_mib >= ple_req_ram) {
                out->ple_warm_enabled = 1;
                flags |= K4_REASON_PLE_WARM_ENABLED;
            }
        }
    }

    out->link_class = lclass;
    out->effective_bw_mbps = eff_bw;
    out->xcpu_mode = xcpu;
    out->use_pr2901_cpu_combine = (xcpu == 1 && in->experts_resident_in_ram != 0) ? 1 : 0;
    out->moe_to_vram_permille = (moe_ratio_pm > (uint64_t)UINT32_MAX)
        ? UINT32_MAX
        : (uint32_t)moe_ratio_pm;
    out->reason_flags = flags;
    return K4_OK;
}

k4_status_t k4_compute_host_pin_budget_mib(
    uint64_t  ram_total_mib,
    uint64_t  missing_expert_mib,
    uint64_t  wddm_desktop_cap_mib,
    uint64_t *out_reserve_mib,
    uint64_t *out_budget_mib)
{
    uint64_t pct_reserve;
    uint64_t reserve_mib;
    uint64_t raw_mib = 0ULL;
    uint64_t budget;
    k4_status_t st;

    if (out_reserve_mib == NULL || out_budget_mib == NULL) {
        return K4_ERR_NULL_ARG;
    }
    *out_reserve_mib = 0ULL;
    *out_budget_mib = 0ULL;

    if (ram_total_mib == 0ULL) {
        return K4_ERR_INVALID_ARG;
    }

    st = k4_mul_permille_ceil_u64(
        ram_total_mib, (uint64_t)K4_HOST_PIN_RESERVE_PERMILLE, &pct_reserve);
    if (st != K4_OK) {
        return st;
    }
    reserve_mib = k4_max_u64(K4_HOST_PIN_RESERVE_FLOOR_MIB, pct_reserve);

    if (ram_total_mib > reserve_mib) {
        raw_mib = k4_align_down_u64(ram_total_mib - reserve_mib, K4_MIB_PER_GIB);
    }

    budget = k4_min_u64(missing_expert_mib, raw_mib);
    if (ram_total_mib <= K4_SMALL_RAM_CAP_MIB) {
        budget = k4_min_u64(budget, K4_HOST_PIN_CAP_16G_MIB);
    }
    if (wddm_desktop_cap_mib > 0ULL) {
        budget = k4_min_u64(budget, wddm_desktop_cap_mib);
    }

    *out_reserve_mib = reserve_mib;
    *out_budget_mib = budget;
    return K4_OK;
}

/* -------------------------------------------------------------------------
 * Subsystem 4: Lazy mmproj Accounting State Machine
 * ------------------------------------------------------------------------- */
k4_status_t k4_lazy_mmproj_init(
    k4_lazy_mmproj_t *m,
    uint64_t          mmproj_mib,
    uint64_t          idle_detach_after_ticks)
{
    uint64_t bytes_check;
    k4_status_t st;

    if (m == NULL) {
        return K4_ERR_NULL_ARG;
    }
    st = k4_mul_u64(mmproj_mib, K4_BYTES_PER_MIB, &bytes_check);
    if (st != K4_OK) {
        return st;
    }

    m->mmproj_mib = mmproj_mib;
    m->state = (mmproj_mib == 0ULL) ? K4_MMPROJ_DISABLED : K4_MMPROJ_DETACHED;
    m->active_multimodal_inflight = 0ULL;
    m->attach_count = 0ULL;
    m->detach_count = 0ULL;
    m->text_requests_served = 0ULL;
    m->multimodal_requests_served = 0ULL;
    m->idle_ticks_since_last_mm = 0ULL;
    m->idle_detach_after_ticks = idle_detach_after_ticks;
    return K4_OK;
}

uint64_t k4_lazy_mmproj_active_vram_mib(const k4_lazy_mmproj_t *m)
{
    if (m == NULL || m->state != K4_MMPROJ_ATTACHED) {
        return 0ULL;
    }
    return m->mmproj_mib;
}

uint64_t k4_lazy_mmproj_saved_vram_mib(const k4_lazy_mmproj_t *m)
{
    if (m == NULL || m->state != K4_MMPROJ_DETACHED) {
        return 0ULL;
    }
    return m->mmproj_mib;
}

static int k4_is_valid_modality(k4_request_modality_t mod)
{
    return (mod == K4_MODALITY_TEXT_ONLY ||
            mod == K4_MODALITY_IMAGE ||
            mod == K4_MODALITY_AUDIO ||
            mod == K4_MODALITY_OMNI) ? 1 : 0;
}

k4_status_t k4_lazy_mmproj_on_request_begin(
    k4_lazy_mmproj_t      *m,
    k4_request_modality_t  modality,
    uint64_t               available_vram_mib,
    int                   *out_did_attach)
{
    int attached_now = 0;

    if (out_did_attach != NULL) {
        *out_did_attach = 0;
    }
    if (m == NULL) {
        return K4_ERR_NULL_ARG;
    }
    if (!k4_is_valid_modality(modality)) {
        return K4_ERR_INVALID_ARG;
    }

    if (modality == K4_MODALITY_TEXT_ONLY) {
        if (m->text_requests_served == UINT64_MAX) {
            return K4_ERR_OVERFLOW;
        }
        m->text_requests_served += 1ULL;
        return K4_OK;
    }

    if (m->state == K4_MMPROJ_DISABLED) {
        return K4_ERR_INVALID_STATE;
    }
    if (m->active_multimodal_inflight == UINT64_MAX ||
        m->multimodal_requests_served == UINT64_MAX) {
        return K4_ERR_OVERFLOW;
    }

    if (m->state == K4_MMPROJ_DETACHED) {
        if (available_vram_mib < m->mmproj_mib) {
            return K4_ERR_INSUFFICIENT_VRAM;
        }
        if (m->attach_count == UINT64_MAX) {
            return K4_ERR_OVERFLOW;
        }
        m->state = K4_MMPROJ_ATTACHED;
        m->attach_count += 1ULL;
        attached_now = 1;
    }

    m->active_multimodal_inflight += 1ULL;
    m->multimodal_requests_served += 1ULL;
    m->idle_ticks_since_last_mm = 0ULL;
    if (out_did_attach != NULL) {
        *out_did_attach = attached_now;
    }
    return K4_OK;
}

k4_status_t k4_lazy_mmproj_on_request_end(
    k4_lazy_mmproj_t      *m,
    k4_request_modality_t  modality)
{
    if (m == NULL) {
        return K4_ERR_NULL_ARG;
    }
    if (!k4_is_valid_modality(modality)) {
        return K4_ERR_INVALID_ARG;
    }
    if (modality == K4_MODALITY_TEXT_ONLY) {
        return K4_OK;
    }
    if (m->state != K4_MMPROJ_ATTACHED) {
        return K4_ERR_INVALID_STATE;
    }
    if (m->active_multimodal_inflight == 0ULL) {
        return K4_ERR_UNDERFLOW;
    }
    m->active_multimodal_inflight -= 1ULL;
    return K4_OK;
}

k4_status_t k4_lazy_mmproj_try_detach(k4_lazy_mmproj_t *m)
{
    if (m == NULL) {
        return K4_ERR_NULL_ARG;
    }
    if (m->state == K4_MMPROJ_DISABLED || m->active_multimodal_inflight > 0ULL) {
        return K4_ERR_INVALID_STATE;
    }
    if (m->state == K4_MMPROJ_DETACHED) {
        return K4_ERR_NOT_ATTACHED;
    }
    if (m->detach_count == UINT64_MAX) {
        return K4_ERR_OVERFLOW;
    }
    m->state = K4_MMPROJ_DETACHED;
    m->detach_count += 1ULL;
    m->idle_ticks_since_last_mm = 0ULL;
    return K4_OK;
}

k4_status_t k4_lazy_mmproj_on_idle_tick(
    k4_lazy_mmproj_t *m,
    uint64_t          delta_ticks,
    int               force_pressure_detach,
    int              *out_did_detach)
{
    uint64_t new_idle;
    k4_status_t st;

    if (out_did_detach != NULL) {
        *out_did_detach = 0;
    }
    if (m == NULL) {
        return K4_ERR_NULL_ARG;
    }
    if (!k4_is_bool_flag(force_pressure_detach)) {
        return K4_ERR_INVALID_ARG;
    }

    if (m->state != K4_MMPROJ_ATTACHED) {
        return K4_OK;
    }
    if (m->active_multimodal_inflight > 0ULL) {
        m->idle_ticks_since_last_mm = 0ULL;
        return K4_OK;
    }

    st = k4_add_u64(m->idle_ticks_since_last_mm, delta_ticks, &new_idle);
    if (st != K4_OK) {
        return st;
    }
    m->idle_ticks_since_last_mm = new_idle;

    if (force_pressure_detach ||
        (m->idle_detach_after_ticks > 0ULL &&
         m->idle_ticks_since_last_mm >= m->idle_detach_after_ticks)) {
        st = k4_lazy_mmproj_try_detach(m);
        if (st != K4_OK) {
            return st;
        }
        if (out_did_detach != NULL) {
            *out_did_detach = 1;
        }
    }
    return K4_OK;
}

k4_status_t k4_compute_ctx_auto_plan_with_mmproj(
    const k4_ctx_auto_config_t *cfg,
    const k4_lazy_mmproj_t     *mmproj,
    k4_ctx_auto_plan_t         *out)
{
    k4_ctx_auto_config_t local_cfg;

    if (cfg == NULL || mmproj == NULL || out == NULL) {
        return K4_ERR_NULL_ARG;
    }

    if (mmproj->state != K4_MMPROJ_DISABLED &&
        mmproj->state != K4_MMPROJ_DETACHED &&
        mmproj->state != K4_MMPROJ_ATTACHED) {
        return K4_ERR_INVALID_STATE;
    }

    /* Field-by-field copy avoids implicit memcpy under -ffreestanding. */
    local_cfg.total_vram_mib = cfg->total_vram_mib;
    local_cfg.free_vram_mib = cfg->free_vram_mib;
    local_cfg.use_win11_dxgi = cfg->use_win11_dxgi;
    local_cfg.dxgi_budget_mib = cfg->dxgi_budget_mib;
    local_cfg.dxgi_current_usage_mib = cfg->dxgi_current_usage_mib;
    local_cfg.reserve_override_mib = cfg->reserve_override_mib;
    local_cfg.dense_weights_mib = cfg->dense_weights_mib;
    local_cfg.scratch_mib = cfg->scratch_mib;
    local_cfg.lmhead_mib = cfg->lmhead_mib;
    local_cfg.mtp_opt_mib = cfg->mtp_opt_mib;
    local_cfg.kv_min_mib = cfg->kv_min_mib;
    local_cfg.all_experts_mib = cfg->all_experts_mib;
    local_cfg.expert_floor_permille = cfg->expert_floor_permille;
    local_cfg.expert_after_dense_permille = cfg->expert_after_dense_permille;
    local_cfg.strict_expert_floor = cfg->strict_expert_floor;
    local_cfg.bytes_per_kv_tok = cfg->bytes_per_kv_tok;
    local_cfg.ctx_align = cfg->ctx_align;
    local_cfg.min_ctx_tokens = cfg->min_ctx_tokens;
    local_cfg.max_ctx_tokens = cfg->max_ctx_tokens;
    local_cfg.mmproj_mib = mmproj->mmproj_mib;
    local_cfg.mmproj_active = (mmproj->state == K4_MMPROJ_ATTACHED) ? 1 : 0;

    return k4_compute_ctx_auto_plan(&local_cfg, out);
}
