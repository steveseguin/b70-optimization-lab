/* SPDX-License-Identifier: MIT-0 */
/*
 * h4_moe_planner.c — Pure ISO C99 zero-heap, zero-libm reference oracle for
 * Backlog H4: AdaOffload 3-Tier Asymmetric MoE Residency & Activation-Shipping
 * Planner.
 */
#include "h4_moe_planner.h"

#include <string.h>

/* Compile-time ISO C99 sanity assertions (no C11 _Static_assert required). */
typedef char h4m_assert_double_64bit[(sizeof(double) == sizeof(uint64_t)) ? 1 : -1];
typedef char h4m_assert_dtype_mask_fits[(H4M_DTYPE_COUNT <= 31) ? 1 : -1];

/* =========================================================================
 * Bit-Level IEEE-754 & Checked Integer Helpers (Zero libm, Zero Heap)
 * ========================================================================= */
#define H4M_F64_EXP_MASK   UINT64_C(0x7FF0000000000000)
#define H4M_F64_ABS_MASK   UINT64_C(0x7FFFFFFFFFFFFFFF)
#define H4M_SCRATCH_ALIGN  ((size_t)8u)

/* Ill-conditioning floor for centered 4-point OLS: s_xx > eps * x_max^2. */
#define H4M_OLS_COND_EPS   1.0e-14
/* Tiny rounding tolerance when clamping OLS R^2 strictly into [0, 1]. */
#define H4M_R2_ROUND_TOL   1.0e-12

static int h4m_is_finite(double x) {
    uint64_t bits = 0u;
    memcpy(&bits, &x, sizeof(bits));
    return (bits & H4M_F64_EXP_MASK) != H4M_F64_EXP_MASK;
}

static double h4m_fabs(double x) {
    uint64_t bits = 0u;
    double out = 0.0;
    memcpy(&bits, &x, sizeof(bits));
    bits &= H4M_F64_ABS_MASK;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static double h4m_norm_zero(double x) {
    return (x == 0.0) ? 0.0 : x;
}

static double h4m_max2(double a, double b) {
    return (a >= b) ? a : b;
}

static double h4m_min2(double a, double b) {
    return (a <= b) ? a : b;
}

static int h4m_add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a > UINT64_MAX - b) {
        return 0;
    }
    *out = a + b;
    return 1;
}

static int h4m_mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a != 0u && b > UINT64_MAX / a) {
        return 0;
    }
    *out = a * b;
    return 1;
}

static int h4m_add_size(size_t a, size_t b, size_t *out) {
    if (a > ((size_t)-1) - b) {
        return 0;
    }
    *out = a + b;
    return 1;
}

static int h4m_mul_size(size_t a, size_t b, size_t *out) {
    if (a != 0u && b > ((size_t)-1) / a) {
        return 0;
    }
    *out = a * b;
    return 1;
}

static int h4m_align_up_size(size_t value, size_t align, size_t *out) {
    size_t rem = value % align;
    if (rem == 0u) {
        *out = value;
        return 1;
    }
    return h4m_add_size(value, align - rem, out);
}

static int h4m_is_scratch_aligned(const void *ptr) {
#ifdef UINTPTR_MAX
    return (((uintptr_t)ptr) & (H4M_SCRATCH_ALIGN - 1u)) == 0u;
#else
    (void)ptr;
    return 1;
#endif
}

/* =========================================================================
 * Status Strings & Dtype Policy
 * ========================================================================= */
const char *h4m_status_str(h4m_status_t st) {
    switch (st) {
        case H4M_OK:                        return "ok";
        case H4M_ERR_NULL_ARG:              return "null argument";
        case H4M_ERR_INVALID_MODEL:         return "invalid model specification";
        case H4M_ERR_INVALID_BUDGET:        return "invalid budget specification";
        case H4M_ERR_ROUTER_DTYPE_REJECTED: return "router dtype rejected (only FP32 or FP16 allowed)";
        case H4M_ERR_INVALID_DTYPE:         return "invalid dtype";
        case H4M_ERR_DTYPE_MISMATCH:        return "dtype unsupported by target tier mask";
        case H4M_ERR_OVERFLOW:              return "integer overflow";
        case H4M_ERR_BUDGET_UNDERFLOW:      return "budget underflow after reserve/fixed footprint";
        case H4M_ERR_EXCEEDS_ALL_TIERS:     return "experts exceed combined tier 0+1+2 capacity";
        case H4M_ERR_BUFFER_TOO_SMALL:      return "caller buffer or scratch slab too small";
        case H4M_ERR_MISALIGNED_SCRATCH:    return "scratch slab is not 8-byte aligned";
        case H4M_ERR_EXPERT_OUT_OF_RANGE:   return "expert layer_id or expert_id out of range";
        case H4M_ERR_DUPLICATE_EXPERT:      return "duplicate (layer_id, expert_id) entry";
        case H4M_ERR_MISSING_EXPERT:        return "missing (layer_id, expert_id) entry";
        case H4M_ERR_INVALID_EXPERT_SIZE:   return "expert weight_bytes must be > 0";
        case H4M_ERR_INVALID_FREQ:          return "expert frequency must be >= 0.0";
        case H4M_ERR_NON_FINITE:            return "non-finite floating-point value (NaN/Inf)";
        case H4M_ERR_CONSERVATION_VIOLATED: return "residency conservation or disjointness violated";
        case H4M_ERR_INVALID_SAMPLE:        return "OLS sample bytes and time_us must be >= 0.0";
        case H4M_ERR_SINGULAR_X:            return "OLS design matrix singular or ill-conditioned";
        case H4M_ERR_DEGENERATE_FIT:        return "OLS fit degenerate (zero mean latency)";
        case H4M_ERR_NEGATIVE_SLOPE:        return "OLS slope negative (non-physical latency model)";
        case H4M_ERR_INVALID_FIT:           return "OLS fit struct invalid or corrupted";
        case H4M_ERR_NEGATIVE_PREDICTION:   return "OLS predicted latency is negative";
        case H4M_ERR_INVALID_THRESHOLD:     return "prefill switch threshold outside [300, 400]";
        case H4M_ERR_INVALID_DISPATCH:      return "invalid dispatch request geometry";
        default:                            return "unknown h4m status";
    }
}

int h4m_is_router_dtype_allowed(h4m_dtype_t dt) {
    /* Strict Route Flip safety guard: ONLY FP32 or FP16 permitted. */
    return (dt == H4M_DTYPE_FP32 || dt == H4M_DTYPE_FP16) ? 1 : 0;
}

static int h4m_is_valid_dtype(h4m_dtype_t dt) {
    return (dt > H4M_DTYPE_INVALID && dt < H4M_DTYPE_COUNT) ? 1 : 0;
}

h4m_status_t h4m_activation_row_bytes(
    uint32_t hidden_dim,
    h4m_dtype_t act_dtype,
    uint64_t *out_bytes)
{
    uint64_t row = 0u;
    uint64_t blocks = 0u;

    if (out_bytes == NULL) {
        return H4M_ERR_NULL_ARG;
    }
    if (hidden_dim == 0u) {
        return H4M_ERR_INVALID_MODEL;
    }

    switch (act_dtype) {
        case H4M_DTYPE_FP32:
            if (!h4m_mul_u64((uint64_t)hidden_dim, UINT64_C(4), &row)) {
                return H4M_ERR_OVERFLOW;
            }
            break;
        case H4M_DTYPE_FP16:
        case H4M_DTYPE_BF16:
            if (!h4m_mul_u64((uint64_t)hidden_dim, UINT64_C(2), &row)) {
                return H4M_ERR_OVERFLOW;
            }
            break;
        case H4M_DTYPE_Q8_0:
            /* Planar Q8_0: 32 int8 elements + 1 fp16 scale (2 B) = 34 B/block. */
            if ((hidden_dim % 32u) != 0u) {
                return H4M_ERR_INVALID_MODEL;
            }
            blocks = (uint64_t)(hidden_dim / 32u);
            if (!h4m_mul_u64(blocks, UINT64_C(34), &row)) {
                return H4M_ERR_OVERFLOW;
            }
            break;
        default:
            return H4M_ERR_INVALID_DTYPE;
    }

    *out_bytes = row;
    return H4M_OK;
}

h4m_status_t h4m_activation_tensor_bytes(
    uint32_t n_tokens,
    uint32_t hidden_dim,
    h4m_dtype_t act_dtype,
    uint64_t *out_bytes)
{
    uint64_t row = 0u;
    uint64_t total = 0u;
    h4m_status_t st;

    if (out_bytes == NULL) {
        return H4M_ERR_NULL_ARG;
    }

    st = h4m_activation_row_bytes(hidden_dim, act_dtype, &row);
    if (st != H4M_OK) {
        return st;
    }
    if (!h4m_mul_u64((uint64_t)n_tokens, row, &total)) {
        return H4M_ERR_OVERFLOW;
    }

    *out_bytes = total;
    return H4M_OK;
}

/* =========================================================================
 * Scratch Slab Sizing & Layout
 * ========================================================================= */
typedef struct h4m_plan_scratch_layout {
    size_t off_order;
    size_t off_tmp;
    size_t off_canon_to_input;
    size_t off_canon_rank;
    size_t off_seen;
    size_t off_planned_tier;
    size_t off_audit_seen;
    size_t total_bytes;
} h4m_plan_scratch_layout_t;

static h4m_status_t h4m_compute_plan_layout(
    uint32_t total_experts,
    h4m_plan_scratch_layout_t *out)
{
    size_t n = (size_t)total_experts;
    size_t u32_bytes = 0u;
    size_t u32_aligned = 0u;
    size_t u8_aligned = 0u;
    size_t cursor = 0u;

    if (total_experts == 0u || total_experts > H4M_MAX_TOTAL_EXPERTS) {
        return H4M_ERR_INVALID_MODEL;
    }
    if (!h4m_mul_size(n, sizeof(uint32_t), &u32_bytes)) {
        return H4M_ERR_OVERFLOW;
    }
    if (!h4m_align_up_size(u32_bytes, H4M_SCRATCH_ALIGN, &u32_aligned)) {
        return H4M_ERR_OVERFLOW;
    }
    if (!h4m_align_up_size(n, H4M_SCRATCH_ALIGN, &u8_aligned)) {
        return H4M_ERR_OVERFLOW;
    }

    out->off_order = cursor;
    if (!h4m_add_size(cursor, u32_aligned, &cursor)) {
        return H4M_ERR_OVERFLOW;
    }
    out->off_tmp = cursor;
    if (!h4m_add_size(cursor, u32_aligned, &cursor)) {
        return H4M_ERR_OVERFLOW;
    }
    out->off_canon_to_input = cursor;
    if (!h4m_add_size(cursor, u32_aligned, &cursor)) {
        return H4M_ERR_OVERFLOW;
    }
    out->off_canon_rank = cursor;
    if (!h4m_add_size(cursor, u32_aligned, &cursor)) {
        return H4M_ERR_OVERFLOW;
    }
    out->off_seen = cursor;
    if (!h4m_add_size(cursor, u8_aligned, &cursor)) {
        return H4M_ERR_OVERFLOW;
    }
    out->off_planned_tier = cursor;
    if (!h4m_add_size(cursor, u8_aligned, &cursor)) {
        return H4M_ERR_OVERFLOW;
    }
    out->off_audit_seen = cursor;
    if (!h4m_add_size(cursor, u8_aligned, &cursor)) {
        return H4M_ERR_OVERFLOW;
    }
    out->total_bytes = cursor;
    return H4M_OK;
}

h4m_status_t h4m_plan_scratch_bytes(uint32_t total_experts, size_t *out_bytes) {
    h4m_plan_scratch_layout_t layout;
    h4m_status_t st;

    if (out_bytes == NULL) {
        return H4M_ERR_NULL_ARG;
    }
    st = h4m_compute_plan_layout(total_experts, &layout);
    if (st != H4M_OK) {
        return st;
    }
    *out_bytes = layout.total_bytes;
    return H4M_OK;
}

h4m_status_t h4m_verify_scratch_bytes(uint32_t total_experts, size_t *out_bytes) {
    if (out_bytes == NULL) {
        return H4M_ERR_NULL_ARG;
    }
    if (total_experts == 0u || total_experts > H4M_MAX_TOTAL_EXPERTS) {
        return H4M_ERR_INVALID_MODEL;
    }
    *out_bytes = (size_t)total_experts;
    return H4M_OK;
}

/* =========================================================================
 * Model & Budget Validation Helper
 * ========================================================================= */
typedef struct h4m_derived_budgets {
    uint32_t total_experts;
    uint64_t tier0_fixed_bytes;
    uint64_t tier0_usable_bytes;
    uint64_t tier0_expert_budget;
    uint64_t tier1_usable_bytes;
    uint64_t tier1_expert_budget;
    uint64_t tier2_usable_bytes;
} h4m_derived_budgets_t;

static h4m_status_t h4m_validate_model_and_budget(
    const h4m_model_spec_t *model,
    const h4m_budget_spec_t *budget,
    int check_capacity_dtype_masks,
    h4m_derived_budgets_t *out)
{
    uint64_t total_u64 = 0u;
    uint64_t act_row = 0u;
    uint64_t t0_fixed = 0u;
    h4m_status_t st;

    if (model == NULL || budget == NULL || out == NULL) {
        return H4M_ERR_NULL_ARG;
    }
    if (model->num_layers == 0u || model->num_layers > H4M_MAX_LAYERS) {
        return H4M_ERR_INVALID_MODEL;
    }
    if (model->experts_per_layer == 0u ||
        model->experts_per_layer > H4M_MAX_EXPERTS_PER_LAYER) {
        return H4M_ERR_INVALID_MODEL;
    }
    if (!h4m_mul_u64((uint64_t)model->num_layers,
                     (uint64_t)model->experts_per_layer,
                     &total_u64)) {
        return H4M_ERR_OVERFLOW;
    }
    if (total_u64 == 0u || total_u64 > (uint64_t)H4M_MAX_TOTAL_EXPERTS) {
        return H4M_ERR_INVALID_MODEL;
    }
    if (model->top_k == 0u || model->top_k > model->experts_per_layer) {
        return H4M_ERR_INVALID_MODEL;
    }
    if (model->hidden_dim == 0u || model->router_bytes == 0u) {
        return H4M_ERR_INVALID_MODEL;
    }

    /* Fail-closed Route Flip guard: router MUST be FP32 or FP16. */
    if (!h4m_is_router_dtype_allowed(model->router_dtype)) {
        return H4M_ERR_ROUTER_DTYPE_REJECTED;
    }
    if (!h4m_is_valid_dtype(model->expert_dtype)) {
        return H4M_ERR_INVALID_DTYPE;
    }
    st = h4m_activation_row_bytes(model->hidden_dim, model->activation_dtype, &act_row);
    if (st != H4M_OK) {
        return st;
    }

    /* Explicit dtype tag checks on Tier 0 router. */
    if (budget->tier0_supported_dtypes_mask != 0u &&
        (budget->tier0_supported_dtypes_mask & H4M_DTYPE_BIT(model->router_dtype)) == 0u) {
        return H4M_ERR_DTYPE_MISMATCH;
    }

    /* Checked reserve subtractions. */
    if (budget->tier0_reserve_bytes > budget->tier0_total_bytes ||
        budget->tier1_reserve_bytes > budget->tier1_total_bytes ||
        budget->tier2_reserve_bytes > budget->tier2_total_bytes) {
        return H4M_ERR_BUDGET_UNDERFLOW;
    }

    out->total_experts = (uint32_t)total_u64;
    out->tier0_usable_bytes = budget->tier0_total_bytes - budget->tier0_reserve_bytes;
    out->tier1_usable_bytes = budget->tier1_total_bytes - budget->tier1_reserve_bytes;
    out->tier2_usable_bytes = budget->tier2_total_bytes - budget->tier2_reserve_bytes;

    if (!h4m_add_u64(model->dense_spine_bytes, model->router_bytes, &t0_fixed) ||
        !h4m_add_u64(t0_fixed, model->hot_kv_bytes, &t0_fixed)) {
        return H4M_ERR_OVERFLOW;
    }
    if (t0_fixed > out->tier0_usable_bytes) {
        return H4M_ERR_BUDGET_UNDERFLOW;
    }
    if (model->tier1_kv_bytes > out->tier1_usable_bytes) {
        return H4M_ERR_BUDGET_UNDERFLOW;
    }

    out->tier0_fixed_bytes = t0_fixed;
    out->tier0_expert_budget = out->tier0_usable_bytes - t0_fixed;
    out->tier1_expert_budget = out->tier1_usable_bytes - model->tier1_kv_bytes;

    if (check_capacity_dtype_masks) {
        uint32_t expert_bit = H4M_DTYPE_BIT(model->expert_dtype);
        if (out->tier0_expert_budget > 0u &&
            budget->tier0_supported_dtypes_mask != 0u &&
            (budget->tier0_supported_dtypes_mask & expert_bit) == 0u) {
            return H4M_ERR_DTYPE_MISMATCH;
        }
        if (out->tier1_expert_budget > 0u &&
            budget->tier1_supported_dtypes_mask != 0u &&
            (budget->tier1_supported_dtypes_mask & expert_bit) == 0u) {
            return H4M_ERR_DTYPE_MISMATCH;
        }
        if (out->tier2_usable_bytes > 0u &&
            budget->tier2_supported_dtypes_mask != 0u &&
            (budget->tier2_supported_dtypes_mask & expert_bit) == 0u) {
            return H4M_ERR_DTYPE_MISMATCH;
        }
    }

    return H4M_OK;
}

/* =========================================================================
 * Deterministic Iterative Bottom-Up Mergesort (Descending freq, then ID asc)
 * ========================================================================= */
static int h4m_expert_precedes(
    const h4m_expert_entry_t *a,
    const h4m_expert_entry_t *b)
{
    if (a->freq > b->freq) {
        return 1;
    }
    if (a->freq < b->freq) {
        return 0;
    }
    if (a->layer_id < b->layer_id) {
        return 1;
    }
    if (a->layer_id > b->layer_id) {
        return 0;
    }
    return (a->expert_id <= b->expert_id) ? 1 : 0;
}

static void h4m_sort_experts_desc_freq(
    const h4m_expert_entry_t *experts,
    uint32_t n,
    uint32_t *order,
    uint32_t *tmp)
{
    uint32_t width;
    uint32_t *src = order;
    uint32_t *dst = tmp;

    for (width = 1u; width < n; width = (width > n / 2u) ? n : (width * 2u)) {
        uint32_t left = 0u;
        while (left < n) {
            uint32_t mid = (n - left > width) ? (left + width) : n;
            uint32_t right = (n - mid > width) ? (mid + width) : n;
            uint32_t i = left;
            uint32_t j = mid;
            uint32_t k = left;

            while (i < mid && j < right) {
                if (h4m_expert_precedes(&experts[src[i]], &experts[src[j]])) {
                    dst[k++] = src[i++];
                } else {
                    dst[k++] = src[j++];
                }
            }
            while (i < mid) {
                dst[k++] = src[i++];
            }
            while (j < right) {
                dst[k++] = src[j++];
            }
            left = right;
        }
        {
            uint32_t *swap = src;
            src = dst;
            dst = swap;
        }
    }

    if (src != order) {
        memcpy(order, src, (size_t)n * sizeof(uint32_t));
    }
}

/* =========================================================================
 * Core 3-Tier Disjoint Residency Planner
 * ========================================================================= */
h4m_status_t h4m_plan_residency(
    const h4m_model_spec_t *model,
    const h4m_budget_spec_t *budget,
    const h4m_expert_entry_t *experts,
    uint32_t num_experts,
    void *scratch,
    size_t scratch_bytes,
    h4m_assignment_t *out_assignments,
    uint32_t out_assignments_cap,
    h4m_plan_summary_t *out_summary)
{
    h4m_derived_budgets_t db;
    h4m_plan_scratch_layout_t layout;
    h4m_status_t st;
    uint8_t *base;
    uint32_t *order;
    uint32_t *tmp;
    uint32_t *canon_to_input;
    uint32_t *canon_rank;
    uint8_t *seen;
    uint8_t *planned_tier;
    uint8_t *audit_seen;
    uint32_t n;
    uint32_t i;
    uint32_t seen_count = 0u;
    uint64_t total_weight_check = 0u;
    double total_freq = 0.0;
    uint8_t current_tier = (uint8_t)H4M_TIER_0_FAST_GPU;
    uint64_t tier_expert_used[3] = {0u, 0u, 0u};
    uint32_t tier_expert_cnt[3] = {0u, 0u, 0u};
    double tier_freq_sum[3] = {0.0, 0.0, 0.0};
    uint64_t audit_weight_used[3] = {0u, 0u, 0u};
    uint32_t audit_cnt[3] = {0u, 0u, 0u};
    uint32_t audit_total_seen = 0u;
    uint8_t prev_tier = 0u;
    h4m_plan_summary_t summary;
    size_t cap_bytes_check = 0u;

    /* 1. Validate arguments, model, budget, router policy, and capacities. */
    if (experts == NULL || scratch == NULL ||
        out_assignments == NULL || out_summary == NULL) {
        return H4M_ERR_NULL_ARG;
    }
    st = h4m_validate_model_and_budget(model, budget, 1, &db);
    if (st != H4M_OK) {
        return st;
    }
    n = db.total_experts;
    if (num_experts < n) {
        return H4M_ERR_MISSING_EXPERT;
    }
    if (num_experts > n) {
        return H4M_ERR_INVALID_MODEL;
    }
    if (out_assignments_cap < n) {
        return H4M_ERR_BUFFER_TOO_SMALL;
    }
    if (!h4m_mul_size((size_t)out_assignments_cap, sizeof(h4m_assignment_t), &cap_bytes_check)) {
        return H4M_ERR_OVERFLOW;
    }
    (void)cap_bytes_check;

    st = h4m_compute_plan_layout(n, &layout);
    if (st != H4M_OK) {
        return st;
    }
    if (!h4m_is_scratch_aligned(scratch)) {
        return H4M_ERR_MISALIGNED_SCRATCH;
    }
    if (scratch_bytes < layout.total_bytes) {
        return H4M_ERR_BUFFER_TOO_SMALL;
    }

    base = (uint8_t *)scratch;
    order = (uint32_t *)(void *)(base + layout.off_order);
    tmp = (uint32_t *)(void *)(base + layout.off_tmp);
    canon_to_input = (uint32_t *)(void *)(base + layout.off_canon_to_input);
    canon_rank = (uint32_t *)(void *)(base + layout.off_canon_rank);
    seen = base + layout.off_seen;
    planned_tier = base + layout.off_planned_tier;
    audit_seen = base + layout.off_audit_seen;

    memset(seen, 0, (size_t)n);
    memset(audit_seen, 0, (size_t)n);

    /* 2. Validate every expert entry (bounds, uniqueness, size, freq, overflow). */
    for (i = 0u; i < n; ++i) {
        const h4m_expert_entry_t *e = &experts[i];
        uint64_t flat_u64 = 0u;
        uint32_t flat_id;

        if (e->layer_id >= model->num_layers ||
            e->expert_id >= model->experts_per_layer) {
            return H4M_ERR_EXPERT_OUT_OF_RANGE;
        }
        if (e->weight_bytes == 0u) {
            return H4M_ERR_INVALID_EXPERT_SIZE;
        }
        if (!h4m_is_finite(e->freq)) {
            return H4M_ERR_NON_FINITE;
        }
        if (e->freq < 0.0) {
            return H4M_ERR_INVALID_FREQ;
        }
        if (!h4m_add_u64(total_weight_check, e->weight_bytes, &total_weight_check)) {
            return H4M_ERR_OVERFLOW;
        }
        total_freq += e->freq;
        if (!h4m_is_finite(total_freq)) {
            return H4M_ERR_NON_FINITE;
        }

        flat_u64 = (uint64_t)e->layer_id * (uint64_t)model->experts_per_layer +
                   (uint64_t)e->expert_id;
        flat_id = (uint32_t)flat_u64;
        if (seen[flat_id] != 0u) {
            return H4M_ERR_DUPLICATE_EXPERT;
        }
        seen[flat_id] = 1u;
        ++seen_count;
        canon_to_input[flat_id] = i;
        order[i] = i;
    }

    if (seen_count != n) {
        return H4M_ERR_MISSING_EXPERT;
    }

    /* 3. Sort deterministically: descending freq, tie-break (layer_id, expert_id) asc. */
    h4m_sort_experts_desc_freq(experts, n, order, tmp);

    /* 4. Monotonic frequency-prefix greedy packing: Tier 0 -> Tier 1 -> Tier 2. */
    for (i = 0u; i < n; ++i) {
        uint32_t in_idx = order[i];
        const h4m_expert_entry_t *e = &experts[in_idx];
        uint32_t flat_id = e->layer_id * model->experts_per_layer + e->expert_id;
        uint64_t next_used = 0u;
        int placed = 0;

        if (current_tier == (uint8_t)H4M_TIER_0_FAST_GPU) {
            if (h4m_add_u64(tier_expert_used[0], e->weight_bytes, &next_used) &&
                next_used <= db.tier0_expert_budget) {
                tier_expert_used[0] = next_used;
                placed = 1;
            } else {
                current_tier = (uint8_t)H4M_TIER_1_BULK_GPU;
            }
        }
        if (!placed && current_tier == (uint8_t)H4M_TIER_1_BULK_GPU) {
            if (h4m_add_u64(tier_expert_used[1], e->weight_bytes, &next_used) &&
                next_used <= db.tier1_expert_budget) {
                tier_expert_used[1] = next_used;
                placed = 1;
            } else {
                current_tier = (uint8_t)H4M_TIER_2_HOST_NVME;
            }
        }
        if (!placed && current_tier == (uint8_t)H4M_TIER_2_HOST_NVME) {
            if (h4m_add_u64(tier_expert_used[2], e->weight_bytes, &next_used) &&
                next_used <= db.tier2_usable_bytes) {
                tier_expert_used[2] = next_used;
                placed = 1;
            }
        }
        if (!placed) {
            return H4M_ERR_EXCEEDS_ALL_TIERS;
        }

        planned_tier[flat_id] = current_tier;
        canon_rank[flat_id] = i;
        ++tier_expert_cnt[current_tier];
        tier_freq_sum[current_tier] += e->freq;
        if (!h4m_is_finite(tier_freq_sum[current_tier])) {
            return H4M_ERR_NON_FINITE;
        }
    }

    /* 5. Internal fail-closed conservation, disjointness, monotonicity & budget audit. */
    for (i = 0u; i < n; ++i) {
        const h4m_expert_entry_t *e = &experts[order[i]];
        uint32_t flat_id = e->layer_id * model->experts_per_layer + e->expert_id;
        uint8_t t = planned_tier[flat_id];
        uint64_t next_w = 0u;

        if (t > (uint8_t)H4M_TIER_2_HOST_NVME) {
            return H4M_ERR_CONSERVATION_VIOLATED;
        }
        if (t < prev_tier) {
            return H4M_ERR_CONSERVATION_VIOLATED;
        }
        prev_tier = t;
        if (audit_seen[flat_id] != 0u) {
            return H4M_ERR_CONSERVATION_VIOLATED;
        }
        audit_seen[flat_id] = 1u;
        ++audit_total_seen;
        if (!h4m_add_u64(audit_weight_used[t], e->weight_bytes, &next_w)) {
            return H4M_ERR_OVERFLOW;
        }
        audit_weight_used[t] = next_w;
        ++audit_cnt[t];
    }

    if (audit_total_seen != n) {
        return H4M_ERR_CONSERVATION_VIOLATED;
    }
    if ((uint64_t)audit_cnt[0] + (uint64_t)audit_cnt[1] + (uint64_t)audit_cnt[2] != (uint64_t)n) {
        return H4M_ERR_CONSERVATION_VIOLATED;
    }
    if (audit_weight_used[0] > db.tier0_expert_budget ||
        audit_weight_used[1] > db.tier1_expert_budget ||
        audit_weight_used[2] > db.tier2_usable_bytes) {
        return H4M_ERR_CONSERVATION_VIOLATED;
    }
    if (audit_cnt[0] != tier_expert_cnt[0] ||
        audit_cnt[1] != tier_expert_cnt[1] ||
        audit_cnt[2] != tier_expert_cnt[2] ||
        audit_weight_used[0] != tier_expert_used[0] ||
        audit_weight_used[1] != tier_expert_used[1] ||
        audit_weight_used[2] != tier_expert_used[2]) {
        return H4M_ERR_CONSERVATION_VIOLATED;
    }

    /* 6. Build summary strictly on stack before writing destination buffers. */
    memset(&summary, 0, sizeof(summary));
    summary.total_experts = n;
    summary.tier0_experts = tier_expert_cnt[0];
    summary.tier1_experts = tier_expert_cnt[1];
    summary.tier2_experts = tier_expert_cnt[2];
    summary.tier0_fixed_bytes = db.tier0_fixed_bytes;
    summary.tier0_router_bytes = model->router_bytes;
    summary.tier0_expert_bytes = tier_expert_used[0];
    summary.tier0_used_bytes = db.tier0_fixed_bytes + tier_expert_used[0];
    summary.tier0_usable_bytes = db.tier0_usable_bytes;
    summary.tier0_free_bytes = db.tier0_usable_bytes - summary.tier0_used_bytes;
    summary.tier1_kv_bytes = model->tier1_kv_bytes;
    summary.tier1_expert_bytes = tier_expert_used[1];
    summary.tier1_used_bytes = model->tier1_kv_bytes + tier_expert_used[1];
    summary.tier1_usable_bytes = db.tier1_usable_bytes;
    summary.tier1_free_bytes = db.tier1_usable_bytes - summary.tier1_used_bytes;
    summary.tier2_expert_bytes = tier_expert_used[2];
    summary.tier2_usable_bytes = db.tier2_usable_bytes;
    summary.tier2_free_bytes = db.tier2_usable_bytes - tier_expert_used[2];
    if (total_freq > 0.0) {
        summary.tier0_freq_share = h4m_norm_zero(tier_freq_sum[0] / total_freq);
        summary.tier1_freq_share = h4m_norm_zero(tier_freq_sum[1] / total_freq);
        summary.tier2_freq_share = h4m_norm_zero(tier_freq_sum[2] / total_freq);
    }
    summary.router_tier = (uint8_t)H4M_TIER_0_FAST_GPU;
    summary.router_dtype = (uint8_t)model->router_dtype;
    summary.conservation_verified = 1u;
    summary.disjoint_verified = 1u;

    /* 7. Commit canonical (layer_id, expert_id) ascending outputs. */
    for (i = 0u; i < n; ++i) {
        const h4m_expert_entry_t *e = &experts[canon_to_input[i]];
        h4m_assignment_t dst;
        memset(&dst, 0, sizeof(dst));
        dst.layer_id = e->layer_id;
        dst.expert_id = e->expert_id;
        dst.rank = canon_rank[i];
        dst.tier = planned_tier[i];
        dst.weight_bytes = e->weight_bytes;
        dst.freq = h4m_norm_zero(e->freq);
        out_assignments[i] = dst;
    }
    *out_summary = summary;
    return H4M_OK;
}

/* =========================================================================
 * Standalone Conservation & Budget Verifier
 * ========================================================================= */
h4m_status_t h4m_verify_residency(
    const h4m_model_spec_t *model,
    const h4m_budget_spec_t *budget,
    const h4m_assignment_t *assignments,
    uint32_t num_assignments,
    void *scratch,
    size_t scratch_bytes)
{
    h4m_derived_budgets_t db;
    h4m_status_t st;
    uint8_t *seen;
    uint32_t n;
    uint32_t i;
    uint32_t cnt[3] = {0u, 0u, 0u};
    uint64_t used[3] = {0u, 0u, 0u};
    uint32_t expert_bit;

    if (assignments == NULL || scratch == NULL) {
        return H4M_ERR_NULL_ARG;
    }
    st = h4m_validate_model_and_budget(model, budget, 0, &db);
    if (st != H4M_OK) {
        return st;
    }
    n = db.total_experts;
    if (num_assignments != n) {
        return H4M_ERR_CONSERVATION_VIOLATED;
    }
    if (scratch_bytes < (size_t)n) {
        return H4M_ERR_BUFFER_TOO_SMALL;
    }

    seen = (uint8_t *)scratch;
    memset(seen, 0, (size_t)n);
    expert_bit = H4M_DTYPE_BIT(model->expert_dtype);

    for (i = 0u; i < n; ++i) {
        const h4m_assignment_t *a = &assignments[i];
        uint32_t flat_id;
        uint64_t next_used = 0u;

        if (a->layer_id >= model->num_layers ||
            a->expert_id >= model->experts_per_layer) {
            return H4M_ERR_EXPERT_OUT_OF_RANGE;
        }
        if (a->tier > (uint8_t)H4M_TIER_2_HOST_NVME) {
            return H4M_ERR_CONSERVATION_VIOLATED;
        }
        if (a->weight_bytes == 0u) {
            return H4M_ERR_INVALID_EXPERT_SIZE;
        }
        if (!h4m_is_finite(a->freq)) {
            return H4M_ERR_NON_FINITE;
        }
        if (a->freq < 0.0) {
            return H4M_ERR_INVALID_FREQ;
        }

        flat_id = a->layer_id * model->experts_per_layer + a->expert_id;
        if (seen[flat_id] != 0u) {
            return H4M_ERR_DUPLICATE_EXPERT;
        }
        seen[flat_id] = 1u;

        if (!h4m_add_u64(used[a->tier], a->weight_bytes, &next_used)) {
            return H4M_ERR_OVERFLOW;
        }
        used[a->tier] = next_used;
        ++cnt[a->tier];
    }

    for (i = 0u; i < n; ++i) {
        if (seen[i] == 0u) {
            return H4M_ERR_MISSING_EXPERT;
        }
    }
    if ((uint64_t)cnt[0] + (uint64_t)cnt[1] + (uint64_t)cnt[2] != (uint64_t)n) {
        return H4M_ERR_CONSERVATION_VIOLATED;
    }
    if (used[0] > db.tier0_expert_budget ||
        used[1] > db.tier1_expert_budget ||
        used[2] > db.tier2_usable_bytes) {
        return H4M_ERR_CONSERVATION_VIOLATED;
    }
    if ((cnt[0] > 0u && budget->tier0_supported_dtypes_mask != 0u &&
         (budget->tier0_supported_dtypes_mask & expert_bit) == 0u) ||
        (cnt[1] > 0u && budget->tier1_supported_dtypes_mask != 0u &&
         (budget->tier1_supported_dtypes_mask & expert_bit) == 0u) ||
        (cnt[2] > 0u && budget->tier2_supported_dtypes_mask != 0u &&
         (budget->tier2_supported_dtypes_mask & expert_bit) == 0u)) {
        return H4M_ERR_DTYPE_MISMATCH;
    }

    return H4M_OK;
}

/* =========================================================================
 * 4-Point Centered Ordinary Least-Squares Latency Fitter
 * ========================================================================= */
h4m_status_t h4m_ols_fit_4pt(
    const h4m_ols_sample_t samples[H4M_OLS_NUM_POINTS],
    h4m_ols_fit_t *out_fit)
{
    uint32_t i;
    double x_bar = 0.0;
    double y_bar = 0.0;
    double x_max_abs = 0.0;
    double s_xx = 0.0;
    double s_xy = 0.0;
    double s_yy = 0.0;
    double slope = 0.0;
    double intercept = 0.0;
    double ss_res = 0.0;
    double abs_err_sum = 0.0;
    double max_abs_err = 0.0;
    double r2 = 0.0;
    double wape_pct = 0.0;
    double eff_bw = 0.0;
    h4m_ols_fit_t local_fit;

    if (samples == NULL || out_fit == NULL) {
        return H4M_ERR_NULL_ARG;
    }

    /* Pass 1: validate finiteness, non-negativity, and compute overflow-safe means. */
    for (i = 0u; i < H4M_OLS_NUM_POINTS; ++i) {
        double xi = samples[i].bytes;
        double yi = samples[i].time_us;
        double ax;

        if (!h4m_is_finite(xi) || !h4m_is_finite(yi)) {
            return H4M_ERR_NON_FINITE;
        }
        if (xi < 0.0 || yi < 0.0) {
            return H4M_ERR_INVALID_SAMPLE;
        }
        ax = h4m_fabs(xi);
        if (ax > x_max_abs) {
            x_max_abs = ax;
        }
        x_bar += 0.25 * xi;
        y_bar += 0.25 * yi;
    }
    if (!h4m_is_finite(x_bar) || !h4m_is_finite(y_bar)) {
        return H4M_ERR_NON_FINITE;
    }
    if (y_bar <= 0.0) {
        return H4M_ERR_DEGENERATE_FIT;
    }

    /* Pass 2: centered sums of squares and cross-product. */
    for (i = 0u; i < H4M_OLS_NUM_POINTS; ++i) {
        double dx = samples[i].bytes - x_bar;
        double dy = samples[i].time_us - y_bar;
        s_xx += dx * dx;
        s_xy += dx * dy;
        s_yy += dy * dy;
    }
    if (!h4m_is_finite(s_xx) || !h4m_is_finite(s_xy) || !h4m_is_finite(s_yy)) {
        return H4M_ERR_NON_FINITE;
    }

    /* Reject identical or severely ill-conditioned X coordinates. */
    if (s_xx <= 0.0 || (x_max_abs > 0.0 && s_xx <= H4M_OLS_COND_EPS * x_max_abs * x_max_abs)) {
        return H4M_ERR_SINGULAR_X;
    }

    slope = s_xy / s_xx;
    if (!h4m_is_finite(slope)) {
        return H4M_ERR_NON_FINITE;
    }
    if (slope < 0.0) {
        return H4M_ERR_NEGATIVE_SLOPE;
    }
    slope = h4m_norm_zero(slope);

    intercept = y_bar - slope * x_bar;
    if (!h4m_is_finite(intercept)) {
        return H4M_ERR_NON_FINITE;
    }
    intercept = h4m_norm_zero(intercept);

    /* Pass 3: goodness-of-fit diagnostics (R^2, WAPE %, max |err|). */
    for (i = 0u; i < H4M_OLS_NUM_POINTS; ++i) {
        double yhat = intercept + slope * samples[i].bytes;
        double err;
        double aerr;

        if (!h4m_is_finite(yhat)) {
            return H4M_ERR_NON_FINITE;
        }
        err = samples[i].time_us - yhat;
        aerr = h4m_fabs(err);
        ss_res += err * err;
        abs_err_sum += aerr;
        if (aerr > max_abs_err) {
            max_abs_err = aerr;
        }
    }
    if (!h4m_is_finite(ss_res) || !h4m_is_finite(abs_err_sum) || !h4m_is_finite(max_abs_err)) {
        return H4M_ERR_NON_FINITE;
    }

    /* 100 * sum(|e_i|) / (4 * y_bar) == 25 * sum(|e_i|) / y_bar. */
    wape_pct = (25.0 * abs_err_sum) / y_bar;
    if (!h4m_is_finite(wape_pct)) {
        return H4M_ERR_NON_FINITE;
    }
    wape_pct = h4m_norm_zero(wape_pct);

    if (s_yy == 0.0) {
        r2 = (ss_res == 0.0) ? 1.0 : 0.0;
    } else {
        r2 = 1.0 - (ss_res / s_yy);
        if (!h4m_is_finite(r2)) {
            return H4M_ERR_NON_FINITE;
        }
        if (r2 > 1.0 && r2 <= 1.0 + H4M_R2_ROUND_TOL) {
            r2 = 1.0;
        } else if (r2 < 0.0 && r2 >= -H4M_R2_ROUND_TOL) {
            r2 = 0.0;
        }
    }
    r2 = h4m_norm_zero(r2);

    if (slope > 0.0) {
        /* slope is us/byte => bytes/s = 1e6/slope => SI GB/s = 1/(slope * 1000). */
        eff_bw = 1.0 / (slope * 1000.0);
        if (!h4m_is_finite(eff_bw)) {
            return H4M_ERR_NON_FINITE;
        }
    }

    memset(&local_fit, 0, sizeof(local_fit));
    local_fit.intercept_us = intercept;
    local_fit.slope_us_per_byte = slope;
    local_fit.eff_bandwidth_gbps = eff_bw;
    local_fit.r_squared = r2;
    local_fit.wape_pct = wape_pct;
    local_fit.max_abs_err_us = h4m_norm_zero(max_abs_err);
    local_fit.valid = 1u;

    *out_fit = local_fit;
    return H4M_OK;
}

static h4m_status_t h4m_validate_fit(const h4m_ols_fit_t *fit) {
    if (fit == NULL) {
        return H4M_ERR_NULL_ARG;
    }
    if (fit->valid != 1u) {
        return H4M_ERR_INVALID_FIT;
    }
    if (!h4m_is_finite(fit->intercept_us) || !h4m_is_finite(fit->slope_us_per_byte)) {
        return H4M_ERR_NON_FINITE;
    }
    if (fit->slope_us_per_byte < 0.0) {
        return H4M_ERR_NEGATIVE_SLOPE;
    }
    return H4M_OK;
}

h4m_status_t h4m_ols_predict_us(
    const h4m_ols_fit_t *fit,
    double bytes,
    double *out_time_us)
{
    double pred = 0.0;
    h4m_status_t st;

    if (out_time_us == NULL) {
        return H4M_ERR_NULL_ARG;
    }
    st = h4m_validate_fit(fit);
    if (st != H4M_OK) {
        return st;
    }
    if (!h4m_is_finite(bytes)) {
        return H4M_ERR_NON_FINITE;
    }
    if (bytes < 0.0) {
        return H4M_ERR_INVALID_SAMPLE;
    }

    pred = fit->intercept_us + fit->slope_us_per_byte * bytes;
    if (!h4m_is_finite(pred)) {
        return H4M_ERR_NON_FINITE;
    }
    if (pred < 0.0) {
        return H4M_ERR_NEGATIVE_PREDICTION;
    }

    *out_time_us = h4m_norm_zero(pred);
    return H4M_OK;
}

/* =========================================================================
 * Activation-Shipping vs Weight-Streaming & M >= 300..400 Prefill Switchover
 * ========================================================================= */
h4m_status_t h4m_plan_dispatch(
    const h4m_dispatch_input_t *in,
    h4m_dispatch_plan_t *out_plan)
{
    h4m_dispatch_plan_t plan;
    h4m_status_t st;
    uint64_t max_routed = 0u;
    uint64_t act_row = 0u;
    uint64_t act_one_way = 0u;
    uint64_t act_rt = 0u;
    uint64_t weight_total = 0u;
    uint64_t two_row = 0u;
    uint8_t prefill_zone = 0u;
    double act_link_us = 0.0;
    double t1_comp_us = 0.0;
    double t1_tok_us = 0.0;
    double w_link_us = 0.0;
    double t0_extra_us = 0.0;
    double t0_tok_us = 0.0;
    double act_branch = 0.0;
    double act_layer = 0.0;
    double w_link_total = 0.0;
    double w_branch = 0.0;
    double w_layer = 0.0;

    if (in == NULL || out_plan == NULL) {
        return H4M_ERR_NULL_ARG;
    }
    if (in->batch_m == 0u || in->hidden_dim == 0u || in->num_layer_experts == 0u) {
        return H4M_ERR_INVALID_DISPATCH;
    }
    if (in->top_k == 0u || in->top_k > in->num_layer_experts) {
        return H4M_ERR_INVALID_DISPATCH;
    }
    if (in->active_tier1_experts > in->num_layer_experts) {
        return H4M_ERR_INVALID_DISPATCH;
    }
    if (!h4m_mul_u64((uint64_t)in->batch_m, (uint64_t)in->top_k, &max_routed)) {
        return H4M_ERR_OVERFLOW;
    }
    if (in->active_tier1_experts == 0u) {
        if (in->tier1_routed_tokens != 0u) {
            return H4M_ERR_INVALID_DISPATCH;
        }
    } else {
        if (in->tier1_routed_tokens < in->active_tier1_experts ||
            (uint64_t)in->tier1_routed_tokens > max_routed) {
            return H4M_ERR_INVALID_DISPATCH;
        }
    }
    if (in->prefill_switch_m < H4M_PREFILL_SWITCH_MIN_M ||
        in->prefill_switch_m > H4M_PREFILL_SWITCH_MAX_M) {
        return H4M_ERR_INVALID_THRESHOLD;
    }
    if (in->expert_weight_bytes == 0u) {
        return H4M_ERR_INVALID_EXPERT_SIZE;
    }
    if (in->use_token_compute_fits > 1u) {
        return H4M_ERR_INVALID_DISPATCH;
    }
    if (!h4m_is_finite(in->tier0_local_busy_us) ||
        !h4m_is_finite(in->tier2_fetch_us) ||
        !h4m_is_finite(in->tier2_cpu_us)) {
        return H4M_ERR_NON_FINITE;
    }
    if (in->tier0_local_busy_us < 0.0 ||
        in->tier2_fetch_us < 0.0 ||
        in->tier2_cpu_us < 0.0) {
        return H4M_ERR_INVALID_SAMPLE;
    }

    st = h4m_activation_row_bytes(in->hidden_dim, in->activation_dtype, &act_row);
    if (st != H4M_OK) {
        return st;
    }
    if (!h4m_mul_u64(act_row, UINT64_C(2), &two_row)) {
        return H4M_ERR_OVERFLOW;
    }
    if (!h4m_mul_u64((uint64_t)in->tier1_routed_tokens, act_row, &act_one_way)) {
        return H4M_ERR_OVERFLOW;
    }
    if (!h4m_mul_u64(act_one_way, UINT64_C(2), &act_rt)) {
        return H4M_ERR_OVERFLOW;
    }
    if (!h4m_mul_u64((uint64_t)in->active_tier1_experts, in->expert_weight_bytes, &weight_total)) {
        return H4M_ERR_OVERFLOW;
    }

    st = h4m_validate_fit(&in->link_act_fit);
    if (st != H4M_OK) return st;
    st = h4m_validate_fit(&in->link_weight_fit);
    if (st != H4M_OK) return st;
    st = h4m_validate_fit(&in->tier0_exec_fit);
    if (st != H4M_OK) return st;
    st = h4m_validate_fit(&in->tier1_exec_fit);
    if (st != H4M_OK) return st;
    if (in->use_token_compute_fits == 1u) {
        st = h4m_validate_fit(&in->tier0_tok_exec_fit);
        if (st != H4M_OK) return st;
        st = h4m_validate_fit(&in->tier1_tok_exec_fit);
        if (st != H4M_OK) return st;
    }

    prefill_zone = (in->batch_m >= in->prefill_switch_m) ? 1u : 0u;

    memset(&plan, 0, sizeof(plan));
    plan.prefill_zone_entered = prefill_zone;
    plan.act_row_bytes = act_row;
    plan.act_bytes_one_way = act_one_way;
    plan.act_bytes_roundtrip = act_rt;
    plan.weight_bytes_total = weight_total;
    plan.act_crossover_tokens = (in->expert_weight_bytes - 1u) / two_row;
    plan.act_bytes_smaller = (act_rt < weight_total) ? 1u : 0u;

    if (in->active_tier1_experts == 0u) {
        double local_t = h4m_max2(in->tier0_local_busy_us, in->tier2_cpu_us);
        plan.mode = H4M_DISPATCH_LOCAL_ONLY;
        plan.act_layer_us = h4m_norm_zero(local_t);
        plan.weight_layer_us = h4m_norm_zero(local_t);
        plan.selected_layer_us = h4m_norm_zero(local_t);
        plan.savings_vs_alt_us = 0.0;
        plan.overlap_hidden_us = 0.0;
        plan.valid = 1u;
        *out_plan = plan;
        return H4M_OK;
    }

    st = h4m_ols_predict_us(&in->link_act_fit, (double)act_rt, &act_link_us);
    if (st != H4M_OK) return st;
    st = h4m_ols_predict_us(&in->tier1_exec_fit, (double)weight_total, &t1_comp_us);
    if (st != H4M_OK) return st;
    st = h4m_ols_predict_us(&in->link_weight_fit, (double)weight_total, &w_link_us);
    if (st != H4M_OK) return st;
    st = h4m_ols_predict_us(&in->tier0_exec_fit, (double)weight_total, &t0_extra_us);
    if (st != H4M_OK) return st;
    if (in->use_token_compute_fits == 1u) {
        st = h4m_ols_predict_us(&in->tier1_tok_exec_fit, (double)act_one_way, &t1_tok_us);
        if (st != H4M_OK) return st;
        st = h4m_ols_predict_us(&in->tier0_tok_exec_fit, (double)act_one_way, &t0_tok_us);
        if (st != H4M_OK) return st;
    }
    t1_comp_us += t1_tok_us;
    t0_extra_us += t0_tok_us;
    if (!h4m_is_finite(t1_comp_us) || !h4m_is_finite(t0_extra_us)) {
        return H4M_ERR_NON_FINITE;
    }

    /* AdaOffload heterogeneous 3-branch overlapped layer cost equation:
     *   T_act_layer = max(T_0_local, t_act + T_1 + T_fetch, T_cpu) */
    act_branch = act_link_us + t1_comp_us + in->tier2_fetch_us;
    act_layer = h4m_max2(in->tier0_local_busy_us, h4m_max2(act_branch, in->tier2_cpu_us));

    /* Weight-streaming/batched Tier-0 alternative (DMA overlaps local compute):
     *   T_weight_layer = max(max(T_0_local, t_w_link + T_fetch) + T_0_extra, T_cpu) */
    w_link_total = w_link_us + in->tier2_fetch_us;
    w_branch = h4m_max2(in->tier0_local_busy_us, w_link_total) + t0_extra_us;
    w_layer = h4m_max2(w_branch, in->tier2_cpu_us);

    if (!h4m_is_finite(act_branch) || !h4m_is_finite(act_layer) ||
        !h4m_is_finite(w_link_total) || !h4m_is_finite(w_branch) ||
        !h4m_is_finite(w_layer)) {
        return H4M_ERR_NON_FINITE;
    }

    plan.act_link_us = h4m_norm_zero(act_link_us);
    plan.tier1_compute_us = h4m_norm_zero(t1_comp_us);
    plan.tier1_tok_compute_us = h4m_norm_zero(t1_tok_us);
    plan.act_branch_us = h4m_norm_zero(act_branch);
    plan.act_layer_us = h4m_norm_zero(act_layer);
    plan.weight_link_us = h4m_norm_zero(w_link_us);
    plan.tier0_extra_compute_us = h4m_norm_zero(t0_extra_us);
    plan.tier0_tok_compute_us = h4m_norm_zero(t0_tok_us);
    plan.weight_branch_us = h4m_norm_zero(w_branch);
    plan.weight_layer_us = h4m_norm_zero(w_layer);

    if (prefill_zone) {
        if (w_layer <= act_layer) {
            plan.mode = H4M_DISPATCH_PREFILL_WEIGHT_STREAM;
            plan.selected_layer_us = h4m_norm_zero(w_layer);
            plan.savings_vs_alt_us = h4m_norm_zero(act_layer - w_layer);
            plan.overlap_hidden_us = 0.0;
        } else {
            plan.mode = H4M_DISPATCH_ACTIVATION_SHIP;
            plan.selected_layer_us = h4m_norm_zero(act_layer);
            plan.savings_vs_alt_us = h4m_norm_zero(w_layer - act_layer);
            plan.overlap_hidden_us = h4m_norm_zero(h4m_min2(in->tier0_local_busy_us, act_branch));
        }
    } else {
        if (act_layer <= w_layer) {
            plan.mode = H4M_DISPATCH_ACTIVATION_SHIP;
            plan.selected_layer_us = h4m_norm_zero(act_layer);
            plan.savings_vs_alt_us = h4m_norm_zero(w_layer - act_layer);
            plan.overlap_hidden_us = h4m_norm_zero(h4m_min2(in->tier0_local_busy_us, act_branch));
        } else {
            plan.mode = H4M_DISPATCH_WEIGHT_STREAM;
            plan.selected_layer_us = h4m_norm_zero(w_layer);
            plan.savings_vs_alt_us = h4m_norm_zero(act_layer - w_layer);
            plan.overlap_hidden_us = 0.0;
        }
    }

    plan.valid = 1u;
    *out_plan = plan;
    return H4M_OK;
}
