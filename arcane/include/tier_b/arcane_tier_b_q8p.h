/* SPDX-License-Identifier: MIT-0 OR Apache-2.0 */
/* Arcane Tier B, Q8 planar operations: an addition to arcane_tier_b_v0.h (C99 and later, C++).
 *
 * @status: experimental (docs/ikc-phase3-tierb-q8p-spec.md)
 *
 *   q8_planar_gemm            Y[m][n] = X[m][k] * W[n][k]^T, optionally + bias[n] and + the old Y
 *   rms_norm_q8_planar_qkv    RMSNorm of X, then the Q, K and V projections of the result, in one launch
 *
 * Everything arcane_tier_b_v0.h says about ownership, results, ordering, waiting, host threads and what append can and
 * cannot check holds here too, and so do its status codes. This library needs neither libsycl nor the Level Zero loader
 * at link time.
 *
 * Handles. Modules and plans have their own opaque types here, unrelated to those of v0, so passing an object of one
 * library to the other is a type error: ill-formed in C++, a constraint violation in C (older C compilers only warn; use
 * -Werror=incompatible-pointer-types). An object of v0 that arrives through a cast is still refused with
 * ARCANE_TB_ERR_INVALID_ARG. The status codes and arcane_tb_l0_ops_t are plain data, shared with v0. Nothing else is:
 * this library does not need libarcane_tier_b_v0.so, and a program may link both.
 *
 * Quality. Both operations are BOUNDED, never lossless: activations are clamped to +-65504 and rounded to FP16 before
 * the matrix unit. The library cannot see the engine's quality mode, so an engine in Lossless mode must not create these
 * plans. Within one operation, a row has the same bits for every m. rms_norm_q8_planar_qkv is not bit-equal to a
 * separate norm followed by q8_planar_gemm. Inputs must be finite, and so must the sum of squares of each row of x.
 *
 * Weights are in ikc:layout/q8_0-planar@1 (q8_0_planar_v0): int8 codes [rows][k] at offset 0, then FP16 scales
 * [rows][k/32] at offset rows*k, together rows * (k/32) * 34 bytes. `rows` is the number of STORED rows.
 */
#ifndef ARCANE_TIER_B_Q8P_H
#define ARCANE_TIER_B_Q8P_H

#include "arcane_tier_b_v0.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct arcane_tb_q8p_module arcane_tb_q8p_module_t;
typedef struct arcane_tb_q8p_plan arcane_tb_q8p_plan_t;

/* The text of arcane_tb_status_string, from this library. Never NULL; "unknown status" for any other number. */
ARCANE_TB_API const char* arcane_tb_q8p_status_string(arcane_tb_status_t status);

/* Bits of the kernel mask, continuing those of v0. One bit per operation: a .zebin may hold only some of the variants
 * of an operation, and a plan that needs a missing one gets ARCANE_TB_ERR_KERNEL_MISSING. */
#define ARCANE_TB_KERNEL_Q8_PLANAR_GEMM 0x8u
#define ARCANE_TB_KERNEL_RMS_NORM_Q8_PLANAR_QKV 0x10u

/* The two contracts of q8_planar_gemm. They differ in where the scales are and in the order of the FP32 reduction, so
 * one cannot stand in for the other. 0 is refused.
 *
 *                   SHORTLIST                                GENERALIZED
 *   writes          the first n of weight_rows stored rows   all n stored rows
 *   weight_rows     n <= weight_rows <= INT32_MAX            n
 *   geometry_rows   weight_rows                              n <= geometry_rows <= INT32_MAX
 *   scales at       w + weight_rows * k                      w + n * k
 *   k               multiple of 256, 256 .. 2^22             multiple of 64, 64 .. 2^22
 *   n               16 .. 2^24, multiple of 4 when m > 1     16 .. 2^24
 *
 * geometry_rows fixes the reduction order. Calls whose results are compared bit for bit, such as a decode step and the
 * verify pass over the same matrix, must use the same value. */
#define ARCANE_TB_Q8P_SHORTLIST 1u
#define ARCANE_TB_Q8P_GENERALIZED 2u

/* arcane_tb_q8_planar_gemm_desc_t.flags */
#define ARCANE_TB_Q8P_BIAS 0x1u     /* append takes a bias; without this flag its bias pointer must be NULL */
#define ARCANE_TB_Q8P_ADD_TO_Y 0x2u /* add to y instead of overwriting it */

/* Descriptors. struct_size must be at least the size known to the library, normally sizeof the struct; bytes past the
 * part it knows are ignored. A later field that changes the result comes with a flag, and unknown flags are refused. */
typedef struct arcane_tb_q8_planar_gemm_desc {
    size_t struct_size;
    uint32_t contract; /* ARCANE_TB_Q8P_SHORTLIST or ARCANE_TB_Q8P_GENERALIZED */
    uint32_t n, k, m;  /* 1 <= m <= 8; the caller cuts larger batches */
    uint32_t weight_rows;
    uint32_t geometry_rows;
    uint32_t flags;
} arcane_tb_q8_planar_gemm_desc_t;

/* Each projection writes every stored row of its matrix. n_q, n_k, n_v and k follow the SHORTLIST column above with
 * weight_rows = n, and all three matrices must select the same work-group size: always true when all of n_q, n_k, n_v
 * are below 65536 or none is. Otherwise ARCANE_TB_ERR_SHAPE, and the engine uses its own kernels. */
typedef struct arcane_tb_rms_norm_q8_planar_qkv_desc {
    size_t struct_size;
    uint32_t n_q, n_k, n_v;
    uint32_t k, m; /* 1 <= m <= 8 */
    float eps;     /* a normal number > 0; the kernel may flush subnormals */
    uint32_t flags; /* none defined: 0 */
} arcane_tb_rms_norm_q8_planar_qkv_desc_t;

/* ---- module ------------------------------------------------------------------------------------------------ */

/* As arcane_tb_zebin_check. The kernels are ESIMD and come in their own .zebin; a file that also holds a v0 kernel, or
 * any other unknown arcane_tb kernel, is refused with ARCANE_TB_ERR_ABI_MISMATCH. So is a kernel not built for 128
 * GRFs. */
ARCANE_TB_API arcane_tb_status_t arcane_tb_q8p_zebin_check(const uint8_t* zebin, size_t zebin_bytes,
                                                           uint32_t* out_kernels);

/* As arcane_tb_module_create. */
ARCANE_TB_API arcane_tb_status_t arcane_tb_q8p_module_create(const arcane_tb_l0_ops_t* ops_or_null,
                                                             ze_context_handle_t context, ze_device_handle_t device,
                                                             const uint8_t* zebin, size_t zebin_bytes,
                                                             arcane_tb_q8p_module_t** out_module);

ARCANE_TB_API arcane_tb_status_t arcane_tb_q8p_module_kernels(const arcane_tb_q8p_module_t* module,
                                                              uint32_t* out_kernels);

/* As arcane_tb_module_destroy: NULL is accepted, and a module with plans is refused and stays intact. */
ARCANE_TB_API arcane_tb_status_t arcane_tb_q8p_module_destroy(arcane_tb_q8p_module_t* module);

/* ---- plans ------------------------------------------------------------------------------------------------- */

/* On failure *out_plan is NULL. struct_size too small: ARCANE_TB_ERR_ABI_MISMATCH. Unknown contract or flag, bad eps:
 * ARCANE_TB_ERR_INVALID_ARG. Any size, including weight_rows and geometry_rows, that breaks the rules above:
 * ARCANE_TB_ERR_SHAPE. Variant not in the .zebin: ARCANE_TB_ERR_KERNEL_MISSING. */
ARCANE_TB_API arcane_tb_status_t arcane_tb_plan_create_q8_planar_gemm(arcane_tb_q8p_module_t* module,
                                                                      const arcane_tb_q8_planar_gemm_desc_t* desc,
                                                                      arcane_tb_q8p_plan_t** out_plan);
ARCANE_TB_API arcane_tb_status_t arcane_tb_plan_create_rms_norm_q8_planar_qkv(
    arcane_tb_q8p_module_t* module, const arcane_tb_rms_norm_q8_planar_qkv_desc_t* desc,
    arcane_tb_q8p_plan_t** out_plan);

/* Scratch the caller has to provide: 0 for both operations. */
ARCANE_TB_API arcane_tb_status_t arcane_tb_q8p_plan_workspace_bytes(const arcane_tb_q8p_plan_t* plan,
                                                                    size_t* out_bytes);

/* As arcane_tb_plan_destroy. */
ARCANE_TB_API arcane_tb_status_t arcane_tb_q8p_plan_destroy(arcane_tb_q8p_plan_t* plan);

/* ---- append ------------------------------------------------------------------------------------------------ */

/* Every buffer is 64-byte aligned. Events are as in v0. */

/* w: weight_rows * (k/32) * 34 bytes. x: m*k floats. y: m*n floats. bias: n floats, or NULL exactly when the plan has no
 * ARCANE_TB_Q8P_BIAS. y must not overlap w, x or bias. */
ARCANE_TB_API arcane_tb_status_t arcane_tb_append_q8_planar_gemm(arcane_tb_q8p_plan_t* plan,
                                                                 ze_command_list_handle_t list,
                                                                 const uint8_t* w, const float* x, float* y,
                                                                 const float* bias, ze_event_handle_t signal_event,
                                                                 uint32_t num_wait_events,
                                                                 ze_event_handle_t* wait_events);

/* x: m*k floats, not normalised. gamma: k floats. w_*: n_* * (k/32) * 34 bytes. y_*: m * n_* floats. No output may
 * overlap x, gamma, a weight or another output. */
ARCANE_TB_API arcane_tb_status_t arcane_tb_append_rms_norm_q8_planar_qkv(
    arcane_tb_q8p_plan_t* plan, ze_command_list_handle_t list, const float* x, const float* gamma, const uint8_t* w_q,
    const uint8_t* w_k, const uint8_t* w_v, float* y_q, float* y_k, float* y_v, ze_event_handle_t signal_event,
    uint32_t num_wait_events, ze_event_handle_t* wait_events);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ARCANE_TIER_B_Q8P_H */
