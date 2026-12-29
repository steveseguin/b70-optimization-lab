/* SPDX-License-Identifier: MIT-0 OR Apache-2.0 */
/* Arcane Tier B v0: C interface to the Tier B kernel family over Level Zero.
 *
 * @status: experimental (docs/intel-xe-kernel-blueprint.md, G4). C99 and later, C++. No SYCL object or header
 * crosses this interface, and the library links neither libsycl nor the Level Zero loader.
 *
 * Flow
 *   module  one .zebin on one context and device (setup, may allocate)
 *   plan    one operation with a fixed shape and fixed scalars (setup, may allocate)
 *   append  records one launch of a plan on the caller's command list (hot path, no allocation, no wait for the GPU)
 *
 * Ownership. The caller owns the context, device, command list, events and every USM buffer. A plan never keeps a
 * buffer pointer: each append sets the pointers, records the launch and clears them again. Buffers must stay
 * allocated until the launch has completed, as for any Level Zero launch.
 *
 * Results. An append that returns ARCANE_TB_OK recorded exactly one launch. An append that returns anything else
 * recorded none; every check runs before the kernel object or the command list is touched. (One case is reported
 * late: if the launch was recorded but the driver then refused to clear a pointer, that append returns OK and the
 * plan refuses all later appends with ARCANE_TB_ERR_L0_RUNTIME.)
 *
 * Ordering. A launch waits only for wait_events and signals only signal_event. There is no implicit barrier, so
 * launches that depend on each other need an event or a barrier from the caller, or an in-order list.
 *
 * No wait for the device. Append makes no call that waits for the GPU, on one condition the caller has to meet: the
 * command list is a regular one, or an immediate one created with ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS. On an immediate
 * list in ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS, Level Zero itself completes every launch before its append returns, so
 * arcane_tb_append_* blocks until the kernel has finished. ZE_COMMAND_QUEUE_MODE_DEFAULT leaves the choice to the
 * driver and gives no guarantee. The library does not check the mode.
 *
 * Host threads. All calls may run concurrently on different objects. Appends of one plan from several threads are
 * serialised by a mutex in the plan, held only while the arguments are set, the launch is recorded and the arguments
 * are cleared. A thread can therefore wait for another thread's append, and on a synchronous list also for the kernel
 * that append runs; use one plan per thread to avoid it. The mutex orders host calls and nothing else: it says nothing
 * about the order or the completion of the launches on the device (see Ordering). A command list needs the same
 * external locking as in Level Zero itself, so threads sharing a plan each need their own list. Destroying an object
 * while another call uses it is an error.
 *
 * What append checks
 *   - null handles and pointers, 64-byte alignment, forbidden overlap over the exact byte ranges
 *   - the command list's context, device and queue group (zeCommandListGetContextHandle, GetDeviceHandle and
 *     GetOrdinal, Level Zero 1.9 and later): it must be a compute list of the module's context and device
 *   - each event belongs to an event pool of the module's context. Events without a pool are refused.
 *   - each buffer via zeMemGetAllocProperties and zeMemGetAddressRange on the module's context: valid USM, large enough
 *     for the plan's shape, and, for device and shared memory, owned by the module's device. Host USM of the context is
 *     accepted. Non-USM pointers, wrong-device USM, out-of-range slices, and any pointer reported as
 *     ZE_MEMORY_TYPE_UNKNOWN (for example another context's buffer on a per-context-tracking driver) are refused with
 *     ARCANE_TB_ERR_AFFINITY / ARCANE_TB_ERR_SHAPE.
 * What it cannot check, because Level Zero has no query for it; this stays the caller's duty
 *   - Level Zero v1.x has no zeMemGetContextHandle query. Real Intel NEO (verified on driver 17014558 / NEO 26.44)
 *     tracks device USM per driver/device across contexts of the same driver, so same-device cross-context USM
 *     isolation is caller-enforced on NEO. tier_b_g4_runner probes and records foreign_context_usm /
 *     foreign_context_usm_refused in its JSON report.
 *   - Level Zero v1.x has no zeEventPoolGetDevices query from an event handle. Append checks the pool's context.
 *     The caller must ensure device membership with zeEventPoolCreate(..., 1, &device, ...). tier_b_g4_runner
 *     verifies membership against the device list it passed at creation.
 *   - the mode of an immediate list, see "No wait for the device"
 *   - the lengths of plain C arrays passed to this interface
 */
#ifndef ARCANE_TIER_B_V0_H
#define ARCANE_TIER_B_V0_H

#include <level_zero/ze_api.h>
#include <stddef.h>
#include <stdint.h>

#if defined(__GNUC__)
#define ARCANE_TB_API __attribute__((visibility("default")))
#else
#define ARCANE_TB_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define ARCANE_TB_BUFFER_ALIGN 64u

typedef struct arcane_tb_module arcane_tb_module_t;
typedef struct arcane_tb_plan arcane_tb_plan_t;

/* Every function returns this. The type is fixed at 32 bits instead of being the enum below, because the size of an
 * enum is the compiler's choice: with -fshort-enums it would be one byte. The numbers are part of the ABI. */
typedef int32_t arcane_tb_status_t;
enum {
    ARCANE_TB_OK = 0,
    ARCANE_TB_ERR_INVALID_ARG = 1,    /* null or contradictory argument, bad scalar, bad event list */
    ARCANE_TB_ERR_ALIGNMENT = 2,      /* a buffer is not 64-byte aligned */
    ARCANE_TB_ERR_OVERLAP = 3,        /* an output overlaps another operand */
    ARCANE_TB_ERR_AFFINITY = 4,       /* a list, event or buffer belongs to another context, device or queue kind */
    ARCANE_TB_ERR_SHAPE = 5,          /* unsupported shape, or a buffer smaller than the plan's shape */
    ARCANE_TB_ERR_KERNEL_MISSING = 6, /* the .zebin does not hold the kernel */
    ARCANE_TB_ERR_ABI_MISMATCH = 7,   /* malformed .zebin, or a kernel that breaks the argument contract */
    ARCANE_TB_ERR_L0_RUNTIME = 8,     /* a Level Zero call failed, or the loader is not usable */
    ARCANE_TB_ERR_OUT_OF_MEMORY = 9
};

#if defined(__cplusplus)
static_assert(sizeof(arcane_tb_status_t) == 4, "arcane_tb_status_t must be 32 bits");
#elif defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(arcane_tb_status_t) == 4, "arcane_tb_status_t must be 32 bits");
#else
typedef char arcane_tb_status_must_be_32_bits[sizeof(arcane_tb_status_t) == 4 ? 1 : -1];
#endif

/* Never NULL; "unknown status" for any other number. */
ARCANE_TB_API const char* arcane_tb_status_string(arcane_tb_status_t status);

/* Kernels a .zebin can hold, as bits of a mask. The SIMT kernels (RMS_NORM, FUSED) and the ESIMD kernel
 * (VEC_SCALE_ADD) come out of the compiler as separate .zebin files, so a full set takes two modules. One file that
 * holds both kinds is refused. */
#define ARCANE_TB_KERNEL_RMS_NORM 0x1u
#define ARCANE_TB_KERNEL_VEC_SCALE_ADD 0x2u
#define ARCANE_TB_KERNEL_FUSED_RESIDUAL_RMS_NORM 0x4u

/* The Level Zero entry points the library uses. Each member has the signature of the function it is named after.
 * Pass NULL to arcane_tb_module_create to take them from libze_loader.so.1; pass a table to run on a mock or on an
 * already loaded driver. Every member is required and struct_size must be at least sizeof(arcane_tb_l0_ops_t)
 * (>= minimum: callers may append fields in later versions; trailing fields beyond the known prefix are ignored). */
typedef struct arcane_tb_l0_ops {
    size_t struct_size;
    ze_result_t(ZE_APICALL* zeModuleCreate)(ze_context_handle_t, ze_device_handle_t, const ze_module_desc_t*,
                                            ze_module_handle_t*, ze_module_build_log_handle_t*);
    ze_result_t(ZE_APICALL* zeModuleDestroy)(ze_module_handle_t);
    ze_result_t(ZE_APICALL* zeKernelCreate)(ze_module_handle_t, const ze_kernel_desc_t*, ze_kernel_handle_t*);
    ze_result_t(ZE_APICALL* zeKernelDestroy)(ze_kernel_handle_t);
    ze_result_t(ZE_APICALL* zeKernelGetProperties)(ze_kernel_handle_t, ze_kernel_properties_t*);
    ze_result_t(ZE_APICALL* zeKernelSetGroupSize)(ze_kernel_handle_t, uint32_t, uint32_t, uint32_t);
    ze_result_t(ZE_APICALL* zeKernelSetArgumentValue)(ze_kernel_handle_t, uint32_t, size_t, const void*);
    ze_result_t(ZE_APICALL* zeDeviceGetCommandQueueGroupProperties)(ze_device_handle_t, uint32_t*,
                                                                    ze_command_queue_group_properties_t*);
    ze_result_t(ZE_APICALL* zeCommandListGetContextHandle)(ze_command_list_handle_t, ze_context_handle_t*);
    ze_result_t(ZE_APICALL* zeCommandListGetDeviceHandle)(ze_command_list_handle_t, ze_device_handle_t*);
    ze_result_t(ZE_APICALL* zeCommandListGetOrdinal)(ze_command_list_handle_t, uint32_t*);
    ze_result_t(ZE_APICALL* zeCommandListAppendLaunchKernel)(ze_command_list_handle_t, ze_kernel_handle_t,
                                                             const ze_group_count_t*, ze_event_handle_t, uint32_t,
                                                             ze_event_handle_t*);
    ze_result_t(ZE_APICALL* zeEventGetEventPool)(ze_event_handle_t, ze_event_pool_handle_t*);
    ze_result_t(ZE_APICALL* zeEventPoolGetContextHandle)(ze_event_pool_handle_t, ze_context_handle_t*);
    ze_result_t(ZE_APICALL* zeMemGetAllocProperties)(ze_context_handle_t, const void*,
                                                     ze_memory_allocation_properties_t*, ze_device_handle_t*);
    ze_result_t(ZE_APICALL* zeMemGetAddressRange)(ze_context_handle_t, const void*, void**, size_t*);
} arcane_tb_l0_ops_t;

/* ---- module ------------------------------------------------------------------------------------------------ */

/* Checks the .ze_info of a .zebin without Level Zero. Every kernel of this family found in it must have exactly the
 * payload of the contract (each argument, implicit ones included, with its size and byte offset), its group size and
 * SIMD width, and no spill, private, scratch or per-thread memory. Text that is malformed, repeats a field or uses a
 * field this version does not know is refused with ARCANE_TB_ERR_ABI_MISMATCH. *out_kernels (optional) receives the
 * mask of the kernels found. ARCANE_TB_ERR_KERNEL_MISSING when there is none. */
ARCANE_TB_API arcane_tb_status_t arcane_tb_zebin_check(const uint8_t* zebin, size_t zebin_bytes,
                                                       uint32_t* out_kernels);

/* Runs arcane_tb_zebin_check, creates the Level Zero module and checks each kernel's driver-reported properties.
 * ze_context and ze_device are a ze_context_handle_t and a ze_device_handle_t; Level Zero must be initialised.
 * TODO(experimental ABI migration): these opaque void* ze_context / ze_device handles must migrate to typed L0
 * handles (ze_context_handle_t / ze_device_handle_t) before Tier B leaves @status: experimental.
 * Neither `ops` nor `zebin` is referenced after the call. On failure *out_module is NULL. */
ARCANE_TB_API arcane_tb_status_t arcane_tb_module_create(const arcane_tb_l0_ops_t* ops_or_null, void* ze_context,
                                                         void* ze_device, const uint8_t* zebin, size_t zebin_bytes,
                                                         arcane_tb_module_t** out_module);

ARCANE_TB_API arcane_tb_status_t arcane_tb_module_kernels(const arcane_tb_module_t* module, uint32_t* out_kernels);

/* NULL is accepted. Refused with ARCANE_TB_ERR_INVALID_ARG, leaving the module intact, while plans of it exist.
 * After any other result the pointer is invalid. */
ARCANE_TB_API arcane_tb_status_t arcane_tb_module_destroy(arcane_tb_module_t* module);

/* ---- plans ------------------------------------------------------------------------------------------------- */

/* Shapes: k is a non-zero multiple of 32, 1 <= rows <= 2^27 - 1, n is a non-zero multiple of 512.
 * Scalars: eps is finite and > 0, alpha is finite. On failure *out_plan is NULL. */
ARCANE_TB_API arcane_tb_status_t arcane_tb_plan_create_rms_norm(arcane_tb_module_t* module, uint32_t rows, uint32_t k,
                                                                float eps, arcane_tb_plan_t** out_plan);
ARCANE_TB_API arcane_tb_status_t arcane_tb_plan_create_vec_scale_add(arcane_tb_module_t* module, uint32_t n,
                                                                     float alpha, arcane_tb_plan_t** out_plan);
ARCANE_TB_API arcane_tb_status_t arcane_tb_plan_create_fused_residual_rms_norm(arcane_tb_module_t* module,
                                                                               uint32_t rows, uint32_t k, float alpha,
                                                                               float eps, arcane_tb_plan_t** out_plan);

/* Scratch the caller has to provide: 0 for every v0 operation. */
ARCANE_TB_API arcane_tb_status_t arcane_tb_plan_workspace_bytes(const arcane_tb_plan_t* plan, size_t* out_bytes);

/* NULL is accepted. The pointer is invalid afterwards, whatever the result. Launches of the plan that were recorded
 * on a list must have completed, and a regular list holding them must not be executed again. */
ARCANE_TB_API arcane_tb_status_t arcane_tb_plan_destroy(arcane_tb_plan_t* plan);

/* ---- append ------------------------------------------------------------------------------------------------ */

/* signal_event may be NULL. wait_events may be NULL only when num_wait_events is 0; it must hold no null handle and
 * not the signal event. Sizes in float values; the numerical contracts are in tier_b_v0_kernels.hpp. */

/* out[r*k+j] = x[r*k+j] / sqrt(mean of squares of row r + eps) * gamma[j].
 * x, out: rows*k. gamma: k. out must not overlap x or gamma. */
ARCANE_TB_API arcane_tb_status_t arcane_tb_append_rms_norm(arcane_tb_plan_t* plan, ze_command_list_handle_t list,
                                                           const float* x, const float* gamma, float* out,
                                                           ze_event_handle_t signal_event, uint32_t num_wait_events,
                                                           ze_event_handle_t* wait_events);

/* out[i] = fma(alpha, x[i], y[i]). x, y, out: n. out must not overlap x or y. */
ARCANE_TB_API arcane_tb_status_t arcane_tb_append_vec_scale_add(arcane_tb_plan_t* plan, ze_command_list_handle_t list,
                                                                const float* x, const float* y, float* out,
                                                                ze_event_handle_t signal_event,
                                                                uint32_t num_wait_events,
                                                                ze_event_handle_t* wait_events);

/* vec_scale_add(alpha, x, residual) into y_resid and rms_norm(y_resid, gamma) into out, as one launch with the same
 * bits. x, residual, y_resid, out: rows*k. gamma: k. Neither output may overlap any other operand. */
ARCANE_TB_API arcane_tb_status_t arcane_tb_append_fused_residual_rms_norm(
    arcane_tb_plan_t* plan, ze_command_list_handle_t list, const float* x, const float* residual, const float* gamma,
    float* y_resid, float* out, ze_event_handle_t signal_event, uint32_t num_wait_events,
    ze_event_handle_t* wait_events);

#ifdef __cplusplus
} /* extern "C" */
#endif

#endif /* ARCANE_TIER_B_V0_H */
