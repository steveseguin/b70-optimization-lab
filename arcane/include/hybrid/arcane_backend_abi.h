#ifndef ARCANE_BACKEND_ABI_H
#define ARCANE_BACKEND_ABI_H

/*
 * Phase 1 Hybrid Multi-Vendor Backend C ABI (version 1).
 *
 * Pure C99 / C11 / C++20 boundary. No STL, exceptions, SYCL, CUDA, or HIP types
 * cross this interface. All multi-byte scalar fields are fixed-width integers
 * or opaque pointers, and every caller-populated struct starts with struct_size.
 */
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ARCANE_BACKEND_ABI_V1 1u
#define ARCANE_BACKEND_GET_TABLE_SYMBOL "arcane_backend_get_v1"

#if defined(_WIN32)
# if defined(ARCANE_BACKEND_BUILD_PLUGIN)
#  define ARCANE_BACKEND_EXPORT __declspec(dllexport)
# else
#  define ARCANE_BACKEND_EXPORT
# endif
#elif defined(__GNUC__) || defined(__clang__)
# define ARCANE_BACKEND_EXPORT __attribute__((visibility("default")))
#else
# define ARCANE_BACKEND_EXPORT
#endif

/* RFC §3. Use the platform C ABI and default packing. The caller initializes
 * each descriptor size to exactly sizeof that type. No exceptions cross V1.
 * Strings and table are plugin-owned until unload, except last_error (copy
 * before the next call on this thread). Creation failure transfers nothing.
 * The plugin copies any retained input data. Handles are backend-local, and
 * a stage borrows its matching pool. Wait before reuse or release, destroy
 * dependents first, close devices last, then unload. Never retry a failed
 * release or unload with uncertain resources. */
typedef struct ArcBackendV1 ArcBackendV1;
typedef uint64_t ArcDevice, ArcStream, ArcEvent, ArcBuffer, ArcKvPool, ArcStage;
typedef uint32_t ArcStatus, ArcDType;
enum { ARC_OK = 0, ARC_UNSUPPORTED, ARC_INVALID, ARC_OOM,
       ARC_DRIVER, ARC_KERNEL, ARC_IO, ARC_TIMEOUT };
enum { ARC_DT_BF16 = 1, ARC_DT_FP16 = 2, ARC_DT_FP32 = 3 };

typedef struct {
    uint32_t struct_size, device_index;
    const char *name, *pci_bdf, *driver_version, *backend_version;
    uint64_t vram_total, vram_free, vram_bandwidth_gbps;
    uint64_t capability_flags;
} ArcDeviceInfo;

typedef struct {
    uint32_t struct_size, model_family, layer_begin, layer_end;
    uint32_t hidden, max_rows, kv_heads, head_dim, slots;
    ArcDType kv_dtype, wire_dtype;
    const void *weight_manifest; uint64_t weight_manifest_bytes;
    uint64_t kv_tokens, scratch_bytes;
} ArcStageDesc;

typedef struct {
    uint32_t struct_size;
    const char *ikc_profile, *weight_digest;
    ArcKvPool kv_pool;
    const ArcStageDesc *desc;
} ArcStageOpen;

struct ArcBackendV1 {
    uint32_t abi_version, struct_size;
    const char *backend_id;
    ArcStatus (*probe)(uint32_t *count);
    ArcStatus (*device_info)(uint32_t index, ArcDeviceInfo *out);
    ArcStatus (*open)(uint32_t index, ArcDevice *out);
    ArcStatus (*close)(ArcDevice);
    ArcStatus (*mem_info)(ArcDevice, uint64_t *total, uint64_t *free_bytes);
    ArcStatus (*alloc)(ArcDevice, uint64_t bytes, uint64_t alignment, ArcBuffer *out);
    ArcStatus (*free)(ArcDevice, ArcBuffer);
    ArcStatus (*host_pin_alloc)(ArcDevice, uint64_t bytes, void **out);
    ArcStatus (*host_pin_free)(ArcDevice, void *);
    ArcStatus (*h2d_async)(ArcStream, ArcBuffer, const void *, uint64_t bytes, ArcEvent);
    ArcStatus (*d2h_async)(ArcStream, void *, ArcBuffer, uint64_t bytes, ArcEvent);
    ArcStatus (*stream_create)(ArcDevice, ArcStream *out);
    ArcStatus (*stream_destroy)(ArcStream);
    ArcStatus (*event_create)(ArcDevice, ArcEvent *out);
    ArcStatus (*event_destroy)(ArcEvent);
    ArcStatus (*event_record)(ArcStream, ArcEvent);
    ArcStatus (*stream_wait_event)(ArcStream, ArcEvent);
    ArcStatus (*event_wait)(ArcEvent, uint64_t timeout_ns);
    ArcStatus (*synchronize)(ArcStream, uint64_t timeout_ns);
    ArcStatus (*kv_pool_create)(ArcDevice, const ArcStageDesc *, ArcKvPool *out);
    ArcStatus (*kv_pool_destroy)(ArcKvPool);
    ArcStatus (*stage_open)(ArcDevice, const ArcStageOpen *, ArcStage *out);
    ArcStatus (*stage_close)(ArcStage);
    ArcStatus (*stage_forward)(ArcStage, ArcBuffer activations, uint32_t rows,
                               uint32_t slot, uint64_t position, ArcStream, ArcEvent done);
    ArcStatus (*query_capabilities)(ArcDevice, const char *key,
                                    void *value, uint32_t *value_bytes);
    const char *(*last_error)(void);
};

typedef ArcBackendV1 arcane_backend_vtable_t;
typedef const ArcBackendV1 *(*arcane_backend_get_table_fn)(uint32_t requested_abi);

/* Unsupported versions return NULL. V1 copies and forwards record the
 * supplied event on submission. Wait for completion before reading output.
 * query_capabilities: NULL value queries size, short buffers get ARC_INVALID
 * and the required size, with no partial write. Other failed outputs ignored. */
ARCANE_BACKEND_EXPORT const ArcBackendV1 *arcane_backend_get_v1(uint32_t requested_abi);

static inline int arcane_backend_validate_table(const ArcBackendV1 *t, uint32_t expected_abi) {
    return t && expected_abi == ARCANE_BACKEND_ABI_V1 && t->abi_version == expected_abi &&
           t->struct_size == sizeof(*t) && t->backend_id && t->backend_id[0] &&
           t->probe && t->device_info && t->open && t->close && t->mem_info &&
           t->alloc && t->free && t->host_pin_alloc && t->host_pin_free &&
           t->h2d_async && t->d2h_async && t->stream_create && t->stream_destroy &&
           t->event_create && t->event_destroy && t->event_record && t->stream_wait_event &&
           t->event_wait && t->synchronize && t->kv_pool_create && t->kv_pool_destroy &&
           t->stage_open && t->stage_close && t->stage_forward &&
           t->query_capabilities && t->last_error;
}

/* Optional query_capabilities("kv_snapshot_v1") extension. */
typedef struct ArcKvSnapshotV1 {
    uint32_t struct_size, abi_version;
    ArcStatus (*bytes)(ArcKvPool, uint64_t *);
    ArcStatus (*save)(ArcKvPool, void *, uint64_t);
    ArcStatus (*restore)(ArcKvPool, const void *, uint64_t);
} ArcKvSnapshotV1;

/* Numeric tags, never compiler-sized enums in a field or signature. */
typedef ArcStatus arcane_status_t;
typedef ArcDType arcane_dtype_t;
typedef uint32_t arcane_vendor_t, arcane_ikc_layout_t;
static inline uint64_t arcane_ikc_layout_bit(uint64_t id) {
    return id < 64 ? (UINT64_C(1) << id) : 0;
}
#define ARCANE_IKC_LAYOUT_BIT(id) arcane_ikc_layout_bit((uint64_t)(id))

enum {
    ARCANE_VENDOR_UNKNOWN = 0,
    ARCANE_VENDOR_INTEL_L0 = 1,
    ARCANE_VENDOR_NVIDIA_CUDA = 2,
    ARCANE_VENDOR_AMD_HIP = 3,
    ARCANE_VENDOR_MOCK = 4
};

enum {
    ARCANE_DTYPE_UNKNOWN = 0,
    ARCANE_DTYPE_F32 = ARC_DT_FP32,
    ARCANE_DTYPE_F16 = 2,
    ARCANE_DTYPE_BF16 = ARC_DT_BF16,
    ARCANE_DTYPE_I8 = 4,
    ARCANE_DTYPE_I4_PACKED = 5
};

/* IKC-validated weight/layout identifiers; values index supported_layouts_mask. */
enum {
    ARCANE_IKC_LAYOUT_ROW_MAJOR = 0,
    ARCANE_IKC_LAYOUT_Q8_0_PLANAR_V0 = 1,
    ARCANE_IKC_LAYOUT_XETILE16_V0 = 2,
    ARCANE_IKC_LAYOUT_Q4_K_PACKED = 3,
    ARCANE_IKC_LAYOUT_IQ4_XS_PACKED = 4,
    ARCANE_IKC_LAYOUT_NVFP4_PACKED = 5,
    ARCANE_IKC_LAYOUT_MXFP4_PACKED = 6,
    ARCANE_IKC_LAYOUT_Q6_K_PACKED = 7
};

/* Capability flags (bitmask in uint64_t caps_mask). */
#define ARCANE_CAP_PINNED_HOST    (UINT64_C(1) << 0)
#define ARCANE_CAP_ASYNC_DMA      (UINT64_C(1) << 1)
#define ARCANE_CAP_BF16           (UINT64_C(1) << 2)
#define ARCANE_CAP_FP16           (UINT64_C(1) << 3)
#define ARCANE_CAP_SWA_RING       (UINT64_C(1) << 4)
#define ARCANE_CAP_MOE_STAGE      (UINT64_C(1) << 5)
#define ARCANE_CAP_KV_SNAPSHOT    (UINT64_C(1) << 6)
#define ARCANE_CAP_VISION_TOWER   (UINT64_C(1) << 7)
#define ARCANE_CAP_AUDIO_TOWER    (UINT64_C(1) << 8)
#define ARCANE_CAP_GRAPH_CAPTURE  (UINT64_C(1) << 9)
#define ARCANE_CAP_STAGE_FORWARD  (UINT64_C(1) << 10)

#ifdef __cplusplus
}
#endif

#endif /* ARCANE_BACKEND_ABI_H */
