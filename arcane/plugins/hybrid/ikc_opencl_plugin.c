/* OpenCL 1.2 IKC backend. V1 wire format, fixture generator and validation
 * follow ref_ikc_cpu_plugin.c. Only the ICD loader is needed at runtime. */
#ifdef _WIN32
# ifndef _CRT_SECURE_NO_WARNINGS
#  define _CRT_SECURE_NO_WARNINGS
# endif
# ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
# endif
# include <windows.h>
# define IKC_CL_CALL __stdcall
# define IKC_TLS __declspec(thread)
#else
# define _POSIX_C_SOURCE 200809L
# define IKC_CL_CALL
# define IKC_TLS __thread
#endif
#define ARCANE_BACKEND_BUILD_PLUGIN
#include "arcane_backend_abi.h"
#include "ikc_q8_0_planar.h"
#include "ikc_q4_k_common.h"
#include "ikc_q6_k_common.h"
#include "ikc_transformer_common.h"
#include "ikc_real_weights_common.h"
#include "ikc_moe_common.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifndef _WIN32
# include <pthread.h>
# include <dlfcn.h>
# include <time.h>
#endif

typedef int32_t cl_int;
typedef uint32_t cl_uint, cl_bool;
typedef uint64_t cl_ulong, cl_bitfield;
typedef intptr_t cl_context_properties;
typedef struct _cl_platform_id *cl_platform_id;
typedef struct _cl_device_id *cl_device_id;
typedef struct _cl_context *cl_context;
typedef struct _cl_command_queue *cl_command_queue;
typedef struct _cl_mem *cl_mem;
typedef struct _cl_program *cl_program;
typedef struct _cl_kernel *cl_kernel;
typedef struct _cl_event *cl_event;
typedef void (*context_notify)(const char *, const void *, size_t, void *);
typedef void (*build_notify)(cl_program, void *);

enum {
    CL_SUCCESS = 0, CL_DEVICE_NOT_FOUND = -1, CL_MEM_OBJECT_ALLOCATION_FAILURE = -4,
    CL_OUT_OF_RESOURCES = -5, CL_OUT_OF_HOST_MEMORY = -6, CL_INVALID_BUFFER_SIZE = -61,
    CL_FALSE = 0, CL_TRUE = 1, CL_DEVICE_TYPE_GPU = 4,
    CL_DEVICE_MEM_BASE_ADDR_ALIGN = 0x1019, CL_DEVICE_GLOBAL_MEM_SIZE = 0x101f,
    CL_DEVICE_ENDIAN_LITTLE = 0x1026, CL_DEVICE_NAME = 0x102b,
    CL_DEVICE_VENDOR = 0x102c, CL_DRIVER_VERSION = 0x102d,
    CL_DEVICE_MAX_WORK_GROUP_SIZE = 0x1004,
    CL_DEVICE_MAX_WORK_ITEM_SIZES = 0x1005,
    CL_DEVICE_LOCAL_MEM_SIZE = 0x1023,
    CL_DEVICE_EXTENSIONS = 0x1030,
    CL_KERNEL_WORK_GROUP_SIZE = 0x11B0,
    CL_DEVICE_PCI_BUS_INFO_KHR = 0x410f,
    CL_MEM_READ_WRITE = 1, CL_MEM_READ_ONLY = 4, CL_MEM_ALLOC_HOST_PTR = 16,
    CL_MEM_COPY_HOST_PTR = 32, CL_MAP_READ = 1, CL_MAP_WRITE = 2,
    CL_BUFFER_CREATE_TYPE_REGION = 0x1220,
    CL_PROGRAM_BUILD_LOG = 0x1183, CL_EVENT_COMMAND_EXECUTION_STATUS = 0x11d3,
    CL_COMPLETE = 0
};

typedef struct { size_t origin; size_t size; } ikc_cl_buffer_region;

#define CL_FUNCTIONS(X) \
    X(cl_int, GetPlatformIDs, (cl_uint, cl_platform_id *, cl_uint *)) \
    X(cl_int, GetDeviceIDs, (cl_platform_id, cl_bitfield, cl_uint, cl_device_id *, cl_uint *)) \
    X(cl_int, GetDeviceInfo, (cl_device_id, cl_uint, size_t, void *, size_t *)) \
    X(cl_context, CreateContext, (const cl_context_properties *, cl_uint, const cl_device_id *, context_notify, void *, cl_int *)) \
    X(cl_command_queue, CreateCommandQueue, (cl_context, cl_device_id, cl_bitfield, cl_int *)) \
    X(cl_program, CreateProgramWithSource, (cl_context, cl_uint, const char **, const size_t *, cl_int *)) \
    X(cl_int, BuildProgram, (cl_program, cl_uint, const cl_device_id *, const char *, build_notify, void *)) \
    X(cl_int, GetProgramBuildInfo, (cl_program, cl_device_id, cl_uint, size_t, void *, size_t *)) \
    X(cl_kernel, CreateKernel, (cl_program, const char *, cl_int *)) \
    X(cl_int, SetKernelArg, (cl_kernel, cl_uint, size_t, const void *)) \
    X(cl_mem, CreateBuffer, (cl_context, cl_bitfield, size_t, void *, cl_int *)) \
    X(cl_mem, CreateSubBuffer, (cl_mem, cl_bitfield, cl_uint, const void *, cl_int *)) \
    X(void *, EnqueueMapBuffer, (cl_command_queue, cl_mem, cl_bool, cl_bitfield, size_t, size_t, cl_uint, const cl_event *, cl_event *, cl_int *)) \
    X(cl_int, EnqueueUnmapMemObject, (cl_command_queue, cl_mem, void *, cl_uint, const cl_event *, cl_event *)) \
    X(cl_int, EnqueueFillBuffer, (cl_command_queue, cl_mem, const void *, size_t, size_t, size_t, cl_uint, const cl_event *, cl_event *)) \
    X(cl_int, EnqueueWriteBuffer, (cl_command_queue, cl_mem, cl_bool, size_t, size_t, const void *, cl_uint, const cl_event *, cl_event *)) \
    X(cl_int, EnqueueReadBuffer, (cl_command_queue, cl_mem, cl_bool, size_t, size_t, void *, cl_uint, const cl_event *, cl_event *)) \
    X(cl_int, EnqueueCopyBuffer, (cl_command_queue, cl_mem, cl_mem, size_t, size_t, size_t, cl_uint, const cl_event *, cl_event *)) \
    X(cl_int, EnqueueNDRangeKernel, (cl_command_queue, cl_kernel, cl_uint, const size_t *, const size_t *, const size_t *, cl_uint, const cl_event *, cl_event *)) \
    X(cl_int, EnqueueMarkerWithWaitList, (cl_command_queue, cl_uint, const cl_event *, cl_event *)) \
    X(cl_int, EnqueueBarrierWithWaitList, (cl_command_queue, cl_uint, const cl_event *, cl_event *)) \
    X(cl_int, GetEventInfo, (cl_event, cl_uint, size_t, void *, size_t *)) \
    X(cl_int, GetKernelWorkGroupInfo, (cl_kernel, cl_device_id, cl_uint, size_t, void *, size_t *)) \
    X(cl_int, WaitForEvents, (cl_uint, const cl_event *)) \
    X(cl_int, Flush, (cl_command_queue)) \
    X(cl_int, Finish, (cl_command_queue)) \
    X(cl_int, ReleaseEvent, (cl_event)) \
    X(cl_int, ReleaseMemObject, (cl_mem)) \
    X(cl_int, ReleaseKernel, (cl_kernel)) \
    X(cl_int, ReleaseProgram, (cl_program)) \
    X(cl_int, ReleaseCommandQueue, (cl_command_queue)) \
    X(cl_int, ReleaseContext, (cl_context))

#define TYPE(ret, name, args) typedef ret (IKC_CL_CALL *name##_fn) args;
CL_FUNCTIONS(TYPE)
#undef TYPE
static struct {
#define FIELD(ret, name, args) name##_fn name;
    CL_FUNCTIONS(FIELD)
#undef FIELD
} cl;
static void *icd;

#define CAPS (ARCANE_CAP_PINNED_HOST | ARCANE_CAP_ASYNC_DMA | ARCANE_CAP_KV_SNAPSHOT | ARCANE_CAP_STAGE_FORWARD | ARCANE_CAP_MOE_STAGE)
#define MAX_DEVICES 64u
#define REF_IKC_MANIFEST_MAGIC 0x4D434B49u /* "IKCM" */
#define REF_IKC_MAX_KV_POOL_BYTES (UINT64_C(512) << 20)

typedef struct RefIkcWeightManifest {
    uint32_t struct_size;
    uint32_t magic;
    uint32_t seed;
    uint32_t reserved;
} RefIkcWeightManifest;

enum ObjKind { OBJ_DEVICE = 1, OBJ_STREAM, OBJ_EVENT, OBJ_BUFFER, OBJ_PIN, OBJ_POOL, OBJ_STAGE };

typedef struct {
    cl_device_id id;
    char name[512], driver[256], bdf[64];
    cl_uint alignment, vendor;
    cl_ulong total;
} Physical;

static Physical devices[MAX_DEVICES];
static uint32_t device_count;

/* All tokens, including an event's current recording, are resolved under
 * g_lock. Child pointers are internal and prevent their parent's release. */
typedef struct Object {
    enum ObjKind kind;
    uint64_t id, bytes;
    struct Object *owner, *pool, *next;
    Physical *gpu;
    cl_context context;
    cl_command_queue queue;
    cl_program program;
    cl_kernel kernels[64];
    uint32_t n_kernels;
    int use_sg16, use_wave32_lds, queue_lent, borrowed_queue;
    size_t max_wg_size;
    cl_event event;
    uint64_t waited_ns;
    cl_mem mem, weight_arena, *layers;
    uint32_t layer_count, seed;
    cl_mem *norms, *scratch;
    uint32_t norm_count, scratch_count, scratch_rows;
    void *data;
    uint32_t layout, mode;
    IkcRealLayerDesc *real_layers; /* mode 2: tensor descs whose data field holds cl_mem */
    IkcMoeManifest moe; /* mode 3: IKME manifest (also on OBJ_POOL) */
    cl_mem lm_onorm, lm_head_w, lm_xn, lm_part_val, lm_part_id, lm_part_bad, lm_out;
    cl_mem moe_grp_rj, moe_chunk_e, moe_chunk_off, moe_chunk_cnt, moe_n_chunks, moe_dn_tmp;
    uint32_t moe_batch_cap_p;
    uint64_t moe_batch_bytes;
    uint32_t lm_out_host[3]; /* persistent 12-byte host staging for lm_head readback */
    int in_flight_quarantined, lm_busy;
    uint32_t vocab_size, has_lm_head, lm_groups, lm_head_type;
    uint32_t ffn_dim, n_heads, rope_neox, real_flags, q_dim, n_experts, top_k, expert_ffn_dim;
    float rms_eps, rope_theta;
    ArcStageDesc desc;
} Object;

enum {
    K_Q8_MV = 0, K_Q4_FWD, K_Q6_FWD, K_Q4_MV, K_Q6_MV,
    K_TF_RMSNORM, K_TF_ROPE, K_TF_KV_STORE, K_TF_GQA, K_TF_SWIGLU, K_TF_RESID,
    K_REAL_Q8_MV, K_REAL_F16_MV, K_REAL_F32_MV, K_REAL_ADD_BIAS, K_REAL_RMSNORM, K_REAL_ROPE,
    K_REAL_Q5_0_MV, K_REAL_Q5_1_MV, K_REAL_Q4_K_MV, K_REAL_Q6_K_MV, K_REAL_QK_NORM,
    K_LM_RMSNORM, K_LM_ARGMAX, K_LM_REDUCE_FINAL,
    K_MOE_ROUTER_TOPK, K_MOE_MV_Q4_K, K_MOE_MV_Q6_K, K_MOE_WEIGHTED_ADD,
    K_REAL_MOE_ROUTER_TOPK,
    K_REAL_MOE_MV_Q4_K, K_REAL_MOE_MV_Q6_K, K_REAL_MOE_MV_Q8_0,
    K_REAL_MOE_MV_Q5_0, K_REAL_MOE_MV_Q5_1, K_REAL_MOE_MV_F16, K_REAL_MOE_MV_F32,
    K_REAL_MOE_GU_SWIGLU_Q4_K, K_REAL_MOE_DOWN_ALL_Q4_K, K_REAL_MOE_DOWN_ALL_Q6_K,
    K_REAL_MOE_ROUTER_LOGITS_F32, K_REAL_MOE_TOPK_FROM_LOGITS,
    K_REAL_MOE_GROUP_EXPERTS, K_REAL_MOE_GU_SWIGLU_Q4_K_BATCHED,
    K_REAL_MOE_DOWN_Q4_K_BATCHED, K_REAL_MOE_DOWN_Q6_K_BATCHED,
    K_REAL_MOE_DOWN_ORDERED_REDUCE,
    K_REAL_GEMM_Q4_K_M8, K_REAL_GEMM_Q6_K_M8,
    K_TOTAL
};

#ifdef _WIN32
static SRWLOCK g_lock = SRWLOCK_INIT;
#else
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
#endif
static Object *g_objects;
static int g_quarantined;
static uint64_t g_next_token = UINT64_C(0x434c000000000001);
static IKC_TLS char g_error[1024];

static const char *last_error(void) {
    return g_error[0] ? g_error : "";
}

#ifdef _WIN32
# define LOCK() AcquireSRWLockExclusive(&g_lock)
# define UNLOCK() ReleaseSRWLockExclusive(&g_lock)
#else
# define LOCK() ((void)pthread_mutex_lock(&g_lock))
# define UNLOCK() ((void)pthread_mutex_unlock(&g_lock))
#endif

static ArcStatus finish(ArcStatus st, const char *msg) {
    if (st == ARC_OK) {
        g_error[0] = '\0';
    } else if (msg) {
        snprintf(g_error, sizeof(g_error), "%s", msg);
    } else {
        snprintf(g_error, sizeof(g_error), "status %u", (unsigned)st);
    }
    UNLOCK();
    return st;
}

#define FAIL(code, msg) return finish((code), (msg))
#define DONE() return finish(ARC_OK, NULL)
#define REQUIRE(cond) do { if (!(cond)) FAIL(ARC_INVALID, #cond); } while (0)

static Object *lookup(uint64_t id, enum ObjKind kind) {
    Object *o;
    if (!id) return NULL;
    for (o = g_objects; o; o = o->next)
        if (o->id == id && o->kind == kind) return o;
    return NULL;
}

/* Unregistered host buffers are caller-owned. Check all tracked pins,
 * including those allocated by a different open of the same backend. */
static int valid_host_range(const void *ptr, uint64_t n) {
    const Object *o;
    uintptr_t p = (uintptr_t)ptr;
    int at_pin_end = 0;
    if (!ptr || !n || n > UINTPTR_MAX - p) return 0;
    for (o = g_objects; o; o = o->next) {
        uintptr_t base, end;
        if (o->kind != OBJ_PIN) continue;
        base = (uintptr_t)o->data;
        end = base + o->bytes;
        if (p >= base && p < end) return n <= end - p;
        if (p < base && p + n > base) return 0;
        /* Defer pin-end rejection until all pins are checked so adjacent
         * zero-gap pins resolve p in the second pin in any list order. */
        if (p == end) at_pin_end = 1;
    }
    return !at_pin_end;
}


static ArcStatus driver_error(cl_int rc, const char *operation) {
    char msg[160];
    snprintf(msg, sizeof(msg), "%s failed (OpenCL %d)", operation, rc);
    if (rc == CL_MEM_OBJECT_ALLOCATION_FAILURE || rc == CL_OUT_OF_HOST_MEMORY ||
        rc == CL_OUT_OF_RESOURCES || rc == CL_INVALID_BUFFER_SIZE) FAIL(ARC_OOM, msg);
    FAIL(ARC_DRIVER, msg);
}

static Object *new_object(enum ObjKind kind, Object *owner) {
    Object *o = calloc(1, sizeof(*o));
    if (o) {
        o->kind = kind;
        o->owner = owner;
        o->gpu = owner ? owner->gpu : NULL;
        o->id = g_next_token++;
        o->next = g_objects;
        g_objects = o;
    }
    return o;
}

/* Attempt every release, never repeat a release, and report non-zero if ANY
 * release failed. Quarantined in-flight objects are left untouched so GPU
 * writes into lm_out_host or device buffers never race host teardown. */
static int dispose(Object *o) {
    Object **link = &g_objects;
    int failed = 0;
#define RELEASE(call) do { if ((call) != CL_SUCCESS) failed = 1; } while (0)
    if (o->in_flight_quarantined) return 1;
    while (*link && *link != o) link = &(*link)->next;
    if (*link) *link = o->next;
    if (o->queue) {
        RELEASE(cl.Finish(o->queue));
        if (o->borrowed_queue && o->owner) o->owner->queue_lent = 0;
    }
    if (o->data) {
        RELEASE(cl.EnqueueUnmapMemObject(o->owner->queue, o->mem, o->data, 0, NULL, NULL));
        RELEASE(cl.Finish(o->owner->queue));
    }
    if (o->event) RELEASE(cl.ReleaseEvent(o->event));
    if (o->lm_out) RELEASE(cl.ReleaseMemObject(o->lm_out));
    if (o->lm_part_bad) RELEASE(cl.ReleaseMemObject(o->lm_part_bad));
    if (o->lm_part_id) RELEASE(cl.ReleaseMemObject(o->lm_part_id));
    if (o->lm_part_val) RELEASE(cl.ReleaseMemObject(o->lm_part_val));
    if (o->lm_xn) RELEASE(cl.ReleaseMemObject(o->lm_xn));
    if (o->lm_head_w) RELEASE(cl.ReleaseMemObject(o->lm_head_w));
    if (o->lm_onorm) RELEASE(cl.ReleaseMemObject(o->lm_onorm));
    if (o->moe_dn_tmp) RELEASE(cl.ReleaseMemObject(o->moe_dn_tmp));
    if (o->moe_n_chunks) RELEASE(cl.ReleaseMemObject(o->moe_n_chunks));
    if (o->moe_chunk_cnt) RELEASE(cl.ReleaseMemObject(o->moe_chunk_cnt));
    if (o->moe_chunk_off) RELEASE(cl.ReleaseMemObject(o->moe_chunk_off));
    if (o->moe_chunk_e) RELEASE(cl.ReleaseMemObject(o->moe_chunk_e));
    if (o->moe_grp_rj) RELEASE(cl.ReleaseMemObject(o->moe_grp_rj));
    while (o->scratch_count) RELEASE(cl.ReleaseMemObject(o->scratch[--o->scratch_count]));
    free(o->scratch);
    while (o->norm_count) RELEASE(cl.ReleaseMemObject(o->norms[--o->norm_count]));
    free(o->norms);
    while (o->layer_count) RELEASE(cl.ReleaseMemObject(o->layers[--o->layer_count]));
    free(o->layers);
    free(o->real_layers);
    if (o->weight_arena) RELEASE(cl.ReleaseMemObject(o->weight_arena));
    if (o->mem) RELEASE(cl.ReleaseMemObject(o->mem));
    while (o->n_kernels) RELEASE(cl.ReleaseKernel(o->kernels[--o->n_kernels]));
    if (o->program) RELEASE(cl.ReleaseProgram(o->program));
    if (o->queue && !o->borrowed_queue) RELEASE(cl.ReleaseCommandQueue(o->queue));
    if (o->context) RELEASE(cl.ReleaseContext(o->context));
#undef RELEASE
    free(o);
    return failed;
}

static ArcStatus discard(Object *o, cl_int rc, const char *op) {
    if (dispose(o)) g_quarantined = 1;
    if (g_quarantined) FAIL(ARC_DRIVER, op);
    return driver_error(rc, op);
}

static ArcStatus destroy(Object *o) {
    Object *c;
    int failed;
    REQUIRE(o);
    if (g_quarantined || o->in_flight_quarantined)
        FAIL(ARC_DRIVER, "backend quarantined; teardown refused");
    for (c = g_objects; c; c = c->next)
        if (c->owner == o || c->pool == o) FAIL(ARC_INVALID, "handle still in use");
    failed = dispose(o);
    if (failed) {
        g_quarantined = 1;
        FAIL(ARC_DRIVER, "resource release failed");
    }
    DONE();
}

/* OpenCL 1.2 has no portable free-memory query. Account for all allocations
 * by this backend across contexts on the same physical device. */
static uint64_t available(const Physical *gpu) {
    uint64_t left = gpu->total;
    Object *o;
    for (o = g_objects; o; o = o->next) {
        if (o->gpu != gpu || o->kind == OBJ_PIN) continue;
        if (o->bytes >= left) return 0;
        left -= o->bytes;
    }
    return left;
}

static int load_icd(void) {
#ifdef _WIN32
    HMODULE lib = LoadLibraryA("OpenCL.dll");
    if (!lib) return 0;
#define RESOLVE(ret, name, args) do { \
        cl.name = (name##_fn)GetProcAddress(lib, "cl" #name); \
        if (!cl.name) { FreeLibrary(lib); return 0; } \
    } while (0);
    CL_FUNCTIONS(RESOLVE)
#undef RESOLVE
    icd = (void *)lib;
    return 1;
#else
    void *lib = dlopen("libOpenCL.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) return 0;
#define RESOLVE(ret, name, args) do { \
        cl.name = (name##_fn)dlsym(lib, "cl" #name); \
        if (!cl.name) { dlclose(lib); return 0; } \
    } while (0);
    CL_FUNCTIONS(RESOLVE)
#undef RESOLVE
    icd = lib;
    return 1;
#endif
}

#ifdef _WIN32
BOOL WINAPI DllMain(HINSTANCE hinstDLL, DWORD fdwReason, LPVOID lpvReserved) {
    if (fdwReason == DLL_PROCESS_ATTACH) {
        DisableThreadLibraryCalls(hinstDLL);
    } else if (fdwReason == DLL_PROCESS_DETACH && lpvReserved == NULL) {
        /* Never call FreeLibrary under the Win32 loader lock. */
        icd = NULL;
    }
    return TRUE;
}
#else
__attribute__((destructor)) static void unload_icd(void) {
    if (icd) dlclose(icd);
}
#endif

static int describe(Physical *gpu, cl_device_id id, unsigned index) {
    char vendor[512] = {0};
    cl_uint pci[4], little;
    gpu->id = id;
#define INFO(key, value) cl.GetDeviceInfo(id, key, sizeof(value), &(value), NULL)
    if (INFO(CL_DEVICE_NAME, gpu->name) || INFO(CL_DRIVER_VERSION, gpu->driver) ||
        INFO(CL_DEVICE_VENDOR, vendor) || INFO(CL_DEVICE_GLOBAL_MEM_SIZE, gpu->total) ||
        INFO(CL_DEVICE_MEM_BASE_ADDR_ALIGN, gpu->alignment) ||
        INFO(CL_DEVICE_ENDIAN_LITTLE, little) || !little || !gpu->total) return 0;
    if (strstr(vendor, "Intel") || strstr(vendor, "INTEL")) gpu->vendor = ARCANE_VENDOR_INTEL_L0;
    else if (strstr(vendor, "NVIDIA")) gpu->vendor = ARCANE_VENDOR_NVIDIA_CUDA;
    else if (strstr(vendor, "AMD") || strstr(vendor, "Advanced Micro Devices"))
        gpu->vendor = ARCANE_VENDOR_AMD_HIP;
    else gpu->vendor = ARCANE_VENDOR_MOCK;
    if (!INFO(CL_DEVICE_PCI_BUS_INFO_KHR, pci))
        snprintf(gpu->bdf, sizeof(gpu->bdf), "%04x:%02x:%02x.%x", pci[0], pci[1], pci[2], pci[3]);
    else
        snprintf(gpu->bdf, sizeof(gpu->bdf), "opencl-gpu-%u", index);
#undef INFO
    return 1;
}

/* By default expose every GPU. A name filter selects the first match for
 * a two-endpoint test on hosts with multiple identical cards. */
static ArcStatus enumerate(void) {
    const char *filter = getenv("ARCANE_IKC_OPENCL_DEVICE_NAME");
    cl_platform_id platforms[MAX_DEVICES];
    cl_device_id ids[MAX_DEVICES];
    cl_uint np = 0, n = 0, i, j, count;
    cl_int rc;
    if (device_count) return ARC_OK;
    if (!icd && !load_icd()) FAIL(ARC_DRIVER, "OpenCL 1.2 loader or symbol unavailable");
    rc = cl.GetPlatformIDs(MAX_DEVICES, platforms, &np);
    if (rc || np > MAX_DEVICES) return driver_error(rc, "clGetPlatformIDs");
    for (i = 0; i < np; ++i) {
        rc = cl.GetDeviceIDs(platforms[i], CL_DEVICE_TYPE_GPU, MAX_DEVICES, ids, &count);
        if (rc == CL_DEVICE_NOT_FOUND) continue;
        if (rc || count > MAX_DEVICES) return driver_error(rc, "clGetDeviceIDs");
        for (j = 0; j < count; ++j) {
            if (n == MAX_DEVICES) FAIL(ARC_DRIVER, "too many OpenCL devices");
            if (!describe(&devices[n], ids[j], n)) continue;
            if (filter && *filter) {
                if (!strstr(devices[n].name, filter)) continue;
                device_count = 1;
                return ARC_OK;
            }
            ++n;
        }
    }
    if (!n) FAIL(ARC_DRIVER, "no matching OpenCL GPU");
    device_count = n;
    return ARC_OK;
}

static ArcStatus probe(uint32_t *count) {
    ArcStatus st;
    LOCK();
    REQUIRE(count);
    *count = 0;
    st = enumerate();
    if (st != ARC_OK) return st;
    *count = device_count;
    DONE();
}

static ArcStatus device_info(uint32_t index, ArcDeviceInfo *out) {
    Physical *gpu;
    ArcStatus st;
    LOCK();
    REQUIRE(out && out->struct_size == sizeof(*out));
    st = enumerate();
    if (st != ARC_OK) return st;
    REQUIRE(index < device_count);
    gpu = &devices[index];
    *out = (ArcDeviceInfo){sizeof(*out), index, gpu->name, gpu->bdf, gpu->driver,
                          "ikc-opencl-1.2", gpu->total, available(gpu), 0, CAPS};
    DONE();
}

/* One work item per output, ordered FP32 accumulation. The same item owns
 * every KV observation with q % hidden == n. No fp16 extension required. */
static const char kernel_source[] =
"#pragma OPENCL FP_CONTRACT OFF\n"
"#ifdef IKC_HAVE_INTEL_SUBGROUPS\n"
"#pragma OPENCL EXTENSION cl_intel_subgroups : enable\n"
"#pragma OPENCL EXTENSION cl_intel_required_subgroup_size : enable\n"
"#define IKC_SG16 __attribute__((intel_reqd_sub_group_size(16)))\n"
"#else\n"
"#define IKC_SG16\n"
"#endif\n"
"static inline float decode_scale(uint h) {\n"
"    uint s = (h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u;\n"
"    if (e == 31u)\n"
"        return as_float(s | 0x7f800000u | (m << 13) | (m ? 0x00400000u : 0u));\n"
"    if (e == 0u) {\n"
"        if (!m) return as_float(s);\n"
"        e = 113u;\n"
"        while (!(m & 1024u)) { m <<= 1; --e; }\n"
"        m &= 1023u;\n"
"    } else e += 112u;\n"
"    return as_float(s | (e << 23) | (m << 13));\n"
"}\n"
"\n"
"__kernel void ikc_matvec(__global const uchar *packed,\n"
"                         __global const float *x, __global float *y,\n"
"                         __global ushort *kv, uint h, uint layer,\n"
"                         uint position, uint width, uint base, uint plane) {\n"
"    const uint n = get_global_id(0), t = get_global_id(1);\n"
"    const size_t row = (size_t)t * h;\n"
"    const __global char *codes = (const __global char *)packed + n * h;\n"
"    const __global uchar *scales = packed + h*h + n*(h/32)*2;\n"
"    float acc = 0.0f;\n"
"    for (uint b = 0; b < h/32; ++b) {\n"
"        uint bits = (uint)scales[2*b] | ((uint)scales[2*b+1] << 8);\n"
"        float scale = decode_scale(bits);\n"
"        for (uint j = 0; j < 32; ++j) {\n"
"            uint k = 32*b + j;\n"
"            float w = scale * (float)codes[k];\n"
"            acc += w * x[row+k];\n"
"        }\n"
"    }\n"
"    y[row+n] = acc;\n"
"    for (uint q = n; q < width; q += h) {\n"
"        uint idx = base + t*width + q;\n"
"        uint raw = as_uint(acc);\n"
"        kv[idx] = (ushort)(raw ^ (0xa500u + layer*131u + q*7u));\n"
"        kv[plane+idx] = (ushort)(raw ^ (0x5a3cu + position + t + q*13u));\n"
"    }\n"
"}\n"
"\n"
"__kernel void ikc_q4_k_forward(__global const uchar *packed,\n"
"                              __global const float *x, __global float *y,\n"
"                              __global ushort *kv, uint h, uint layer,\n"
"                              uint position, uint width, uint base, uint plane) {\n"
"    const uint n = get_global_id(0), t = get_global_id(1);\n"
"    const size_t row = (size_t)t * h;\n"
"    const uint blocks_per_row = h / 256u;\n"
"    const __global uchar *row_w = packed + (size_t)n * blocks_per_row * 144u;\n"
"    float acc = 0.0f;\n"
"    for (uint sb = 0; sb < blocks_per_row; ++sb) {\n"
"        const __global uchar *blk = row_w + sb * 144u;\n"
"        float d = decode_scale((uint)blk[0] | ((uint)blk[1] << 8));\n"
"        float dmin = decode_scale((uint)blk[2] | ((uint)blk[3] << 8));\n"
"        const __global uchar *sc = blk + 4;\n"
"        const __global uchar *qs = blk + 16;\n"
"        for (uint g = 0; g < 8u; ++g) {\n"
"            uint scale = g < 4u ? (sc[g] & 63u) : ((sc[g + 4u] & 15u) | ((sc[g - 4u] >> 6) << 4));\n"
"            uint mn = g < 4u ? (sc[g + 4u] & 63u) : ((sc[g + 4u] >> 4) | ((sc[g] >> 6) << 4));\n"
"            float a = d * (float)scale;\n"
"            float b = dmin * (float)mn;\n"
"            for (uint l = 0; l < 32u; ++l) {\n"
"                uint k = sb * 256u + g * 32u + l;\n"
"                uint q = (qs[(g / 2u) * 32u + l] >> (4u * (g & 1u))) & 15u;\n"
"                float w = a * (float)q - b;\n"
"                acc += w * x[row + k];\n"
"            }\n"
"        }\n"
"    }\n"
"    y[row + n] = acc;\n"
"    for (uint q = n; q < width; q += h) {\n"
"        uint idx = base + t*width + q;\n"
"        uint raw = as_uint(acc);\n"
"        kv[idx] = (ushort)(raw ^ (0xa500u + layer*131u + q*7u));\n"
"        kv[plane+idx] = (ushort)(raw ^ (0x5a3cu + position + t + q*13u));\n"
"    }\n"
"}\n"
"\n"
"static inline float decode_bf16(uint b) { return as_float(b << 16); }\n"
"\n"
"static inline ushort to_bf16_rne(float f) {\n"
"    uint u = as_uint(f);\n"
"    if (((u >> 23) & 255u) == 255u && (u & 0x7fffffu) != 0u)\n"
"        return (ushort)((u >> 16) | 0x0040u);\n"
"    u = u + 0x7fffu + ((u >> 16) & 1u);\n"
"    return (ushort)(u >> 16);\n"
"}\n"
"\n"
"static inline ushort to_fp16_rne(float f) {\n"
"    uint u = as_uint(f), sign = (u >> 16) & 0x8000u, ebits = (u >> 23) & 255u, mant = u & 0x7fffffu;\n"
"    int e;\n"
"    uint full, sig, rem;\n"
"    if (ebits == 255u) {\n"
"        if (mant == 0u) return (ushort)(sign | 0x7c00u);\n"
"        return (ushort)(sign | 0x7c00u | (mant >> 13) | 0x0200u);\n"
"    }\n"
"    if (ebits == 0u) return (ushort)sign;\n"
"    e = (int)ebits - 127;\n"
"    if (e > 15) return (ushort)(sign | 0x7c00u);\n"
"    full = 0x800000u | mant;\n"
"    if (e >= -14) {\n"
"        sig = full >> 13;\n"
"        rem = full & 0x1fffu;\n"
"        if (rem > 0x1000u || (rem == 0x1000u && (sig & 1u))) sig += 1u;\n"
"        if (sig >= 2048u) { sig = 1024u; e += 1; }\n"
"        if (e > 15) return (ushort)(sign | 0x7c00u);\n"
"        return (ushort)(sign | ((uint)(e + 15) << 10) | (sig & 0x3ffu));\n"
"    }\n"
"    if (e < -25) return (ushort)sign;\n"
"    {\n"
"        uint shift = (uint)(-e - 1), half_v;\n"
"        sig = full >> shift;\n"
"        rem = full & ((1u << shift) - 1u);\n"
"        half_v = 1u << (shift - 1u);\n"
"        if (rem > half_v || (rem == half_v && (sig & 1u))) sig += 1u;\n"
"        return (ushort)(sign | sig);\n"
"    }\n"
"}\n"
"\n"
"static inline float q6k_weight(const __global uchar *blk, uint col, float d) {\n"
"    uint half_blk = col >> 7u, sub = (col >> 5u) & 3u, l = col & 31u, is = l >> 4u;\n"
"    uint ql_base = 64u * half_blk + ((sub & 1u) ? (l + 32u) : l);\n"
"    uint qh_base = 128u + 32u * half_blk + l;\n"
"    uint q6;\n"
"    int scale, q;\n"
"    const __global char *sc = (const __global char *)(blk + 192u) + 8u * half_blk;\n"
"    if (sub == 0u) {\n"
"        q6 = ((uint)blk[ql_base] & 15u) | ((((uint)blk[qh_base]) >> 0u) & 3u) << 4u;\n"
"        scale = (int)sc[is + 0u];\n"
"    } else if (sub == 1u) {\n"
"        q6 = ((uint)blk[ql_base] & 15u) | ((((uint)blk[qh_base]) >> 2u) & 3u) << 4u;\n"
"        scale = (int)sc[is + 2u];\n"
"    } else if (sub == 2u) {\n"
"        q6 = ((uint)(blk[ql_base] >> 4u) & 15u) | ((((uint)blk[qh_base]) >> 4u) & 3u) << 4u;\n"
"        scale = (int)sc[is + 4u];\n"
"    } else {\n"
"        q6 = ((uint)(blk[ql_base] >> 4u) & 15u) | ((((uint)blk[qh_base]) >> 6u) & 3u) << 4u;\n"
"        scale = (int)sc[is + 6u];\n"
"    }\n"
"    q = (int)q6 - 32;\n"
"    return (d * (float)scale) * (float)q;\n"
"}\n"
"\n"
"__kernel void ikc_q6_k_forward(__global const uchar *packed,\n"
"                              __global const float *x, __global float *y,\n"
"                              __global ushort *kv, uint h, uint layer,\n"
"                              uint position, uint width, uint base, uint plane) {\n"
"    const uint n = get_global_id(0), t = get_global_id(1);\n"
"    const size_t row = (size_t)t * h;\n"
"    const uint blocks_per_row = h / 256u;\n"
"    const __global uchar *row_w = packed + (size_t)n * blocks_per_row * 210u;\n"
"    float acc = 0.0f;\n"
"    for (uint sb = 0; sb < blocks_per_row; ++sb) {\n"
"        const __global uchar *blk = row_w + (size_t)sb * 210u;\n"
"        float d = decode_scale((uint)blk[208] | ((uint)blk[209] << 8));\n"
"        for (uint j = 0; j < 256u; ++j) {\n"
"            uint k = sb * 256u + j;\n"
"            float w = q6k_weight(blk, j, d);\n"
"            acc += w * x[row + k];\n"
"        }\n"
"    }\n"
"    y[row + n] = acc;\n"
"    for (uint q = n; q < width; q += h) {\n"
"        uint idx = base + t*width + q;\n"
"        uint raw = as_uint(acc);\n"
"        kv[idx] = (ushort)(raw ^ (0xa500u + layer*131u + q*7u));\n"
"        kv[plane+idx] = (ushort)(raw ^ (0x5a3cu + position + t + q*13u));\n"
"    }\n"
"}\n"
"\n"
"__kernel void ikc_q4_k_matvec(__global const uchar *packed,\n"
"                             __global const float *x, __global float *y,\n"
"                             uint out_rows, uint in_cols, uint rows) {\n"
"    const uint idx = get_global_id(0);\n"
"    const uint total = rows * out_rows;\n"
"    uint r, sb, g, l;\n"
"    const uint blocks_per_row = in_cols / 256u;\n"
"    const __global uchar *row_w;\n"
"    const __global float *xr;\n"
"    float acc = 0.0f;\n"
"    if (idx >= total) return;\n"
"    r = idx / out_rows;\n"
"    row_w = packed + (size_t)(idx % out_rows) * blocks_per_row * 144u;\n"
"    xr = x + (size_t)r * in_cols;\n"
"    for (sb = 0u; sb < blocks_per_row; ++sb) {\n"
"        const __global uchar *blk = row_w + (size_t)sb * 144u;\n"
"        float d = decode_scale((uint)blk[0] | ((uint)blk[1] << 8));\n"
"        float dmin = decode_scale((uint)blk[2] | ((uint)blk[3] << 8));\n"
"        const __global uchar *sc = blk + 4u;\n"
"        const __global uchar *qs = blk + 16u;\n"
"        for (g = 0u; g < 8u; ++g) {\n"
"            uint scale = g < 4u ? (sc[g] & 63u) : ((sc[g + 4u] & 15u) | ((sc[g - 4u] >> 6u) << 4u));\n"
"            uint mn = g < 4u ? (sc[g + 4u] & 63u) : ((sc[g + 4u] >> 4u) | ((sc[g] >> 6u) << 4u));\n"
"            float a = d * (float)scale, b = dmin * (float)mn;\n"
"            for (l = 0u; l < 32u; ++l) {\n"
"                uint k = sb * 256u + g * 32u + l;\n"
"                uint q = (qs[(g / 2u) * 32u + l] >> (4u * (g & 1u))) & 15u;\n"
"                float w = a * (float)q - b;\n"
"                acc += w * xr[k];\n"
"            }\n"
"        }\n"
"    }\n"
"    y[idx] = acc;\n"
"}\n"
"\n"
"__kernel void ikc_q6_k_matvec(__global const uchar *packed,\n"
"                             __global const float *x, __global float *y,\n"
"                             uint out_rows, uint in_cols, uint rows) {\n"
"    const uint idx = get_global_id(0);\n"
"    const uint total = rows * out_rows;\n"
"    uint r, sb;\n"
"    const uint blocks_per_row = in_cols / 256u;\n"
"    const __global uchar *row_w;\n"
"    const __global float *xr;\n"
"    float acc = 0.0f;\n"
"    if (idx >= total) return;\n"
"    r = idx / out_rows;\n"
"    row_w = packed + (size_t)(idx % out_rows) * blocks_per_row * 210u;\n"
"    xr = x + (size_t)r * in_cols;\n"
"    for (sb = 0u; sb < blocks_per_row; ++sb) {\n"
"        const __global uchar *blk = row_w + (size_t)sb * 210u;\n"
"        float d = decode_scale((uint)blk[208] | ((uint)blk[209] << 8));\n"
"        for (uint j = 0u; j < 256u; ++j) {\n"
"            uint k = sb * 256u + j;\n"
"            acc += q6k_weight(blk, j, d) * xr[k];\n"
"        }\n"
"    }\n"
"    y[idx] = acc;\n"
"}\n"
"\n"
"IKC_SG16 __kernel void ikc_tf_rmsnorm(__global const float *x, __global const float *w,\n"
"                                     __global float *out, uint h, uint rows) {\n"
"#ifdef IKC_HAVE_INTEL_SUBGROUPS\n"
"    __local float lsum[4];\n"
"#else\n"
"    __local float lsum[64];\n"
"#endif\n"
"    uint r = get_global_id(1), lid = get_local_id(0), k;\n"
"    if (r >= rows) return;\n"
"    {\n"
"        float ms = 0.0f, inv;\n"
"        for (k = lid; k < h; k += 64u) { float v = x[(size_t)r * h + k]; ms += v * v; }\n"
"#ifdef IKC_HAVE_INTEL_SUBGROUPS\n"
"        { float part = sub_group_reduce_add(ms);\n"
"          if ((lid & 15u) == 0u) lsum[lid >> 4u] = part; }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        ms = (lsum[0] + lsum[1]) + (lsum[2] + lsum[3]);\n"
"#else\n"
"        lsum[lid] = ms;\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        for (uint s = 32u; s > 0u; s >>= 1u) {\n"
"            if (lid < s) lsum[lid] += lsum[lid + s];\n"
"            barrier(CLK_LOCAL_MEM_FENCE);\n"
"        }\n"
"        ms = lsum[0];\n"
"#endif\n"
"        ms = ms / (float)h;\n"
"        inv = 1.0f / sqrt(ms + 1e-5f);\n"
"        for (k = lid; k < h; k += 64u)\n"
"            out[(size_t)r * h + k] = (x[(size_t)r * h + k] * inv) * w[k];\n"
"    }\n"
"}\n"
"\n"
"__kernel void ikc_tf_rope(__global float *buf, uint stride, uint heads,\n"
"                         uint head_dim, uint rows, ulong position) {\n"
"    uint pairs_per_row = heads * (head_dim / 2u);\n"
"    uint idx = get_global_id(0);\n"
"    uint r, rem, half_hd, i, head;\n"
"    size_t off;\n"
"    float freq, ang, cs, sn, q0, q1;\n"
"    if (idx >= rows * pairs_per_row) return;\n"
"    r = idx / pairs_per_row;\n"
"    rem = idx % pairs_per_row;\n"
"    half_hd = head_dim / 2u;\n"
"    i = rem % half_hd;\n"
"    head = rem / half_hd;\n"
"    off = (size_t)r * (size_t)stride + (size_t)head * (size_t)head_dim + (size_t)(2u * i);\n"
"    freq = 1.0f / pow(10000.0f, (float)(2u * i) / (float)head_dim);\n"
"    ang = (float)(position + (ulong)r) * freq;\n"
"    cs = cos(ang); sn = sin(ang);\n"
"    q0 = buf[off]; q1 = buf[off + 1u];\n"
"    buf[off] = q0 * cs - q1 * sn;\n"
"    buf[off + 1u] = q0 * sn + q1 * cs;\n"
"}\n"
"\n"
"__kernel void ikc_tf_kv_store(__global const float *k, __global const float *v,\n"
"                             __global ushort *pool, uint kv_dim, uint rows,\n"
"                             uint kv_tokens, ulong position, uint slot,\n"
"                             ulong layer_off, ulong k_total_elems, uint is_fp16) {\n"
"    uint idx = get_global_id(0);\n"
"    ulong tok;\n"
"    uint r;\n"
"    float kf, vf;\n"
"    if (idx >= rows * kv_dim) return;\n"
"    r = idx / kv_dim;\n"
"    tok = layer_off + ((ulong)slot * (ulong)kv_tokens + position + (ulong)r) * (ulong)kv_dim + (ulong)(idx % kv_dim);\n"
"    if (tok >= k_total_elems) return;\n"
"    kf = k[idx]; vf = v[idx];\n"
"    pool[(size_t)tok] = is_fp16 ? (ushort)to_fp16_rne(kf) : (ushort)to_bf16_rne(kf);\n"
"    pool[(size_t)(k_total_elems + tok)] = is_fp16 ? (ushort)to_fp16_rne(vf) : (ushort)to_bf16_rne(vf);\n"
"}\n"
"\n"
"#define IKC_GQA_QLOAD(C) q##C = ((uint)(C) < n_chunks && (size_t)(C) * 64u + (size_t)lid < (size_t)head_dim) ? qp[(size_t)(C) * 64u + lid] : 0.0f\n"
"#define IKC_GQA_KACC(C) if ((uint)(C) < n_chunks && (size_t)(C) * 64u + (size_t)lid < (size_t)head_dim) { \\\n"
"    ushort kb_ = kv[off + (size_t)(C) * 64u + (size_t)lid]; \\\n"
"    float kf_ = is_fp16 ? decode_scale(kb_) : decode_bf16((uint)kb_); \\\n"
"    dot += q##C * kf_; }\n"
"#define IKC_GQA_VACC(C) if ((uint)(C) < n_chunks && (size_t)(C) * 64u + (size_t)lid < (size_t)head_dim) { \\\n"
"    ushort vb_ = kv[off + ktot + (size_t)(C) * 64u + (size_t)lid]; \\\n"
"    float vf_ = is_fp16 ? decode_scale(vb_) : decode_bf16((uint)vb_); \\\n"
"    a##C = a##C * alpha + beta * vf_; }\n"
"#define IKC_GQA_STORE(C) if ((uint)(C) < n_chunks && (size_t)(C) * 64u + (size_t)lid < (size_t)head_dim) \\\n"
"    attn[(size_t)idx * head_dim + (size_t)(C) * 64u + lid] = a##C / l_sum\n"
"IKC_SG16 __kernel void ikc_tf_gqa(__global const float *q, __global const ushort *kv,\n"
"                                 __global float *attn, uint h, uint head_dim, uint kv_heads,\n"
"                                 uint rows, ulong position, uint slot, uint kv_tokens,\n"
"                                 uint kv_dim, ulong layer_off, ulong k_total_elems, uint is_fp16) {\n"
"#ifdef IKC_HAVE_INTEL_SUBGROUPS\n"
"    __local float s_sg[2][4];\n"
"#else\n"
"    __local float lsum[2][64];\n"
"#endif\n"
"    uint idx = get_global_id(1), lid = get_local_id(0), n_heads = h / head_dim, r, head, kvh;\n"
"    uint gqa_group, n_chunks = (head_dim + 63u) >> 6u, buf = 0u;\n"
"    ulong max_t, t, ktot = k_total_elems;\n"
"    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f, q4 = 0.0f, q5 = 0.0f, q6 = 0.0f, q7 = 0.0f;\n"
"    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;\n"
"    float m, l_sum, scale, neg_inf;\n"
"    if (idx >= rows * n_heads) return;\n"
"    r = idx / n_heads; head = idx % n_heads;\n"
"    gqa_group = n_heads / kv_heads;\n"
"    kvh = head / gqa_group;\n"
"    max_t = position + (ulong)r;\n"
"    scale = 1.0f / sqrt((float)head_dim);\n"
"    neg_inf = as_float(0xff800000u);\n"
"    m = neg_inf; l_sum = 0.0f;\n"
"    {\n"
"        const __global float *qp = q + (size_t)r * (size_t)h + (size_t)head * (size_t)head_dim;\n"
"        IKC_GQA_QLOAD(0); IKC_GQA_QLOAD(1); IKC_GQA_QLOAD(2); IKC_GQA_QLOAD(3);\n"
"        IKC_GQA_QLOAD(4); IKC_GQA_QLOAD(5); IKC_GQA_QLOAD(6); IKC_GQA_QLOAD(7);\n"
"    }\n"
"    for (t = 0ul; t <= max_t; ++t) {\n"
"        size_t off = (size_t)(layer_off + ((ulong)slot * (ulong)kv_tokens + t) * (ulong)kv_dim + (ulong)kvh * (ulong)head_dim);\n"
"        float dot = 0.0f, score, m_new, alpha, beta;\n"
"        IKC_GQA_KACC(0); IKC_GQA_KACC(1); IKC_GQA_KACC(2); IKC_GQA_KACC(3);\n"
"        IKC_GQA_KACC(4); IKC_GQA_KACC(5); IKC_GQA_KACC(6); IKC_GQA_KACC(7);\n"
"#ifdef IKC_HAVE_INTEL_SUBGROUPS\n"
"        { float part = sub_group_reduce_add(dot);\n"
"          if ((lid & 15u) == 0u) s_sg[buf][lid >> 4u] = part; }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        dot = (s_sg[buf][0] + s_sg[buf][1]) + (s_sg[buf][2] + s_sg[buf][3]);\n"
"#else\n"
"        lsum[buf][lid] = dot;\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        { float dsum = 0.0f;\n"
"          for (uint i = 0u; i < 64u; ++i) dsum += lsum[buf][i];\n"
"          dot = dsum; }\n"
"#endif\n"
"        score = dot * scale;\n"
"        m_new = score > m ? score : m;\n"
"        alpha = isinf(m) ? 0.0f : exp(m - m_new);\n"
"        beta = exp(score - m_new);\n"
"        IKC_GQA_VACC(0); IKC_GQA_VACC(1); IKC_GQA_VACC(2); IKC_GQA_VACC(3);\n"
"        IKC_GQA_VACC(4); IKC_GQA_VACC(5); IKC_GQA_VACC(6); IKC_GQA_VACC(7);\n"
"        l_sum = l_sum * alpha + beta;\n"
"        m = m_new;\n"
"        buf ^= 1u;\n"
"    }\n"
"    IKC_GQA_STORE(0); IKC_GQA_STORE(1); IKC_GQA_STORE(2); IKC_GQA_STORE(3);\n"
"    IKC_GQA_STORE(4); IKC_GQA_STORE(5); IKC_GQA_STORE(6); IKC_GQA_STORE(7);\n"
"}\n"
"#undef IKC_GQA_QLOAD\n"
"#undef IKC_GQA_KACC\n"
"#undef IKC_GQA_VACC\n"
"#undef IKC_GQA_STORE\n"
"\n"
"__kernel void ikc_tf_swiglu(__global float *gate, __global const float *up, uint count) {\n"
"    uint i = get_global_id(0);\n"
"    float g;\n"
"    if (i >= count) return;\n"
"    g = gate[i];\n"
"    gate[i] = (g / (1.0f + exp(-g))) * up[i];\n"
"}\n"
"\n"
"__kernel void ikc_tf_residual_add(__global float *x, __global const float *delta, uint count) {\n"
"    uint i = get_global_id(0);\n"
"    if (i >= count) return;\n"
"    x[i] = x[i] + delta[i];\n"
"}\n"
"\n"
/* 16-lane coalesced per-superblock partial dot products (never cast blk to uint*). */
"static inline float q8_0_lane_sb(const __global uchar *blk, const __global float *xp, uint lane) {\n"
"    const __global char *qs = (const __global char *)(blk + 2u);\n"
"    float d = decode_scale((uint)blk[0] | ((uint)blk[1] << 8));\n"
"    float w0 = d * (float)qs[lane];\n"
"    float w1 = d * (float)qs[lane + 16u];\n"
"    return w0 * xp[lane] + w1 * xp[lane + 16u];\n"
"}\n"
"\n"
"static inline float q5_0_lane_sb(const __global uchar *blk, const __global float *xp, uint lane) {\n"
"    float d = decode_scale((uint)blk[0] | ((uint)blk[1] << 8));\n"
"    uint qh = (uint)blk[2] | ((uint)blk[3] << 8) | ((uint)blk[4] << 16) | ((uint)blk[5] << 24);\n"
"    uint qb = blk[6u + lane];\n"
"    uint xh0 = ((qh >> lane) & 1u) << 4u;\n"
"    uint xh1 = ((qh >> (lane + 16u)) & 1u) << 4u;\n"
"    float w0 = d * (float)((int)((qb & 15u) | xh0) - 16);\n"
"    float w1 = d * (float)((int)((qb >> 4u) | xh1) - 16);\n"
"    return w0 * xp[lane] + w1 * xp[lane + 16u];\n"
"}\n"
"\n"
"static inline float q5_1_lane_sb(const __global uchar *blk, const __global float *xp, uint lane) {\n"
"    float d = decode_scale((uint)blk[0] | ((uint)blk[1] << 8));\n"
"    float m = decode_scale((uint)blk[2] | ((uint)blk[3] << 8));\n"
"    uint qh = (uint)blk[4] | ((uint)blk[5] << 8) | ((uint)blk[6] << 16) | ((uint)blk[7] << 24);\n"
"    uint qb = blk[8u + lane];\n"
"    uint xh0 = ((qh >> lane) & 1u) << 4u;\n"
"    uint xh1 = ((qh >> (lane + 16u)) & 1u) << 4u;\n"
"    float w0 = d * (float)((qb & 15u) | xh0) + m;\n"
"    float w1 = d * (float)((qb >> 4u) | xh1) + m;\n"
"    return w0 * xp[lane] + w1 * xp[lane + 16u];\n"
"}\n"
"\n"
"static inline float q4_k_lane_sb(const __global uchar *blk, const __global float *xp, uint lane) {\n"
"    float d = decode_scale((uint)blk[0] | ((uint)blk[1] << 8));\n"
"    float dmin = decode_scale((uint)blk[2] | ((uint)blk[3] << 8));\n"
"    const __global uchar *sc = blk + 4u;\n"
"    const __global uchar *qp = blk + 16u + lane;\n"
"    float acc = 0.0f;\n"
"    for (uint p = 0u; p < 4u; ++p) {\n"
"        uint g0 = 2u * p, g1 = g0 + 1u;\n"
"        uint qa = qp[p * 32u], qb = qp[p * 32u + 16u];\n"
"        uint s0 = g0 < 4u ? (sc[g0] & 63u) : ((sc[g0 + 4u] & 15u) | ((sc[g0 - 4u] >> 6u) << 4u));\n"
"        uint m0 = g0 < 4u ? (sc[g0 + 4u] & 63u) : ((sc[g0 + 4u] >> 4u) | ((sc[g0] >> 6u) << 4u));\n"
"        uint s1 = g1 < 4u ? (sc[g1] & 63u) : ((sc[g1 + 4u] & 15u) | ((sc[g1 - 4u] >> 6u) << 4u));\n"
"        uint m1 = g1 < 4u ? (sc[g1 + 4u] & 63u) : ((sc[g1 + 4u] >> 4u) | ((sc[g1] >> 6u) << 4u));\n"
"        float a0 = d * (float)s0, b0 = dmin * (float)m0;\n"
"        float a1 = d * (float)s1, b1 = dmin * (float)m1;\n"
"        uint k0 = p * 64u + lane, k1 = k0 + 32u;\n"
"        acc += (a0 * (float)(qa & 15u) - b0) * xp[k0];\n"
"        acc += (a1 * (float)(qa >> 4u) - b1) * xp[k1];\n"
"        acc += (a0 * (float)(qb & 15u) - b0) * xp[k0 + 16u];\n"
"        acc += (a1 * (float)(qb >> 4u) - b1) * xp[k1 + 16u];\n"
"    }\n"
"    return acc;\n"
"}\n"
"\n"
"static inline float q6_k_lane_sb(const __global uchar *blk, const __global float *xp, uint lane) {\n"
"    float d = decode_scale((uint)blk[208] | ((uint)blk[209] << 8));\n"
"    const __global char *sc = (const __global char *)(blk + 192u);\n"
"    float acc = 0.0f;\n"
"    for (uint hb = 0u; hb < 2u; ++hb) {\n"
"        for (uint is = 0u; is < 2u; ++is) {\n"
"            uint l16 = is * 16u + lane;\n"
"            uint ql0 = blk[64u * hb + l16];\n"
"            uint ql1 = blk[64u * hb + 32u + l16];\n"
"            uint qh0 = blk[128u + 32u * hb + l16];\n"
"            const __global char *sch = sc + 8u * hb + is;\n"
"            uint cb = hb * 128u + is * 16u + lane;\n"
"            float d0 = d * (float)sch[0], d1 = d * (float)sch[2];\n"
"            float d2 = d * (float)sch[4], d3 = d * (float)sch[6];\n"
"            int q0 = (int)((ql0 & 15u) | (((qh0 >> 0u) & 3u) << 4u)) - 32;\n"
"            int q1 = (int)((ql1 & 15u) | (((qh0 >> 2u) & 3u) << 4u)) - 32;\n"
"            int q2 = (int)(((ql0 >> 4u) & 15u) | (((qh0 >> 4u) & 3u) << 4u)) - 32;\n"
"            int q3 = (int)(((ql1 >> 4u) & 15u) | (((qh0 >> 6u) & 3u) << 4u)) - 32;\n"
"            acc += (d0 * (float)q0) * xp[cb];\n"
"            acc += (d1 * (float)q1) * xp[cb + 32u];\n"
"            acc += (d2 * (float)q2) * xp[cb + 64u];\n"
"            acc += (d3 * (float)q3) * xp[cb + 96u];\n"
"        }\n"
"    }\n"
"    return acc;\n"
"}\n"
"\n"
"#ifdef IKC_HAVE_WAVE32_LDS\n"
/* Pure OpenCL 1.2 wave32 LDS path (avoids buggy sub_group_reduce_add on AMD-APP 3661.0 gfx1200). */
"static inline float q8_0_row_lane32(const __global uchar *row_w, const __global float *xr,\n"
"                                    uint nb, uint lane) {\n"
"    float acc = 0.0f;\n"
"    uint b_grp = nb >> 2u;\n"
"    for (uint bg = 0u; bg < b_grp; ++bg) {\n"
"        uint sb = (bg << 2u) + (lane >> 3u);\n"
"        uint qidx = (lane & 7u) << 2u;\n"
"        const __global uchar *blk = row_w + (size_t)sb * 34u;\n"
"        float d = vload_half(0, (const __global half *)blk);\n"
"        char4 qv = vload4(0, (const __global char *)(blk + 2u + qidx));\n"
"        float4 xv = vload4(0, xr + sb * 32u + qidx);\n"
"        float dot = (float)qv.x * xv.x + (float)qv.y * xv.y +\n"
"                    (float)qv.z * xv.z + (float)qv.w * xv.w;\n"
"        acc += d * dot;\n"
"    }\n"
"    for (uint sb = b_grp << 2u; sb < nb; ++sb) {\n"
"        const __global uchar *blk = row_w + (size_t)sb * 34u;\n"
"        float d = vload_half(0, (const __global half *)blk);\n"
"        acc += (d * (float)((const __global char *)(blk + 2u))[lane]) * xr[sb * 32u + lane];\n"
"    }\n"
"    return acc;\n"
"}\n"
"\n"
"static inline float q4_k_lane16_half(const __global uchar *blk, const __global float *xp,\n"
"                                     uint l16) {\n"
"    const __global uchar *sc = blk + 4u;\n"
"    float d = vload_half(0, (const __global half *)blk);\n"
"    float dmin = vload_half(0, (const __global half *)(blk + 2u));\n"
"    float acc = 0.0f;\n"
"    for (uint p = 0u; p < 4u; ++p) {\n"
"        uint g0 = 2u * p, g1 = g0 + 1u;\n"
"        uint qa = blk[16u + p * 32u + l16];\n"
"        uint qb = blk[16u + p * 32u + l16 + 16u];\n"
"        uint s0 = g0 < 4u ? (sc[g0] & 63u) : ((sc[g0 + 4u] & 15u) | ((sc[g0 - 4u] >> 6u) << 4u));\n"
"        uint m0 = g0 < 4u ? (sc[g0 + 4u] & 63u) : ((sc[g0 + 4u] >> 4u) | ((sc[g0] >> 6u) << 4u));\n"
"        uint s1 = g1 < 4u ? (sc[g1] & 63u) : ((sc[g1 + 4u] & 15u) | ((sc[g1 - 4u] >> 6u) << 4u));\n"
"        uint m1 = g1 < 4u ? (sc[g1 + 4u] & 63u) : ((sc[g1 + 4u] >> 4u) | ((sc[g1] >> 6u) << 4u));\n"
"        float a0 = d * (float)s0, b0 = dmin * (float)m0;\n"
"        float a1 = d * (float)s1, b1 = dmin * (float)m1;\n"
"        uint k0 = p * 64u + l16;\n"
"        acc += (a0 * (float)(qa & 15u) - b0) * xp[k0];\n"
"        acc += (a1 * (float)(qa >> 4u) - b1) * xp[k0 + 32u];\n"
"        acc += (a0 * (float)(qb & 15u) - b0) * xp[k0 + 16u];\n"
"        acc += (a1 * (float)(qb >> 4u) - b1) * xp[k0 + 48u];\n"
"    }\n"
"    return acc;\n"
"}\n"
"\n"
"static inline float q4_k_row_lane16_lds(const __global uchar *row_w, const __global float *xr,\n"
"                                        uint nb, uint l16) {\n"
"    float acc = 0.0f;\n"
"    for (uint sb = 0u; sb < nb; ++sb)\n"
"        acc += q4_k_lane16_half(row_w + (size_t)sb * 144u, xr + (size_t)sb * 256u, l16);\n"
"    return acc;\n"
"}\n"
"\n"
"static inline float q4_k_row_lane32(const __global uchar *row_w, const __global float *xr,\n"
"                                    uint nb, uint lane) {\n"
"    const uint half_w = lane >> 4u, l16 = lane & 15u;\n"
"    float acc = 0.0f;\n"
"    for (uint sb = half_w; sb < nb; sb += 2u)\n"
"        acc += q4_k_lane16_half(row_w + (size_t)sb * 144u, xr + (size_t)sb * 256u, l16);\n"
"    return acc;\n"
"}\n"
"\n"
"static inline float q6_k_row_lane32(const __global uchar *row_w, const __global float *xr,\n"
"                                    uint nb, uint lane) {\n"
"    const uint is = lane >> 4u;\n"
"    float acc = 0.0f;\n"
"    for (uint sb = 0u; sb < nb; ++sb) {\n"
"        const __global uchar *blk = row_w + (size_t)sb * 210u;\n"
"        float d = vload_half(0, (const __global half *)(blk + 208u));\n"
"        const __global char *sc = (const __global char *)(blk + 192u);\n"
"        const __global float *xp = xr + (size_t)sb * 256u;\n"
"        for (uint hb = 0u; hb < 2u; ++hb) {\n"
"            uint ql0 = blk[64u * hb + lane];\n"
"            uint ql1 = blk[64u * hb + 32u + lane];\n"
"            uint qh0 = blk[128u + 32u * hb + lane];\n"
"            const __global char *sch = sc + 8u * hb + is;\n"
"            uint cb = hb * 128u + lane;\n"
"            float d0 = d * (float)sch[0], d1 = d * (float)sch[2];\n"
"            float d2 = d * (float)sch[4], d3 = d * (float)sch[6];\n"
"            int q0 = (int)((ql0 & 15u) | (((qh0 >> 0u) & 3u) << 4u)) - 32;\n"
"            int q1 = (int)((ql1 & 15u) | (((qh0 >> 2u) & 3u) << 4u)) - 32;\n"
"            int q2 = (int)(((ql0 >> 4u) & 15u) | (((qh0 >> 4u) & 3u) << 4u)) - 32;\n"
"            int q3 = (int)(((ql1 >> 4u) & 15u) | (((qh0 >> 6u) & 3u) << 4u)) - 32;\n"
"            acc += (d0 * (float)q0) * xp[cb];\n"
"            acc += (d1 * (float)q1) * xp[cb + 32u];\n"
"            acc += (d2 * (float)q2) * xp[cb + 64u];\n"
"            acc += (d3 * (float)q3) * xp[cb + 96u];\n"
"        }\n"
"    }\n"
"    return acc;\n"
"}\n"
"#endif\n"
"\n"
/* 4 rows/WG x 16 lanes/row intra-block parallel matvecs: local = {16, 4}. */
"IKC_SG16 __kernel void ikc_real_matvec_q8_0(__global const uchar *packed,\n"
"                                  __global const float *x, __global float *y,\n"
"                                  uint out_rows, uint in_cols, uint rows) {\n"
"#ifdef IKC_HAVE_WAVE32_LDS\n"
"    __local float lsum[2][32];\n"
"    const uint lid = get_local_id(0), w = lid >> 5u, lane = lid & 31u;\n"
"    const uint n = get_group_id(0) * 2u + w, r = get_group_id(1);\n"
"    const uint blocks_per_row = in_cols / 32u;\n"
"    float acc = 0.0f;\n"
"    (void)rows;\n"
"    if (n < out_rows) {\n"
"        const __global uchar *row_w = packed + (size_t)n * (size_t)blocks_per_row * 34u;\n"
"        const __global float *xr = x + (size_t)r * in_cols;\n"
"        acc = q8_0_row_lane32(row_w, xr, blocks_per_row, lane);\n"
"    }\n"
"    lsum[w][lane] = acc;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (lane == 0u && n < out_rows) {\n"
"        float s = 0.0f;\n"
"        for (uint i = 0u; i < 32u; ++i) s += lsum[w][i];\n"
"        y[(size_t)r * out_rows + n] = s;\n"
"    }\n"
"#else\n"
"#ifndef IKC_HAVE_INTEL_SUBGROUPS\n"
"    __local float lsum[4][16];\n"
"#endif\n"
"    const uint lane = get_local_id(0), ly = get_local_id(1), wg = get_group_id(1);\n"
"    const uint n_tiles = (out_rows + 3u) >> 2u;\n"
"    const uint r = wg / n_tiles, n = (wg % n_tiles) * 4u + ly;\n"
"    const uint blocks_per_row = in_cols / 32u;\n"
"    float acc = 0.0f;\n"
"    (void)rows;\n"
"#ifdef IKC_HAVE_INTEL_SUBGROUPS\n"
"    if (n >= out_rows) return;\n"
"    {\n"
"        const __global uchar *row_w = packed + (size_t)n * (size_t)blocks_per_row * 34u;\n"
"        const __global float *xr = x + (size_t)r * in_cols;\n"
"        for (uint sb = 0u; sb < blocks_per_row; ++sb)\n"
"            acc += q8_0_lane_sb(row_w + (size_t)sb * 34u, xr + sb * 32u, lane);\n"
"        acc = sub_group_reduce_add(acc);\n"
"        if (lane == 0u) y[(size_t)r * out_rows + n] = acc;\n"
"    }\n"
"#else\n"
"    if (n < out_rows) {\n"
"        const __global uchar *row_w = packed + (size_t)n * (size_t)blocks_per_row * 34u;\n"
"        const __global float *xr = x + (size_t)r * in_cols;\n"
"        for (uint sb = 0u; sb < blocks_per_row; ++sb)\n"
"            acc += q8_0_lane_sb(row_w + (size_t)sb * 34u, xr + sb * 32u, lane);\n"
"    }\n"
"    lsum[ly][lane] = acc;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (lane == 0u && n < out_rows) {\n"
"        float s = 0.0f;\n"
"        for (uint i = 0u; i < 16u; ++i) s += lsum[ly][i];\n"
"        y[(size_t)r * out_rows + n] = s;\n"
"    }\n"
"#endif\n"
"#endif\n"
"}\n"
"\n"
"IKC_SG16 __kernel void ikc_real_matvec_q5_0(__global const uchar *packed,\n"
"                                            __global const float *x, __global float *y,\n"
"                                            uint out_rows, uint in_cols, uint rows) {\n"
"#ifndef IKC_HAVE_INTEL_SUBGROUPS\n"
"    __local float lsum[4][16];\n"
"#endif\n"
"    const uint lane = get_local_id(0), ly = get_local_id(1), wg = get_group_id(1);\n"
"    const uint n_tiles = (out_rows + 3u) >> 2u;\n"
"    const uint r = wg / n_tiles, n = (wg % n_tiles) * 4u + ly;\n"
"    const uint blocks_per_row = in_cols / 32u;\n"
"    float acc = 0.0f;\n"
"    (void)rows;\n"
"#ifdef IKC_HAVE_INTEL_SUBGROUPS\n"
"    if (n >= out_rows) return;\n"
"    {\n"
"        const __global uchar *row_w = packed + (size_t)n * (size_t)blocks_per_row * 22u;\n"
"        const __global float *xr = x + (size_t)r * in_cols;\n"
"        for (uint sb = 0u; sb < blocks_per_row; ++sb)\n"
"            acc += q5_0_lane_sb(row_w + (size_t)sb * 22u, xr + sb * 32u, lane);\n"
"        acc = sub_group_reduce_add(acc);\n"
"        if (lane == 0u) y[(size_t)r * out_rows + n] = acc;\n"
"    }\n"
"#else\n"
"    if (n < out_rows) {\n"
"        const __global uchar *row_w = packed + (size_t)n * (size_t)blocks_per_row * 22u;\n"
"        const __global float *xr = x + (size_t)r * in_cols;\n"
"        for (uint sb = 0u; sb < blocks_per_row; ++sb)\n"
"            acc += q5_0_lane_sb(row_w + (size_t)sb * 22u, xr + sb * 32u, lane);\n"
"    }\n"
"    lsum[ly][lane] = acc;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (lane == 0u && n < out_rows) {\n"
"        float s = 0.0f;\n"
"        for (uint i = 0u; i < 16u; ++i) s += lsum[ly][i];\n"
"        y[(size_t)r * out_rows + n] = s;\n"
"    }\n"
"#endif\n"
"}\n"
"\n"
"IKC_SG16 __kernel void ikc_real_matvec_q5_1(__global const uchar *packed,\n"
"                                            __global const float *x, __global float *y,\n"
"                                            uint out_rows, uint in_cols, uint rows) {\n"
"#ifndef IKC_HAVE_INTEL_SUBGROUPS\n"
"    __local float lsum[4][16];\n"
"#endif\n"
"    const uint lane = get_local_id(0), ly = get_local_id(1), wg = get_group_id(1);\n"
"    const uint n_tiles = (out_rows + 3u) >> 2u;\n"
"    const uint r = wg / n_tiles, n = (wg % n_tiles) * 4u + ly;\n"
"    const uint blocks_per_row = in_cols / 32u;\n"
"    float acc = 0.0f;\n"
"    (void)rows;\n"
"#ifdef IKC_HAVE_INTEL_SUBGROUPS\n"
"    if (n >= out_rows) return;\n"
"    {\n"
"        const __global uchar *row_w = packed + (size_t)n * (size_t)blocks_per_row * 24u;\n"
"        const __global float *xr = x + (size_t)r * in_cols;\n"
"        for (uint sb = 0u; sb < blocks_per_row; ++sb)\n"
"            acc += q5_1_lane_sb(row_w + (size_t)sb * 24u, xr + sb * 32u, lane);\n"
"        acc = sub_group_reduce_add(acc);\n"
"        if (lane == 0u) y[(size_t)r * out_rows + n] = acc;\n"
"    }\n"
"#else\n"
"    if (n < out_rows) {\n"
"        const __global uchar *row_w = packed + (size_t)n * (size_t)blocks_per_row * 24u;\n"
"        const __global float *xr = x + (size_t)r * in_cols;\n"
"        for (uint sb = 0u; sb < blocks_per_row; ++sb)\n"
"            acc += q5_1_lane_sb(row_w + (size_t)sb * 24u, xr + sb * 32u, lane);\n"
"    }\n"
"    lsum[ly][lane] = acc;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (lane == 0u && n < out_rows) {\n"
"        float s = 0.0f;\n"
"        for (uint i = 0u; i < 16u; ++i) s += lsum[ly][i];\n"
"        y[(size_t)r * out_rows + n] = s;\n"
"    }\n"
"#endif\n"
"}\n"
"\n"
"IKC_SG16 __kernel void ikc_real_matvec_q4_k(__global const uchar *packed,\n"
"                                            __global const float *x, __global float *y,\n"
"                                            uint out_rows, uint in_cols, uint rows) {\n"
"#ifdef IKC_HAVE_WAVE32_LDS\n"
"    __local float lsum[2][32];\n"
"    const uint lid = get_local_id(0), w = lid >> 5u, lane = lid & 31u;\n"
"    const uint n = get_group_id(0) * 2u + w, r = get_group_id(1);\n"
"    const uint blocks_per_row = in_cols / 256u;\n"
"    float acc = 0.0f;\n"
"    (void)rows;\n"
"    if (n < out_rows) {\n"
"        const __global uchar *row_w = packed + (size_t)n * (size_t)blocks_per_row * 144u;\n"
"        const __global float *xr = x + (size_t)r * in_cols;\n"
"        acc = q4_k_row_lane32(row_w, xr, blocks_per_row, lane);\n"
"    }\n"
"    lsum[w][lane] = acc;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (lane == 0u && n < out_rows) {\n"
"        float s = 0.0f;\n"
"        for (uint i = 0u; i < 32u; ++i) s += lsum[w][i];\n"
"        y[(size_t)r * out_rows + n] = s;\n"
"    }\n"
"#else\n"
"#ifndef IKC_HAVE_INTEL_SUBGROUPS\n"
"    __local float lsum[4][16];\n"
"#endif\n"
"    const uint lane = get_local_id(0), ly = get_local_id(1), wg = get_group_id(1);\n"
"    const uint n_tiles = (out_rows + 3u) >> 2u;\n"
"    const uint r = wg / n_tiles, n = (wg % n_tiles) * 4u + ly;\n"
"    const uint blocks_per_row = in_cols / 256u;\n"
"    float acc = 0.0f;\n"
"    (void)rows;\n"
"#ifdef IKC_HAVE_INTEL_SUBGROUPS\n"
"    if (n >= out_rows) return;\n"
"    {\n"
"        const __global uchar *row_w = packed + (size_t)n * (size_t)blocks_per_row * 144u;\n"
"        const __global float *xr = x + (size_t)r * in_cols;\n"
"        for (uint sb = 0u; sb < blocks_per_row; ++sb)\n"
"            acc += q4_k_lane_sb(row_w + (size_t)sb * 144u, xr + sb * 256u, lane);\n"
"        acc = sub_group_reduce_add(acc);\n"
"        if (lane == 0u) y[(size_t)r * out_rows + n] = acc;\n"
"    }\n"
"#else\n"
"    if (n < out_rows) {\n"
"        const __global uchar *row_w = packed + (size_t)n * (size_t)blocks_per_row * 144u;\n"
"        const __global float *xr = x + (size_t)r * in_cols;\n"
"        for (uint sb = 0u; sb < blocks_per_row; ++sb)\n"
"            acc += q4_k_lane_sb(row_w + (size_t)sb * 144u, xr + sb * 256u, lane);\n"
"    }\n"
"    lsum[ly][lane] = acc;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (lane == 0u && n < out_rows) {\n"
"        float s = 0.0f;\n"
"        for (uint i = 0u; i < 16u; ++i) s += lsum[ly][i];\n"
"        y[(size_t)r * out_rows + n] = s;\n"
"    }\n"
"#endif\n"
"#endif\n"
"}\n"
"\n"
"IKC_SG16 __kernel void ikc_real_matvec_q6_k(__global const uchar *packed,\n"
"                                            __global const float *x, __global float *y,\n"
"                                            uint out_rows, uint in_cols, uint rows) {\n"
"#ifdef IKC_HAVE_WAVE32_LDS\n"
"    __local float lsum[2][32];\n"
"    const uint lid = get_local_id(0), w = lid >> 5u, lane = lid & 31u;\n"
"    const uint n = get_group_id(0) * 2u + w, r = get_group_id(1);\n"
"    const uint blocks_per_row = in_cols / 256u;\n"
"    float acc = 0.0f;\n"
"    (void)rows;\n"
"    if (n < out_rows) {\n"
"        const __global uchar *row_w = packed + (size_t)n * (size_t)blocks_per_row * 210u;\n"
"        const __global float *xr = x + (size_t)r * in_cols;\n"
"        acc = q6_k_row_lane32(row_w, xr, blocks_per_row, lane);\n"
"    }\n"
"    lsum[w][lane] = acc;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (lane == 0u && n < out_rows) {\n"
"        float s = 0.0f;\n"
"        for (uint i = 0u; i < 32u; ++i) s += lsum[w][i];\n"
"        y[(size_t)r * out_rows + n] = s;\n"
"    }\n"
"#else\n"
"#ifndef IKC_HAVE_INTEL_SUBGROUPS\n"
"    __local float lsum[4][16];\n"
"#endif\n"
"    const uint lane = get_local_id(0), ly = get_local_id(1), wg = get_group_id(1);\n"
"    const uint n_tiles = (out_rows + 3u) >> 2u;\n"
"    const uint r = wg / n_tiles, n = (wg % n_tiles) * 4u + ly;\n"
"    const uint blocks_per_row = in_cols / 256u;\n"
"    float acc = 0.0f;\n"
"    (void)rows;\n"
"#ifdef IKC_HAVE_INTEL_SUBGROUPS\n"
"    if (n >= out_rows) return;\n"
"    {\n"
"        const __global uchar *row_w = packed + (size_t)n * (size_t)blocks_per_row * 210u;\n"
"        const __global float *xr = x + (size_t)r * in_cols;\n"
"        for (uint sb = 0u; sb < blocks_per_row; ++sb)\n"
"            acc += q6_k_lane_sb(row_w + (size_t)sb * 210u, xr + sb * 256u, lane);\n"
"        acc = sub_group_reduce_add(acc);\n"
"        if (lane == 0u) y[(size_t)r * out_rows + n] = acc;\n"
"    }\n"
"#else\n"
"    if (n < out_rows) {\n"
"        const __global uchar *row_w = packed + (size_t)n * (size_t)blocks_per_row * 210u;\n"
"        const __global float *xr = x + (size_t)r * in_cols;\n"
"        for (uint sb = 0u; sb < blocks_per_row; ++sb)\n"
"            acc += q6_k_lane_sb(row_w + (size_t)sb * 210u, xr + sb * 256u, lane);\n"
"    }\n"
"    lsum[ly][lane] = acc;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (lane == 0u && n < out_rows) {\n"
"        float s = 0.0f;\n"
"        for (uint i = 0u; i < 16u; ++i) s += lsum[ly][i];\n"
"        y[(size_t)r * out_rows + n] = s;\n"
"    }\n"
"#endif\n"
"#endif\n"
"}\n"
"\n"
"IKC_SG16 __kernel void ikc_real_matvec_f16(__global const uchar *packed,\n"
"                                           __global const float *x, __global float *y,\n"
"                                           uint out_rows, uint in_cols, uint rows) {\n"
"#ifndef IKC_HAVE_INTEL_SUBGROUPS\n"
"    __local float lsum[4][16];\n"
"#endif\n"
"    const uint lane = get_local_id(0), ly = get_local_id(1), wg = get_group_id(1);\n"
"    const uint n_tiles = (out_rows + 3u) >> 2u;\n"
"    const uint r = wg / n_tiles, n = (wg % n_tiles) * 4u + ly;\n"
"    float acc = 0.0f;\n"
"    (void)rows;\n"
"#ifdef IKC_HAVE_INTEL_SUBGROUPS\n"
"    if (n >= out_rows) return;\n"
"    {\n"
"        const __global ushort *wrow = (const __global ushort *)(packed + (size_t)n * (size_t)in_cols * 2u);\n"
"        const __global float *xr = x + (size_t)r * in_cols;\n"
"        for (uint k = lane; k < in_cols; k += 16u) acc += decode_scale(wrow[k]) * xr[k];\n"
"        acc = sub_group_reduce_add(acc);\n"
"        if (lane == 0u) y[(size_t)r * out_rows + n] = acc;\n"
"    }\n"
"#else\n"
"    if (n < out_rows) {\n"
"        const __global ushort *wrow = (const __global ushort *)(packed + (size_t)n * (size_t)in_cols * 2u);\n"
"        const __global float *xr = x + (size_t)r * in_cols;\n"
"        for (uint k = lane; k < in_cols; k += 16u) acc += decode_scale(wrow[k]) * xr[k];\n"
"    }\n"
"    lsum[ly][lane] = acc;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (lane == 0u && n < out_rows) {\n"
"        float s = 0.0f;\n"
"        for (uint i = 0u; i < 16u; ++i) s += lsum[ly][i];\n"
"        y[(size_t)r * out_rows + n] = s;\n"
"    }\n"
"#endif\n"
"}\n"
"\n"
"IKC_SG16 __kernel void ikc_real_matvec_f32(__global const float *packed,\n"
"                                           __global const float *x, __global float *y,\n"
"                                           uint out_rows, uint in_cols, uint rows) {\n"
"#ifndef IKC_HAVE_INTEL_SUBGROUPS\n"
"    __local float lsum[4][16];\n"
"#endif\n"
"    const uint lane = get_local_id(0), ly = get_local_id(1), wg = get_group_id(1);\n"
"    const uint n_tiles = (out_rows + 3u) >> 2u;\n"
"    const uint r = wg / n_tiles, n = (wg % n_tiles) * 4u + ly;\n"
"    float acc = 0.0f;\n"
"    (void)rows;\n"
"#ifdef IKC_HAVE_INTEL_SUBGROUPS\n"
"    if (n >= out_rows) return;\n"
"    {\n"
"        const __global float *wrow = packed + (size_t)n * (size_t)in_cols;\n"
"        const __global float *xr = x + (size_t)r * in_cols;\n"
"        for (uint k = lane; k < in_cols; k += 16u) acc += wrow[k] * xr[k];\n"
"        acc = sub_group_reduce_add(acc);\n"
"        if (lane == 0u) y[(size_t)r * out_rows + n] = acc;\n"
"    }\n"
"#else\n"
"    if (n < out_rows) {\n"
"        const __global float *wrow = packed + (size_t)n * (size_t)in_cols;\n"
"        const __global float *xr = x + (size_t)r * in_cols;\n"
"        for (uint k = lane; k < in_cols; k += 16u) acc += wrow[k] * xr[k];\n"
"    }\n"
"    lsum[ly][lane] = acc;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (lane == 0u && n < out_rows) {\n"
"        float s = 0.0f;\n"
"        for (uint i = 0u; i < 16u; ++i) s += lsum[ly][i];\n"
"        y[(size_t)r * out_rows + n] = s;\n"
"    }\n"
"#endif\n"
"}\n"
"\n"
"IKC_SG16 __kernel void ikc_real_qk_norm(__global float *buf, __global const float *w,\n"
"                                        uint stride, uint head_dim, uint heads,\n"
"                                        uint rows, float eps) {\n"
"#ifdef IKC_HAVE_INTEL_SUBGROUPS\n"
"    __local float lsum[4];\n"
"#else\n"
"    __local float lsum[64];\n"
"#endif\n"
"    uint idx = get_global_id(1), lid = get_local_id(0), k;\n"
"    if (idx >= rows * heads) return;\n"
"    {\n"
"        uint r = idx / heads, head = idx % heads;\n"
"        __global float *v = buf + (size_t)r * (size_t)stride + (size_t)head * (size_t)head_dim;\n"
"        float ms = 0.0f, inv;\n"
"        for (k = lid; k < head_dim; k += 64u) { float t = v[k]; ms += t * t; }\n"
"#ifdef IKC_HAVE_INTEL_SUBGROUPS\n"
"        { float part = sub_group_reduce_add(ms);\n"
"          if ((lid & 15u) == 0u) lsum[lid >> 4u] = part; }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        ms = (lsum[0] + lsum[1]) + (lsum[2] + lsum[3]);\n"
"#else\n"
"        lsum[lid] = ms;\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        for (uint s = 32u; s > 0u; s >>= 1u) {\n"
"            if (lid < s) lsum[lid] += lsum[lid + s];\n"
"            barrier(CLK_LOCAL_MEM_FENCE);\n"
"        }\n"
"        ms = lsum[0];\n"
"#endif\n"
"        ms = ms / (float)head_dim;\n"
"        inv = 1.0f / sqrt(ms + eps);\n"
"        for (k = lid; k < head_dim; k += 64u) v[k] = (v[k] * inv) * w[k];\n"
"    }\n"
"}\n"
"\n"
"__kernel void ikc_real_add_bias(__global float *buf, __global const float *bias,\n"
"                                uint stride, uint rows) {\n"
"    uint idx = get_global_id(0);\n"
"    if (idx >= rows * stride) return;\n"
"    buf[idx] += bias[idx % stride];\n"
"}\n"
"\n"
"IKC_SG16 __kernel void ikc_real_rmsnorm(__global const float *x, __global const float *w,\n"
"                                       __global float *out, uint h, uint rows, float eps) {\n"
"#ifdef IKC_HAVE_INTEL_SUBGROUPS\n"
"    __local float lsum[4];\n"
"#else\n"
"    __local float lsum[64];\n"
"#endif\n"
"    uint r = get_global_id(1), lid = get_local_id(0), k;\n"
"    if (r >= rows) return;\n"
"    {\n"
"        float ms = 0.0f, inv;\n"
"        for (k = lid; k < h; k += 64u) { float v = x[(size_t)r * h + k]; ms += v * v; }\n"
"#ifdef IKC_HAVE_INTEL_SUBGROUPS\n"
"        { float part = sub_group_reduce_add(ms);\n"
"          if ((lid & 15u) == 0u) lsum[lid >> 4u] = part; }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        ms = (lsum[0] + lsum[1]) + (lsum[2] + lsum[3]);\n"
"#else\n"
"        lsum[lid] = ms;\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        for (uint s = 32u; s > 0u; s >>= 1u) {\n"
"            if (lid < s) lsum[lid] += lsum[lid + s];\n"
"            barrier(CLK_LOCAL_MEM_FENCE);\n"
"        }\n"
"        ms = lsum[0];\n"
"#endif\n"
"        ms = ms / (float)h;\n"
"        inv = 1.0f / sqrt(ms + eps);\n"
"        for (k = lid; k < h; k += 64u)\n"
"            out[(size_t)r * h + k] = (x[(size_t)r * h + k] * inv) * w[k];\n"
"    }\n"
"}\n"
"\n"
/* IKME (mode 3) MoE kernels. */
"IKC_SG16 __kernel void ikc_moe_matvec_q4_k(__global const uchar *packed_all,\n"
"                                           __global const float *x, __global float *y,\n"
"                                           __global const uint *sel_id, uint top_k, uint slot_j,\n"
"                                           uint out_rows, uint in_cols, uint rows,\n"
"                                           ulong expert_bytes, uint dense_mode) {\n"
"#ifndef IKC_HAVE_INTEL_SUBGROUPS\n"
"    __local float lsum[4][16];\n"
"#endif\n"
"    const uint lane = get_local_id(0), ly = get_local_id(1), wg = get_group_id(1);\n"
"    const uint n_tiles = (out_rows + 3u) >> 2u;\n"
"    const uint r = wg / n_tiles, n = (wg % n_tiles) * 4u + ly;\n"
"    const uint blocks_per_row = in_cols / 256u;\n"
"    const uint e = dense_mode ? 0u : sel_id[(size_t)r * top_k + slot_j];\n"
"    const __global uchar *row_base = packed_all + (size_t)e * (size_t)expert_bytes;\n"
"    float acc = 0.0f;\n"
"    (void)rows;\n"
"#ifdef IKC_HAVE_INTEL_SUBGROUPS\n"
"    if (n >= out_rows) return;\n"
"    {\n"
"        const __global uchar *row_w = row_base + (size_t)n * (size_t)blocks_per_row * 144u;\n"
"        const __global float *xr = x + (size_t)r * in_cols;\n"
"        for (uint sb = 0u; sb < blocks_per_row; ++sb)\n"
"            acc += q4_k_lane_sb(row_w + (size_t)sb * 144u, xr + sb * 256u, lane);\n"
"        acc = sub_group_reduce_add(acc);\n"
"        if (lane == 0u) y[(size_t)r * out_rows + n] = acc;\n"
"    }\n"
"#else\n"
"    if (n < out_rows) {\n"
"        const __global uchar *row_w = row_base + (size_t)n * (size_t)blocks_per_row * 144u;\n"
"        const __global float *xr = x + (size_t)r * in_cols;\n"
"        for (uint sb = 0u; sb < blocks_per_row; ++sb)\n"
"            acc += q4_k_lane_sb(row_w + (size_t)sb * 144u, xr + sb * 256u, lane);\n"
"    }\n"
"    lsum[ly][lane] = acc;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (lane == 0u && n < out_rows) {\n"
"        float s = 0.0f;\n"
"        for (uint i = 0u; i < 16u; ++i) s += lsum[ly][i];\n"
"        y[(size_t)r * out_rows + n] = s;\n"
"    }\n"
"#endif\n"
"}\n"
"\n"
"IKC_SG16 __kernel void ikc_moe_matvec_q6_k(__global const uchar *packed_all,\n"
"                                           __global const float *x, __global float *y,\n"
"                                           __global const uint *sel_id, uint top_k, uint slot_j,\n"
"                                           uint out_rows, uint in_cols, uint rows,\n"
"                                           ulong expert_bytes, uint dense_mode) {\n"
"#ifndef IKC_HAVE_INTEL_SUBGROUPS\n"
"    __local float lsum[4][16];\n"
"#endif\n"
"    const uint lane = get_local_id(0), ly = get_local_id(1), wg = get_group_id(1);\n"
"    const uint n_tiles = (out_rows + 3u) >> 2u;\n"
"    const uint r = wg / n_tiles, n = (wg % n_tiles) * 4u + ly;\n"
"    const uint blocks_per_row = in_cols / 256u;\n"
"    const uint e = dense_mode ? 0u : sel_id[(size_t)r * top_k + slot_j];\n"
"    const __global uchar *row_base = packed_all + (size_t)e * (size_t)expert_bytes;\n"
"    float acc = 0.0f;\n"
"    (void)rows;\n"
"#ifdef IKC_HAVE_INTEL_SUBGROUPS\n"
"    if (n >= out_rows) return;\n"
"    {\n"
"        const __global uchar *row_w = row_base + (size_t)n * (size_t)blocks_per_row * 210u;\n"
"        const __global float *xr = x + (size_t)r * in_cols;\n"
"        for (uint sb = 0u; sb < blocks_per_row; ++sb)\n"
"            acc += q6_k_lane_sb(row_w + (size_t)sb * 210u, xr + sb * 256u, lane);\n"
"        acc = sub_group_reduce_add(acc);\n"
"        if (lane == 0u) y[(size_t)r * out_rows + n] = acc;\n"
"    }\n"
"#else\n"
"    if (n < out_rows) {\n"
"        const __global uchar *row_w = row_base + (size_t)n * (size_t)blocks_per_row * 210u;\n"
"        const __global float *xr = x + (size_t)r * in_cols;\n"
"        for (uint sb = 0u; sb < blocks_per_row; ++sb)\n"
"            acc += q6_k_lane_sb(row_w + (size_t)sb * 210u, xr + sb * 256u, lane);\n"
"    }\n"
"    lsum[ly][lane] = acc;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (lane == 0u && n < out_rows) {\n"
"        float s = 0.0f;\n"
"        for (uint i = 0u; i < 16u; ++i) s += lsum[ly][i];\n"
"        y[(size_t)r * out_rows + n] = s;\n"
"    }\n"
"#endif\n"
"}\n"
"\n"
"__kernel void ikc_moe_router_topk(__global const float *xn, __global const float *router,\n"
"                                  __global uint *sel_id, __global float *sel_w,\n"
"                                  uint E, uint top_k, uint H, uint rows, uint flags) {\n"
"    __local float ls[64];\n"
"    const uint r = get_global_id(1), lid = get_local_id(0);\n"
"    float logit = 0.0f;\n"
"    if (r >= rows) return;\n"
"    if (lid < E) {\n"
"        const __global float *rw = router + (size_t)lid * H;\n"
"        const __global float *xr = xn + (size_t)r * H;\n"
"        for (uint k = 0u; k < H; ++k) logit += rw[k] * xr[k];\n"
"    }\n"
"    ls[lid] = logit;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (lid == 0u) {\n"
"        float m_max = as_float(0xff800000u), denom = 0.0f, wsum = 0.0f;\n"
"        uint fail = 0u;\n"
"        ulong used64 = 0ul;\n"
"        uint sel_e[8];\n"
"        float sel_p[8];\n"
"        for (uint e = 0u; e < E; ++e) {\n"
"            float l = ls[e];\n"
"            if (!isfinite(l)) fail = 1u;\n"
"            else if (l > m_max) m_max = l;\n"
"        }\n"
"        for (uint e = 0u; e < E; ++e) {\n"
"            float p = fail ? 0.0f : exp(ls[e] - m_max);\n"
"            ls[e] = p;\n"
"            denom += p;\n"
"        }\n"
"        if (!isfinite(denom) || !(denom > 0.0f)) fail = 1u;\n"
"        if (!fail) {\n"
"            for (uint e = 0u; e < E; ++e) ls[e] = ls[e] / denom;\n"
"        }\n"
"        for (uint j = 0u; j < top_k && j < 8u; ++j) {\n"
"            float best = -1.0f;\n"
"            uint best_e = 0xffffffffu;\n"
"            for (uint e = 0u; e < E; ++e) {\n"
"                if ((used64 >> e) & 1ul) continue;\n"
"                if (best_e == 0xffffffffu || ls[e] > best) { best = ls[e]; best_e = e; }\n"
"            }\n"
"            if (best_e == 0xffffffffu) { fail = 1u; best_e = 0u; }\n"
"            used64 |= (1ul << best_e);\n"
"            sel_e[j] = best_e;\n"
"            sel_p[j] = fail ? 0.0f : best;\n"
"            wsum += best;\n"
"        }\n"
"        if (flags & 1u) { /* IKC_MOE_FLAG_RENORM_TOPK */\n"
"            if (!isfinite(wsum) || !(wsum > 0.0f)) fail = 1u;\n"
"            else if (!fail) {\n"
"                for (uint j = 0u; j < top_k && j < 8u; ++j) sel_p[j] = sel_p[j] / wsum;\n"
"            }\n"
"        }\n"
"        for (uint j = 0u; j < top_k; ++j) {\n"
"            sel_id[(size_t)r * top_k + j] = fail ? 0u : sel_e[j];\n"
"            sel_w[(size_t)r * top_k + j] = fail ? as_float(0x7fc00000u) : sel_p[j];\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"__kernel void ikc_moe_weighted_add(__global float *x, __global const float *sel_w,\n"
"                                   __global const float *down, uint H, uint top_k,\n"
"                                   uint slot_j, uint count) {\n"
"    uint i = get_global_id(0);\n"
"    if (i >= count) return;\n"
"    x[i] = x[i] + sel_w[(size_t)(i / H) * top_k + slot_j] * down[i];\n"
"}\n"
"\n"
/* IKRW v4 MoE router + expert-indexed 4x16 matvecs (E <= 256, top_k <= 16). */
"__kernel void ikc_real_moe_router_topk(__global const float *xn, __global const float *router,\n"
"                                      __global uint *sel_id, __global float *sel_w,\n"
"                                      uint E, uint top_k, uint H, uint rows, uint renorm) {\n"
"    __local float logits[256];\n"
"    const uint r = get_global_id(1), lid = get_local_id(0);\n"
"    if (r < rows) {\n"
"        for (uint e = lid; e < E; e += 64u) {\n"
"            const __global float *rw = router + (size_t)e * (size_t)H;\n"
"            const __global float *xr = xn + (size_t)r * (size_t)H;\n"
"            float dot = 0.0f;\n"
"            for (uint k = 0u; k < H; ++k) dot += rw[k] * xr[k];\n"
"            logits[e] = dot;\n"
"        }\n"
"    }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (r < rows && lid == 0u) {\n"
"        uchar used[256];\n"
"        float sel_p[16];\n"
"        uint sel_e[16];\n"
"        float m_max = as_float(0xff800000u), denom = 0.0f, wsum = 0.0f;\n"
"        uint fail = 0u;\n"
"        for (uint e = 0u; e < 256u; ++e) used[e] = (uchar)0;\n"
"        for (uint e = 0u; e < E; ++e) {\n"
"            float l = logits[e];\n"
"            if (!isfinite(l)) fail = 1u;\n"
"            if (l > m_max) m_max = l;\n"
"        }\n"
"        for (uint e = 0u; e < E; ++e) {\n"
"            float p = fail ? 0.0f : exp(logits[e] - m_max);\n"
"            if (!isfinite(p)) fail = 1u;\n"
"            logits[e] = p;\n"
"            denom += p;\n"
"        }\n"
"        if (!isfinite(denom) || !(denom > 0.0f)) fail = 1u;\n"
"        if (!fail) {\n"
"            for (uint e = 0u; e < E; ++e) {\n"
"                logits[e] = logits[e] / denom;\n"
"                if (!isfinite(logits[e])) fail = 1u;\n"
"            }\n"
"        }\n"
"        for (uint j = 0u; j < top_k && j < 16u; ++j) {\n"
"            float best = -1.0f;\n"
"            uint best_e = 0xffffffffu;\n"
"            for (uint e = 0u; e < E; ++e) {\n"
"                if (used[e]) continue;\n"
"                if (best_e == 0xffffffffu || logits[e] > best) { best = logits[e]; best_e = e; }\n"
"            }\n"
"            if (best_e == 0xffffffffu || !isfinite(best)) { fail = 1u; best_e = 0u; best = 0.0f; }\n"
"            used[best_e] = (uchar)1;\n"
"            sel_e[j] = best_e;\n"
"            sel_p[j] = best;\n"
"            wsum += best;\n"
"        }\n"
"        if (renorm != 0u) {\n"
"            if (!isfinite(wsum) || !(wsum > 0.0f)) fail = 1u;\n"
"            else {\n"
"                for (uint j = 0u; j < top_k && j < 16u; ++j) {\n"
"                    sel_p[j] = sel_p[j] / wsum;\n"
"                    if (!isfinite(sel_p[j])) fail = 1u;\n"
"                }\n"
"            }\n"
"        }\n"
"        for (uint j = 0u; j < top_k; ++j) {\n"
"            sel_id[(size_t)r * (size_t)top_k + j] = fail ? 0u : sel_e[j];\n"
"            sel_w[(size_t)r * (size_t)top_k + j] = fail ? as_float(0x7fc00000u) : sel_p[j];\n"
"        }\n"
"    }\n"
"}\n"
"\n"
"IKC_SG16 __kernel void ikc_real_moe_matvec_q4_k(__global const uchar *exps,\n"
"                                               __global const float *in_mat,\n"
"                                               __global float *out_mat,\n"
"                                               __global const uint *sel_id,\n"
"                                               uint top_k, uint slot_j,\n"
"                                               uint n_out, uint k_in, uint rows,\n"
"                                               ulong expert_bytes, uint dense_in) {\n"
"#ifdef IKC_HAVE_WAVE32_LDS\n"
"    __local float lsum[4][16];\n"
"    const uint lid = get_local_id(0), ly = lid >> 4u, l16 = lid & 15u;\n"
"    const uint n = get_group_id(0) * 4u + ly, r = get_group_id(1);\n"
"    const uint blocks_per_row = k_in / 256u;\n"
"    float acc = 0.0f;\n"
"    (void)rows;\n"
"    if (n < n_out) {\n"
"        const uint e = dense_in ? 0u : sel_id[(size_t)r * (size_t)top_k + (size_t)slot_j];\n"
"        const __global uchar *row_w = exps + (ulong)e * expert_bytes + (ulong)n * (ulong)(blocks_per_row * 144u);\n"
"        const __global float *xr = in_mat + (size_t)r * (size_t)k_in;\n"
"        acc = q4_k_row_lane16_lds(row_w, xr, blocks_per_row, l16);\n"
"    }\n"
"    lsum[ly][l16] = acc;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (l16 == 0u && n < n_out) {\n"
"        float s = 0.0f;\n"
"        for (uint i = 0u; i < 16u; ++i) s += lsum[ly][i];\n"
"        out_mat[(size_t)r * (size_t)n_out + n] = s;\n"
"    }\n"
"#else\n"
"#ifndef IKC_HAVE_INTEL_SUBGROUPS\n"
"    __local float lsum[4][16];\n"
"#endif\n"
"    const uint lane = get_local_id(0), ly = get_local_id(1), wg = get_group_id(1);\n"
"    const uint n_tiles = (n_out + 3u) >> 2u;\n"
"    const uint r = wg / n_tiles, n = (wg % n_tiles) * 4u + ly;\n"
"    const uint blocks_per_row = k_in / 256u;\n"
"    const uint e = dense_in ? 0u : sel_id[(size_t)r * (size_t)top_k + (size_t)slot_j];\n"
"    const __global uchar *row_ptr = exps + (ulong)e * expert_bytes + (ulong)n * (ulong)(k_in / 256u * 144u);\n"
"    float acc = 0.0f;\n"
"    (void)rows;\n"
"#ifdef IKC_HAVE_INTEL_SUBGROUPS\n"
"    if (n >= n_out) return;\n"
"    {\n"
"        const __global uchar *row_w = row_ptr;\n"
"        const __global float *xr = in_mat + (size_t)r * (size_t)k_in;\n"
"        for (uint sb = 0u; sb < blocks_per_row; ++sb)\n"
"            acc += q4_k_lane_sb(row_w + (size_t)sb * 144u, xr + sb * 256u, lane);\n"
"        acc = sub_group_reduce_add(acc);\n"
"        if (lane == 0u) out_mat[(size_t)r * (size_t)n_out + n] = acc;\n"
"    }\n"
"#else\n"
"    if (n < n_out) {\n"
"        const __global uchar *row_w = row_ptr;\n"
"        const __global float *xr = in_mat + (size_t)r * (size_t)k_in;\n"
"        for (uint sb = 0u; sb < blocks_per_row; ++sb)\n"
"            acc += q4_k_lane_sb(row_w + (size_t)sb * 144u, xr + sb * 256u, lane);\n"
"    }\n"
"    lsum[ly][lane] = acc;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (lane == 0u && n < n_out) {\n"
"        float s = 0.0f;\n"
"        for (uint i = 0u; i < 16u; ++i) s += lsum[ly][i];\n"
"        out_mat[(size_t)r * (size_t)n_out + n] = s;\n"
"    }\n"
"#endif\n"
"#endif\n"
"}\n"
"\n"
"IKC_SG16 __kernel void ikc_real_moe_matvec_q6_k(__global const uchar *exps,\n"
"                                               __global const float *in_mat,\n"
"                                               __global float *out_mat,\n"
"                                               __global const uint *sel_id,\n"
"                                               uint top_k, uint slot_j,\n"
"                                               uint n_out, uint k_in, uint rows,\n"
"                                               ulong expert_bytes, uint dense_in) {\n"
"#ifdef IKC_HAVE_WAVE32_LDS\n"
"    __local float lsum[2][32];\n"
"    const uint lid = get_local_id(0), w = lid >> 5u, lane = lid & 31u;\n"
"    const uint n = get_group_id(0) * 2u + w, r = get_group_id(1);\n"
"    const uint blocks_per_row = k_in / 256u;\n"
"    float acc = 0.0f;\n"
"    (void)rows;\n"
"    if (n < n_out) {\n"
"        const uint e = dense_in ? 0u : sel_id[(size_t)r * (size_t)top_k + (size_t)slot_j];\n"
"        const __global uchar *row_w = exps + (ulong)e * expert_bytes + (ulong)n * (ulong)(blocks_per_row * 210u);\n"
"        const __global float *xr = in_mat + (size_t)r * (size_t)k_in;\n"
"        acc = q6_k_row_lane32(row_w, xr, blocks_per_row, lane);\n"
"    }\n"
"    lsum[w][lane] = acc;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (lane == 0u && n < n_out) {\n"
"        float s = 0.0f;\n"
"        for (uint i = 0u; i < 32u; ++i) s += lsum[w][i];\n"
"        out_mat[(size_t)r * (size_t)n_out + n] = s;\n"
"    }\n"
"#else\n"
"#ifndef IKC_HAVE_INTEL_SUBGROUPS\n"
"    __local float lsum[4][16];\n"
"#endif\n"
"    const uint lane = get_local_id(0), ly = get_local_id(1), wg = get_group_id(1);\n"
"    const uint n_tiles = (n_out + 3u) >> 2u;\n"
"    const uint r = wg / n_tiles, n = (wg % n_tiles) * 4u + ly;\n"
"    const uint blocks_per_row = k_in / 256u;\n"
"    const uint e = dense_in ? 0u : sel_id[(size_t)r * (size_t)top_k + (size_t)slot_j];\n"
"    const __global uchar *row_ptr = exps + (ulong)e * expert_bytes + (ulong)n * (ulong)(k_in / 256u * 210u);\n"
"    float acc = 0.0f;\n"
"    (void)rows;\n"
"#ifdef IKC_HAVE_INTEL_SUBGROUPS\n"
"    if (n >= n_out) return;\n"
"    {\n"
"        const __global uchar *row_w = row_ptr;\n"
"        const __global float *xr = in_mat + (size_t)r * (size_t)k_in;\n"
"        for (uint sb = 0u; sb < blocks_per_row; ++sb)\n"
"            acc += q6_k_lane_sb(row_w + (size_t)sb * 210u, xr + sb * 256u, lane);\n"
"        acc = sub_group_reduce_add(acc);\n"
"        if (lane == 0u) out_mat[(size_t)r * (size_t)n_out + n] = acc;\n"
"    }\n"
"#else\n"
"    if (n < n_out) {\n"
"        const __global uchar *row_w = row_ptr;\n"
"        const __global float *xr = in_mat + (size_t)r * (size_t)k_in;\n"
"        for (uint sb = 0u; sb < blocks_per_row; ++sb)\n"
"            acc += q6_k_lane_sb(row_w + (size_t)sb * 210u, xr + sb * 256u, lane);\n"
"    }\n"
"    lsum[ly][lane] = acc;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (lane == 0u && n < n_out) {\n"
"        float s = 0.0f;\n"
"        for (uint i = 0u; i < 16u; ++i) s += lsum[ly][i];\n"
"        out_mat[(size_t)r * (size_t)n_out + n] = s;\n"
"    }\n"
"#endif\n"
"#endif\n"
"}\n"
"\n"
"IKC_SG16 __kernel void ikc_real_moe_matvec_q8_0(__global const uchar *exps,\n"
"                                               __global const float *in_mat,\n"
"                                               __global float *out_mat,\n"
"                                               __global const uint *sel_id,\n"
"                                               uint top_k, uint slot_j,\n"
"                                               uint n_out, uint k_in, uint rows,\n"
"                                               ulong expert_bytes, uint dense_in) {\n"
"#ifndef IKC_HAVE_INTEL_SUBGROUPS\n"
"    __local float lsum[4][16];\n"
"#endif\n"
"    const uint lane = get_local_id(0), ly = get_local_id(1), wg = get_group_id(1);\n"
"    const uint n_tiles = (n_out + 3u) >> 2u;\n"
"    const uint r = wg / n_tiles, n = (wg % n_tiles) * 4u + ly;\n"
"    const uint blocks_per_row = k_in / 32u;\n"
"    const uint e = dense_in ? 0u : sel_id[(size_t)r * (size_t)top_k + (size_t)slot_j];\n"
"    const __global uchar *row_ptr = exps + (ulong)e * expert_bytes + (ulong)n * (ulong)(k_in / 32u * 34u);\n"
"    float acc = 0.0f;\n"
"    (void)rows;\n"
"#ifdef IKC_HAVE_INTEL_SUBGROUPS\n"
"    if (n >= n_out) return;\n"
"    {\n"
"        const __global uchar *row_w = row_ptr;\n"
"        const __global float *xr = in_mat + (size_t)r * (size_t)k_in;\n"
"        for (uint sb = 0u; sb < blocks_per_row; ++sb)\n"
"            acc += q8_0_lane_sb(row_w + (size_t)sb * 34u, xr + sb * 32u, lane);\n"
"        acc = sub_group_reduce_add(acc);\n"
"        if (lane == 0u) out_mat[(size_t)r * (size_t)n_out + n] = acc;\n"
"    }\n"
"#else\n"
"    if (n < n_out) {\n"
"        const __global uchar *row_w = row_ptr;\n"
"        const __global float *xr = in_mat + (size_t)r * (size_t)k_in;\n"
"        for (uint sb = 0u; sb < blocks_per_row; ++sb)\n"
"            acc += q8_0_lane_sb(row_w + (size_t)sb * 34u, xr + sb * 32u, lane);\n"
"    }\n"
"    lsum[ly][lane] = acc;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (lane == 0u && n < n_out) {\n"
"        float s = 0.0f;\n"
"        for (uint i = 0u; i < 16u; ++i) s += lsum[ly][i];\n"
"        out_mat[(size_t)r * (size_t)n_out + n] = s;\n"
"    }\n"
"#endif\n"
"}\n"
"\n"
"IKC_SG16 __kernel void ikc_real_moe_matvec_q5_0(__global const uchar *exps,\n"
"                                               __global const float *in_mat,\n"
"                                               __global float *out_mat,\n"
"                                               __global const uint *sel_id,\n"
"                                               uint top_k, uint slot_j,\n"
"                                               uint n_out, uint k_in, uint rows,\n"
"                                               ulong expert_bytes, uint dense_in) {\n"
"#ifndef IKC_HAVE_INTEL_SUBGROUPS\n"
"    __local float lsum[4][16];\n"
"#endif\n"
"    const uint lane = get_local_id(0), ly = get_local_id(1), wg = get_group_id(1);\n"
"    const uint n_tiles = (n_out + 3u) >> 2u;\n"
"    const uint r = wg / n_tiles, n = (wg % n_tiles) * 4u + ly;\n"
"    const uint blocks_per_row = k_in / 32u;\n"
"    const uint e = dense_in ? 0u : sel_id[(size_t)r * (size_t)top_k + (size_t)slot_j];\n"
"    const __global uchar *row_ptr = exps + (ulong)e * expert_bytes + (ulong)n * (ulong)(k_in / 32u * 22u);\n"
"    float acc = 0.0f;\n"
"    (void)rows;\n"
"#ifdef IKC_HAVE_INTEL_SUBGROUPS\n"
"    if (n >= n_out) return;\n"
"    {\n"
"        const __global uchar *row_w = row_ptr;\n"
"        const __global float *xr = in_mat + (size_t)r * (size_t)k_in;\n"
"        for (uint sb = 0u; sb < blocks_per_row; ++sb)\n"
"            acc += q5_0_lane_sb(row_w + (size_t)sb * 22u, xr + sb * 32u, lane);\n"
"        acc = sub_group_reduce_add(acc);\n"
"        if (lane == 0u) out_mat[(size_t)r * (size_t)n_out + n] = acc;\n"
"    }\n"
"#else\n"
"    if (n < n_out) {\n"
"        const __global uchar *row_w = row_ptr;\n"
"        const __global float *xr = in_mat + (size_t)r * (size_t)k_in;\n"
"        for (uint sb = 0u; sb < blocks_per_row; ++sb)\n"
"            acc += q5_0_lane_sb(row_w + (size_t)sb * 22u, xr + sb * 32u, lane);\n"
"    }\n"
"    lsum[ly][lane] = acc;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (lane == 0u && n < n_out) {\n"
"        float s = 0.0f;\n"
"        for (uint i = 0u; i < 16u; ++i) s += lsum[ly][i];\n"
"        out_mat[(size_t)r * (size_t)n_out + n] = s;\n"
"    }\n"
"#endif\n"
"}\n"
"\n"
"IKC_SG16 __kernel void ikc_real_moe_matvec_q5_1(__global const uchar *exps,\n"
"                                               __global const float *in_mat,\n"
"                                               __global float *out_mat,\n"
"                                               __global const uint *sel_id,\n"
"                                               uint top_k, uint slot_j,\n"
"                                               uint n_out, uint k_in, uint rows,\n"
"                                               ulong expert_bytes, uint dense_in) {\n"
"#ifndef IKC_HAVE_INTEL_SUBGROUPS\n"
"    __local float lsum[4][16];\n"
"#endif\n"
"    const uint lane = get_local_id(0), ly = get_local_id(1), wg = get_group_id(1);\n"
"    const uint n_tiles = (n_out + 3u) >> 2u;\n"
"    const uint r = wg / n_tiles, n = (wg % n_tiles) * 4u + ly;\n"
"    const uint blocks_per_row = k_in / 32u;\n"
"    const uint e = dense_in ? 0u : sel_id[(size_t)r * (size_t)top_k + (size_t)slot_j];\n"
"    const __global uchar *row_ptr = exps + (ulong)e * expert_bytes + (ulong)n * (ulong)(k_in / 32u * 24u);\n"
"    float acc = 0.0f;\n"
"    (void)rows;\n"
"#ifdef IKC_HAVE_INTEL_SUBGROUPS\n"
"    if (n >= n_out) return;\n"
"    {\n"
"        const __global uchar *row_w = row_ptr;\n"
"        const __global float *xr = in_mat + (size_t)r * (size_t)k_in;\n"
"        for (uint sb = 0u; sb < blocks_per_row; ++sb)\n"
"            acc += q5_1_lane_sb(row_w + (size_t)sb * 24u, xr + sb * 32u, lane);\n"
"        acc = sub_group_reduce_add(acc);\n"
"        if (lane == 0u) out_mat[(size_t)r * (size_t)n_out + n] = acc;\n"
"    }\n"
"#else\n"
"    if (n < n_out) {\n"
"        const __global uchar *row_w = row_ptr;\n"
"        const __global float *xr = in_mat + (size_t)r * (size_t)k_in;\n"
"        for (uint sb = 0u; sb < blocks_per_row; ++sb)\n"
"            acc += q5_1_lane_sb(row_w + (size_t)sb * 24u, xr + sb * 32u, lane);\n"
"    }\n"
"    lsum[ly][lane] = acc;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (lane == 0u && n < n_out) {\n"
"        float s = 0.0f;\n"
"        for (uint i = 0u; i < 16u; ++i) s += lsum[ly][i];\n"
"        out_mat[(size_t)r * (size_t)n_out + n] = s;\n"
"    }\n"
"#endif\n"
"}\n"
"\n"
"IKC_SG16 __kernel void ikc_real_moe_matvec_f16(__global const uchar *exps,\n"
"                                               __global const float *in_mat,\n"
"                                               __global float *out_mat,\n"
"                                               __global const uint *sel_id,\n"
"                                               uint top_k, uint slot_j,\n"
"                                               uint n_out, uint k_in, uint rows,\n"
"                                               ulong expert_bytes, uint dense_in) {\n"
"#ifndef IKC_HAVE_INTEL_SUBGROUPS\n"
"    __local float lsum[4][16];\n"
"#endif\n"
"    const uint lane = get_local_id(0), ly = get_local_id(1), wg = get_group_id(1);\n"
"    const uint n_tiles = (n_out + 3u) >> 2u;\n"
"    const uint r = wg / n_tiles, n = (wg % n_tiles) * 4u + ly;\n"
"    const uint e = dense_in ? 0u : sel_id[(size_t)r * (size_t)top_k + (size_t)slot_j];\n"
"    const __global uchar *row_ptr = exps + (ulong)e * expert_bytes + (ulong)n * (ulong)(k_in * 2u);\n"
"    float acc = 0.0f;\n"
"    (void)rows;\n"
"#ifdef IKC_HAVE_INTEL_SUBGROUPS\n"
"    if (n >= n_out) return;\n"
"    {\n"
"        const __global float *xr = in_mat + (size_t)r * (size_t)k_in;\n"
"        const __global ushort *wrow = (const __global ushort *)row_ptr;\n"
"        for (uint k = lane; k < k_in; k += 16u) acc += decode_scale(wrow[k]) * xr[k];\n"
"        acc = sub_group_reduce_add(acc);\n"
"        if (lane == 0u) out_mat[(size_t)r * (size_t)n_out + n] = acc;\n"
"    }\n"
"#else\n"
"    if (n < n_out) {\n"
"        const __global float *xr = in_mat + (size_t)r * (size_t)k_in;\n"
"        const __global ushort *wrow = (const __global ushort *)row_ptr;\n"
"        for (uint k = lane; k < k_in; k += 16u) acc += decode_scale(wrow[k]) * xr[k];\n"
"    }\n"
"    lsum[ly][lane] = acc;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (lane == 0u && n < n_out) {\n"
"        float s = 0.0f;\n"
"        for (uint i = 0u; i < 16u; ++i) s += lsum[ly][i];\n"
"        out_mat[(size_t)r * (size_t)n_out + n] = s;\n"
"    }\n"
"#endif\n"
"}\n"
"\n"
"IKC_SG16 __kernel void ikc_real_moe_matvec_f32(__global const uchar *exps,\n"
"                                               __global const float *in_mat,\n"
"                                               __global float *out_mat,\n"
"                                               __global const uint *sel_id,\n"
"                                               uint top_k, uint slot_j,\n"
"                                               uint n_out, uint k_in, uint rows,\n"
"                                               ulong expert_bytes, uint dense_in) {\n"
"#ifndef IKC_HAVE_INTEL_SUBGROUPS\n"
"    __local float lsum[4][16];\n"
"#endif\n"
"    const uint lane = get_local_id(0), ly = get_local_id(1), wg = get_group_id(1);\n"
"    const uint n_tiles = (n_out + 3u) >> 2u;\n"
"    const uint r = wg / n_tiles, n = (wg % n_tiles) * 4u + ly;\n"
"    const uint e = dense_in ? 0u : sel_id[(size_t)r * (size_t)top_k + (size_t)slot_j];\n"
"    const __global uchar *row_ptr = exps + (ulong)e * expert_bytes + (ulong)n * (ulong)(k_in * 4u);\n"
"    float acc = 0.0f;\n"
"    (void)rows;\n"
"#ifdef IKC_HAVE_INTEL_SUBGROUPS\n"
"    if (n >= n_out) return;\n"
"    {\n"
"        const __global float *xr = in_mat + (size_t)r * (size_t)k_in;\n"
"        const __global float *wrow = (const __global float *)row_ptr;\n"
"        for (uint k = lane; k < k_in; k += 16u) acc += wrow[k] * xr[k];\n"
"        acc = sub_group_reduce_add(acc);\n"
"        if (lane == 0u) out_mat[(size_t)r * (size_t)n_out + n] = acc;\n"
"    }\n"
"#else\n"
"    if (n < n_out) {\n"
"        const __global float *xr = in_mat + (size_t)r * (size_t)k_in;\n"
"        const __global float *wrow = (const __global float *)row_ptr;\n"
"        for (uint k = lane; k < k_in; k += 16u) acc += wrow[k] * xr[k];\n"
"    }\n"
"    lsum[ly][lane] = acc;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (lane == 0u && n < n_out) {\n"
"        float s = 0.0f;\n"
"        for (uint i = 0u; i < 16u; ++i) s += lsum[ly][i];\n"
"        out_mat[(size_t)r * (size_t)n_out + n] = s;\n"
"    }\n"
"#endif\n"
"}\n"
"\n"
/* Fused pure OpenCL 1.2 wave32 LDS MoE kernels (cut 40 launches/layer to 2). */
"__kernel void ikc_real_moe_gu_swiglu_q4_k(__global const uchar *g_exps,\n"
"                                          __global const uchar *u_exps,\n"
"                                          __global const float *in_mat,\n"
"                                          __global float *out_sg,\n"
"                                          __global const uint *sel_id,\n"
"                                          uint top_k, uint n_out, uint k_in,\n"
"                                          ulong expert_bytes) {\n"
"#ifdef IKC_HAVE_WAVE32_LDS\n"
"    __local float lsumg[8][16], lsumu[8][16];\n"
"    const uint lid = get_local_id(0), ly = lid >> 4u, l16 = lid & 15u;\n"
"    const uint n = get_group_id(0) * 8u + ly, rj = get_group_id(1);\n"
"    const uint r = rj / top_k, nb = k_in / 256u, e = sel_id[rj];\n"
"    float ag = 0.0f, au = 0.0f;\n"
"    if (n < n_out) {\n"
"        const ulong off = (ulong)e * expert_bytes + (ulong)n * (ulong)(nb * 144u);\n"
"        const __global float *xr = in_mat + (size_t)r * (size_t)k_in;\n"
"        ag = q4_k_row_lane16_lds(g_exps + off, xr, nb, l16);\n"
"        au = q4_k_row_lane16_lds(u_exps + off, xr, nb, l16);\n"
"    }\n"
"    lsumg[ly][l16] = ag;\n"
"    lsumu[ly][l16] = au;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (l16 == 0u && n < n_out) {\n"
"        float g = 0.0f, u = 0.0f;\n"
"        for (uint i = 0u; i < 16u; ++i) { g += lsumg[ly][i]; u += lsumu[ly][i]; }\n"
"        out_sg[(size_t)rj * (size_t)n_out + n] = (g / (1.0f + exp(-g))) * u;\n"
"    }\n"
"#else\n"
"    (void)g_exps; (void)u_exps; (void)in_mat; (void)out_sg; (void)sel_id;\n"
"    (void)top_k; (void)n_out; (void)k_in; (void)expert_bytes;\n"
"#endif\n"
"}\n"
"\n"
"__kernel void ikc_real_moe_down_all_q4_k(__global const uchar *d_exps,\n"
"                                         __global const float *sg_all,\n"
"                                         __global float *moe_acc,\n"
"                                         __global const uint *sel_id,\n"
"                                         __global const float *sel_w,\n"
"                                         uint top_k, uint n_out, uint k_in,\n"
"                                         ulong expert_bytes) {\n"
"#ifdef IKC_HAVE_WAVE32_LDS\n"
"    __local float lsum[2][8][16];\n"
"    const uint lid = get_local_id(0), ly = lid >> 4u, l16 = lid & 15u;\n"
"    const uint n = get_group_id(0) * 8u + ly, r = get_group_id(1), nb = k_in / 256u;\n"
"    float total = 0.0f;\n"
"    for (uint j = 0u; j < top_k; ++j) {\n"
"        const uint buf = j & 1u;\n"
"        const size_t rj = (size_t)r * (size_t)top_k + (size_t)j;\n"
"        float acc = 0.0f;\n"
"        if (n < n_out) {\n"
"            const uint e = sel_id[rj];\n"
"            const __global uchar *rw = d_exps + (ulong)e * expert_bytes + (ulong)n * (ulong)(nb * 144u);\n"
"            acc = q4_k_row_lane16_lds(rw, sg_all + rj * (size_t)k_in, nb, l16);\n"
"        }\n"
"        lsum[buf][ly][l16] = acc;\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        if (l16 == 0u && n < n_out) {\n"
"            float s = 0.0f;\n"
"            for (uint i = 0u; i < 16u; ++i) s += lsum[buf][ly][i];\n"
"            total += sel_w[rj] * s;\n"
"        }\n"
"    }\n"
"    if (l16 == 0u && n < n_out) moe_acc[(size_t)r * (size_t)n_out + n] = total;\n"
"#else\n"
"    (void)d_exps; (void)sg_all; (void)moe_acc; (void)sel_id; (void)sel_w;\n"
"    (void)top_k; (void)n_out; (void)k_in; (void)expert_bytes;\n"
"#endif\n"
"}\n"
"\n"
"__kernel void ikc_real_moe_down_all_q6_k(__global const uchar *d_exps,\n"
"                                         __global const float *sg_all,\n"
"                                         __global float *moe_acc,\n"
"                                         __global const uint *sel_id,\n"
"                                         __global const float *sel_w,\n"
"                                         uint top_k, uint n_out, uint k_in,\n"
"                                         ulong expert_bytes) {\n"
"#ifdef IKC_HAVE_WAVE32_LDS\n"
"    __local float lsum[2][4][32];\n"
"    const uint lid = get_local_id(0), w = lid >> 5u, lane = lid & 31u;\n"
"    const uint n = get_group_id(0) * 4u + w, r = get_group_id(1), nb = k_in / 256u;\n"
"    float total = 0.0f;\n"
"    for (uint j = 0u; j < top_k; ++j) {\n"
"        const uint buf = j & 1u;\n"
"        const size_t rj = (size_t)r * (size_t)top_k + (size_t)j;\n"
"        float acc = 0.0f;\n"
"        if (n < n_out) {\n"
"            const uint e = sel_id[rj];\n"
"            const __global uchar *rw = d_exps + (ulong)e * expert_bytes + (ulong)n * (ulong)(nb * 210u);\n"
"            acc = q6_k_row_lane32(rw, sg_all + rj * (size_t)k_in, nb, lane);\n"
"        }\n"
"        lsum[buf][w][lane] = acc;\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        if (lane == 0u && n < n_out) {\n"
"            float s = 0.0f;\n"
"            for (uint i = 0u; i < 32u; ++i) s += lsum[buf][w][i];\n"
"            total += sel_w[rj] * s;\n"
"        }\n"
"    }\n"
"    if (lane == 0u && n < n_out) moe_acc[(size_t)r * (size_t)n_out + n] = total;\n"
"#else\n"
"    (void)d_exps; (void)sg_all; (void)moe_acc; (void)sel_id; (void)sel_w;\n"
"    (void)top_k; (void)n_out; (void)k_in; (void)expert_bytes;\n"
"#endif\n"
"}\n"
"\n"
/* Expert-grouped M>1 batched MoE prefill (pure OpenCL 1.2 wave32 LDS, zero host sync).
 * Groups (r, j) pairs by expert id into load-balanced chunks of <= 8 tokens so each
 * Q4_K / Q6_K weight block is decoded once per chunk across up to 8 tokens in registers.
 * Final reduction sums j=0..top_k-1 in exact order for bit-exact parity. */
"__kernel void ikc_real_moe_group_experts(__global const uint *sel_id,\n"
"                                         uint P, uint E,\n"
"                                         __global uint *grp_rj,\n"
"                                         __global uint *chunk_e,\n"
"                                         __global uint *chunk_off,\n"
"                                         __global uint *chunk_cnt,\n"
"                                         __global uint *n_chunks_out) {\n"
"#ifdef IKC_HAVE_WAVE32_LDS\n"
"    __local uint counts[256];\n"
"    __local uint cursors[256];\n"
"    const uint lid = get_local_id(0);\n"
"    for (uint e = lid; e < 256u; e += 128u) counts[e] = 0u;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    for (uint rj = lid; rj < P; rj += 128u) {\n"
"        uint e = sel_id[rj];\n"
"        if (e < E) atomic_inc(&counts[e]);\n"
"    }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (lid == 0u) {\n"
"        uint off = 0u, nc = 0u;\n"
"        for (uint e = 0u; e < E; ++e) {\n"
"            uint c = counts[e];\n"
"            cursors[e] = off;\n"
"            uint rem = c;\n"
"            uint coff = off;\n"
"            while (rem > 0u) {\n"
"                uint take = rem > 8u ? 8u : rem;\n"
"                chunk_e[nc] = e;\n"
"                chunk_off[nc] = coff;\n"
"                chunk_cnt[nc] = take;\n"
"                ++nc;\n"
"                coff += take;\n"
"                rem -= take;\n"
"            }\n"
"            off += c;\n"
"        }\n"
"        n_chunks_out[0] = nc;\n"
"    }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    for (uint rj = lid; rj < P; rj += 128u) {\n"
"        uint e = sel_id[rj];\n"
"        if (e < E) {\n"
"            uint pos = atomic_inc(&cursors[e]);\n"
"            grp_rj[pos] = rj;\n"
"        }\n"
"    }\n"
"#else\n"
"    (void)sel_id; (void)P; (void)E; (void)grp_rj;\n"
"    (void)chunk_e; (void)chunk_off; (void)chunk_cnt; (void)n_chunks_out;\n"
"#endif\n"
"}\n"
"\n"
"__kernel void ikc_real_moe_gu_swiglu_q4_k_batched(__global const uchar *g_exps,\n"
"                                                  __global const uchar *u_exps,\n"
"                                                  __global const float *in_mat,\n"
"                                                  __global float *out_sg,\n"
"                                                  __global const uint *grp_rj,\n"
"                                                  __global const uint *chunk_e,\n"
"                                                  __global const uint *chunk_off,\n"
"                                                  __global const uint *chunk_cnt,\n"
"                                                  __global const uint *n_chunks_buf,\n"
"                                                  uint top_k, uint n_out, uint k_in,\n"
"                                                  ulong expert_bytes) {\n"
"#ifdef IKC_HAVE_WAVE32_LDS\n"
"    __local float lsumg[8][8][16], lsumu[8][8][16];\n"
"    __local uint l_rj[8], l_r[8];\n"
"    const uint lid = get_local_id(0), ly = lid >> 4u, l16 = lid & 15u;\n"
"    const uint n0 = get_group_id(0) * 16u + ly * 2u, cid = get_group_id(1);\n"
"    if (cid >= n_chunks_buf[0]) return;\n"
"    const uint e = chunk_e[cid], off = chunk_off[cid], cnt = chunk_cnt[cid];\n"
"    const uint nb = k_in / 256u, rbytes = nb * 144u;\n"
"    const int has0 = (n0 < n_out), has1 = (n0 + 1u < n_out);\n"
"    if (lid < cnt) {\n"
"        uint rj = grp_rj[off + lid];\n"
"        l_rj[lid] = rj;\n"
"        l_r[lid] = rj / top_k;\n"
"    }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    float ag0=0.0f,ag1=0.0f,ag2=0.0f,ag3=0.0f,ag4=0.0f,ag5=0.0f,ag6=0.0f,ag7=0.0f;\n"
"    float au0=0.0f,au1=0.0f,au2=0.0f,au3=0.0f,au4=0.0f,au5=0.0f,au6=0.0f,au7=0.0f;\n"
"    float bg0=0.0f,bg1=0.0f,bg2=0.0f,bg3=0.0f,bg4=0.0f,bg5=0.0f,bg6=0.0f,bg7=0.0f;\n"
"    float bu0=0.0f,bu1=0.0f,bu2=0.0f,bu3=0.0f,bu4=0.0f,bu5=0.0f,bu6=0.0f,bu7=0.0f;\n"
"    if (has0) {\n"
"        const ulong woff0 = (ulong)e * expert_bytes + (ulong)n0 * (ulong)rbytes;\n"
"        const ulong woff1 = woff0 + (ulong)(has1 ? rbytes : 0u);\n"
"        const __global uchar *grw0 = g_exps + woff0, *urw0 = u_exps + woff0;\n"
"        const __global uchar *grw1 = g_exps + woff1, *urw1 = u_exps + woff1;\n"
"        const uint x0 = l_r[0] * k_in;\n"
"        const uint x1 = cnt > 1u ? l_r[1] * k_in : x0;\n"
"        const uint x2 = cnt > 2u ? l_r[2] * k_in : x0;\n"
"        const uint x3 = cnt > 3u ? l_r[3] * k_in : x0;\n"
"        const uint x4 = cnt > 4u ? l_r[4] * k_in : x0;\n"
"        const uint x5 = cnt > 5u ? l_r[5] * k_in : x0;\n"
"        const uint x6 = cnt > 6u ? l_r[6] * k_in : x0;\n"
"        const uint x7 = cnt > 7u ? l_r[7] * k_in : x0;\n"
"        const int wide = (cnt > 4u);\n"
"        for (uint sb = 0u; sb < nb; ++sb) {\n"
"            const uint kbase = sb * 256u, sb_off = sb * 144u;\n"
"            const __global uchar *gb0 = grw0 + sb_off, *ub0 = urw0 + sb_off;\n"
"            const __global uchar *gb1 = grw1 + sb_off, *ub1 = urw1 + sb_off;\n"
"            const __global uchar *gsc0 = gb0 + 4u, *usc0 = ub0 + 4u;\n"
"            const __global uchar *gsc1 = gb1 + 4u, *usc1 = ub1 + 4u;\n"
"            float gd0 = vload_half(0, (const __global half *)gb0), gdm0 = vload_half(0, (const __global half *)(gb0 + 2u));\n"
"            float ud0 = vload_half(0, (const __global half *)ub0), udm0 = vload_half(0, (const __global half *)(ub0 + 2u));\n"
"            float gd1 = vload_half(0, (const __global half *)gb1), gdm1 = vload_half(0, (const __global half *)(gb1 + 2u));\n"
"            float ud1 = vload_half(0, (const __global half *)ub1), udm1 = vload_half(0, (const __global half *)(ub1 + 2u));\n"
"            for (uint p = 0u; p < 4u; ++p) {\n"
"                uint g0 = 2u * p, g1 = g0 + 1u, k0 = kbase + p * 64u + l16, qo = 16u + p * 32u + l16;\n"
"                #define DEC_Q4(BL,SC,D,DM,W0,W1,W2,W3) do { \\\n"
"                    uint _qa=(BL)[qo], _qb=(BL)[qo+16u]; \\\n"
"                    uint _s0=g0<4u?((SC)[g0]&63u):(((SC)[g0+4u]&15u)|(((SC)[g0-4u]>>6u)<<4u)); \\\n"
"                    uint _m0=g0<4u?((SC)[g0+4u]&63u):(((SC)[g0+4u]>>4u)|(((SC)[g0]>>6u)<<4u)); \\\n"
"                    uint _s1=g1<4u?((SC)[g1]&63u):(((SC)[g1+4u]&15u)|(((SC)[g1-4u]>>6u)<<4u)); \\\n"
"                    uint _m1=g1<4u?((SC)[g1+4u]&63u):(((SC)[g1+4u]>>4u)|(((SC)[g1]>>6u)<<4u)); \\\n"
"                    float _a0=(D)*(float)_s0, _b0=(DM)*(float)_m0, _a1=(D)*(float)_s1, _b1=(DM)*(float)_m1; \\\n"
"                    W0=_a0*(float)(_qa&15u)-_b0; W1=_a1*(float)(_qa>>4u)-_b1; \\\n"
"                    W2=_a0*(float)(_qb&15u)-_b0; W3=_a1*(float)(_qb>>4u)-_b1; \\\n"
"                } while (0)\n"
"                float gw0a,gw1a,gw2a,gw3a, uw0a,uw1a,uw2a,uw3a;\n"
"                float gw0b,gw1b,gw2b,gw3b, uw0b,uw1b,uw2b,uw3b;\n"
"                DEC_Q4(gb0,gsc0,gd0,gdm0,gw0a,gw1a,gw2a,gw3a);\n"
"                DEC_Q4(ub0,usc0,ud0,udm0,uw0a,uw1a,uw2a,uw3a);\n"
"                DEC_Q4(gb1,gsc1,gd1,gdm1,gw0b,gw1b,gw2b,gw3b);\n"
"                DEC_Q4(ub1,usc1,ud1,udm1,uw0b,uw1b,uw2b,uw3b);\n"
"                #undef DEC_Q4\n"
"                const __global float *p0 = in_mat + x0 + k0, *p1 = in_mat + x1 + k0;\n"
"                const __global float *p2 = in_mat + x2 + k0, *p3 = in_mat + x3 + k0;\n"
"                if (wide) {\n"
"                    const __global float *p4 = in_mat + x4 + k0, *p5 = in_mat + x5 + k0;\n"
"                    const __global float *p6 = in_mat + x6 + k0, *p7 = in_mat + x7 + k0;\n"
"                    #define ST_GU8(OFF,G0,U0,G1,U1) do { \\\n"
"                        float _v0=p0[OFF],_v1=p1[OFF],_v2=p2[OFF],_v3=p3[OFF],_v4=p4[OFF],_v5=p5[OFF],_v6=p6[OFF],_v7=p7[OFF]; \\\n"
"                        ag0+=(G0)*_v0; ag1+=(G0)*_v1; ag2+=(G0)*_v2; ag3+=(G0)*_v3; ag4+=(G0)*_v4; ag5+=(G0)*_v5; ag6+=(G0)*_v6; ag7+=(G0)*_v7; \\\n"
"                        au0+=(U0)*_v0; au1+=(U0)*_v1; au2+=(U0)*_v2; au3+=(U0)*_v3; au4+=(U0)*_v4; au5+=(U0)*_v5; au6+=(U0)*_v6; au7+=(U0)*_v7; \\\n"
"                        bg0+=(G1)*_v0; bg1+=(G1)*_v1; bg2+=(G1)*_v2; bg3+=(G1)*_v3; bg4+=(G1)*_v4; bg5+=(G1)*_v5; bg6+=(G1)*_v6; bg7+=(G1)*_v7; \\\n"
"                        bu0+=(U1)*_v0; bu1+=(U1)*_v1; bu2+=(U1)*_v2; bu3+=(U1)*_v3; bu4+=(U1)*_v4; bu5+=(U1)*_v5; bu6+=(U1)*_v6; bu7+=(U1)*_v7; \\\n"
"                    } while (0)\n"
"                    ST_GU8(0,  gw0a,uw0a,gw0b,uw0b); ST_GU8(32, gw1a,uw1a,gw1b,uw1b);\n"
"                    ST_GU8(16, gw2a,uw2a,gw2b,uw2b); ST_GU8(48, gw3a,uw3a,gw3b,uw3b);\n"
"                    #undef ST_GU8\n"
"                } else {\n"
"                    #define ST_GU4(OFF,G0,U0,G1,U1) do { \\\n"
"                        float _v0=p0[OFF],_v1=p1[OFF],_v2=p2[OFF],_v3=p3[OFF]; \\\n"
"                        ag0+=(G0)*_v0; ag1+=(G0)*_v1; ag2+=(G0)*_v2; ag3+=(G0)*_v3; \\\n"
"                        au0+=(U0)*_v0; au1+=(U0)*_v1; au2+=(U0)*_v2; au3+=(U0)*_v3; \\\n"
"                        bg0+=(G1)*_v0; bg1+=(G1)*_v1; bg2+=(G1)*_v2; bg3+=(G1)*_v3; \\\n"
"                        bu0+=(U1)*_v0; bu1+=(U1)*_v1; bu2+=(U1)*_v2; bu3+=(U1)*_v3; \\\n"
"                    } while (0)\n"
"                    ST_GU4(0,  gw0a,uw0a,gw0b,uw0b); ST_GU4(32, gw1a,uw1a,gw1b,uw1b);\n"
"                    ST_GU4(16, gw2a,uw2a,gw2b,uw2b); ST_GU4(48, gw3a,uw3a,gw3b,uw3b);\n"
"                    #undef ST_GU4\n"
"                }\n"
"            }\n"
"        }\n"
"    }\n"
"    lsumg[ly][0][l16]=ag0; lsumg[ly][1][l16]=ag1; lsumg[ly][2][l16]=ag2; lsumg[ly][3][l16]=ag3;\n"
"    lsumg[ly][4][l16]=ag4; lsumg[ly][5][l16]=ag5; lsumg[ly][6][l16]=ag6; lsumg[ly][7][l16]=ag7;\n"
"    lsumu[ly][0][l16]=au0; lsumu[ly][1][l16]=au1; lsumu[ly][2][l16]=au2; lsumu[ly][3][l16]=au3;\n"
"    lsumu[ly][4][l16]=au4; lsumu[ly][5][l16]=au5; lsumu[ly][6][l16]=au6; lsumu[ly][7][l16]=au7;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (l16 < cnt && has0) {\n"
"        float g = 0.0f, u = 0.0f;\n"
"        for (uint i = 0u; i < 16u; ++i) { g += lsumg[ly][l16][i]; u += lsumu[ly][l16][i]; }\n"
"        out_sg[(size_t)l_rj[l16] * (size_t)n_out + n0] = (g / (1.0f + exp(-g))) * u;\n"
"    }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    lsumg[ly][0][l16]=bg0; lsumg[ly][1][l16]=bg1; lsumg[ly][2][l16]=bg2; lsumg[ly][3][l16]=bg3;\n"
"    lsumg[ly][4][l16]=bg4; lsumg[ly][5][l16]=bg5; lsumg[ly][6][l16]=bg6; lsumg[ly][7][l16]=bg7;\n"
"    lsumu[ly][0][l16]=bu0; lsumu[ly][1][l16]=bu1; lsumu[ly][2][l16]=bu2; lsumu[ly][3][l16]=bu3;\n"
"    lsumu[ly][4][l16]=bu4; lsumu[ly][5][l16]=bu5; lsumu[ly][6][l16]=bu6; lsumu[ly][7][l16]=bu7;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (l16 < cnt && has1) {\n"
"        float g = 0.0f, u = 0.0f;\n"
"        for (uint i = 0u; i < 16u; ++i) { g += lsumg[ly][l16][i]; u += lsumu[ly][l16][i]; }\n"
"        out_sg[(size_t)l_rj[l16] * (size_t)n_out + (n0 + 1u)] = (g / (1.0f + exp(-g))) * u;\n"
"    }\n"
"#else\n"
"    (void)g_exps; (void)u_exps; (void)in_mat; (void)out_sg;\n"
"    (void)grp_rj; (void)chunk_e; (void)chunk_off; (void)chunk_cnt; (void)n_chunks_buf;\n"
"    (void)top_k; (void)n_out; (void)k_in; (void)expert_bytes;\n"
"#endif\n"
"}\n"
"\n"
"__kernel void ikc_real_moe_down_q4_k_batched(__global const uchar *d_exps,\n"
"                                             __global const float *sg_all,\n"
"                                             __global float *dn_tmp,\n"
"                                             __global const uint *grp_rj,\n"
"                                             __global const uint *chunk_e,\n"
"                                             __global const uint *chunk_off,\n"
"                                             __global const uint *chunk_cnt,\n"
"                                             __global const uint *n_chunks_buf,\n"
"                                             uint n_out, uint k_in,\n"
"                                             ulong expert_bytes) {\n"
"#ifdef IKC_HAVE_WAVE32_LDS\n"
"    __local float lsum[8][8][16];\n"
"    __local uint l_rj[8];\n"
"    const uint lid = get_local_id(0), ly = lid >> 4u, l16 = lid & 15u;\n"
"    const uint n0 = get_group_id(0) * 16u + ly * 2u, cid = get_group_id(1);\n"
"    if (cid >= n_chunks_buf[0]) return;\n"
"    const uint e = chunk_e[cid], off = chunk_off[cid], cnt = chunk_cnt[cid];\n"
"    const uint nb = k_in / 256u, rbytes = nb * 144u;\n"
"    const int has0 = (n0 < n_out), has1 = (n0 + 1u < n_out);\n"
"    if (lid < cnt) l_rj[lid] = grp_rj[off + lid];\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f,a4=0.0f,a5=0.0f,a6=0.0f,a7=0.0f;\n"
"    float b0=0.0f,b1=0.0f,b2=0.0f,b3=0.0f,b4=0.0f,b5=0.0f,b6=0.0f,b7=0.0f;\n"
"    if (has0) {\n"
"        const __global uchar *rw0 = d_exps + (ulong)e * expert_bytes + (ulong)n0 * (ulong)rbytes;\n"
"        const __global uchar *rw1 = rw0 + (ulong)(has1 ? rbytes : 0u);\n"
"        const uint x0 = l_rj[0] * k_in;\n"
"        const uint x1 = cnt > 1u ? l_rj[1] * k_in : x0;\n"
"        const uint x2 = cnt > 2u ? l_rj[2] * k_in : x0;\n"
"        const uint x3 = cnt > 3u ? l_rj[3] * k_in : x0;\n"
"        const uint x4 = cnt > 4u ? l_rj[4] * k_in : x0;\n"
"        const uint x5 = cnt > 5u ? l_rj[5] * k_in : x0;\n"
"        const uint x6 = cnt > 6u ? l_rj[6] * k_in : x0;\n"
"        const uint x7 = cnt > 7u ? l_rj[7] * k_in : x0;\n"
"        const int wide = (cnt > 4u);\n"
"        for (uint sb = 0u; sb < nb; ++sb) {\n"
"            const uint kbase = sb * 256u, sb_off = sb * 144u;\n"
"            const __global uchar *ba = rw0 + sb_off, *bb = rw1 + sb_off;\n"
"            const __global uchar *sca = ba + 4u, *scb = bb + 4u;\n"
"            float da = vload_half(0, (const __global half *)ba), dma = vload_half(0, (const __global half *)(ba + 2u));\n"
"            float db = vload_half(0, (const __global half *)bb), dmb = vload_half(0, (const __global half *)(bb + 2u));\n"
"            for (uint p = 0u; p < 4u; ++p) {\n"
"                uint g0 = 2u * p, g1 = g0 + 1u, k0 = kbase + p * 64u + l16, qo = 16u + p * 32u + l16;\n"
"                #define DEC_D4(BL,SC,D,DM,W0,W1,W2,W3) do { \\\n"
"                    uint _qa=(BL)[qo], _qb=(BL)[qo+16u]; \\\n"
"                    uint _s0=g0<4u?((SC)[g0]&63u):(((SC)[g0+4u]&15u)|(((SC)[g0-4u]>>6u)<<4u)); \\\n"
"                    uint _m0=g0<4u?((SC)[g0+4u]&63u):(((SC)[g0+4u]>>4u)|(((SC)[g0]>>6u)<<4u)); \\\n"
"                    uint _s1=g1<4u?((SC)[g1]&63u):(((SC)[g1+4u]&15u)|(((SC)[g1-4u]>>6u)<<4u)); \\\n"
"                    uint _m1=g1<4u?((SC)[g1+4u]&63u):(((SC)[g1+4u]>>4u)|(((SC)[g1]>>6u)<<4u)); \\\n"
"                    float _a0=(D)*(float)_s0, _b0=(DM)*(float)_m0, _a1=(D)*(float)_s1, _b1=(DM)*(float)_m1; \\\n"
"                    W0=_a0*(float)(_qa&15u)-_b0; W1=_a1*(float)(_qa>>4u)-_b1; \\\n"
"                    W2=_a0*(float)(_qb&15u)-_b0; W3=_a1*(float)(_qb>>4u)-_b1; \\\n"
"                } while (0)\n"
"                float wa0,wa1,wa2,wa3, wb0,wb1,wb2,wb3;\n"
"                DEC_D4(ba,sca,da,dma,wa0,wa1,wa2,wa3);\n"
"                DEC_D4(bb,scb,db,dmb,wb0,wb1,wb2,wb3);\n"
"                #undef DEC_D4\n"
"                const __global float *p0 = sg_all + x0 + k0, *p1 = sg_all + x1 + k0;\n"
"                const __global float *p2 = sg_all + x2 + k0, *p3 = sg_all + x3 + k0;\n"
"                if (wide) {\n"
"                    const __global float *p4 = sg_all + x4 + k0, *p5 = sg_all + x5 + k0;\n"
"                    const __global float *p6 = sg_all + x6 + k0, *p7 = sg_all + x7 + k0;\n"
"                    #define ST_D48(OFF,WA,WB) do { \\\n"
"                        float _v0=p0[OFF],_v1=p1[OFF],_v2=p2[OFF],_v3=p3[OFF],_v4=p4[OFF],_v5=p5[OFF],_v6=p6[OFF],_v7=p7[OFF]; \\\n"
"                        a0+=(WA)*_v0; a1+=(WA)*_v1; a2+=(WA)*_v2; a3+=(WA)*_v3; a4+=(WA)*_v4; a5+=(WA)*_v5; a6+=(WA)*_v6; a7+=(WA)*_v7; \\\n"
"                        b0+=(WB)*_v0; b1+=(WB)*_v1; b2+=(WB)*_v2; b3+=(WB)*_v3; b4+=(WB)*_v4; b5+=(WB)*_v5; b6+=(WB)*_v6; b7+=(WB)*_v7; \\\n"
"                    } while (0)\n"
"                    ST_D48(0,wa0,wb0); ST_D48(32,wa1,wb1); ST_D48(16,wa2,wb2); ST_D48(48,wa3,wb3);\n"
"                    #undef ST_D48\n"
"                } else {\n"
"                    #define ST_D44(OFF,WA,WB) do { \\\n"
"                        float _v0=p0[OFF],_v1=p1[OFF],_v2=p2[OFF],_v3=p3[OFF]; \\\n"
"                        a0+=(WA)*_v0; a1+=(WA)*_v1; a2+=(WA)*_v2; a3+=(WA)*_v3; \\\n"
"                        b0+=(WB)*_v0; b1+=(WB)*_v1; b2+=(WB)*_v2; b3+=(WB)*_v3; \\\n"
"                    } while (0)\n"
"                    ST_D44(0,wa0,wb0); ST_D44(32,wa1,wb1); ST_D44(16,wa2,wb2); ST_D44(48,wa3,wb3);\n"
"                    #undef ST_D44\n"
"                }\n"
"            }\n"
"        }\n"
"    }\n"
"    lsum[ly][0][l16]=a0; lsum[ly][1][l16]=a1; lsum[ly][2][l16]=a2; lsum[ly][3][l16]=a3;\n"
"    lsum[ly][4][l16]=a4; lsum[ly][5][l16]=a5; lsum[ly][6][l16]=a6; lsum[ly][7][l16]=a7;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (l16 < cnt && has0) {\n"
"        float s = 0.0f;\n"
"        for (uint i = 0u; i < 16u; ++i) s += lsum[ly][l16][i];\n"
"        dn_tmp[(size_t)l_rj[l16] * (size_t)n_out + n0] = s;\n"
"    }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    lsum[ly][0][l16]=b0; lsum[ly][1][l16]=b1; lsum[ly][2][l16]=b2; lsum[ly][3][l16]=b3;\n"
"    lsum[ly][4][l16]=b4; lsum[ly][5][l16]=b5; lsum[ly][6][l16]=b6; lsum[ly][7][l16]=b7;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (l16 < cnt && has1) {\n"
"        float s = 0.0f;\n"
"        for (uint i = 0u; i < 16u; ++i) s += lsum[ly][l16][i];\n"
"        dn_tmp[(size_t)l_rj[l16] * (size_t)n_out + (n0 + 1u)] = s;\n"
"    }\n"
"#else\n"
"    (void)d_exps; (void)sg_all; (void)dn_tmp;\n"
"    (void)grp_rj; (void)chunk_e; (void)chunk_off; (void)chunk_cnt; (void)n_chunks_buf;\n"
"    (void)n_out; (void)k_in; (void)expert_bytes;\n"
"#endif\n"
"}\n"
"\n"
"__kernel void ikc_real_moe_down_q6_k_batched(__global const uchar *d_exps,\n"
"                                             __global const float *sg_all,\n"
"                                             __global float *dn_tmp,\n"
"                                             __global const uint *grp_rj,\n"
"                                             __global const uint *chunk_e,\n"
"                                             __global const uint *chunk_off,\n"
"                                             __global const uint *chunk_cnt,\n"
"                                             __global const uint *n_chunks_buf,\n"
"                                             uint n_out, uint k_in,\n"
"                                             ulong expert_bytes) {\n"
"#ifdef IKC_HAVE_WAVE32_LDS\n"
"    __local float lsum[8][8][32];\n"
"    __local uint l_rj[8];\n"
"    const uint lid = get_local_id(0), w = lid >> 5u, lane = lid & 31u;\n"
"    const uint is = lane >> 4u;\n"
"    const uint n0 = get_group_id(0) * 16u + w * 2u, cid = get_group_id(1);\n"
"    if (cid >= n_chunks_buf[0]) return;\n"
"    const uint e = chunk_e[cid], off = chunk_off[cid], cnt = chunk_cnt[cid];\n"
"    const uint nb = k_in / 256u, rbytes = nb * 210u;\n"
"    const int has0 = (n0 < n_out), has1 = (n0 + 1u < n_out);\n"
"    if (lid < cnt) l_rj[lid] = grp_rj[off + lid];\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f,a4=0.0f,a5=0.0f,a6=0.0f,a7=0.0f;\n"
"    float b0=0.0f,b1=0.0f,b2=0.0f,b3=0.0f,b4=0.0f,b5=0.0f,b6=0.0f,b7=0.0f;\n"
"    if (has0) {\n"
"        const __global uchar *rw0 = d_exps + (ulong)e * expert_bytes + (ulong)n0 * (ulong)rbytes;\n"
"        const __global uchar *rw1 = rw0 + (ulong)(has1 ? rbytes : 0u);\n"
"        const uint x0 = l_rj[0] * k_in;\n"
"        const uint x1 = cnt > 1u ? l_rj[1] * k_in : x0;\n"
"        const uint x2 = cnt > 2u ? l_rj[2] * k_in : x0;\n"
"        const uint x3 = cnt > 3u ? l_rj[3] * k_in : x0;\n"
"        const uint x4 = cnt > 4u ? l_rj[4] * k_in : x0;\n"
"        const uint x5 = cnt > 5u ? l_rj[5] * k_in : x0;\n"
"        const uint x6 = cnt > 6u ? l_rj[6] * k_in : x0;\n"
"        const uint x7 = cnt > 7u ? l_rj[7] * k_in : x0;\n"
"        const int wide = (cnt > 4u);\n"
"        for (uint sb = 0u; sb < nb; ++sb) {\n"
"            const uint kbase = sb * 256u, sb_off = sb * 210u;\n"
"            const __global uchar *ba = rw0 + sb_off, *bb = rw1 + sb_off;\n"
"            float da = vload_half(0, (const __global half *)(ba + 208u));\n"
"            float db = vload_half(0, (const __global half *)(bb + 208u));\n"
"            const __global char *sca = (const __global char *)(ba + 192u);\n"
"            const __global char *scb = (const __global char *)(bb + 192u);\n"
"            for (uint hb = 0u; hb < 2u; ++hb) {\n"
"                uint cb = kbase + hb * 128u + lane;\n"
"                #define DEC_D6(BL,SC,D,W0,W1,W2,W3) do { \\\n"
"                    uint _ql0=(BL)[64u*hb+lane], _ql1=(BL)[64u*hb+32u+lane], _qh0=(BL)[128u+32u*hb+lane]; \\\n"
"                    const __global char *_sch=(SC)+8u*hb+is; \\\n"
"                    W0=((D)*(float)_sch[0])*(float)((int)((_ql0&15u)|(((_qh0>>0u)&3u)<<4u))-32); \\\n"
"                    W1=((D)*(float)_sch[2])*(float)((int)((_ql1&15u)|(((_qh0>>2u)&3u)<<4u))-32); \\\n"
"                    W2=((D)*(float)_sch[4])*(float)((int)(((_ql0>>4u)&15u)|(((_qh0>>4u)&3u)<<4u))-32); \\\n"
"                    W3=((D)*(float)_sch[6])*(float)((int)(((_ql1>>4u)&15u)|(((_qh0>>6u)&3u)<<4u))-32); \\\n"
"                } while (0)\n"
"                float wa0,wa1,wa2,wa3, wb0,wb1,wb2,wb3;\n"
"                DEC_D6(ba,sca,da,wa0,wa1,wa2,wa3);\n"
"                DEC_D6(bb,scb,db,wb0,wb1,wb2,wb3);\n"
"                #undef DEC_D6\n"
"                const __global float *p0 = sg_all + x0 + cb, *p1 = sg_all + x1 + cb;\n"
"                const __global float *p2 = sg_all + x2 + cb, *p3 = sg_all + x3 + cb;\n"
"                if (wide) {\n"
"                    const __global float *p4 = sg_all + x4 + cb, *p5 = sg_all + x5 + cb;\n"
"                    const __global float *p6 = sg_all + x6 + cb, *p7 = sg_all + x7 + cb;\n"
"                    #define ST_D68(OFF,WA,WB) do { \\\n"
"                        float _v0=p0[OFF],_v1=p1[OFF],_v2=p2[OFF],_v3=p3[OFF],_v4=p4[OFF],_v5=p5[OFF],_v6=p6[OFF],_v7=p7[OFF]; \\\n"
"                        a0+=(WA)*_v0; a1+=(WA)*_v1; a2+=(WA)*_v2; a3+=(WA)*_v3; a4+=(WA)*_v4; a5+=(WA)*_v5; a6+=(WA)*_v6; a7+=(WA)*_v7; \\\n"
"                        b0+=(WB)*_v0; b1+=(WB)*_v1; b2+=(WB)*_v2; b3+=(WB)*_v3; b4+=(WB)*_v4; b5+=(WB)*_v5; b6+=(WB)*_v6; b7+=(WB)*_v7; \\\n"
"                    } while (0)\n"
"                    ST_D68(0,wa0,wb0); ST_D68(32,wa1,wb1); ST_D68(64,wa2,wb2); ST_D68(96,wa3,wb3);\n"
"                    #undef ST_D68\n"
"                } else {\n"
"                    #define ST_D64(OFF,WA,WB) do { \\\n"
"                        float _v0=p0[OFF],_v1=p1[OFF],_v2=p2[OFF],_v3=p3[OFF]; \\\n"
"                        a0+=(WA)*_v0; a1+=(WA)*_v1; a2+=(WA)*_v2; a3+=(WA)*_v3; \\\n"
"                        b0+=(WB)*_v0; b1+=(WB)*_v1; b2+=(WB)*_v2; b3+=(WB)*_v3; \\\n"
"                    } while (0)\n"
"                    ST_D64(0,wa0,wb0); ST_D64(32,wa1,wb1); ST_D64(64,wa2,wb2); ST_D64(96,wa3,wb3);\n"
"                    #undef ST_D64\n"
"                }\n"
"            }\n"
"        }\n"
"    }\n"
"    lsum[w][0][lane]=a0; lsum[w][1][lane]=a1; lsum[w][2][lane]=a2; lsum[w][3][lane]=a3;\n"
"    lsum[w][4][lane]=a4; lsum[w][5][lane]=a5; lsum[w][6][lane]=a6; lsum[w][7][lane]=a7;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (lane < cnt && has0) {\n"
"        float s = 0.0f;\n"
"        for (uint i = 0u; i < 32u; ++i) s += lsum[w][lane][i];\n"
"        dn_tmp[(size_t)l_rj[lane] * (size_t)n_out + n0] = s;\n"
"    }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    lsum[w][0][lane]=b0; lsum[w][1][lane]=b1; lsum[w][2][lane]=b2; lsum[w][3][lane]=b3;\n"
"    lsum[w][4][lane]=b4; lsum[w][5][lane]=b5; lsum[w][6][lane]=b6; lsum[w][7][lane]=b7;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (lane < cnt && has1) {\n"
"        float s = 0.0f;\n"
"        for (uint i = 0u; i < 32u; ++i) s += lsum[w][lane][i];\n"
"        dn_tmp[(size_t)l_rj[lane] * (size_t)n_out + (n0 + 1u)] = s;\n"
"    }\n"
"#else\n"
"    (void)d_exps; (void)sg_all; (void)dn_tmp;\n"
"    (void)grp_rj; (void)chunk_e; (void)chunk_off; (void)chunk_cnt; (void)n_chunks_buf;\n"
"    (void)n_out; (void)k_in; (void)expert_bytes;\n"
"#endif\n"
"}\n"
"\n"
/* Batched M>1 dense Q4_K / Q6_K GEMM (2 output rows x up to 8 tokens/tile, 1-bar/row, exact order). */
"__kernel void ikc_real_gemm_q4_k_m8(__global const uchar *packed,\n"
"                                    __global const float *x, __global float *y,\n"
"                                    uint out_rows, uint in_cols, uint rows) {\n"
"#ifdef IKC_HAVE_WAVE32_LDS\n"
"    __local float lsum[8][8][16];\n"
"    const uint lid = get_local_id(0), ly = lid >> 4u, l16 = lid & 15u;\n"
"    const uint n0 = get_group_id(0) * 16u + ly * 2u;\n"
"    const uint r0 = get_group_id(1) * 8u;\n"
"    const uint cnt = rows > r0 ? ((rows - r0) > 8u ? 8u : (rows - r0)) : 0u;\n"
"    const uint nb = in_cols / 256u, rbytes = nb * 144u;\n"
"    const int has0 = (n0 < out_rows && cnt > 0u), has1 = (n0 + 1u < out_rows && cnt > 0u);\n"
"    float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f,a4=0.0f,a5=0.0f,a6=0.0f,a7=0.0f;\n"
"    float b0=0.0f,b1=0.0f,b2=0.0f,b3=0.0f,b4=0.0f,b5=0.0f,b6=0.0f,b7=0.0f;\n"
"    if (has0) {\n"
"        const __global uchar *rw0 = packed + (size_t)n0 * (size_t)rbytes;\n"
"        const __global uchar *rw1 = rw0 + (size_t)(has1 ? rbytes : 0u);\n"
"        const uint x0 = r0 * in_cols;\n"
"        const uint x1 = cnt > 1u ? (r0 + 1u) * in_cols : x0;\n"
"        const uint x2 = cnt > 2u ? (r0 + 2u) * in_cols : x0;\n"
"        const uint x3 = cnt > 3u ? (r0 + 3u) * in_cols : x0;\n"
"        const uint x4 = cnt > 4u ? (r0 + 4u) * in_cols : x0;\n"
"        const uint x5 = cnt > 5u ? (r0 + 5u) * in_cols : x0;\n"
"        const uint x6 = cnt > 6u ? (r0 + 6u) * in_cols : x0;\n"
"        const uint x7 = cnt > 7u ? (r0 + 7u) * in_cols : x0;\n"
"        const int wide = (cnt > 4u);\n"
"        for (uint sb = 0u; sb < nb; ++sb) {\n"
"            const uint kbase = sb * 256u, sb_off = sb * 144u;\n"
"            const __global uchar *ba = rw0 + sb_off, *bb = rw1 + sb_off;\n"
"            const __global uchar *sca = ba + 4u, *scb = bb + 4u;\n"
"            float da = vload_half(0, (const __global half *)ba), dma = vload_half(0, (const __global half *)(ba + 2u));\n"
"            float db = vload_half(0, (const __global half *)bb), dmb = vload_half(0, (const __global half *)(bb + 2u));\n"
"            for (uint p = 0u; p < 4u; ++p) {\n"
"                uint g0 = 2u * p, g1 = g0 + 1u, k0 = kbase + p * 64u + l16, qo = 16u + p * 32u + l16;\n"
"                #define DEC_G4(BL,SC,D,DM,W0,W1,W2,W3) do { \\\n"
"                    uint _qa=(BL)[qo], _qb=(BL)[qo+16u]; \\\n"
"                    uint _s0=g0<4u?((SC)[g0]&63u):(((SC)[g0+4u]&15u)|(((SC)[g0-4u]>>6u)<<4u)); \\\n"
"                    uint _m0=g0<4u?((SC)[g0+4u]&63u):(((SC)[g0+4u]>>4u)|(((SC)[g0]>>6u)<<4u)); \\\n"
"                    uint _s1=g1<4u?((SC)[g1]&63u):(((SC)[g1+4u]&15u)|(((SC)[g1-4u]>>6u)<<4u)); \\\n"
"                    uint _m1=g1<4u?((SC)[g1+4u]&63u):(((SC)[g1+4u]>>4u)|(((SC)[g1]>>6u)<<4u)); \\\n"
"                    float _a0=(D)*(float)_s0, _b0=(DM)*(float)_m0, _a1=(D)*(float)_s1, _b1=(DM)*(float)_m1; \\\n"
"                    W0=_a0*(float)(_qa&15u)-_b0; W1=_a1*(float)(_qa>>4u)-_b1; \\\n"
"                    W2=_a0*(float)(_qb&15u)-_b0; W3=_a1*(float)(_qb>>4u)-_b1; \\\n"
"                } while (0)\n"
"                float wa0,wa1,wa2,wa3, wb0,wb1,wb2,wb3;\n"
"                DEC_G4(ba,sca,da,dma,wa0,wa1,wa2,wa3);\n"
"                DEC_G4(bb,scb,db,dmb,wb0,wb1,wb2,wb3);\n"
"                #undef DEC_G4\n"
"                const __global float *p0 = x + x0 + k0, *p1 = x + x1 + k0;\n"
"                const __global float *p2 = x + x2 + k0, *p3 = x + x3 + k0;\n"
"                if (wide) {\n"
"                    const __global float *p4 = x + x4 + k0, *p5 = x + x5 + k0;\n"
"                    const __global float *p6 = x + x6 + k0, *p7 = x + x7 + k0;\n"
"                    #define ST_G48(OFF,WA,WB) do { \\\n"
"                        float _v0=p0[OFF],_v1=p1[OFF],_v2=p2[OFF],_v3=p3[OFF],_v4=p4[OFF],_v5=p5[OFF],_v6=p6[OFF],_v7=p7[OFF]; \\\n"
"                        a0+=(WA)*_v0; a1+=(WA)*_v1; a2+=(WA)*_v2; a3+=(WA)*_v3; a4+=(WA)*_v4; a5+=(WA)*_v5; a6+=(WA)*_v6; a7+=(WA)*_v7; \\\n"
"                        b0+=(WB)*_v0; b1+=(WB)*_v1; b2+=(WB)*_v2; b3+=(WB)*_v3; b4+=(WB)*_v4; b5+=(WB)*_v5; b6+=(WB)*_v6; b7+=(WB)*_v7; \\\n"
"                    } while (0)\n"
"                    ST_G48(0,wa0,wb0); ST_G48(32,wa1,wb1); ST_G48(16,wa2,wb2); ST_G48(48,wa3,wb3);\n"
"                    #undef ST_G48\n"
"                } else {\n"
"                    #define ST_G44(OFF,WA,WB) do { \\\n"
"                        float _v0=p0[OFF],_v1=p1[OFF],_v2=p2[OFF],_v3=p3[OFF]; \\\n"
"                        a0+=(WA)*_v0; a1+=(WA)*_v1; a2+=(WA)*_v2; a3+=(WA)*_v3; \\\n"
"                        b0+=(WB)*_v0; b1+=(WB)*_v1; b2+=(WB)*_v2; b3+=(WB)*_v3; \\\n"
"                    } while (0)\n"
"                    ST_G44(0,wa0,wb0); ST_G44(32,wa1,wb1); ST_G44(16,wa2,wb2); ST_G44(48,wa3,wb3);\n"
"                    #undef ST_G44\n"
"                }\n"
"            }\n"
"        }\n"
"    }\n"
"    lsum[ly][0][l16]=a0; lsum[ly][1][l16]=a1; lsum[ly][2][l16]=a2; lsum[ly][3][l16]=a3;\n"
"    lsum[ly][4][l16]=a4; lsum[ly][5][l16]=a5; lsum[ly][6][l16]=a6; lsum[ly][7][l16]=a7;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (l16 < cnt && has0) {\n"
"        float s = 0.0f;\n"
"        for (uint i = 0u; i < 16u; ++i) s += lsum[ly][l16][i];\n"
"        y[(size_t)(r0 + l16) * (size_t)out_rows + n0] = s;\n"
"    }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    lsum[ly][0][l16]=b0; lsum[ly][1][l16]=b1; lsum[ly][2][l16]=b2; lsum[ly][3][l16]=b3;\n"
"    lsum[ly][4][l16]=b4; lsum[ly][5][l16]=b5; lsum[ly][6][l16]=b6; lsum[ly][7][l16]=b7;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (l16 < cnt && has1) {\n"
"        float s = 0.0f;\n"
"        for (uint i = 0u; i < 16u; ++i) s += lsum[ly][l16][i];\n"
"        y[(size_t)(r0 + l16) * (size_t)out_rows + (n0 + 1u)] = s;\n"
"    }\n"
"#else\n"
"    (void)packed; (void)x; (void)y; (void)out_rows; (void)in_cols; (void)rows;\n"
"#endif\n"
"}\n"
"\n"
"__kernel void ikc_real_gemm_q6_k_m8(__global const uchar *packed,\n"
"                                    __global const float *x, __global float *y,\n"
"                                    uint out_rows, uint in_cols, uint rows) {\n"
"#ifdef IKC_HAVE_WAVE32_LDS\n"
"    __local float lsum[8][8][32];\n"
"    const uint lid = get_local_id(0), w = lid >> 5u, lane = lid & 31u;\n"
"    const uint is = lane >> 4u;\n"
"    const uint n0 = get_group_id(0) * 16u + w * 2u;\n"
"    const uint r0 = get_group_id(1) * 8u;\n"
"    const uint cnt = rows > r0 ? ((rows - r0) > 8u ? 8u : (rows - r0)) : 0u;\n"
"    const uint nb = in_cols / 256u, rbytes = nb * 210u;\n"
"    const int has0 = (n0 < out_rows && cnt > 0u), has1 = (n0 + 1u < out_rows && cnt > 0u);\n"
"    float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f,a4=0.0f,a5=0.0f,a6=0.0f,a7=0.0f;\n"
"    float b0=0.0f,b1=0.0f,b2=0.0f,b3=0.0f,b4=0.0f,b5=0.0f,b6=0.0f,b7=0.0f;\n"
"    if (has0) {\n"
"        const __global uchar *rw0 = packed + (size_t)n0 * (size_t)rbytes;\n"
"        const __global uchar *rw1 = rw0 + (size_t)(has1 ? rbytes : 0u);\n"
"        const uint x0 = r0 * in_cols;\n"
"        const uint x1 = cnt > 1u ? (r0 + 1u) * in_cols : x0;\n"
"        const uint x2 = cnt > 2u ? (r0 + 2u) * in_cols : x0;\n"
"        const uint x3 = cnt > 3u ? (r0 + 3u) * in_cols : x0;\n"
"        const uint x4 = cnt > 4u ? (r0 + 4u) * in_cols : x0;\n"
"        const uint x5 = cnt > 5u ? (r0 + 5u) * in_cols : x0;\n"
"        const uint x6 = cnt > 6u ? (r0 + 6u) * in_cols : x0;\n"
"        const uint x7 = cnt > 7u ? (r0 + 7u) * in_cols : x0;\n"
"        const int wide = (cnt > 4u);\n"
"        for (uint sb = 0u; sb < nb; ++sb) {\n"
"            const uint kbase = sb * 256u, sb_off = sb * 210u;\n"
"            const __global uchar *ba = rw0 + sb_off, *bb = rw1 + sb_off;\n"
"            float da = vload_half(0, (const __global half *)(ba + 208u));\n"
"            float db = vload_half(0, (const __global half *)(bb + 208u));\n"
"            const __global char *sca = (const __global char *)(ba + 192u);\n"
"            const __global char *scb = (const __global char *)(bb + 192u);\n"
"            for (uint hb = 0u; hb < 2u; ++hb) {\n"
"                uint cb = kbase + hb * 128u + lane;\n"
"                #define DEC_G6(BL,SC,D,W0,W1,W2,W3) do { \\\n"
"                    uint _ql0=(BL)[64u*hb+lane], _ql1=(BL)[64u*hb+32u+lane], _qh0=(BL)[128u+32u*hb+lane]; \\\n"
"                    const __global char *_sch=(SC)+8u*hb+is; \\\n"
"                    W0=((D)*(float)_sch[0])*(float)((int)((_ql0&15u)|(((_qh0>>0u)&3u)<<4u))-32); \\\n"
"                    W1=((D)*(float)_sch[2])*(float)((int)((_ql1&15u)|(((_qh0>>2u)&3u)<<4u))-32); \\\n"
"                    W2=((D)*(float)_sch[4])*(float)((int)(((_ql0>>4u)&15u)|(((_qh0>>4u)&3u)<<4u))-32); \\\n"
"                    W3=((D)*(float)_sch[6])*(float)((int)(((_ql1>>4u)&15u)|(((_qh0>>6u)&3u)<<4u))-32); \\\n"
"                } while (0)\n"
"                float wa0,wa1,wa2,wa3, wb0,wb1,wb2,wb3;\n"
"                DEC_G6(ba,sca,da,wa0,wa1,wa2,wa3);\n"
"                DEC_G6(bb,scb,db,wb0,wb1,wb2,wb3);\n"
"                #undef DEC_G6\n"
"                const __global float *p0 = x + x0 + cb, *p1 = x + x1 + cb;\n"
"                const __global float *p2 = x + x2 + cb, *p3 = x + x3 + cb;\n"
"                if (wide) {\n"
"                    const __global float *p4 = x + x4 + cb, *p5 = x + x5 + cb;\n"
"                    const __global float *p6 = x + x6 + cb, *p7 = x + x7 + cb;\n"
"                    #define ST_G68(OFF,WA,WB) do { \\\n"
"                        float _v0=p0[OFF],_v1=p1[OFF],_v2=p2[OFF],_v3=p3[OFF],_v4=p4[OFF],_v5=p5[OFF],_v6=p6[OFF],_v7=p7[OFF]; \\\n"
"                        a0+=(WA)*_v0; a1+=(WA)*_v1; a2+=(WA)*_v2; a3+=(WA)*_v3; a4+=(WA)*_v4; a5+=(WA)*_v5; a6+=(WA)*_v6; a7+=(WA)*_v7; \\\n"
"                        b0+=(WB)*_v0; b1+=(WB)*_v1; b2+=(WB)*_v2; b3+=(WB)*_v3; b4+=(WB)*_v4; b5+=(WB)*_v5; b6+=(WB)*_v6; b7+=(WB)*_v7; \\\n"
"                    } while (0)\n"
"                    ST_G68(0,wa0,wb0); ST_G68(32,wa1,wb1); ST_G68(64,wa2,wb2); ST_G68(96,wa3,wb3);\n"
"                    #undef ST_G68\n"
"                } else {\n"
"                    #define ST_G64(OFF,WA,WB) do { \\\n"
"                        float _v0=p0[OFF],_v1=p1[OFF],_v2=p2[OFF],_v3=p3[OFF]; \\\n"
"                        a0+=(WA)*_v0; a1+=(WA)*_v1; a2+=(WA)*_v2; a3+=(WA)*_v3; \\\n"
"                        b0+=(WB)*_v0; b1+=(WB)*_v1; b2+=(WB)*_v2; b3+=(WB)*_v3; \\\n"
"                    } while (0)\n"
"                    ST_G64(0,wa0,wb0); ST_G64(32,wa1,wb1); ST_G64(64,wa2,wb2); ST_G64(96,wa3,wb3);\n"
"                    #undef ST_G64\n"
"                }\n"
"            }\n"
"        }\n"
"    }\n"
"    lsum[w][0][lane]=a0; lsum[w][1][lane]=a1; lsum[w][2][lane]=a2; lsum[w][3][lane]=a3;\n"
"    lsum[w][4][lane]=a4; lsum[w][5][lane]=a5; lsum[w][6][lane]=a6; lsum[w][7][lane]=a7;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (lane < cnt && has0) {\n"
"        float s = 0.0f;\n"
"        for (uint i = 0u; i < 32u; ++i) s += lsum[w][lane][i];\n"
"        y[(size_t)(r0 + lane) * (size_t)out_rows + n0] = s;\n"
"    }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    lsum[w][0][lane]=b0; lsum[w][1][lane]=b1; lsum[w][2][lane]=b2; lsum[w][3][lane]=b3;\n"
"    lsum[w][4][lane]=b4; lsum[w][5][lane]=b5; lsum[w][6][lane]=b6; lsum[w][7][lane]=b7;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (lane < cnt && has1) {\n"
"        float s = 0.0f;\n"
"        for (uint i = 0u; i < 32u; ++i) s += lsum[w][lane][i];\n"
"        y[(size_t)(r0 + lane) * (size_t)out_rows + (n0 + 1u)] = s;\n"
"    }\n"
"#else\n"
"    (void)packed; (void)x; (void)y; (void)out_rows; (void)in_cols; (void)rows;\n"
"#endif\n"
"}\n"
"\n"
"__kernel void ikc_real_moe_down_ordered_reduce(__global const float *dn_tmp,\n"
"                                               __global const float *sel_w,\n"
"                                               __global float *moe_acc,\n"
"                                               uint top_k, uint n_out, uint rows) {\n"
"    const uint n = get_global_id(0), r = get_global_id(1);\n"
"    if (n >= n_out || r >= rows) return;\n"
"    float total = 0.0f;\n"
"    const size_t base = (size_t)r * (size_t)top_k;\n"
"    for (uint j = 0u; j < top_k; ++j) {\n"
"        size_t rj = base + (size_t)j;\n"
"        total += sel_w[rj] * dn_tmp[rj * (size_t)n_out + n];\n"
"    }\n"
"    moe_acc[(size_t)r * (size_t)n_out + n] = total;\n"
"}\n"
"\n"
/* Multi-WG wave32 float4 router GEMV + parallel 64-lane softmax/top-k (zero private spill). */
"__kernel void ikc_real_moe_router_logits_f32(__global const float *xn,\n"
"                                             __global const float *router,\n"
"                                             __global float *logits,\n"
"                                             uint E, uint H) {\n"
"#ifdef IKC_HAVE_WAVE32_LDS\n"
"    __local float lsum[4][32];\n"
"    const uint lid = get_local_id(0), w = lid >> 5u, lane = lid & 31u;\n"
"    const uint e = get_group_id(0) * 4u + w, r = get_group_id(1);\n"
"    const uint H4 = H >> 2u;\n"
"    float dot = 0.0f;\n"
"    if (e < E) {\n"
"        const __global float *rw = router + (size_t)e * (size_t)H;\n"
"        const __global float *xr = xn + (size_t)r * (size_t)H;\n"
"        for (uint k4 = lane; k4 < H4; k4 += 32u) {\n"
"            float4 wv = vload4(k4, rw);\n"
"            float4 xv = vload4(k4, xr);\n"
"            dot += wv.x * xv.x + wv.y * xv.y + wv.z * xv.z + wv.w * xv.w;\n"
"        }\n"
"        for (uint k = (H4 << 2u) + lane; k < H; k += 32u) dot += rw[k] * xr[k];\n"
"    }\n"
"    lsum[w][lane] = dot;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    if (lane == 0u && e < E) {\n"
"        float s = 0.0f;\n"
"        for (uint i = 0u; i < 32u; ++i) s += lsum[w][i];\n"
"        logits[(size_t)r * (size_t)E + e] = s;\n"
"    }\n"
"#else\n"
"    (void)xn; (void)router; (void)logits; (void)E; (void)H;\n"
"#endif\n"
"}\n"
"\n"
"__kernel void ikc_real_moe_topk_from_logits(__global const float *in_logits,\n"
"                                            __global uint *sel_id,\n"
"                                            __global float *sel_w,\n"
"                                            uint E, uint top_k, uint renorm) {\n"
"#ifdef IKC_HAVE_WAVE32_LDS\n"
"    __local float lg[256];\n"
"    __local uchar used[256];\n"
"    __local float rv[64];\n"
"    __local uint ri[64];\n"
"    __local float sel_p[16];\n"
"    __local uint sel_e[16];\n"
"    __local uint s_fail;\n"
"    const uint r = get_group_id(1), lid = get_local_id(0);\n"
"    uint lfail = 0u;\n"
"    float lmax = as_float(0xff800000u);\n"
"    if (lid == 0u) s_fail = 0u;\n"
"    for (uint e = lid; e < E; e += 64u) {\n"
"        float l = in_logits[(size_t)r * (size_t)E + e];\n"
"        if (!isfinite(l)) lfail = 1u;\n"
"        else if (l > lmax) lmax = l;\n"
"        lg[e] = l;\n"
"        used[e] = (uchar)0;\n"
"    }\n"
"    rv[lid] = lmax;\n"
"    ri[lid] = lfail;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    for (uint s = 32u; s > 0u; s >>= 1u) {\n"
"        if (lid < s) {\n"
"            if (rv[lid + s] > rv[lid]) rv[lid] = rv[lid + s];\n"
"            ri[lid] |= ri[lid + s];\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    {\n"
"        float m_max = rv[0];\n"
"        uint fail = ri[0];\n"
"        float lsum = 0.0f;\n"
"        uint pfail = 0u;\n"
"        for (uint e = lid; e < E; e += 64u) {\n"
"            float p = fail ? 0.0f : exp(lg[e] - m_max);\n"
"            if (!isfinite(p)) pfail = 1u;\n"
"            lg[e] = p;\n"
"            lsum += p;\n"
"        }\n"
"        rv[lid] = lsum;\n"
"        ri[lid] = pfail;\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        for (uint s = 32u; s > 0u; s >>= 1u) {\n"
"            if (lid < s) { rv[lid] += rv[lid + s]; ri[lid] |= ri[lid + s]; }\n"
"            barrier(CLK_LOCAL_MEM_FENCE);\n"
"        }\n"
"        {\n"
"            float denom = rv[0];\n"
"            uint f2 = fail | ri[0] | ((!isfinite(denom) || !(denom > 0.0f)) ? 1u : 0u);\n"
"            uint dfail = 0u;\n"
"            if (!f2) {\n"
"                for (uint e = lid; e < E; e += 64u) {\n"
"                    float v = lg[e] / denom;\n"
"                    if (!isfinite(v)) dfail = 1u;\n"
"                    lg[e] = v;\n"
"                }\n"
"            }\n"
"            ri[lid] = dfail;\n"
"            barrier(CLK_LOCAL_MEM_FENCE);\n"
"            for (uint s = 32u; s > 0u; s >>= 1u) {\n"
"                if (lid < s) ri[lid] |= ri[lid + s];\n"
"                barrier(CLK_LOCAL_MEM_FENCE);\n"
"            }\n"
"            if (lid == 0u) s_fail = f2 | ri[0];\n"
"        }\n"
"    }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    for (uint j = 0u; j < top_k && j < 16u; ++j) {\n"
"        float best = -1.0f;\n"
"        uint best_e = 0xffffffffu;\n"
"        for (uint e = lid; e < E; e += 64u) {\n"
"            if (used[e]) continue;\n"
"            float v = lg[e];\n"
"            if (best_e == 0xffffffffu || v > best || (v == best && e < best_e)) {\n"
"                best = v; best_e = e;\n"
"            }\n"
"        }\n"
"        rv[lid] = best;\n"
"        ri[lid] = best_e;\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        for (uint s = 32u; s > 0u; s >>= 1u) {\n"
"            if (lid < s) {\n"
"                float v1 = rv[lid + s];\n"
"                uint i1 = ri[lid + s], i0 = ri[lid];\n"
"                if (i1 != 0xffffffffu && (i0 == 0xffffffffu || v1 > rv[lid] || (v1 == rv[lid] && i1 < i0))) {\n"
"                    rv[lid] = v1; ri[lid] = i1;\n"
"                }\n"
"            }\n"
"            barrier(CLK_LOCAL_MEM_FENCE);\n"
"        }\n"
"        if (lid == 0u) {\n"
"            uint be = ri[0];\n"
"            float bp = rv[0];\n"
"            if (be == 0xffffffffu || !isfinite(bp)) { s_fail = 1u; be = 0u; bp = 0.0f; }\n"
"            used[be] = (uchar)1;\n"
"            sel_e[j] = be;\n"
"            sel_p[j] = bp;\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    if (lid == 0u) {\n"
"        uint fail = s_fail;\n"
"        float wsum = 0.0f;\n"
"        for (uint j = 0u; j < top_k && j < 16u; ++j) wsum += sel_p[j];\n"
"        if (renorm != 0u) {\n"
"            if (!isfinite(wsum) || !(wsum > 0.0f)) fail = 1u;\n"
"            else {\n"
"                for (uint j = 0u; j < top_k && j < 16u; ++j) {\n"
"                    sel_p[j] = sel_p[j] / wsum;\n"
"                    if (!isfinite(sel_p[j])) fail = 1u;\n"
"                }\n"
"            }\n"
"        }\n"
"        for (uint j = 0u; j < top_k; ++j) {\n"
"            sel_id[(size_t)r * (size_t)top_k + j] = fail ? 0u : sel_e[j];\n"
"            sel_w[(size_t)r * (size_t)top_k + j] = fail ? as_float(0x7fc00000u) : sel_p[j];\n"
"        }\n"
"    }\n"
"#else\n"
"    (void)in_logits; (void)sel_id; (void)sel_w; (void)E; (void)top_k; (void)renorm;\n"
"#endif\n"
"}\n"
"\n"
"__kernel void ikc_real_rope(__global float *buf, uint stride, uint heads,\n"
"                           uint head_dim, uint rows, ulong position,\n"
"                           float theta, uint neox) {\n"
"    uint hhd = head_dim / 2u;\n"
"    uint pairs_per_row = heads * hhd;\n"
"    uint idx = get_global_id(0);\n"
"    uint r, rem, i, head;\n"
"    size_t off, off2;\n"
"    float freq, ang, cs, sn, q0, q1;\n"
"    if (idx >= rows * pairs_per_row) return;\n"
"    r = idx / pairs_per_row;\n"
"    rem = idx % pairs_per_row;\n"
"    i = rem % hhd;\n"
"    head = rem / hhd;\n"
"    off = (size_t)r * (size_t)stride + (size_t)head * (size_t)head_dim;\n"
"    if (neox) {\n"
"        off2 = off + (size_t)i + (size_t)hhd;\n"
"        off = off + (size_t)i;\n"
"    } else {\n"
"        off2 = off + (size_t)(2u * i) + 1u;\n"
"        off = off + (size_t)(2u * i);\n"
"    }\n"
"    freq = 1.0f / pow(theta, (float)(2u * i) / (float)head_dim);\n"
"    ang = (float)(position + (ulong)r) * freq;\n"
"    cs = cos(ang); sn = sin(ang);\n"
"    q0 = buf[off]; q1 = buf[off2];\n"
"    buf[off] = q0 * cs - q1 * sn;\n"
"    buf[off2] = q0 * sn + q1 * cs;\n"
"}\n"
"\n"
/* Fused output_norm RMSNorm + lm_head matvec/argmax (IKRW v3 lm_head_v1). */
"static inline float lm_row_partial(__global const uchar *packed, __global const float *xn,\n"
"                           uint v, uint type, uint in_cols, uint sg, uint lane, uint lid) {\n"
"    float acc = 0.0f;\n"
"    if (type == 0u) {\n"
"        const __global float *wrow = (const __global float *)(packed + (size_t)v * (size_t)in_cols * 4u);\n"
"        for (uint k = lid; k < in_cols; k += 64u) acc += wrow[k] * xn[k];\n"
"    } else if (type == 1u) {\n"
"        const __global ushort *wrow = (const __global ushort *)(packed + (size_t)v * (size_t)in_cols * 2u);\n"
"        for (uint k = lid; k < in_cols; k += 64u) acc += decode_scale(wrow[k]) * xn[k];\n"
"    } else if (type == 8u) {\n"
"        uint nb = in_cols / 32u;\n"
"        const __global uchar *row_w = packed + (size_t)v * (size_t)nb * 34u;\n"
"        for (uint sb = sg; sb < nb; sb += 4u)\n"
"            acc += q8_0_lane_sb(row_w + (size_t)sb * 34u, xn + sb * 32u, lane);\n"
"    } else if (type == 6u) {\n"
"        uint nb = in_cols / 32u;\n"
"        const __global uchar *row_w = packed + (size_t)v * (size_t)nb * 22u;\n"
"        for (uint sb = sg; sb < nb; sb += 4u)\n"
"            acc += q5_0_lane_sb(row_w + (size_t)sb * 22u, xn + sb * 32u, lane);\n"
"    } else if (type == 7u) {\n"
"        uint nb = in_cols / 32u;\n"
"        const __global uchar *row_w = packed + (size_t)v * (size_t)nb * 24u;\n"
"        for (uint sb = sg; sb < nb; sb += 4u)\n"
"            acc += q5_1_lane_sb(row_w + (size_t)sb * 24u, xn + sb * 32u, lane);\n"
"    } else if (type == 12u) {\n"
"        uint nb = in_cols / 256u;\n"
"        const __global uchar *row_w = packed + (size_t)v * (size_t)nb * 144u;\n"
"        for (uint sb = sg; sb < nb; sb += 4u)\n"
"            acc += q4_k_lane_sb(row_w + (size_t)sb * 144u, xn + sb * 256u, lane);\n"
"    } else {\n"
"        uint nb = in_cols / 256u;\n"
"        const __global uchar *row_w = packed + (size_t)v * (size_t)nb * 210u;\n"
"        for (uint sb = sg; sb < nb; sb += 4u)\n"
"            acc += q6_k_lane_sb(row_w + (size_t)sb * 210u, xn + sb * 256u, lane);\n"
"    }\n"
"    return acc;\n"
"}\n"
"\n"
"__kernel void ikc_lm_rmsnorm(__global const float *x, __global const float *w,\n"
"                            __global float *out, uint h, uint rows, float eps,\n"
"                            __global uint *lm_out) {\n"
"    __local float lsum[64];\n"
"    __local uint lbad[64];\n"
"    __local float linv;\n"
"    const uint lid = get_local_id(0);\n"
"    const __global float *xl = x + (size_t)(rows - 1u) * (size_t)h;\n"
"    float ms = 0.0f;\n"
"    uint bad = 0u;\n"
"    for (uint k = lid; k < h; k += 64u) {\n"
"        float v = xl[k];\n"
"        float wv = w[k];\n"
"        if (!isfinite(v) || !isfinite(wv)) bad = 1u;\n"
"        ms += v * v;\n"
"    }\n"
"    lsum[lid] = ms;\n"
"    lbad[lid] = bad;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    for (uint s = 32u; s > 0u; s >>= 1u) {\n"
"        if (lid < s) { lsum[lid] += lsum[lid + s]; lbad[lid] |= lbad[lid + s]; }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    if (lid == 0u) {\n"
"        float sum = lsum[0];\n"
"        float mean = sum / (float)h;\n"
"        float denom = mean + eps;\n"
"        float inv = 1.0f / sqrt(denom);\n"
"        uint fail = lbad[0];\n"
"        if (!isfinite(sum) || !isfinite(mean) || !isfinite(denom) ||\n"
"            !isfinite(inv) || !(inv > 0.0f)) fail = 1u;\n"
"        linv = fail ? 0.0f : inv;\n"
"        lm_out[2] = fail;\n"
"    }\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    {\n"
"        uint xbad = 0u;\n"
"        for (uint k = lid; k < h; k += 64u) {\n"
"            float xn = (xl[k] * linv) * w[k];\n"
"            if (!isfinite(xn)) { xbad = 1u; xn = 0.0f; }\n"
"            out[k] = xn;\n"
"        }\n"
"        lbad[lid] = xbad;\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        for (uint s = 32u; s > 0u; s >>= 1u) {\n"
"            if (lid < s) lbad[lid] |= lbad[lid + s];\n"
"            barrier(CLK_LOCAL_MEM_FENCE);\n"
"        }\n"
"        if (lid == 0u && lbad[0]) lm_out[2] = 1u;\n"
"    }\n"
"}\n"
"\n"
"IKC_SG16 __kernel void ikc_lm_argmax(__global const uchar *weights, __global const float *xn,\n"
"                                     uint type, uint vocab_size, uint in_cols, uint n_groups,\n"
"                                     __global float *part_val, __global uint *part_id,\n"
"                                     __global uint *part_bad) {\n"
"#ifdef IKC_HAVE_INTEL_SUBGROUPS\n"
"    __local float s_sg[2][4];\n"
"#elif defined(IKC_HAVE_WAVE32_LDS)\n"
"    __local float lsum32[2][32];\n"
"    __local float s_val[2];\n"
"    __local uint s_id[2], s_bad[2];\n"
"    __local float lsum[64];\n"
"#else\n"
"    __local float lsum[64];\n"
"#endif\n"
"    const uint lid = get_local_id(0), wg = get_global_id(1);\n"
"    const uint sg = lid >> 4u, lane = lid & 15u;\n"
"    float best_v = as_float(0xff800000u);\n"
"    uint best_i = 0xffffffffu, bad = 0u, buf = 0u;\n"
"#ifdef IKC_HAVE_WAVE32_LDS\n"
"    (void)sg; (void)lane; (void)buf;\n"
"    if (type == 8u || type == 12u || type == 14u) {\n"
"        const uint w = lid >> 5u, l32 = lid & 31u;\n"
"        const uint nb = (type == 8u) ? (in_cols / 32u) : (in_cols / 256u);\n"
"        const size_t rb = (type == 8u) ? ((size_t)nb * 34u) :\n"
"                          ((type == 12u) ? ((size_t)nb * 144u) : ((size_t)nb * 210u));\n"
"        const uint stride_v = n_groups * 2u;\n"
"        const uint n_iters = vocab_size == 0u ? 0u : ((vocab_size - 1u) / stride_v + 1u);\n"
"        for (uint it = 0u; it < n_iters; ++it) {\n"
"            uint v = it * stride_v + wg * 2u + w;\n"
"            float acc = 0.0f;\n"
"            if (v < vocab_size) {\n"
"                const __global uchar *rw = weights + (size_t)v * rb;\n"
"                if (type == 8u) acc = q8_0_row_lane32(rw, xn, nb, l32);\n"
"                else if (type == 12u) acc = q4_k_row_lane32(rw, xn, nb, l32);\n"
"                else acc = q6_k_row_lane32(rw, xn, nb, l32);\n"
"            }\n"
"            lsum32[w][l32] = acc;\n"
"            barrier(CLK_LOCAL_MEM_FENCE);\n"
"            if (l32 == 0u && v < vocab_size) {\n"
"                float val = 0.0f;\n"
"                for (uint i = 0u; i < 32u; ++i) val += lsum32[w][i];\n"
"                if (!isfinite(val)) bad = 1u;\n"
"                else if (val > best_v || (val == best_v && v < best_i)) { best_v = val; best_i = v; }\n"
"            }\n"
"            barrier(CLK_LOCAL_MEM_FENCE);\n"
"        }\n"
"        if (l32 == 0u) {\n"
"            s_val[w] = best_v;\n"
"            s_id[w] = best_i;\n"
"            s_bad[w] = bad;\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        if (lid == 0u) {\n"
"            float v0 = s_val[0], v1 = s_val[1];\n"
"            uint i0 = s_id[0], i1 = s_id[1];\n"
"            uint b_all = s_bad[0] | s_bad[1];\n"
"            if (i1 != 0xffffffffu && (i0 == 0xffffffffu || v1 > v0 || (v1 == v0 && i1 < i0))) {\n"
"                v0 = v1; i0 = i1;\n"
"            }\n"
"            part_val[wg] = v0;\n"
"            part_id[wg] = i0;\n"
"            part_bad[wg] = b_all;\n"
"        }\n"
"        return;\n"
"    }\n"
"#endif\n"
"    for (uint v = wg; v < vocab_size; v += n_groups) {\n"
"        float acc = lm_row_partial(weights, xn, v, type, in_cols, sg, lane, lid);\n"
"#ifdef IKC_HAVE_INTEL_SUBGROUPS\n"
"        { float part = sub_group_reduce_add(acc);\n"
"          if (lane == 0u) s_sg[buf][sg] = part; }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        if (lid == 0u) {\n"
"            float val = (s_sg[buf][0] + s_sg[buf][1]) + (s_sg[buf][2] + s_sg[buf][3]);\n"
"            if (!isfinite(val)) bad = 1u;\n"
"            else if (val > best_v || (val == best_v && v < best_i)) { best_v = val; best_i = v; }\n"
"        }\n"
"        buf ^= 1u;\n"
"#else\n"
"        lsum[lid] = acc;\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"        for (uint s = 32u; s > 0u; s >>= 1u) {\n"
"            if (lid < s) lsum[lid] += lsum[lid + s];\n"
"            barrier(CLK_LOCAL_MEM_FENCE);\n"
"        }\n"
"        if (lid == 0u) {\n"
"            float val = lsum[0];\n"
"            if (!isfinite(val)) bad = 1u;\n"
"            else if (val > best_v || (val == best_v && v < best_i)) { best_v = val; best_i = v; }\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"#endif\n"
"    }\n"
"    if (lid == 0u) {\n"
"        part_val[wg] = best_v;\n"
"        part_id[wg] = best_i;\n"
"        part_bad[wg] = bad;\n"
"    }\n"
"}\n"
"\n"
"__kernel void ikc_lm_reduce_final(__global const float *part_val,\n"
"                                  __global const uint *part_id,\n"
"                                  __global const uint *part_bad,\n"
"                                  uint n_groups, __global uint *lm_out) {\n"
"    __local float lval[64];\n"
"    __local uint lidx[64], lbad[64];\n"
"    const uint lid = get_local_id(0);\n"
"    float bv = as_float(0xff800000u);\n"
"    uint bi = 0xffffffffu, bad = 0u;\n"
"    for (uint g = lid; g < n_groups; g += 64u) {\n"
"        float val = part_val[g];\n"
"        uint id = part_id[g];\n"
"        if (part_bad[g] || !isfinite(val)) bad = 1u;\n"
"        if (id != 0xffffffffu && isfinite(val)) {\n"
"            if (val > bv || (val == bv && id < bi)) { bv = val; bi = id; }\n"
"        }\n"
"    }\n"
"    lval[lid] = bv;\n"
"    lidx[lid] = bi;\n"
"    lbad[lid] = bad;\n"
"    barrier(CLK_LOCAL_MEM_FENCE);\n"
"    for (uint s = 32u; s > 0u; s >>= 1u) {\n"
"        if (lid < s) {\n"
"            uint other_id = lidx[lid + s];\n"
"            float other_v = lval[lid + s];\n"
"            if (other_id != 0xffffffffu && isfinite(other_v) &&\n"
"                (lidx[lid] == 0xffffffffu || other_v > lval[lid] ||\n"
"                 (other_v == lval[lid] && other_id < lidx[lid]))) {\n"
"                lval[lid] = other_v;\n"
"                lidx[lid] = other_id;\n"
"            }\n"
"            lbad[lid] |= lbad[lid + s];\n"
"        }\n"
"        barrier(CLK_LOCAL_MEM_FENCE);\n"
"    }\n"
"    if (lid == 0u) {\n"
"        uint bad_in = lm_out[2];\n"
"        uint best_i = lidx[0];\n"
"        float best_v = lval[0];\n"
"        uint fail = (bad_in != 0u ? 1u : 0u) | (lbad[0] != 0u ? 1u : 0u) |\n"
"                    (best_i == 0xffffffffu ? 1u : 0u);\n"
"        lm_out[0] = fail ? 0u : best_i;\n"
"        lm_out[1] = fail ? 0u : as_uint(best_v);\n"
"        lm_out[2] = fail;\n"
"    }\n"
"}\n";

static ArcStatus build_failure(Object *dev, cl_int rc) {
    char msg[sizeof(g_error)], *log = NULL;
    size_t n = 0;
    if (!cl.GetProgramBuildInfo(dev->program, dev->gpu->id, CL_PROGRAM_BUILD_LOG, 0, NULL, &n)
        && n && n < SIZE_MAX) {
        log = calloc(n + 1, 1);
        if (log && cl.GetProgramBuildInfo(dev->program, dev->gpu->id, CL_PROGRAM_BUILD_LOG,
                                          n, log, NULL)) log[0] = 0;
    }
    snprintf(msg, sizeof(msg), "clBuildProgram failed (%d): %.950s", rc, log ? log : "");
    free(log);
    if (dispose(dev)) g_quarantined = 1;
    if (g_quarantined) FAIL(ARC_DRIVER, msg);
    FAIL(ARC_KERNEL, msg);
}

static const char *const kernel_names[K_TOTAL] = {
    "ikc_matvec", "ikc_q4_k_forward", "ikc_q6_k_forward", "ikc_q4_k_matvec", "ikc_q6_k_matvec",
    "ikc_tf_rmsnorm", "ikc_tf_rope", "ikc_tf_kv_store", "ikc_tf_gqa", "ikc_tf_swiglu",
    "ikc_tf_residual_add", "ikc_real_matvec_q8_0", "ikc_real_matvec_f16", "ikc_real_matvec_f32",
    "ikc_real_add_bias", "ikc_real_rmsnorm", "ikc_real_rope",
    "ikc_real_matvec_q5_0", "ikc_real_matvec_q5_1", "ikc_real_matvec_q4_k",
    "ikc_real_matvec_q6_k", "ikc_real_qk_norm",
    "ikc_lm_rmsnorm", "ikc_lm_argmax", "ikc_lm_reduce_final",
    "ikc_moe_router_topk", "ikc_moe_matvec_q4_k", "ikc_moe_matvec_q6_k", "ikc_moe_weighted_add",
    "ikc_real_moe_router_topk",
    "ikc_real_moe_matvec_q4_k", "ikc_real_moe_matvec_q6_k", "ikc_real_moe_matvec_q8_0",
    "ikc_real_moe_matvec_q5_0", "ikc_real_moe_matvec_q5_1", "ikc_real_moe_matvec_f16",
    "ikc_real_moe_matvec_f32",
    "ikc_real_moe_gu_swiglu_q4_k", "ikc_real_moe_down_all_q4_k", "ikc_real_moe_down_all_q6_k",
    "ikc_real_moe_router_logits_f32", "ikc_real_moe_topk_from_logits",
    "ikc_real_moe_group_experts", "ikc_real_moe_gu_swiglu_q4_k_batched",
    "ikc_real_moe_down_q4_k_batched", "ikc_real_moe_down_q6_k_batched",
    "ikc_real_moe_down_ordered_reduce",
    "ikc_real_gemm_q4_k_m8", "ikc_real_gemm_q6_k_m8"
};

/* Whitespace-delimited exact OpenCL extension token match. */
static int ext_has_token(const char *exts, const char *tok) {
    const size_t tlen = strlen(tok);
    const char *p = exts;
    if (!exts) return 0;
    while (*p) {
        const char *start;
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == '\f' || *p == '\v') ++p;
        start = p;
        while (*p && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r' && *p != '\f' && *p != '\v') ++p;
        if ((size_t)(p - start) == tlen && memcmp(start, tok, tlen) == 0) return 1;
    }
    return 0;
}

static char *device_extensions_str(cl_device_id id) {
    size_t n = 0;
    char *buf = NULL;
    if (cl.GetDeviceInfo(id, CL_DEVICE_EXTENSIONS, 0, NULL, &n) != CL_SUCCESS ||
        n == 0 || n > (1u << 20)) return NULL;
    buf = (char *)malloc(n + 1u);
    if (!buf) return NULL;
    if (cl.GetDeviceInfo(id, CL_DEVICE_EXTENSIONS, n, buf, NULL) != CL_SUCCESS) {
        free(buf);
        return NULL;
    }
    buf[n] = '\0';
    return buf;
}

static ArcStatus open_device(uint32_t index, ArcDevice *out) {
    const char *src = kernel_source;
    Object *d;
    cl_int rc;
    ArcStatus st;
    uint32_t ki;
    int have_sg_ext = 0, try_wave32_lds = 0;
    size_t max_wg = 0, wis[3] = {0u, 0u, 0u};
    char *exts = NULL;
    LOCK();
    REQUIRE(out);
    if (g_quarantined) FAIL(ARC_TIMEOUT, "backend quarantined");
    st = enumerate();
    if (st != ARC_OK) return st;
    REQUIRE(index < device_count);
    d = new_object(OBJ_DEVICE, NULL);
    if (!d) FAIL(ARC_OOM, "device allocation failed");
    d->gpu = &devices[index];
    d->context = cl.CreateContext(NULL, 1, &d->gpu->id, NULL, NULL, &rc);
    if (!d->context || rc) return discard(d, rc, "clCreateContext");
    d->queue = cl.CreateCommandQueue(d->context, d->gpu->id, 0, &rc);
    if (!d->queue || rc) return discard(d, rc, "clCreateCommandQueue");
    exts = device_extensions_str(d->gpu->id);
    if (exts) {
        have_sg_ext = ext_has_token(exts, "cl_intel_subgroups") &&
                      ext_has_token(exts, "cl_intel_required_subgroup_size");
        free(exts);
    }
    (void)cl.GetDeviceInfo(d->gpu->id, CL_DEVICE_MAX_WORK_GROUP_SIZE, sizeof(max_wg), &max_wg, NULL);
    (void)cl.GetDeviceInfo(d->gpu->id, CL_DEVICE_MAX_WORK_ITEM_SIZES, sizeof(wis), wis, NULL);
    d->max_wg_size = max_wg;
    try_wave32_lds = (!have_sg_ext && max_wg >= 64u && wis[0] >= 64u && wis[1] >= 1u) ? 1 : 0;
    d->program = cl.CreateProgramWithSource(d->context, 1, &src, NULL, &rc);
    if (!d->program || rc) return discard(d, rc, "clCreateProgramWithSource");
    if (have_sg_ext) {
        rc = cl.BuildProgram(d->program, 1, &d->gpu->id,
                             "-cl-std=CL1.2 -DIKC_HAVE_INTEL_SUBGROUPS", NULL, NULL);
        if (!rc) {
            d->use_sg16 = (max_wg >= 64u && wis[0] >= 16u && wis[1] >= 4u) ? 1 : 0;
        } else {
            /* Portable fallback: release failed program and retry once with plain CL1.2. */
            cl_program p2;
            cl_int rrc = cl.ReleaseProgram(d->program);
            if (rrc != CL_SUCCESS) {
                d->program = NULL;
                g_quarantined = 1;
                return discard(d, rrc, "clReleaseProgram after failed subgroup build");
            }
            d->program = NULL;
            p2 = cl.CreateProgramWithSource(d->context, 1, &src, NULL, &rc);
            if (!p2 || rc) {
                d->program = p2;
                return discard(d, rc ? rc : -1, "clCreateProgramWithSource fallback retry");
            }
            d->program = p2;
            rc = cl.BuildProgram(d->program, 1, &d->gpu->id, "-cl-std=CL1.2", NULL, NULL);
            if (rc) return build_failure(d, rc);
            d->use_sg16 = 0;
        }
    } else if (try_wave32_lds) {
        rc = cl.BuildProgram(d->program, 1, &d->gpu->id,
                             "-cl-std=CL1.2 -DIKC_HAVE_WAVE32_LDS", NULL, NULL);
        if (!rc) {
            d->use_wave32_lds = 1;
        } else {
            cl_program p2;
            cl_int rrc = cl.ReleaseProgram(d->program);
            if (rrc != CL_SUCCESS) {
                d->program = NULL;
                g_quarantined = 1;
                return discard(d, rrc, "clReleaseProgram after failed wave32 LDS build");
            }
            d->program = NULL;
            p2 = cl.CreateProgramWithSource(d->context, 1, &src, NULL, &rc);
            if (!p2 || rc) {
                d->program = p2;
                return discard(d, rc ? rc : -1, "clCreateProgramWithSource wave32 LDS fallback retry");
            }
            d->program = p2;
            rc = cl.BuildProgram(d->program, 1, &d->gpu->id, "-cl-std=CL1.2", NULL, NULL);
            if (rc) return build_failure(d, rc);
            d->use_wave32_lds = 0;
        }
    } else {
        rc = cl.BuildProgram(d->program, 1, &d->gpu->id, "-cl-std=CL1.2", NULL, NULL);
        if (rc) return build_failure(d, rc);
        d->use_sg16 = 0;
    }
    for (ki = 0; ki < K_TOTAL; ++ki) {
        cl_kernel kn = cl.CreateKernel(d->program, kernel_names[ki], &rc);
        if (!kn || rc) {
            if (kn) d->kernels[d->n_kernels++] = kn;
            return discard(d, rc ? rc : -1, "clCreateKernel");
        }
        d->kernels[d->n_kernels++] = kn;
    }
    *out = d->id;
    DONE();
}

static ArcStatus close_device(ArcDevice dev) {
    LOCK();
    return destroy(lookup(dev, OBJ_DEVICE));
}

static ArcStatus mem_info(ArcDevice dev, uint64_t *total, uint64_t *free_bytes) {
    Object *d;
    LOCK();
    d = lookup(dev, OBJ_DEVICE);
    REQUIRE(d && total && free_bytes);
    *total = d->gpu->total;
    *free_bytes = available(d->gpu);
    DONE();
}

/* Allocations and snapshots use the device's control queue. Each V1 stream
 * owns a separate in-order queue. Only expose a buffer after zeroing it. */
static cl_int zero_buffer(Object *o) {
    const uint8_t zero = 0;
    cl_command_queue q = o->owner->queue;
    cl_int rc;
    o->mem = cl.CreateBuffer(o->owner->context, CL_MEM_READ_WRITE, o->bytes, NULL, &rc);
    if (rc) return rc;
    rc = cl.EnqueueFillBuffer(q, o->mem, &zero, 1, 0, o->bytes, 0, NULL, NULL);
    return rc ? rc : cl.Finish(q);
}

static ArcStatus allocate(ArcDevice dev, uint64_t bytes, uint64_t alignment, ArcBuffer *out) {
    Object *d, *o;
    cl_int rc;
    LOCK();
    d = lookup(dev, OBJ_DEVICE);
    REQUIRE(d && out && bytes && !(alignment & (alignment - 1)));
    REQUIRE(alignment <= d->gpu->alignment / 8);
    if (bytes > SIZE_MAX || bytes > available(d->gpu)) FAIL(ARC_OOM, "buffer exceeds VRAM");
    o = new_object(OBJ_BUFFER, d);
    if (!o) FAIL(ARC_OOM, "buffer allocation failed");
    o->bytes = bytes;
    rc = zero_buffer(o);
    if (rc) return discard(o, rc, "allocate or clear buffer");
    *out = o->id;
    DONE();
}

static ArcStatus deallocate(ArcDevice dev, ArcBuffer buf) {
    Object *o;
    LOCK();
    o = lookup(buf, OBJ_BUFFER);
    REQUIRE(o && o->owner->id == dev);
    return destroy(o);
}

static ArcStatus pin_alloc(ArcDevice dev, uint64_t bytes, void **out) {
    Object *d, *o;
    cl_int rc;
    LOCK();
    d = lookup(dev, OBJ_DEVICE);
    REQUIRE(d && out && bytes);
    if (bytes > PTRDIFF_MAX || bytes > d->gpu->total) FAIL(ARC_OOM, "pin too large");
    o = new_object(OBJ_PIN, d);
    if (!o) FAIL(ARC_OOM, "pin allocation failed");
    o->bytes = bytes;
    o->mem = cl.CreateBuffer(d->context, CL_MEM_ALLOC_HOST_PTR | CL_MEM_READ_WRITE, bytes, NULL, &rc);
    if (rc || !o->mem) return discard(o, rc, "create pinned buffer");
    o->data = cl.EnqueueMapBuffer(d->queue, o->mem, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE,
                                  0, bytes, 0, NULL, NULL, &rc);
    if (rc || !o->data) return discard(o, rc, "map pinned buffer");
    memset(o->data, 0, bytes);
    *out = o->data;
    DONE();
}

static ArcStatus pin_free(ArcDevice dev, void *ptr) {
    Object *o;
    LOCK();
    REQUIRE(ptr);
    for (o = g_objects; o; o = o->next)
        if (o->kind == OBJ_PIN && o->owner->id == dev && o->data == ptr) return destroy(o);
    FAIL(ARC_INVALID, "pointer is not an owned pinned allocation base");
}

static ArcStatus make_child(ArcDevice dev, enum ObjKind kind, uint64_t *out) {
    Object *d, *o;
    cl_int rc;
    LOCK();
    d = lookup(dev, OBJ_DEVICE);
    REQUIRE(d && out);
    o = new_object(kind, d);
    if (!o) FAIL(ARC_OOM, "handle allocation failed");
    if (kind == OBJ_STREAM) {
        if (d->queue && !d->queue_lent) {
            o->queue = d->queue;
            o->borrowed_queue = 1;
            d->queue_lent = 1;
        } else {
            o->queue = cl.CreateCommandQueue(d->context, d->gpu->id, 0, &rc);
            if (rc || !o->queue) return discard(o, rc, "create stream queue");
        }
    }
    *out = o->id;
    DONE();
}

static ArcStatus destroy_simple(uint64_t id, enum ObjKind kind) {
    LOCK();
    return destroy(lookup(id, kind));
}

static ArcStatus stream_create(ArcDevice d, ArcStream *s) { return make_child(d, OBJ_STREAM, s); }
static ArcStatus event_create(ArcDevice d, ArcEvent *e) { return make_child(d, OBJ_EVENT, e); }
static ArcStatus stream_destroy(ArcStream s) { return destroy_simple(s, OBJ_STREAM); }
static ArcStatus event_destroy(ArcEvent e) { return destroy_simple(e, OBJ_EVENT); }
static ArcStatus pool_destroy(ArcKvPool p) { return destroy_simple(p, OBJ_POOL); }

static ArcStatus record(Object *s, Object *e, cl_event ev) {
    cl_int rc = cl.Flush(s->queue);
    if (e->event) {
        cl_int prev = cl.ReleaseEvent(e->event);
        if (prev != CL_SUCCESS) {
            g_quarantined = 1;
            if (ev) {
                cl_int rel = cl.ReleaseEvent(ev);
                if (rel != CL_SUCCESS)
                    FAIL(ARC_DRIVER, "previous and new OpenCL event releases failed; backend quarantined");
            }
            FAIL(ARC_DRIVER, "previous OpenCL event release failed; backend quarantined");
        }
    }
    e->event = ev;
    e->waited_ns = 0;
    if (rc) return driver_error(rc, "submit OpenCL event");
    DONE();
}

static ArcStatus event_record(ArcStream stream, ArcEvent event) {
    Object *s, *e;
    cl_event ev;
    cl_int rc;
    LOCK();
    s = lookup(stream, OBJ_STREAM);
    e = lookup(event, OBJ_EVENT);
    REQUIRE(s && e && s->owner == e->owner);
    rc = cl.EnqueueMarkerWithWaitList(s->queue, 0, NULL, &ev);
    if (rc) return driver_error(rc, "record marker");
    return record(s, e, ev);
}

static ArcStatus stream_wait_event(ArcStream stream, ArcEvent event) {
    Object *s, *e;
    cl_int rc;
    LOCK();
    s = lookup(stream, OBJ_STREAM);
    e = lookup(event, OBJ_EVENT);
    REQUIRE(s && e && s->owner == e->owner && e->event);
    rc = cl.EnqueueBarrierWithWaitList(s->queue, 1, &e->event, NULL);
    if (rc) return driver_error(rc, "queue event barrier");
    DONE();
}

static int monotonic_ns_checked(uint64_t *out) {
#ifdef _WIN32
    LARGE_INTEGER freq, now;
    uint64_t q, f;
    if (!QueryPerformanceFrequency(&freq) || freq.QuadPart <= 0) return 0;
    if (!QueryPerformanceCounter(&now) || now.QuadPart < 0) return 0;
    q = (uint64_t)now.QuadPart;
    f = (uint64_t)freq.QuadPart;
    if (f <= UINT64_C(18000000000)) {
        *out = (q / f) * UINT64_C(1000000000) + ((q % f) * UINT64_C(1000000000)) / f;
    } else {
        *out = (q / f) * UINT64_C(1000000000) +
               (uint64_t)((double)(q % f) * (1000000000.0 / (double)f));
    }
    return 1;
#else
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) != 0) return 0;
    *out = (uint64_t)t.tv_sec * UINT64_C(1000000000) + (uint64_t)t.tv_nsec;
    return 1;
#endif
}

static void sleep_ns(uint64_t ns) {
#ifdef _WIN32
    DWORD ms = (DWORD)(ns / UINT64_C(1000000));
    if (ms == 0u && ns >= UINT64_C(100000)) ms = 1u;
    Sleep(ms);
#else
    struct timespec req, rem;
    req.tv_sec = (time_t)(ns / UINT64_C(1000000000));
    req.tv_nsec = (long)(ns % UINT64_C(1000000000));
    while (nanosleep(&req, &rem) != 0) req = rem;
#endif
}

/* Optional host timing for the live test. V1 has no callback between a
 * producer's DMA wait and the next stage's input copy. */
ARCANE_BACKEND_EXPORT uint64_t arcane_ikc_opencl_event_wait_ns(ArcEvent event) {
    Object *e;
    uint64_t result;
    LOCK();
    e = lookup(event, OBJ_EVENT);
    result = e ? e->waited_ns : 0;
    UNLOCK();
    return result;
}

static ArcStatus wait_for(cl_event ev, uint64_t timeout_ns) {
    uint64_t start = 0, now = 0;
    if (timeout_ns == UINT64_MAX) return cl.WaitForEvents(1, &ev) ? ARC_DRIVER : ARC_OK;
    if (!monotonic_ns_checked(&start)) {
        g_quarantined = 1;
        return ARC_DRIVER;
    }
    for (;;) {
        cl_int state;
        if (cl.GetEventInfo(ev, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(state), &state, NULL) ||
            state < 0) return ARC_DRIVER;
        if (state == CL_COMPLETE) return ARC_OK;
        if (!monotonic_ns_checked(&now)) {
            g_quarantined = 1;
            return ARC_DRIVER;
        }
        if (now - start >= timeout_ns) return ARC_TIMEOUT;
        if (now - start > 100000) sleep_ns(UINT64_C(20000));
    }
}

static ArcStatus event_wait(ArcEvent event, uint64_t timeout_ns) {
    Object *e;
    ArcStatus st;
    uint64_t done_ns = 0;
    LOCK();
    e = lookup(event, OBJ_EVENT);
    REQUIRE(e && e->event);
    st = wait_for(e->event, timeout_ns);
    if (st == ARC_TIMEOUT) FAIL(st, "event wait timed out");
    if (st != ARC_OK) FAIL(st, "event wait failed");
    if (!monotonic_ns_checked(&done_ns)) {
        g_quarantined = 1;
        FAIL(ARC_DRIVER, "clock_gettime failed after event wait; backend quarantined");
    }
    e->waited_ns = done_ns;
    DONE();
}

static ArcStatus synchronize(ArcStream stream, uint64_t timeout_ns) {
    Object *s;
    cl_event ev;
    cl_int rc;
    ArcStatus st;
    LOCK();
    s = lookup(stream, OBJ_STREAM);
    REQUIRE(s);
    if (timeout_ns == UINT64_MAX) {
        rc = cl.Finish(s->queue);
        if (rc) return driver_error(rc, "clFinish");
        DONE();
    }
    rc = cl.EnqueueMarkerWithWaitList(s->queue, 0, NULL, &ev);
    if (rc) return driver_error(rc, "synchronize marker");
    rc = cl.Flush(s->queue);
    st = rc ? ARC_DRIVER : wait_for(ev, timeout_ns);
    if (cl.ReleaseEvent(ev)) FAIL(ARC_DRIVER, "marker release failed");
    if (st == ARC_TIMEOUT) FAIL(st, "stream synchronize timed out");
    if (st != ARC_OK) FAIL(st, "stream synchronize failed");
    DONE();
}

static ArcStatus copy_dma(ArcStream stream, ArcBuffer buf, const void *host,
                          uint64_t bytes, ArcEvent done, int to_host) {
    Object *s, *b, *e;
    cl_int rc;
    cl_event ev;
    LOCK();
    s = lookup(stream, OBJ_STREAM);
    b = lookup(buf, OBJ_BUFFER);
    e = lookup(done, OBJ_EVENT);
    REQUIRE(s && b && e && s->owner == e->owner && b->owner == s->owner);
    REQUIRE(host && bytes > 0 && bytes <= b->bytes);
    REQUIRE(valid_host_range(host, bytes));
    if (to_host)
        rc = cl.EnqueueReadBuffer(s->queue, b->mem, CL_FALSE, 0, bytes, (void *)host, 0, NULL, &ev);
    else
        rc = cl.EnqueueWriteBuffer(s->queue, b->mem, CL_FALSE, 0, bytes, host, 0, NULL, &ev);
    if (rc) return driver_error(rc, "activation DMA");
    return record(s, e, ev);
}

static ArcStatus h2d(ArcStream s, ArcBuffer b, const void *p, uint64_t n, ArcEvent e) {
    return copy_dma(s, b, p, n, e, 0);
}
static ArcStatus d2h(ArcStream s, void *p, ArcBuffer b, uint64_t n, ArcEvent e) {
    return copy_dma(s, b, p, n, e, 1);
}

/* SplitMix64-style deterministic PRNG step. */
static uint64_t mix64(uint64_t x) {
    x += UINT64_C(0x9E3779B97F4A7C15);
    x = (x ^ (x >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94D049BB133111EB);
    return x ^ (x >> 31);
}

/* Build raw [N][K/32] 34-byte blocks (2-byte FP16 scale + 32 int8 codes) then pack
 * with ikc_q8_0_planar_pack. Scale range ~0.047..0.061 and codes in [-4, 4] keep
 * multi-layer activation magnitudes O(1). */
static uint8_t *build_packed_layer(uint32_t layer_idx, uint32_t hidden, uint32_t seed, size_t *bytes_out) {
    static const uint16_t scale_choices[8] = {
        0x2A00u, 0x2A40u, 0x2A80u, 0x2AC0u, 0x2B00u, 0x2B40u, 0x2B80u, 0x2BC0u
    };
    int32_t n = (int32_t)hidden, k = (int32_t)hidden;
    size_t raw_bytes, packed_bytes, b, blocks;
    uint8_t *raw = NULL, *packed = NULL;
    uint64_t state = (uint64_t)layer_idx * UINT64_C(0x9E3779B1) ^
                     ((uint64_t)hidden << 32) ^ ((uint64_t)seed << 1) ^ UINT64_C(0x51ED270B);

    *bytes_out = 0;
    if (!ikc_q8_0_planar_shape_valid(n, k) || hidden > 32768u) return NULL;
    if (!ikc_q8_0_planar_packed_bytes(n, k, &packed_bytes)) return NULL;
    blocks = packed_bytes / IKC_Q8_0_PLANAR_BLOCK_BYTES;
    raw_bytes = blocks * IKC_Q8_0_PLANAR_BLOCK_BYTES;
    raw = (uint8_t *)malloc(raw_bytes);
    packed = (uint8_t *)malloc(packed_bytes);
    if (!raw || !packed) { free(raw); free(packed); return NULL; }
    for (b = 0; b < blocks; ++b) {
        uint8_t *blk = raw + b * IKC_Q8_0_PLANAR_BLOCK_BYTES;
        uint16_t sh;
        int j;
        state = mix64(state + b);
        sh = scale_choices[state & 7u];
        blk[0] = (uint8_t)(sh & 0xFFu);
        blk[1] = (uint8_t)(sh >> 8);
        for (j = 0; j < IKC_Q8_0_PLANAR_BLOCK_ELEMS; ++j) {
            state = mix64(state + (uint64_t)j + 17u);
            /* Triangular-ish code in [-4, 4] with exact small ints. */
            int code = (int)((state >> 32) % 9u) - 4;
            blk[2 + j] = (uint8_t)(int8_t)code;
        }
    }
    if (!ikc_q8_0_planar_pack(raw, packed, n, k)) {
        free(raw);
        free(packed);
        return NULL;
    }
    free(raw);
    *bytes_out = packed_bytes;
    return packed;
}

static uint8_t *build_q4_k_layer(uint32_t layer_idx, uint32_t hidden, uint32_t seed, size_t *bytes_out) {
    size_t bytes = 0, row_bytes;
    uint8_t *packed;
    uint32_t n;
    *bytes_out = 0;
    if (!ikc_q4_k_layer_bytes(hidden, hidden, &bytes)) return NULL;
    packed = (uint8_t *)malloc(bytes);
    if (!packed) return NULL;
    row_bytes = (size_t)(hidden / IKC_Q4_K_BLOCK_ELEMS) * IKC_Q4_K_BLOCK_BYTES;
    for (n = 0; n < hidden; ++n) {
        if (!ikc_q4_k_fill_layer(packed + (size_t)n * row_bytes, layer_idx, hidden,
                                 seed ^ (n * 0x85EBCA6Bu))) {
            free(packed);
            return NULL;
        }
    }
    *bytes_out = bytes;
    return packed;
}

static uint8_t *build_q6_k_rows(uint32_t n_out, uint32_t k_cols, uint32_t layer_idx,
                                uint32_t seed, size_t *bytes_out) {
    size_t bytes = 0, row_bytes;
    uint8_t *packed;
    uint32_t n;
    *bytes_out = 0;
    if (!ikc_q6_k_layer_bytes(n_out, k_cols, &bytes)) return NULL;
    packed = (uint8_t *)malloc(bytes);
    if (!packed) return NULL;
    row_bytes = (size_t)(k_cols / IKC_Q6_K_BLOCK_ELEMS) * IKC_Q6_K_BLOCK_BYTES;
    for (n = 0; n < n_out; ++n) {
        if (!ikc_q6_k_fill_row(packed + (size_t)n * row_bytes, layer_idx, k_cols,
                               seed ^ (n * 0x85EBCA6Bu))) {
            free(packed);
            return NULL;
        }
    }
    *bytes_out = bytes;
    return packed;
}

static int fill_tf_mat_into(uint8_t *dst, uint32_t layout, uint32_t n_out, uint32_t k_cols,
                            uint32_t gl, uint32_t role, uint32_t base_seed) {
    const size_t row_bytes = (size_t)(k_cols / 256u) *
                             (layout == ARCANE_IKC_LAYOUT_Q4_K_PACKED ? IKC_Q4_K_BLOCK_BYTES
                                                                       : IKC_Q6_K_BLOCK_BYTES);
    const uint32_t role_seed = ikc_tf_role_seed(base_seed, role);
    uint32_t n;
    for (n = 0; n < n_out; ++n) {
        uint32_t row_seed = role_seed ^ (n * 0x85EBCA6Bu);
        int ok = layout == ARCANE_IKC_LAYOUT_Q4_K_PACKED
            ? ikc_tf_q4_k_fill_row(dst + (size_t)n * row_bytes, gl, k_cols, row_seed)
            : ikc_q6_k_fill_row(dst + (size_t)n * row_bytes, gl, k_cols, row_seed);
        if (!ok) return 0;
    }
    return 1;
}

static const uint32_t TF_MAT_ROLES_OCL[IKC_TF_M_COUNT] = {
    IKC_TF_ROLE_WQ, IKC_TF_ROLE_WK, IKC_TF_ROLE_WV, IKC_TF_ROLE_WO,
    IKC_TF_ROLE_WGATE, IKC_TF_ROLE_WUP, IKC_TF_ROLE_WDOWN
};

static IkcRealTensorDesc *real_slot(IkcRealLayerDesc *L, unsigned idx) {
    switch (idx) {
    case 0: return &L->attn_norm;
    case 1: return &L->wq;
    case 2: return &L->bq;
    case 3: return &L->wk;
    case 4: return &L->bk;
    case 5: return &L->wv;
    case 6: return &L->bv;
    case 7: return &L->wo;
    case 8: return &L->ffn_norm;
    case 9: return &L->w_gate;
    case 10: return &L->w_up;
    case 11: return &L->w_down;
    case 12: return &L->attn_q_norm;
    case 13: return &L->attn_k_norm;
    case 14: return &L->ffn_router;
    case 15: return &L->ffn_gate_exps;
    case 16: return &L->ffn_up_exps;
    default: return &L->ffn_down_exps;
}
}

static int is_ikrw_desc(const ArcStageDesc *d) {
    IkcRealWeightManifest m;
    if (!d || !d->weight_manifest || d->weight_manifest_bytes != sizeof(m)) return 0;
    if (!valid_host_range(d->weight_manifest, sizeof(m))) return 0;
    memcpy(&m, d->weight_manifest, sizeof(m));
    return m.magic == IKC_REAL_MANIFEST_MAGIC;
}

static int is_ikme_desc(const ArcStageDesc *d) {
    IkcMoeManifest m;
    if (!d || !d->weight_manifest || d->weight_manifest_bytes != sizeof(m)) return 0;
    if (!valid_host_range(d->weight_manifest, sizeof(m))) return 0;
    memcpy(&m, d->weight_manifest, sizeof(m));
    return m.magic == IKC_MOE_MANIFEST_MAGIC;
}

static int real_norm_valid(const IkcRealTensorDesc *t, uint32_t hidden) {
    if (!t || t->ggml_type != IKC_GGML_TYPE_F32 || t->reserved != 0u || !t->data ||
        t->bytes != (uint64_t)hidden * (uint64_t)sizeof(float))
        return 0;
    return (t->rows == 1u && t->cols == hidden) || (t->rows == hidden && t->cols == 1u);
}

static int real_layer_valid(const IkcRealLayerDesc *L, uint32_t H, uint32_t q_dim,
                            uint32_t kv_dim, uint32_t ffn, uint32_t head_dim,
                            uint32_t n_experts, uint32_t expert_ffn_dim) {
    if (!real_norm_valid(&L->attn_norm, H) ||
        !ikc_real_tensor_valid(&L->wq, q_dim, H, 0) ||
        !ikc_real_opt_bias_valid(&L->bq, q_dim) ||
        !ikc_real_tensor_valid(&L->wk, kv_dim, H, 0) ||
        !ikc_real_opt_bias_valid(&L->bk, kv_dim) ||
        !ikc_real_tensor_valid(&L->wv, kv_dim, H, 0) ||
        !ikc_real_opt_bias_valid(&L->bv, kv_dim) ||
        !ikc_real_tensor_valid(&L->wo, H, q_dim, 0) ||
        !real_norm_valid(&L->ffn_norm, H) ||
        !ikc_real_opt_norm_valid(&L->attn_q_norm, head_dim) ||
        !ikc_real_opt_norm_valid(&L->attn_k_norm, head_dim))
        return 0;
    if (n_experts == 0u) {
        return ikc_real_tensor_valid(&L->w_gate, ffn, H, 0) &&
               ikc_real_tensor_valid(&L->w_up, ffn, H, 0) &&
               ikc_real_tensor_valid(&L->w_down, H, ffn, 0) &&
               ikc_real_tensor_absent(&L->ffn_router) &&
               ikc_real_tensor_absent(&L->ffn_gate_exps) &&
               ikc_real_tensor_absent(&L->ffn_up_exps) &&
               ikc_real_tensor_absent(&L->ffn_down_exps);
    }
    return ikc_real_tensor_absent(&L->w_gate) &&
           ikc_real_tensor_absent(&L->w_up) &&
           ikc_real_tensor_absent(&L->w_down) &&
           ikc_real_tensor_valid(&L->ffn_router, n_experts, H, 1) &&
           ikc_real_moe_tensor_valid(&L->ffn_gate_exps, n_experts, expert_ffn_dim, H) &&
           ikc_real_moe_tensor_valid(&L->ffn_up_exps, n_experts, expert_ffn_dim, H) &&
           ikc_real_moe_tensor_valid(&L->ffn_down_exps, n_experts, H, expert_ffn_dim);
}

static int real_layer_host_ranges_valid(const IkcRealLayerDesc *L) {
    unsigned j;
    for (j = 0; j < 18u; ++j) {
        const IkcRealTensorDesc *t = real_slot((IkcRealLayerDesc *)L, j);
        if (t->data && !valid_host_range(t->data, t->bytes)) return 0;
    }
    return 1;
}

static int valid_manifest(const ArcStageDesc *d, uint32_t *seed_out,
                          uint32_t *layout_out, uint32_t *mode_out) {
    RefIkcWeightManifest m;
    uint32_t layout = 1u, mode = IKC_STAGE_MODE_MATVEC;
    *seed_out = 0;
    *layout_out = ARCANE_IKC_LAYOUT_Q8_0_PLANAR_V0;
    *mode_out = IKC_STAGE_MODE_MATVEC;
    if (!d->weight_manifest) return d->weight_manifest_bytes == 0;
    if (d->weight_manifest_bytes != sizeof(m) ||
        !valid_host_range(d->weight_manifest, sizeof(m))) return 0;
    memcpy(&m, d->weight_manifest, sizeof(m));
    if (m.struct_size != sizeof(m) || m.magic != REF_IKC_MANIFEST_MAGIC) return 0;
    if (!ikc_tf_decode_reserved(m.reserved, &layout, &mode)) return 0;
    *seed_out = m.seed;
    *layout_out = layout;
    *mode_out = mode;
    return 1;
}

static int layout_hidden_valid(uint32_t layout, uint32_t hidden) {
    if (layout == IKC_REAL_LAYOUT_TAG) return hidden > 0u && hidden <= 32768u;
    if (layout == ARCANE_IKC_LAYOUT_Q4_K_PACKED)
        return ikc_q4_k_shape_valid(1u, hidden);
    if (layout == ARCANE_IKC_LAYOUT_Q6_K_PACKED)
        return ikc_q6_k_shape_valid(1u, hidden);
    return hidden != 0u && hidden % IKC_Q8_0_PLANAR_K_MULTIPLE == 0u && hidden <= 32768u;
}

static int mode_shape_valid(uint32_t layout, uint32_t mode, const ArcStageDesc *d) {
    if (mode == IKC_STAGE_MODE_REAL_TF)
        return layout == IKC_REAL_LAYOUT_TAG && layout_hidden_valid(layout, d->hidden);
    if (mode == IKC_STAGE_MODE_MOE_TF)
        return (layout == IKC_MOE_LAYOUT_Q4_K || layout == IKC_MOE_LAYOUT_Q6_K) &&
               d->hidden > 0u && (d->hidden % 256u) == 0u;
    if (!layout_hidden_valid(layout, d->hidden)) return 0;
    if (mode == IKC_STAGE_MODE_TRANSFORMER)
        return ikc_tf_shape_valid(d->hidden, d->kv_heads, d->head_dim, d->kv_dtype) &&
               (layout == ARCANE_IKC_LAYOUT_Q4_K_PACKED || layout == ARCANE_IKC_LAYOUT_Q6_K_PACKED);
    return mode == IKC_STAGE_MODE_MATVEC;
}

static int layout_layer_bytes(uint32_t layout, uint32_t n_out, uint32_t hidden,
                              size_t *bytes_out) {
    if (layout == ARCANE_IKC_LAYOUT_Q4_K_PACKED)
        return ikc_q4_k_layer_bytes(n_out, hidden, bytes_out);
    if (layout == ARCANE_IKC_LAYOUT_Q6_K_PACKED)
        return ikc_q6_k_layer_bytes(n_out, hidden, bytes_out);
    return ikc_q8_0_planar_packed_bytes((int32_t)n_out, (int32_t)hidden, bytes_out);
}

static int kv_pool_size(const ArcStageDesc *d, uint64_t *bytes_out) {
    uint64_t factors[7], bytes = 1;
    size_t i;
    int is_real = is_ikrw_desc(d);
    *bytes_out = 0;
    if (!d || d->struct_size != sizeof(*d)) return 0;
    if (!(d->layer_begin < d->layer_end) || !d->hidden || d->hidden > 32768u ||
        (!is_real && d->hidden % IKC_Q8_0_PLANAR_K_MULTIPLE != 0) || !d->max_rows || !d->kv_heads ||
        !d->head_dim || !d->slots || !d->kv_tokens) return 0;
    if (d->kv_dtype != ARC_DT_BF16 && d->kv_dtype != ARC_DT_FP16) return 0;
    if (d->wire_dtype != ARC_DT_FP32) return 0;
    factors[0] = d->layer_end - d->layer_begin;
    factors[1] = d->slots;
    factors[2] = d->kv_tokens;
    factors[3] = d->kv_heads;
    factors[4] = d->head_dim;
    factors[5] = 2u; /* 16-bit KV element bytes */
    factors[6] = 2u; /* K and V planes */
    for (i = 0; i < 7; ++i) {
        if (factors[i] && bytes > REF_IKC_MAX_KV_POOL_BYTES / factors[i]) return 0;
        bytes *= factors[i];
    }
    *bytes_out = bytes;
    return 1;
}


static ArcStatus kv_pool_create(ArcDevice dev, const ArcStageDesc *d, ArcKvPool *out) {
    Object *owner, *o;
    uint64_t bytes;
    uint32_t seed, layout, mode;
    cl_int rc;
    IkcRealWeightManifest rm;
    IkcMoeManifest mm;
    int is_real, is_moe;
    LOCK();
    owner = lookup(dev, OBJ_DEVICE);
    REQUIRE(owner && out && d && d->struct_size == sizeof(*d));
    is_real = is_ikrw_desc(d);
    is_moe = is_ikme_desc(d);
    if (!kv_pool_size(d, &bytes)) FAIL(ARC_INVALID, "invalid stage descriptor for 16-bit KV pool");
    memset(&rm, 0, sizeof(rm));
    memset(&mm, 0, sizeof(mm));
    if (is_moe) {
        memcpy(&mm, d->weight_manifest, sizeof(mm));
        if (!ikc_moe_manifest_valid(&mm, d->layer_begin, d->layer_end, d->hidden,
                                    d->kv_heads, d->head_dim, (uint32_t)d->kv_dtype))
            FAIL(ARC_INVALID, "invalid IKME MoE manifest");
        seed = mm.seed;
        layout = mm.layout;
        mode = IKC_STAGE_MODE_MOE_TF;
    } else if (is_real) {
        uint32_t count = d->layer_end - d->layer_begin;
        memcpy(&rm, d->weight_manifest, sizeof(rm));
        if (!ikc_real_manifest_header_valid(&rm, d->layer_begin, d->layer_end, d->hidden,
                                            d->kv_heads, d->head_dim, (uint32_t)d->kv_dtype))
            FAIL(ARC_INVALID, "invalid IKRW manifest header");
        if (!ikc_real_opt_lm_head_valid(&rm))
            FAIL(ARC_INVALID, "invalid IKRW output_norm/lm_head pair");
        if (rm.layers) {
            if (rm.layer_count != (uint64_t)count ||
                !valid_host_range(rm.layers, (uint64_t)count * sizeof(IkcRealLayerDesc)))
                FAIL(ARC_INVALID, "invalid IKRW layers array");
        } else if (rm.layer_count != 0u) {
            FAIL(ARC_INVALID, "IKRW NULL layers with nonzero layer_count");
        }
        seed = 0;
        layout = IKC_REAL_LAYOUT_TAG;
        mode = IKC_STAGE_MODE_REAL_TF;
    } else {
        if (!valid_manifest(d, &seed, &layout, &mode)) FAIL(ARC_INVALID, "invalid weight manifest");
        if (!mode_shape_valid(layout, mode, d))
            FAIL(ARC_INVALID, "hidden_size or Transformer geometry incompatible with layout/mode");
    }
    if (bytes > available(owner->gpu)) FAIL(ARC_OOM, "insufficient VRAM for KV pool");
    o = new_object(OBJ_POOL, owner);
    if (!o) FAIL(ARC_OOM, "KV pool allocation failed");
    o->bytes = bytes;
    o->desc = *d;
    o->desc.weight_manifest = NULL;
    o->seed = seed;
    o->layout = layout;
    o->mode = mode;
    if (is_real) {
        o->ffn_dim = rm.ffn_dim;
        o->n_heads = rm.n_heads;
        o->rope_neox = (rm.flags & IKC_REAL_FLAG_ROPE_NEOX) ? 1u : 0u;
        o->real_flags = rm.flags;
        o->q_dim = rm.n_heads * rm.head_dim;
        o->n_experts = rm.n_experts;
        o->top_k = rm.top_k;
        o->expert_ffn_dim = rm.expert_ffn_dim;
        o->rms_eps = rm.rms_eps;
        o->rope_theta = rm.rope_theta;
    } else if (is_moe) {
        o->moe = mm;
        o->ffn_dim = mm.expert_ffn;
        o->n_heads = mm.n_heads;
        o->rms_eps = mm.rms_eps;
        o->rope_theta = mm.rope_theta;
    }
    rc = zero_buffer(o);
    if (rc) return discard(o, rc, "initialize KV pool");
    *out = o->id;
    DONE();
}

static ArcStatus snap_bytes(ArcKvPool pool, uint64_t *out) {
    Object *o;
    LOCK();
    o = lookup(pool, OBJ_POOL);
    REQUIRE(o && out);
    *out = o->bytes;
    DONE();
}

static ArcStatus snap_save(ArcKvPool pool, void *dst, uint64_t bytes) {
    Object *o;
    LOCK();
    o = lookup(pool, OBJ_POOL);
    REQUIRE(o && bytes == o->bytes && valid_host_range(dst, bytes));
    cl_int rc = cl.EnqueueReadBuffer(o->owner->queue, o->mem, CL_TRUE, 0, bytes, dst, 0, NULL, NULL);
    if (rc) return driver_error(rc, "KV snapshot save");
    DONE();
}

static ArcStatus snap_restore(ArcKvPool pool, const void *src, uint64_t bytes) {
    Object *o;
    LOCK();
    o = lookup(pool, OBJ_POOL);
    REQUIRE(o && bytes == o->bytes && valid_host_range(src, bytes));
    cl_int rc = cl.EnqueueWriteBuffer(o->owner->queue, o->mem, CL_TRUE, 0, bytes, src, 0, NULL, NULL);
    if (rc) return driver_error(rc, "KV snapshot restore");
    DONE();
}


static ArcStatus stage_open(ArcDevice dev, const ArcStageOpen *args, ArcStage *out) {
    Object *pool, *o;
    const ArcStageDesc *d;
    uint32_t i, count, seed = 0, layout = ARCANE_IKC_LAYOUT_Q8_0_PLANAR_V0;
    uint32_t mode = IKC_STAGE_MODE_MATVEC;
    int is_real, is_moe;
    IkcRealWeightManifest rm;
    IkcMoeManifest mm;
    LOCK();
    REQUIRE(out && args && args->struct_size == sizeof(*args));
    if (g_quarantined) FAIL(ARC_TIMEOUT, "backend quarantined");
    d = args->desc;
    pool = lookup(args->kv_pool, OBJ_POOL);
    REQUIRE(pool && pool->owner->id == dev && d && d->struct_size == sizeof(*d));
    is_real = is_ikrw_desc(d);
    is_moe = is_ikme_desc(d);
    if (!kv_pool_size(d, &(uint64_t){0})) FAIL(ARC_INVALID, "invalid stage shape or KV/wire dtype");
    memset(&rm, 0, sizeof(rm));
    memset(&mm, 0, sizeof(mm));
    if (is_moe) {
        memcpy(&mm, d->weight_manifest, sizeof(mm));
        if (!ikc_moe_manifest_valid(&mm, d->layer_begin, d->layer_end, d->hidden,
                                    d->kv_heads, d->head_dim, (uint32_t)d->kv_dtype))
            FAIL(ARC_INVALID, "invalid IKME MoE manifest");
        seed = mm.seed;
        layout = mm.layout;
        mode = IKC_STAGE_MODE_MOE_TF;
    } else if (is_real) {
        memcpy(&rm, d->weight_manifest, sizeof(rm));
        seed = 0;
        layout = IKC_REAL_LAYOUT_TAG;
        mode = IKC_STAGE_MODE_REAL_TF;
        if (!ikc_real_manifest_header_valid(&rm, d->layer_begin, d->layer_end, d->hidden,
                                            d->kv_heads, d->head_dim, (uint32_t)d->kv_dtype))
            FAIL(ARC_INVALID, "invalid IKRW manifest header");
    } else {
        if (!valid_manifest(d, &seed, &layout, &mode)) FAIL(ARC_INVALID, "invalid weight manifest");
    }
    if (!mode_shape_valid(layout, mode, d))
        FAIL(ARC_INVALID, "hidden_size or Transformer geometry incompatible with layout/mode");
    if (d->model_family != pool->desc.model_family || d->layer_begin != pool->desc.layer_begin ||
        d->layer_end != pool->desc.layer_end || d->hidden != pool->desc.hidden ||
        d->max_rows != pool->desc.max_rows || d->slots != pool->desc.slots ||
        d->kv_tokens != pool->desc.kv_tokens || d->kv_heads != pool->desc.kv_heads ||
        d->head_dim != pool->desc.head_dim || d->kv_dtype != pool->desc.kv_dtype ||
        d->wire_dtype != pool->desc.wire_dtype || pool->seed != seed || pool->layout != layout ||
        pool->mode != mode)
        FAIL(ARC_INVALID, "stage descriptor does not match KV pool descriptor");
    if (is_moe && memcmp(&pool->moe, &mm, sizeof(mm)) != 0)
        FAIL(ARC_INVALID, "MoE pool/stage manifest mismatch");

    size_t layer_bytes;
    cl_int rc;
    Object *owner = pool->owner;
    uint64_t left = available(owner->gpu);
    uint64_t scratch = (uint64_t)d->max_rows * d->hidden * sizeof(float);
    count = d->layer_end - d->layer_begin;

    if (mode == IKC_STAGE_MODE_MOE_TF) {
        uint32_t H = d->hidden, kv_dim = d->kv_heads * d->head_dim, ffn = mm.expert_ffn;
        uint32_t E = mm.n_experts, max_dim = ffn > d->hidden ? ffn : d->hidden;
        uint64_t w_hh = 0, w_kh = 0, gate_eb = 0, down_eb = 0, router_b = 0, norm_b = 0;
        uint64_t gate_all_b, up_all_b, down_all_b, layer_w, weights_total, norms_total;
        uint64_t scr_one, scr_total, sel_id_b, sel_w_b, total_all, max_mat_b;
        uint8_t *host_w = NULL;
        float *host_f32 = NULL;
        if (!ikc_moe_mat_bytes(layout, H, H, &w_hh) ||
            !ikc_moe_mat_bytes(layout, kv_dim, H, &w_kh) ||
            !ikc_moe_mat_bytes(layout, ffn, H, &gate_eb) ||
            !ikc_moe_mat_bytes(layout, H, ffn, &down_eb))
            FAIL(ARC_INVALID, "MoE matrix size invalid");
        if ((uint64_t)E > UINT64_MAX / gate_eb || (uint64_t)E > UINT64_MAX / down_eb)
            FAIL(ARC_OOM, "MoE expert byte overflow");
        gate_all_b = (uint64_t)E * gate_eb;
        up_all_b = gate_all_b;
        down_all_b = (uint64_t)E * down_eb;
        if ((uint64_t)E * (uint64_t)H > (uint64_t)SIZE_MAX / (uint64_t)sizeof(float))
            FAIL(ARC_OOM, "MoE F32 buffer byte overflow");
        router_b = (uint64_t)E * (uint64_t)H * (uint64_t)sizeof(float);
        norm_b = (uint64_t)H * (uint64_t)sizeof(float);
        if (w_hh > UINT64_MAX / 2u || w_kh > UINT64_MAX / 2u ||
            gate_all_b > UINT64_MAX / 2u || down_all_b > UINT64_MAX - 2u * w_hh - 2u * w_kh ||
            gate_all_b > UINT64_MAX - 2u * w_hh - 2u * w_kh - down_all_b)
            FAIL(ARC_OOM, "MoE layer byte total overflow");
        layer_w = 2u * w_hh + 2u * w_kh + down_all_b + 2u * gate_all_b;
        if ((uint64_t)count > UINT64_MAX / (layer_w + router_b + 2u * norm_b))
            FAIL(ARC_OOM, "MoE weights byte total overflow");
        weights_total = (layer_w + router_b) * (uint64_t)count;
        norms_total = (2u * norm_b) * (uint64_t)count;
        if ((uint64_t)d->max_rows > UINT64_MAX / ((uint64_t)max_dim * sizeof(float)))
            FAIL(ARC_OOM, "MoE scratch byte overflow");
        scr_one = (uint64_t)d->max_rows * (uint64_t)max_dim * (uint64_t)sizeof(float);
        scr_total = 7u * scr_one;
        sel_id_b = (uint64_t)d->max_rows * mm.top_k * (uint64_t)sizeof(uint32_t);
        sel_w_b = (uint64_t)d->max_rows * mm.top_k * (uint64_t)sizeof(float);
        if (weights_total > UINT64_MAX - norms_total ||
            weights_total + norms_total > UINT64_MAX - scr_total - sel_id_b - sel_w_b)
            FAIL(ARC_OOM, "MoE stage byte total overflow");
        total_all = weights_total + norms_total + scr_total + sel_id_b + sel_w_b;
        if (total_all > (uint64_t)SIZE_MAX || total_all > left)
            FAIL(ARC_OOM, "insufficient VRAM for MoE weights and scratch");
        if (pool->mode != IKC_STAGE_MODE_MOE_TF || pool->layout != layout)
            FAIL(ARC_INVALID, "MoE pool mode/layout mismatch");

        o = new_object(OBJ_STAGE, owner);
        if (!o) FAIL(ARC_OOM, "MoE stage handle allocation failed");
        o->desc = *d;
        o->desc.weight_manifest = NULL;
        o->layout = layout;
        o->mode = mode;
        o->seed = seed;
        o->pool = pool;
        o->bytes = total_all;
        o->moe = mm;
        o->ffn_dim = ffn;
        o->n_heads = mm.n_heads;
        o->rms_eps = mm.rms_eps;
        o->rope_theta = mm.rope_theta;
        o->layers = calloc((size_t)count * 8u, sizeof(cl_mem));
        o->norms = calloc((size_t)count * 2u, sizeof(cl_mem));
        o->scratch = calloc(9u, sizeof(cl_mem));
        if (!o->layers || !o->norms || !o->scratch) {
            if (dispose(o)) g_quarantined = 1;
            FAIL(ARC_OOM, "MoE stage arrays allocation failed");
        }
        max_mat_b = gate_all_b > down_all_b ? gate_all_b : down_all_b;
        if (w_hh > max_mat_b) max_mat_b = w_hh;
        if (w_kh > max_mat_b) max_mat_b = w_kh;
        host_w = (uint8_t *)malloc((size_t)max_mat_b);
        host_f32 = (float *)malloc((size_t)(router_b > norm_b ? router_b : norm_b));
        if (!host_w || !host_f32) {
            free(host_w); free(host_f32);
            if (dispose(o)) g_quarantined = 1;
            FAIL(ARC_OOM, "MoE host fixture allocation failed");
        }

#define MOE_PUT_LAYER(BYTES, SRC) do { \
            cl_mem _cm = cl.CreateBuffer(owner->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, \
                                         (size_t)(BYTES), (void *)(SRC), &rc); \
            if (_cm) o->layers[o->layer_count++] = _cm; \
            if (rc || !_cm) { \
                free(host_w); free(host_f32); \
                return discard(o, rc ? rc : CL_MEM_OBJECT_ALLOCATION_FAILURE, "upload MoE weights"); \
            } \
        } while (0)

        /* Create weights first (8 buffers per local layer), then norms, then scratch:
         * dispose() releases in strict reverse order. */
        for (i = 0; i < count; ++i) {
            uint32_t gl = d->layer_begin + i, e;
            if (!ikc_moe_fill_qmat(host_w, layout, H, H, gl, IKC_MOE_ROLE_WQ, 0u, mm.seed))
                goto moe_gen_fail;
            MOE_PUT_LAYER(w_hh, host_w);
            if (!ikc_moe_fill_qmat(host_w, layout, kv_dim, H, gl, IKC_MOE_ROLE_WK, 0u, mm.seed))
                goto moe_gen_fail;
            MOE_PUT_LAYER(w_kh, host_w);
            if (!ikc_moe_fill_qmat(host_w, layout, kv_dim, H, gl, IKC_MOE_ROLE_WV, 0u, mm.seed))
                goto moe_gen_fail;
            MOE_PUT_LAYER(w_kh, host_w);
            if (!ikc_moe_fill_qmat(host_w, layout, H, H, gl, IKC_MOE_ROLE_WO, 0u, mm.seed))
                goto moe_gen_fail;
            MOE_PUT_LAYER(w_hh, host_w);
            for (e = 0; e < E; ++e)
                if (!ikc_moe_fill_qmat(host_w + (size_t)e * (size_t)gate_eb, layout, ffn, H, gl,
                                       IKC_MOE_ROLE_WGATE, e, mm.seed)) goto moe_gen_fail;
            MOE_PUT_LAYER(gate_all_b, host_w);
            for (e = 0; e < E; ++e)
                if (!ikc_moe_fill_qmat(host_w + (size_t)e * (size_t)gate_eb, layout, ffn, H, gl,
                                       IKC_MOE_ROLE_WUP, e, mm.seed)) goto moe_gen_fail;
            MOE_PUT_LAYER(up_all_b, host_w);
            for (e = 0; e < E; ++e)
                if (!ikc_moe_fill_qmat(host_w + (size_t)e * (size_t)down_eb, layout, H, ffn, gl,
                                       IKC_MOE_ROLE_WDOWN, e, mm.seed)) goto moe_gen_fail;
            MOE_PUT_LAYER(down_all_b, host_w);
            if (!ikc_moe_fill_router(host_f32, gl, E, H, mm.seed)) goto moe_gen_fail;
            MOE_PUT_LAYER(router_b, host_f32);
        }
#undef MOE_PUT_LAYER

        for (i = 0; i < count * 2u; ++i) {
            uint32_t gl = d->layer_begin + i / 2u;
            uint32_t role = (i % 2u) == 0u ? IKC_MOE_ROLE_ATTN_NORM : IKC_MOE_ROLE_FFN_NORM;
            cl_mem cm;
            ikc_moe_fill_norm(host_f32, gl, role, H, mm.seed);
            cm = cl.CreateBuffer(owner->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                 (size_t)norm_b, host_f32, &rc);
            if (cm) o->norms[o->norm_count++] = cm;
            if (rc || !cm) {
                free(host_w); free(host_f32);
                return discard(o, rc ? rc : CL_MEM_OBJECT_ALLOCATION_FAILURE, "upload MoE norms");
            }
        }
        free(host_w);
        free(host_f32);
        for (i = 0; i < 9u; ++i) {
            size_t bsz = (size_t)(i < 7u ? scr_one : (i == 7u ? sel_id_b : sel_w_b));
            cl_mem cm = cl.CreateBuffer(owner->context, CL_MEM_READ_WRITE, bsz, NULL, &rc);
            if (cm) o->scratch[o->scratch_count++] = cm;
            if (rc || !cm)
                return discard(o, rc ? rc : CL_MEM_OBJECT_ALLOCATION_FAILURE, "create MoE scratch");
        }
        *out = o->id;
        DONE();

moe_gen_fail:
        free(host_w); free(host_f32);
        if (dispose(o)) g_quarantined = 1;
        FAIL(ARC_OOM, "MoE fixture generation failed");
    }

    if (mode == IKC_STAGE_MODE_REAL_TF) {
        uint32_t H = d->hidden, kv_dim = d->kv_heads * d->head_dim, ffn = rm.ffn_dim;
        uint32_t q_dim = rm.n_heads * rm.head_dim, max_dim = H, j, lm_groups = 0;
        uint32_t tk_alloc = rm.top_k ? rm.top_k : 1u;
        uint64_t wbytes = 0, scr_one, scr_total, moe_scr_b, sg_dim, sg_extra = 0, total_all, lm_extra = 0;
        uint64_t arena_used = 0, arena_bytes = 0, arena_pad = 0, sub_align = 256u;
        uint64_t lm_onorm_off = 0, lm_head_off = 0;
        int use_pal_arena = 0;
        if (q_dim > max_dim) max_dim = q_dim;
        if (ffn > max_dim) max_dim = ffn;
        if (rm.expert_ffn_dim > max_dim) max_dim = rm.expert_ffn_dim;
        if (!ikc_real_opt_lm_head_valid(&rm))
            FAIL(ARC_INVALID, "invalid IKRW output_norm/lm_head pair");
        if (pool->mode != IKC_STAGE_MODE_REAL_TF || pool->layout != IKC_REAL_LAYOUT_TAG ||
            pool->seed != 0u || pool->ffn_dim != ffn || pool->n_heads != rm.n_heads ||
            pool->real_flags != rm.flags || pool->n_experts != rm.n_experts ||
            pool->top_k != rm.top_k || pool->expert_ffn_dim != rm.expert_ffn_dim ||
            pool->rms_eps != rm.rms_eps || pool->rope_theta != rm.rope_theta)
            FAIL(ARC_INVALID, "IKRW pool/stage manifest mismatch");
        if (!rm.layers || rm.layer_count != (uint64_t)count ||
            !valid_host_range(rm.layers, (uint64_t)count * sizeof(IkcRealLayerDesc)))
            FAIL(ARC_INVALID, "IKRW stage requires layer_count == stage layer count");
        if (rm.lm_head.data) {
            uint64_t lx, lpv;
            if (!valid_host_range(rm.output_norm.data, rm.output_norm.bytes) ||
                !valid_host_range(rm.lm_head.data, rm.lm_head.bytes))
                FAIL(ARC_INVALID, "IKRW lm_head host range invalid");
            lm_groups = rm.lm_head.rows < 2048u ? rm.lm_head.rows : 2048u;
            lx = (uint64_t)H * (uint64_t)sizeof(float);
            lpv = (uint64_t)lm_groups * (uint64_t)sizeof(float);
            if (rm.lm_head.bytes > UINT64_MAX - rm.output_norm.bytes - lx - 3u * lpv - 12u)
                FAIL(ARC_OOM, "IKRW lm_head byte overflow");
            lm_extra = rm.output_norm.bytes + rm.lm_head.bytes + lx + 3u * lpv + 12u;
        }
        for (i = 0; i < count; ++i) {
            const IkcRealLayerDesc *L = &rm.layers[i];
            if (!real_layer_valid(L, H, q_dim, kv_dim, ffn, d->head_dim,
                                  rm.n_experts, rm.expert_ffn_dim) ||
                !real_layer_host_ranges_valid(L))
                FAIL(ARC_INVALID, "invalid IKRW tensor descriptor");
            for (j = 0; j < 18u; ++j) {
                const IkcRealTensorDesc *ts = real_slot((IkcRealLayerDesc *)L, j);
                if (ts->data) {
                    if (ts->bytes > UINT64_MAX - wbytes) FAIL(ARC_OOM, "IKRW weight bytes overflow");
                    wbytes += ts->bytes;
                }
            }
        }
        sg_dim = (uint64_t)max_dim;
        if (owner->use_wave32_lds && owner->max_wg_size >= 128u && rm.n_experts > 0u) {
            uint64_t need_sg;
            if (rm.expert_ffn_dim > UINT64_MAX / (uint64_t)tk_alloc)
                FAIL(ARC_OOM, "IKRW MoE sg scratch overflow");
            need_sg = (uint64_t)tk_alloc * (uint64_t)rm.expert_ffn_dim;
            if (need_sg > sg_dim) sg_dim = need_sg;
        }
        if (sg_dim > (uint64_t)max_dim) {
            uint64_t d_sg = sg_dim - (uint64_t)max_dim;
            uint64_t rf = (uint64_t)d->max_rows * (uint64_t)sizeof(float);
            if (!rf || d_sg > UINT64_MAX / rf || d_sg > (uint64_t)SIZE_MAX / rf)
                FAIL(ARC_OOM, "IKRW MoE sg scratch overflow");
            sg_extra = d_sg * rf;
        }
        scr_one = (uint64_t)d->max_rows * (uint64_t)max_dim * (uint64_t)sizeof(float);
        moe_scr_b = ((uint64_t)d->max_rows * (uint64_t)H +
                     2u * (uint64_t)d->max_rows * (uint64_t)tk_alloc) * (uint64_t)sizeof(float);
        if (moe_scr_b > (uint64_t)SIZE_MAX || sg_extra > (uint64_t)SIZE_MAX - moe_scr_b ||
            scr_one > (UINT64_MAX - moe_scr_b - sg_extra) / 7u ||
            scr_one > ((uint64_t)SIZE_MAX - moe_scr_b - sg_extra) / 7u)
            FAIL(ARC_OOM, "IKRW scratch overflow");
        scr_total = scr_one * 7u + moe_scr_b + sg_extra;
        if (wbytes > UINT64_MAX - scr_total || lm_extra > UINT64_MAX - wbytes - scr_total ||
            wbytes + scr_total + lm_extra > SIZE_MAX)
            FAIL(ARC_OOM, "IKRW stage byte total overflow");
        total_all = wbytes + scr_total + lm_extra;
        if (total_all > left) FAIL(ARC_OOM, "insufficient VRAM for IKRW weights and scratch");

        /* AMD-APP PAL (gfx1200) silently places sub-allocated <128 MiB buffers into
         * host-read (~1.8 GB/s) memory under VRAM pressure, whereas a single >=128 MiB
         * CL_MEM_READ_ONLY parent arena sliced via clCreateSubBuffer stays in VRAM. */
        if (owner->use_wave32_lds && wbytes + (rm.lm_head.data ? (rm.output_norm.bytes + rm.lm_head.bytes) : 0u) >= (UINT64_C(24) << 20)) {
            uint64_t raw_w = wbytes + (rm.lm_head.data ? (rm.output_norm.bytes + rm.lm_head.bytes) : 0u);
            uint64_t non_w = total_all - raw_w;
            uint64_t cur = 0;
            int ovf = 0;
            sub_align = (uint64_t)(owner->gpu->alignment / 8u);
            if (sub_align < 256u) sub_align = 256u;
            for (i = 0; i < count && !ovf; ++i) {
                const IkcRealLayerDesc *L = &rm.layers[i];
                for (j = 0; j < 18u; ++j) {
                    const IkcRealTensorDesc *ts = real_slot((IkcRealLayerDesc *)L, j);
                    if (ts->data) {
                        uint64_t rem = cur % sub_align;
                        uint64_t pad = rem ? (sub_align - rem) : 0u;
                        if (pad > UINT64_MAX - cur || ts->bytes > UINT64_MAX - (cur + pad)) { ovf = 1; break; }
                        cur += pad + ts->bytes;
                    }
                }
            }
            if (!ovf && rm.lm_head.data) {
                uint64_t rem = cur % sub_align;
                uint64_t pad = rem ? (sub_align - rem) : 0u;
                if (pad > UINT64_MAX - cur || rm.output_norm.bytes > UINT64_MAX - (cur + pad)) ovf = 1;
                else { lm_onorm_off = cur + pad; cur = lm_onorm_off + rm.output_norm.bytes; }
                if (!ovf) {
                    rem = cur % sub_align;
                    pad = rem ? (sub_align - rem) : 0u;
                    if (pad > UINT64_MAX - cur || rm.lm_head.bytes > UINT64_MAX - (cur + pad)) ovf = 1;
                    else { lm_head_off = cur + pad; cur = lm_head_off + rm.lm_head.bytes; }
                }
            }
            if (!ovf) {
                const uint64_t min_pal_arena = UINT64_C(128) << 20;
                arena_used = cur;
                arena_bytes = arena_used < min_pal_arena ? min_pal_arena : arena_used;
                if (arena_bytes <= SIZE_MAX && non_w <= left && arena_bytes <= left - non_w) {
                    arena_pad = arena_bytes - raw_w;
                    if (arena_pad <= UINT64_MAX - total_all && total_all + arena_pad <= SIZE_MAX) {
                        use_pal_arena = 1;
                        total_all += arena_pad;
                    }
                }
            }
        }

        o = new_object(OBJ_STAGE, owner);
        if (!o) FAIL(ARC_OOM, "stage handle allocation failed");
        o->desc = *d;
        o->desc.weight_manifest = NULL;
        o->layout = layout;
        o->mode = mode;
        o->seed = seed;
        o->pool = pool;
        o->bytes = total_all;
        o->ffn_dim = ffn;
        o->n_heads = rm.n_heads;
        o->rope_neox = (rm.flags & IKC_REAL_FLAG_ROPE_NEOX) ? 1u : 0u;
        o->real_flags = rm.flags;
        o->q_dim = q_dim;
        o->n_experts = rm.n_experts;
        o->top_k = rm.top_k;
        o->expert_ffn_dim = rm.expert_ffn_dim;
        o->rms_eps = rm.rms_eps;
        o->rope_theta = rm.rope_theta;
        o->layers = calloc((size_t)count * 18u, sizeof(cl_mem));
        o->scratch = calloc(10u, sizeof(cl_mem));
        o->real_layers = calloc((size_t)count, sizeof(IkcRealLayerDesc));
        if (!o->layers || !o->scratch || !o->real_layers) {
            if (dispose(o)) g_quarantined = 1;
            FAIL(ARC_OOM, "IKRW stage arrays allocation failed");
        }
        if (use_pal_arena) {
            o->weight_arena = cl.CreateBuffer(owner->context, CL_MEM_READ_ONLY,
                                              (size_t)arena_bytes, NULL, &rc);
            if (rc || !o->weight_arena)
                return discard(o, rc ? rc : CL_MEM_OBJECT_ALLOCATION_FAILURE,
                               "create IKRW PAL weight arena");
        }
        /* Upload weights/norms (incl. router + 3 expert banks) first, then scratch,
         * so dispose() releases cl_mem objects in strict reverse order. */
        {
            uint64_t off = 0;
            for (i = 0; i < count; ++i) {
                o->real_layers[i] = rm.layers[i];
                for (j = 0; j < 18u; ++j) {
                    IkcRealTensorDesc *dst = real_slot(&o->real_layers[i], j);
                    if (dst->data) {
                        cl_mem cm = NULL;
                        if (use_pal_arena) {
                            uint64_t rem = off % sub_align;
                            ikc_cl_buffer_region reg;
                            if (rem) off += sub_align - rem;
                            reg.origin = (size_t)off;
                            reg.size = (size_t)dst->bytes;
                            cm = cl.CreateSubBuffer(o->weight_arena, CL_MEM_READ_ONLY,
                                                    CL_BUFFER_CREATE_TYPE_REGION, &reg, &rc);
                            if (cm) o->layers[o->layer_count++] = cm;
                            if (rc || !cm)
                                return discard(o, rc ? rc : CL_MEM_OBJECT_ALLOCATION_FAILURE,
                                               "create IKRW weight sub-buffer");
                            rc = cl.EnqueueWriteBuffer(owner->queue, o->weight_arena, CL_TRUE,
                                                       (size_t)off, (size_t)dst->bytes,
                                                       dst->data, 0, NULL, NULL);
                            if (rc) return discard(o, rc, "upload IKRW weight into arena");
                            off += dst->bytes;
                        } else {
                            cm = cl.CreateBuffer(owner->context,
                                                 CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                                 (size_t)dst->bytes, (void *)dst->data, &rc);
                            if (cm) o->layers[o->layer_count++] = cm;
                            if (rc || !cm)
                                return discard(o, rc ? rc : CL_MEM_OBJECT_ALLOCATION_FAILURE,
                                               "upload IKRW tensor");
                        }
                        dst->data = (const void *)cm;
                    } else {
                        dst->bytes = 0;
                    }
                }
            }
        }
        o->scratch_rows = 1u;
        for (i = 0; i < 10u; ++i) {
            size_t bsz = i == 5u ? (size_t)o->scratch_rows * (size_t)sg_dim * sizeof(float) :
                         (i < 7u ? (size_t)o->scratch_rows * (size_t)max_dim * sizeof(float) :
                          (i == 7u ? (size_t)o->scratch_rows * (size_t)H * sizeof(float) :
                           (size_t)o->scratch_rows * (size_t)tk_alloc * sizeof(float)));
            cl_mem cm = cl.CreateBuffer(owner->context, CL_MEM_READ_WRITE, bsz, NULL, &rc);
            if (cm) o->scratch[o->scratch_count++] = cm;
            if (rc || !cm) return discard(o, rc ? rc : CL_MEM_OBJECT_ALLOCATION_FAILURE, "create IKRW scratch");
        }
        /* Pre-allocate M>1 batched MoE scratch up to min(max_rows, 64) * top_k when
         * headroom allows so even the first M=5..64 prefill avoids clCreateBuffer stalls. */
        if (owner->use_wave32_lds && owner->max_wg_size >= 128u &&
            rm.n_experts > 0u && rm.n_experts <= 256u &&
            rm.top_k > 0u && rm.top_k <= 16u && d->max_rows > 1u) {
            uint32_t pre_rows = d->max_rows < 64u ? d->max_rows : 64u;
            uint64_t p64 = (uint64_t)pre_rows * (uint64_t)rm.top_k;
            if (p64 > 0u && p64 <= UINT32_MAX && p64 <= (uint64_t)UINT32_MAX / (uint64_t)H) {
                uint64_t meta_b = p64 * (uint64_t)sizeof(uint32_t);
                uint64_t dn_b = p64 * (uint64_t)H * (uint64_t)sizeof(float);
                if (meta_b <= (uint64_t)SIZE_MAX && dn_b <= (uint64_t)SIZE_MAX &&
                    meta_b <= (UINT64_MAX - dn_b - 4u) / 4u) {
                    uint64_t pre_b = 4u * meta_b + 4u + dn_b;
                    if (pre_b <= available(owner->gpu)) {
                        cl_int prc = 0;
                        o->moe_grp_rj = cl.CreateBuffer(owner->context, CL_MEM_READ_WRITE, (size_t)meta_b, NULL, &prc);
                        if (!prc && o->moe_grp_rj) o->moe_chunk_e = cl.CreateBuffer(owner->context, CL_MEM_READ_WRITE, (size_t)meta_b, NULL, &prc);
                        if (!prc && o->moe_chunk_e) o->moe_chunk_off = cl.CreateBuffer(owner->context, CL_MEM_READ_WRITE, (size_t)meta_b, NULL, &prc);
                        if (!prc && o->moe_chunk_off) o->moe_chunk_cnt = cl.CreateBuffer(owner->context, CL_MEM_READ_WRITE, (size_t)meta_b, NULL, &prc);
                        if (!prc && o->moe_chunk_cnt) o->moe_n_chunks = cl.CreateBuffer(owner->context, CL_MEM_READ_WRITE, sizeof(uint32_t), NULL, &prc);
                        if (!prc && o->moe_n_chunks) o->moe_dn_tmp = cl.CreateBuffer(owner->context, CL_MEM_READ_WRITE, (size_t)dn_b, NULL, &prc);
                        if (!prc && o->moe_dn_tmp) {
                            o->moe_batch_cap_p = (uint32_t)p64;
                            o->moe_batch_bytes = pre_b;
                            o->bytes += pre_b;
                        } else {
                            if (o->moe_dn_tmp && cl.ReleaseMemObject(o->moe_dn_tmp) != CL_SUCCESS) g_quarantined = 1;
                            if (o->moe_n_chunks && cl.ReleaseMemObject(o->moe_n_chunks) != CL_SUCCESS) g_quarantined = 1;
                            if (o->moe_chunk_cnt && cl.ReleaseMemObject(o->moe_chunk_cnt) != CL_SUCCESS) g_quarantined = 1;
                            if (o->moe_chunk_off && cl.ReleaseMemObject(o->moe_chunk_off) != CL_SUCCESS) g_quarantined = 1;
                            if (o->moe_chunk_e && cl.ReleaseMemObject(o->moe_chunk_e) != CL_SUCCESS) g_quarantined = 1;
                            if (o->moe_grp_rj && cl.ReleaseMemObject(o->moe_grp_rj) != CL_SUCCESS) g_quarantined = 1;
                            o->moe_grp_rj = o->moe_chunk_e = o->moe_chunk_off = o->moe_chunk_cnt = o->moe_n_chunks = o->moe_dn_tmp = NULL;
                            if (g_quarantined) return discard(o, prc ? prc : -1, "IKRW MoE batched pre-alloc rollback failed");
                        }
                    }
                }
            }
        }
        if (rm.lm_head.data) {
            /* Created after layers and scratch; dispose() releases these first in reverse order. */
            if (use_pal_arena) {
                ikc_cl_buffer_region r_on = {(size_t)lm_onorm_off, (size_t)rm.output_norm.bytes};
                ikc_cl_buffer_region r_lm = {(size_t)lm_head_off, (size_t)rm.lm_head.bytes};
                o->lm_onorm = cl.CreateSubBuffer(o->weight_arena, CL_MEM_READ_ONLY,
                                                 CL_BUFFER_CREATE_TYPE_REGION, &r_on, &rc);
                if (rc || !o->lm_onorm) return discard(o, rc ? rc : CL_MEM_OBJECT_ALLOCATION_FAILURE, "sub-buffer IKRW output_norm");
                rc = cl.EnqueueWriteBuffer(owner->queue, o->weight_arena, CL_TRUE,
                                           (size_t)lm_onorm_off, (size_t)rm.output_norm.bytes,
                                           rm.output_norm.data, 0, NULL, NULL);
                if (rc) return discard(o, rc, "upload IKRW output_norm into arena");
                o->lm_head_w = cl.CreateSubBuffer(o->weight_arena, CL_MEM_READ_ONLY,
                                                  CL_BUFFER_CREATE_TYPE_REGION, &r_lm, &rc);
                if (rc || !o->lm_head_w) return discard(o, rc ? rc : CL_MEM_OBJECT_ALLOCATION_FAILURE, "sub-buffer IKRW lm_head");
                rc = cl.EnqueueWriteBuffer(owner->queue, o->weight_arena, CL_TRUE,
                                           (size_t)lm_head_off, (size_t)rm.lm_head.bytes,
                                           rm.lm_head.data, 0, NULL, NULL);
                if (rc) return discard(o, rc, "upload IKRW lm_head into arena");
            } else {
                o->lm_onorm = cl.CreateBuffer(owner->context,
                                              CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                              (size_t)rm.output_norm.bytes, (void *)rm.output_norm.data, &rc);
                if (rc || !o->lm_onorm) return discard(o, rc ? rc : CL_MEM_OBJECT_ALLOCATION_FAILURE, "upload IKRW output_norm");
                o->lm_head_w = cl.CreateBuffer(owner->context,
                                               CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                               (size_t)rm.lm_head.bytes, (void *)rm.lm_head.data, &rc);
                if (rc || !o->lm_head_w) return discard(o, rc ? rc : CL_MEM_OBJECT_ALLOCATION_FAILURE, "upload IKRW lm_head");
            }
            o->lm_xn = cl.CreateBuffer(owner->context, CL_MEM_READ_WRITE, (size_t)H * sizeof(float), NULL, &rc);
            if (rc || !o->lm_xn) return discard(o, rc ? rc : CL_MEM_OBJECT_ALLOCATION_FAILURE, "create IKRW lm_xn");
            o->lm_part_val = cl.CreateBuffer(owner->context, CL_MEM_READ_WRITE, (size_t)lm_groups * sizeof(float), NULL, &rc);
            if (rc || !o->lm_part_val) return discard(o, rc ? rc : CL_MEM_OBJECT_ALLOCATION_FAILURE, "create IKRW lm_part_val");
            o->lm_part_id = cl.CreateBuffer(owner->context, CL_MEM_READ_WRITE, (size_t)lm_groups * sizeof(uint32_t), NULL, &rc);
            if (rc || !o->lm_part_id) return discard(o, rc ? rc : CL_MEM_OBJECT_ALLOCATION_FAILURE, "create IKRW lm_part_id");
            o->lm_part_bad = cl.CreateBuffer(owner->context, CL_MEM_READ_WRITE, (size_t)lm_groups * sizeof(uint32_t), NULL, &rc);
            if (rc || !o->lm_part_bad) return discard(o, rc ? rc : CL_MEM_OBJECT_ALLOCATION_FAILURE, "create IKRW lm_part_bad");
            o->lm_out = cl.CreateBuffer(owner->context, CL_MEM_READ_WRITE, 12u, NULL, &rc);
            if (rc || !o->lm_out) return discard(o, rc ? rc : CL_MEM_OBJECT_ALLOCATION_FAILURE, "create IKRW lm_out");
            o->vocab_size = rm.lm_head.rows;
            o->lm_groups = lm_groups;
            o->lm_head_type = rm.lm_head.ggml_type;
            o->has_lm_head = 1u;
        }
        *out = o->id;
        DONE();
    }

    if (mode == IKC_STAGE_MODE_TRANSFORMER) {
        uint32_t kv_dim = d->kv_heads * d->head_dim, m;
        size_t mat_bytes[IKC_TF_M_COUNT], sum_mats = 0, norms_total, scr_total, weights_total, total_all;
        uint8_t *host_w = NULL;
        float *host_norms = NULL;
        size_t max_mat_bytes = 0;
        if (scratch > SIZE_MAX / 7u) FAIL(ARC_OOM, "Transformer scratch overflow");
        scr_total = (size_t)scratch * 7u;
        if ((uint64_t)count > UINT64_MAX / (2u * (uint64_t)d->hidden * sizeof(float)) ||
            (uint64_t)count * 2u * d->hidden * sizeof(float) > SIZE_MAX)
            FAIL(ARC_OOM, "Transformer norm byte overflow");
        norms_total = (size_t)count * 2u * d->hidden * sizeof(float);
        for (m = 0; m < IKC_TF_M_COUNT; ++m) {
            uint32_t n_out = (m == IKC_TF_M_WK || m == IKC_TF_M_WV) ? kv_dim : d->hidden;
            if (!layout_layer_bytes(layout, n_out, d->hidden, &mat_bytes[m]) ||
                mat_bytes[m] > SIZE_MAX - sum_mats)
                FAIL(ARC_INVALID, "Transformer weight size invalid");
            sum_mats += mat_bytes[m];
            if (mat_bytes[m] > max_mat_bytes) max_mat_bytes = mat_bytes[m];
        }
        if (sum_mats > SIZE_MAX / count || scr_total > SIZE_MAX - norms_total)
            FAIL(ARC_OOM, "Transformer stage byte total overflow");
        weights_total = sum_mats * count;
        if (weights_total > SIZE_MAX - scr_total - norms_total)
            FAIL(ARC_OOM, "Transformer stage byte total overflow");
        total_all = weights_total + norms_total + scr_total;
        if ((uint64_t)total_all > left)
            FAIL(ARC_OOM, "insufficient VRAM for Transformer weights, norms and scratch");

        o = new_object(OBJ_STAGE, owner);
        if (!o) FAIL(ARC_OOM, "stage handle allocation failed");
        o->desc = *d;
        o->desc.weight_manifest = NULL;
        o->layout = layout;
        o->mode = mode;
        o->seed = seed;
        o->pool = pool;
        o->bytes = total_all;
        o->layers = calloc((size_t)count * IKC_TF_M_COUNT, sizeof(cl_mem));
        o->norms = calloc((size_t)count * 2u, sizeof(cl_mem));
        o->scratch = calloc(7u, sizeof(cl_mem));
        if (!o->layers || !o->norms || !o->scratch) { if (dispose(o)) g_quarantined = 1; FAIL(ARC_OOM, "stage arrays allocation failed"); }

        host_w = (uint8_t *)malloc(max_mat_bytes);
        host_norms = (float *)malloc(norms_total);
        if (!host_w || !host_norms) {
            free(host_w); free(host_norms);
            if (dispose(o)) g_quarantined = 1;
            FAIL(ARC_OOM, "host Transformer fixture allocation failed");
        }
        for (i = 0; i < count; ++i) {
            uint32_t gl = d->layer_begin + i;
            ikc_tf_fill_norm(host_norms + (size_t)(2u * i) * d->hidden, gl,
                             IKC_TF_ROLE_ATTN_NORM, d->hidden, seed);
            ikc_tf_fill_norm(host_norms + (size_t)(2u * i + 1u) * d->hidden, gl,
                             IKC_TF_ROLE_FFN_NORM, d->hidden, seed);
        }
        /* Create weights, then norms, then scratch (dispose releases strict reverse). */
        for (i = 0; i < count; ++i) {
            uint32_t gl = d->layer_begin + i;
            for (m = 0; m < IKC_TF_M_COUNT; ++m) {
                uint32_t n_out = (m == IKC_TF_M_WK || m == IKC_TF_M_WV) ? kv_dim : d->hidden;
                cl_mem cm;
                if (!fill_tf_mat_into(host_w, layout, n_out, d->hidden, gl, TF_MAT_ROLES_OCL[m], seed)) {
                    free(host_w); free(host_norms);
                    if (dispose(o)) g_quarantined = 1;
                    FAIL(ARC_OOM, "Transformer weight fixture generation failed");
                }
                cm = cl.CreateBuffer(owner->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                     mat_bytes[m], host_w, &rc);
                if (rc || !cm) {
                    if (cm) o->layers[o->layer_count++] = cm;
                    free(host_w); free(host_norms);
                    return discard(o, rc ? rc : CL_MEM_OBJECT_ALLOCATION_FAILURE, "upload Transformer weights");
                }
                o->layers[o->layer_count++] = cm;
            }
        }
        for (i = 0; i < count * 2u; ++i) {
            cl_mem cm = cl.CreateBuffer(owner->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                        (size_t)d->hidden * sizeof(float),
                                        host_norms + (size_t)i * d->hidden, &rc);
            if (cm) o->norms[o->norm_count++] = cm;
            if (rc || !cm) {
                free(host_w); free(host_norms);
                return discard(o, rc ? rc : CL_MEM_OBJECT_ALLOCATION_FAILURE, "upload Transformer norms");
            }
        }
        free(host_w);
        free(host_norms);
        for (i = 0; i < 7u; ++i) {
            cl_mem cm = cl.CreateBuffer(owner->context, CL_MEM_READ_WRITE, (size_t)scratch, NULL, &rc);
            if (cm) o->scratch[o->scratch_count++] = cm;
            if (rc || !cm)
                return discard(o, rc ? rc : CL_MEM_OBJECT_ALLOCATION_FAILURE, "create Transformer scratch");
        }
        *out = o->id;
        DONE();
    }

    if (!layout_layer_bytes(layout, d->hidden, d->hidden, &layer_bytes) ||
        scratch > SIZE_MAX || scratch > left || layer_bytes > (left - scratch) / count)
        FAIL(ARC_OOM, "insufficient VRAM for stage weights and scratch");
    o = new_object(OBJ_STAGE, owner);
    if (!o) FAIL(ARC_OOM, "stage handle allocation failed");
    o->desc = *d;
    o->desc.weight_manifest = NULL;
    o->layout = layout;
    o->mode = mode;
    o->seed = seed;
    o->pool = pool;
    o->bytes = scratch + (uint64_t)layer_bytes * count;
    o->layers = calloc(count, sizeof(*o->layers));
    if (!o->layers) { if (dispose(o)) g_quarantined = 1; FAIL(ARC_OOM, "stage layer table allocation failed"); }
    o->mem = cl.CreateBuffer(owner->context, CL_MEM_READ_WRITE, (size_t)scratch, NULL, &rc);
    if (rc || !o->mem) return discard(o, rc, "create stage scratch");
    for (i = 0; i < count; ++i) {
        size_t bytes = 0;
        uint8_t *packed = layout == ARCANE_IKC_LAYOUT_Q6_K_PACKED
            ? build_q6_k_rows(d->hidden, d->hidden, d->layer_begin + i, seed, &bytes)
            : (layout == ARCANE_IKC_LAYOUT_Q4_K_PACKED
               ? build_q4_k_layer(d->layer_begin + i, d->hidden, seed, &bytes)
               : build_packed_layer(d->layer_begin + i, d->hidden, seed, &bytes));
        if (!packed || bytes != layer_bytes) {
            free(packed);
            if (dispose(o)) g_quarantined = 1;
            FAIL(ARC_OOM, "stage weight generation failed");
        }
        o->layers[i] = cl.CreateBuffer(owner->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                       bytes, packed, &rc);
        free(packed);
        if (rc || !o->layers[i]) return discard(o, rc ? rc : CL_MEM_OBJECT_ALLOCATION_FAILURE, "upload packed weights");
        ++o->layer_count;
    }
    *out = o->id;
    DONE();
}

static ArcStatus stage_close(ArcStage s) { return destroy_simple(s, OBJ_STAGE); }

/* Sequential non-FMA mode-1 Transformer layer stack on the OpenCL stream. */
static ArcStatus stage_forward_tf(Object *o, Object *b, Object *s, Object *e,
                                  uint32_t rows, uint32_t slot, uint64_t position) {
    const ArcStageDesc *d = &o->desc;
    const uint32_t H = d->hidden, hd = d->head_dim, kv_heads = d->kv_heads;
    const uint32_t kv_dim = kv_heads * hd, n_heads = H / hd;
    const uint32_t is_fp16 = d->kv_dtype == ARC_DT_FP16 ? 1u : 0u;
    const cl_ulong k_total_elems = (cl_ulong)(o->pool->bytes / 4u);
    cl_mem sxn = o->scratch[0], sq = o->scratch[1], sk = o->scratch[2], sv = o->scratch[3];
    cl_mem sattn = o->scratch[4], sg = o->scratch[5], su = o->scratch[6];
    cl_mem x = b->mem, pool_mem = o->pool->mem;
    cl_kernel kern;
    cl_event ev = NULL;
    cl_int rc = 0;
    cl_uint l;
#define KARG(k, i, val) do { if (!rc) rc = cl.SetKernelArg((k), (cl_uint)(i), sizeof(val), &(val)); } while (0)
#define RUN1(k, nwork) do { \
        size_t _g[1]; _g[0] = (size_t)(nwork); \
        if (!rc) rc = cl.EnqueueNDRangeKernel(s->queue, (k), 1, NULL, _g, NULL, 0, NULL, NULL); \
        if (rc) return driver_error(rc, "Transformer EnqueueNDRangeKernel"); \
    } while (0)
#define RUN64(k, n1) do { \
        size_t _g[2] = {64u, (size_t)(n1)}, _l[2] = {64u, 1u}; \
        if (!rc) rc = cl.EnqueueNDRangeKernel(s->queue, (k), 2, NULL, _g, _l, 0, NULL, NULL); \
        if (rc) return driver_error(rc, "Transformer WG64 EnqueueNDRangeKernel"); \
    } while (0)
#define SETERR() do { if (rc) return driver_error(rc, "Transformer SetKernelArg"); } while (0)

    for (l = 0; l < d->layer_end - d->layer_begin; ++l) {
        cl_uint base_idx = (cl_uint)l * (cl_uint)IKC_TF_M_COUNT;
        const cl_mem wq = o->layers[base_idx + IKC_TF_M_WQ];
        const cl_mem wk = o->layers[base_idx + IKC_TF_M_WK];
        const cl_mem wv = o->layers[base_idx + IKC_TF_M_WV];
        const cl_mem wo = o->layers[base_idx + IKC_TF_M_WO];
        const cl_mem wg = o->layers[base_idx + IKC_TF_M_WGATE];
        const cl_mem wu = o->layers[base_idx + IKC_TF_M_WUP];
        const cl_mem wd = o->layers[base_idx + IKC_TF_M_WDOWN];
        const cl_uint h_u = H, hd_u = hd, kv_heads_u = kv_heads, rows_u = rows, kv_dim_u = kv_dim;
        const cl_uint kvt_u = d->kv_tokens;
        const cl_ulong pos_ul = (cl_ulong)position, layer_off_ul = (cl_ulong)l * d->slots * d->kv_tokens * kv_dim;
        const cl_uint count_u = rows * H;
        const cl_mem an = o->norms[2u * l], fn = o->norms[2u * l + 1u];

        /* 1. RMSNorm (pre-attn) */
        kern = o->owner->kernels[K_TF_RMSNORM];
        KARG(kern, 0, x); KARG(kern, 1, an); KARG(kern, 2, sxn); KARG(kern, 3, h_u); KARG(kern, 4, rows_u);
        SETERR();
        RUN64(kern, rows_u);

        /* 2. Q/K/V matvec */
        {
            struct { cl_mem w, in, out; cl_uint n; } mv[3] = {
                {wq, sxn, sq, h_u}, {wk, sxn, sk, kv_dim_u}, {wv, sxn, sv, kv_dim_u}
            };
            unsigned mi;
            kern = o->owner->kernels[o->layout == ARCANE_IKC_LAYOUT_Q4_K_PACKED ? K_Q4_MV : K_Q6_MV];
            for (mi = 0; mi < 3u; ++mi) {
                cl_uint nout = mv[mi].n, kin = h_u;
                cl_mem wm = mv[mi].w, inm = mv[mi].in, outm = mv[mi].out;
                KARG(kern, 0, wm); KARG(kern, 1, inm); KARG(kern, 2, outm);
                KARG(kern, 3, nout); KARG(kern, 4, kin); KARG(kern, 5, rows_u);
                SETERR();
                RUN1(kern, (size_t)rows_u * nout);
            }
        }

        /* 3. RoPE on Q (stride H, n_heads) and K (stride kv_dim, kv_heads) */
        kern = o->owner->kernels[K_TF_ROPE];
        KARG(kern, 0, sq); KARG(kern, 1, h_u); KARG(kern, 2, n_heads); KARG(kern, 3, hd_u); KARG(kern, 4, rows_u); KARG(kern, 5, pos_ul);
        SETERR();
        RUN1(kern, (size_t)rows * (n_heads * (hd / 2u)));
        KARG(kern, 0, sk); KARG(kern, 1, kv_dim_u); KARG(kern, 2, kv_heads_u); KARG(kern, 3, hd_u); KARG(kern, 4, rows_u); KARG(kern, 5, pos_ul);
        SETERR();
        RUN1(kern, (size_t)rows * (kv_heads * (hd / 2u)));

        /* 4. KV cache store */
        kern = o->owner->kernels[K_TF_KV_STORE];
        KARG(kern, 0, sk); KARG(kern, 1, sv); KARG(kern, 2, pool_mem); KARG(kern, 3, kv_dim_u);
        KARG(kern, 4, rows_u); KARG(kern, 5, kvt_u); KARG(kern, 6, pos_ul);
        KARG(kern, 7, slot); KARG(kern, 8, layer_off_ul); KARG(kern, 9, k_total_elems); KARG(kern, 10, is_fp16);
        SETERR();
        RUN1(kern, (size_t)rows * kv_dim);

        /* 5. Causal GQA online softmax */
        kern = o->owner->kernels[K_TF_GQA];
        KARG(kern, 0, sq); KARG(kern, 1, pool_mem); KARG(kern, 2, sattn); KARG(kern, 3, h_u);
        KARG(kern, 4, hd_u); KARG(kern, 5, kv_heads_u); KARG(kern, 6, rows_u); KARG(kern, 7, pos_ul);
        KARG(kern, 8, slot); KARG(kern, 9, kvt_u); KARG(kern, 10, kv_dim_u); KARG(kern, 11, layer_off_ul);
        KARG(kern, 12, k_total_elems); KARG(kern, 13, is_fp16);
        SETERR();
        RUN64(kern, (size_t)rows * n_heads);

        /* 6. O projection + residual */
        kern = o->owner->kernels[o->layout == ARCANE_IKC_LAYOUT_Q4_K_PACKED ? K_Q4_MV : K_Q6_MV];
        {
            cl_uint nout = h_u, kin = h_u;
            KARG(kern, 0, wo); KARG(kern, 1, sattn); KARG(kern, 2, sg);
            KARG(kern, 3, nout); KARG(kern, 4, kin); KARG(kern, 5, rows_u);
        }
        SETERR();
        RUN1(kern, (size_t)rows * H);
        kern = o->owner->kernels[K_TF_RESID];
        KARG(kern, 0, x); KARG(kern, 1, sg); KARG(kern, 2, count_u);
        SETERR();
        RUN1(kern, count_u);

        /* 7. Pre-FFN RMSNorm */
        kern = o->owner->kernels[K_TF_RMSNORM];
        KARG(kern, 0, x); KARG(kern, 1, fn); KARG(kern, 2, sxn); KARG(kern, 3, h_u); KARG(kern, 4, rows_u);
        SETERR();
        RUN64(kern, rows_u);

        /* 8. SwiGLU + residual */
        kern = o->owner->kernels[o->layout == ARCANE_IKC_LAYOUT_Q4_K_PACKED ? K_Q4_MV : K_Q6_MV];
        {
            cl_uint nout = h_u, kin = h_u;
            KARG(kern, 0, wg); KARG(kern, 1, sxn); KARG(kern, 2, sg);
            KARG(kern, 3, nout); KARG(kern, 4, kin); KARG(kern, 5, rows_u);
            SETERR();
            RUN1(kern, (size_t)rows * H);
            KARG(kern, 0, wu); KARG(kern, 1, sxn); KARG(kern, 2, su);
            KARG(kern, 3, nout); KARG(kern, 4, kin); KARG(kern, 5, rows_u);
            SETERR();
            RUN1(kern, (size_t)rows * H);
        }
        kern = o->owner->kernels[K_TF_SWIGLU];
        KARG(kern, 0, sg); KARG(kern, 1, su); KARG(kern, 2, count_u);
        SETERR();
        RUN1(kern, count_u);

        kern = o->owner->kernels[o->layout == ARCANE_IKC_LAYOUT_Q4_K_PACKED ? K_Q4_MV : K_Q6_MV];
        {
            cl_uint nout = h_u, kin = h_u;
            KARG(kern, 0, wd); KARG(kern, 1, sg); KARG(kern, 2, sattn);
            KARG(kern, 3, nout); KARG(kern, 4, kin); KARG(kern, 5, rows_u);
        }
        SETERR();
        RUN1(kern, (size_t)rows * H);
        kern = o->owner->kernels[K_TF_RESID];
        KARG(kern, 0, x); KARG(kern, 1, sattn); KARG(kern, 2, count_u);
        SETERR();
        RUN1(kern, count_u);
    }
#undef KARG
#undef RUN1
#undef RUN64
#undef SETERR
    rc = cl.EnqueueMarkerWithWaitList(s->queue, 0, NULL, &ev);
    if (rc) return driver_error(rc, "Transformer stage completion");
    return record(s, e, ev);
}

/* Sequential non-FMA IKRW (mode 2) Transformer layer stack on the OpenCL stream. */
static ArcStatus stage_forward_real(Object *o, Object *b, Object *s, Object *e,
                                    uint32_t rows, uint32_t slot, uint64_t position) {
    const ArcStageDesc *d = &o->desc;
    const uint32_t H = d->hidden, hd = d->head_dim, kv_heads = d->kv_heads, ffn = o->ffn_dim;
    const uint32_t kv_dim = kv_heads * hd, n_heads = o->n_heads, q_dim = o->q_dim;
    const uint32_t top_k = o->top_k, eeff = o->expert_ffn_dim;
    const uint32_t is_fp16 = d->kv_dtype == ARC_DT_FP16 ? 1u : 0u;
    const cl_ulong k_total_elems = (cl_ulong)(o->pool->bytes / 4u);
    cl_mem sxn, sq, sk, sv, sattn, sg, su, moe_acc, sel_id, sel_w;
    cl_mem x = b->mem, pool_mem = o->pool->mem;
    cl_kernel kern;
    cl_event ev = NULL;
    cl_int rc = 0;
    cl_uint l, j;
    if (rows > o->scratch_rows) {
        uint32_t max_dim = H, tk_alloc = top_k ? top_k : 1u, si;
        uint64_t sg_dim;
        cl_mem grown[10] = {0};
        if (q_dim > max_dim) max_dim = q_dim;
        if (ffn > max_dim) max_dim = ffn;
        if (eeff > max_dim) max_dim = eeff;
        sg_dim = (uint64_t)max_dim;
        if (o->owner->use_wave32_lds && o->owner->max_wg_size >= 128u && o->n_experts > 0u) {
            uint64_t need_sg = (uint64_t)tk_alloc * (uint64_t)eeff;
            if (need_sg > sg_dim) sg_dim = need_sg;
        }
        for (si = 0; si < 10u; ++si) {
            size_t need = si == 5u ? (size_t)rows * (size_t)sg_dim * sizeof(float) :
                          (si < 7u ? (size_t)rows * (size_t)max_dim * sizeof(float) :
                           (si == 7u ? (size_t)rows * (size_t)H * sizeof(float) :
                            (size_t)rows * (size_t)tk_alloc * sizeof(float)));
            grown[si] = cl.CreateBuffer(o->owner->context, CL_MEM_READ_WRITE, need, NULL, &rc);
            if (rc || !grown[si]) {
                uint32_t k;
                for (k = 0; k < 10u; ++k) {
                    if (grown[k] && cl.ReleaseMemObject(grown[k]) != CL_SUCCESS)
                        g_quarantined = 1;
                }
                if (g_quarantined) FAIL(ARC_DRIVER, "IKRW scratch grow release failed");
                return driver_error(rc ? rc : CL_MEM_OBJECT_ALLOCATION_FAILURE, "grow IKRW scratch");
            }
        }
        for (si = 0; si < 10u; ++si) {
            if (cl.ReleaseMemObject(o->scratch[si]) != CL_SUCCESS) g_quarantined = 1;
            o->scratch[si] = grown[si];
        }
        o->scratch_rows = rows;
        if (g_quarantined) FAIL(ARC_DRIVER, "IKRW old scratch release failed");
    }
    sxn = o->scratch[0]; sq = o->scratch[1]; sk = o->scratch[2]; sv = o->scratch[3];
    sattn = o->scratch[4]; sg = o->scratch[5]; su = o->scratch[6];
    moe_acc = o->scratch[7]; sel_id = o->scratch[8]; sel_w = o->scratch[9];
#define KARG(k, i, val) do { if (!rc) rc = cl.SetKernelArg((k), (cl_uint)(i), sizeof(val), &(val)); } while (0)
#define RUN1(k, nwork) do { \
        size_t _g[1]; _g[0] = (size_t)(nwork); \
        if (!rc) rc = cl.EnqueueNDRangeKernel(s->queue, (k), 1, NULL, _g, NULL, 0, NULL, NULL); \
        if (rc) return driver_error(rc, "IKRW EnqueueNDRangeKernel"); \
    } while (0)
#define RUN64(k, n1) do { \
        size_t _g[2] = {64u, (size_t)(n1)}, _l[2] = {64u, 1u}; \
        if (!rc) rc = cl.EnqueueNDRangeKernel(s->queue, (k), 2, NULL, _g, _l, 0, NULL, NULL); \
        if (rc) return driver_error(rc, "IKRW WG64 EnqueueNDRangeKernel"); \
    } while (0)
#define SETERR() do { if (rc) return driver_error(rc, "IKRW SetKernelArg"); } while (0)
#define MV_RUN(TDESC, INM, OUTM, NOUT, KIN) do { \
        const IkcRealTensorDesc *td_ = (TDESC); \
        uint32_t gt_ = td_->ggml_type; \
        cl_mem wm_ = (cl_mem)td_->data, inm_ = (INM), outm_ = (OUTM); \
        cl_uint nout_ = (NOUT), kin_ = (KIN); \
        kern = o->owner->kernels[gt_ == IKC_GGML_TYPE_Q8_0 ? K_REAL_Q8_MV : \
                                gt_ == IKC_GGML_TYPE_Q5_0 ? K_REAL_Q5_0_MV : \
                                gt_ == IKC_GGML_TYPE_Q5_1 ? K_REAL_Q5_1_MV : \
                                gt_ == IKC_GGML_TYPE_F16 ? K_REAL_F16_MV : \
                                gt_ == IKC_GGML_TYPE_F32 ? K_REAL_F32_MV : \
                                gt_ == IKC_GGML_TYPE_Q4_K ? K_REAL_Q4_K_MV : K_REAL_Q6_K_MV]; \
        if (o->owner->use_wave32_lds && rows_u > 1u && \
            ((gt_ == IKC_GGML_TYPE_Q4_K && o->owner->max_wg_size >= 128u) || \
             (gt_ == IKC_GGML_TYPE_Q6_K && o->owner->max_wg_size >= 256u))) { \
            size_t _gm[2], _lm[2]; \
            kern = o->owner->kernels[gt_ == IKC_GGML_TYPE_Q4_K ? K_REAL_GEMM_Q4_K_M8 : K_REAL_GEMM_Q6_K_M8]; \
            KARG(kern, 0, wm_); KARG(kern, 1, inm_); KARG(kern, 2, outm_); \
            KARG(kern, 3, nout_); KARG(kern, 4, kin_); KARG(kern, 5, rows_u); \
            SETERR(); \
            _lm[0] = (gt_ == IKC_GGML_TYPE_Q4_K) ? 128u : 256u; \
            _lm[1] = 1u; \
            _gm[0] = (size_t)((nout_ + 15u) >> 4u) * _lm[0]; \
            _gm[1] = (size_t)((rows_u + 7u) >> 3u); \
            if (!rc) rc = cl.EnqueueNDRangeKernel(s->queue, kern, 2, NULL, _gm, _lm, 0, NULL, NULL); \
            if (rc) return driver_error(rc, "IKRW batched GEMM EnqueueNDRangeKernel"); \
        } else { \
            KARG(kern, 0, wm_); KARG(kern, 1, inm_); KARG(kern, 2, outm_); \
            KARG(kern, 3, nout_); KARG(kern, 4, kin_); KARG(kern, 5, rows_u); \
            SETERR(); \
            { \
                size_t _g2[2], _l2[2]; \
                if ((gt_ == IKC_GGML_TYPE_Q8_0 || gt_ == IKC_GGML_TYPE_Q4_K || gt_ == IKC_GGML_TYPE_Q6_K) && \
                    o->owner->use_wave32_lds) { \
                    _g2[0] = (size_t)((nout_ + 1u) >> 1u) * 64u; \
                    _g2[1] = (size_t)rows_u; \
                    _l2[0] = 64u; _l2[1] = 1u; \
                } else { \
                    _g2[0] = 16u; _g2[1] = (size_t)rows_u * (size_t)((nout_ + 3u) >> 2u) * 4u; \
                    _l2[0] = 16u; _l2[1] = 4u; \
                } \
                if (!rc) rc = cl.EnqueueNDRangeKernel(s->queue, kern, 2, NULL, _g2, _l2, 0, NULL, NULL); \
                if (rc) return driver_error(rc, "IKRW matvec EnqueueNDRangeKernel"); \
            } \
        } \
    } while (0)
#define BIAS_RUN(BDESC, BUF, STRIDE) do { \
        const IkcRealTensorDesc *bd_ = (BDESC); \
        if (bd_->data) { \
            cl_mem bm_ = (cl_mem)bd_->data, buf_ = (BUF); \
            cl_uint stride_ = (STRIDE); \
            kern = o->owner->kernels[K_REAL_ADD_BIAS]; \
            KARG(kern, 0, buf_); KARG(kern, 1, bm_); KARG(kern, 2, stride_); KARG(kern, 3, rows_u); \
            SETERR(); \
            RUN1(kern, (size_t)stride_ * rows_u); \
        } \
    } while (0)
#define REAL_MOE_MV(TDESC, INM, OUTM, NOUT, KIN, SJ) do { \
        const IkcRealTensorDesc *td_ = (TDESC); \
        uint32_t gt_ = td_->ggml_type; \
        size_t rb_ = 0; \
        cl_mem wm_ = (cl_mem)td_->data, inm_ = (INM), outm_ = (OUTM), sid_ = sel_id; \
        cl_uint top_k_ = (cl_uint)top_k, sj_ = (SJ), nout_ = (NOUT), kin_ = (KIN); \
        cl_uint rows_mv_ = rows_u, din_ = 0u; \
        cl_ulong eb_; \
        (void)ikc_real_row_bytes(gt_, (uint32_t)kin_, &rb_); \
        eb_ = (cl_ulong)nout_ * (cl_ulong)rb_; \
        kern = o->owner->kernels[gt_ == IKC_GGML_TYPE_Q4_K ? K_REAL_MOE_MV_Q4_K : \
                                gt_ == IKC_GGML_TYPE_Q6_K ? K_REAL_MOE_MV_Q6_K : \
                                gt_ == IKC_GGML_TYPE_Q8_0 ? K_REAL_MOE_MV_Q8_0 : \
                                gt_ == IKC_GGML_TYPE_Q5_0 ? K_REAL_MOE_MV_Q5_0 : \
                                gt_ == IKC_GGML_TYPE_Q5_1 ? K_REAL_MOE_MV_Q5_1 : \
                                gt_ == IKC_GGML_TYPE_F16 ? K_REAL_MOE_MV_F16 : K_REAL_MOE_MV_F32]; \
        KARG(kern, 0, wm_); KARG(kern, 1, inm_); KARG(kern, 2, outm_); KARG(kern, 3, sid_); \
        KARG(kern, 4, top_k_); KARG(kern, 5, sj_); KARG(kern, 6, nout_); KARG(kern, 7, kin_); \
        KARG(kern, 8, rows_mv_); KARG(kern, 9, eb_); KARG(kern, 10, din_); \
        SETERR(); \
        { \
            size_t _g3[2], _l3[2]; \
            if (gt_ == IKC_GGML_TYPE_Q4_K && o->owner->use_wave32_lds) { \
                _g3[0] = (size_t)((nout_ + 3u) >> 2u) * 64u; \
                _g3[1] = (size_t)rows_u; \
                _l3[0] = 64u; _l3[1] = 1u; \
            } else if (gt_ == IKC_GGML_TYPE_Q6_K && o->owner->use_wave32_lds) { \
                _g3[0] = (size_t)((nout_ + 1u) >> 1u) * 64u; \
                _g3[1] = (size_t)rows_u; \
                _l3[0] = 64u; _l3[1] = 1u; \
            } else { \
                _g3[0] = 16u; _g3[1] = (size_t)rows * (size_t)((nout_ + 3u) >> 2u) * 4u; \
                _l3[0] = 16u; _l3[1] = 4u; \
            } \
            if (!rc) rc = cl.EnqueueNDRangeKernel(s->queue, kern, 2, NULL, _g3, _l3, 0, NULL, NULL); \
            if (rc) return driver_error(rc, "IKRW MoE matvec EnqueueNDRangeKernel"); \
        } \
    } while (0)

    for (l = 0; l < d->layer_end - d->layer_begin; ++l) {
        const IkcRealLayerDesc *L = &o->real_layers[l];
        const cl_uint h_u = H, hd_u = hd, kv_heads_u = kv_heads, rows_u = rows, kv_dim_u = kv_dim;
        const cl_uint q_dim_u = q_dim, ffn_u = ffn, eeff_u = eeff, kvt_u = d->kv_tokens, neox_u = o->rope_neox;
        const cl_uint top_k_u = top_k, e_u = o->n_experts;
        const cl_uint renorm_u = (o->real_flags & IKC_REAL_FLAG_MOE_RENORM_TOPK) ? 1u : 0u;
        const cl_ulong pos_ul = (cl_ulong)position, layer_off_ul = (cl_ulong)l * d->slots * d->kv_tokens * kv_dim;
        const float eps_f = o->rms_eps, theta_f = o->rope_theta;
        const cl_mem an = (cl_mem)L->attn_norm.data, fn = (cl_mem)L->ffn_norm.data;

        /* 1. Pre-attn RMSNorm */
        kern = o->owner->kernels[K_REAL_RMSNORM];
        KARG(kern, 0, x); KARG(kern, 1, an); KARG(kern, 2, sxn);
        KARG(kern, 3, h_u); KARG(kern, 4, rows_u); KARG(kern, 5, eps_f);
        SETERR();
        RUN64(kern, rows_u);

        /* 2. Q/K/V projections + optional bias (wq [q_dim, hidden], bq [q_dim]) */
        MV_RUN(&L->wq, sxn, sq, q_dim_u, h_u);
        MV_RUN(&L->wk, sxn, sk, kv_dim_u, h_u);
        MV_RUN(&L->wv, sxn, sv, kv_dim_u, h_u);
        BIAS_RUN(&L->bq, sq, q_dim_u);
        BIAS_RUN(&L->bk, sk, kv_dim_u);
        BIAS_RUN(&L->bv, sv, kv_dim_u);

        /* 2b. Optional Qwen3 per-head QK RMSNorm (before RoPE) */
        if (L->attn_q_norm.data) {
            cl_mem qn = (cl_mem)L->attn_q_norm.data;
            cl_uint n_heads_u = n_heads;
            kern = o->owner->kernels[K_REAL_QK_NORM];
            KARG(kern, 0, sq); KARG(kern, 1, qn); KARG(kern, 2, q_dim_u); KARG(kern, 3, hd_u);
            KARG(kern, 4, n_heads_u); KARG(kern, 5, rows_u); KARG(kern, 6, eps_f);
            SETERR();
            RUN64(kern, (size_t)rows * n_heads);
        }
        if (L->attn_k_norm.data) {
            cl_mem kn = (cl_mem)L->attn_k_norm.data;
            kern = o->owner->kernels[K_REAL_QK_NORM];
            KARG(kern, 0, sk); KARG(kern, 1, kn); KARG(kern, 2, kv_dim_u); KARG(kern, 3, hd_u);
            KARG(kern, 4, kv_heads_u); KARG(kern, 5, rows_u); KARG(kern, 6, eps_f);
            SETERR();
            RUN64(kern, (size_t)rows * kv_heads);
        }

        /* 3. RoPE on Q and K */
        kern = o->owner->kernels[K_REAL_ROPE];
        KARG(kern, 0, sq); KARG(kern, 1, q_dim_u); KARG(kern, 2, n_heads); KARG(kern, 3, hd_u);
        KARG(kern, 4, rows_u); KARG(kern, 5, pos_ul); KARG(kern, 6, theta_f); KARG(kern, 7, neox_u);
        SETERR();
        RUN1(kern, (size_t)rows * n_heads * (hd / 2u));
        KARG(kern, 0, sk); KARG(kern, 1, kv_dim_u); KARG(kern, 2, kv_heads_u); KARG(kern, 3, hd_u);
        KARG(kern, 4, rows_u); KARG(kern, 5, pos_ul); KARG(kern, 6, theta_f); KARG(kern, 7, neox_u);
        SETERR();
        RUN1(kern, (size_t)rows * kv_heads * (hd / 2u));

        /* 4. KV cache store */
        kern = o->owner->kernels[K_TF_KV_STORE];
        KARG(kern, 0, sk); KARG(kern, 1, sv); KARG(kern, 2, pool_mem); KARG(kern, 3, kv_dim_u);
        KARG(kern, 4, rows_u); KARG(kern, 5, kvt_u); KARG(kern, 6, pos_ul);
        KARG(kern, 7, slot); KARG(kern, 8, layer_off_ul); KARG(kern, 9, k_total_elems); KARG(kern, 10, is_fp16);
        SETERR();
        RUN1(kern, (size_t)rows * kv_dim);

        /* 5. Causal GQA online softmax (ikc_tf_gqa derives n_heads = q_dim / head_dim) */
        kern = o->owner->kernels[K_TF_GQA];
        KARG(kern, 0, sq); KARG(kern, 1, pool_mem); KARG(kern, 2, sattn); KARG(kern, 3, q_dim_u);
        KARG(kern, 4, hd_u); KARG(kern, 5, kv_heads_u); KARG(kern, 6, rows_u); KARG(kern, 7, pos_ul);
        KARG(kern, 8, slot); KARG(kern, 9, kvt_u); KARG(kern, 10, kv_dim_u); KARG(kern, 11, layer_off_ul);
        KARG(kern, 12, k_total_elems); KARG(kern, 13, is_fp16);
        SETERR();
        RUN64(kern, (size_t)rows * n_heads);

        /* 6. O projection [hidden, q_dim] + residual */
        MV_RUN(&L->wo, sattn, sg, h_u, q_dim_u);
        kern = o->owner->kernels[K_TF_RESID];
        {
            cl_uint count_u = rows * H;
            KARG(kern, 0, x); KARG(kern, 1, sg); KARG(kern, 2, count_u);
        }
        SETERR();
        RUN1(kern, (size_t)rows * H);

        /* 7. Pre-FFN RMSNorm */
        kern = o->owner->kernels[K_REAL_RMSNORM];
        KARG(kern, 0, x); KARG(kern, 1, fn); KARG(kern, 2, sxn);
        KARG(kern, 3, h_u); KARG(kern, 4, rows_u); KARG(kern, 5, eps_f);
        SETERR();
        RUN64(kern, rows_u);

        if (o->n_experts == 0u) {
            /* 8. Dense SwiGLU + residual (real ffn_dim) */
            MV_RUN(&L->w_gate, sxn, sg, ffn_u, h_u);
            MV_RUN(&L->w_up, sxn, su, ffn_u, h_u);
            kern = o->owner->kernels[K_TF_SWIGLU];
            {
                cl_uint count_u = rows * ffn;
                KARG(kern, 0, sg); KARG(kern, 1, su); KARG(kern, 2, count_u);
            }
            SETERR();
            RUN1(kern, (size_t)rows * ffn);
            MV_RUN(&L->w_down, sg, sattn, h_u, ffn_u);
            kern = o->owner->kernels[K_TF_RESID];
            {
                cl_uint count_u = rows * H;
                KARG(kern, 0, x); KARG(kern, 1, sattn); KARG(kern, 2, count_u);
            }
            SETERR();
            RUN1(kern, (size_t)rows * H);
        } else {
            /* 8a. Router logits + stable softmax + top-k (E <= 256, top_k <= 16) */
            const float zf = 0.0f;
            const cl_mem router_w = (cl_mem)L->ffn_router.data;
            if (o->owner->use_wave32_lds && o->owner->max_wg_size >= 128u &&
                e_u <= 256u && top_k_u <= 16u && e_u <= h_u) {
                /* Reuse dead sq buffer ([rows, max_dim], max_dim >= H >= E) for logits. */
                size_t g_rl[2] = {(size_t)((e_u + 3u) >> 2u) * 128u, (size_t)rows_u};
                size_t l_rl[2] = {128u, 1u};
                kern = o->owner->kernels[K_REAL_MOE_ROUTER_LOGITS_F32];
                KARG(kern, 0, sxn); KARG(kern, 1, router_w); KARG(kern, 2, sq);
                KARG(kern, 3, e_u); KARG(kern, 4, h_u);
                SETERR();
                if (!rc) rc = cl.EnqueueNDRangeKernel(s->queue, kern, 2, NULL, g_rl, l_rl, 0, NULL, NULL);
                if (rc) return driver_error(rc, "IKRW MoE router_logits EnqueueNDRangeKernel");
                kern = o->owner->kernels[K_REAL_MOE_TOPK_FROM_LOGITS];
                KARG(kern, 0, sq); KARG(kern, 1, sel_id); KARG(kern, 2, sel_w);
                KARG(kern, 3, e_u); KARG(kern, 4, top_k_u); KARG(kern, 5, renorm_u);
                SETERR();
                RUN64(kern, rows_u);
            } else {
                kern = o->owner->kernels[K_REAL_MOE_ROUTER_TOPK];
                KARG(kern, 0, sxn); KARG(kern, 1, router_w); KARG(kern, 2, sel_id); KARG(kern, 3, sel_w);
                KARG(kern, 4, e_u); KARG(kern, 5, top_k_u); KARG(kern, 6, h_u);
                KARG(kern, 7, rows_u); KARG(kern, 8, renorm_u);
                SETERR();
                RUN64(kern, rows_u);
            }

            /* 8b. Ordered expert SwiGLU + weighted accumulation (zero host sync) */
            if (o->owner->use_wave32_lds && o->owner->max_wg_size >= 128u &&
                rows > 1u && e_u <= 256u && top_k_u <= 16u &&
                L->ffn_gate_exps.ggml_type == IKC_GGML_TYPE_Q4_K &&
                L->ffn_up_exps.ggml_type == IKC_GGML_TYPE_Q4_K &&
                (L->ffn_down_exps.ggml_type == IKC_GGML_TYPE_Q4_K ||
                 (L->ffn_down_exps.ggml_type == IKC_GGML_TYPE_Q6_K && o->owner->max_wg_size >= 256u))) {
                uint64_t p64 = (uint64_t)rows * (uint64_t)top_k_u;
                if (p64 == 0u || p64 > UINT32_MAX || p64 > (uint64_t)UINT32_MAX / (uint64_t)H)
                    FAIL(ARC_OOM, "IKRW MoE batched prefill index overflow");
                if ((uint32_t)p64 > o->moe_batch_cap_p) {
                    uint64_t meta_b = p64 * (uint64_t)sizeof(uint32_t);
                    uint64_t dn_b = p64 * (uint64_t)H * (uint64_t)sizeof(float);
                    uint64_t total_b;
                    cl_mem n_grp = NULL, n_ce = NULL, n_coff = NULL, n_ccnt = NULL, n_nc = NULL, n_dn = NULL;
                    if (meta_b > (uint64_t)SIZE_MAX || dn_b > (uint64_t)SIZE_MAX ||
                        meta_b > (UINT64_MAX - dn_b - 4u) / 4u)
                        FAIL(ARC_OOM, "IKRW MoE batched scratch overflow");
                    total_b = 4u * meta_b + 4u + dn_b;
                    if (total_b > available(o->owner->gpu))
                        FAIL(ARC_OOM, "insufficient VRAM for IKRW MoE batched prefill scratch");
                    n_grp  = cl.CreateBuffer(o->owner->context, CL_MEM_READ_WRITE, (size_t)meta_b, NULL, &rc);
                    if (!rc && n_grp)  n_ce   = cl.CreateBuffer(o->owner->context, CL_MEM_READ_WRITE, (size_t)meta_b, NULL, &rc);
                    if (!rc && n_ce)   n_coff = cl.CreateBuffer(o->owner->context, CL_MEM_READ_WRITE, (size_t)meta_b, NULL, &rc);
                    if (!rc && n_coff) n_ccnt = cl.CreateBuffer(o->owner->context, CL_MEM_READ_WRITE, (size_t)meta_b, NULL, &rc);
                    if (!rc && n_ccnt) n_nc   = cl.CreateBuffer(o->owner->context, CL_MEM_READ_WRITE, sizeof(uint32_t), NULL, &rc);
                    if (!rc && n_nc)   n_dn   = cl.CreateBuffer(o->owner->context, CL_MEM_READ_WRITE, (size_t)dn_b, NULL, &rc);
                    if (rc || !n_grp || !n_ce || !n_coff || !n_ccnt || !n_nc || !n_dn) {
                        if (n_dn && cl.ReleaseMemObject(n_dn) != CL_SUCCESS) g_quarantined = 1;
                        if (n_nc && cl.ReleaseMemObject(n_nc) != CL_SUCCESS) g_quarantined = 1;
                        if (n_ccnt && cl.ReleaseMemObject(n_ccnt) != CL_SUCCESS) g_quarantined = 1;
                        if (n_coff && cl.ReleaseMemObject(n_coff) != CL_SUCCESS) g_quarantined = 1;
                        if (n_ce && cl.ReleaseMemObject(n_ce) != CL_SUCCESS) g_quarantined = 1;
                        if (n_grp && cl.ReleaseMemObject(n_grp) != CL_SUCCESS) g_quarantined = 1;
                        if (g_quarantined) FAIL(ARC_DRIVER, "IKRW MoE batched scratch rollback release failed");
                        return driver_error(rc ? rc : CL_MEM_OBJECT_ALLOCATION_FAILURE, "alloc IKRW MoE batched scratch");
                    }
                    if (o->moe_dn_tmp && cl.ReleaseMemObject(o->moe_dn_tmp) != CL_SUCCESS) g_quarantined = 1;
                    if (o->moe_n_chunks && cl.ReleaseMemObject(o->moe_n_chunks) != CL_SUCCESS) g_quarantined = 1;
                    if (o->moe_chunk_cnt && cl.ReleaseMemObject(o->moe_chunk_cnt) != CL_SUCCESS) g_quarantined = 1;
                    if (o->moe_chunk_off && cl.ReleaseMemObject(o->moe_chunk_off) != CL_SUCCESS) g_quarantined = 1;
                    if (o->moe_chunk_e && cl.ReleaseMemObject(o->moe_chunk_e) != CL_SUCCESS) g_quarantined = 1;
                    if (o->moe_grp_rj && cl.ReleaseMemObject(o->moe_grp_rj) != CL_SUCCESS) g_quarantined = 1;
                    o->moe_grp_rj = n_grp; o->moe_chunk_e = n_ce; o->moe_chunk_off = n_coff;
                    o->moe_chunk_cnt = n_ccnt; o->moe_n_chunks = n_nc; o->moe_dn_tmp = n_dn;
                    o->moe_batch_cap_p = (uint32_t)p64;
                    if (total_b > o->moe_batch_bytes) {
                        uint64_t delta = total_b - o->moe_batch_bytes;
                        o->bytes += delta;
                        o->moe_batch_bytes = total_b;
                    }
                    if (g_quarantined) FAIL(ARC_DRIVER, "IKRW old MoE batched scratch release failed");
                }
                {
                    cl_uint p_u = (cl_uint)p64;
                    cl_uint max_chunks = p_u < (e_u + p_u / 8u) ? p_u : (e_u + p_u / 8u);
                    size_t rb_gu = 0, rb_dn = 0;
                    cl_ulong eb_gu, eb_dn;
                    cl_mem gm = (cl_mem)L->ffn_gate_exps.data;
                    cl_mem um = (cl_mem)L->ffn_up_exps.data;
                    cl_mem dm = (cl_mem)L->ffn_down_exps.data;
                    int dn_q6 = (L->ffn_down_exps.ggml_type == IKC_GGML_TYPE_Q6_K);
                    size_t g_grp[1] = {128u}, l_grp[1] = {128u};
                    size_t g_gu[2] = {(size_t)((eeff_u + 15u) >> 4u) * 128u, (size_t)max_chunks};
                    size_t l_gu[2] = {128u, 1u};
                    size_t l_dn[2] = {dn_q6 ? 256u : 128u, 1u};
                    size_t g_dn[2] = {(size_t)((h_u + 15u) >> 4u) * l_dn[0], (size_t)max_chunks};
                    size_t g_red[2] = {(size_t)h_u, (size_t)rows_u};
                    (void)ikc_real_row_bytes(IKC_GGML_TYPE_Q4_K, h_u, &rb_gu);
                    (void)ikc_real_row_bytes(L->ffn_down_exps.ggml_type, eeff_u, &rb_dn);
                    eb_gu = (cl_ulong)eeff_u * (cl_ulong)rb_gu;
                    eb_dn = (cl_ulong)h_u * (cl_ulong)rb_dn;

                    kern = o->owner->kernels[K_REAL_MOE_GROUP_EXPERTS];
                    KARG(kern, 0, sel_id); KARG(kern, 1, p_u); KARG(kern, 2, e_u);
                    KARG(kern, 3, o->moe_grp_rj); KARG(kern, 4, o->moe_chunk_e);
                    KARG(kern, 5, o->moe_chunk_off); KARG(kern, 6, o->moe_chunk_cnt);
                    KARG(kern, 7, o->moe_n_chunks);
                    SETERR();
                    if (!rc) rc = cl.EnqueueNDRangeKernel(s->queue, kern, 1, NULL, g_grp, l_grp, 0, NULL, NULL);
                    if (rc) return driver_error(rc, "IKRW MoE group_experts EnqueueNDRangeKernel");

                    kern = o->owner->kernels[K_REAL_MOE_GU_SWIGLU_Q4_K_BATCHED];
                    KARG(kern, 0, gm); KARG(kern, 1, um); KARG(kern, 2, sxn); KARG(kern, 3, sg);
                    KARG(kern, 4, o->moe_grp_rj); KARG(kern, 5, o->moe_chunk_e);
                    KARG(kern, 6, o->moe_chunk_off); KARG(kern, 7, o->moe_chunk_cnt);
                    KARG(kern, 8, o->moe_n_chunks); KARG(kern, 9, top_k_u);
                    KARG(kern, 10, eeff_u); KARG(kern, 11, h_u); KARG(kern, 12, eb_gu);
                    SETERR();
                    if (!rc) rc = cl.EnqueueNDRangeKernel(s->queue, kern, 2, NULL, g_gu, l_gu, 0, NULL, NULL);
                    if (rc) return driver_error(rc, "IKRW MoE batched gu_swiglu EnqueueNDRangeKernel");

                    kern = o->owner->kernels[dn_q6 ? K_REAL_MOE_DOWN_Q6_K_BATCHED : K_REAL_MOE_DOWN_Q4_K_BATCHED];
                    KARG(kern, 0, dm); KARG(kern, 1, sg); KARG(kern, 2, o->moe_dn_tmp);
                    KARG(kern, 3, o->moe_grp_rj); KARG(kern, 4, o->moe_chunk_e);
                    KARG(kern, 5, o->moe_chunk_off); KARG(kern, 6, o->moe_chunk_cnt);
                    KARG(kern, 7, o->moe_n_chunks); KARG(kern, 8, h_u); KARG(kern, 9, eeff_u);
                    KARG(kern, 10, eb_dn);
                    SETERR();
                    if (!rc) rc = cl.EnqueueNDRangeKernel(s->queue, kern, 2, NULL, g_dn, l_dn, 0, NULL, NULL);
                    if (rc) return driver_error(rc, "IKRW MoE batched down EnqueueNDRangeKernel");

                    kern = o->owner->kernels[K_REAL_MOE_DOWN_ORDERED_REDUCE];
                    KARG(kern, 0, o->moe_dn_tmp); KARG(kern, 1, sel_w); KARG(kern, 2, moe_acc);
                    KARG(kern, 3, top_k_u); KARG(kern, 4, h_u); KARG(kern, 5, rows_u);
                    SETERR();
                    if (!rc) rc = cl.EnqueueNDRangeKernel(s->queue, kern, 2, NULL, g_red, NULL, 0, NULL, NULL);
                    if (rc) return driver_error(rc, "IKRW MoE ordered reduce EnqueueNDRangeKernel");
                }
            } else if (o->owner->use_wave32_lds && o->owner->max_wg_size >= 128u &&
                L->ffn_gate_exps.ggml_type == IKC_GGML_TYPE_Q4_K &&
                L->ffn_up_exps.ggml_type == IKC_GGML_TYPE_Q4_K &&
                (L->ffn_down_exps.ggml_type == IKC_GGML_TYPE_Q4_K ||
                 (L->ffn_down_exps.ggml_type == IKC_GGML_TYPE_Q6_K && o->owner->max_wg_size >= 256u))) {
                size_t rb_gu = 0, rb_dn = 0;
                cl_ulong eb_gu, eb_dn;
                cl_mem gm = (cl_mem)L->ffn_gate_exps.data;
                cl_mem um = (cl_mem)L->ffn_up_exps.data;
                cl_mem dm = (cl_mem)L->ffn_down_exps.data;
                int dn_q6 = (L->ffn_down_exps.ggml_type == IKC_GGML_TYPE_Q6_K);
                size_t g_gu[2] = {(size_t)((eeff_u + 7u) >> 3u) * 128u, (size_t)rows_u * (size_t)top_k_u};
                size_t l_gu[2] = {128u, 1u};
                size_t g_dn[2] = {(size_t)((h_u + (dn_q6 ? 3u : 7u)) >> (dn_q6 ? 2u : 3u)) * 128u, (size_t)rows_u};
                (void)ikc_real_row_bytes(IKC_GGML_TYPE_Q4_K, h_u, &rb_gu);
                (void)ikc_real_row_bytes(L->ffn_down_exps.ggml_type, eeff_u, &rb_dn);
                eb_gu = (cl_ulong)eeff_u * (cl_ulong)rb_gu;
                eb_dn = (cl_ulong)h_u * (cl_ulong)rb_dn;
                kern = o->owner->kernels[K_REAL_MOE_GU_SWIGLU_Q4_K];
                KARG(kern, 0, gm); KARG(kern, 1, um); KARG(kern, 2, sxn); KARG(kern, 3, sg);
                KARG(kern, 4, sel_id); KARG(kern, 5, top_k_u); KARG(kern, 6, eeff_u);
                KARG(kern, 7, h_u); KARG(kern, 8, eb_gu);
                SETERR();
                if (!rc) rc = cl.EnqueueNDRangeKernel(s->queue, kern, 2, NULL, g_gu, l_gu, 0, NULL, NULL);
                if (rc) return driver_error(rc, "IKRW MoE fused gu_swiglu EnqueueNDRangeKernel");
                kern = o->owner->kernels[dn_q6 ? K_REAL_MOE_DOWN_ALL_Q6_K : K_REAL_MOE_DOWN_ALL_Q4_K];
                KARG(kern, 0, dm); KARG(kern, 1, sg); KARG(kern, 2, moe_acc);
                KARG(kern, 3, sel_id); KARG(kern, 4, sel_w); KARG(kern, 5, top_k_u);
                KARG(kern, 6, h_u); KARG(kern, 7, eeff_u); KARG(kern, 8, eb_dn);
                SETERR();
                if (!rc) rc = cl.EnqueueNDRangeKernel(s->queue, kern, 2, NULL, g_dn, l_gu, 0, NULL, NULL);
                if (rc) return driver_error(rc, "IKRW MoE fused down_all EnqueueNDRangeKernel");
            } else {
                if (!rc) rc = cl.EnqueueFillBuffer(s->queue, moe_acc, &zf, sizeof(zf), 0,
                                                  (size_t)rows * (size_t)H * sizeof(float),
                                                  0, NULL, NULL);
                if (rc) return driver_error(rc, "IKRW MoE moe_acc fill");
                for (j = 0u; j < top_k_u; ++j) {
                    REAL_MOE_MV(&L->ffn_gate_exps, sxn, sg, eeff_u, h_u, j);
                    REAL_MOE_MV(&L->ffn_up_exps, sxn, su, eeff_u, h_u, j);
                    kern = o->owner->kernels[K_TF_SWIGLU];
                    {
                        cl_uint count_u = rows * eeff;
                        KARG(kern, 0, sg); KARG(kern, 1, su); KARG(kern, 2, count_u);
                    }
                    SETERR();
                    RUN1(kern, (size_t)rows * eeff);
                    REAL_MOE_MV(&L->ffn_down_exps, sg, sattn, h_u, eeff_u, j);
                    kern = o->owner->kernels[K_MOE_WEIGHTED_ADD];
                    {
                        cl_uint h_ = h_u, tk_ = top_k_u, j_ = j, count_u = rows * H;
                        KARG(kern, 0, moe_acc); KARG(kern, 1, sel_w); KARG(kern, 2, sattn);
                        KARG(kern, 3, h_); KARG(kern, 4, tk_); KARG(kern, 5, j_); KARG(kern, 6, count_u);
                    }
                    SETERR();
                    RUN1(kern, (size_t)rows * H);
                }
            }
            kern = o->owner->kernels[K_TF_RESID];
            {
                cl_uint count_u = rows * H;
                KARG(kern, 0, x); KARG(kern, 1, moe_acc); KARG(kern, 2, count_u);
            }
            SETERR();
            RUN1(kern, (size_t)rows * H);
        }
    }
#undef KARG
#undef RUN1
#undef RUN64
#undef SETERR
#undef MV_RUN
#undef BIAS_RUN
#undef REAL_MOE_MV
    rc = cl.EnqueueMarkerWithWaitList(s->queue, 0, NULL, &ev);
    if (rc) return driver_error(rc, "IKRW stage completion");
    return record(s, e, ev);
}

/* IKME (mode 3) MoE Transformer layer stack on the OpenCL stream. */
static ArcStatus stage_forward_moe(Object *o, Object *b, Object *s, Object *e,
                                   uint32_t rows, uint32_t slot, uint64_t position) {
    const ArcStageDesc *d = &o->desc;
    const IkcMoeManifest *m = &o->moe;
    const uint32_t H = d->hidden, hd = d->head_dim, kv_heads = d->kv_heads;
    const uint32_t n_heads = H / hd, kv_dim = kv_heads * hd, ffn = m->expert_ffn;
    const uint32_t E = m->n_experts, top_k = m->top_k;
    const uint32_t is_fp16 = d->kv_dtype == ARC_DT_FP16 ? 1u : 0u;
    const cl_ulong k_total_elems = (cl_ulong)(o->pool->bytes / 4u);
    cl_mem sxn = o->scratch[0], sq = o->scratch[1], sk = o->scratch[2], sv = o->scratch[3];
    cl_mem sattn = o->scratch[4], sg = o->scratch[5], su = o->scratch[6];
    cl_mem sel_id = o->scratch[7], sel_w = o->scratch[8];
    cl_mem x = b->mem, pool_mem = o->pool->mem;
    cl_kernel kern;
    cl_event ev = NULL;
    cl_int rc = 0;
    cl_uint l, j;
#define KARG(k, i, val) do { if (!rc) rc = cl.SetKernelArg((k), (cl_uint)(i), sizeof(val), &(val)); } while (0)
#define RUN1(k, nwork) do { \
        size_t _g[1]; _g[0] = (size_t)(nwork); \
        if (!rc) rc = cl.EnqueueNDRangeKernel(s->queue, (k), 1, NULL, _g, NULL, 0, NULL, NULL); \
        if (rc) return driver_error(rc, "MoE EnqueueNDRangeKernel"); \
    } while (0)
#define RUN64(k, n1) do { \
        size_t _g[2] = {64u, (size_t)(n1)}, _l[2] = {64u, 1u}; \
        if (!rc) rc = cl.EnqueueNDRangeKernel(s->queue, (k), 2, NULL, _g, _l, 0, NULL, NULL); \
        if (rc) return driver_error(rc, "MoE WG64 EnqueueNDRangeKernel"); \
    } while (0)
#define SETERR() do { if (rc) return driver_error(rc, "MoE SetKernelArg"); } while (0)
#define MOE_MV(PACKED, INM, OUTM, NOUT, KIN, SJ, DENSE) do { \
        cl_mem wm_ = (PACKED), inm_ = (INM), outm_ = (OUTM), sid_ = sel_id; \
        cl_uint top_k_ = top_k, sj_ = (SJ), nout_ = (NOUT), kin_ = (KIN), rows_u_ = rows_u, dm_ = (DENSE); \
        cl_ulong eb_ = (cl_ulong)nout_ * (cl_ulong)((kin_ / 256u) * \
            (o->layout == IKC_MOE_LAYOUT_Q4_K ? 144u : 210u)); \
        kern = o->owner->kernels[o->layout == IKC_MOE_LAYOUT_Q4_K ? K_MOE_MV_Q4_K : K_MOE_MV_Q6_K]; \
        KARG(kern, 0, wm_); KARG(kern, 1, inm_); KARG(kern, 2, outm_); \
        KARG(kern, 3, sid_); KARG(kern, 4, top_k_); KARG(kern, 5, sj_); \
        KARG(kern, 6, nout_); KARG(kern, 7, kin_); KARG(kern, 8, rows_u_); \
        KARG(kern, 9, eb_); KARG(kern, 10, dm_); \
        SETERR(); \
        { \
            size_t _g[2] = {16u, (size_t)rows * (size_t)((nout_ + 3u) >> 2u) * 4u}; \
            size_t _l[2] = {16u, 4u}; \
            if (!rc) rc = cl.EnqueueNDRangeKernel(s->queue, kern, 2, NULL, _g, _l, 0, NULL, NULL); \
            if (rc) return driver_error(rc, "MoE matvec EnqueueNDRangeKernel"); \
        } \
    } while (0)

    for (l = 0; l < d->layer_end - d->layer_begin; ++l) {
        const cl_uint base = (cl_uint)l * 8u;
        const cl_mem wq = o->layers[base + 0u], wk = o->layers[base + 1u];
        const cl_mem wv = o->layers[base + 2u], wo = o->layers[base + 3u];
        const cl_mem wg = o->layers[base + 4u], wu = o->layers[base + 5u];
        const cl_mem wd = o->layers[base + 6u], wr = o->layers[base + 7u];
        const cl_uint h_u = H, hd_u = hd, kv_heads_u = kv_heads, rows_u = rows, kv_dim_u = kv_dim;
        const cl_uint ffn_u = ffn, e_u = E, top_k_u = top_k, kvt_u = d->kv_tokens, neox_u = 0u;
        const cl_uint flags_u = m->flags;
        const cl_ulong pos_ul = (cl_ulong)position, layer_off_ul = (cl_ulong)l * d->slots * d->kv_tokens * kv_dim;
        const float eps_f = m->rms_eps, theta_f = m->rope_theta;
        const cl_mem an = o->norms[2u * l], fn = o->norms[2u * l + 1u];

        /* 1. Pre-attn RMSNorm with manifest m.rms_eps */
        kern = o->owner->kernels[K_REAL_RMSNORM];
        KARG(kern, 0, x); KARG(kern, 1, an); KARG(kern, 2, sxn);
        KARG(kern, 3, h_u); KARG(kern, 4, rows_u); KARG(kern, 5, eps_f);
        SETERR();
        RUN64(kern, rows_u);

        /* 2. Q/K/V projections */
        MOE_MV(wq, sxn, sq, h_u, h_u, 0u, 1u);
        MOE_MV(wk, sxn, sk, kv_dim_u, h_u, 0u, 1u);
        MOE_MV(wv, sxn, sv, kv_dim_u, h_u, 0u, 1u);

        /* 3. Interleaved RoPE (neox=0) with manifest m.rope_theta */
        kern = o->owner->kernels[K_REAL_ROPE];
        KARG(kern, 0, sq); KARG(kern, 1, h_u); KARG(kern, 2, n_heads); KARG(kern, 3, hd_u);
        KARG(kern, 4, rows_u); KARG(kern, 5, pos_ul); KARG(kern, 6, theta_f); KARG(kern, 7, neox_u);
        SETERR();
        RUN1(kern, (size_t)rows * n_heads * (hd / 2u));
        KARG(kern, 0, sk); KARG(kern, 1, kv_dim_u); KARG(kern, 2, kv_heads_u); KARG(kern, 3, hd_u);
        KARG(kern, 4, rows_u); KARG(kern, 5, pos_ul); KARG(kern, 6, theta_f); KARG(kern, 7, neox_u);
        SETERR();
        RUN1(kern, (size_t)rows * kv_heads * (hd / 2u));

        /* 4. KV cache store (RNE 16-bit) */
        kern = o->owner->kernels[K_TF_KV_STORE];
        KARG(kern, 0, sk); KARG(kern, 1, sv); KARG(kern, 2, pool_mem); KARG(kern, 3, kv_dim_u);
        KARG(kern, 4, rows_u); KARG(kern, 5, kvt_u); KARG(kern, 6, pos_ul);
        KARG(kern, 7, slot); KARG(kern, 8, layer_off_ul); KARG(kern, 9, k_total_elems); KARG(kern, 10, is_fp16);
        SETERR();
        RUN1(kern, (size_t)rows * kv_dim);

        /* 5. Causal GQA online softmax */
        kern = o->owner->kernels[K_TF_GQA];
        KARG(kern, 0, sq); KARG(kern, 1, pool_mem); KARG(kern, 2, sattn); KARG(kern, 3, h_u);
        KARG(kern, 4, hd_u); KARG(kern, 5, kv_heads_u); KARG(kern, 6, rows_u); KARG(kern, 7, pos_ul);
        KARG(kern, 8, slot); KARG(kern, 9, kvt_u); KARG(kern, 10, kv_dim_u); KARG(kern, 11, layer_off_ul);
        KARG(kern, 12, k_total_elems); KARG(kern, 13, is_fp16);
        SETERR();
        RUN64(kern, (size_t)rows * n_heads);

        /* 6. O projection + residual */
        MOE_MV(wo, sattn, sg, h_u, h_u, 0u, 1u);
        kern = o->owner->kernels[K_TF_RESID];
        {
            cl_uint count_u = rows * H;
            KARG(kern, 0, x); KARG(kern, 1, sg); KARG(kern, 2, count_u);
        }
        SETERR();
        RUN1(kern, (size_t)rows * H);

        /* 7. Pre-FFN RMSNorm with manifest m.rms_eps */
        kern = o->owner->kernels[K_REAL_RMSNORM];
        KARG(kern, 0, x); KARG(kern, 1, fn); KARG(kern, 2, sxn);
        KARG(kern, 3, h_u); KARG(kern, 4, rows_u); KARG(kern, 5, eps_f);
        SETERR();
        RUN64(kern, rows_u);

        /* 8. Router + top-k */
        kern = o->owner->kernels[K_MOE_ROUTER_TOPK];
        KARG(kern, 0, sxn); KARG(kern, 1, wr); KARG(kern, 2, sel_id); KARG(kern, 3, sel_w);
        KARG(kern, 4, e_u); KARG(kern, 5, top_k_u); KARG(kern, 6, h_u); KARG(kern, 7, rows_u); KARG(kern, 8, flags_u);
        SETERR();
        RUN64(kern, rows_u);

        /* 9. Ordered expert SwiGLU + weighted residual accumulation */
        for (j = 0u; j < top_k_u; ++j) {
            MOE_MV(wg, sxn, sg, ffn_u, h_u, j, 0u);
            MOE_MV(wu, sxn, su, ffn_u, h_u, j, 0u);
            kern = o->owner->kernels[K_TF_SWIGLU];
            {
                cl_uint count_u = rows * ffn;
                KARG(kern, 0, sg); KARG(kern, 1, su); KARG(kern, 2, count_u);
            }
            SETERR();
            RUN1(kern, (size_t)rows * ffn);
            MOE_MV(wd, sg, sattn, h_u, ffn_u, j, 0u);
            kern = o->owner->kernels[K_MOE_WEIGHTED_ADD];
            {
                cl_mem sw_ = sel_w, dn_ = sattn;
                cl_uint h_ = h_u, tk_ = top_k_u, j_ = j, count_u = rows * H;
                KARG(kern, 0, x); KARG(kern, 1, sw_); KARG(kern, 2, dn_);
                KARG(kern, 3, h_); KARG(kern, 4, tk_); KARG(kern, 5, j_); KARG(kern, 6, count_u);
            }
            SETERR();
            RUN1(kern, (size_t)rows * H);
        }
    }
#undef KARG
#undef RUN1
#undef RUN64
#undef SETERR
#undef MOE_MV
    rc = cl.EnqueueMarkerWithWaitList(s->queue, 0, NULL, &ev);
    if (rc) return driver_error(rc, "MoE stage completion");
    return record(s, e, ev);
}

/* Multi-layer matvec (mode 0) or autoregressive Transformer block (mode 1). */
static ArcStatus stage_forward(ArcStage stage, ArcBuffer activations, uint32_t rows,
                               uint32_t slot, uint64_t position, ArcStream stream, ArcEvent done) {
    Object *o, *b, *s, *e;
    const ArcStageDesc *d;
    cl_kernel kernel;
    cl_mem x, y;
    cl_event ev;
    cl_int rc = 0;
    cl_uint l, width, plane, pos;
    size_t global[2], bytes;
    LOCK();
    o = lookup(stage, OBJ_STAGE);
    b = lookup(activations, OBJ_BUFFER);
    s = lookup(stream, OBJ_STREAM);
    e = lookup(done, OBJ_EVENT);
    REQUIRE(o && b && s && e && o->pool);
    REQUIRE(o->owner == b->owner && o->owner == s->owner && o->owner == e->owner);
    d = &o->desc;
    REQUIRE(d->wire_dtype == ARC_DT_FP32 && mode_shape_valid(o->layout, o->mode, d));
    REQUIRE(o->pool->layout == o->layout && o->pool->mode == o->mode);
    REQUIRE(rows && rows <= d->max_rows && slot < d->slots);
    REQUIRE(position <= d->kv_tokens && rows <= d->kv_tokens - position);
    /* The V1 stream carries dense FP32 rows. The executor handles host strides. */
    REQUIRE((uint64_t)rows * d->hidden <= b->bytes / sizeof(float));
    if (o->mode == IKC_STAGE_MODE_REAL_TF) {
        uint32_t max_dim = o->ffn_dim > d->hidden ? o->ffn_dim : d->hidden;
        if (o->q_dim > max_dim) max_dim = o->q_dim;
        if (o->expert_ffn_dim > max_dim) max_dim = o->expert_ffn_dim;
        if (o->layout != IKC_REAL_LAYOUT_TAG || o->pool->layout != IKC_REAL_LAYOUT_TAG)
            FAIL(ARC_INVALID, "IKRW stage or pool layout invalid");
        if ((uint64_t)rows * max_dim > UINT32_MAX)
            FAIL(ARC_INVALID, "IKRW activation index exceeds uint32");
        return stage_forward_real(o, b, s, e, rows, slot, position);
    }
    if (o->mode == IKC_STAGE_MODE_MOE_TF) {
        uint32_t max_dim = o->ffn_dim > d->hidden ? o->ffn_dim : d->hidden;
        if (o->layout != IKC_MOE_LAYOUT_Q4_K && o->layout != IKC_MOE_LAYOUT_Q6_K)
            FAIL(ARC_INVALID, "MoE stage layout invalid");
        if ((uint64_t)rows * max_dim > UINT32_MAX)
            FAIL(ARC_INVALID, "MoE activation index exceeds uint32");
        return stage_forward_moe(o, b, s, e, rows, slot, position);
    }
    if (o->mode == IKC_STAGE_MODE_TRANSFORMER) {
        if ((uint64_t)rows * (uint64_t)d->hidden > UINT32_MAX)
            FAIL(ARC_INVALID, "Transformer activation index exceeds uint32");
        return stage_forward_tf(o, b, s, e, rows, slot, position);
    }
    bytes = (size_t)rows * d->hidden * sizeof(float);
    global[0] = d->hidden;
    global[1] = rows;
    kernel = o->layout == ARCANE_IKC_LAYOUT_Q4_K_PACKED ? o->owner->kernels[K_Q4_FWD]
        : (o->layout == ARCANE_IKC_LAYOUT_Q6_K_PACKED ? o->owner->kernels[K_Q6_FWD]
                                                      : o->owner->kernels[K_Q8_MV]);
    x = b->mem;
    y = o->mem;
    /* The checked 512 MiB pool limit bounds all element indices to 27 bits. */
    width = d->kv_heads * d->head_dim;
    plane = (cl_uint)(o->pool->bytes / 4);
    pos = (cl_uint)position;
    for (l = 0; l < o->layer_count; ++l) {
        cl_uint base = (cl_uint)((((uint64_t)l * d->slots + slot) * d->kv_tokens + position) * width);
#define ARG(i, val) do { if (!rc) rc = cl.SetKernelArg(kernel, i, sizeof(val), &(val)); } while (0)
        ARG(0, o->layers[l]);
        ARG(1, x);
        ARG(2, y);
        ARG(3, o->pool->mem);
        ARG(4, d->hidden);
        ARG(5, l);
        ARG(6, pos);
        ARG(7, width);
        ARG(8, base);
        ARG(9, plane);
#undef ARG
        if (rc) return driver_error(rc, "clSetKernelArg");
        rc = cl.EnqueueNDRangeKernel(s->queue, kernel, 2, NULL, global, NULL, 0, NULL, NULL);
        if (rc) return driver_error(rc, "clEnqueueNDRangeKernel");
        cl_mem tmp = x;
        x = y;
        y = tmp;
    }
    if (x != b->mem)
        rc = cl.EnqueueCopyBuffer(s->queue, x, b->mem, 0, 0, bytes, 0, NULL, &ev);
    else
        rc = cl.EnqueueMarkerWithWaitList(s->queue, 0, NULL, &ev);
    if (rc) return driver_error(rc, "stage completion");
    return record(s, e, ev);
}

static ArcStatus lm_head_argmax_opencl(ArcStage stage, ArcBuffer activations, uint32_t rows,
                                       ArcStream stream, ArcEvent done,
                                       uint32_t *best_id_out, float *best_logit_out) {
    Object *o, *b, *s, *e;
    uint32_t H, best_id, bad_flag;
    float best_logit;
    cl_kernel kern;
    cl_event ev = NULL, read_ev = NULL;
    cl_command_queue q;
    cl_int rc = CL_SUCCESS, status = -1, rel_rc;
    uint64_t start_ns = 0, deadline_ns;
    LOCK();
    if (g_quarantined) FAIL(ARC_TIMEOUT, "backend quarantined");
    o = lookup(stage, OBJ_STAGE);
    b = lookup(activations, OBJ_BUFFER);
    s = lookup(stream, OBJ_STREAM);
    e = lookup(done, OBJ_EVENT);
    REQUIRE(o && b && s && e);
    if (o->in_flight_quarantined) FAIL(ARC_TIMEOUT, "stage quarantined");
    if (o->lm_busy) FAIL(ARC_DRIVER, "lm_head already in flight for stage");
    REQUIRE(o->owner == b->owner && o->owner == s->owner && o->owner == e->owner);
    REQUIRE(o->mode == IKC_STAGE_MODE_REAL_TF && o->has_lm_head);
    REQUIRE(o->desc.wire_dtype == ARC_DT_FP32);
    REQUIRE(rows >= 1u && rows <= o->desc.max_rows);
    REQUIRE(best_id_out && best_logit_out &&
            valid_host_range(best_id_out, sizeof(uint32_t)) &&
            valid_host_range(best_logit_out, sizeof(float)));
    H = o->desc.hidden;
    REQUIRE((uint64_t)rows * (uint64_t)H <= b->bytes / sizeof(float));
    q = s->queue;

    {
        cl_mem x = b->mem, wn = o->lm_onorm, xn = o->lm_xn, lout = o->lm_out;
        cl_mem ww = o->lm_head_w, pv = o->lm_part_val, pi = o->lm_part_id, pb = o->lm_part_bad;
        const cl_uint h_u = H, rows_u = rows, type_u = o->lm_head_type;
        const cl_uint vocab_u = o->vocab_size, ngroups_u = o->lm_groups;
        const float eps_f = o->rms_eps;
        size_t g1[1] = {64u}, l1[1] = {64u};
        size_t g2[2] = {64u, (size_t)o->lm_groups}, l2[2] = {64u, 1u};
#define LMKARG(k, i, val) do { if (!rc) rc = cl.SetKernelArg((k), (cl_uint)(i), sizeof(val), &(val)); } while (0)
        kern = o->owner->kernels[K_LM_RMSNORM];
        LMKARG(kern, 0, x); LMKARG(kern, 1, wn); LMKARG(kern, 2, xn);
        LMKARG(kern, 3, h_u); LMKARG(kern, 4, rows_u); LMKARG(kern, 5, eps_f); LMKARG(kern, 6, lout);
        if (!rc) rc = cl.EnqueueNDRangeKernel(q, kern, 1, NULL, g1, l1, 0, NULL, NULL);

        kern = o->owner->kernels[K_LM_ARGMAX];
        LMKARG(kern, 0, ww); LMKARG(kern, 1, xn); LMKARG(kern, 2, type_u);
        LMKARG(kern, 3, vocab_u); LMKARG(kern, 4, h_u); LMKARG(kern, 5, ngroups_u);
        LMKARG(kern, 6, pv); LMKARG(kern, 7, pi); LMKARG(kern, 8, pb);
        if (!rc) rc = cl.EnqueueNDRangeKernel(q, kern, 2, NULL, g2, l2, 0, NULL, NULL);

        kern = o->owner->kernels[K_LM_REDUCE_FINAL];
        LMKARG(kern, 0, pv); LMKARG(kern, 1, pi); LMKARG(kern, 2, pb);
        LMKARG(kern, 3, ngroups_u); LMKARG(kern, 4, lout);
        if (!rc) rc = cl.EnqueueNDRangeKernel(q, kern, 1, NULL, g1, l1, 0, NULL, NULL);
#undef LMKARG

        if (!rc)
            rc = cl.EnqueueReadBuffer(q, lout, CL_FALSE, 0, sizeof(o->lm_out_host),
                                      o->lm_out_host, 0, NULL, &read_ev);
        if (!rc)
            rc = cl.EnqueueMarkerWithWaitList(q, 0, NULL, &ev);
        if (!rc) rc = cl.Flush(q);
        if (!rc && !read_ev) rc = -1;
        if (!rc && !monotonic_ns_checked(&start_ns)) {
            g_quarantined = 1;
            o->in_flight_quarantined = 1;
            FAIL(ARC_DRIVER, "clock_gettime failed after lm_head enqueue; backend quarantined");
        }
        if (rc) {
            if (read_ev && cl.ReleaseEvent(read_ev) != CL_SUCCESS) g_quarantined = 1;
            if (ev && cl.ReleaseEvent(ev) != CL_SUCCESS) g_quarantined = 1;
            if (g_quarantined) FAIL(ARC_DRIVER, "lm_head event release failed; backend quarantined");
            if (rc == -1) FAIL(ARC_DRIVER, "lm_head submission returned null read_ev");
            return driver_error(rc, "lm_head enqueue/flush");
        }
    }

    deadline_ns = start_ns + UINT64_C(120) * UINT64_C(1000000000);
    o->lm_busy = 1;
    UNLOCK();

    /* Poll outside the plugin mutex so unrelated host calls cannot deadlock
     * behind a stalled GPU readback. read_ev/ev and all GPU buffers stay alive
     * on quarantine because the GPU may still reference them. */
    for (;;) {
        uint64_t now_ns = 0;
        rc = cl.GetEventInfo(read_ev, CL_EVENT_COMMAND_EXECUTION_STATUS,
                             sizeof(status), &status, NULL);
        if (rc != CL_SUCCESS || status < 0) {
            LOCK();
            g_quarantined = 1;
            o->in_flight_quarantined = 1;
            FAIL(ARC_DRIVER, "lm_head readback event reported driver failure");
        }
        if (status == CL_COMPLETE) break;
        if (!monotonic_ns_checked(&now_ns)) {
            LOCK();
            g_quarantined = 1;
            o->in_flight_quarantined = 1;
            FAIL(ARC_DRIVER, "clock_gettime failed during lm_head poll; backend quarantined");
        }
        if (now_ns >= deadline_ns) {
            LOCK();
            g_quarantined = 1;
            o->in_flight_quarantined = 1;
            FAIL(ARC_TIMEOUT, "lm_head readback timed out; backend quarantined");
        }
        if (now_ns - start_ns > UINT64_C(5000000))
            sleep_ns(UINT64_C(100000)); /* 100us after 5ms spin */
        else if (now_ns - start_ns > UINT64_C(100000))
            sleep_ns(UINT64_C(20000));  /* yield without 1ms+ Win32 Sleep jitter */
    }

    LOCK();
    o->lm_busy = 0;
    rel_rc = cl.ReleaseEvent(read_ev);
    if (rel_rc != CL_SUCCESS) {
        g_quarantined = 1;
        FAIL(ARC_DRIVER, "lm_head read_ev release failed");
    }

    best_id = o->lm_out_host[0];
    memcpy(&best_logit, &o->lm_out_host[1], sizeof(best_logit));
    bad_flag = o->lm_out_host[2];
    if (bad_flag != 0u || !isfinite(best_logit) || best_id >= o->vocab_size) {
        if (ev) {
            cl_int erc = cl.ReleaseEvent(ev);
            if (erc != CL_SUCCESS) {
                g_quarantined = 1;
                FAIL(ARC_DRIVER, "lm_head event release failed; backend quarantined");
            }
        }
        FAIL(ARC_INVALID, "nonfinite activation or logit");
    }
    *best_id_out = best_id;
    *best_logit_out = best_logit;
    return record(s, e, ev);
}

/* Plain status return (never touches g_lock or calls driver_error/FAIL):
 *   0 = supported, 1 = measured insufficient limits, 2 = driver/quarantine error. */
static int lm_head_device_supported(const Object *owner, const char **err_out) {
    static const unsigned lm_kernels[3] = {
        K_LM_RMSNORM, K_LM_ARGMAX, K_LM_REDUCE_FINAL
    };
    size_t max_wg = 0, kwg = 0;
    cl_ulong local_mem = 0;
    unsigned i;
    cl_int rc;
    if (!owner || !owner->gpu || g_quarantined) {
        if (err_out) *err_out = "backend quarantined or invalid device for lm_head_v1 query";
        return 2;
    }
    rc = cl.GetDeviceInfo(owner->gpu->id, CL_DEVICE_MAX_WORK_GROUP_SIZE,
                          sizeof(max_wg), &max_wg, NULL);
    if (rc != CL_SUCCESS) {
        if (err_out) *err_out = "clGetDeviceInfo(MAX_WORK_GROUP_SIZE) failed";
        return 2;
    }
    if (max_wg < 64u) return 1;
    /* 64 * 12 == 768 B, covering ikc_lm_reduce_final's lval+lidx+lbad arrays. */
    rc = cl.GetDeviceInfo(owner->gpu->id, CL_DEVICE_LOCAL_MEM_SIZE,
                          sizeof(local_mem), &local_mem, NULL);
    if (rc != CL_SUCCESS) {
        if (err_out) *err_out = "clGetDeviceInfo(LOCAL_MEM_SIZE) failed";
        return 2;
    }
    if (local_mem < (cl_ulong)(64u * 12u)) return 1;
    for (i = 0; i < 3u; ++i) {
        kwg = 0;
        rc = cl.GetKernelWorkGroupInfo(owner->kernels[lm_kernels[i]], owner->gpu->id,
                                       CL_KERNEL_WORK_GROUP_SIZE, sizeof(kwg), &kwg, NULL);
        if (rc != CL_SUCCESS) {
            if (err_out) *err_out = "clGetKernelWorkGroupInfo(WORK_GROUP_SIZE) failed";
            return 2;
        }
        if (kwg < 64u) return 1;
    }
    return 0;
}

static ArcStatus query(ArcDevice dev, const char *key, void *value, uint32_t *bytes) {
    static const ArcKvSnapshotV1 snapshots = {
        sizeof(ArcKvSnapshotV1), ARCANE_BACKEND_ABI_V1, snap_bytes, snap_save, snap_restore
    };
    static const IkcLmHeadV1 lm_heads = {
        sizeof(IkcLmHeadV1), ARCANE_BACKEND_ABI_V1, lm_head_argmax_opencl
    };
    Object *owner;
    static const uint64_t caps = CAPS;
    const uint64_t layouts = ARCANE_IKC_LAYOUT_BIT(ARCANE_IKC_LAYOUT_Q8_0_PLANAR_V0) |
                             ARCANE_IKC_LAYOUT_BIT(ARCANE_IKC_LAYOUT_Q4_K_PACKED) |
                             ARCANE_IKC_LAYOUT_BIT(ARCANE_IKC_LAYOUT_Q6_K_PACKED);
    const void *src = NULL;
    uint32_t n = 0;
    LOCK();
    owner = lookup(dev, OBJ_DEVICE);
    REQUIRE(owner && key && bytes);
    if (strcmp(key, "vendor") == 0) { src = &owner->gpu->vendor; n = sizeof(uint32_t); }
    else if (strcmp(key, "capability_flags") == 0) { src = &caps; n = sizeof(caps); }
    else if (strcmp(key, "supported_layouts_mask") == 0) { src = &layouts; n = sizeof(layouts); }
    else if (strcmp(key, "kv_snapshot_v1") == 0) { src = &snapshots; n = sizeof(snapshots); }
    else if (strcmp(key, IKC_LM_HEAD_CAP_KEY) == 0) {
        const char *qerr = "lm_head_v1 device capability query failed";
        int sup = lm_head_device_supported(owner, &qerr);
        if (sup == 1)
            FAIL(ARC_UNSUPPORTED, "device does not meet lm_head_v1 workgroup/local memory requirements");
        if (sup != 0)
            FAIL(ARC_DRIVER, qerr);
        src = &lm_heads;
        n = sizeof(lm_heads);
    }
    else FAIL(ARC_UNSUPPORTED, "unknown capability key");
    if (value && *bytes < n) {
        *bytes = n;
        FAIL(ARC_INVALID, "short capability buffer");
    }
    *bytes = n;
    if (value) memcpy(value, src, n);
    DONE();
}

static const ArcBackendV1 g_table = {
    ARCANE_BACKEND_ABI_V1, sizeof(ArcBackendV1), "ikc_opencl",
    probe, device_info, open_device, close_device, mem_info, allocate, deallocate,
    pin_alloc, pin_free, h2d, d2h, stream_create, stream_destroy, event_create,
    event_destroy, event_record, stream_wait_event, event_wait, synchronize,
    kv_pool_create, pool_destroy, stage_open, stage_close, stage_forward, query, last_error
};

ARCANE_BACKEND_EXPORT const ArcBackendV1 *arcane_backend_get_v1(uint32_t requested_abi) {
    return requested_abi == ARCANE_BACKEND_ABI_V1 ? &g_table : NULL;
}
