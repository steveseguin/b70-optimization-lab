/* OpenCL 1.2 IKC backend. V1 wire format, fixture generator and validation
 * follow ref_ikc_cpu_plugin.c. Only the ICD loader is needed at runtime. */
#define _POSIX_C_SOURCE 200809L
#define ARCANE_BACKEND_BUILD_PLUGIN
#include "arcane_backend_abi.h"
#include "ikc_q8_0_planar.h"
#include "ikc_q4_k_common.h"

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dlfcn.h>
#include <time.h>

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
    CL_DEVICE_PCI_BUS_INFO_KHR = 0x410f,
    CL_MEM_READ_WRITE = 1, CL_MEM_READ_ONLY = 4, CL_MEM_ALLOC_HOST_PTR = 16,
    CL_MEM_COPY_HOST_PTR = 32, CL_MAP_READ = 1, CL_MAP_WRITE = 2,
    CL_PROGRAM_BUILD_LOG = 0x1183, CL_EVENT_COMMAND_EXECUTION_STATUS = 0x11d3,
    CL_COMPLETE = 0
};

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
    X(cl_int, WaitForEvents, (cl_uint, const cl_event *)) \
    X(cl_int, Flush, (cl_command_queue)) \
    X(cl_int, Finish, (cl_command_queue)) \
    X(cl_int, ReleaseEvent, (cl_event)) \
    X(cl_int, ReleaseMemObject, (cl_mem)) \
    X(cl_int, ReleaseKernel, (cl_kernel)) \
    X(cl_int, ReleaseProgram, (cl_program)) \
    X(cl_int, ReleaseCommandQueue, (cl_command_queue)) \
    X(cl_int, ReleaseContext, (cl_context))

#define TYPE(ret, name, args) typedef ret (*name##_fn) args;
CL_FUNCTIONS(TYPE)
#undef TYPE
static struct {
#define FIELD(ret, name, args) name##_fn name;
    CL_FUNCTIONS(FIELD)
#undef FIELD
} cl;
static void *icd;

#define CAPS (ARCANE_CAP_PINNED_HOST | ARCANE_CAP_ASYNC_DMA | ARCANE_CAP_KV_SNAPSHOT | ARCANE_CAP_STAGE_FORWARD)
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
    cl_kernel kernel, kernel_q4k;
    cl_event event;
    uint64_t waited_ns;
    cl_mem mem, *layers;
    uint32_t layer_count, seed;
    void *data;
    uint32_t layout;
    ArcStageDesc desc;
} Object;

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static Object *g_objects;
static uint64_t g_next_token = UINT64_C(0x434c000000000001);
static __thread char g_error[1024];

static const char *last_error(void) {
    return g_error[0] ? g_error : "";
}

static ArcStatus finish(ArcStatus st, const char *msg) {
    if (st == ARC_OK) {
        g_error[0] = '\0';
    } else if (msg) {
        snprintf(g_error, sizeof(g_error), "%s", msg);
    } else {
        snprintf(g_error, sizeof(g_error), "status %u", (unsigned)st);
    }
    pthread_mutex_unlock(&g_lock);
    return st;
}

#define LOCK() ((void)pthread_mutex_lock(&g_lock))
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
    if (!ptr || !n || n > UINTPTR_MAX - p) return 0;
    for (o = g_objects; o; o = o->next) {
        uintptr_t base, end;
        if (o->kind != OBJ_PIN) continue;
        base = (uintptr_t)o->data;
        end = base + o->bytes;
        if (p >= base && p < end) return n <= end - p;
        if (p < base && p + n > base) return 0;
    }
    return 1;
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

/* Keep the first release failure and never repeat a release. */
static cl_int dispose(Object *o) {
    Object **link = &g_objects;
    cl_int first = CL_SUCCESS;
#define RELEASE(call) do { cl_int rc_ = (call); if (!first) first = rc_; } while (0)
    while (*link != o) link = &(*link)->next;
    *link = o->next;
    if (o->queue) RELEASE(cl.Finish(o->queue));
    if (o->data) {
        RELEASE(cl.EnqueueUnmapMemObject(o->owner->queue, o->mem, o->data, 0, NULL, NULL));
        RELEASE(cl.Finish(o->owner->queue));
    }
    if (o->event) RELEASE(cl.ReleaseEvent(o->event));
    while (o->layer_count) RELEASE(cl.ReleaseMemObject(o->layers[--o->layer_count]));
    free(o->layers);
    if (o->mem) RELEASE(cl.ReleaseMemObject(o->mem));
    if (o->kernel_q4k) RELEASE(cl.ReleaseKernel(o->kernel_q4k));
    if (o->kernel) RELEASE(cl.ReleaseKernel(o->kernel));
    if (o->program) RELEASE(cl.ReleaseProgram(o->program));
    if (o->queue) RELEASE(cl.ReleaseCommandQueue(o->queue));
    if (o->context) RELEASE(cl.ReleaseContext(o->context));
#undef RELEASE
    free(o);
    return first;
}

static ArcStatus discard(Object *o, cl_int rc, const char *op) {
    dispose(o);
    return driver_error(rc, op);
}

static ArcStatus destroy(Object *o) {
    Object *c;
    cl_int rc;
    REQUIRE(o);
    for (c = g_objects; c; c = c->next)
        if (c->owner == o || c->pool == o) FAIL(ARC_INVALID, "handle still in use");
    rc = dispose(o);
    if (rc) return driver_error(rc, "resource release");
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
}

__attribute__((destructor)) static void unload_icd(void) {
    if (icd) dlclose(icd);
}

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
"inline float decode_scale(uint h) {\n"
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
    dispose(dev);
    FAIL(ARC_KERNEL, msg);
}

static ArcStatus open_device(uint32_t index, ArcDevice *out) {
    const char *src = kernel_source;
    Object *d;
    cl_int rc;
    ArcStatus st;
    LOCK();
    REQUIRE(out);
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
    d->program = cl.CreateProgramWithSource(d->context, 1, &src, NULL, &rc);
    if (!d->program || rc) return discard(d, rc, "clCreateProgramWithSource");
    rc = cl.BuildProgram(d->program, 1, &d->gpu->id, "-cl-std=CL1.2", NULL, NULL);
    if (rc) return build_failure(d, rc);
    d->kernel = cl.CreateKernel(d->program, "ikc_matvec", &rc);
    if (!d->kernel || rc) return discard(d, rc, "clCreateKernel");
    d->kernel_q4k = cl.CreateKernel(d->program, "ikc_q4_k_forward", &rc);
    if (!d->kernel_q4k || rc) return discard(d, rc, "clCreateKernel q4_k");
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
        o->queue = cl.CreateCommandQueue(d->context, d->gpu->id, 0, &rc);
        if (rc || !o->queue) return discard(o, rc, "create stream queue");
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
        if (!rc) rc = prev;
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

static uint64_t monotonic_ns(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * UINT64_C(1000000000) + t.tv_nsec;
}

/* Optional host timing for the live test. V1 has no callback between a
 * producer's DMA wait and the next stage's input copy. */
ARCANE_BACKEND_EXPORT uint64_t arcane_ikc_opencl_event_wait_ns(ArcEvent event) {
    Object *e;
    uint64_t result;
    LOCK();
    e = lookup(event, OBJ_EVENT);
    result = e ? e->waited_ns : 0;
    pthread_mutex_unlock(&g_lock);
    return result;
}

static ArcStatus wait_for(cl_event ev, uint64_t timeout_ns) {
    uint64_t start = monotonic_ns();
    if (timeout_ns == UINT64_MAX) return cl.WaitForEvents(1, &ev) ? ARC_DRIVER : ARC_OK;
    for (;;) {
        cl_int state;
        if (cl.GetEventInfo(ev, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(state), &state, NULL) ||
            state < 0) return ARC_DRIVER;
        if (state == CL_COMPLETE) return ARC_OK;
        if (monotonic_ns() - start >= timeout_ns) return ARC_TIMEOUT;
        if (monotonic_ns() - start > 100000) nanosleep(&(struct timespec){0, 20000}, NULL);
    }
}

static ArcStatus event_wait(ArcEvent event, uint64_t timeout_ns) {
    Object *e;
    ArcStatus st;
    LOCK();
    e = lookup(event, OBJ_EVENT);
    REQUIRE(e && e->event);
    st = wait_for(e->event, timeout_ns);
    if (st == ARC_TIMEOUT) FAIL(st, "event wait timed out");
    if (st != ARC_OK) FAIL(st, "event wait failed");
    e->waited_ns = monotonic_ns();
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

static int valid_manifest(const ArcStageDesc *d, uint32_t *seed_out, uint32_t *layout_out) {
    RefIkcWeightManifest m;
    *seed_out = 0;
    *layout_out = ARCANE_IKC_LAYOUT_Q8_0_PLANAR_V0;
    if (!d->weight_manifest) return d->weight_manifest_bytes == 0;
    if (d->weight_manifest_bytes != sizeof(m) ||
        !valid_host_range(d->weight_manifest, sizeof(m))) return 0;
    memcpy(&m, d->weight_manifest, sizeof(m));
    if (m.struct_size != sizeof(m) || m.magic != REF_IKC_MANIFEST_MAGIC) return 0;
    if (m.reserved == 0u) *layout_out = ARCANE_IKC_LAYOUT_Q8_0_PLANAR_V0;
    else if (m.reserved == ARCANE_IKC_LAYOUT_Q4_K_PACKED) *layout_out = ARCANE_IKC_LAYOUT_Q4_K_PACKED;
    else return 0;
    *seed_out = m.seed;
    return 1;
}

static int layout_hidden_valid(uint32_t layout, uint32_t hidden) {
    if (layout == ARCANE_IKC_LAYOUT_Q4_K_PACKED)
        return ikc_q4_k_shape_valid(1u, hidden);
    return hidden != 0u && hidden % IKC_Q8_0_PLANAR_K_MULTIPLE == 0u && hidden <= 32768u;
}

static int layout_layer_bytes(uint32_t layout, uint32_t hidden, size_t *bytes_out) {
    if (layout == ARCANE_IKC_LAYOUT_Q4_K_PACKED)
        return ikc_q4_k_layer_bytes(hidden, hidden, bytes_out);
    return ikc_q8_0_planar_packed_bytes((int32_t)hidden, (int32_t)hidden, bytes_out);
}

static int kv_pool_size(const ArcStageDesc *d, uint64_t *bytes_out) {
    uint64_t factors[7], bytes = 1;
    size_t i;
    *bytes_out = 0;
    if (!d || d->struct_size != sizeof(*d)) return 0;
    if (!(d->layer_begin < d->layer_end) || !d->hidden || d->hidden > 32768u ||
        d->hidden % IKC_Q8_0_PLANAR_K_MULTIPLE != 0 || !d->max_rows || !d->kv_heads ||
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
    uint32_t seed, layout;
    cl_int rc;
    LOCK();
    owner = lookup(dev, OBJ_DEVICE);
    REQUIRE(owner && out && d);
    if (!kv_pool_size(d, &bytes)) FAIL(ARC_INVALID, "invalid stage descriptor for 16-bit KV pool");
    if (!valid_manifest(d, &seed, &layout)) FAIL(ARC_INVALID, "invalid weight manifest");
    if (!layout_hidden_valid(layout, d->hidden))
        FAIL(ARC_INVALID, "hidden_size is incompatible with selected weight layout");
    if (bytes > available(owner->gpu)) FAIL(ARC_OOM, "insufficient VRAM for KV pool");
    o = new_object(OBJ_POOL, owner);
    if (!o) FAIL(ARC_OOM, "KV pool allocation failed");
    o->bytes = bytes;
    o->desc = *d;
    o->desc.weight_manifest = NULL;
    o->seed = seed;
    o->layout = layout;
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
    LOCK();
    REQUIRE(out && args && args->struct_size == sizeof(*args));
    d = args->desc;
    pool = lookup(args->kv_pool, OBJ_POOL);
    REQUIRE(pool && pool->owner->id == dev && d && d->struct_size == sizeof(*d));
    if (!kv_pool_size(d, &(uint64_t){0})) FAIL(ARC_INVALID, "invalid stage shape or KV/wire dtype");
    if (!valid_manifest(d, &seed, &layout)) FAIL(ARC_INVALID, "invalid weight manifest");
    if (!layout_hidden_valid(layout, d->hidden))
        FAIL(ARC_INVALID, "hidden_size is incompatible with selected weight layout");
    if (d->model_family != pool->desc.model_family || d->layer_begin != pool->desc.layer_begin ||
        d->layer_end != pool->desc.layer_end || d->hidden != pool->desc.hidden ||
        d->max_rows != pool->desc.max_rows || d->slots != pool->desc.slots ||
        d->kv_tokens != pool->desc.kv_tokens || d->kv_heads != pool->desc.kv_heads ||
        d->head_dim != pool->desc.head_dim || d->kv_dtype != pool->desc.kv_dtype ||
        d->wire_dtype != pool->desc.wire_dtype || pool->seed != seed || pool->layout != layout)
        FAIL(ARC_INVALID, "stage descriptor does not match KV pool descriptor");

    size_t layer_bytes;
    cl_int rc;
    Object *owner = pool->owner;
    uint64_t left = available(owner->gpu);
    uint64_t scratch = (uint64_t)d->max_rows * d->hidden * sizeof(float);
    count = d->layer_end - d->layer_begin;
    if (!layout_layer_bytes(layout, d->hidden, &layer_bytes) ||
        scratch > SIZE_MAX || scratch > left || layer_bytes > (left - scratch) / count)
        FAIL(ARC_OOM, "insufficient VRAM for stage weights and scratch");
    o = new_object(OBJ_STAGE, owner);
    if (!o) FAIL(ARC_OOM, "stage handle allocation failed");
    o->desc = pool->desc;
    o->layout = layout;
    o->seed = seed;
    o->pool = pool;
    o->bytes = scratch + (uint64_t)layer_bytes * count;
    o->layers = calloc(count, sizeof(*o->layers));
    if (!o->layers) { dispose(o); FAIL(ARC_OOM, "stage layer table allocation failed"); }
    o->mem = cl.CreateBuffer(owner->context, CL_MEM_READ_WRITE, scratch, NULL, &rc);
    if (rc || !o->mem) return discard(o, rc, "create stage scratch");
    for (i = 0; i < count; ++i) {
        size_t bytes = 0;
        uint8_t *packed = layout == ARCANE_IKC_LAYOUT_Q4_K_PACKED
            ? build_q4_k_layer(d->layer_begin + i, d->hidden, seed, &bytes)
            : build_packed_layer(d->layer_begin + i, d->hidden, seed, &bytes);
        if (!packed || bytes != layer_bytes) {
            free(packed);
            dispose(o);
            FAIL(ARC_OOM, "stage weight generation failed");
        }
        o->layers[i] = cl.CreateBuffer(owner->context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR,
                                       bytes, packed, &rc);
        free(packed);
        if (rc || !o->layers[i]) return discard(o, rc, "upload packed weights");
        ++o->layer_count;
    }
    *out = o->id;
    DONE();
}

static ArcStatus stage_close(ArcStage s) { return destroy_simple(s, OBJ_STAGE); }

/* In-place multi-layer q8_0-planar matvec over packed [N][K] codes + [N][K/32] scales. */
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
    REQUIRE(d->wire_dtype == ARC_DT_FP32 && layout_hidden_valid(o->layout, d->hidden));
    REQUIRE(o->pool->layout == o->layout);
    REQUIRE(rows && rows <= d->max_rows && slot < d->slots);
    REQUIRE(position <= d->kv_tokens && rows <= d->kv_tokens - position);
    /* The V1 stream carries dense FP32 rows. The executor handles host strides. */
    REQUIRE((uint64_t)rows * d->hidden <= b->bytes / sizeof(float));
    bytes = (size_t)rows * d->hidden * sizeof(float);
    global[0] = d->hidden;
    global[1] = rows;
    kernel = o->layout == ARCANE_IKC_LAYOUT_Q4_K_PACKED ? o->owner->kernel_q4k : o->owner->kernel;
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

static ArcStatus query(ArcDevice dev, const char *key, void *value, uint32_t *bytes) {
    static const ArcKvSnapshotV1 snapshots = {
        sizeof(ArcKvSnapshotV1), ARCANE_BACKEND_ABI_V1, snap_bytes, snap_save, snap_restore
    };
    Object *owner;
    static const uint64_t caps = CAPS;
    const uint64_t layouts = ARCANE_IKC_LAYOUT_BIT(ARCANE_IKC_LAYOUT_Q8_0_PLANAR_V0) |
                             ARCANE_IKC_LAYOUT_BIT(ARCANE_IKC_LAYOUT_Q4_K_PACKED);
    const void *src = NULL;
    uint32_t n = 0;
    LOCK();
    owner = lookup(dev, OBJ_DEVICE);
    REQUIRE(owner && key && bytes);
    if (strcmp(key, "vendor") == 0) { src = &owner->gpu->vendor; n = sizeof(uint32_t); }
    else if (strcmp(key, "capability_flags") == 0) { src = &caps; n = sizeof(caps); }
    else if (strcmp(key, "supported_layouts_mask") == 0) { src = &layouts; n = sizeof(layouts); }
    else if (strcmp(key, "kv_snapshot_v1") == 0) { src = &snapshots; n = sizeof(snapshots); }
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
