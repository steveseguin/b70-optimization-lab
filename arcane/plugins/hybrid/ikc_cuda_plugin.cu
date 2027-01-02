/*
 * ikc_cuda_plugin.cu — ARCANE_BACKEND_ABI_V1 plugin executing real IKC
 * q8_0-planar (ikc:layout/q8_0-planar@1) quantized matvec on NVIDIA CUDA GPUs.
 *
 * Backend ID: "ikc_cuda". Vendor query: ARCANE_VENDOR_NVIDIA_CUDA (2).
 *
 * Build (from repository root; produces libarcane_backend_cuda.so per RFC §3.1):
 *   nvcc -O2 -std=c++17 -arch=sm_75 --ptxas-options=-v -Xcompiler -fPIC -shared \
 *     -Iarcane/include/hybrid -Ispec/ikc/reference \
 *     arcane/plugins/hybrid/ikc_cuda_plugin.cu -o libarcane_backend_cuda.so -lpthread
 * Blackwell (e.g. sm_120) builds may add:
 *   -gencode arch=compute_120,code=sm_120
 * The FP16 scale decoder is a bit-exact software IEEE-754 binary16->binary32
 * helper (normals, subnormals, signed zero, +-Inf, quieted NaN with payload),
 * so no arch-specific half intrinsics or sm_80+ features are required from
 * TITAN RTX Turing (sm_75) through Blackwell (sm_120).
 *
 * Wire & manifest contract (identical to ref_ikc_cpu_plugin.c):
 *   - q8_0-planar packed layer: [N][K] int8 codes at byte offset 0, then
 *     [N][K/32] little-endian FP16 scales at byte offset N*K (K % 64 == 0),
 *     packed from raw 34-byte Q8_0 blocks with ikc_q8_0_planar_pack().
 *   - Optional ArcStageDesc.weight_manifest: 16-byte struct { uint32_t
 *     struct_size (=16), magic ('IKCM' = 0x4D434B49), seed, reserved };
 *     NULL manifest with weight_manifest_bytes == 0 uses seed 0. Non-NULL
 *     manifest is validated via memcpy (unaligned pointers are legal) and its
 *     seed XORs the deterministic per-layer generator seed. Built-in layer
 *     weights are seeded by global layer index, hidden size and manifest seed,
 *     byte-identical to ref_ikc_cpu_plugin.c.
 *   - Wire dtype is FP32 (ARC_DT_FP32); KV pool dtype is BF16 or FP16 (16-bit
 *     raw storage). KV pool layout, per-layer K/V observation writes, and
 *     snapshot bytes/save/restore semantics match ref_ikc_cpu_plugin.c.
 *
 * Q4_K / xetile16_v0 integration point (RFC §5.3):
 *   examples/ikc/cuda/xetile16_q4_k_gemv.cu exports the reference consumer
 *   `ikc_xetile16_q4_k_gemv_f32` (16x256 tiles, N % 16 == 0, K % 256 == 0,
 *   36 coalesced uint32 fields per tile per 16 lanes). It is wired below under
 *   -DIKC_PLUGIN_ENABLE_XETILE16_Q4K as launch_xetile16_q4k_gemv(). It is NOT
 *   advertised in supported_layouts_mask by this stage executor until a stage
 *   descriptor selects that layout and the target artifact passes the offline
 *   IKC gates: `scan <ptxas-log> --profile nvidia-cuda` on nvcc
 *   `--ptxas-options=-v` logs (plus sm_75 target / PTX / module hash evidence),
 *   `check-layout xetile16`, and `check-oracle xetile16_q4_k_gemv_fp32_v0`.
 *   Offline IKC profile gating in stage_open accepts ikc_profile == NULL/"" or
 *   "nvidia-cuda" and rejects foreign profile names with ARC_UNSUPPORTED.
 *
 * Portability: this library depends only on CUDA, libc and libpthread — zero
 * oneAPI / SYCL / Level Zero dependency. Host binary `bin/arcane` never links
 * CUDA; it loads this .so with dlopen(RTLD_NOW | RTLD_LOCAL) and dlsym
 * "arcane_backend_get_v1".
 */
#ifdef _WIN32
# ifndef _CRT_SECURE_NO_WARNINGS
#  define _CRT_SECURE_NO_WARNINGS
# endif
# ifndef WIN32_LEAN_AND_MEAN
#  define WIN32_LEAN_AND_MEAN
# endif
# ifndef NOMINMAX
#  define NOMINMAX
# endif
# include <windows.h>
#else
# ifndef _POSIX_C_SOURCE
#  define _POSIX_C_SOURCE 200809L
# endif
#endif
#define ARCANE_BACKEND_BUILD_PLUGIN
#include "arcane_backend_abi.h"
#include "ikc_q8_0_planar.h"
#include "ikc_q4_k_common.h"
#include "ikc_q6_k_common.h"
#include "ikc_transformer_common.h"
#include "ikc_real_weights_common.h"
#include "ikc_moe_common.h"

#include <cuda_runtime.h>
#include <math.h>
#ifndef _WIN32
# include <pthread.h>
# include <time.h>
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(IKC_PLUGIN_ENABLE_XETILE16_Q4K)
#include "../../../examples/ikc/cuda/xetile16_q4_k_gemv.cu"
#endif

#define IKC_CUDA_BACKEND_NAME "ikc_cuda"
#define IKC_CUDA_BACKEND_VERSION "ikc-cuda-1.0"
#define IKC_CUDA_VENDOR_ENUM ARCANE_VENDOR_NVIDIA_CUDA
#define IKC_CUDA_MANIFEST_MAGIC 0x4D434B49u /* "IKCM" */
#define IKC_CUDA_MAX_HIDDEN 32768u
#define IKC_CUDA_MAX_DEVICES 64u
#define IKC_CUDA_MAX_KV_POOL_BYTES (UINT64_C(512) << 20)

#define IKC_CUDA_CAPS (ARCANE_CAP_PINNED_HOST | ARCANE_CAP_ASYNC_DMA | ARCANE_CAP_KV_SNAPSHOT | \
                       ARCANE_CAP_STAGE_FORWARD | ARCANE_CAP_BF16 | ARCANE_CAP_FP16 | \
                       ARCANE_CAP_MOE_STAGE)
#define IKC_CUDA_LAYOUTS (ARCANE_IKC_LAYOUT_BIT(ARCANE_IKC_LAYOUT_Q8_0_PLANAR_V0) | \
                          ARCANE_IKC_LAYOUT_BIT(ARCANE_IKC_LAYOUT_Q4_K_PACKED) | \
                          ARCANE_IKC_LAYOUT_BIT(ARCANE_IKC_LAYOUT_Q6_K_PACKED) | \
                          ARCANE_IKC_LAYOUT_BIT(ARCANE_IKC_LAYOUT_ROW_MAJOR))

typedef struct RefIkcWeightManifest {
    uint32_t struct_size;
    uint32_t magic;
    uint32_t seed;
    uint32_t reserved;
} RefIkcWeightManifest;

enum ObjKind { OBJ_DEVICE = 1, OBJ_STREAM, OBJ_EVENT, OBJ_BUFFER, OBJ_PIN, OBJ_POOL, OBJ_STAGE };

typedef struct LayerPacked {
    void *dev_packed; /* device [N][K] int8 codes, then [N][K/32] uint16 LE FP16 scales */
    size_t bytes;
} LayerPacked;

/* IKME mode 3 per-local-layer device weights. */
typedef struct MoeLayerDev {
    void *attn_norm;   /* FP32 [H] */
    void *wq;          /* packed [H, H] */
    void *wk;          /* packed [kv_dim, H] */
    void *wv;          /* packed [kv_dim, H] */
    void *wo;          /* packed [H, H] */
    void *ffn_norm;    /* FP32 [H] */
    void *w_router;    /* FP32 [E, H] */
    void *w_gate_all;  /* packed [E, expert_ffn, H] */
    void *w_up_all;    /* packed [E, expert_ffn, H] */
    void *w_down_all;  /* packed [E, H, expert_ffn] */
} MoeLayerDev;

typedef struct Object {
    enum ObjKind kind;
    uint64_t id, owner, bytes;
    void *data;        /* OBJ_BUFFER: (possibly aligned) device pointer; OBJ_POOL: device pointer;
                          OBJ_PIN: pinned host pointer */
    void *alloc_base;  /* OBJ_BUFFER: base pointer returned by cudaMalloc */
    int dev_index;     /* physical CUDA ordinal for this object and its siblings */
    uint64_t vram_total;
    cudaStream_t stream;
    cudaEvent_t event;
    void *scratch;     /* OBJ_STAGE: device FP32 scratch */
    uint64_t scratch_elems;
    void *norms_dev;   /* OBJ_STAGE mode 1: [2*n_layers*hidden] device FP32 norms */
    IkcRealLayerDesc *real_layers; /* OBJ_STAGE mode 2: descriptors holding owned device pointers */
    uint32_t real_layer_count;
    uint32_t ffn_dim, n_heads, rope_neox, real_flags;
    uint32_t n_experts, top_k, expert_ffn_dim, q_dim;
    float rms_eps, rope_theta;
    IkcRealTensorDesc lm_output_norm; /* IKRW v4: optional device output_norm (data=NULL if absent) */
    IkcRealTensorDesc lm_head_dev;    /* IKRW v4: optional device lm_head (data=NULL if absent) */
    void *lm_xn, *lm_part_val, *lm_part_id, *lm_part_bad, *lm_out;
    uint32_t *lm_out_host;            /* persistent pinned D2H staging: id, logit bits, bad */
    cudaEvent_t lm_read_ev;           /* stage-owned reusable disable-timing read event */
    int in_flight_quarantined;        /* set on readback timeout/driver error */
    uint32_t lm_g_count;              /* min(vocab_size, 2048), 0 when lm_head absent */
    IkcMoeManifest moe;               /* OBJ_POOL / OBJ_STAGE mode 3: manifest copy */
    MoeLayerDev *moe_layers;          /* OBJ_STAGE mode 3: owned per-local-layer buffers */
    uint32_t moe_layer_count;
    void *moe_sel_id;                 /* OBJ_STAGE mode 3: uint32[max_rows*top_k] */
    void *moe_sel_w;                  /* OBJ_STAGE mode 3: float[max_rows*top_k] */
    ArcStageDesc desc;
    LayerPacked *layers;
    uint32_t layer_count;
    ArcKvPool pool;
    uint32_t seed;
    uint32_t layout, mode;
    int recorded;
    struct Object *next;
} Object;

#ifdef _WIN32
static SRWLOCK g_lock = SRWLOCK_INIT;
# define LOCK() AcquireSRWLockExclusive(&g_lock)
# define UNLOCK() ReleaseSRWLockExclusive(&g_lock)
#else
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
# define LOCK() ((void)pthread_mutex_lock(&g_lock))
# define UNLOCK() ((void)pthread_mutex_unlock(&g_lock))
#endif
static int g_quarantined; /* sticky: in-flight timeout or cleanup failure; caller skips dlclose */
static Object *g_objects;
static uint64_t g_next_token = UINT64_C(0x100000);
static thread_local char g_error[256];

/* Plugin-owned identity strings, valid until library unload. */
static char g_dev_name[IKC_CUDA_MAX_DEVICES][256];
static char g_dev_bdf[IKC_CUDA_MAX_DEVICES][64];
static char g_dev_driver[IKC_CUDA_MAX_DEVICES][64];
static int g_dev_info_cached[IKC_CUDA_MAX_DEVICES];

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
    UNLOCK();
    return st;
}

/* Must be called with g_lock held. */
static ArcStatus fail_cuda(ArcStatus st, const char *op, cudaError_t rc) {
    snprintf(g_error, sizeof(g_error), "%s: %s", op, cudaGetErrorString(rc));
    UNLOCK();
    return st;
}

static ArcStatus status_for_cuda(cudaError_t rc) {
    return rc == cudaErrorMemoryAllocation ? ARC_OOM : ARC_DRIVER;
}

#define FAIL(code, msg) return finish((code), (msg))
#define DONE() return finish(ARC_OK, NULL)
#define REQUIRE(cond) do { if (!(cond)) FAIL(ARC_INVALID, #cond); } while (0)
#define CUDA_CHECK(call) do { cudaError_t _rc = (call); \
    if (_rc != cudaSuccess) return fail_cuda(status_for_cuda(_rc), #call, _rc); } while (0)

static Object *lookup(uint64_t id, enum ObjKind kind) {
    Object *o;
    if (!id) return NULL;
    for (o = g_objects; o; o = o->next)
        if (o->id == id && o->kind == kind) return o;
    return NULL;
}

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

/* Unregistered host buffers are caller-owned (pageable or pinned). Tracked pin
 * allocations must be wholly contained and never partially overlapped. */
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

/* Drop the token once, but report the first failed release so the host
 * can quarantine the library instead of unloading live resources. */
static cudaError_t free_object(Object *o) {
    cudaError_t first = cudaSuccess;
    auto release = [&](cudaError_t rc) {
        if (first == cudaSuccess) first = rc;
    };
    Object **link = &g_objects;
    uint32_t i;
    while (*link && *link != o) link = &(*link)->next;
    if (*link) *link = o->next;

    if (g_quarantined || o->in_flight_quarantined) {
        /* Quarantined: GPU work may still write in-flight buffers, events or
         * streams. Retire only host bookkeeping and never free device/context
         * resources until process exit (close paths return ARC_DRIVER so the
         * host skips dlclose and unloads at process teardown). */
        free(o->layers);
        free(o->real_layers);
        free(o->moe_layers);
        free(o);
        g_quarantined = 1;
        return cudaSuccess;
    }

    if (o->kind == OBJ_STAGE) {
        /* IKME buffers were allocated after o->scratch: free in reverse order. */
        if (o->moe_layers) {
            for (uint32_t ml = o->moe_layer_count; ml > 0u; --ml) {
                MoeLayerDev *L = &o->moe_layers[ml - 1u];
                if (L->w_down_all) release(cudaFree(L->w_down_all));
                if (L->w_up_all) release(cudaFree(L->w_up_all));
                if (L->w_gate_all) release(cudaFree(L->w_gate_all));
                if (L->w_router) release(cudaFree(L->w_router));
                if (L->ffn_norm) release(cudaFree(L->ffn_norm));
                if (L->wo) release(cudaFree(L->wo));
                if (L->wv) release(cudaFree(L->wv));
                if (L->wk) release(cudaFree(L->wk));
                if (L->wq) release(cudaFree(L->wq));
                if (L->attn_norm) release(cudaFree(L->attn_norm));
            }
            free(o->moe_layers);
        }
        if (o->moe_sel_w) release(cudaFree(o->moe_sel_w));
        if (o->moe_sel_id) release(cudaFree(o->moe_sel_id));
        if (o->layers) {
            for (i = 0; i < o->layer_count; ++i)
                if (o->layers[i].dev_packed) release(cudaFree(o->layers[i].dev_packed));
            free(o->layers);
        }
        /* IKRW v4 lm_head buffers are allocated after scratch: free in reverse. */
        if (o->lm_read_ev) release(cudaEventDestroy(o->lm_read_ev));
        if (o->lm_out_host) release(cudaFreeHost(o->lm_out_host));
        if (o->lm_out) release(cudaFree(o->lm_out));
        if (o->lm_part_bad) release(cudaFree(o->lm_part_bad));
        if (o->lm_part_id) release(cudaFree(o->lm_part_id));
        if (o->lm_part_val) release(cudaFree(o->lm_part_val));
        if (o->lm_xn) release(cudaFree(o->lm_xn));
        if (o->lm_output_norm.data) release(cudaFree((void *)o->lm_output_norm.data));
        if (o->lm_head_dev.data) release(cudaFree((void *)o->lm_head_dev.data));
        if (o->scratch) release(cudaFree(o->scratch));
        if (o->norms_dev) release(cudaFree(o->norms_dev));
        if (o->real_layers) {
            uint32_t l, j;
            for (l = o->real_layer_count; l > 0u; --l)
                for (j = 18u; j > 0u; --j) {
                    void *rp = (void *)real_slot(&o->real_layers[l - 1u], j - 1u)->data;
                    if (rp) release(cudaFree(rp));
                }
            free(o->real_layers);
        }
    } else if (o->kind == OBJ_PIN) {
        if (o->data) release(cudaFreeHost(o->data));
    } else {
        if (o->kind == OBJ_BUFFER) {
            if (o->alloc_base) release(cudaFree(o->alloc_base));
        } else if (o->kind == OBJ_POOL) {
            if (o->data) release(cudaFree(o->data));
        } else if (o->kind == OBJ_STREAM && o->stream) {
            release(cudaStreamDestroy(o->stream));
        } else if (o->kind == OBJ_EVENT && o->event) {
            release(cudaEventDestroy(o->event));
        }
    }
    free(o);
    if (first != cudaSuccess) g_quarantined = 1;
    return first;
}

static ArcStatus release_object(Object *o) {
    cudaError_t rc;
    if (!g_quarantined) CUDA_CHECK(cudaSetDevice(o->dev_index));
    rc = free_object(o);
    if (rc != cudaSuccess) return fail_cuda(ARC_DRIVER, "resource release", rc);
    if (g_quarantined) FAIL(ARC_DRIVER, "plugin quarantined after cleanup");
    DONE();
}

static uint64_t used_vram_for_index(int dev_index) {
    uint64_t used = 0;
    Object *o;
    for (o = g_objects; o; o = o->next)
        if (o->dev_index == dev_index &&
            (o->kind == OBJ_BUFFER || o->kind == OBJ_POOL || o->kind == OBJ_STAGE) &&
            o->bytes <= UINT64_MAX - used)
            used += o->bytes;
    return used;
}

static uint64_t available_vram(int dev_index, uint64_t vram_total) {
    uint64_t used = used_vram_for_index(dev_index);
    return used >= vram_total ? 0 : vram_total - used;
}

static Object *new_object(enum ObjKind kind, ArcDevice owner, int dev_index, uint64_t bytes) {
    Object *o = (Object *)calloc(1, sizeof(*o));
    if (!o) return NULL;
    o->kind = kind;
    o->owner = owner;
    o->dev_index = dev_index;
    o->bytes = bytes;
    o->id = g_next_token++;
    if (!o->id) o->id = g_next_token++;
    o->next = g_objects;
    g_objects = o;
    return o;
}

/* ---------------- Device kernels ---------------- */

/* Exact IEEE-754 binary16 (uint16 bits) -> binary32 float; works on sm_75..sm_120
 * without CUDA_FP16 header or half instructions. */
static __device__ __forceinline__ float ikc_fp16_bits_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (uint32_t)(h >> 10) & 0x1Fu;
    uint32_t m = (uint32_t)h & 0x3FFu;
    uint32_t bits;
    if (e == 0u) {
        if (m == 0u) {
            bits = s;
        } else {
            uint32_t e_shift = 113u;
            while ((m & 0x400u) == 0u) { m <<= 1; --e_shift; }
            bits = s | (e_shift << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (e == 31u) {
        bits = s | 0x7F800000u | (m << 13);
        if (m) bits |= 0x00400000u;
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    return __uint_as_float(bits);
}

/* In-place capable across layers via caller ping-pong (input != output).
 * One thread computes one y[r][n] with sequential k-ascending FP32 FMA
 * accumulation: y = sum_k (scale[n, k/32] * qs[n, k]) * x[r, k]. */
static __global__ void ikc_q8_0_planar_gemv_f32_kernel(
    const uint8_t *__restrict__ packed, const float *__restrict__ x,
    float *__restrict__ y, int N, int K, uint32_t row_offset) {
    const int n = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int r = (int)(row_offset + blockIdx.y);
    const int blocks_per_row = K >> 5;
    if (n >= N) return;
    const uint8_t *q_row = packed + (size_t)n * (size_t)K;
    const uint8_t *sc_row = packed + (size_t)N * (size_t)K +
                            (size_t)n * (size_t)blocks_per_row * IKC_Q8_0_PLANAR_SCALE_BYTES;
    const float *x_row = x + (size_t)r * (size_t)K;
    float acc = 0.0f;
    for (int b = 0; b < blocks_per_row; ++b) {
        const uint16_t hb = (uint16_t)((uint16_t)sc_row[2 * b] |
                                      ((uint16_t)sc_row[2 * b + 1] << 8));
        const float scale = ikc_fp16_bits_to_f32(hb);
        const uint8_t *qb = q_row + (b << 5);
        const float *xb = x_row + (b << 5);
        #pragma unroll
        for (int c = 0; c < 32; ++c) {
            const float w = scale * (float)(int8_t)qb[c];
            acc = fmaf(w, xb[c], acc);
        }
    }
    y[(size_t)r * (size_t)N + (size_t)n] = acc;
}

/* Q4_K (block_q4_K, 144 bytes per 256 columns): one thread per output y[r][n],
 * sequential k-ascending FP32 math without FMA contraction so OpenCL/CPU/CUDA
 * agree bit-for-bit on non-FMA FP32 operations. */
static __global__ void ikc_q4_k_forward(
    const uint8_t *__restrict__ packed, const float *__restrict__ x,
    float *__restrict__ y, int N, int K, uint32_t row_offset) {
    const int n = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int r = (int)(row_offset + blockIdx.y);
    if (n >= N) return;
    const uint32_t blocks_per_row = (uint32_t)K / IKC_Q4_K_BLOCK_ELEMS;
    const uint8_t *row_w = packed + (size_t)n * blocks_per_row * IKC_Q4_K_BLOCK_BYTES;
    const float *x_row = x + (size_t)r * (size_t)K;
    float acc = 0.0f;
    for (uint32_t sb = 0; sb < blocks_per_row; ++sb) {
        const uint8_t *blk = row_w + sb * IKC_Q4_K_BLOCK_BYTES;
        const uint16_t dh = (uint16_t)((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        const uint16_t mh = (uint16_t)((uint16_t)blk[2] | ((uint16_t)blk[3] << 8));
        const float d = ikc_fp16_bits_to_f32(dh);
        const float dmin = ikc_fp16_bits_to_f32(mh);
        const uint8_t *sc = blk + 4;
        const uint8_t *qs = blk + 16;
        for (uint32_t g = 0; g < 8u; ++g) {
            uint32_t scale, mn;
            if (g < 4u) {
                scale = sc[g] & 63u;
                mn = sc[g + 4u] & 63u;
            } else {
                scale = (sc[g + 4u] & 15u) | ((sc[g - 4u] >> 6) << 4);
                mn = (sc[g + 4u] >> 4) | ((sc[g] >> 6) << 4);
            }
            const float a = __fmul_rn(d, (float)scale);
            const float b = __fmul_rn(dmin, (float)mn);
            for (uint32_t l = 0; l < 32u; ++l) {
                const uint32_t k = sb * IKC_Q4_K_BLOCK_ELEMS + g * IKC_Q4_K_SUBBLOCK_ELEMS + l;
                const uint32_t q = ((uint32_t)qs[(g / 2u) * 32u + l] >> (4u * (g & 1u))) & 15u;
                const float w = __fsub_rn(__fmul_rn(a, (float)q), b);
                acc = __fadd_rn(acc, __fmul_rn(w, x_row[k]));
            }
        }
    }
    y[(size_t)r * (size_t)N + (size_t)n] = acc;
}

/* Q6_K (block_q6_K, 210 bytes per 256 columns): non-FMA sequential k-ascending
 * FP32 matvec, one thread per output y[row_offset + blockIdx.y][n]. */
static __global__ void ikc_q6_k_matvec(
    const uint8_t *__restrict__ packed, const float *__restrict__ x,
    float *__restrict__ y, int N, int K, uint32_t row_offset) {
    const uint32_t n = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = row_offset + blockIdx.y;
    const uint32_t blocks_per_row = (uint32_t)K / IKC_Q6_K_BLOCK_ELEMS;
    if (n >= (uint32_t)N) return;
    const uint8_t *row_w = packed + (size_t)n * blocks_per_row * IKC_Q6_K_BLOCK_BYTES;
    const float *x_row = x + (size_t)r * (size_t)K;
    float acc = 0.0f;
    for (uint32_t sb = 0; sb < blocks_per_row; ++sb) {
        const uint8_t *blk = row_w + sb * IKC_Q6_K_BLOCK_BYTES;
        const uint16_t dh = (uint16_t)((uint16_t)blk[208] | ((uint16_t)blk[209] << 8));
        const float d = ikc_fp16_bits_to_f32(dh);
        const uint8_t *qh = blk + 128u;
        const int8_t *sc = (const int8_t *)(blk + 192u);
        for (uint32_t j = 0; j < 256u; ++j) {
            uint32_t half_blk = (j >> 7u);
            uint32_t sub = (j >> 5u) & 3u;
            uint32_t l = j & 31u;
            uint32_t is = l >> 4u;
            uint32_t ql_idx = 64u * half_blk + ((sub & 1u) ? (l + 32u) : l);
            uint32_t q6, sc_idx;
            int q, scale;
            float w;
            if (sub == 0u) {
                q6 = ((uint32_t)blk[ql_idx] & 15u) | ((((uint32_t)qh[32u * half_blk + l]) >> 0u) & 3u) << 4u;
                sc_idx = 8u * half_blk + is + 0u;
            } else if (sub == 1u) {
                q6 = ((uint32_t)blk[ql_idx] & 15u) | ((((uint32_t)qh[32u * half_blk + l]) >> 2u) & 3u) << 4u;
                sc_idx = 8u * half_blk + is + 2u;
            } else if (sub == 2u) {
                q6 = ((uint32_t)(blk[ql_idx] >> 4u) & 15u) | ((((uint32_t)qh[32u * half_blk + l]) >> 4u) & 3u) << 4u;
                sc_idx = 8u * half_blk + is + 4u;
            } else {
                q6 = ((uint32_t)(blk[ql_idx] >> 4u) & 15u) | ((((uint32_t)qh[32u * half_blk + l]) >> 6u) & 3u) << 4u;
                sc_idx = 8u * half_blk + is + 6u;
            }
            scale = (int)sc[sc_idx];
            q = (int)q6 - 32;
            w = __fmul_rn(__fmul_rn(d, (float)scale), (float)q);
            acc = __fadd_rn(acc, __fmul_rn(w, x_row[sb * 256u + j]));
        }
    }
    y[(size_t)r * (size_t)N + (size_t)n] = acc;
}

/* Sequential non-FMA FP32 GGML matvecs for IKRW (mode 2). One thread computes
 * y[row_offset + blockIdx.y][n]; input and output buffers are distinct. */
static __global__ void ikc_real_matvec_f32(
    const uint8_t *__restrict__ packed, const float *__restrict__ x,
    float *__restrict__ y, int N, int K, uint32_t row_offset) {
    const uint32_t n = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = row_offset + blockIdx.y;
    if (n >= (uint32_t)N) return;
    const float *row_w = (const float *)packed + (size_t)n * (size_t)K;
    const float *x_row = x + (size_t)r * (size_t)K;
    float acc = 0.0f;
    for (uint32_t k = 0; k < (uint32_t)K; ++k)
        acc = __fadd_rn(acc, __fmul_rn(row_w[k], x_row[k]));
    y[(size_t)r * (size_t)N + (size_t)n] = acc;
}

static __global__ void ikc_real_matvec_f16(
    const uint8_t *__restrict__ packed, const float *__restrict__ x,
    float *__restrict__ y, int N, int K, uint32_t row_offset) {
    const uint32_t n = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = row_offset + blockIdx.y;
    if (n >= (uint32_t)N) return;
    const uint8_t *row_w = packed + (size_t)n * (size_t)K * 2u;
    const float *x_row = x + (size_t)r * (size_t)K;
    float acc = 0.0f;
    for (uint32_t k = 0; k < (uint32_t)K; ++k) {
        uint16_t hb = (uint16_t)((uint16_t)row_w[2u * k] | ((uint16_t)row_w[2u * k + 1u] << 8));
        float w = ikc_fp16_bits_to_f32(hb);
        acc = __fadd_rn(acc, __fmul_rn(w, x_row[k]));
    }
    y[(size_t)r * (size_t)N + (size_t)n] = acc;
}

static __global__ void ikc_real_matvec_q8_0(
    const uint8_t *__restrict__ packed, const float *__restrict__ x,
    float *__restrict__ y, int N, int K, uint32_t row_offset) {
    const uint32_t n = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = row_offset + blockIdx.y;
    if (n >= (uint32_t)N) return;
    const uint32_t blocks_per_row = (uint32_t)K / 32u;
    const uint8_t *row_w = packed + (size_t)n * (size_t)blocks_per_row * 34u;
    const float *x_row = x + (size_t)r * (size_t)K;
    float acc = 0.0f;
    for (uint32_t b = 0; b < blocks_per_row; ++b) {
        const uint8_t *blk = row_w + (size_t)b * 34u;
        uint16_t dh = (uint16_t)((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        const float d = ikc_fp16_bits_to_f32(dh);
        const int8_t *qs = (const int8_t *)(blk + 2u);
        for (uint32_t j = 0; j < 32u; ++j) {
            float w = __fmul_rn(d, (float)qs[j]);
            uint32_t k = b * 32u + j;
            acc = __fadd_rn(acc, __fmul_rn(w, x_row[k]));
        }
    }
    y[(size_t)r * (size_t)N + (size_t)n] = acc;
}

static __global__ void ikc_real_matvec_q5_0(
    const uint8_t *__restrict__ packed, const float *__restrict__ x,
    float *__restrict__ y, int N, int K, uint32_t row_offset) {
    const uint32_t n = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = row_offset + blockIdx.y;
    if (n >= (uint32_t)N) return;
    const uint32_t blocks_per_row = (uint32_t)K / 32u;
    const uint8_t *row_w = packed + (size_t)n * (size_t)blocks_per_row * 22u;
    const float *x_row = x + (size_t)r * (size_t)K;
    float acc = 0.0f;
    for (uint32_t b = 0; b < blocks_per_row; ++b) {
        const uint8_t *blk = row_w + (size_t)b * 22u;
        uint16_t dh = (uint16_t)((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        const float d = ikc_fp16_bits_to_f32(dh);
        const uint32_t qh = (uint32_t)blk[2] | ((uint32_t)blk[3] << 8) |
                            ((uint32_t)blk[4] << 16) | ((uint32_t)blk[5] << 24);
        const uint8_t *qs = blk + 6u;
        for (uint32_t j = 0; j < 16u; ++j) {
            uint32_t xh0 = ((qh >> j) & 1u) << 4;
            float w = __fmul_rn(d, (float)((int)((qs[j] & 15u) | xh0) - 16));
            uint32_t k = b * 32u + j;
            acc = __fadd_rn(acc, __fmul_rn(w, x_row[k]));
        }
        for (uint32_t j = 0; j < 16u; ++j) {
            uint32_t xh1 = ((qh >> (j + 16u)) & 1u) << 4;
            float w = __fmul_rn(d, (float)((int)((qs[j] >> 4u) | xh1) - 16));
            uint32_t k = b * 32u + 16u + j;
            acc = __fadd_rn(acc, __fmul_rn(w, x_row[k]));
        }
    }
    y[(size_t)r * (size_t)N + (size_t)n] = acc;
}

static __global__ void ikc_real_matvec_q5_1(
    const uint8_t *__restrict__ packed, const float *__restrict__ x,
    float *__restrict__ y, int N, int K, uint32_t row_offset) {
    const uint32_t n = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = row_offset + blockIdx.y;
    if (n >= (uint32_t)N) return;
    const uint32_t blocks_per_row = (uint32_t)K / 32u;
    const uint8_t *row_w = packed + (size_t)n * (size_t)blocks_per_row * 24u;
    const float *x_row = x + (size_t)r * (size_t)K;
    float acc = 0.0f;
    for (uint32_t b = 0; b < blocks_per_row; ++b) {
        const uint8_t *blk = row_w + (size_t)b * 24u;
        uint16_t dh = (uint16_t)((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        uint16_t mh = (uint16_t)((uint16_t)blk[2] | ((uint16_t)blk[3] << 8));
        const float d = ikc_fp16_bits_to_f32(dh);
        const float m = ikc_fp16_bits_to_f32(mh);
        const uint32_t qh = (uint32_t)blk[4] | ((uint32_t)blk[5] << 8) |
                            ((uint32_t)blk[6] << 16) | ((uint32_t)blk[7] << 24);
        const uint8_t *qs = blk + 8u;
        for (uint32_t j = 0; j < 16u; ++j) {
            uint32_t xh0 = ((qh >> j) & 1u) << 4;
            float w = __fadd_rn(__fmul_rn(d, (float)((qs[j] & 15u) | xh0)), m);
            uint32_t k = b * 32u + j;
            acc = __fadd_rn(acc, __fmul_rn(w, x_row[k]));
        }
        for (uint32_t j = 0; j < 16u; ++j) {
            uint32_t xh1 = ((qh >> (j + 16u)) & 1u) << 4;
            float w = __fadd_rn(__fmul_rn(d, (float)((qs[j] >> 4u) | xh1)), m);
            uint32_t k = b * 32u + 16u + j;
            acc = __fadd_rn(acc, __fmul_rn(w, x_row[k]));
        }
    }
    y[(size_t)r * (size_t)N + (size_t)n] = acc;
}

static __global__ void ikc_real_add_bias(
    float *__restrict__ buf, const float *__restrict__ bias,
    uint32_t stride, uint32_t rows, uint32_t row_offset) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = row_offset + blockIdx.y;
    size_t off;
    if (c >= stride || r >= rows) return;
    off = (size_t)r * (size_t)stride + (size_t)c;
    buf[off] = __fadd_rn(buf[off], bias[c]);
}

static __global__ void ikc_real_rmsnorm(
    const float *__restrict__ x, const float *__restrict__ w,
    float *__restrict__ out, uint32_t h, uint32_t rows, float eps, uint32_t row_offset) {
    const uint32_t r = row_offset + blockIdx.y;
    size_t base;
    float ms = 0.0f, inv;
    uint32_t k;
    if (r >= rows) return;
    base = (size_t)r * (size_t)h;
    for (k = 0; k < h; ++k) {
        float v = x[base + k];
        ms = __fadd_rn(ms, __fmul_rn(v, v));
    }
    ms = __fdiv_rn(ms, (float)h);
    inv = __fdiv_rn(1.0f, sqrtf(__fadd_rn(ms, eps)));
    for (k = 0; k < h; ++k)
        out[base + k] = __fmul_rn(__fmul_rn(x[base + k], inv), w[k]);
}

/* IEEE-754 binary32 finiteness check via exponent bits (rejects NaN and +-Inf). */
static __device__ __forceinline__ int ikc_lm_nonfinite_f32(float v) {
    return (__float_as_uint(v) & 0x7F800000u) == 0x7F800000u;
}

static __device__ __forceinline__ size_t ikc_lm_row_bytes_dev(uint32_t ggml_type, uint32_t hidden) {
    switch (ggml_type) {
    case IKC_GGML_TYPE_F32:   return (size_t)hidden * 4u;
    case IKC_GGML_TYPE_F16:   return (size_t)hidden * 2u;
    case IKC_GGML_TYPE_Q5_0:  return (size_t)(hidden / 32u) * 22u;
    case IKC_GGML_TYPE_Q5_1:  return (size_t)(hidden / 32u) * 24u;
    case IKC_GGML_TYPE_Q8_0:  return (size_t)(hidden / 32u) * 34u;
    case IKC_GGML_TYPE_Q4_K:  return (size_t)(hidden / 256u) * 144u;
    case IKC_GGML_TYPE_Q6_K:  return (size_t)(hidden / 256u) * 210u;
    default:                  return 0u;
    }
}

/* Non-FMA dequantization of a single GGML weight element at column k. */
static __device__ __forceinline__ float ikc_lm_elem_dev(
    const uint8_t *row_w, uint32_t ggml_type, uint32_t k) {
    switch (ggml_type) {
    case IKC_GGML_TYPE_F32:
        return ((const float *)row_w)[k];
    case IKC_GGML_TYPE_F16: {
        uint16_t hb = (uint16_t)((uint16_t)row_w[2u * k] | ((uint16_t)row_w[2u * k + 1u] << 8));
        return ikc_fp16_bits_to_f32(hb);
    }
    case IKC_GGML_TYPE_Q8_0: {
        const uint8_t *blk = row_w + (size_t)(k / 32u) * 34u;
        float d = ikc_fp16_bits_to_f32((uint16_t)((uint16_t)blk[0] | ((uint16_t)blk[1] << 8)));
        const int8_t *qs = (const int8_t *)(blk + 2u);
        return __fmul_rn(d, (float)qs[k % 32u]);
    }
    case IKC_GGML_TYPE_Q5_0: {
        const uint8_t *blk = row_w + (size_t)(k / 32u) * 22u;
        const uint32_t j = k % 32u;
        float d = ikc_fp16_bits_to_f32((uint16_t)((uint16_t)blk[0] | ((uint16_t)blk[1] << 8)));
        const uint32_t qh = (uint32_t)blk[2] | ((uint32_t)blk[3] << 8) |
                            ((uint32_t)blk[4] << 16) | ((uint32_t)blk[5] << 24);
        const uint8_t *qs = blk + 6u;
        uint32_t q;
        if (j < 16u) q = (uint32_t)(qs[j] & 15u) | (((qh >> j) & 1u) << 4);
        else q = (uint32_t)(qs[j - 16u] >> 4u) | (((qh >> (j)) & 1u) << 4);
        return __fmul_rn(d, (float)((int)q - 16));
    }
    case IKC_GGML_TYPE_Q5_1: {
        const uint8_t *blk = row_w + (size_t)(k / 32u) * 24u;
        const uint32_t j = k % 32u;
        float d = ikc_fp16_bits_to_f32((uint16_t)((uint16_t)blk[0] | ((uint16_t)blk[1] << 8)));
        float m = ikc_fp16_bits_to_f32((uint16_t)((uint16_t)blk[2] | ((uint16_t)blk[3] << 8)));
        const uint32_t qh = (uint32_t)blk[4] | ((uint32_t)blk[5] << 8) |
                            ((uint32_t)blk[6] << 16) | ((uint32_t)blk[7] << 24);
        const uint8_t *qs = blk + 8u;
        uint32_t q;
        if (j < 16u) q = (uint32_t)(qs[j] & 15u) | (((qh >> j) & 1u) << 4);
        else q = (uint32_t)(qs[j - 16u] >> 4u) | (((qh >> (j)) & 1u) << 4);
        return __fadd_rn(__fmul_rn(d, (float)q), m);
    }
    case IKC_GGML_TYPE_Q4_K: {
        const uint8_t *blk = row_w + (size_t)(k / 256u) * 144u;
        const uint32_t c = k % 256u, g = c / 32u, l = c % 32u;
        const uint8_t *sc = blk + 4u;
        const uint8_t *qs = blk + 16u;
        float d = ikc_fp16_bits_to_f32((uint16_t)((uint16_t)blk[0] | ((uint16_t)blk[1] << 8)));
        float dmin = ikc_fp16_bits_to_f32((uint16_t)((uint16_t)blk[2] | ((uint16_t)blk[3] << 8)));
        uint32_t scale, mn, q;
        float af, bf;
        if (g < 4u) {
            scale = sc[g] & 63u;
            mn = sc[g + 4u] & 63u;
        } else {
            scale = (sc[g + 4u] & 15u) | ((sc[g - 4u] >> 6) << 4);
            mn = (sc[g + 4u] >> 4) | ((sc[g] >> 6) << 4);
        }
        q = ((uint32_t)qs[(g / 2u) * 32u + l] >> (4u * (g & 1u))) & 15u;
        af = __fmul_rn(d, (float)scale);
        bf = __fmul_rn(dmin, (float)mn);
        return __fsub_rn(__fmul_rn(af, (float)q), bf);
    }
    case IKC_GGML_TYPE_Q6_K: {
        const uint8_t *blk = row_w + (size_t)(k / 256u) * 210u;
        const uint32_t j = k % 256u;
        uint32_t hb_part = j >> 7u, sub = (j >> 5u) & 3u, l = j & 31u, is = l >> 4u;
        uint32_t ql_idx = 64u * hb_part + ((sub & 1u) ? (l + 32u) : l);
        uint32_t q6, sc_idx;
        int q, scale;
        float d = ikc_fp16_bits_to_f32((uint16_t)((uint16_t)blk[208] | ((uint16_t)blk[209] << 8)));
        const uint8_t *qh = blk + 128u;
        const int8_t *sc = (const int8_t *)(blk + 192u);
        if (sub == 0u) {
            q6 = ((uint32_t)blk[ql_idx] & 15u) | ((((uint32_t)qh[32u * hb_part + l]) >> 0u) & 3u) << 4u;
            sc_idx = 8u * hb_part + is + 0u;
        } else if (sub == 1u) {
            q6 = ((uint32_t)blk[ql_idx] & 15u) | ((((uint32_t)qh[32u * hb_part + l]) >> 2u) & 3u) << 4u;
            sc_idx = 8u * hb_part + is + 2u;
        } else if (sub == 2u) {
            q6 = ((uint32_t)(blk[ql_idx] >> 4u) & 15u) | ((((uint32_t)qh[32u * hb_part + l]) >> 4u) & 3u) << 4u;
            sc_idx = 8u * hb_part + is + 4u;
        } else {
            q6 = ((uint32_t)(blk[ql_idx] >> 4u) & 15u) | ((((uint32_t)qh[32u * hb_part + l]) >> 6u) & 3u) << 4u;
            sc_idx = 8u * hb_part + is + 6u;
        }
        scale = (int)sc[sc_idx];
        q = (int)q6 - 32;
        return __fmul_rn(__fmul_rn(d, (float)scale), (float)q);
    }
    default:
        return 0.0f;
    }
}

/* Final-row RMSNorm over hidden elements with non-finite detection.
 * 1 block x 256 threads; all __syncthreads() are reached uniformly. */
static __global__ void ikc_lm_rmsnorm_kernel(
    const float *__restrict__ x_last, const float *__restrict__ norm_w,
    float *__restrict__ xn, uint32_t *bad_flag, uint32_t hidden, float eps) {
    __shared__ float s_ms[256];
    __shared__ uint32_t s_bad[256];
    __shared__ float s_inv;
    const uint32_t t = threadIdx.x;
    float ms = 0.0f;
    uint32_t bad = 0u, k;
    for (k = t; k < hidden; k += 256u) {
        const float xv = x_last[k], wv = norm_w[k];
        if (ikc_lm_nonfinite_f32(xv) || ikc_lm_nonfinite_f32(wv)) bad = 1u;
        ms = __fadd_rn(ms, __fmul_rn(xv, xv));
    }
    if (ikc_lm_nonfinite_f32(ms)) bad = 1u;
    s_ms[t] = ms;
    s_bad[t] = bad;
    __syncthreads();
    for (uint32_t stride = 128u; stride > 0u; stride >>= 1u) {
        if (t < stride) {
            s_ms[t] = __fadd_rn(s_ms[t], s_ms[t + stride]);
            s_bad[t] |= s_bad[t + stride];
        }
        __syncthreads();
    }
    if (t == 0u) {
        const float sum = s_ms[0];
        const float mean = __fdiv_rn(sum, (float)hidden);
        const float denom = __fadd_rn(mean, eps);
        const float inv = __fdiv_rn(1.0f, sqrtf(denom));
        uint32_t rb = s_bad[0];
        if (ikc_lm_nonfinite_f32(sum) || ikc_lm_nonfinite_f32(mean) ||
            ikc_lm_nonfinite_f32(denom) || ikc_lm_nonfinite_f32(inv) || !(inv > 0.0f))
            rb = 1u;
        s_inv = inv;
        *bad_flag = rb;
    }
    __syncthreads();
    for (k = t; k < hidden; k += 256u) {
        const float xv = x_last[k], wv = norm_w[k];
        const float y = __fmul_rn(__fmul_rn(xv, s_inv), wv);
        xn[k] = y;
        if (ikc_lm_nonfinite_f32(xv) || ikc_lm_nonfinite_f32(wv) || ikc_lm_nonfinite_f32(y))
            atomicOr(bad_flag, 1u);
    }
}

/* G blocks x 64 threads cooperative partial argmax over vocab_size rows.
 * Block b scans rows b, b+G, ...; threadIdx.x == 0 tracks (best_v, best_i,
 * local_bad) with lowest vocab id on ties. */
static __global__ void ikc_lm_argmax_kernel(
    const uint8_t *__restrict__ lm_head_w, const float *__restrict__ xn,
    uint32_t ggml_type, uint32_t vocab_size, uint32_t hidden,
    float *__restrict__ part_val, uint32_t *__restrict__ part_id,
    uint32_t *__restrict__ part_bad) {
    __shared__ float s_part[64];
    __shared__ uint32_t s_bad[64];
    const uint32_t t = threadIdx.x;
    const size_t row_b = ikc_lm_row_bytes_dev(ggml_type, hidden);
    float best_v = __uint_as_float(0xFF800000u); /* -inf */
    uint32_t best_i = UINT32_MAX, local_bad = 0u, v;
    for (v = blockIdx.x; v < vocab_size; v += gridDim.x) {
        const uint8_t *row_w = lm_head_w + (size_t)v * row_b;
        float acc = 0.0f;
        uint32_t tbad = 0u, k;
        for (k = t; k < hidden; k += 64u) {
            const float w = ikc_lm_elem_dev(row_w, ggml_type, k);
            const float x = xn[k];
            if (ikc_lm_nonfinite_f32(w) || ikc_lm_nonfinite_f32(x)) tbad = 1u;
            acc = __fadd_rn(acc, __fmul_rn(w, x));
            if (ikc_lm_nonfinite_f32(acc)) tbad = 1u;
        }
        s_part[t] = acc;
        s_bad[t] = tbad;
        __syncthreads();
        if (t == 0u) {
            float row_sum = 0.0f;
            uint32_t row_bad = 0u, j;
            for (j = 0u; j < 64u; ++j) {
                row_sum = __fadd_rn(row_sum, s_part[j]);
                row_bad |= s_bad[j];
            }
            if (row_bad || ikc_lm_nonfinite_f32(row_sum)) local_bad = 1u;
            if (row_sum > best_v || (row_sum == best_v && v < best_i)) {
                best_v = row_sum;
                best_i = v;
            }
        }
        __syncthreads();
    }
    if (t == 0u) {
        part_val[blockIdx.x] = best_v;
        part_id[blockIdx.x] = (best_i == UINT32_MAX) ? 0u : best_i;
        part_bad[blockIdx.x] = local_bad;
    }
}

/* Single-thread merge of G partials with lowest id on tie and bad_flag OR. */
static __global__ void ikc_lm_reduce_final_kernel(
    const float *__restrict__ part_val, const uint32_t *__restrict__ part_id,
    const uint32_t *__restrict__ part_bad, uint32_t g_count,
    uint32_t *__restrict__ out_id, float *__restrict__ out_val,
    uint32_t *__restrict__ out_bad) {
    float best_v;
    uint32_t best_i, bad, g;
    if (g_count == 0u) {
        *out_id = 0u;
        *out_val = 0.0f;
        *out_bad = 1u;
        return;
    }
    best_v = part_val[0];
    best_i = part_id[0];
    bad = (*out_bad != 0u || part_bad[0] != 0u || ikc_lm_nonfinite_f32(best_v)) ? 1u : 0u;
    for (g = 1u; g < g_count; ++g) {
        const float pv = part_val[g];
        if (part_bad[g] || ikc_lm_nonfinite_f32(pv)) bad = 1u;
        if (pv > best_v || (pv == best_v && part_id[g] < best_i)) {
            best_v = pv;
            best_i = part_id[g];
        }
    }
    *out_id = best_i;
    *out_val = best_v;
    *out_bad = bad;
}

/* Per-head RMSNorm in place over heads*head_dim elements of each row. */
static __global__ void ikc_real_qk_norm(
    float *__restrict__ buf, const float *__restrict__ w, uint32_t stride,
    uint32_t head_dim, uint32_t heads, uint32_t rows, float eps, uint32_t row_offset) {
    const uint32_t head = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = row_offset + blockIdx.y;
    size_t base;
    float ms = 0.0f, inv;
    uint32_t k;
    if (head >= heads || r >= rows) return;
    base = (size_t)r * (size_t)stride + (size_t)head * (size_t)head_dim;
    for (k = 0; k < head_dim; ++k) {
        float v = buf[base + k];
        ms = __fadd_rn(ms, __fmul_rn(v, v));
    }
    ms = __fdiv_rn(ms, (float)head_dim);
    inv = __fdiv_rn(1.0f, sqrtf(__fadd_rn(ms, eps)));
    for (k = 0; k < head_dim; ++k)
        buf[base + k] = __fmul_rn(__fmul_rn(buf[base + k], inv), w[k]);
}

static __global__ void ikc_real_rope(
    float *__restrict__ buf, uint32_t stride, uint32_t heads,
    uint32_t head_dim, uint32_t rows, uint64_t position, float theta, uint32_t neox) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t pairs_per_row = heads * (head_dim / 2u);
    uint32_t r, rem, hd2, i, head;
    size_t off, off2;
    float freq, ang, cs, sn, q0, q1;
    if (idx >= (uint64_t)rows * pairs_per_row) return;
    r = (uint32_t)(idx / pairs_per_row);
    rem = (uint32_t)(idx % pairs_per_row);
    hd2 = head_dim / 2u;
    i = rem % hd2;
    head = rem / hd2;
    off = (size_t)r * (size_t)stride + (size_t)head * (size_t)head_dim +
          (neox ? (size_t)i : (size_t)(2u * i));
    off2 = neox ? off + (size_t)hd2 : off + 1u;
    freq = __fdiv_rn(1.0f, powf(theta, __fdiv_rn((float)(2u * i), (float)head_dim)));
    ang = __fmul_rn((float)(position + (uint64_t)r), freq);
    cs = cosf(ang); sn = sinf(ang);
    q0 = buf[off]; q1 = buf[off2];
    buf[off] = __fsub_rn(__fmul_rn(q0, cs), __fmul_rn(q1, sn));
    buf[off2] = __fadd_rn(__fmul_rn(q0, sn), __fmul_rn(q1, cs));
}

/* Non-FMA sequential dot-product helpers shared by IKRW v4 expert matvecs. */
static __device__ __forceinline__ float ikc_real_dot_f32(
    const uint8_t *row_w, const float *x_row, uint32_t K) {
    const float *w = (const float *)row_w;
    float acc = 0.0f;
    for (uint32_t k = 0; k < K; ++k)
        acc = __fadd_rn(acc, __fmul_rn(w[k], x_row[k]));
    return acc;
}

static __device__ __forceinline__ float ikc_real_dot_f16(
    const uint8_t *row_w, const float *x_row, uint32_t K) {
    float acc = 0.0f;
    for (uint32_t k = 0; k < K; ++k) {
        uint16_t hb = (uint16_t)((uint16_t)row_w[2u * k] | ((uint16_t)row_w[2u * k + 1u] << 8));
        float w = ikc_fp16_bits_to_f32(hb);
        acc = __fadd_rn(acc, __fmul_rn(w, x_row[k]));
    }
    return acc;
}

static __device__ __forceinline__ float ikc_real_dot_q8_0(
    const uint8_t *row_w, const float *x_row, uint32_t K) {
    const uint32_t blocks_per_row = K / 32u;
    float acc = 0.0f;
    for (uint32_t b = 0; b < blocks_per_row; ++b) {
        const uint8_t *blk = row_w + (size_t)b * 34u;
        uint16_t dh = (uint16_t)((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        const float d = ikc_fp16_bits_to_f32(dh);
        const int8_t *qs = (const int8_t *)(blk + 2u);
        for (uint32_t j = 0; j < 32u; ++j) {
            float w = __fmul_rn(d, (float)qs[j]);
            uint32_t k = b * 32u + j;
            acc = __fadd_rn(acc, __fmul_rn(w, x_row[k]));
        }
    }
    return acc;
}

static __device__ __forceinline__ float ikc_real_dot_q5_0(
    const uint8_t *row_w, const float *x_row, uint32_t K) {
    const uint32_t blocks_per_row = K / 32u;
    float acc = 0.0f;
    for (uint32_t b = 0; b < blocks_per_row; ++b) {
        const uint8_t *blk = row_w + (size_t)b * 22u;
        uint16_t dh = (uint16_t)((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        const float d = ikc_fp16_bits_to_f32(dh);
        const uint32_t qh = (uint32_t)blk[2] | ((uint32_t)blk[3] << 8) |
                            ((uint32_t)blk[4] << 16) | ((uint32_t)blk[5] << 24);
        const uint8_t *qs = blk + 6u;
        for (uint32_t j = 0; j < 16u; ++j) {
            uint32_t xh0 = ((qh >> j) & 1u) << 4;
            float w = __fmul_rn(d, (float)((int)((qs[j] & 15u) | xh0) - 16));
            uint32_t k = b * 32u + j;
            acc = __fadd_rn(acc, __fmul_rn(w, x_row[k]));
        }
        for (uint32_t j = 0; j < 16u; ++j) {
            uint32_t xh1 = ((qh >> (j + 16u)) & 1u) << 4;
            float w = __fmul_rn(d, (float)((int)((qs[j] >> 4u) | xh1) - 16));
            uint32_t k = b * 32u + 16u + j;
            acc = __fadd_rn(acc, __fmul_rn(w, x_row[k]));
        }
    }
    return acc;
}

static __device__ __forceinline__ float ikc_real_dot_q5_1(
    const uint8_t *row_w, const float *x_row, uint32_t K) {
    const uint32_t blocks_per_row = K / 32u;
    float acc = 0.0f;
    for (uint32_t b = 0; b < blocks_per_row; ++b) {
        const uint8_t *blk = row_w + (size_t)b * 24u;
        uint16_t dh = (uint16_t)((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        uint16_t mh = (uint16_t)((uint16_t)blk[2] | ((uint16_t)blk[3] << 8));
        const float d = ikc_fp16_bits_to_f32(dh);
        const float m = ikc_fp16_bits_to_f32(mh);
        const uint32_t qh = (uint32_t)blk[4] | ((uint32_t)blk[5] << 8) |
                            ((uint32_t)blk[6] << 16) | ((uint32_t)blk[7] << 24);
        const uint8_t *qs = blk + 8u;
        for (uint32_t j = 0; j < 16u; ++j) {
            uint32_t xh0 = ((qh >> j) & 1u) << 4;
            float w = __fadd_rn(__fmul_rn(d, (float)((qs[j] & 15u) | xh0)), m);
            uint32_t k = b * 32u + j;
            acc = __fadd_rn(acc, __fmul_rn(w, x_row[k]));
        }
        for (uint32_t j = 0; j < 16u; ++j) {
            uint32_t xh1 = ((qh >> (j + 16u)) & 1u) << 4;
            float w = __fadd_rn(__fmul_rn(d, (float)((qs[j] >> 4u) | xh1)), m);
            uint32_t k = b * 32u + 16u + j;
            acc = __fadd_rn(acc, __fmul_rn(w, x_row[k]));
        }
    }
    return acc;
}

static __device__ __forceinline__ float ikc_real_dot_q4_k(
    const uint8_t *row_w, const float *x_row, uint32_t K) {
    const uint32_t blocks_per_row = K / IKC_Q4_K_BLOCK_ELEMS;
    float acc = 0.0f;
    for (uint32_t sb = 0; sb < blocks_per_row; ++sb) {
        const uint8_t *blk = row_w + (size_t)sb * IKC_Q4_K_BLOCK_BYTES;
        const uint16_t dh = (uint16_t)((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        const uint16_t mh = (uint16_t)((uint16_t)blk[2] | ((uint16_t)blk[3] << 8));
        const float d = ikc_fp16_bits_to_f32(dh);
        const float dmin = ikc_fp16_bits_to_f32(mh);
        const uint8_t *sc = blk + 4;
        const uint8_t *qs = blk + 16;
        for (uint32_t g = 0; g < 8u; ++g) {
            uint32_t scale, mn;
            if (g < 4u) {
                scale = sc[g] & 63u;
                mn = sc[g + 4u] & 63u;
            } else {
                scale = (sc[g + 4u] & 15u) | ((sc[g - 4u] >> 6) << 4);
                mn = (sc[g + 4u] >> 4) | ((sc[g] >> 6) << 4);
            }
            const float a = __fmul_rn(d, (float)scale);
            const float b = __fmul_rn(dmin, (float)mn);
            for (uint32_t l = 0; l < 32u; ++l) {
                const uint32_t k = sb * IKC_Q4_K_BLOCK_ELEMS + g * IKC_Q4_K_SUBBLOCK_ELEMS + l;
                const uint32_t q = ((uint32_t)qs[(g / 2u) * 32u + l] >> (4u * (g & 1u))) & 15u;
                const float w = __fsub_rn(__fmul_rn(a, (float)q), b);
                acc = __fadd_rn(acc, __fmul_rn(w, x_row[k]));
            }
        }
    }
    return acc;
}

static __device__ __forceinline__ float ikc_real_dot_q6_k(
    const uint8_t *row_w, const float *x_row, uint32_t K) {
    const uint32_t blocks_per_row = K / IKC_Q6_K_BLOCK_ELEMS;
    float acc = 0.0f;
    for (uint32_t sb = 0; sb < blocks_per_row; ++sb) {
        const uint8_t *blk = row_w + (size_t)sb * IKC_Q6_K_BLOCK_BYTES;
        const uint16_t dh = (uint16_t)((uint16_t)blk[208] | ((uint16_t)blk[209] << 8));
        const float d = ikc_fp16_bits_to_f32(dh);
        const uint8_t *qh = blk + 128u;
        const int8_t *sc = (const int8_t *)(blk + 192u);
        for (uint32_t j = 0; j < 256u; ++j) {
            uint32_t half_blk = (j >> 7u);
            uint32_t sub = (j >> 5u) & 3u;
            uint32_t l = j & 31u;
            uint32_t is = l >> 4u;
            uint32_t ql_idx = 64u * half_blk + ((sub & 1u) ? (l + 32u) : l);
            uint32_t q6, sc_idx;
            int q, scale;
            float w;
            if (sub == 0u) {
                q6 = ((uint32_t)blk[ql_idx] & 15u) | ((((uint32_t)qh[32u * half_blk + l]) >> 0u) & 3u) << 4u;
                sc_idx = 8u * half_blk + is + 0u;
            } else if (sub == 1u) {
                q6 = ((uint32_t)blk[ql_idx] & 15u) | ((((uint32_t)qh[32u * half_blk + l]) >> 2u) & 3u) << 4u;
                sc_idx = 8u * half_blk + is + 2u;
            } else if (sub == 2u) {
                q6 = ((uint32_t)(blk[ql_idx] >> 4u) & 15u) | ((((uint32_t)qh[32u * half_blk + l]) >> 4u) & 3u) << 4u;
                sc_idx = 8u * half_blk + is + 4u;
            } else {
                q6 = ((uint32_t)(blk[ql_idx] >> 4u) & 15u) | ((((uint32_t)qh[32u * half_blk + l]) >> 6u) & 3u) << 4u;
                sc_idx = 8u * half_blk + is + 6u;
            }
            scale = (int)sc[sc_idx];
            q = (int)q6 - 32;
            w = __fmul_rn(__fmul_rn(d, (float)scale), (float)q);
            acc = __fadd_rn(acc, __fmul_rn(w, x_row[sb * 256u + j]));
        }
    }
    return acc;
}

/* Expert-indexed IKRW v4 matvecs: row r reads expert sel_id[r*top_k + slot_j]
 * from packed_all at 64-bit byte stride expert_bytes. */
static __global__ void ikc_real_moe_matvec_f32(
    const uint8_t *__restrict__ packed_all, const float *__restrict__ x,
    float *__restrict__ y, const uint32_t *__restrict__ sel_id,
    uint32_t top_k, uint32_t slot_j, int N, int K,
    uint64_t expert_bytes, uint32_t row_offset) {
    const uint32_t n = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = row_offset + blockIdx.y;
    uint32_t e;
    const uint8_t *exp_base;
    if (n >= (uint32_t)N) return;
    e = sel_id[(size_t)r * (size_t)top_k + (size_t)slot_j];
    exp_base = packed_all + (size_t)e * (size_t)expert_bytes;
    y[(size_t)r * (size_t)N + (size_t)n] =
        ikc_real_dot_f32(exp_base + (size_t)n * (size_t)K * 4u, x + (size_t)r * (size_t)K, (uint32_t)K);
}

static __global__ void ikc_real_moe_matvec_f16(
    const uint8_t *__restrict__ packed_all, const float *__restrict__ x,
    float *__restrict__ y, const uint32_t *__restrict__ sel_id,
    uint32_t top_k, uint32_t slot_j, int N, int K,
    uint64_t expert_bytes, uint32_t row_offset) {
    const uint32_t n = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = row_offset + blockIdx.y;
    uint32_t e;
    const uint8_t *exp_base;
    if (n >= (uint32_t)N) return;
    e = sel_id[(size_t)r * (size_t)top_k + (size_t)slot_j];
    exp_base = packed_all + (size_t)e * (size_t)expert_bytes;
    y[(size_t)r * (size_t)N + (size_t)n] =
        ikc_real_dot_f16(exp_base + (size_t)n * (size_t)K * 2u, x + (size_t)r * (size_t)K, (uint32_t)K);
}

static __global__ void ikc_real_moe_matvec_q5_0(
    const uint8_t *__restrict__ packed_all, const float *__restrict__ x,
    float *__restrict__ y, const uint32_t *__restrict__ sel_id,
    uint32_t top_k, uint32_t slot_j, int N, int K,
    uint64_t expert_bytes, uint32_t row_offset) {
    const uint32_t n = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = row_offset + blockIdx.y;
    uint32_t e;
    const uint8_t *exp_base;
    if (n >= (uint32_t)N) return;
    e = sel_id[(size_t)r * (size_t)top_k + (size_t)slot_j];
    exp_base = packed_all + (size_t)e * (size_t)expert_bytes;
    y[(size_t)r * (size_t)N + (size_t)n] =
        ikc_real_dot_q5_0(exp_base + (size_t)n * (size_t)(K / 32u) * 22u, x + (size_t)r * (size_t)K, (uint32_t)K);
}

static __global__ void ikc_real_moe_matvec_q5_1(
    const uint8_t *__restrict__ packed_all, const float *__restrict__ x,
    float *__restrict__ y, const uint32_t *__restrict__ sel_id,
    uint32_t top_k, uint32_t slot_j, int N, int K,
    uint64_t expert_bytes, uint32_t row_offset) {
    const uint32_t n = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = row_offset + blockIdx.y;
    uint32_t e;
    const uint8_t *exp_base;
    if (n >= (uint32_t)N) return;
    e = sel_id[(size_t)r * (size_t)top_k + (size_t)slot_j];
    exp_base = packed_all + (size_t)e * (size_t)expert_bytes;
    y[(size_t)r * (size_t)N + (size_t)n] =
        ikc_real_dot_q5_1(exp_base + (size_t)n * (size_t)(K / 32u) * 24u, x + (size_t)r * (size_t)K, (uint32_t)K);
}

static __global__ void ikc_real_moe_matvec_q8_0(
    const uint8_t *__restrict__ packed_all, const float *__restrict__ x,
    float *__restrict__ y, const uint32_t *__restrict__ sel_id,
    uint32_t top_k, uint32_t slot_j, int N, int K,
    uint64_t expert_bytes, uint32_t row_offset) {
    const uint32_t n = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = row_offset + blockIdx.y;
    uint32_t e;
    const uint8_t *exp_base;
    if (n >= (uint32_t)N) return;
    e = sel_id[(size_t)r * (size_t)top_k + (size_t)slot_j];
    exp_base = packed_all + (size_t)e * (size_t)expert_bytes;
    y[(size_t)r * (size_t)N + (size_t)n] =
        ikc_real_dot_q8_0(exp_base + (size_t)n * (size_t)(K / 32u) * 34u, x + (size_t)r * (size_t)K, (uint32_t)K);
}

static __global__ void ikc_real_moe_matvec_q4_k(
    const uint8_t *__restrict__ packed_all, const float *__restrict__ x,
    float *__restrict__ y, const uint32_t *__restrict__ sel_id,
    uint32_t top_k, uint32_t slot_j, int N, int K,
    uint64_t expert_bytes, uint32_t row_offset) {
    const uint32_t n = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = row_offset + blockIdx.y;
    uint32_t e;
    const uint8_t *exp_base;
    if (n >= (uint32_t)N) return;
    e = sel_id[(size_t)r * (size_t)top_k + (size_t)slot_j];
    exp_base = packed_all + (size_t)e * (size_t)expert_bytes;
    y[(size_t)r * (size_t)N + (size_t)n] =
        ikc_real_dot_q4_k(exp_base + (size_t)n * (size_t)(K / IKC_Q4_K_BLOCK_ELEMS) * IKC_Q4_K_BLOCK_BYTES,
                          x + (size_t)r * (size_t)K, (uint32_t)K);
}

static __global__ void ikc_real_moe_matvec_q6_k(
    const uint8_t *__restrict__ packed_all, const float *__restrict__ x,
    float *__restrict__ y, const uint32_t *__restrict__ sel_id,
    uint32_t top_k, uint32_t slot_j, int N, int K,
    uint64_t expert_bytes, uint32_t row_offset) {
    const uint32_t n = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = row_offset + blockIdx.y;
    uint32_t e;
    const uint8_t *exp_base;
    if (n >= (uint32_t)N) return;
    e = sel_id[(size_t)r * (size_t)top_k + (size_t)slot_j];
    exp_base = packed_all + (size_t)e * (size_t)expert_bytes;
    y[(size_t)r * (size_t)N + (size_t)n] =
        ikc_real_dot_q6_k(exp_base + (size_t)n * (size_t)(K / IKC_Q6_K_BLOCK_ELEMS) * IKC_Q6_K_BLOCK_BYTES,
                          x + (size_t)r * (size_t)K, (uint32_t)K);
}

/* IKRW v4 MoE router + top-K: 1 block (256 threads) per row. Thread t < E
 * computes expert t logit sequentially into s_log[t]; thread 0 computes stable
 * FP32 softmax, lowest-ID top-K via uint8_t used[256] with strict '>', and
 * optional renormalization. Nonfinite values write sel_id=0, sel_w=NaN. */
static __global__ void ikc_real_moe_router_topk(
    const float *__restrict__ x, const float *__restrict__ router_w,
    uint32_t *__restrict__ sel_id, float *__restrict__ sel_w,
    uint32_t hidden, uint32_t n_experts, uint32_t top_k, uint32_t flags) {
    __shared__ float s_log[256];
    const uint32_t t = threadIdx.x;
    const size_t r = (size_t)blockIdx.x;
    if (t < n_experts && n_experts <= 256u) {
        const float *w_row = router_w + (size_t)t * (size_t)hidden;
        const float *x_row = x + r * (size_t)hidden;
        float acc = 0.0f;
        for (uint32_t k = 0; k < hidden; ++k)
            acc = __fadd_rn(acc, __fmul_rn(w_row[k], x_row[k]));
        s_log[t] = acc;
    }
    __syncthreads();
    if (t == 0u) {
        float prob[16], best_p;
        uint32_t ids[16], e, j;
        uint8_t used[256];
        uint32_t bad = 0u;
        const uint32_t k_out = (top_k >= 1u && top_k <= 16u) ? top_k : 0u;
        float m_max = -__uint_as_float(0x7F800000u), denom = 0.0f, wsum = 0.0f;
        for (e = 0u; e < 256u; ++e) used[e] = 0u;
        if (top_k < 1u || top_k > 16u || n_experts < 2u || n_experts > 256u || top_k > n_experts)
            bad = 1u;
        if (!bad) {
            for (e = 0u; e < n_experts; ++e) {
                const float v = s_log[e];
                if (ikc_lm_nonfinite_f32(v)) bad = 1u;
                if (v > m_max) m_max = v;
            }
            if (!bad) {
                for (e = 0u; e < n_experts; ++e) {
                    const float ex = expf(__fsub_rn(s_log[e], m_max));
                    if (ikc_lm_nonfinite_f32(ex)) bad = 1u;
                    s_log[e] = ex;
                    denom = __fadd_rn(denom, ex);
                }
                if (ikc_lm_nonfinite_f32(denom) || !(denom > 0.0f)) bad = 1u;
            }
            if (!bad) {
                for (e = 0u; e < n_experts; ++e)
                    s_log[e] = __fdiv_rn(s_log[e], denom);
                for (j = 0u; j < top_k; ++j) {
                    int best = -1;
                    best_p = 0.0f;
                    for (e = 0u; e < n_experts; ++e) {
                        if (used[e]) continue;
                        if (best < 0 || s_log[e] > best_p) {
                            best = (int)e;
                            best_p = s_log[e];
                        }
                    }
                    if (best < 0 || ikc_lm_nonfinite_f32(best_p)) { bad = 1u; break; }
                    used[(uint32_t)best] = 1u;
                    ids[j] = (uint32_t)best;
                    prob[j] = best_p;
                    wsum = __fadd_rn(wsum, best_p);
                }
            }
            if (!bad && (flags & IKC_REAL_FLAG_MOE_RENORM_TOPK)) {
                if (ikc_lm_nonfinite_f32(wsum) || !(wsum > 0.0f)) bad = 1u;
                for (j = 0u; !bad && j < top_k; ++j) {
                    prob[j] = __fdiv_rn(prob[j], wsum);
                    if (ikc_lm_nonfinite_f32(prob[j])) bad = 1u;
                }
            }
        }
        for (j = 0u; j < k_out; ++j) {
            if (bad) {
                sel_id[r * top_k + j] = 0u;
                sel_w[r * top_k + j] = __uint_as_float(0x7FC00000u);
            } else {
                sel_id[r * top_k + j] = ids[j];
                sel_w[r * top_k + j] = prob[j];
            }
        }
    }
}

static __device__ __forceinline__ uint16_t dev_to_bf16_rne(float f) {
    uint32_t u = __float_as_uint(f);
    if (((u >> 23) & 255u) == 255u && (u & 0x7FFFFFu) != 0u)
        return (uint16_t)((u >> 16) | 0x0040u);
    u = u + 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

static __device__ __forceinline__ uint16_t dev_to_fp16_rne(float f) {
    uint32_t u = __float_as_uint(f), sign = (u >> 16) & 0x8000u, ebits = (u >> 23) & 255u;
    uint32_t mant = u & 0x7FFFFFu, full, sig, rem;
    int e;
    if (ebits == 255u) {
        if (mant == 0u) return (uint16_t)(sign | 0x7C00u);
        return (uint16_t)(sign | 0x7C00u | (mant >> 13) | 0x0200u);
    }
    if (ebits == 0u) return (uint16_t)sign;
    e = (int)ebits - 127;
    if (e > 15) return (uint16_t)(sign | 0x7C00u);
    full = 0x800000u | mant;
    if (e >= -14) {
        sig = full >> 13;
        rem = full & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (sig & 1u))) sig += 1u;
        if (sig >= 2048u) { sig = 1024u; e += 1; }
        if (e > 15) return (uint16_t)(sign | 0x7C00u);
        return (uint16_t)(sign | ((uint32_t)(e + 15) << 10) | (sig & 0x3FFu));
    }
    if (e < -25) return (uint16_t)sign;
    {
        uint32_t shift = (uint32_t)(-e - 1), half_v;
        sig = full >> shift;
        rem = full & ((1u << shift) - 1u);
        half_v = 1u << (shift - 1u);
        if (rem > half_v || (rem == half_v && (sig & 1u))) sig += 1u;
        return (uint16_t)(sign | sig);
    }
}

static __device__ __forceinline__ float dev_bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}

static __device__ __forceinline__ float dev_kval(const uint16_t *kv, size_t idx, uint32_t is_fp16) {
    return is_fp16 ? ikc_fp16_bits_to_f32(kv[idx]) : dev_bf16_to_f32(kv[idx]);
}

static __global__ void ikc_tf_rmsnorm_kernel(
    const float *__restrict__ x, const float *__restrict__ w,
    float *__restrict__ out, uint32_t h, uint32_t rows) {
    uint64_t r = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t k;
    float ms = 0.0f, inv;
    if (r >= rows) return;
    for (k = 0; k < h; ++k) {
        float v = x[r * h + k];
        ms = __fadd_rn(ms, __fmul_rn(v, v));
    }
    ms = __fdiv_rn(ms, (float)h);
    inv = __fdiv_rn(1.0f, sqrtf(__fadd_rn(ms, IKC_TF_RMS_EPS)));
    for (k = 0; k < h; ++k)
        out[r * h + k] = __fmul_rn(__fmul_rn(x[r * h + k], inv), w[k]);
}

static __global__ void ikc_tf_rope_kernel(
    float *__restrict__ buf, uint32_t stride, uint32_t heads,
    uint32_t head_dim, uint32_t rows, uint64_t position) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t pairs_per_row = heads * (head_dim / 2u);
    uint32_t r, rem, half_hd, i, head;
    size_t off;
    float freq, ang, cs, sn, q0, q1;
    if (idx >= (uint64_t)rows * pairs_per_row) return;
    r = (uint32_t)(idx / pairs_per_row);
    rem = (uint32_t)(idx % pairs_per_row);
    half_hd = head_dim / 2u;
    i = rem % half_hd;
    head = rem / half_hd;
    off = (size_t)r * (size_t)stride + (size_t)head * (size_t)head_dim + (size_t)(2u * i);
    freq = __fdiv_rn(1.0f, powf(IKC_TF_ROPE_THETA, (float)(2u * i) / (float)head_dim));
    ang = __fmul_rn((float)(position + (uint64_t)r), freq);
    cs = cosf(ang); sn = sinf(ang);
    q0 = buf[off]; q1 = buf[off + 1u];
    buf[off] = __fsub_rn(__fmul_rn(q0, cs), __fmul_rn(q1, sn));
    buf[off + 1u] = __fadd_rn(__fmul_rn(q0, sn), __fmul_rn(q1, cs));
}

static __global__ void ikc_tf_kv_store_kernel(
    const float *__restrict__ k, const float *__restrict__ v,
    uint16_t *__restrict__ pool, uint32_t kv_dim, uint32_t rows,
    uint32_t kv_tokens, uint64_t position, uint32_t slot,
    uint64_t layer_off, uint64_t k_total_elems, uint32_t is_fp16) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t tok;
    uint32_t r;
    float kf, vf;
    if (idx >= (uint64_t)rows * kv_dim) return;
    r = (uint32_t)(idx / kv_dim);
    tok = layer_off + ((uint64_t)slot * kv_tokens + position + r) * (uint64_t)kv_dim + (idx % kv_dim);
    if (tok >= k_total_elems) return;
    kf = k[idx]; vf = v[idx];
    pool[tok] = is_fp16 ? dev_to_fp16_rne(kf) : dev_to_bf16_rne(kf);
    pool[k_total_elems + tok] = is_fp16 ? dev_to_fp16_rne(vf) : dev_to_bf16_rne(vf);
}

static __global__ void ikc_tf_gqa_kernel(
    const float *__restrict__ q, const uint16_t *__restrict__ kv,
    float *__restrict__ attn, uint32_t h, uint32_t head_dim, uint32_t kv_heads,
    uint32_t rows, uint64_t position, uint32_t slot, uint32_t kv_tokens,
    uint32_t kv_dim, uint64_t layer_off, uint64_t k_total_elems, uint32_t is_fp16) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t n_heads = h / head_dim, r, head, kvh, j;
    uint32_t gqa_group;
    uint64_t max_t, t;
    float acc[512], m, l_sum, scale;
    if (idx >= (uint64_t)rows * n_heads) return;
    r = (uint32_t)(idx / n_heads); head = (uint32_t)(idx % n_heads);
    gqa_group = n_heads / kv_heads;
    kvh = head / gqa_group;
    max_t = position + (uint64_t)r;
    scale = __fdiv_rn(1.0f, sqrtf((float)head_dim));
    for (j = 0; j < 512u; ++j) acc[j] = 0.0f;
    m = -__uint_as_float(0x7F800000u); l_sum = 0.0f;
    for (t = 0; t <= max_t; ++t) {
        size_t off = (size_t)(layer_off + ((uint64_t)slot * kv_tokens + t) * (uint64_t)kv_dim +
                              (uint64_t)kvh * (uint64_t)head_dim);
        float dot = 0.0f, score, m_new, alpha, beta;
        for (j = 0; j < head_dim; ++j)
            dot = __fadd_rn(dot, __fmul_rn(q[(size_t)r * h + (size_t)head * head_dim + j],
                                           dev_kval(kv, off + j, is_fp16)));
        score = __fmul_rn(dot, scale);
        m_new = score > m ? score : m;
        alpha = (t == 0u) ? 0.0f : expf(__fsub_rn(m, m_new));
        beta = expf(__fsub_rn(score, m_new));
        for (j = 0; j < head_dim; ++j)
            acc[j] = __fadd_rn(__fmul_rn(acc[j], alpha),
                               __fmul_rn(beta, dev_kval(kv, off + (size_t)k_total_elems + j, is_fp16)));
        l_sum = __fadd_rn(__fmul_rn(l_sum, alpha), beta);
        m = m_new;
    }
    for (j = 0; j < head_dim; ++j) attn[idx * head_dim + j] = __fdiv_rn(acc[j], l_sum);
}

static __global__ void ikc_tf_swiglu_kernel(
    float *__restrict__ gate, const float *__restrict__ up, uint64_t count) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    float g;
    if (i >= count) return;
    g = gate[i];
    gate[i] = __fmul_rn(__fdiv_rn(g, __fadd_rn(1.0f, expf(-g))), up[i]);
}

static __global__ void ikc_tf_residual_kernel(
    float *__restrict__ x, const float *__restrict__ delta, uint64_t count) {
    uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    x[i] = __fadd_rn(x[i], delta[i]);
}

/* IKME mode 3 router + top-K: 1 block (64 threads) per row. Lane t < E computes
 * the expert t dot product sequentially into s_log[t]; thread 0 computes stable
 * FP32 softmax, lowest-ID top-K via uint64_t used with strict '>', and optional
 * renormalization. Nonfinite logits/denom/wsum write sel_id=0, sel_w=NaN. */
static __global__ void ikc_moe_router_topk_kernel(
    const float *__restrict__ x, const float *__restrict__ router_w,
    uint32_t *__restrict__ sel_id, float *__restrict__ sel_w,
    uint32_t hidden, uint32_t n_experts, uint32_t top_k, uint32_t flags) {
    __shared__ float s_log[64];
    const uint32_t t = threadIdx.x;
    const size_t r = (size_t)blockIdx.x;
    if (t < n_experts) {
        const float *w_row = router_w + (size_t)t * (size_t)hidden;
        const float *x_row = x + r * (size_t)hidden;
        float acc = 0.0f;
        for (uint32_t k = 0; k < hidden; ++k)
            acc = __fadd_rn(acc, __fmul_rn(w_row[k], x_row[k]));
        s_log[t] = acc;
    }
    __syncthreads();
    if (t == 0u && top_k > 0u && top_k <= IKC_MOE_MAX_TOPK && n_experts <= 64u) {
        float prob[IKC_MOE_MAX_TOPK] = {0}, best_p;
        uint32_t ids[IKC_MOE_MAX_TOPK] = {0}, bad = 0u, e, j;
        float m_max = -__uint_as_float(0x7F800000u), denom = 0.0f, wsum = 0.0f;
        uint64_t used = 0u;
        for (e = 0u; e < n_experts; ++e) {
            const float v = s_log[e];
            if (ikc_lm_nonfinite_f32(v)) bad = 1u;
            if (v > m_max) m_max = v;
        }
        for (e = 0u; e < n_experts; ++e) {
            const float ex = expf(__fsub_rn(s_log[e], m_max));
            if (ikc_lm_nonfinite_f32(ex)) bad = 1u;
            s_log[e] = ex;
            denom = __fadd_rn(denom, ex);
        }
        if (ikc_lm_nonfinite_f32(denom) || !(denom > 0.0f)) bad = 1u;
        for (e = 0u; e < n_experts; ++e)
            s_log[e] = __fdiv_rn(s_log[e], denom);
        for (j = 0u; j < top_k; ++j) {
            int best = -1;
            best_p = 0.0f;
            for (e = 0u; e < n_experts; ++e) {
                if ((used >> e) & UINT64_C(1)) continue;
                if (best < 0 || s_log[e] > best_p) {
                    best = (int)e;
                    best_p = s_log[e];
                }
            }
            if (best < 0) { bad = 1u; best = 0; best_p = 0.0f; }
            if (ikc_lm_nonfinite_f32(best_p)) bad = 1u;
            used |= (UINT64_C(1) << (uint32_t)best);
            ids[j] = (uint32_t)best;
            prob[j] = best_p;
            wsum = __fadd_rn(wsum, best_p);
        }
        if (ikc_lm_nonfinite_f32(wsum) || !(wsum > 0.0f)) bad = 1u;
        if ((flags & IKC_MOE_FLAG_RENORM_TOPK) && !bad) {
            for (j = 0u; j < top_k; ++j) {
                prob[j] = __fdiv_rn(prob[j], wsum);
                if (ikc_lm_nonfinite_f32(prob[j])) bad = 1u;
            }
        }
        for (j = 0u; j < top_k; ++j) {
            if (bad) {
                sel_id[r * top_k + j] = 0u;
                sel_w[r * top_k + j] = __uint_as_float(0x7FC00000u); /* quiet NaN */
            } else {
                sel_id[r * top_k + j] = ids[j];
                sel_w[r * top_k + j] = prob[j];
            }
        }
    }
}

/* IKME mode 3 expert-indexed Q4_K matvec: row r uses expert e = sel_id[r*top_k + slot_j]
 * in packed_all (stride expert_bytes), producing y[r*N + n] for n in [0, N). */
static __global__ void ikc_moe_matvec_q4_k_kernel(
    const uint8_t *__restrict__ packed_all, const float *__restrict__ x,
    float *__restrict__ y, const uint32_t *__restrict__ sel_id,
    uint32_t top_k, uint32_t slot_j, uint32_t N, uint32_t K,
    size_t expert_bytes, uint32_t row_offset) {
    const uint32_t n = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = row_offset + blockIdx.y;
    uint32_t e, blocks_per_row;
    const uint8_t *row_w;
    const float *x_row;
    float acc = 0.0f;
    if (n >= N) return;
    e = sel_id[(size_t)r * top_k + slot_j];
    blocks_per_row = K / IKC_Q4_K_BLOCK_ELEMS;
    row_w = packed_all + (size_t)e * expert_bytes +
            (size_t)n * blocks_per_row * IKC_Q4_K_BLOCK_BYTES;
    x_row = x + (size_t)r * (size_t)K;
    for (uint32_t sb = 0; sb < blocks_per_row; ++sb) {
        const uint8_t *blk = row_w + sb * IKC_Q4_K_BLOCK_BYTES;
        const uint16_t dh = (uint16_t)((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
        const uint16_t mh = (uint16_t)((uint16_t)blk[2] | ((uint16_t)blk[3] << 8));
        const float d = ikc_fp16_bits_to_f32(dh);
        const float dmin = ikc_fp16_bits_to_f32(mh);
        const uint8_t *sc = blk + 4;
        const uint8_t *qs = blk + 16;
        for (uint32_t g = 0; g < 8u; ++g) {
            uint32_t scale, mn;
            if (g < 4u) {
                scale = sc[g] & 63u;
                mn = sc[g + 4u] & 63u;
            } else {
                scale = (sc[g + 4u] & 15u) | ((sc[g - 4u] >> 6) << 4);
                mn = (sc[g + 4u] >> 4) | ((sc[g] >> 6) << 4);
            }
            const float a = __fmul_rn(d, (float)scale);
            const float b = __fmul_rn(dmin, (float)mn);
            for (uint32_t l = 0; l < 32u; ++l) {
                const uint32_t k = sb * IKC_Q4_K_BLOCK_ELEMS + g * IKC_Q4_K_SUBBLOCK_ELEMS + l;
                const uint32_t q = ((uint32_t)qs[(g / 2u) * 32u + l] >> (4u * (g & 1u))) & 15u;
                const float w = __fsub_rn(__fmul_rn(a, (float)q), b);
                acc = __fadd_rn(acc, __fmul_rn(w, x_row[k]));
            }
        }
    }
    y[(size_t)r * (size_t)N + (size_t)n] = acc;
}

/* IKME mode 3 expert-indexed Q6_K matvec (same indexing as Q4_K variant). */
static __global__ void ikc_moe_matvec_q6_k_kernel(
    const uint8_t *__restrict__ packed_all, const float *__restrict__ x,
    float *__restrict__ y, const uint32_t *__restrict__ sel_id,
    uint32_t top_k, uint32_t slot_j, uint32_t N, uint32_t K,
    size_t expert_bytes, uint32_t row_offset) {
    const uint32_t n = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t r = row_offset + blockIdx.y;
    uint32_t e, blocks_per_row;
    const uint8_t *row_w;
    const float *x_row;
    float acc = 0.0f;
    if (n >= N) return;
    e = sel_id[(size_t)r * top_k + slot_j];
    blocks_per_row = K / IKC_Q6_K_BLOCK_ELEMS;
    row_w = packed_all + (size_t)e * expert_bytes +
            (size_t)n * blocks_per_row * IKC_Q6_K_BLOCK_BYTES;
    x_row = x + (size_t)r * (size_t)K;
    for (uint32_t sb = 0; sb < blocks_per_row; ++sb) {
        const uint8_t *blk = row_w + sb * IKC_Q6_K_BLOCK_BYTES;
        const uint16_t dh = (uint16_t)((uint16_t)blk[208] | ((uint16_t)blk[209] << 8));
        const float d = ikc_fp16_bits_to_f32(dh);
        const uint8_t *qh = blk + 128u;
        const int8_t *sc = (const int8_t *)(blk + 192u);
        for (uint32_t j = 0; j < 256u; ++j) {
            uint32_t half_blk = (j >> 7u);
            uint32_t sub = (j >> 5u) & 3u;
            uint32_t l = j & 31u;
            uint32_t is = l >> 4u;
            uint32_t ql_idx = 64u * half_blk + ((sub & 1u) ? (l + 32u) : l);
            uint32_t q6, sc_idx;
            int q, scale;
            float w;
            if (sub == 0u) {
                q6 = ((uint32_t)blk[ql_idx] & 15u) | ((((uint32_t)qh[32u * half_blk + l]) >> 0u) & 3u) << 4u;
                sc_idx = 8u * half_blk + is + 0u;
            } else if (sub == 1u) {
                q6 = ((uint32_t)blk[ql_idx] & 15u) | ((((uint32_t)qh[32u * half_blk + l]) >> 2u) & 3u) << 4u;
                sc_idx = 8u * half_blk + is + 2u;
            } else if (sub == 2u) {
                q6 = ((uint32_t)(blk[ql_idx] >> 4u) & 15u) | ((((uint32_t)qh[32u * half_blk + l]) >> 4u) & 3u) << 4u;
                sc_idx = 8u * half_blk + is + 4u;
            } else {
                q6 = ((uint32_t)(blk[ql_idx] >> 4u) & 15u) | ((((uint32_t)qh[32u * half_blk + l]) >> 6u) & 3u) << 4u;
                sc_idx = 8u * half_blk + is + 6u;
            }
            scale = (int)sc[sc_idx];
            q = (int)q6 - 32;
            w = __fmul_rn(__fmul_rn(d, (float)scale), (float)q);
            acc = __fadd_rn(acc, __fmul_rn(w, x_row[sb * 256u + j]));
        }
    }
    y[(size_t)r * (size_t)N + (size_t)n] = acc;
}

/* IKME mode 3 weighted expert residual: x[r*H + c] += sel_w[r*top_k + slot_j] * down[r*H + c]. */
static __global__ void ikc_moe_weighted_add_kernel(
    float *__restrict__ x, const float *__restrict__ down,
    const float *__restrict__ sel_w, uint32_t top_k, uint32_t slot_j,
    uint32_t H, uint32_t rows) {
    const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t r;
    float w;
    if (idx >= (uint64_t)rows * H) return;
    r = (uint32_t)(idx / H);
    w = sel_w[(size_t)r * top_k + slot_j];
    x[idx] = __fadd_rn(x[idx], __fmul_rn(w, down[idx]));
}

/* Deterministic 16-bit K/V observations in the exact layout and XOR pattern of
 * ref_ikc_cpu_plugin.c (half of pool bytes is K region in element indexing). */
static __global__ void ikc_kv_observe_f32_kernel(
    uint16_t *__restrict__ kv, const float *__restrict__ x,
    uint64_t pool_bytes, uint64_t row_elems, uint64_t layer_off,
    uint64_t slot, uint64_t kv_tokens, uint64_t position,
    uint32_t rows, uint32_t hidden, uint32_t local_layer) {
    const uint64_t total = (uint64_t)rows * row_elems;
    const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t k_total_elems = pool_bytes / 4u;
    uint64_t t, q, tok_base;
    float xv;
    uint16_t raw_f, kval, vval;
    if (idx >= total) return;
    t = idx / row_elems;
    q = idx % row_elems;
    tok_base = layer_off + ((slot * kv_tokens + position + t) * row_elems);
    if (tok_base + q >= k_total_elems) return;
    xv = x[(size_t)t * hidden + (size_t)(q % hidden)];
    raw_f = (uint16_t)(__float_as_uint(xv) & 0xFFFFu);
    kval = (uint16_t)(raw_f ^ (uint16_t)(0xA500u + local_layer * 131u + (uint32_t)q * 7u));
    vval = (uint16_t)(raw_f ^ (uint16_t)(0x5A3Cu + (uint32_t)position + (uint32_t)t + (uint32_t)q * 13u));
    kv[tok_base + q] = kval;
    kv[k_total_elems + tok_base + q] = vval;
}

#if defined(IKC_PLUGIN_ENABLE_XETILE16_Q4K)
/* Integration wrapper for examples/ikc/cuda/xetile16_q4_k_gemv.cu.
 * Launch config required by the reference kernel: block multiple of 16. */
static cudaError_t launch_xetile16_q4k_gemv(const uint32_t *w_tiled_dw, const float *x,
                                           float *y, int32_t N, int32_t K,
                                           cudaStream_t stream) {
    const uint32_t block = 32u;
    const uint32_t grid = ((uint32_t)N + block - 1u) / block;
    ikc_xetile16_q4_k_gemv_f32<<<grid, block, 0, stream>>>(w_tiled_dw, x, y, N, K);
    return cudaGetLastError();
}
#endif

/* ---------------- Host weight generation & validation (byte-identical to ref) ---------------- */

static uint64_t mix64(uint64_t x) {
    x += UINT64_C(0x9E3779B97F4A7C15);
    x = (x ^ (x >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94D049BB133111EB);
    return x ^ (x >> 31);
}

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
    if (!ikc_q8_0_planar_shape_valid(n, k) || hidden > IKC_CUDA_MAX_HIDDEN) return NULL;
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

static const uint32_t TF_MAT_ROLES_CU[IKC_TF_M_COUNT] = {
    IKC_TF_ROLE_WQ, IKC_TF_ROLE_WK, IKC_TF_ROLE_WV, IKC_TF_ROLE_WO,
    IKC_TF_ROLE_WGATE, IKC_TF_ROLE_WUP, IKC_TF_ROLE_WDOWN
};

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
    memcpy(&m, d->weight_manifest, sizeof(m)); /* unaligned-safe */
    if (m.struct_size != sizeof(m) || m.magic != IKC_CUDA_MANIFEST_MAGIC) return 0;
    if (!ikc_tf_decode_reserved(m.reserved, &layout, &mode)) return 0;
    *seed_out = m.seed;
    *layout_out = layout;
    *mode_out = mode;
    return 1;
}

static int real_norm_valid(const IkcRealTensorDesc *t, uint32_t hidden) {
    if (!t || t->ggml_type != IKC_GGML_TYPE_F32 || t->reserved != 0u || !t->data ||
        t->bytes != (uint64_t)hidden * (uint64_t)sizeof(float))
        return 0;
    return (t->rows == 1u && t->cols == hidden) || (t->rows == hidden && t->cols == 1u);
}

static int real_layer_valid(const IkcRealLayerDesc *L, const IkcRealWeightManifest *m, uint32_t kv_dim) {
    const uint32_t H = m->hidden, hd = m->head_dim, efd = m->expert_ffn_dim;
    const uint32_t q_dim = (uint32_t)((uint64_t)m->n_heads * (uint64_t)hd);
    if (!q_dim) return 0;
    if (!real_norm_valid(&L->attn_norm, H) ||
        !ikc_real_tensor_valid(&L->wq, q_dim, H, 0) ||
        !ikc_real_opt_bias_valid(&L->bq, q_dim) ||
        !ikc_real_tensor_valid(&L->wk, kv_dim, H, 0) ||
        !ikc_real_opt_bias_valid(&L->bk, kv_dim) ||
        !ikc_real_tensor_valid(&L->wv, kv_dim, H, 0) ||
        !ikc_real_opt_bias_valid(&L->bv, kv_dim) ||
        !ikc_real_tensor_valid(&L->wo, H, q_dim, 0) ||
        !real_norm_valid(&L->ffn_norm, H) ||
        !ikc_real_opt_norm_valid(&L->attn_q_norm, hd) ||
        !ikc_real_opt_norm_valid(&L->attn_k_norm, hd))
        return 0;
    if (m->n_experts == 0u) {
        return ikc_real_tensor_valid(&L->w_gate, m->ffn_dim, H, 0) &&
               ikc_real_tensor_valid(&L->w_up, m->ffn_dim, H, 0) &&
               ikc_real_tensor_valid(&L->w_down, H, m->ffn_dim, 0) &&
               ikc_real_tensor_absent(&L->ffn_router) &&
               ikc_real_tensor_absent(&L->ffn_gate_exps) &&
               ikc_real_tensor_absent(&L->ffn_up_exps) &&
               ikc_real_tensor_absent(&L->ffn_down_exps);
    }
    return ikc_real_tensor_absent(&L->w_gate) &&
           ikc_real_tensor_absent(&L->w_up) &&
           ikc_real_tensor_absent(&L->w_down) &&
           ikc_real_tensor_valid(&L->ffn_router, m->n_experts, H, 1) &&
           ikc_real_moe_tensor_valid(&L->ffn_gate_exps, m->n_experts, efd, H) &&
           ikc_real_moe_tensor_valid(&L->ffn_up_exps, m->n_experts, efd, H) &&
           ikc_real_moe_tensor_valid(&L->ffn_down_exps, m->n_experts, H, efd);
}

static int real_layer_host_ranges_valid(const IkcRealLayerDesc *L) {
    unsigned j;
    for (j = 0; j < 18u; ++j) {
        const IkcRealTensorDesc *t = real_slot((IkcRealLayerDesc *)L, j);
        if (t->data && !valid_host_range(t->data, t->bytes)) return 0;
    }
    return 1;
}

static int layout_hidden_valid(uint32_t layout, uint32_t hidden) {
    if (layout == IKC_REAL_LAYOUT_TAG) return hidden > 0u && hidden <= IKC_CUDA_MAX_HIDDEN;
    if (layout == ARCANE_IKC_LAYOUT_Q4_K_PACKED)
        return ikc_q4_k_shape_valid(1u, hidden);
    if (layout == ARCANE_IKC_LAYOUT_Q6_K_PACKED)
        return ikc_q6_k_shape_valid(1u, hidden);
    return hidden != 0u && hidden % IKC_Q8_0_PLANAR_K_MULTIPLE == 0u && hidden <= IKC_CUDA_MAX_HIDDEN;
}

static int mode_shape_valid(uint32_t layout, uint32_t mode, const ArcStageDesc *d) {
    if (mode == IKC_STAGE_MODE_REAL_TF)
        return layout == IKC_REAL_LAYOUT_TAG && layout_hidden_valid(layout, d->hidden);
    if (mode == IKC_STAGE_MODE_MOE_TF)
        return (layout == IKC_MOE_LAYOUT_Q4_K || layout == IKC_MOE_LAYOUT_Q6_K) &&
               ikc_tf_shape_valid(d->hidden, d->kv_heads, d->head_dim, d->kv_dtype);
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

static int valid_kv_desc(const ArcStageDesc *d, uint64_t *bytes_out, int is_real) {
    uint64_t factors[7], bytes = 1;
    size_t i;
    *bytes_out = 0;
    if (!d || d->struct_size != sizeof(*d)) return 0;
    if (!(d->layer_begin < d->layer_end) || !d->hidden || d->hidden > IKC_CUDA_MAX_HIDDEN ||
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
        if (factors[i] && bytes > IKC_CUDA_MAX_KV_POOL_BYTES / factors[i]) return 0;
        bytes *= factors[i];
    }
    *bytes_out = bytes;
    return 1;
}

/* ---------------- Identity, device info & capabilities ---------------- */

static int cache_device_strings(uint32_t index) {
    cudaDeviceProp prop;
    char bdf[64];
    int drv = 0;
    if (index >= IKC_CUDA_MAX_DEVICES) return 0;
    if (cudaGetDeviceProperties(&prop, (int)index) != cudaSuccess) return 0;
    if (cudaDeviceGetPCIBusId(bdf, (int)sizeof(bdf), (int)index) != cudaSuccess) return 0;
    cudaDriverGetVersion(&drv);
    snprintf(g_dev_name[index], sizeof(g_dev_name[index]), "%s", prop.name);
    snprintf(g_dev_bdf[index], sizeof(g_dev_bdf[index]), "%s", bdf);
    snprintf(g_dev_driver[index], sizeof(g_dev_driver[index]), "cuda-driver-%d", drv);
    g_dev_info_cached[index] = 1;
    return 1;
}

static ArcStatus probe(uint32_t *count) {
    int n = 0;
    cudaError_t rc;
    LOCK();
    REQUIRE(count);
    rc = cudaGetDeviceCount(&n);
    if (rc == cudaErrorNoDevice) {
        *count = 0;
        DONE();
    }
    if (rc != cudaSuccess) return fail_cuda(ARC_DRIVER, "cudaGetDeviceCount", rc);
    if (n < 0) n = 0;
    if ((uint32_t)n > IKC_CUDA_MAX_DEVICES) FAIL(ARC_DRIVER, "too many CUDA devices");
    *count = (uint32_t)n;
    DONE();
}

static ArcStatus device_info(uint32_t index, ArcDeviceInfo *out) {
    cudaDeviceProp prop;
    int count = 0;
    uint64_t bw_gbps;
    LOCK();
    REQUIRE(out && out->struct_size == sizeof(*out));
    if (index >= IKC_CUDA_MAX_DEVICES ||
        cudaGetDeviceCount(&count) != cudaSuccess || index >= (uint32_t)(count < 0 ? 0 : count))
        FAIL(ARC_INVALID, "device index out of range");
    if (!g_dev_info_cached[index] && !cache_device_strings(index))
        FAIL(ARC_DRIVER, "failed to read CUDA device properties or PCI BDF");
    if (cudaGetDeviceProperties(&prop, (int)index) != cudaSuccess)
        FAIL(ARC_DRIVER, "cudaGetDeviceProperties failed");
    /* memoryClockRate is kHz; DDR doubles data rate: GB/s = clk_kHz * bus_bits / 4e6 */
    bw_gbps = (uint64_t)((double)prop.memoryClockRate * (double)prop.memoryBusWidth / 4.0e6);
    out->device_index = index;
    out->name = g_dev_name[index];
    out->pci_bdf = g_dev_bdf[index];
    out->driver_version = g_dev_driver[index];
    out->backend_version = IKC_CUDA_BACKEND_VERSION;
    out->vram_total = (uint64_t)prop.totalGlobalMem;
    out->vram_free = available_vram((int)index, out->vram_total);
    out->vram_bandwidth_gbps = bw_gbps ? bw_gbps : 600u;
    out->capability_flags = IKC_CUDA_CAPS;
    DONE();
}

/* ---------------- Device lifecycle ---------------- */

static ArcStatus open_device(uint32_t index, ArcDevice *out) {
    cudaDeviceProp prop;
    Object *o;
    int count = 0;
    LOCK();
    REQUIRE(out);
    if (index >= IKC_CUDA_MAX_DEVICES ||
        cudaGetDeviceCount(&count) != cudaSuccess || index >= (uint32_t)(count < 0 ? 0 : count))
        FAIL(ARC_INVALID, "device index out of range");
    CUDA_CHECK(cudaSetDevice((int)index));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, (int)index));
    if (!g_dev_info_cached[index] && !cache_device_strings(index))
        FAIL(ARC_DRIVER, "failed to cache CUDA device identity strings");
    o = new_object(OBJ_DEVICE, 0, (int)index, 0);
    if (!o) FAIL(ARC_OOM, "device handle allocation failed");
    o->vram_total = (uint64_t)prop.totalGlobalMem;
    *out = o->id;
    DONE();
}

static ArcStatus close_device(ArcDevice dev) {
    Object *o, *c;
    cudaError_t rc;
    LOCK();
    if (g_quarantined) FAIL(ARC_DRIVER, "plugin quarantined");
    o = lookup(dev, OBJ_DEVICE);
    REQUIRE(o);
    for (c = g_objects; c; c = c->next)
        if (c->owner == dev) FAIL(ARC_INVALID, "device still has live child handles");
    rc = free_object(o);
    if (rc != cudaSuccess) return fail_cuda(ARC_DRIVER, "device cleanup release", rc);
    DONE();
}

static ArcStatus mem_info(ArcDevice dev, uint64_t *total, uint64_t *free_bytes) {
    Object *o;
    LOCK();
    o = lookup(dev, OBJ_DEVICE);
    REQUIRE(o && total && free_bytes);
    *total = o->vram_total;
    *free_bytes = available_vram(o->dev_index, o->vram_total);
    DONE();
}

/* ---------------- Memory & pinned host memory ---------------- */

static ArcStatus allocate(ArcDevice dev, uint64_t bytes, uint64_t alignment, ArcBuffer *out) {
    Object *owner, *o;
    uint64_t alloc_bytes, align, addr, base_addr;
    void *base = NULL, *aligned = NULL;
    LOCK();
    owner = lookup(dev, OBJ_DEVICE);
    REQUIRE(owner && out && bytes > 0);
    REQUIRE(!alignment || !(alignment & (alignment - 1)));
    if (alignment > (UINT64_C(1) << 30)) FAIL(ARC_INVALID, "alignment exceeds 1 GiB");
    if (bytes > owner->vram_total || bytes > available_vram(owner->dev_index, owner->vram_total))
        FAIL(ARC_OOM, "device VRAM exhausted or request exceeds total VRAM");
    align = alignment < 256u ? 256u : alignment; /* cudaMalloc guarantees >= 256-byte alignment */
    alloc_bytes = bytes + align;
    if (alloc_bytes < bytes || alloc_bytes > SIZE_MAX)
        FAIL(ARC_OOM, "buffer size overflow");
    CUDA_CHECK(cudaSetDevice(owner->dev_index));
    {
        cudaError_t rc = cudaMalloc(&base, (size_t)alloc_bytes);
        if (rc != cudaSuccess) return fail_cuda(status_for_cuda(rc), "cudaMalloc", rc);
    }
    base_addr = (uint64_t)(uintptr_t)base;
    addr = (base_addr + (align - 1u)) & ~(align - 1u);
    aligned = (void *)(uintptr_t)addr;
    if (cudaMemset(aligned, 0, (size_t)bytes) != cudaSuccess) {
        cudaFree(base);
        FAIL(ARC_DRIVER, "cudaMemset failed");
    }
    o = new_object(OBJ_BUFFER, dev, owner->dev_index, bytes);
    if (!o) {
        cudaFree(base);
        FAIL(ARC_OOM, "buffer handle allocation failed");
    }
    o->data = aligned;
    o->alloc_base = base;
    *out = o->id;
    DONE();
}

static ArcStatus deallocate(ArcDevice dev, ArcBuffer buf) {
    Object *o;
    LOCK();
    o = lookup(buf, OBJ_BUFFER);
    REQUIRE(o && o->owner == dev);
    return release_object(o);
}

static ArcStatus pin_alloc(ArcDevice dev, uint64_t bytes, void **out) {
    Object *owner, *o;
    void *ptr = NULL;
    LOCK();
    owner = lookup(dev, OBJ_DEVICE);
    REQUIRE(owner && out && bytes > 0);
    if (bytes > (uint64_t)PTRDIFF_MAX) FAIL(ARC_OOM, "pin size exceeds host address space");
    CUDA_CHECK(cudaSetDevice(owner->dev_index));
    {
        cudaError_t rc = cudaMallocHost(&ptr, (size_t)bytes);
        if (rc != cudaSuccess) return fail_cuda(status_for_cuda(rc), "cudaMallocHost", rc);
    }
    memset(ptr, 0, (size_t)bytes);
    o = new_object(OBJ_PIN, dev, owner->dev_index, bytes);
    if (!o) { cudaFreeHost(ptr); FAIL(ARC_OOM, "pin handle allocation failed"); }
    o->data = ptr;
    *out = ptr;
    DONE();
}

static ArcStatus pin_free(ArcDevice dev, void *ptr) {
    Object *o;
    LOCK();
    REQUIRE(ptr != NULL);
    for (o = g_objects; o; o = o->next)
        if (o->kind == OBJ_PIN && o->owner == dev && o->data == ptr) {
            return release_object(o);
        }
    FAIL(ARC_INVALID, "pointer is not an owned pinned allocation base");
}

/* ---------------- Streams & events ---------------- */

static ArcStatus stream_create(ArcDevice dev, ArcStream *out) {
    Object *owner, *o;
    cudaStream_t stream = NULL;
    LOCK();
    owner = lookup(dev, OBJ_DEVICE);
    REQUIRE(owner && out);
    CUDA_CHECK(cudaSetDevice(owner->dev_index));
    CUDA_CHECK(cudaStreamCreate(&stream));
    o = new_object(OBJ_STREAM, dev, owner->dev_index, 0);
    if (!o) { cudaStreamDestroy(stream); FAIL(ARC_OOM, "stream handle allocation failed"); }
    o->stream = stream;
    *out = o->id;
    DONE();
}

static ArcStatus event_create(ArcDevice dev, ArcEvent *out) {
    Object *owner, *o;
    cudaEvent_t event = NULL;
    LOCK();
    owner = lookup(dev, OBJ_DEVICE);
    REQUIRE(owner && out);
    CUDA_CHECK(cudaSetDevice(owner->dev_index));
    CUDA_CHECK(cudaEventCreate(&event));
    o = new_object(OBJ_EVENT, dev, owner->dev_index, 0);
    if (!o) { cudaEventDestroy(event); FAIL(ARC_OOM, "event handle allocation failed"); }
    o->event = event;
    o->recorded = 0;
    *out = o->id;
    DONE();
}

static ArcStatus destroy_simple(uint64_t id, enum ObjKind kind) {
    Object *o, *c;
    LOCK();
    if (g_quarantined) FAIL(ARC_DRIVER, "plugin quarantined");
    o = lookup(id, kind);
    REQUIRE(o);
    if (kind == OBJ_POOL)
        for (c = g_objects; c; c = c->next)
            if (c->kind == OBJ_STAGE && c->pool == id)
                FAIL(ARC_INVALID, "KV pool still borrowed by a stage");
    return release_object(o);
}

static ArcStatus stream_destroy(ArcStream s) { return destroy_simple(s, OBJ_STREAM); }
static ArcStatus event_destroy(ArcEvent e) { return destroy_simple(e, OBJ_EVENT); }
static ArcStatus pool_destroy(ArcKvPool p) { return destroy_simple(p, OBJ_POOL); }

static ArcStatus event_record(ArcStream stream, ArcEvent event) {
    Object *s, *e;
    LOCK();
    s = lookup(stream, OBJ_STREAM);
    e = lookup(event, OBJ_EVENT);
    REQUIRE(s && e && s->owner == e->owner);
    CUDA_CHECK(cudaEventRecord(e->event, s->stream));
    e->recorded = 1;
    DONE();
}

static ArcStatus stream_wait_event(ArcStream stream, ArcEvent event) {
    Object *s, *e;
    LOCK();
    s = lookup(stream, OBJ_STREAM);
    e = lookup(event, OBJ_EVENT);
    REQUIRE(s && e && s->owner == e->owner && e->recorded);
    CUDA_CHECK(cudaStreamWaitEvent(s->stream, e->event, 0));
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
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) return 0;
    *out = (uint64_t)ts.tv_sec * UINT64_C(1000000000) + (uint64_t)ts.tv_nsec;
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

static ArcStatus event_wait(ArcEvent event, uint64_t timeout_ns) {
    Object *e;
    cudaError_t rc;
    uint64_t start = 0, now = 0, deadline = UINT64_MAX;
    LOCK();
    e = lookup(event, OBJ_EVENT);
    REQUIRE(e && e->recorded);
    if (timeout_ns == UINT64_MAX) {
        rc = cudaEventSynchronize(e->event);
        if (rc != cudaSuccess) return fail_cuda(ARC_DRIVER, "cudaEventSynchronize", rc);
        DONE();
    }
    if (!monotonic_ns_checked(&start)) {
        g_quarantined = 1;
        FAIL(ARC_DRIVER, "clock_gettime failed in event_wait; backend quarantined");
    }
    deadline = timeout_ns > UINT64_MAX - start ? UINT64_MAX : start + timeout_ns;
    for (;;) {
        rc = cudaEventQuery(e->event);
        if (rc == cudaSuccess) DONE();
        if (rc != cudaErrorNotReady) return fail_cuda(ARC_DRIVER, "cudaEventQuery", rc);
        if (!monotonic_ns_checked(&now)) {
            g_quarantined = 1;
            FAIL(ARC_DRIVER, "clock_gettime failed in event_wait; backend quarantined");
        }
        if (now >= deadline) FAIL(ARC_TIMEOUT, "event wait timed out");
        sleep_ns(UINT64_C(200000)); /* 0.2 ms backoff */
    }
}

static ArcStatus synchronize(ArcStream stream, uint64_t timeout_ns) {
    Object *s;
    cudaError_t rc;
    uint64_t start = 0, now = 0, deadline = UINT64_MAX;
    LOCK();
    s = lookup(stream, OBJ_STREAM);
    REQUIRE(s);
    if (timeout_ns == UINT64_MAX) {
        rc = cudaStreamSynchronize(s->stream);
        if (rc != cudaSuccess) return fail_cuda(ARC_DRIVER, "cudaStreamSynchronize", rc);
        DONE();
    }
    if (!monotonic_ns_checked(&start)) {
        g_quarantined = 1;
        FAIL(ARC_DRIVER, "clock_gettime failed in synchronize; backend quarantined");
    }
    deadline = timeout_ns > UINT64_MAX - start ? UINT64_MAX : start + timeout_ns;
    for (;;) {
        rc = cudaStreamQuery(s->stream);
        if (rc == cudaSuccess) DONE();
        if (rc != cudaErrorNotReady) return fail_cuda(ARC_DRIVER, "cudaStreamQuery", rc);
        if (!monotonic_ns_checked(&now)) {
            g_quarantined = 1;
            FAIL(ARC_DRIVER, "clock_gettime failed in synchronize; backend quarantined");
        }
        if (now >= deadline) FAIL(ARC_TIMEOUT, "stream synchronize timed out");
        sleep_ns(UINT64_C(200000));
    }
}

/* ---------------- Asynchronous DMA ---------------- */

static ArcStatus copy_dma(ArcStream stream, ArcBuffer buf, void *host_dst, const void *host_src,
                          uint64_t bytes, ArcEvent done, cudaMemcpyKind dir) {
    Object *s, *b, *e;
    const void *src = host_src;
    void *dst = host_dst;
    cudaError_t rc;
    LOCK();
    s = lookup(stream, OBJ_STREAM);
    b = lookup(buf, OBJ_BUFFER);
    e = lookup(done, OBJ_EVENT);
    REQUIRE(s && b && e && s->owner == b->owner && s->owner == e->owner);
    if (dir == cudaMemcpyHostToDevice) {
        REQUIRE(host_src && bytes > 0 && bytes <= b->bytes && valid_host_range(host_src, bytes));
        dst = b->data;
    } else {
        REQUIRE(host_dst && bytes > 0 && bytes <= b->bytes && valid_host_range(host_dst, bytes));
        src = b->data;
    }
    rc = cudaMemcpyAsync(dst, src, (size_t)bytes, dir, s->stream);
    if (rc != cudaSuccess) return fail_cuda(status_for_cuda(rc), "cudaMemcpyAsync", rc);
    rc = cudaEventRecord(e->event, s->stream);
    if (rc != cudaSuccess) return fail_cuda(ARC_DRIVER, "cudaEventRecord after DMA", rc);
    e->recorded = 1;
    DONE();
}

static ArcStatus h2d(ArcStream s, ArcBuffer b, const void *p, uint64_t n, ArcEvent e) {
    return copy_dma(s, b, NULL, p, n, e, cudaMemcpyHostToDevice);
}
static ArcStatus d2h(ArcStream s, void *p, ArcBuffer b, uint64_t n, ArcEvent e) {
    return copy_dma(s, b, p, NULL, n, e, cudaMemcpyDeviceToHost);
}

/* ---------------- KV pool & snapshot extension ---------------- */

static ArcStatus kv_pool_create(ArcDevice dev, const ArcStageDesc *d, ArcKvPool *out) {
    Object *owner, *o;
    uint64_t bytes;
    uint32_t seed = 0, layout = ARCANE_IKC_LAYOUT_Q8_0_PLANAR_V0, mode = IKC_STAGE_MODE_MATVEC;
    void *ptr = NULL;
    IkcRealWeightManifest rm;
    IkcMoeManifest mm;
    int is_real, is_ikme;
    LOCK();
    owner = lookup(dev, OBJ_DEVICE);
    REQUIRE(owner && out && d && d->struct_size == sizeof(*d));
    is_real = is_ikrw_desc(d);
    is_ikme = is_ikme_desc(d);
    if (!valid_kv_desc(d, &bytes, is_real || is_ikme)) FAIL(ARC_INVALID, "invalid stage descriptor for 16-bit KV pool");
    memset(&rm, 0, sizeof(rm));
    memset(&mm, 0, sizeof(mm));
    if (is_ikme) {
        memcpy(&mm, d->weight_manifest, sizeof(mm));
        if (!ikc_moe_manifest_valid(&mm, d->layer_begin, d->layer_end, d->hidden,
                                    d->kv_heads, d->head_dim, (uint32_t)d->kv_dtype))
            FAIL(ARC_INVALID, "invalid IKME manifest header");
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
            FAIL(ARC_INVALID, "invalid IKRW v4 output_norm/lm_head manifest pair");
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
    if (bytes > available_vram(owner->dev_index, owner->vram_total))
        FAIL(ARC_OOM, "insufficient free VRAM for KV pool");
    CUDA_CHECK(cudaSetDevice(owner->dev_index));
    {
        cudaError_t rc = cudaMalloc(&ptr, (size_t)bytes);
        if (rc != cudaSuccess) return fail_cuda(status_for_cuda(rc), "cudaMalloc KV pool", rc);
    }
    if (cudaMemset(ptr, 0, (size_t)bytes) != cudaSuccess) {
        cudaFree(ptr);
        FAIL(ARC_DRIVER, "cudaMemset KV pool failed");
    }
    o = new_object(OBJ_POOL, dev, owner->dev_index, bytes);
    if (!o) { cudaFree(ptr); FAIL(ARC_OOM, "KV pool handle allocation failed"); }
    o->data = ptr;
    o->desc = *d;
    o->desc.weight_manifest = NULL;
    o->seed = seed;
    o->layout = layout;
    o->mode = mode;
    if (is_ikme) {
        o->moe = mm;
        o->rms_eps = mm.rms_eps;
        o->rope_theta = mm.rope_theta;
    }
    if (is_real) {
        o->ffn_dim = rm.ffn_dim;
        o->n_heads = rm.n_heads;
        o->q_dim = (uint32_t)((uint64_t)rm.n_heads * (uint64_t)rm.head_dim);
        o->rope_neox = (rm.flags & IKC_REAL_FLAG_ROPE_NEOX) ? 1u : 0u;
        o->real_flags = rm.flags;
        o->n_experts = rm.n_experts;
        o->top_k = rm.top_k;
        o->expert_ffn_dim = rm.expert_ffn_dim;
        o->rms_eps = rm.rms_eps;
        o->rope_theta = rm.rope_theta;
    }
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
    CUDA_CHECK(cudaSetDevice(o->dev_index));
    CUDA_CHECK(cudaMemcpyAsync(dst, o->data, (size_t)bytes, cudaMemcpyDeviceToHost, (cudaStream_t)0));
    CUDA_CHECK(cudaStreamSynchronize((cudaStream_t)0));
    DONE();
}

static ArcStatus snap_restore(ArcKvPool pool, const void *src, uint64_t bytes) {
    Object *o;
    LOCK();
    o = lookup(pool, OBJ_POOL);
    REQUIRE(o && bytes == o->bytes && valid_host_range(src, bytes));
    CUDA_CHECK(cudaSetDevice(o->dev_index));
    CUDA_CHECK(cudaMemcpyAsync(o->data, src, (size_t)bytes, cudaMemcpyHostToDevice, (cudaStream_t)0));
    CUDA_CHECK(cudaStreamSynchronize((cudaStream_t)0));
    DONE();
}

/* ---------------- Stage open, close & forward ---------------- */

static ArcStatus stage_open_abort(Object *o, ArcStatus st, const char *msg) {
    cudaError_t rrc = free_object(o);
    if (rrc != cudaSuccess) return fail_cuda(ARC_DRIVER, "IKRW stage cleanup release", rrc);
    FAIL(st, msg);
}

static ArcStatus stage_open_dev_abort(Object *o, cudaError_t rc, const char *op) {
    cudaError_t rrc = free_object(o);
    if (rrc != cudaSuccess) return fail_cuda(ARC_DRIVER, "IKRW stage cleanup release", rrc);
    return fail_cuda(status_for_cuda(rc), op, rc);
}

/* Allocate one IKME device matrix (experts == 1) or stacked expert tensor
 * (experts == E) and upload deterministically generated rows. *dev_out is
 * written only on full success so partial-failure cleanup never double-frees. */
static cudaError_t moe_upload_qmat(void **dev_out, uint64_t expert_bytes,
                                  uint32_t layout, uint32_t n_out, uint32_t k_cols,
                                  uint32_t gl, uint32_t role, uint32_t experts,
                                  uint32_t seed, uint8_t *host_w) {
    uint8_t *base = NULL;
    uint32_t e;
    cudaError_t rc = cudaMalloc((void **)&base, (size_t)(expert_bytes * experts));
    if (rc != cudaSuccess) return rc;
    for (e = 0; e < experts; ++e) {
        if (!ikc_moe_fill_qmat(host_w, layout, n_out, k_cols, gl, role,
                               experts > 1u ? e : 0u, seed)) {
            cudaFree(base);
            return cudaErrorMemoryAllocation;
        }
        rc = cudaMemcpy(base + (size_t)e * (size_t)expert_bytes, host_w,
                       (size_t)expert_bytes, cudaMemcpyHostToDevice);
        if (rc != cudaSuccess) { cudaFree(base); return rc; }
    }
    *dev_out = base;
    return cudaSuccess;
}

static cudaError_t moe_upload_f32(void **dev_out, const float *src, size_t floats) {
    void *p = NULL;
    cudaError_t rc = cudaMalloc(&p, floats * sizeof(float));
    if (rc == cudaSuccess)
        rc = cudaMemcpy(p, src, floats * sizeof(float), cudaMemcpyHostToDevice);
    if (rc != cudaSuccess) { if (p) cudaFree(p); return rc; }
    *dev_out = p;
    return cudaSuccess;
}

static ArcStatus stage_open(ArcDevice dev, const ArcStageOpen *args, ArcStage *out) {
    Object *owner, *pool, *o;
    const ArcStageDesc *d;
    size_t layer_bytes, scratch_bytes;
    uint32_t i, count, seed = 0, layout = ARCANE_IKC_LAYOUT_Q8_0_PLANAR_V0;
    uint32_t mode = IKC_STAGE_MODE_MATVEC;
    uint64_t kv_bytes;
    IkcRealWeightManifest rm;
    IkcMoeManifest mm;
    int is_real, is_ikme;
    LOCK();
    REQUIRE(out && args && args->struct_size == sizeof(*args));
    owner = lookup(dev, OBJ_DEVICE);
    d = args->desc;
    pool = lookup(args->kv_pool, OBJ_POOL);
    REQUIRE(owner && pool && pool->owner == dev && d && d->struct_size == sizeof(*d));
    is_real = is_ikrw_desc(d);
    is_ikme = is_ikme_desc(d);
    if (!valid_kv_desc(d, &kv_bytes, is_real || is_ikme))
        FAIL(ARC_INVALID, "invalid stage shape or KV/wire dtype");
    memset(&rm, 0, sizeof(rm));
    memset(&mm, 0, sizeof(mm));
    if (is_ikme) {
        memcpy(&mm, d->weight_manifest, sizeof(mm));
        if (!ikc_moe_manifest_valid(&mm, d->layer_begin, d->layer_end, d->hidden,
                                    d->kv_heads, d->head_dim, (uint32_t)d->kv_dtype))
            FAIL(ARC_INVALID, "invalid IKME manifest header");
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
        if (!ikc_real_opt_lm_head_valid(&rm))
            FAIL(ARC_INVALID, "invalid IKRW v4 output_norm/lm_head manifest pair");
    } else {
        if (!valid_manifest(d, &seed, &layout, &mode)) FAIL(ARC_INVALID, "invalid weight manifest");
    }
    if (!mode_shape_valid(layout, mode, d))
        FAIL(ARC_INVALID, "hidden_size or Transformer geometry incompatible with layout/mode");
    /* IKC offline profile gate: NULL/empty uses the default stage path;
     * an explicit offline profile must target NVIDIA CUDA (nvidia-cuda, sm_75 etc.). */
    if (args->ikc_profile && args->ikc_profile[0] &&
        strcmp(args->ikc_profile, "nvidia-cuda") != 0)
        FAIL(ARC_UNSUPPORTED, "ikc_profile is not nvidia-cuda");
    if (d->model_family != pool->desc.model_family || d->layer_begin != pool->desc.layer_begin ||
        d->layer_end != pool->desc.layer_end || d->hidden != pool->desc.hidden ||
        d->max_rows != pool->desc.max_rows || d->slots != pool->desc.slots ||
        d->kv_tokens != pool->desc.kv_tokens || d->kv_heads != pool->desc.kv_heads ||
        d->head_dim != pool->desc.head_dim || d->kv_dtype != pool->desc.kv_dtype ||
        d->wire_dtype != pool->desc.wire_dtype || pool->seed != seed || pool->layout != layout ||
        pool->mode != mode)
        FAIL(ARC_INVALID, "stage descriptor does not match KV pool descriptor");

    count = d->layer_end - d->layer_begin;
    if ((uint64_t)d->max_rows > (uint64_t)SIZE_MAX / ((uint64_t)d->hidden * sizeof(float)))
        FAIL(ARC_OOM, "stage activation scratch overflow");

    if (mode == IKC_STAGE_MODE_REAL_TF) {
        uint32_t H = d->hidden, hd = d->head_dim, kv_dim = d->kv_heads * d->head_dim, ffn = rm.ffn_dim;
        uint32_t q_dim = rm.n_heads * hd, efd = rm.expert_ffn_dim;
        uint32_t max_dim = ffn > H ? ffn : H, j, neox = (rm.flags & IKC_REAL_FLAG_ROPE_NEOX) ? 1u : 0u;
        uint64_t wbytes = 0, scr_elems, scr_total, total_all, lm_wbytes = 0, lm_scr_bytes = 0;
        uint32_t lm_g = 0;
        void *scr_ptr = NULL;
        if (q_dim > max_dim) max_dim = q_dim;
        if (efd > max_dim) max_dim = efd;
        if (pool->mode != IKC_STAGE_MODE_REAL_TF || pool->layout != IKC_REAL_LAYOUT_TAG ||
            pool->seed != 0u || pool->ffn_dim != ffn || pool->q_dim != q_dim ||
            pool->n_heads != rm.n_heads || pool->rope_neox != neox || pool->real_flags != rm.flags ||
            pool->n_experts != rm.n_experts || pool->top_k != rm.top_k ||
            pool->expert_ffn_dim != rm.expert_ffn_dim ||
            pool->rms_eps != rm.rms_eps || pool->rope_theta != rm.rope_theta)
            FAIL(ARC_INVALID, "IKRW pool mode/layout/manifest mismatch");
        if (!rm.layers || rm.layer_count != (uint64_t)count ||
            !valid_host_range(rm.layers, (uint64_t)count * sizeof(IkcRealLayerDesc)))
            FAIL(ARC_INVALID, "IKRW stage requires layer_count == stage layer count");
        for (i = 0; i < count; ++i) {
            const IkcRealLayerDesc *L = &rm.layers[i];
            if (!real_layer_valid(L, &rm, kv_dim) || !real_layer_host_ranges_valid(L))
                FAIL(ARC_INVALID, "invalid IKRW tensor descriptor");
            for (j = 0; j < 18u; ++j) {
                const IkcRealTensorDesc *ts = real_slot((IkcRealLayerDesc *)L, j);
                if (ts->data) {
                    if (ts->bytes > UINT64_MAX - wbytes)
                        FAIL(ARC_OOM, "IKRW weight byte count overflow");
                    wbytes += ts->bytes;
                }
            }
        }
        if (max_dim == 0u || (uint64_t)d->max_rows > (uint64_t)SIZE_MAX / (uint64_t)(max_dim * 32u + 256u))
            FAIL(ARC_OOM, "IKRW scratch size overflow");
        scr_elems = (uint64_t)d->max_rows * max_dim;
        scr_total = (scr_elems * 7u + (uint64_t)d->max_rows * ((uint64_t)H + 2u * rm.top_k)) *
                    (uint64_t)sizeof(float);
        if (rm.lm_head.data) {
            const uint64_t norm_b = (uint64_t)H * (uint64_t)sizeof(float);
            const uint32_t vocab = rm.lm_head.rows;
            if (!vocab || !real_norm_valid(&rm.output_norm, H) ||
                !ikc_real_tensor_valid(&rm.lm_head, vocab, H, 0) ||
                !valid_host_range(rm.output_norm.data, norm_b) ||
                !valid_host_range(rm.lm_head.data, rm.lm_head.bytes) ||
                rm.lm_head.bytes > (uint64_t)SIZE_MAX - norm_b)
                FAIL(ARC_INVALID, "invalid IKRW v4 lm_head/output_norm tensor descriptors");
            lm_g = vocab < 2048u ? vocab : 2048u;
            lm_scr_bytes = norm_b + (uint64_t)lm_g * 12u + 12u;
            lm_wbytes = rm.lm_head.bytes + norm_b;
        }
        if (wbytes > (uint64_t)SIZE_MAX - scr_total ||
            lm_wbytes > (uint64_t)SIZE_MAX - lm_scr_bytes ||
            wbytes + scr_total > (uint64_t)SIZE_MAX - (lm_wbytes + lm_scr_bytes))
            FAIL(ARC_OOM, "IKRW stage byte total overflow");
        total_all = wbytes + scr_total + lm_wbytes + lm_scr_bytes;
        if (total_all > available_vram(owner->dev_index, owner->vram_total))
            FAIL(ARC_OOM, "insufficient VRAM for IKRW weights and scratch");

        CUDA_CHECK(cudaSetDevice(owner->dev_index));
        o = new_object(OBJ_STAGE, dev, owner->dev_index, total_all);
        if (!o) FAIL(ARC_OOM, "stage handle allocation failed");
        o->desc = *d;
        o->desc.weight_manifest = NULL;
        o->pool = pool->id;
        o->seed = seed;
        o->layout = layout;
        o->mode = mode;
        o->ffn_dim = ffn;
        o->n_heads = rm.n_heads;
        o->q_dim = q_dim;
        o->rope_neox = neox;
        o->real_flags = rm.flags;
        o->n_experts = rm.n_experts;
        o->top_k = rm.top_k;
        o->expert_ffn_dim = efd;
        o->rms_eps = rm.rms_eps;
        o->rope_theta = rm.rope_theta;
        o->scratch_elems = scr_elems;

        /* Zero-init the layer table before any upload so cleanup frees only owned buffers. */
        o->real_layers = (IkcRealLayerDesc *)calloc((size_t)count, sizeof(IkcRealLayerDesc));
        if (!o->real_layers)
            return stage_open_abort(o, ARC_OOM, "IKRW layer table allocation failed");
        memset(o->real_layers, 0, (size_t)count * sizeof(IkcRealLayerDesc));
        o->real_layer_count = count;

        for (i = 0; i < count; ++i) {
            const IkcRealLayerDesc *src_layer = &rm.layers[i];
            IkcRealLayerDesc *dst_layer = &o->real_layers[i];
            for (j = 0; j < 18u; ++j) {
                const IkcRealTensorDesc *src_t = real_slot((IkcRealLayerDesc *)src_layer, j);
                IkcRealTensorDesc *dst_t = real_slot(dst_layer, j);
                IkcRealTensorDesc tmp = *src_t;
                cudaError_t rc;
                void *dev_ptr = NULL;
                tmp.data = NULL;
                tmp.bytes = 0;
                *dst_t = tmp;
                if (!src_t->data) continue;
                rc = cudaMalloc(&dev_ptr, (size_t)src_t->bytes);
                if (rc != cudaSuccess)
                    return stage_open_dev_abort(o, rc, "IKRW weight cudaMalloc failed");
                dst_t->data = dev_ptr;
                dst_t->bytes = src_t->bytes;
                rc = cudaMemcpy(dev_ptr, src_t->data, (size_t)src_t->bytes, cudaMemcpyHostToDevice);
                if (rc != cudaSuccess)
                    return stage_open_dev_abort(o, rc, "IKRW weight cudaMemcpy failed");
            }
        }
        {
            cudaError_t src_rc = cudaMalloc(&scr_ptr, (size_t)scr_total);
            if (src_rc != cudaSuccess)
                return stage_open_dev_abort(o, src_rc, "IKRW scratch cudaMalloc failed");
        }
        o->scratch = scr_ptr;
        if (lm_g != 0u) {
            void *dp = NULL;
            cudaError_t rc;
            o->lm_g_count = lm_g;
            o->lm_head_dev = rm.lm_head;
            o->lm_head_dev.data = NULL;
            o->lm_output_norm = rm.output_norm;
            o->lm_output_norm.data = NULL;
            rc = cudaMalloc(&dp, (size_t)rm.lm_head.bytes);
            if (rc != cudaSuccess)
                return stage_open_dev_abort(o, rc, "IKRW lm_head cudaMalloc failed");
            o->lm_head_dev.data = dp;
            rc = cudaMemcpy(dp, rm.lm_head.data, (size_t)rm.lm_head.bytes, cudaMemcpyHostToDevice);
            if (rc != cudaSuccess)
                return stage_open_dev_abort(o, rc, "IKRW lm_head cudaMemcpy failed");
            dp = NULL;
            rc = cudaMalloc(&dp, (size_t)rm.output_norm.bytes);
            if (rc != cudaSuccess)
                return stage_open_dev_abort(o, rc, "IKRW output_norm cudaMalloc failed");
            o->lm_output_norm.data = dp;
            rc = cudaMemcpy(dp, rm.output_norm.data, (size_t)rm.output_norm.bytes, cudaMemcpyHostToDevice);
            if (rc != cudaSuccess)
                return stage_open_dev_abort(o, rc, "IKRW output_norm cudaMemcpy failed");
            if ((rc = cudaMalloc(&o->lm_xn, (size_t)H * sizeof(float))) != cudaSuccess)
                return stage_open_dev_abort(o, rc, "IKRW lm_xn cudaMalloc failed");
            if ((rc = cudaMalloc(&o->lm_part_val, (size_t)lm_g * sizeof(float))) != cudaSuccess)
                return stage_open_dev_abort(o, rc, "IKRW lm_part_val cudaMalloc failed");
            if ((rc = cudaMalloc(&o->lm_part_id, (size_t)lm_g * sizeof(uint32_t))) != cudaSuccess)
                return stage_open_dev_abort(o, rc, "IKRW lm_part_id cudaMalloc failed");
            if ((rc = cudaMalloc(&o->lm_part_bad, (size_t)lm_g * sizeof(uint32_t))) != cudaSuccess)
                return stage_open_dev_abort(o, rc, "IKRW lm_part_bad cudaMalloc failed");
            if ((rc = cudaMalloc(&o->lm_out, 12u)) != cudaSuccess)
                return stage_open_dev_abort(o, rc, "IKRW lm_out cudaMalloc failed");
            if ((rc = cudaMemset(o->lm_out, 0, 12u)) != cudaSuccess)
                return stage_open_dev_abort(o, rc, "IKRW lm_out cudaMemset failed");
            if ((rc = cudaMallocHost((void **)&o->lm_out_host, 3u * sizeof(uint32_t))) != cudaSuccess)
                return stage_open_dev_abort(o, rc, "IKRW lm_out_host cudaMallocHost failed");
            memset(o->lm_out_host, 0, 3u * sizeof(uint32_t));
            if ((rc = cudaEventCreateWithFlags(&o->lm_read_ev, cudaEventDisableTiming)) != cudaSuccess)
                return stage_open_dev_abort(o, rc, "IKRW lm_read_ev cudaEventCreateWithFlags failed");
        }
        *out = o->id;
        DONE();
    }

    if (mode == IKC_STAGE_MODE_TRANSFORMER) {
        uint32_t kv_dim = d->kv_heads * d->head_dim, m;
        size_t mat_bytes[IKC_TF_M_COUNT], sum_mats = 0, norm_bytes, total_w, total_needed;
        size_t max_mat_bytes = 0, region_bytes;
        uint8_t *host_w = NULL;
        float *host_norms = NULL;
        region_bytes = (size_t)((uint64_t)d->max_rows * d->hidden * sizeof(float));
        if (region_bytes > SIZE_MAX / 8u) FAIL(ARC_OOM, "Transformer scratch overflow");
        scratch_bytes = region_bytes * 8u;
        for (m = 0; m < IKC_TF_M_COUNT; ++m) {
            uint32_t n_out = (m == IKC_TF_M_WK || m == IKC_TF_M_WV) ? kv_dim : d->hidden;
            if (!layout_layer_bytes(layout, n_out, d->hidden, &mat_bytes[m]) ||
                mat_bytes[m] > SIZE_MAX - sum_mats)
                FAIL(ARC_INVALID, "Transformer weight size invalid");
            sum_mats += mat_bytes[m];
            if (mat_bytes[m] > max_mat_bytes) max_mat_bytes = mat_bytes[m];
        }
        if (sum_mats > SIZE_MAX / count) FAIL(ARC_OOM, "Transformer weight total overflow");
        total_w = sum_mats * count;
        if ((uint64_t)count > SIZE_MAX / (2u * sizeof(float) * (uint64_t)d->hidden))
            FAIL(ARC_OOM, "Transformer norm total overflow");
        norm_bytes = (size_t)count * 2u * d->hidden * sizeof(float);
        if (total_w > SIZE_MAX - norm_bytes || total_w + norm_bytes > SIZE_MAX - scratch_bytes)
            FAIL(ARC_OOM, "Transformer stage size overflow");
        total_needed = total_w + norm_bytes + scratch_bytes;
        if ((uint64_t)total_needed > available_vram(owner->dev_index, owner->vram_total))
            FAIL(ARC_OOM, "insufficient VRAM for Transformer stage weights, norms and scratch");

        CUDA_CHECK(cudaSetDevice(owner->dev_index));
        o = new_object(OBJ_STAGE, dev, owner->dev_index, (uint64_t)total_needed);
        if (!o) FAIL(ARC_OOM, "stage handle allocation failed");
        o->layer_count = count * IKC_TF_M_COUNT;
        o->layers = (LayerPacked *)calloc(o->layer_count, sizeof(LayerPacked));
        if (!o->layers) { free_object(o); FAIL(ARC_OOM, "stage layer table allocation failed"); }
        if (cudaMalloc(&o->scratch, scratch_bytes) != cudaSuccess ||
            cudaMalloc(&o->norms_dev, norm_bytes) != cudaSuccess) {
            free_object(o);
            FAIL(ARC_OOM, "stage Transformer scratch/norm allocation failed");
        }
        o->scratch_elems = (uint64_t)d->max_rows * d->hidden;
        o->desc = *d;
        o->desc.weight_manifest = NULL;
        o->pool = pool->id;
        o->seed = seed;
        o->layout = layout;
        o->mode = mode;

        host_norms = (float *)malloc(norm_bytes);
        host_w = (uint8_t *)malloc(max_mat_bytes);
        if (!host_norms || !host_w) {
            free(host_norms); free(host_w);
            free_object(o);
            FAIL(ARC_OOM, "host Transformer fixture allocation failed");
        }
        for (i = 0; i < count; ++i) {
            uint32_t gl = d->layer_begin + i;
            ikc_tf_fill_norm(host_norms + (size_t)(2u * i) * d->hidden, gl,
                             IKC_TF_ROLE_ATTN_NORM, d->hidden, seed);
            ikc_tf_fill_norm(host_norms + (size_t)(2u * i + 1u) * d->hidden, gl,
                             IKC_TF_ROLE_FFN_NORM, d->hidden, seed);
        }
        {
            cudaError_t rc = cudaMemcpy(o->norms_dev, host_norms, norm_bytes, cudaMemcpyHostToDevice);
            free(host_norms);
            if (rc != cudaSuccess) {
                free(host_w);
                free_object(o);
                FAIL(ARC_DRIVER, "Transformer norm upload failed");
            }
        }
        for (i = 0; i < count; ++i) {
            uint32_t gl = d->layer_begin + i;
            for (m = 0; m < IKC_TF_M_COUNT; ++m) {
                uint32_t n_out = (m == IKC_TF_M_WK || m == IKC_TF_M_WV) ? kv_dim : d->hidden;
                void *dev_ptr = NULL;
                cudaError_t rc;
                size_t idx = (size_t)i * IKC_TF_M_COUNT + m;
                if (!fill_tf_mat_into(host_w, layout, n_out, d->hidden, gl, TF_MAT_ROLES_CU[m], seed)) {
                    free(host_w);
                    free_object(o);
                    FAIL(ARC_OOM, "Transformer weight fixture generation failed");
                }
                rc = cudaMalloc(&dev_ptr, mat_bytes[m]);
                if (rc == cudaSuccess)
                    rc = cudaMemcpy(dev_ptr, host_w, mat_bytes[m], cudaMemcpyHostToDevice);
                if (rc != cudaSuccess) {
                    if (dev_ptr) cudaFree(dev_ptr);
                    free(host_w);
                    free_object(o);
                    FAIL(ARC_OOM, "Transformer weight cudaMalloc/cudaMemcpy failed");
                }
                o->layers[idx].dev_packed = dev_ptr;
                o->layers[idx].bytes = mat_bytes[m];
            }
        }
        free(host_w);
        *out = o->id;
        DONE();
    }

    if (mode == IKC_STAGE_MODE_MOE_TF) {
        const uint32_t H = d->hidden, hd = d->head_dim, ffn = mm.expert_ffn;
        const uint32_t kv_dim = d->kv_heads * hd, E = mm.n_experts;
        const uint32_t max_dim = ffn > H ? ffn : H;
        uint64_t q_wb, kv_wb, gate_eb, down_eb, per_layer, sel_bytes, seg_elems, scr_bytes, total_all;
        size_t host_w_bytes, host_f_floats;
        uint8_t *host_w = NULL;
        float *host_f = NULL;
        cudaError_t rc = cudaSuccess;

        if (pool->mode != IKC_STAGE_MODE_MOE_TF || pool->layout != layout ||
            memcmp(&pool->moe, &mm, sizeof(mm)) != 0)
            FAIL(ARC_INVALID, "IKME pool mode/manifest mismatch");
        if (!ikc_moe_mat_bytes(layout, H, H, &q_wb) ||
            !ikc_moe_mat_bytes(layout, kv_dim, H, &kv_wb) ||
            !ikc_moe_mat_bytes(layout, ffn, H, &gate_eb) ||
            !ikc_moe_mat_bytes(layout, H, ffn, &down_eb))
            FAIL(ARC_INVALID, "IKME matrix byte size invalid");
        /* Bounded by manifest limits (E<=64, dims<=32768, layers<=256): no uint64 overflow. */
        per_layer = 2u * (uint64_t)H * sizeof(float) + 2u * q_wb + 2u * kv_wb +
                    (uint64_t)E * H * sizeof(float) + 2u * (uint64_t)E * gate_eb +
                    (uint64_t)E * down_eb;
        if ((uint64_t)count > (UINT64_MAX / 16u) / (per_layer ? per_layer : 1u) ||
            (uint64_t)d->max_rows > UINT64_MAX / (uint64_t)max_dim / 32u)
            FAIL(ARC_OOM, "IKME stage size overflow");
        seg_elems = (uint64_t)d->max_rows * max_dim;
        scr_bytes = seg_elems * 8u * sizeof(float);
        sel_bytes = (uint64_t)d->max_rows * mm.top_k * (sizeof(uint32_t) + sizeof(float));
        if ((uint64_t)count * per_layer > UINT64_MAX - scr_bytes - sel_bytes)
            FAIL(ARC_OOM, "IKME stage byte total overflow");
        total_all = (uint64_t)count * per_layer + scr_bytes + sel_bytes;
        if (total_all > (uint64_t)SIZE_MAX ||
            total_all > available_vram(owner->dev_index, owner->vram_total))
            FAIL(ARC_OOM, "insufficient VRAM for IKME stage weights and scratch");

        CUDA_CHECK(cudaSetDevice(owner->dev_index));
        host_w_bytes = q_wb > kv_wb ? (size_t)q_wb : (size_t)kv_wb;
        if ((size_t)gate_eb > host_w_bytes) host_w_bytes = (size_t)gate_eb;
        if ((size_t)down_eb > host_w_bytes) host_w_bytes = (size_t)down_eb;
        host_f_floats = (size_t)H * E;
        host_w = (uint8_t *)malloc(host_w_bytes);
        host_f = (float *)malloc(host_f_floats * sizeof(float));
        if (!host_w || !host_f) {
            free(host_w); free(host_f);
            FAIL(ARC_OOM, "IKME host fixture allocation failed");
        }

        o = new_object(OBJ_STAGE, dev, owner->dev_index, total_all);
        if (!o) { free(host_w); free(host_f); FAIL(ARC_OOM, "stage handle allocation failed"); }
        o->desc = *d;
        o->desc.weight_manifest = NULL;
        o->pool = pool->id;
        o->seed = seed;
        o->layout = layout;
        o->mode = mode;
        o->moe = mm;
        o->ffn_dim = ffn;
        o->n_heads = H / hd;
        o->rope_neox = 0u;
        o->rms_eps = mm.rms_eps;
        o->rope_theta = mm.rope_theta;
        o->scratch_elems = seg_elems;
        o->moe_layer_count = count;
        o->moe_layers = (MoeLayerDev *)calloc(count, sizeof(MoeLayerDev));
        if (!o->moe_layers) {
            free(host_w); free(host_f);
            return stage_open_abort(o, ARC_OOM, "IKME layer table allocation failed");
        }
        if (cudaMalloc(&o->scratch, (size_t)scr_bytes) != cudaSuccess ||
            cudaMalloc(&o->moe_sel_id, (size_t)(d->max_rows * mm.top_k * sizeof(uint32_t))) != cudaSuccess ||
            cudaMalloc(&o->moe_sel_w, (size_t)(d->max_rows * mm.top_k * sizeof(float))) != cudaSuccess) {
            free(host_w); free(host_f);
            return stage_open_abort(o, ARC_OOM, "IKME scratch allocation failed");
        }

        for (i = 0; i < count && rc == cudaSuccess; ++i) {
            const uint32_t gl = d->layer_begin + i;
            MoeLayerDev *L = &o->moe_layers[i];
            rc = ikc_moe_fill_norm(host_f, gl, IKC_MOE_ROLE_ATTN_NORM, H, mm.seed)
                 ? moe_upload_f32(&L->attn_norm, host_f, H) : cudaErrorMemoryAllocation;
            if (rc != cudaSuccess) break;
            rc = moe_upload_qmat(&L->wq, q_wb, layout, H, H, gl, IKC_MOE_ROLE_WQ, 1u, mm.seed, host_w);
            if (rc != cudaSuccess) break;
            rc = moe_upload_qmat(&L->wk, kv_wb, layout, kv_dim, H, gl, IKC_MOE_ROLE_WK, 1u, mm.seed, host_w);
            if (rc != cudaSuccess) break;
            rc = moe_upload_qmat(&L->wv, kv_wb, layout, kv_dim, H, gl, IKC_MOE_ROLE_WV, 1u, mm.seed, host_w);
            if (rc != cudaSuccess) break;
            rc = moe_upload_qmat(&L->wo, q_wb, layout, H, H, gl, IKC_MOE_ROLE_WO, 1u, mm.seed, host_w);
            if (rc != cudaSuccess) break;
            rc = ikc_moe_fill_norm(host_f, gl, IKC_MOE_ROLE_FFN_NORM, H, mm.seed)
                 ? moe_upload_f32(&L->ffn_norm, host_f, H) : cudaErrorMemoryAllocation;
            if (rc != cudaSuccess) break;
            rc = ikc_moe_fill_router(host_f, gl, E, H, mm.seed)
                 ? moe_upload_f32(&L->w_router, host_f, (size_t)E * H) : cudaErrorMemoryAllocation;
            if (rc != cudaSuccess) break;
            rc = moe_upload_qmat(&L->w_gate_all, gate_eb, layout, ffn, H, gl, IKC_MOE_ROLE_WGATE, E, mm.seed, host_w);
            if (rc != cudaSuccess) break;
            rc = moe_upload_qmat(&L->w_up_all, gate_eb, layout, ffn, H, gl, IKC_MOE_ROLE_WUP, E, mm.seed, host_w);
            if (rc != cudaSuccess) break;
            rc = moe_upload_qmat(&L->w_down_all, down_eb, layout, H, ffn, gl, IKC_MOE_ROLE_WDOWN, E, mm.seed, host_w);
        }
        free(host_w);
        free(host_f);
        if (rc != cudaSuccess)
            return stage_open_dev_abort(o, rc, "IKME stage weight generation/upload failed");
        *out = o->id;
        DONE();
    }

    if (!layout_layer_bytes(layout, d->hidden, d->hidden, &layer_bytes))
        FAIL(ARC_INVALID, "invalid stage weight dimensions");
    scratch_bytes = (size_t)((uint64_t)d->max_rows * d->hidden * sizeof(float));
    if (layer_bytes > UINT64_MAX / count || (uint64_t)layer_bytes * count > SIZE_MAX - scratch_bytes)
        FAIL(ARC_OOM, "stage weight byte count overflow");
    {
        uint64_t total_needed = (uint64_t)layer_bytes * count + (uint64_t)scratch_bytes;
        if (total_needed > available_vram(owner->dev_index, owner->vram_total))
            FAIL(ARC_OOM, "insufficient VRAM for stage weights and scratch");
    }

    CUDA_CHECK(cudaSetDevice(owner->dev_index));
    o = new_object(OBJ_STAGE, dev, owner->dev_index, (uint64_t)layer_bytes * count + scratch_bytes);
    if (!o) FAIL(ARC_OOM, "stage handle allocation failed");
    o->layers = (LayerPacked *)calloc(count, sizeof(LayerPacked));
    if (!o->layers) { free_object(o); FAIL(ARC_OOM, "stage layer table allocation failed"); }
    if (cudaMalloc(&o->scratch, scratch_bytes) != cudaSuccess) {
        free_object(o);
        FAIL(ARC_OOM, "stage scratch allocation failed");
    }
    o->scratch_elems = (uint64_t)d->max_rows * d->hidden;
    o->layer_count = count;
    o->desc = *d;
    o->desc.weight_manifest = NULL;
    o->pool = pool->id;
    o->seed = seed;
    o->layout = layout;
    o->mode = mode;

    for (i = 0; i < count; ++i) {
        size_t bytes = 0;
        uint8_t *packed = layout == ARCANE_IKC_LAYOUT_Q6_K_PACKED
            ? build_q6_k_rows(d->hidden, d->hidden, d->layer_begin + i, seed, &bytes)
            : (layout == ARCANE_IKC_LAYOUT_Q4_K_PACKED
               ? build_q4_k_layer(d->layer_begin + i, d->hidden, seed, &bytes)
               : build_packed_layer(d->layer_begin + i, d->hidden, seed, &bytes));
        if (!packed || bytes != layer_bytes) {
            free(packed);
            free_object(o);
            FAIL(ARC_OOM, "stage weight generation failed");
        }
        void *dev_ptr = NULL;
        cudaError_t rc = cudaMalloc(&dev_ptr, layer_bytes);
        if (rc == cudaSuccess)
            rc = cudaMemcpy(dev_ptr, packed, layer_bytes, cudaMemcpyHostToDevice);
        free(packed);
        if (rc != cudaSuccess) {
            if (dev_ptr) cudaFree(dev_ptr);
            free_object(o);
            FAIL(ARC_OOM, "stage weight cudaMalloc/cudaMemcpy failed");
        }
        o->layers[i].dev_packed = dev_ptr;
        o->layers[i].bytes = layer_bytes;
    }
    *out = o->id;
    DONE();
}

static ArcStatus stage_close(ArcStage s) { return destroy_simple(s, OBJ_STAGE); }

static inline uint32_t grid_1d_u32(uint64_t n, uint32_t block) {
    uint64_t g = (n + block - 1u) / block;
    return g > 2147483647u ? 2147483647u : (uint32_t)(g ? g : 1u);
}

static ArcStatus stage_forward_tf(Object *o, Object *b, Object *pool, Object *s, Object *e,
                                  uint32_t rows, uint32_t slot, uint64_t position) {
    const ArcStageDesc *d = &o->desc;
    const uint32_t H = d->hidden, hd = d->head_dim, kv_heads = d->kv_heads;
    const uint32_t kv_dim = kv_heads * hd, n_heads = H / hd;
    const uint32_t is_fp16 = d->kv_dtype == ARC_DT_FP16 ? 1u : 0u;
    const uint64_t row_elems = kv_dim, k_total_elems = pool->bytes / 4u;
    const size_t rbytes = (size_t)o->scratch_elems * sizeof(float);
    uint8_t *sb = (uint8_t *)o->scratch;
    float *x = (float *)b->data;
    float *xn = (float *)(sb + 0u * rbytes), *q = (float *)(sb + 1u * rbytes);
    float *k = (float *)(sb + 2u * rbytes), *v = (float *)(sb + 3u * rbytes);
    float *attn = (float *)(sb + 4u * rbytes), *o_buf = (float *)(sb + 5u * rbytes);
    float *g = (float *)(sb + 6u * rbytes), *u = (float *)(sb + 7u * rbytes);
    cudaStream_t stream = s->stream;
#define CHECK_L() do { cudaError_t lrc_ = cudaGetLastError(); \
        if (lrc_ != cudaSuccess) { (void)cudaStreamSynchronize(stream); \
            FAIL(ARC_KERNEL, cudaGetErrorString(lrc_)); } } while (0)
#define MATVEC(WP, XP, YP, NOUT, KIN) do { \
        const uint32_t _n = (uint32_t)(NOUT), _k = (uint32_t)(KIN), _blk = 128u; \
        const uint32_t _gx = (_n + _blk - 1u) / _blk; \
        for (uint32_t _ro = 0; _ro < rows; _ro += 65535u) { \
            uint32_t _rem = rows - _ro, _chunk = _rem < 65535u ? _rem : 65535u; \
            dim3 _grid(_gx, _chunk); \
            if (o->layout == ARCANE_IKC_LAYOUT_Q4_K_PACKED) \
                ikc_q4_k_forward<<<_grid, _blk, 0, stream>>>((const uint8_t *)(WP), (const float *)(XP), (float *)(YP), (int)_n, (int)_k, (uint32_t)_ro); \
            else \
                ikc_q6_k_matvec<<<_grid, _blk, 0, stream>>>((const uint8_t *)(WP), (const float *)(XP), (float *)(YP), (int)_n, (int)_k, (uint32_t)_ro); \
            CHECK_L(); \
        } \
    } while (0)

    for (uint32_t l = 0; l < d->layer_end - d->layer_begin; ++l) {
        size_t base = (size_t)l * IKC_TF_M_COUNT;
        const uint64_t layer_off = (uint64_t)l * d->slots * d->kv_tokens * row_elems;
        const float *an = (const float *)o->norms_dev + (size_t)(2u * l) * H;
        const float *fn = (const float *)o->norms_dev + (size_t)(2u * l + 1u) * H;
        uint64_t n1;

        ikc_tf_rmsnorm_kernel<<<grid_1d_u32(rows, 128u), 128u, 0, stream>>>(x, an, xn, H, rows);
        CHECK_L();
        MATVEC(o->layers[base + IKC_TF_M_WQ].dev_packed, xn, q, H, H);
        MATVEC(o->layers[base + IKC_TF_M_WK].dev_packed, xn, k, kv_dim, H);
        MATVEC(o->layers[base + IKC_TF_M_WV].dev_packed, xn, v, kv_dim, H);

        n1 = (uint64_t)rows * n_heads * (hd / 2u);
        ikc_tf_rope_kernel<<<grid_1d_u32(n1, 256u), 256u, 0, stream>>>(q, H, n_heads, hd, rows, position);
        CHECK_L();
        n1 = (uint64_t)rows * kv_heads * (hd / 2u);
        ikc_tf_rope_kernel<<<grid_1d_u32(n1, 256u), 256u, 0, stream>>>(k, kv_dim, kv_heads, hd, rows, position);
        CHECK_L();

        n1 = (uint64_t)rows * kv_dim;
        ikc_tf_kv_store_kernel<<<grid_1d_u32(n1, 256u), 256u, 0, stream>>>(
            k, v, (uint16_t *)pool->data, kv_dim, rows, d->kv_tokens, position, slot,
            layer_off, k_total_elems, is_fp16);
        CHECK_L();

        n1 = (uint64_t)rows * n_heads;
        ikc_tf_gqa_kernel<<<grid_1d_u32(n1, 128u), 128u, 0, stream>>>(
            q, (const uint16_t *)pool->data, attn, H, hd, kv_heads, rows, position, slot,
            d->kv_tokens, kv_dim, layer_off, k_total_elems, is_fp16);
        CHECK_L();

        MATVEC(o->layers[base + IKC_TF_M_WO].dev_packed, attn, o_buf, H, H);
        n1 = (uint64_t)rows * H;
        ikc_tf_residual_kernel<<<grid_1d_u32(n1, 256u), 256u, 0, stream>>>(x, o_buf, n1);
        CHECK_L();

        ikc_tf_rmsnorm_kernel<<<grid_1d_u32(rows, 128u), 128u, 0, stream>>>(x, fn, xn, H, rows);
        CHECK_L();
        MATVEC(o->layers[base + IKC_TF_M_WGATE].dev_packed, xn, g, H, H);
        MATVEC(o->layers[base + IKC_TF_M_WUP].dev_packed, xn, u, H, H);
        ikc_tf_swiglu_kernel<<<grid_1d_u32(n1, 256u), 256u, 0, stream>>>(g, u, n1);
        CHECK_L();
        MATVEC(o->layers[base + IKC_TF_M_WDOWN].dev_packed, g, attn, H, H);
        ikc_tf_residual_kernel<<<grid_1d_u32(n1, 256u), 256u, 0, stream>>>(x, attn, n1);
        CHECK_L();
    }
#undef MATVEC
#undef CHECK_L
    CUDA_CHECK(cudaEventRecord(e->event, stream));
    e->recorded = 1;
    DONE();
}

/* Non-FMA IKRW (mode 2) Transformer stack over real GGUF tensors. Seven scratch
 * regions of max_rows*max(hidden, q_dim, ffn_dim, expert_ffn_dim) FP32 elements
 * each, followed by moe_acc [max_rows*hidden], sel_w and sel_id [max_rows*top_k]. */
static ArcStatus stage_forward_real(Object *o, Object *b, Object *pool, Object *s, Object *e,
                                    uint32_t rows, uint32_t slot, uint64_t position) {
    const ArcStageDesc *d = &o->desc;
    const uint32_t H = d->hidden, hd = d->head_dim, kv_heads = d->kv_heads, ffn = o->ffn_dim;
    const uint32_t kv_dim = kv_heads * hd, n_heads = o->n_heads;
    const uint32_t q_dim = o->q_dim, n_experts = o->n_experts, top_k = o->top_k, efd = o->expert_ffn_dim;
    const uint32_t is_fp16 = d->kv_dtype == ARC_DT_FP16 ? 1u : 0u;
    const uint64_t row_elems = kv_dim, k_total_elems = pool->bytes / 4u;
    const size_t seg = (size_t)o->scratch_elems;
    float *base = (float *)o->scratch;
    float *x = (float *)b->data;
    float *xn = base + 0u * seg, *q = base + 1u * seg, *k = base + 2u * seg, *v = base + 3u * seg;
    float *attn = base + 4u * seg, *g = base + 5u * seg, *u = base + 6u * seg;
    float *moe_acc = base + 7u * seg;
    float *sel_w = moe_acc + (size_t)d->max_rows * (size_t)H;
    uint32_t *sel_id = (uint32_t *)(sel_w + (size_t)d->max_rows * (size_t)top_k);
    cudaStream_t stream = s->stream;
#define CHECK_L() do { cudaError_t lrc_ = cudaGetLastError(); \
        if (lrc_ != cudaSuccess) { (void)cudaStreamSynchronize(stream); \
            FAIL(ARC_KERNEL, cudaGetErrorString(lrc_)); } } while (0)
#define MV_RUN(TDESC, INP, OUTP, NOUT, KIN) do { \
        const IkcRealTensorDesc *td_ = (TDESC); \
        const uint32_t _n = (uint32_t)(NOUT), _k = (uint32_t)(KIN), _blk = 128u; \
        const uint32_t _gx = (_n + _blk - 1u) / _blk; \
        const uint8_t *wp_ = (const uint8_t *)td_->data; \
        for (uint32_t _ro = 0; _ro < rows; _ro += 65535u) { \
            const uint32_t _rem = rows - _ro, _chunk = _rem < 65535u ? _rem : 65535u; \
            dim3 _grid(_gx, _chunk); \
            switch (td_->ggml_type) { \
            case IKC_GGML_TYPE_F32: \
                ikc_real_matvec_f32<<<_grid, _blk, 0, stream>>>(wp_, (INP), (OUTP), (int)_n, (int)_k, _ro); break; \
            case IKC_GGML_TYPE_F16: \
                ikc_real_matvec_f16<<<_grid, _blk, 0, stream>>>(wp_, (INP), (OUTP), (int)_n, (int)_k, _ro); break; \
            case IKC_GGML_TYPE_Q5_0: \
                ikc_real_matvec_q5_0<<<_grid, _blk, 0, stream>>>(wp_, (INP), (OUTP), (int)_n, (int)_k, _ro); break; \
            case IKC_GGML_TYPE_Q5_1: \
                ikc_real_matvec_q5_1<<<_grid, _blk, 0, stream>>>(wp_, (INP), (OUTP), (int)_n, (int)_k, _ro); break; \
            case IKC_GGML_TYPE_Q8_0: \
                ikc_real_matvec_q8_0<<<_grid, _blk, 0, stream>>>(wp_, (INP), (OUTP), (int)_n, (int)_k, _ro); break; \
            case IKC_GGML_TYPE_Q4_K: \
                ikc_q4_k_forward<<<_grid, _blk, 0, stream>>>(wp_, (INP), (OUTP), (int)_n, (int)_k, _ro); break; \
            default: \
                ikc_q6_k_matvec<<<_grid, _blk, 0, stream>>>(wp_, (INP), (OUTP), (int)_n, (int)_k, _ro); break; \
            } \
        } \
        CHECK_L(); \
    } while (0)
#define MOE_MV_RUN(TDESC, INP, OUTP, NOUT, KIN, EB, SJ) do { \
        const IkcRealTensorDesc *td_ = (TDESC); \
        const uint32_t _n = (uint32_t)(NOUT), _k = (uint32_t)(KIN), _blk = 128u; \
        const uint32_t _gx = (_n + _blk - 1u) / _blk; \
        const uint8_t *wp_ = (const uint8_t *)td_->data; \
        const uint32_t _sj = (uint32_t)(SJ); \
        const uint64_t _eb = (uint64_t)(EB); \
        for (uint32_t _ro = 0; _ro < rows; _ro += 65535u) { \
            const uint32_t _rem = rows - _ro, _chunk = _rem < 65535u ? _rem : 65535u; \
            dim3 _grid(_gx, _chunk); \
            switch (td_->ggml_type) { \
            case IKC_GGML_TYPE_F32: \
                ikc_real_moe_matvec_f32<<<_grid, _blk, 0, stream>>>(wp_, (INP), (OUTP), sel_id, top_k, _sj, (int)_n, (int)_k, _eb, _ro); break; \
            case IKC_GGML_TYPE_F16: \
                ikc_real_moe_matvec_f16<<<_grid, _blk, 0, stream>>>(wp_, (INP), (OUTP), sel_id, top_k, _sj, (int)_n, (int)_k, _eb, _ro); break; \
            case IKC_GGML_TYPE_Q5_0: \
                ikc_real_moe_matvec_q5_0<<<_grid, _blk, 0, stream>>>(wp_, (INP), (OUTP), sel_id, top_k, _sj, (int)_n, (int)_k, _eb, _ro); break; \
            case IKC_GGML_TYPE_Q5_1: \
                ikc_real_moe_matvec_q5_1<<<_grid, _blk, 0, stream>>>(wp_, (INP), (OUTP), sel_id, top_k, _sj, (int)_n, (int)_k, _eb, _ro); break; \
            case IKC_GGML_TYPE_Q8_0: \
                ikc_real_moe_matvec_q8_0<<<_grid, _blk, 0, stream>>>(wp_, (INP), (OUTP), sel_id, top_k, _sj, (int)_n, (int)_k, _eb, _ro); break; \
            case IKC_GGML_TYPE_Q4_K: \
                ikc_real_moe_matvec_q4_k<<<_grid, _blk, 0, stream>>>(wp_, (INP), (OUTP), sel_id, top_k, _sj, (int)_n, (int)_k, _eb, _ro); break; \
            default: \
                ikc_real_moe_matvec_q6_k<<<_grid, _blk, 0, stream>>>(wp_, (INP), (OUTP), sel_id, top_k, _sj, (int)_n, (int)_k, _eb, _ro); break; \
            } \
        } \
        CHECK_L(); \
    } while (0)

#define BIAS_RUN(BDESC, BUF, STRIDE) do { \
        const IkcRealTensorDesc *bd_ = (BDESC); \
        if (bd_->data) { \
            const uint32_t _s = (uint32_t)(STRIDE), _blk = 256u; \
            const uint32_t _gx = (_s + _blk - 1u) / _blk; \
            for (uint32_t _ro = 0; _ro < rows; _ro += 65535u) { \
                const uint32_t _rem = rows - _ro, _chunk = _rem < 65535u ? _rem : 65535u; \
                dim3 _grid(_gx, _chunk); \
                ikc_real_add_bias<<<_grid, _blk, 0, stream>>>((float *)(BUF), (const float *)bd_->data, _s, rows, _ro); \
            } \
            CHECK_L(); \
        } \
    } while (0)
#define QK_NORM_RUN(NDESC, BUF, STRIDE, HEADS) do { \
        const IkcRealTensorDesc *nd_ = (NDESC); \
        if (nd_->data) { \
            const uint32_t _hs = (uint32_t)(HEADS), _blk = 128u; \
            const uint32_t _gx = (_hs + _blk - 1u) / _blk; \
            for (uint32_t _ro = 0; _ro < rows; _ro += 65535u) { \
                const uint32_t _rem = rows - _ro, _chunk = _rem < 65535u ? _rem : 65535u; \
                dim3 _grid(_gx, _chunk); \
                ikc_real_qk_norm<<<_grid, _blk, 0, stream>>>((float *)(BUF), (const float *)nd_->data, \
                    (uint32_t)(STRIDE), hd, _hs, rows, o->rms_eps, _ro); \
            } \
            CHECK_L(); \
        } \
    } while (0)
#define RMSNORM_RUN(WP, INP, OUTP) do { \
        const float *w_ = (const float *)(WP); \
        for (uint32_t _ro = 0; _ro < rows; _ro += 65535u) { \
            const uint32_t _rem = rows - _ro, _chunk = _rem < 65535u ? _rem : 65535u; \
            dim3 _grid(1u, _chunk); \
            ikc_real_rmsnorm<<<_grid, 1, 0, stream>>>((INP), w_, (OUTP), H, rows, o->rms_eps, _ro); \
        } \
        CHECK_L(); \
    } while (0)

    for (uint32_t l = 0; l < d->layer_end - d->layer_begin; ++l) {
        const IkcRealLayerDesc *L = &o->real_layers[l];
        const uint64_t layer_off = (uint64_t)l * d->slots * d->kv_tokens * row_elems;
        uint64_t n1;

        /* 1. Pre-attn RMSNorm */
        RMSNORM_RUN(L->attn_norm.data, x, xn);

        /* 2. Q/K/V projections + optional bias */
        MV_RUN(&L->wq, xn, q, q_dim, H);
        MV_RUN(&L->wk, xn, k, kv_dim, H);
        MV_RUN(&L->wv, xn, v, kv_dim, H);
        BIAS_RUN(&L->bq, q, q_dim);
        BIAS_RUN(&L->bk, k, kv_dim);
        BIAS_RUN(&L->bv, v, kv_dim);

        /* 2b. Optional per-head QK RMSNorm before RoPE */
        QK_NORM_RUN(&L->attn_q_norm, q, q_dim, n_heads);
        QK_NORM_RUN(&L->attn_k_norm, k, kv_dim, kv_heads);

        /* 3. RoPE on Q and K */
        n1 = (uint64_t)rows * n_heads * (hd / 2u);
        ikc_real_rope<<<grid_1d_u32(n1, 256u), 256u, 0, stream>>>(
            q, q_dim, n_heads, hd, rows, position, o->rope_theta, o->rope_neox);
        CHECK_L();
        n1 = (uint64_t)rows * kv_heads * (hd / 2u);
        ikc_real_rope<<<grid_1d_u32(n1, 256u), 256u, 0, stream>>>(
            k, kv_dim, kv_heads, hd, rows, position, o->rope_theta, o->rope_neox);
        CHECK_L();

        /* 4. KV cache store */
        n1 = (uint64_t)rows * kv_dim;
        ikc_tf_kv_store_kernel<<<grid_1d_u32(n1, 256u), 256u, 0, stream>>>(
            k, v, (uint16_t *)pool->data, kv_dim, rows, d->kv_tokens, position, slot,
            layer_off, k_total_elems, is_fp16);
        CHECK_L();

        /* 5. Causal GQA online softmax */
        n1 = (uint64_t)rows * n_heads;
        ikc_tf_gqa_kernel<<<grid_1d_u32(n1, 128u), 128u, 0, stream>>>(
            q, (const uint16_t *)pool->data, attn, q_dim, hd, kv_heads, rows, position, slot,
            d->kv_tokens, kv_dim, layer_off, k_total_elems, is_fp16);
        CHECK_L();

        /* 6. O projection + residual */
        MV_RUN(&L->wo, attn, g, H, q_dim);
        n1 = (uint64_t)rows * H;
        ikc_tf_residual_kernel<<<grid_1d_u32(n1, 256u), 256u, 0, stream>>>(x, g, n1);
        CHECK_L();

        /* 7. Pre-FFN RMSNorm */
        RMSNORM_RUN(L->ffn_norm.data, x, xn);

        if (n_experts == 0u) {
            /* 8a. Dense SwiGLU + residual with real ffn_dim */
            MV_RUN(&L->w_gate, xn, g, ffn, H);
            MV_RUN(&L->w_up, xn, u, ffn, H);
            n1 = (uint64_t)rows * ffn;
            ikc_tf_swiglu_kernel<<<grid_1d_u32(n1, 256u), 256u, 0, stream>>>(g, u, n1);
            CHECK_L();
            MV_RUN(&L->w_down, g, attn, H, ffn);
            n1 = (uint64_t)rows * H;
            ikc_tf_residual_kernel<<<grid_1d_u32(n1, 256u), 256u, 0, stream>>>(x, attn, n1);
            CHECK_L();
        } else {
            /* 8b. MoE router + ordered top-k expert SwiGLU accumulation */
            size_t gate_rb = 0, up_rb = 0, down_rb = 0;
            uint64_t gate_eb, up_eb, down_eb;
            (void)ikc_real_row_bytes(L->ffn_gate_exps.ggml_type, H, &gate_rb);
            (void)ikc_real_row_bytes(L->ffn_up_exps.ggml_type, H, &up_rb);
            (void)ikc_real_row_bytes(L->ffn_down_exps.ggml_type, efd, &down_rb);
            gate_eb = (uint64_t)gate_rb * (uint64_t)efd;
            up_eb = (uint64_t)up_rb * (uint64_t)efd;
            down_eb = (uint64_t)down_rb * (uint64_t)H;
            ikc_real_moe_router_topk<<<rows, 256u, 0, stream>>>(
                xn, (const float *)L->ffn_router.data, sel_id, sel_w, H, n_experts, top_k, o->real_flags);
            CHECK_L();
            if (cudaMemsetAsync(moe_acc, 0, (size_t)rows * H * sizeof(float), stream) != cudaSuccess) {
                (void)cudaStreamSynchronize(stream);
                FAIL(ARC_KERNEL, "IKRW moe_acc memset failed");
            }
            for (uint32_t slot_j = 0; slot_j < top_k; ++slot_j) {
                MOE_MV_RUN(&L->ffn_gate_exps, xn, g, efd, H, gate_eb, slot_j);
                MOE_MV_RUN(&L->ffn_up_exps, xn, u, efd, H, up_eb, slot_j);
                n1 = (uint64_t)rows * efd;
                ikc_tf_swiglu_kernel<<<grid_1d_u32(n1, 256u), 256u, 0, stream>>>(g, u, n1);
                CHECK_L();
                MOE_MV_RUN(&L->ffn_down_exps, g, attn, H, efd, down_eb, slot_j);
                n1 = (uint64_t)rows * H;
                ikc_moe_weighted_add_kernel<<<grid_1d_u32(n1, 256u), 256u, 0, stream>>>(
                    moe_acc, attn, sel_w, top_k, slot_j, H, rows);
                CHECK_L();
            }
            n1 = (uint64_t)rows * H;
            ikc_tf_residual_kernel<<<grid_1d_u32(n1, 256u), 256u, 0, stream>>>(x, moe_acc, n1);
            CHECK_L();
        }
    }
#undef RMSNORM_RUN
#undef QK_NORM_RUN
#undef BIAS_RUN
#undef MOE_MV_RUN
#undef MV_RUN
#undef CHECK_L
    CUDA_CHECK(cudaEventRecord(e->event, stream));
    e->recorded = 1;
    DONE();
}

/* IKME mode 3 MoE Transformer stack: m.rms_eps/m.rope_theta (interleaved neox=0),
 * RNE 16-bit KV cache, causal online-softmax GQA, top-k router and ordered
 * j = 0..top_k-1 expert SwiGLU weighted residual accumulation. */
static ArcStatus stage_forward_moe(Object *o, Object *b, Object *pool, Object *s, Object *e,
                                   uint32_t rows, uint32_t slot, uint64_t position) {
    const ArcStageDesc *d = &o->desc;
    const IkcMoeManifest *m = &o->moe;
    const uint32_t H = d->hidden, hd = d->head_dim, kv_heads = d->kv_heads;
    const uint32_t kv_dim = kv_heads * hd, n_heads = H / hd, E = m->n_experts, top_k = m->top_k;
    const uint32_t ffn = m->expert_ffn, is_fp16 = d->kv_dtype == ARC_DT_FP16 ? 1u : 0u;
    const uint64_t row_elems = kv_dim, k_total_elems = pool->bytes / 4u;
    const size_t seg = (size_t)o->scratch_elems;
    const size_t gate_eb = (size_t)(H / 256u) * ffn *
        (o->layout == IKC_MOE_LAYOUT_Q4_K ? IKC_Q4_K_BLOCK_BYTES : IKC_Q6_K_BLOCK_BYTES);
    const size_t down_eb = (size_t)(ffn / 256u) * H *
        (o->layout == IKC_MOE_LAYOUT_Q4_K ? IKC_Q4_K_BLOCK_BYTES : IKC_Q6_K_BLOCK_BYTES);
    float *base = (float *)o->scratch;
    float *x = (float *)b->data;
    float *xn = base + 0u * seg, *q = base + 1u * seg, *k = base + 2u * seg, *v = base + 3u * seg;
    float *attn = base + 4u * seg, *o_buf = base + 5u * seg, *g = base + 6u * seg, *u = base + 7u * seg;
    uint32_t *sel_id = (uint32_t *)o->moe_sel_id;
    float *sel_w = (float *)o->moe_sel_w;
    cudaStream_t stream = s->stream;
#define CHECK_L() do { cudaError_t lrc_ = cudaGetLastError(); \
        if (lrc_ != cudaSuccess) { (void)cudaStreamSynchronize(stream); \
            FAIL(ARC_KERNEL, cudaGetErrorString(lrc_)); } } while (0)
#define MATVEC(WP, XP, YP, NOUT, KIN) do { \
        const uint32_t _n = (uint32_t)(NOUT), _k = (uint32_t)(KIN), _blk = 128u; \
        const uint32_t _gx = (_n + _blk - 1u) / _blk; \
        for (uint32_t _ro = 0; _ro < rows; _ro += 65535u) { \
            uint32_t _rem = rows - _ro, _chunk = _rem < 65535u ? _rem : 65535u; \
            dim3 _grid(_gx, _chunk); \
            if (o->layout == IKC_MOE_LAYOUT_Q4_K) \
                ikc_q4_k_forward<<<_grid, _blk, 0, stream>>>((const uint8_t *)(WP), (const float *)(XP), (float *)(YP), (int)_n, (int)_k, (uint32_t)_ro); \
            else \
                ikc_q6_k_matvec<<<_grid, _blk, 0, stream>>>((const uint8_t *)(WP), (const float *)(XP), (float *)(YP), (int)_n, (int)_k, (uint32_t)_ro); \
            CHECK_L(); \
        } \
    } while (0)
#define MOE_MV(WP, XP, YP, NOUT, KIN, EB, J) do { \
        const uint32_t _n = (uint32_t)(NOUT), _k = (uint32_t)(KIN), _blk = 128u; \
        const uint32_t _gx = (_n + _blk - 1u) / _blk; \
        for (uint32_t _ro = 0; _ro < rows; _ro += 65535u) { \
            uint32_t _rem = rows - _ro, _chunk = _rem < 65535u ? _rem : 65535u; \
            dim3 _grid(_gx, _chunk); \
            if (o->layout == IKC_MOE_LAYOUT_Q4_K) \
                ikc_moe_matvec_q4_k_kernel<<<_grid, _blk, 0, stream>>>((const uint8_t *)(WP), (const float *)(XP), (float *)(YP), sel_id, top_k, (uint32_t)(J), _n, _k, (size_t)(EB), (uint32_t)_ro); \
            else \
                ikc_moe_matvec_q6_k_kernel<<<_grid, _blk, 0, stream>>>((const uint8_t *)(WP), (const float *)(XP), (float *)(YP), sel_id, top_k, (uint32_t)(J), _n, _k, (size_t)(EB), (uint32_t)_ro); \
            CHECK_L(); \
        } \
    } while (0)
#define RMSNORM_M(WP, INP, OUTP) do { \
        const float *w_ = (const float *)(WP); \
        for (uint32_t _ro = 0; _ro < rows; _ro += 65535u) { \
            uint32_t _rem = rows - _ro, _chunk = _rem < 65535u ? _rem : 65535u; \
            dim3 _grid(1u, _chunk); \
            ikc_real_rmsnorm<<<_grid, 1u, 0, stream>>>((INP), w_, (OUTP), H, rows, m->rms_eps, _ro); \
            CHECK_L(); \
        } \
    } while (0)

    for (uint32_t l = 0; l < d->layer_end - d->layer_begin; ++l) {
        const MoeLayerDev *L = &o->moe_layers[l];
        const uint64_t layer_off = (uint64_t)l * d->slots * d->kv_tokens * row_elems;
        uint64_t n1;

        RMSNORM_M(L->attn_norm, x, xn);
        MATVEC(L->wq, xn, q, H, H);
        MATVEC(L->wk, xn, k, kv_dim, H);
        MATVEC(L->wv, xn, v, kv_dim, H);

        n1 = (uint64_t)rows * n_heads * (hd / 2u);
        ikc_real_rope<<<grid_1d_u32(n1, 256u), 256u, 0, stream>>>(
            q, H, n_heads, hd, rows, position, m->rope_theta, 0u);
        CHECK_L();
        n1 = (uint64_t)rows * kv_heads * (hd / 2u);
        ikc_real_rope<<<grid_1d_u32(n1, 256u), 256u, 0, stream>>>(
            k, kv_dim, kv_heads, hd, rows, position, m->rope_theta, 0u);
        CHECK_L();

        n1 = (uint64_t)rows * kv_dim;
        ikc_tf_kv_store_kernel<<<grid_1d_u32(n1, 256u), 256u, 0, stream>>>(
            k, v, (uint16_t *)pool->data, kv_dim, rows, d->kv_tokens, position, slot,
            layer_off, k_total_elems, is_fp16);
        CHECK_L();

        n1 = (uint64_t)rows * n_heads;
        ikc_tf_gqa_kernel<<<grid_1d_u32(n1, 128u), 128u, 0, stream>>>(
            q, (const uint16_t *)pool->data, attn, H, hd, kv_heads, rows, position, slot,
            d->kv_tokens, kv_dim, layer_off, k_total_elems, is_fp16);
        CHECK_L();

        MATVEC(L->wo, attn, o_buf, H, H);
        n1 = (uint64_t)rows * H;
        ikc_tf_residual_kernel<<<grid_1d_u32(n1, 256u), 256u, 0, stream>>>(x, o_buf, n1);
        CHECK_L();

        RMSNORM_M(L->ffn_norm, x, xn);
        ikc_moe_router_topk_kernel<<<rows, 64u, 0, stream>>>(
            xn, (const float *)L->w_router, sel_id, sel_w, H, E, top_k, m->flags);
        CHECK_L();

        for (uint32_t j = 0; j < top_k; ++j) {
            MOE_MV(L->w_gate_all, xn, g, ffn, H, gate_eb, j);
            MOE_MV(L->w_up_all, xn, u, ffn, H, gate_eb, j);
            n1 = (uint64_t)rows * ffn;
            ikc_tf_swiglu_kernel<<<grid_1d_u32(n1, 256u), 256u, 0, stream>>>(g, u, n1);
            CHECK_L();
            MOE_MV(L->w_down_all, g, o_buf, H, ffn, down_eb, j);
            n1 = (uint64_t)rows * H;
            ikc_moe_weighted_add_kernel<<<grid_1d_u32(n1, 256u), 256u, 0, stream>>>(
                x, o_buf, sel_w, top_k, j, H, rows);
            CHECK_L();
        }
    }
#undef RMSNORM_M
#undef MOE_MV
#undef MATVEC
#undef CHECK_L
    CUDA_CHECK(cudaEventRecord(e->event, stream));
    e->recorded = 1;
    DONE();
}

static ArcStatus stage_forward(ArcStage stage, ArcBuffer activations, uint32_t rows,
                               uint32_t slot, uint64_t position, ArcStream stream, ArcEvent done) {
    Object *o, *b, *s, *e, *pool;
    const ArcStageDesc *d;
    size_t count;
    uint8_t *in_ptr, *out_ptr, *scratch_ptr;
    LOCK();
    o = lookup(stage, OBJ_STAGE);
    b = lookup(activations, OBJ_BUFFER);
    s = lookup(stream, OBJ_STREAM);
    e = lookup(done, OBJ_EVENT);
    pool = lookup(o ? o->pool : 0, OBJ_POOL);
    REQUIRE(o && b && s && e && pool);
    REQUIRE(o->owner == b->owner && o->owner == s->owner && o->owner == e->owner);
    d = &o->desc;
    if (d->wire_dtype != ARC_DT_FP32) FAIL(ARC_INVALID, "stage wire_dtype must be FP32");
    if (!mode_shape_valid(o->layout, o->mode, d) || pool->layout != o->layout || pool->mode != o->mode)
        FAIL(ARC_INVALID, "hidden_size, stage layout or mode is incompatible");
    if (!rows || rows > d->max_rows) FAIL(ARC_INVALID, "rows out of [1, max_rows] bounds");
    if (slot >= d->slots) FAIL(ARC_INVALID, "slot out of bounds");
    if (position > d->kv_tokens || rows > d->kv_tokens - position)
        FAIL(ARC_INVALID, "position + rows exceeds kv_tokens bounds");
    if ((uint64_t)rows * d->hidden > SIZE_MAX / sizeof(float))
        FAIL(ARC_INVALID, "activation byte count overflow");
    count = (size_t)rows * (size_t)d->hidden;
    if (b->bytes < count * sizeof(float))
        FAIL(ARC_INVALID, "activation buffer smaller than rows*hidden*4");
    if ((uint64_t)rows * d->hidden > o->scratch_elems)
        FAIL(ARC_INVALID, "stage scratch capacity exceeded");

    CUDA_CHECK(cudaSetDevice(s->dev_index));
    scratch_ptr = (uint8_t *)o->scratch;
    in_ptr = (uint8_t *)b->data;
    out_ptr = scratch_ptr;

    if (o->mode == IKC_STAGE_MODE_TRANSFORMER) {
        if ((uint64_t)rows * (uint64_t)d->hidden > UINT32_MAX)
            FAIL(ARC_INVALID, "Transformer activation index exceeds uint32");
        return stage_forward_tf(o, b, pool, s, e, rows, slot, position);
    }
    if (o->mode == IKC_STAGE_MODE_MOE_TF) {
        if ((uint64_t)rows * (uint64_t)d->hidden > UINT32_MAX ||
            (uint64_t)rows * (uint64_t)o->moe.expert_ffn > UINT32_MAX)
            FAIL(ARC_INVALID, "MoE activation index exceeds uint32");
        return stage_forward_moe(o, b, pool, s, e, rows, slot, position);
    }
    if (o->mode == IKC_STAGE_MODE_REAL_TF) {
        uint32_t max_dim = o->ffn_dim > d->hidden ? o->ffn_dim : d->hidden;
        if (o->q_dim > max_dim) max_dim = o->q_dim;
        if (o->expert_ffn_dim > max_dim) max_dim = o->expert_ffn_dim;
        if (o->layout != IKC_REAL_LAYOUT_TAG || pool->layout != IKC_REAL_LAYOUT_TAG)
            FAIL(ARC_INVALID, "IKRW stage or pool layout invalid");
        if ((uint64_t)rows * max_dim > UINT32_MAX)
            FAIL(ARC_INVALID, "IKRW activation index exceeds uint32");
        return stage_forward_real(o, b, pool, s, e, rows, slot, position);
    }

    for (uint32_t l = 0; l < o->layer_count; ++l) {
        const uint32_t n = d->hidden;
        const uint32_t block = 128u;
        const uint32_t gx = (n + block - 1u) / block;
        for (uint32_t row_off = 0; row_off < rows; row_off += 65535u) {
            const uint32_t rem = rows - row_off;
            const uint32_t chunk = rem < 65535u ? rem : 65535u;
            dim3 grid(gx, chunk);
            if (o->layout == ARCANE_IKC_LAYOUT_Q4_K_PACKED)
                ikc_q4_k_forward<<<grid, block, 0, s->stream>>>(
                    (const uint8_t *)o->layers[l].dev_packed, (const float *)in_ptr, (float *)out_ptr, (int)n, (int)n, (uint32_t)row_off);
            else if (o->layout == ARCANE_IKC_LAYOUT_Q6_K_PACKED)
                ikc_q6_k_matvec<<<grid, block, 0, s->stream>>>(
                    (const uint8_t *)o->layers[l].dev_packed, (const float *)in_ptr, (float *)out_ptr, (int)n, (int)n, (uint32_t)row_off);
            else
                ikc_q8_0_planar_gemv_f32_kernel<<<grid, block, 0, s->stream>>>(
                    (const uint8_t *)o->layers[l].dev_packed, (const float *)in_ptr, (float *)out_ptr, (int)n, (int)n, (uint32_t)row_off);
        }
        cudaError_t lrc = cudaGetLastError();
        if (lrc != cudaSuccess) {
            /* Stop submissions on execution failure; caller drains/quarantines. */
            (void)cudaStreamSynchronize(s->stream);
            FAIL(ARC_KERNEL, cudaGetErrorString(lrc));
        }

        const uint64_t row_elems = (uint64_t)d->kv_heads * d->head_dim;
        const uint64_t layer_off = (uint64_t)l * d->slots * d->kv_tokens * row_elems;
        const uint64_t kv_items = (uint64_t)rows * row_elems;
        const uint32_t kv_block = 256u;
        const uint32_t kv_grid = (uint32_t)((kv_items + kv_block - 1u) / kv_block);
        ikc_kv_observe_f32_kernel<<<kv_grid, kv_block, 0, s->stream>>>(
            (uint16_t *)pool->data, (const float *)out_ptr, pool->bytes, row_elems, layer_off,
            (uint64_t)slot, d->kv_tokens, position, rows, d->hidden, l);
        lrc = cudaGetLastError();
        if (lrc != cudaSuccess) {
            (void)cudaStreamSynchronize(s->stream);
            FAIL(ARC_KERNEL, cudaGetErrorString(lrc));
        }

        in_ptr = out_ptr;
        out_ptr = (out_ptr == scratch_ptr) ? (uint8_t *)b->data : scratch_ptr;
    }
    if (in_ptr != (uint8_t *)b->data) {
        CUDA_CHECK(cudaMemcpyAsync(b->data, in_ptr, count * sizeof(float),
                                   cudaMemcpyDeviceToDevice, s->stream));
    }
    CUDA_CHECK(cudaEventRecord(e->event, s->stream));
    e->recorded = 1;
    DONE();
}

/* Optional lm_head_v1 capability: last-row RMSNorm + full-vocab argmax of
 * activations[(rows-1)*hidden .. rows*hidden) for IKRW v3 stages. */
static ArcStatus lm_head_argmax(ArcStage stage, ArcBuffer activations, uint32_t rows,
                                ArcStream stream, ArcEvent done,
                                uint32_t *best_id_out, float *best_logit_out) {
    Object *o, *b, *s, *e;
    const ArcStageDesc *d;
    uint32_t H, best_id = 0u, bad = 0u;
    float best_logit = 0.0f;
    uint8_t *lm_out;
    const float *x_last;
    cudaEvent_t read_ev;
    uint64_t deadline;
    cudaError_t lrc;
    LOCK();
    if (g_quarantined) FAIL(ARC_DRIVER, "plugin quarantined");
    o = lookup(stage, OBJ_STAGE);
    b = lookup(activations, OBJ_BUFFER);
    s = lookup(stream, OBJ_STREAM);
    e = lookup(done, OBJ_EVENT);
    REQUIRE(o && b && s && e && best_id_out && best_logit_out);
    REQUIRE(valid_host_range(best_id_out, sizeof(*best_id_out)) &&
            valid_host_range(best_logit_out, sizeof(*best_logit_out)));
    if (o->in_flight_quarantined) FAIL(ARC_DRIVER, "stage has quarantined in-flight work");
    REQUIRE(o->owner == b->owner && o->owner == s->owner && o->owner == e->owner);
    d = &o->desc;
    H = d->hidden;
    if (o->mode != IKC_STAGE_MODE_REAL_TF || o->layout != IKC_REAL_LAYOUT_TAG ||
        !o->lm_g_count || !o->lm_head_dev.data || !o->lm_output_norm.data ||
        !o->lm_xn || !o->lm_part_val || !o->lm_part_id || !o->lm_part_bad || !o->lm_out ||
        !o->lm_out_host || !o->lm_read_ev)
        FAIL(ARC_INVALID, "stage does not have IKRW v3 lm_head_v1 weights");
    if (!rows || rows > d->max_rows || d->wire_dtype != ARC_DT_FP32)
        FAIL(ARC_INVALID, "lm_head rows out of [1, max_rows] or wire_dtype not FP32");
    if ((uint64_t)rows * H > SIZE_MAX / sizeof(float))
        FAIL(ARC_INVALID, "lm_head activation byte count overflow");
    if (b->bytes < (uint64_t)rows * H * sizeof(float))
        FAIL(ARC_INVALID, "lm_head activation buffer smaller than rows*hidden*4");

    CUDA_CHECK(cudaSetDevice(s->dev_index));
    lm_out = (uint8_t *)o->lm_out;
    x_last = (const float *)b->data + (size_t)(rows - 1u) * (size_t)H;
    ikc_lm_rmsnorm_kernel<<<1u, 256u, 0, s->stream>>>(
        x_last, (const float *)o->lm_output_norm.data, (float *)o->lm_xn,
        (uint32_t *)(lm_out + 8), H, o->rms_eps);
    lrc = cudaGetLastError();
    if (lrc != cudaSuccess) {
        /* Abort immediately: do not enqueue dependent kernels after launch error. */
        FAIL(ARC_KERNEL, cudaGetErrorString(lrc));
    }
    ikc_lm_argmax_kernel<<<o->lm_g_count, 64u, 0, s->stream>>>(
        (const uint8_t *)o->lm_head_dev.data, (const float *)o->lm_xn,
        o->lm_head_dev.ggml_type, o->lm_head_dev.rows, H,
        (float *)o->lm_part_val, (uint32_t *)o->lm_part_id, (uint32_t *)o->lm_part_bad);
    lrc = cudaGetLastError();
    if (lrc != cudaSuccess) {
        FAIL(ARC_KERNEL, cudaGetErrorString(lrc));
    }
    ikc_lm_reduce_final_kernel<<<1u, 1u, 0, s->stream>>>(
        (const float *)o->lm_part_val, (const uint32_t *)o->lm_part_id,
        (const uint32_t *)o->lm_part_bad, o->lm_g_count,
        (uint32_t *)lm_out, (float *)(lm_out + 4), (uint32_t *)(lm_out + 8));
    lrc = cudaGetLastError();
    if (lrc != cudaSuccess) {
        FAIL(ARC_KERNEL, cudaGetErrorString(lrc));
    }
    lrc = cudaMemcpyAsync(o->lm_out_host, o->lm_out, 3u * sizeof(uint32_t),
                          cudaMemcpyDeviceToHost, s->stream);
    if (lrc != cudaSuccess) return fail_cuda(status_for_cuda(lrc), "cudaMemcpyAsync lm_out_host", lrc);
    read_ev = o->lm_read_ev;
    lrc = cudaEventRecord(read_ev, s->stream);
    if (lrc != cudaSuccess) return fail_cuda(ARC_DRIVER, "cudaEventRecord lm read", lrc);

    if (!monotonic_ns_checked(&deadline)) {
        g_quarantined = 1;
        o->in_flight_quarantined = 1;
        FAIL(ARC_DRIVER, "clock_gettime failed starting lm_head poll; backend quarantined");
    }
    deadline = deadline > UINT64_MAX - UINT64_C(120000000000)
             ? UINT64_MAX : deadline + UINT64_C(120000000000);
    UNLOCK();

    for (;;) {
        uint64_t now_ns = 0;
        lrc = cudaEventQuery(read_ev);
        if (lrc == cudaSuccess) break;
        if (lrc != cudaErrorNotReady) {
            Object *oq;
            LOCK();
            g_quarantined = 1;
            oq = lookup(stage, OBJ_STAGE);
            if (oq) oq->in_flight_quarantined = 1;
            return fail_cuda(ARC_DRIVER, "cudaEventQuery lm read", lrc);
        }
        if (!monotonic_ns_checked(&now_ns)) {
            Object *oq;
            LOCK();
            g_quarantined = 1;
            oq = lookup(stage, OBJ_STAGE);
            if (oq) oq->in_flight_quarantined = 1;
            FAIL(ARC_DRIVER, "clock_gettime failed during lm_head poll; backend quarantined");
        }
        if (now_ns >= deadline) {
            Object *oq;
            LOCK();
            g_quarantined = 1;
            oq = lookup(stage, OBJ_STAGE);
            if (oq) oq->in_flight_quarantined = 1;
            FAIL(ARC_TIMEOUT, "lm_head readback timed out");
        }
        sleep_ns(UINT64_C(100000)); /* 100 us */
    }

    LOCK();
    o = lookup(stage, OBJ_STAGE);
    s = lookup(stream, OBJ_STREAM);
    e = lookup(done, OBJ_EVENT);
    if (!o || !s || !e) FAIL(ARC_INVALID, "lm_head handle released during readback");
    best_id = o->lm_out_host[0];
    memcpy(&best_logit, &o->lm_out_host[1], sizeof(best_logit));
    bad = o->lm_out_host[2];
    lrc = cudaEventRecord(e->event, s->stream);
    if (lrc != cudaSuccess) return fail_cuda(ARC_DRIVER, "cudaEventRecord lm done", lrc);
    e->recorded = 1;
    if (bad != 0u || !isfinite(best_logit) || best_id >= o->lm_head_dev.rows)
        FAIL(ARC_INVALID, "lm_head produced non-finite logit or bad flag");
    *best_id_out = best_id;
    *best_logit_out = best_logit;
    DONE();
}

static ArcStatus query(ArcDevice dev, const char *key, void *value, uint32_t *bytes) {
    static const ArcKvSnapshotV1 snapshots = {
        sizeof(ArcKvSnapshotV1), ARCANE_BACKEND_ABI_V1, snap_bytes, snap_save, snap_restore
    };
    static const IkcLmHeadV1 lm_head_cap = {
        sizeof(IkcLmHeadV1), ARCANE_BACKEND_ABI_V1, lm_head_argmax
    };
    static const uint32_t vendor = IKC_CUDA_VENDOR_ENUM;
    static const uint64_t caps = IKC_CUDA_CAPS;
    static const uint64_t layouts = IKC_CUDA_LAYOUTS;
    const void *src = NULL;
    uint32_t n = 0;
    LOCK();
    REQUIRE(lookup(dev, OBJ_DEVICE) && key && bytes);
    if (strcmp(key, "vendor") == 0) { src = &vendor; n = sizeof(vendor); }
    else if (strcmp(key, "capability_flags") == 0) { src = &caps; n = sizeof(caps); }
    else if (strcmp(key, "supported_layouts_mask") == 0) { src = &layouts; n = sizeof(layouts); }
    else if (strcmp(key, "kv_snapshot_v1") == 0) { src = &snapshots; n = sizeof(snapshots); }
    else if (strcmp(key, IKC_LM_HEAD_CAP_KEY) == 0) { src = &lm_head_cap; n = sizeof(lm_head_cap); }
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
    ARCANE_BACKEND_ABI_V1, sizeof(ArcBackendV1), IKC_CUDA_BACKEND_NAME,
    probe, device_info, open_device, close_device, mem_info, allocate, deallocate,
    pin_alloc, pin_free, h2d, d2h, stream_create, stream_destroy, event_create,
    event_destroy, event_record, stream_wait_event, event_wait, synchronize,
    kv_pool_create, pool_destroy, stage_open, stage_close, stage_forward, query, last_error
};

ARCANE_BACKEND_EXPORT const ArcBackendV1 *arcane_backend_get_v1(uint32_t requested_abi) {
    return requested_abi == ARCANE_BACKEND_ABI_V1 ? &g_table : NULL;
}
