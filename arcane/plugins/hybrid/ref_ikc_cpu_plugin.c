/*
 * ref_ikc_cpu_plugin.c — Phase 2 reference ArcBackendV1 plugin executing real IKC
 * q8_0-planar quantized matrix-vector products on host CPU.
 *
 * Compile two differently branded builds to emulate heterogeneous backends:
 *   -DREF_IKC_VENDOR_ENUM=ARCANE_VENDOR_NVIDIA_CUDA \
 *   -DREF_IKC_BACKEND_NAME='"ref_ikc_cuda"' -DREF_IKC_DEVICE_NAME='"Mock-IKC-CUDA"'
 *   -DREF_IKC_VENDOR_ENUM=ARCANE_VENDOR_AMD_HIP \
 *   -DREF_IKC_BACKEND_NAME='"ref_ikc_hip"' -DREF_IKC_DEVICE_NAME='"Mock-IKC-HIP"'
 *
 * PHASE 2 CUDA / HIP PLUGIN SKELETON MAP
 * -------------------------------------
 * Section 1 (identity & capabilities): probe, device_info, mem_info, query_capabilities.
 *   Replace vendor/VRAM/BDF strings with cuDeviceGet / hipDeviceGet and native name.
 * Section 2 (handle table): mutex-protected opaque 64-bit integer tokens. Forged
 *   pointers are looked up by integer ID and kind and NEVER dereferenced.
 * Section 3 (device lifecycle): open / close (close fails while children exist).
 * Section 4 (memory & pinned host): alloc / free / host_pin_alloc / host_pin_free.
 *   Replace posix_memalign/calloc with cuMemAlloc / hipMalloc and cuMemHostAlloc.
 * Section 5 (stream / event): stream_create/destroy, event_create/destroy/record,
 *   stream_wait_event, event_wait, synchronize. Work is synchronous here and marks
 *   the submitted event complete, matching the V1 submission contract.
 * Section 6 (DMA): h2d_async / d2h_async copy between tracked device buffers and
 *   host memory, bounds-checking any overlapping tracked pinned allocation, then
 *   mark the event recorded.
 * Section 7 (KV pool + snapshots): 16-bit KV pools (BF16/FP16 only), snapshot via
 *   query_capabilities("kv_snapshot_v1") returning ArcKvSnapshotV1 (bytes/save/restore).
 * Section 8 (stage weights & quantized forward): stage_open copies ArcStageDesc and
 *   packs per-layer [N][K] weights with ikc_q8_0_planar_pack into packed layout
 *   ([N][K] int8 codes at offset 0, [N][K/32] FP16 scales at offset N*K).
 *   stage_forward validates shape/stride/bounds and computes, per layer in
 *   [layer_begin, layer_end), the in-place matvec:
 *     y[n] = sum_k dequant_fp16(scale[n, k/32]) * qs[n, k] * x[k]
 *   using exact FP16->FP32 conversion (normals, subnormals, zero, +-Inf, NaN).
 *
 * Optional ArcStageDesc.weight_manifest convention (extra_params registration):
 *   NULL manifest with weight_manifest_bytes == 0 selects deterministic built-in
 *   weights seeded by global layer index and hidden size. Non-NULL manifest must
 *   have weight_manifest_bytes == sizeof(RefIkcWeightManifest), magic == 'IKCM'
 *   (0x4D434B49) and struct_size == sizeof(RefIkcWeightManifest); its seed field
 *   XORs the per-layer seed, and reserved selects the layout (0 = q8_0-planar,
 *   ARCANE_IKC_LAYOUT_Q4_K_PACKED (3) = row-major Q4_K super-blocks; hidden % 256
 *   == 0 required for Q4_K). The manifest bytes are copied/consumed at open.
 */
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#pragma STDC FP_CONTRACT OFF
#pragma GCC diagnostic pop
#define _POSIX_C_SOURCE 200809L
#define ARCANE_BACKEND_BUILD_PLUGIN
#include "arcane_backend_abi.h"
#include "ikc_q8_0_planar.h"
#include "ikc_q4_k_common.h"
#include "ikc_q6_k_common.h"
#include "ikc_transformer_common.h"
#include "ikc_real_weights_common.h"
#include "ikc_moe_common.h"

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef REF_IKC_VENDOR_ENUM
#define REF_IKC_VENDOR_ENUM ARCANE_VENDOR_MOCK
#endif
#ifndef REF_IKC_BACKEND_NAME
#define REF_IKC_BACKEND_NAME "ref_ikc_cpu"
#endif
#ifndef REF_IKC_DEVICE_NAME
#define REF_IKC_DEVICE_NAME "Ref-IKC-CPU"
#endif
#ifndef REF_IKC_DEVICE_VRAM_GIB
#define REF_IKC_DEVICE_VRAM_GIB 16
#endif
#ifndef REF_IKC_BANDWIDTH_GBPS
/* Vendor tags are C enum constants, not preprocessor macros. */
#define REF_IKC_BANDWIDTH_GBPS (REF_IKC_VENDOR_ENUM == ARCANE_VENDOR_NVIDIA_CUDA ? 600u : \
                               REF_IKC_VENDOR_ENUM == ARCANE_VENDOR_AMD_HIP ? 512u : 450u)
#endif

#define REF_IKC_TOTAL_BYTES (UINT64_C(1024) * 1024 * 1024 * (uint64_t)(REF_IKC_DEVICE_VRAM_GIB))
#define REF_IKC_CAPS (ARCANE_CAP_PINNED_HOST | ARCANE_CAP_ASYNC_DMA | ARCANE_CAP_KV_SNAPSHOT | \
                      ARCANE_CAP_STAGE_FORWARD | ARCANE_CAP_BF16 | ARCANE_CAP_FP16 | \
                      ARCANE_CAP_MOE_STAGE)
#define REF_IKC_LAYOUTS (ARCANE_IKC_LAYOUT_BIT(ARCANE_IKC_LAYOUT_Q8_0_PLANAR_V0) | \
                         ARCANE_IKC_LAYOUT_BIT(ARCANE_IKC_LAYOUT_Q4_K_PACKED) | \
                         ARCANE_IKC_LAYOUT_BIT(ARCANE_IKC_LAYOUT_Q6_K_PACKED) | \
                         ARCANE_IKC_LAYOUT_BIT(ARCANE_IKC_LAYOUT_ROW_MAJOR))
#define REF_IKC_MANIFEST_MAGIC 0x4D434B49u /* "IKCM" */
#define REF_IKC_MAX_KV_POOL_BYTES (UINT64_C(512) << 20)

typedef struct RefIkcWeightManifest {
    uint32_t struct_size;
    uint32_t magic;
    uint32_t seed;
    uint32_t reserved;
} RefIkcWeightManifest;

enum ObjKind { OBJ_DEVICE = 1, OBJ_STREAM, OBJ_EVENT, OBJ_BUFFER, OBJ_PIN, OBJ_POOL, OBJ_STAGE };

typedef struct LayerPacked {
    uint8_t *packed; /* [N][K] int8 codes, then [N][K/32] uint16 LE FP16 scales */
    size_t bytes;
} LayerPacked;

typedef struct MoeLayerWeights {
    float *attn_norm;     /* F32 [H] */
    float *ffn_norm;      /* F32 [H] */
    uint8_t *wq;          /* Q4_K / Q6_K [H][H] */
    uint8_t *wk;          /* Q4_K / Q6_K [kv_dim][H] */
    uint8_t *wv;          /* Q4_K / Q6_K [kv_dim][H] */
    uint8_t *wo;          /* Q4_K / Q6_K [H][H] */
    float *w_router;      /* F32 [E][H] */
    uint8_t *w_gate_all;  /* [E][expert_ffn][H] */
    uint8_t *w_up_all;    /* [E][expert_ffn][H] */
    uint8_t *w_down_all;  /* [E][H][expert_ffn] */
} MoeLayerWeights;

typedef struct Object {
    enum ObjKind kind;
    uint64_t id, owner, bytes;
    void *data; /* device/pool bytes, pinned host memory, or per-kind aux struct */
    ArcStageDesc desc;
    LayerPacked *layers;
    uint32_t layer_count;
    ArcKvPool pool;
    uint32_t seed;
    uint32_t layout;
    uint32_t mode;
    float *norms; /* mode 1: [2 * n_layers * hidden] host FP32 norm weights */
    IkcRealLayerDesc *real_layers; /* mode 2: owned host tensor copies per local layer */
    uint32_t real_layer_count;
    IkcRealTensorDesc output_norm, lm_head; /* mode 2 optional: owned host tensor copies */
    uint32_t vocab_size, has_lm_head;
    uint32_t ffn_dim, n_heads, rope_neox, real_flags;
    uint32_t n_experts, top_k, expert_ffn_dim, q_dim;
    float rms_eps, rope_theta;
    IkcMoeManifest moe; /* mode 3 pool & stage manifest copy */
    MoeLayerWeights *moe_layers;
    int recorded;
    struct Object *next;
} Object;

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static Object *g_objects;
static uint64_t g_next_token = UINT64_C(0x100000);
static __thread char g_error[256];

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
    int at_pin_end = 0;
    if (!ptr || !n || n > UINTPTR_MAX - p) return 0;
    for (o = g_objects; o; o = o->next) {
        uintptr_t base, end;
        if (o->kind != OBJ_PIN) continue;
        base = (uintptr_t)o->data;
        end = base + o->bytes;
        if (p >= base && p < end) return n <= end - p;
        if (p < base && p + n > base) return 0;
        /* A pointer equal to pin A's end may still be pin B's base when two
         * pins are adjacent: defer rejection until every pin was checked so
         * list order never rejects a valid range inside pin B. */
        if (p == end) at_pin_end = 1;
    }
    return !at_pin_end;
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

static void free_object(Object *o) {
    Object **link = &g_objects;
    uint32_t i;
    while (*link && *link != o) link = &(*link)->next;
    if (*link) *link = o->next;
    free((void *)o->lm_head.data);
    free((void *)o->output_norm.data);
    if (o->layers) {
        for (i = 0; i < o->layer_count; ++i) free(o->layers[i].packed);
        free(o->layers);
    }
    if (o->real_layers) {
        for (i = 0; i < o->real_layer_count; ++i) {
            unsigned j;
            for (j = 0; j < 18u; ++j)
                free((void *)real_slot(&o->real_layers[i], j)->data);
        }
        free(o->real_layers);
    }
    if (o->moe_layers) {
        for (i = 0; i < o->layer_count; ++i) {
            MoeLayerWeights *mw = &o->moe_layers[i];
            free(mw->attn_norm);
            free(mw->ffn_norm);
            free(mw->wq);
            free(mw->wk);
            free(mw->wv);
            free(mw->wo);
            free(mw->w_router);
            free(mw->w_gate_all);
            free(mw->w_up_all);
            free(mw->w_down_all);
        }
        free(o->moe_layers);
    }
    free(o->norms);
    free(o->data);
    free(o);
}

static uint64_t available_vram(void) {
    uint64_t used = 0;
    Object *o;
    for (o = g_objects; o; o = o->next)
        if ((o->kind == OBJ_BUFFER || o->kind == OBJ_POOL || o->kind == OBJ_STAGE) && o->bytes <= UINT64_MAX - used)
            used += o->bytes;
    return used >= REF_IKC_TOTAL_BYTES ? 0 : REF_IKC_TOTAL_BYTES - used;
}

static Object *new_object(enum ObjKind kind, ArcDevice owner, uint64_t bytes, int zero) {
    Object *o;
    if (bytes > SIZE_MAX) return NULL;
    o = (Object *)calloc(1, sizeof(*o));
    if (!o) return NULL;
    if (bytes) {
        o->data = zero ? calloc(1, (size_t)bytes) : malloc((size_t)bytes);
        if (!o->data) { free(o); return NULL; }
        if (!zero) memset(o->data, 0, (size_t)bytes);
    }
    o->kind = kind;
    o->owner = owner;
    o->bytes = bytes;
    o->id = g_next_token++;
    o->next = g_objects;
    g_objects = o;
    return o;
}

/* IEEE-754 binary16 (uint16 bits) -> binary32 float: normals, subnormals,
 * signed zero, +-Inf and quiet NaN (payload preserved, quieted). */
static float ref_fp16_to_fp32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t bits;
    float out;
    if (e == 0u) {
        if (m == 0u) {
            bits = s;
        } else {
            int shift = 0;
            while ((m & 0x400u) == 0u) { m <<= 1; ++shift; }
            m &= 0x3FFu;
            bits = s | ((uint32_t)(127 - 14 - shift) << 23) | (m << 13);
        }
    } else if (e == 31u) {
        bits = s | 0x7F800000u | (m << 13);
        if (m) bits |= 0x00400000u;
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    memcpy(&out, &bits, sizeof(out));
    return out;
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
                                uint32_t base_seed, size_t *bytes_out) {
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
                               base_seed ^ (n * 0x85EBCA6Bu))) {
            free(packed);
            return NULL;
        }
    }
    *bytes_out = bytes;
    return packed;
}

static const uint32_t TF_MAT_ROLES[IKC_TF_M_COUNT] = {
    IKC_TF_ROLE_WQ, IKC_TF_ROLE_WK, IKC_TF_ROLE_WV, IKC_TF_ROLE_WO,
    IKC_TF_ROLE_WGATE, IKC_TF_ROLE_WUP, IKC_TF_ROLE_WDOWN
};

/* Build one mode-1 projection matrix [n_out][k_cols] with role-mixed row seeds. */
static uint8_t *build_tf_mat(uint32_t layout, uint32_t n_out, uint32_t k_cols,
                             uint32_t gl, uint32_t role, uint32_t base_seed,
                             size_t *bytes_out) {
    size_t row_bytes;
    size_t bytes = 0;
    uint8_t *packed;
    uint32_t n;
    uint32_t role_seed = ikc_tf_role_seed(base_seed, role);
    *bytes_out = 0;
    if (layout == ARCANE_IKC_LAYOUT_Q4_K_PACKED) {
        if (!ikc_q4_k_layer_bytes(n_out, k_cols, &bytes)) return NULL;
    } else if (layout == ARCANE_IKC_LAYOUT_Q6_K_PACKED) {
        if (!ikc_q6_k_layer_bytes(n_out, k_cols, &bytes)) return NULL;
    } else return NULL;
    packed = (uint8_t *)malloc(bytes);
    if (!packed) return NULL;
    row_bytes = (size_t)(k_cols / 256u) *
                (layout == ARCANE_IKC_LAYOUT_Q4_K_PACKED ? IKC_Q4_K_BLOCK_BYTES
                                                         : IKC_Q6_K_BLOCK_BYTES);
    for (n = 0; n < n_out; ++n) {
        uint32_t row_seed = role_seed ^ (n * 0x85EBCA6Bu);
        int ok = layout == ARCANE_IKC_LAYOUT_Q4_K_PACKED
            ? ikc_tf_q4_k_fill_row(packed + (size_t)n * row_bytes, gl, k_cols, row_seed)
            : ikc_q6_k_fill_row(packed + (size_t)n * row_bytes, gl, k_cols, row_seed);
        if (!ok) { free(packed); return NULL; }
    }
    *bytes_out = bytes;
    return packed;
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
    if (!d || !d->weight_manifest || d->weight_manifest_bytes != sizeof(IkcMoeManifest))
        return 0;
    if (!valid_host_range(d->weight_manifest, sizeof(IkcMoeManifest))) return 0;
    memcpy(&m, d->weight_manifest, sizeof(m));
    return m.magic == IKC_MOE_MANIFEST_MAGIC;
}

static uint8_t *moe_build_qmat(uint32_t layout, uint32_t n_out, uint32_t k_cols,
                               uint32_t gl, uint32_t role, uint32_t expert_idx,
                               uint32_t seed, uint64_t *bytes_out) {
    uint64_t bytes = 0;
    uint8_t *p;
    *bytes_out = 0;
    if (!ikc_moe_mat_bytes(layout, n_out, k_cols, &bytes) || bytes > SIZE_MAX) return NULL;
    p = (uint8_t *)malloc((size_t)bytes);
    if (!p) return NULL;
    if (!ikc_moe_fill_qmat(p, layout, n_out, k_cols, gl, role, expert_idx, seed)) {
        free(p);
        return NULL;
    }
    *bytes_out = bytes;
    return p;
}

static int real_norm_valid(const IkcRealTensorDesc *t, uint32_t hidden) {
    if (!t || t->ggml_type != IKC_GGML_TYPE_F32 || t->reserved != 0u || !t->data ||
        t->bytes != (uint64_t)hidden * (uint64_t)sizeof(float))
        return 0;
    return (t->rows == 1u && t->cols == hidden) || (t->rows == hidden && t->cols == 1u);
}

static int real_layer_valid(const IkcRealLayerDesc *L, const IkcRealWeightManifest *m,
                            uint32_t kv_dim) {
    uint32_t H = m->hidden;
    uint64_t q64 = (uint64_t)m->n_heads * (uint64_t)m->head_dim;
    uint32_t q_dim, efd = m->expert_ffn_dim;
    if (!q64 || q64 > UINT32_MAX) return 0;
    q_dim = (uint32_t)q64;
    if (!real_norm_valid(&L->attn_norm, H) ||
        !ikc_real_tensor_valid(&L->wq, q_dim, H, 0) ||
        !ikc_real_opt_bias_valid(&L->bq, q_dim) ||
        !ikc_real_tensor_valid(&L->wk, kv_dim, H, 0) ||
        !ikc_real_opt_bias_valid(&L->bk, kv_dim) ||
        !ikc_real_tensor_valid(&L->wv, kv_dim, H, 0) ||
        !ikc_real_opt_bias_valid(&L->bv, kv_dim) ||
        !ikc_real_tensor_valid(&L->wo, H, q_dim, 0) ||
        !real_norm_valid(&L->ffn_norm, H) ||
        !ikc_real_opt_norm_valid(&L->attn_q_norm, m->head_dim) ||
        !ikc_real_opt_norm_valid(&L->attn_k_norm, m->head_dim))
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

/* ---------------- Section 1: identity & capabilities ---------------- */

static const char *device_bdf(void) {
    if (REF_IKC_VENDOR_ENUM == ARCANE_VENDOR_NVIDIA_CUDA) return "0000:43:00.0";
    if (REF_IKC_VENDOR_ENUM == ARCANE_VENDOR_AMD_HIP) return "0000:83:00.0";
    return "0000:01:00.0";
}

static ArcStatus probe(uint32_t *count) {
    LOCK();
    REQUIRE(count);
    *count = 1;
    DONE();
}

static ArcStatus device_info(uint32_t index, ArcDeviceInfo *out) {
    uint64_t free_bytes;
    LOCK();
    REQUIRE(index == 0 && out && out->struct_size == sizeof(*out));
    free_bytes = available_vram();
    out->device_index = 0;
    out->name = REF_IKC_DEVICE_NAME;
    out->pci_bdf = device_bdf();
    out->driver_version = "ref-ikc-driver-1";
    out->backend_version = "ref-ikc-1.0";
    out->vram_total = REF_IKC_TOTAL_BYTES;
    out->vram_free = free_bytes;
    out->vram_bandwidth_gbps = (uint64_t)REF_IKC_BANDWIDTH_GBPS;
    out->capability_flags = REF_IKC_CAPS;
    DONE();
}

/* ---------------- Section 3: device lifecycle ---------------- */

static ArcStatus open_device(uint32_t index, ArcDevice *out) {
    Object *o;
    LOCK();
    REQUIRE(index == 0 && out);
    o = new_object(OBJ_DEVICE, 0, 0, 1);
    if (!o) FAIL(ARC_OOM, "device allocation failed");
    *out = o->id;
    DONE();
}

static ArcStatus close_device(ArcDevice dev) {
    Object *o, *c;
    LOCK();
    o = lookup(dev, OBJ_DEVICE);
    REQUIRE(o);
    for (c = g_objects; c; c = c->next)
        if (c->owner == dev) FAIL(ARC_INVALID, "device still has live child handles");
    free_object(o);
    DONE();
}

static ArcStatus mem_info(ArcDevice dev, uint64_t *total, uint64_t *free_bytes) {
    LOCK();
    REQUIRE(lookup(dev, OBJ_DEVICE) && total && free_bytes);
    *total = REF_IKC_TOTAL_BYTES;
    *free_bytes = available_vram();
    DONE();
}

/* ---------------- Section 4: memory & pinned host ---------------- */

static ArcStatus allocate(ArcDevice dev, uint64_t bytes, uint64_t alignment, ArcBuffer *out) {
    Object *o;
    LOCK();
    REQUIRE(lookup(dev, OBJ_DEVICE) && out && bytes > 0);
    REQUIRE(!alignment || !(alignment & (alignment - 1)));
    if (alignment > SIZE_MAX || alignment > REF_IKC_TOTAL_BYTES) FAIL(ARC_INVALID, "invalid alignment");
    if (bytes > REF_IKC_TOTAL_BYTES || bytes > available_vram()) FAIL(ARC_OOM, "device VRAM exhausted");
    if (bytes > SIZE_MAX) FAIL(ARC_OOM, "buffer exceeds host address space");
    o = new_object(OBJ_BUFFER, dev, 0, 1);
    if (!o) FAIL(ARC_OOM, "device buffer allocation failed");
    if (alignment < sizeof(void *)) alignment = sizeof(void *);
    if (posix_memalign(&o->data, (size_t)alignment, (size_t)bytes) != 0) {
        free_object(o);
        FAIL(ARC_OOM, "aligned device buffer allocation failed");
    }
    memset(o->data, 0, (size_t)bytes);
    o->bytes = bytes;
    *out = o->id;
    DONE();
}

static ArcStatus deallocate(ArcDevice dev, ArcBuffer buf) {
    Object *o;
    LOCK();
    o = lookup(buf, OBJ_BUFFER);
    REQUIRE(o && o->owner == dev);
    free_object(o);
    DONE();
}

static ArcStatus pin_alloc(ArcDevice dev, uint64_t bytes, void **out) {
    Object *o;
    LOCK();
    REQUIRE(lookup(dev, OBJ_DEVICE) && out && bytes > 0);
    if (bytes > PTRDIFF_MAX || bytes > REF_IKC_TOTAL_BYTES) FAIL(ARC_OOM, "pin exceeds host address space");
    o = new_object(OBJ_PIN, dev, bytes, 1);
    if (!o) FAIL(ARC_OOM, "pinned host allocation failed");
    *out = o->data;
    DONE();
}

static ArcStatus pin_free(ArcDevice dev, void *ptr) {
    Object *o;
    LOCK();
    REQUIRE(ptr != NULL);
    for (o = g_objects; o; o = o->next)
        if (o->kind == OBJ_PIN && o->owner == dev && o->data == ptr) {
            free_object(o);
            DONE();
        }
    FAIL(ARC_INVALID, "pointer is not an owned pinned allocation base");
}

/* ---------------- Section 5: stream / event ---------------- */

static ArcStatus make_child(ArcDevice dev, enum ObjKind kind, uint64_t *out) {
    Object *o;
    LOCK();
    REQUIRE(lookup(dev, OBJ_DEVICE) && out);
    o = new_object(kind, dev, 0, 1);
    if (!o) FAIL(ARC_OOM, "handle allocation failed");
    *out = o->id;
    DONE();
}

static ArcStatus destroy_simple(uint64_t id, enum ObjKind kind) {
    Object *o, *c;
    LOCK();
    o = lookup(id, kind);
    REQUIRE(o);
    if (kind == OBJ_POOL)
        for (c = g_objects; c; c = c->next)
            if (c->kind == OBJ_STAGE && c->pool == id)
                FAIL(ARC_INVALID, "KV pool still borrowed by a stage");
    free_object(o);
    DONE();
}

static ArcStatus stream_create(ArcDevice d, ArcStream *s) { return make_child(d, OBJ_STREAM, s); }
static ArcStatus event_create(ArcDevice d, ArcEvent *e) { return make_child(d, OBJ_EVENT, e); }
static ArcStatus stream_destroy(ArcStream s) { return destroy_simple(s, OBJ_STREAM); }
static ArcStatus event_destroy(ArcEvent e) { return destroy_simple(e, OBJ_EVENT); }
static ArcStatus pool_destroy(ArcKvPool p) { return destroy_simple(p, OBJ_POOL); }

static ArcStatus event_record(ArcStream stream, ArcEvent event) {
    Object *s, *e;
    LOCK();
    s = lookup(stream, OBJ_STREAM);
    e = lookup(event, OBJ_EVENT);
    REQUIRE(s && e && s->owner == e->owner);
    e->recorded = 1;
    DONE();
}

static ArcStatus stream_wait_event(ArcStream stream, ArcEvent event) {
    Object *s, *e;
    LOCK();
    s = lookup(stream, OBJ_STREAM);
    e = lookup(event, OBJ_EVENT);
    REQUIRE(s && e && s->owner == e->owner && e->recorded);
    DONE();
}

static ArcStatus event_wait(ArcEvent event, uint64_t timeout_ns) {
    Object *e;
    (void)timeout_ns;
    LOCK();
    e = lookup(event, OBJ_EVENT);
    REQUIRE(e && e->recorded);
    DONE();
}

static ArcStatus synchronize(ArcStream stream, uint64_t timeout_ns) {
    (void)timeout_ns;
    LOCK();
    REQUIRE(lookup(stream, OBJ_STREAM));
    DONE();
}

/* ---------------- Section 6: DMA ---------------- */

static ArcStatus copy_dma(ArcStream stream, ArcBuffer buf, const void *host,
                          uint64_t bytes, ArcEvent done, int to_host) {
    Object *s, *b, *e;
    LOCK();
    s = lookup(stream, OBJ_STREAM);
    b = lookup(buf, OBJ_BUFFER);
    e = lookup(done, OBJ_EVENT);
    REQUIRE(s && b && e && s->owner == e->owner && b->owner == s->owner);
    REQUIRE(host && bytes > 0 && bytes <= b->bytes);
    REQUIRE(valid_host_range(host, bytes));
    if (to_host) memcpy((void *)host, b->data, (size_t)bytes);
    else memcpy(b->data, host, (size_t)bytes);
    e->recorded = 1;
    DONE();
}

static ArcStatus h2d(ArcStream s, ArcBuffer b, const void *p, uint64_t n, ArcEvent e) {
    return copy_dma(s, b, p, n, e, 0);
}
static ArcStatus d2h(ArcStream s, void *p, ArcBuffer b, uint64_t n, ArcEvent e) {
    return copy_dma(s, b, p, n, e, 1);
}

/* ---------------- Section 7: KV pool + snapshots ---------------- */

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
    Object *o;
    uint64_t bytes;
    uint32_t seed, layout, mode;
    IkcRealWeightManifest rm;
    IkcMoeManifest mm;
    int is_real, is_moe;
    LOCK();
    REQUIRE(lookup(dev, OBJ_DEVICE) && out && d && d->struct_size == sizeof(*d));
    is_real = is_ikrw_desc(d);
    is_moe = !is_real && is_ikme_desc(d);
    if (!kv_pool_size(d, &bytes)) FAIL(ARC_INVALID, "invalid stage descriptor for 16-bit KV pool");
    memset(&rm, 0, sizeof(rm));
    memset(&mm, 0, sizeof(mm));
    if (is_real) {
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
    } else if (is_moe) {
        memcpy(&mm, d->weight_manifest, sizeof(mm));
        if (!ikc_moe_manifest_valid(&mm, d->layer_begin, d->layer_end, d->hidden,
                                    d->kv_heads, d->head_dim, (uint32_t)d->kv_dtype))
            FAIL(ARC_INVALID, "invalid IKME MoE manifest");
        seed = mm.seed;
        layout = mm.layout;
        mode = IKC_STAGE_MODE_MOE_TF;
    } else {
        if (!valid_manifest(d, &seed, &layout, &mode)) FAIL(ARC_INVALID, "invalid weight manifest");
        if (!mode_shape_valid(layout, mode, d))
            FAIL(ARC_INVALID, "hidden_size or Transformer geometry incompatible with layout/mode");
    }
    if (bytes > available_vram()) FAIL(ARC_OOM, "insufficient free VRAM for KV pool");
    o = new_object(OBJ_POOL, dev, bytes, 1);
    if (!o) FAIL(ARC_OOM, "KV pool allocation failed");
    o->desc = *d;
    o->desc.weight_manifest = NULL;
    o->seed = seed;
    o->layout = layout;
    o->mode = mode;
    if (is_moe) o->moe = mm;
    if (is_real) {
        o->ffn_dim = rm.ffn_dim;
        o->n_heads = rm.n_heads;
        o->rope_neox = (rm.flags & IKC_REAL_FLAG_ROPE_NEOX) ? 1u : 0u;
        o->real_flags = rm.flags;
        o->rms_eps = rm.rms_eps;
        o->rope_theta = rm.rope_theta;
        o->n_experts = rm.n_experts;
        o->top_k = rm.top_k;
        o->expert_ffn_dim = rm.expert_ffn_dim;
        o->q_dim = (uint32_t)((uint64_t)rm.n_heads * (uint64_t)rm.head_dim);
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
    memcpy(dst, o->data, (size_t)bytes);
    DONE();
}

static ArcStatus snap_restore(ArcKvPool pool, const void *src, uint64_t bytes) {
    Object *o;
    LOCK();
    o = lookup(pool, OBJ_POOL);
    REQUIRE(o && bytes == o->bytes && valid_host_range(src, bytes));
    memcpy(o->data, src, (size_t)bytes);
    DONE();
}

/* ---------------- Section 8: stage open & q8_0-planar forward ---------------- */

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
    d = args->desc;
    pool = lookup(args->kv_pool, OBJ_POOL);
    REQUIRE(pool && pool->owner == dev && d && d->struct_size == sizeof(*d));
    is_real = is_ikrw_desc(d);
    is_moe = !is_real && is_ikme_desc(d);
    if (!kv_pool_size(d, &(uint64_t){0})) FAIL(ARC_INVALID, "invalid stage shape or KV/wire dtype");
    memset(&rm, 0, sizeof(rm));
    memset(&mm, 0, sizeof(mm));
    if (is_real) {
        memcpy(&rm, d->weight_manifest, sizeof(rm));
        seed = 0;
        layout = IKC_REAL_LAYOUT_TAG;
        mode = IKC_STAGE_MODE_REAL_TF;
        if (!ikc_real_manifest_header_valid(&rm, d->layer_begin, d->layer_end, d->hidden,
                                            d->kv_heads, d->head_dim, (uint32_t)d->kv_dtype))
            FAIL(ARC_INVALID, "invalid IKRW manifest header");
    } else if (is_moe) {
        memcpy(&mm, d->weight_manifest, sizeof(mm));
        if (!ikc_moe_manifest_valid(&mm, d->layer_begin, d->layer_end, d->hidden,
                                    d->kv_heads, d->head_dim, (uint32_t)d->kv_dtype))
            FAIL(ARC_INVALID, "invalid IKME MoE manifest");
        seed = mm.seed;
        layout = mm.layout;
        mode = IKC_STAGE_MODE_MOE_TF;
    } else {
        if (!valid_manifest(d, &seed, &layout, &mode)) FAIL(ARC_INVALID, "invalid weight manifest");
    }
    if (mode != IKC_STAGE_MODE_MOE_TF && !mode_shape_valid(layout, mode, d))
        FAIL(ARC_INVALID, "hidden_size or Transformer geometry incompatible with layout/mode");
    if (d->model_family != pool->desc.model_family || d->layer_begin != pool->desc.layer_begin ||
        d->layer_end != pool->desc.layer_end || d->hidden != pool->desc.hidden ||
        d->max_rows != pool->desc.max_rows || d->slots != pool->desc.slots ||
        d->kv_tokens != pool->desc.kv_tokens || d->kv_heads != pool->desc.kv_heads ||
        d->head_dim != pool->desc.head_dim || d->kv_dtype != pool->desc.kv_dtype ||
        d->wire_dtype != pool->desc.wire_dtype || pool->seed != seed || pool->layout != layout ||
        pool->mode != mode)
        FAIL(ARC_INVALID, "stage descriptor does not match KV pool descriptor");

    size_t layer_bytes;
    count = d->layer_end - d->layer_begin;
    o = new_object(OBJ_STAGE, dev, 0, 1);
    if (!o) FAIL(ARC_OOM, "stage handle allocation failed");
    o->desc = *d;
    o->desc.weight_manifest = NULL;
    o->pool = pool->id;
    o->seed = seed;
    o->layout = layout;
    o->mode = mode;
    if (is_moe) o->moe = mm;

    if (mode == IKC_STAGE_MODE_MOE_TF) {
        const uint32_t H = d->hidden, kv_dim = d->kv_heads * d->head_dim;
        const uint32_t E = mm.n_experts, ffn = mm.expert_ffn;
        uint64_t mb = 0, layer_wbytes = 0, gate_expert_bytes = 0, up_expert_bytes = 0;
        uint64_t down_expert_bytes = 0, total_wbytes = 0;
        const size_t norm_bytes = (size_t)H * sizeof(float);
        const size_t router_bytes = (size_t)E * (size_t)H * sizeof(float);
        if (pool->mode != IKC_STAGE_MODE_MOE_TF || pool->layout != layout ||
            pool->seed != seed || memcmp(&pool->moe, &mm, sizeof(mm)) != 0) {
            free_object(o);
            FAIL(ARC_INVALID, "MoE pool manifest or mode mismatch");
        }
#define MOE_ADD_MAT(n_out, k_cols) do { \
        if (!ikc_moe_mat_bytes(layout, (n_out), (k_cols), &mb) || mb > UINT64_MAX - layer_wbytes) { \
            free_object(o); FAIL(ARC_INVALID, "MoE matrix size overflow"); \
        } \
        layer_wbytes += mb; \
        } while (0)
        MOE_ADD_MAT(H, H);                 /* wq */
        MOE_ADD_MAT(kv_dim, H);            /* wk */
        MOE_ADD_MAT(kv_dim, H);            /* wv */
        MOE_ADD_MAT(H, H);                 /* wo */
        if (!ikc_moe_mat_bytes(layout, ffn, H, &gate_expert_bytes) ||
            !ikc_moe_mat_bytes(layout, ffn, H, &up_expert_bytes) ||
            !ikc_moe_mat_bytes(layout, H, ffn, &down_expert_bytes)) {
            free_object(o);
            FAIL(ARC_INVALID, "MoE expert matrix size overflow");
        }
        if (gate_expert_bytes > UINT64_MAX / E || down_expert_bytes > UINT64_MAX / E) {
            free_object(o);
            FAIL(ARC_OOM, "MoE expert bank size overflow");
        }
        layer_wbytes += (uint64_t)E * (2u * gate_expert_bytes + down_expert_bytes);
        if ((uint64_t)norm_bytes > UINT64_MAX / 2u ||
            2u * (uint64_t)norm_bytes > UINT64_MAX - layer_wbytes ||
            (uint64_t)router_bytes > UINT64_MAX - layer_wbytes - 2u * (uint64_t)norm_bytes ||
            layer_wbytes + 2u * (uint64_t)norm_bytes + (uint64_t)router_bytes > SIZE_MAX / count) {
            free_object(o);
            FAIL(ARC_OOM, "MoE layer byte count overflow");
        }
        layer_wbytes += 2u * (uint64_t)norm_bytes + (uint64_t)router_bytes;
        total_wbytes = layer_wbytes * count;
        if (total_wbytes > available_vram()) {
            free_object(o);
            FAIL(ARC_OOM, "insufficient VRAM for MoE stage weights");
        }
        o->moe_layers = (MoeLayerWeights *)calloc((size_t)count, sizeof(MoeLayerWeights));
        if (!o->moe_layers) { free_object(o); FAIL(ARC_OOM, "MoE layer table allocation failed"); }
        o->layer_count = count;
        o->bytes = total_wbytes;
        for (i = 0; i < count; ++i) {
            const uint32_t gl = d->layer_begin + i;
            MoeLayerWeights *mw = &o->moe_layers[i];
            uint32_t e;
            mw->attn_norm = (float *)malloc(norm_bytes);
            mw->ffn_norm = (float *)malloc(norm_bytes);
            mw->w_router = (float *)malloc(router_bytes);
            mw->w_gate_all = (uint8_t *)malloc((size_t)(E * gate_expert_bytes));
            mw->w_up_all = (uint8_t *)malloc((size_t)(E * up_expert_bytes));
            mw->w_down_all = (uint8_t *)malloc((size_t)(E * down_expert_bytes));
            mw->wq = moe_build_qmat(layout, H, H, gl, IKC_MOE_ROLE_WQ, 0u, seed, &mb);
            mw->wk = moe_build_qmat(layout, kv_dim, H, gl, IKC_MOE_ROLE_WK, 0u, seed, &mb);
            mw->wv = moe_build_qmat(layout, kv_dim, H, gl, IKC_MOE_ROLE_WV, 0u, seed, &mb);
            mw->wo = moe_build_qmat(layout, H, H, gl, IKC_MOE_ROLE_WO, 0u, seed, &mb);
            if (!mw->attn_norm || !mw->ffn_norm || !mw->w_router || !mw->w_gate_all ||
                !mw->w_up_all || !mw->w_down_all || !mw->wq || !mw->wk || !mw->wv || !mw->wo ||
                !ikc_moe_fill_norm(mw->attn_norm, gl, IKC_MOE_ROLE_ATTN_NORM, H, seed) ||
                !ikc_moe_fill_norm(mw->ffn_norm, gl, IKC_MOE_ROLE_FFN_NORM, H, seed) ||
                !ikc_moe_fill_router(mw->w_router, gl, E, H, seed)) {
                free_object(o);
                FAIL(ARC_OOM, "MoE layer weight allocation/generation failed");
            }
            for (e = 0; e < E; ++e) {
                if (!ikc_moe_fill_qmat(mw->w_gate_all + (size_t)e * (size_t)gate_expert_bytes,
                                       layout, ffn, H, gl, IKC_MOE_ROLE_WGATE, e, seed) ||
                    !ikc_moe_fill_qmat(mw->w_up_all + (size_t)e * (size_t)up_expert_bytes,
                                       layout, ffn, H, gl, IKC_MOE_ROLE_WUP, e, seed) ||
                    !ikc_moe_fill_qmat(mw->w_down_all + (size_t)e * (size_t)down_expert_bytes,
                                       layout, H, ffn, gl, IKC_MOE_ROLE_WDOWN, e, seed)) {
                    free_object(o);
                    FAIL(ARC_OOM, "MoE expert weight generation failed");
                }
            }
        }
#undef MOE_ADD_MAT
        *out = o->id;
        DONE();
    }

    if (mode == IKC_STAGE_MODE_REAL_TF) {
        uint32_t H = d->hidden, kv_dim = d->kv_heads * d->head_dim, ffn = rm.ffn_dim;
        uint32_t q_dim = (uint32_t)((uint64_t)rm.n_heads * (uint64_t)rm.head_dim);
        uint32_t max_dim = H, j;
        uint64_t wbytes = 0, scratch_budget;
        if (q_dim > max_dim) max_dim = q_dim;
        if (ffn > max_dim) max_dim = ffn;
        if (rm.expert_ffn_dim > max_dim) max_dim = rm.expert_ffn_dim;
        if (!ikc_real_opt_lm_head_valid(&rm)) {
            free_object(o);
            FAIL(ARC_INVALID, "invalid IKRW output_norm/lm_head pair");
        }
        if (!max_dim || (uint64_t)d->max_rows > UINT64_MAX / max_dim / 10u / sizeof(float)) {
            free_object(o);
            FAIL(ARC_OOM, "IKRW scratch size overflow");
        }
        /* cpu_real_forward allocates 10 buffers of rows * max_dim floats. */
        scratch_budget = (uint64_t)d->max_rows * max_dim * 10u * sizeof(float);
        if (pool->mode != IKC_STAGE_MODE_REAL_TF || pool->layout != IKC_REAL_LAYOUT_TAG ||
            pool->seed != 0u || pool->ffn_dim != ffn || pool->q_dim != q_dim ||
            pool->n_heads != rm.n_heads || pool->rope_neox != ((rm.flags & IKC_REAL_FLAG_ROPE_NEOX) ? 1u : 0u) ||
            pool->real_flags != rm.flags || pool->n_experts != rm.n_experts ||
            pool->top_k != rm.top_k || pool->expert_ffn_dim != rm.expert_ffn_dim ||
            pool->rms_eps != rm.rms_eps || pool->rope_theta != rm.rope_theta) {
            free_object(o);
            FAIL(ARC_INVALID, "IKRW pool mode/layout/manifest mismatch");
        }
        if (rm.lm_head.data) {
            if (!valid_host_range(rm.output_norm.data, rm.output_norm.bytes) ||
                !valid_host_range(rm.lm_head.data, rm.lm_head.bytes)) {
                free_object(o);
                FAIL(ARC_INVALID, "IKRW lm_head host range invalid");
            }
            if (rm.output_norm.bytes > UINT64_MAX - wbytes ||
                rm.lm_head.bytes > UINT64_MAX - wbytes - rm.output_norm.bytes) {
                free_object(o);
                FAIL(ARC_OOM, "IKRW lm_head byte overflow");
            }
            wbytes += rm.output_norm.bytes + rm.lm_head.bytes;
        }
        if (!rm.layers || rm.layer_count != (uint64_t)count ||
            !valid_host_range(rm.layers, (uint64_t)count * sizeof(IkcRealLayerDesc))) {
            free_object(o);
            FAIL(ARC_INVALID, "IKRW stage requires layer_count == stage layer count");
        }
        for (i = 0; i < count; ++i) {
            const IkcRealLayerDesc *L = &rm.layers[i];
            if (!real_layer_valid(L, &rm, kv_dim) || !real_layer_host_ranges_valid(L)) {
                free_object(o);
                FAIL(ARC_INVALID, "invalid IKRW tensor descriptor");
            }
            for (j = 0; j < 18u; ++j) {
                uint64_t tb = real_slot((IkcRealLayerDesc *)L, j)->bytes;
                if (real_slot((IkcRealLayerDesc *)L, j)->data) {
                    if (tb > UINT64_MAX - wbytes) { free_object(o); FAIL(ARC_OOM, "IKRW byte overflow"); }
                    wbytes += tb;
                }
            }
        }
        if (wbytes > UINT64_MAX - scratch_budget || wbytes + scratch_budget > available_vram()) {
            free_object(o);
            FAIL(ARC_OOM, "insufficient VRAM for IKRW weights and scratch");
        }
        o->real_layers = (IkcRealLayerDesc *)calloc((size_t)count, sizeof(IkcRealLayerDesc));
        if (!o->real_layers) { free_object(o); FAIL(ARC_OOM, "IKRW layer table allocation failed"); }
        o->real_layer_count = count;
        o->ffn_dim = ffn;
        o->n_heads = rm.n_heads;
        o->rope_neox = (rm.flags & IKC_REAL_FLAG_ROPE_NEOX) ? 1u : 0u;
        o->real_flags = rm.flags;
        o->rms_eps = rm.rms_eps;
        o->rope_theta = rm.rope_theta;
        o->n_experts = rm.n_experts;
        o->top_k = rm.top_k;
        o->expert_ffn_dim = rm.expert_ffn_dim;
        o->q_dim = q_dim;
        o->bytes = wbytes;
        for (i = 0; i < count; ++i) {
            const IkcRealLayerDesc *src = &rm.layers[i];
            IkcRealLayerDesc *dst_layer = &o->real_layers[i];
            memset(dst_layer, 0, sizeof(*dst_layer));
            for (j = 0; j < 18u; ++j) {
                const IkcRealTensorDesc *src_t = real_slot((IkcRealLayerDesc *)src, j);
                IkcRealTensorDesc tmp = *src_t;
                IkcRealTensorDesc *dst = real_slot(dst_layer, j);
                tmp.data = NULL;
                tmp.bytes = 0;
                *dst = tmp;
                if (src_t->data) {
                    void *p = malloc((size_t)src_t->bytes);
                    if (!p) { free_object(o); FAIL(ARC_OOM, "IKRW weight copy allocation failed"); }
                    memcpy(p, src_t->data, (size_t)src_t->bytes);
                    dst->data = p;
                    dst->bytes = src_t->bytes;
                }
            }
        }
        if (rm.lm_head.data) {
            IkcRealTensorDesc tmp_on = rm.output_norm, tmp_lm = rm.lm_head;
            void *p_on = NULL, *p_lm = NULL;
            tmp_on.data = NULL;
            tmp_on.bytes = 0;
            tmp_lm.data = NULL;
            tmp_lm.bytes = 0;
            o->output_norm = tmp_on;
            o->lm_head = tmp_lm;
            p_on = malloc((size_t)rm.output_norm.bytes);
            if (!p_on) { free_object(o); FAIL(ARC_OOM, "IKRW output_norm copy allocation failed"); }
            memcpy(p_on, rm.output_norm.data, (size_t)rm.output_norm.bytes);
            o->output_norm.data = p_on;
            o->output_norm.bytes = rm.output_norm.bytes;
            p_lm = malloc((size_t)rm.lm_head.bytes);
            if (!p_lm) { free_object(o); FAIL(ARC_OOM, "IKRW lm_head copy allocation failed"); }
            memcpy(p_lm, rm.lm_head.data, (size_t)rm.lm_head.bytes);
            o->lm_head.data = p_lm;
            o->lm_head.bytes = rm.lm_head.bytes;
            o->vocab_size = rm.lm_head.rows;
            o->has_lm_head = 1u;
        }
        *out = o->id;
        DONE();
    }

    if (mode == IKC_STAGE_MODE_TRANSFORMER) {
        uint32_t kv_dim = d->kv_heads * d->head_dim, m;
        size_t w_bytes_per_layer = 0, norm_layer_bytes, total_bytes;
        for (m = 0; m < IKC_TF_M_COUNT; ++m) {
            uint32_t n_out = (m == IKC_TF_M_WK || m == IKC_TF_M_WV) ? kv_dim : d->hidden;
            size_t mb = 0;
            if (!layout_layer_bytes(layout, n_out, d->hidden, &mb) ||
                mb > SIZE_MAX - w_bytes_per_layer) {
                free_object(o);
                FAIL(ARC_INVALID, "Transformer weight byte count overflow");
            }
            w_bytes_per_layer += mb;
        }
        norm_layer_bytes = (size_t)2u * d->hidden * sizeof(float);
        if (w_bytes_per_layer > SIZE_MAX - norm_layer_bytes) {
            free_object(o);
            FAIL(ARC_INVALID, "Transformer layer byte count overflow");
        }
        layer_bytes = w_bytes_per_layer + norm_layer_bytes;
        if ((uint64_t)count > UINT64_MAX / layer_bytes ||
            (uint64_t)layer_bytes * count > available_vram()) {
            free_object(o);
            FAIL(ARC_OOM, "insufficient VRAM for stage Transformer weights");
        }
        total_bytes = (size_t)layer_bytes * count;
        o->layers = (LayerPacked *)calloc((size_t)count * IKC_TF_M_COUNT, sizeof(LayerPacked));
        o->norms = (float *)malloc((size_t)count * norm_layer_bytes);
        if (!o->layers || !o->norms) {
            free_object(o);
            FAIL(ARC_OOM, "stage Transformer weight table allocation failed");
        }
        o->layer_count = count * IKC_TF_M_COUNT;
        o->bytes = total_bytes;
        for (i = 0; i < count; ++i) {
            uint32_t gl = d->layer_begin + i;
            ikc_tf_fill_norm(o->norms + (size_t)(2u * i) * d->hidden, gl,
                             IKC_TF_ROLE_ATTN_NORM, d->hidden, seed);
            ikc_tf_fill_norm(o->norms + (size_t)(2u * i + 1u) * d->hidden, gl,
                             IKC_TF_ROLE_FFN_NORM, d->hidden, seed);
            for (m = 0; m < IKC_TF_M_COUNT; ++m) {
                uint32_t n_out = (m == IKC_TF_M_WK || m == IKC_TF_M_WV) ? kv_dim : d->hidden;
                size_t bytes = 0;
                uint8_t *packed = build_tf_mat(layout, n_out, d->hidden, gl,
                                               TF_MAT_ROLES[m], seed, &bytes);
                if (!packed) {
                    free_object(o);
                    FAIL(ARC_OOM, "stage Transformer weight generation failed");
                }
                o->layers[(size_t)i * IKC_TF_M_COUNT + m].packed = packed;
                o->layers[(size_t)i * IKC_TF_M_COUNT + m].bytes = bytes;
            }
        }
        *out = o->id;
        DONE();
    }

    if (!layout_layer_bytes(layout, d->hidden, d->hidden, &layer_bytes) ||
        layer_bytes > available_vram() / count) {
        free_object(o);
        FAIL(ARC_OOM, "insufficient VRAM for stage weights");
    }
    o->layers = (LayerPacked *)calloc(count, sizeof(LayerPacked));
    if (!o->layers) { free_object(o); FAIL(ARC_OOM, "stage layer table allocation failed"); }
    o->bytes = (uint64_t)layer_bytes * count;
    o->layer_count = count;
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
        o->layers[i].packed = packed;
        o->layers[i].bytes = bytes;
    }
    *out = o->id;
    DONE();
}

static ArcStatus stage_close(ArcStage s) { return destroy_simple(s, OBJ_STAGE); }

/* Sequential non-FMA FP32 quantized matvec: out[r, n] = sum_k dequant(W[n, k]) * in[r, k]. */
static void tf_matvec(uint32_t layout, const uint8_t *w, const float *in, float *out,
                      uint32_t rows, uint32_t n_out, uint32_t k_in) {
    const size_t row_bytes = (size_t)(k_in / 256u) *
                             (layout == ARCANE_IKC_LAYOUT_Q4_K_PACKED ? IKC_Q4_K_BLOCK_BYTES
                                                                       : IKC_Q6_K_BLOCK_BYTES);
    uint32_t r, n, k;
    for (r = 0; r < rows; ++r) {
        const float *in_row = in + (size_t)r * k_in;
        float *out_row = out + (size_t)r * n_out;
        for (n = 0; n < n_out; ++n) {
            const uint8_t *row_w = w + (size_t)n * row_bytes;
            float acc = 0.0f;
            if (layout == ARCANE_IKC_LAYOUT_Q4_K_PACKED) {
                for (k = 0; k < k_in; ++k) {
                    const uint8_t *blk = row_w + (size_t)(k / IKC_Q4_K_BLOCK_ELEMS) * IKC_Q4_K_BLOCK_BYTES;
                    float wt = ikc_q4_k_dequant_elem(blk, k % IKC_Q4_K_BLOCK_ELEMS);
                    acc += wt * in_row[k];
                }
            } else {
                for (k = 0; k < k_in; ++k) {
                    const uint8_t *blk = row_w + (size_t)(k / IKC_Q6_K_BLOCK_ELEMS) * IKC_Q6_K_BLOCK_BYTES;
                    float wt = ikc_q6_k_dequant_elem(blk, k % IKC_Q6_K_BLOCK_ELEMS);
                    acc += wt * in_row[k];
                }
            }
            out_row[n] = acc;
        }
    }
}

/* Full autoregressive Transformer block stack over local layers l = 0..n_layers-1
 * (global layer index gl = layer_begin + l), updating x in place. */
static int cpu_transformer_forward(Object *o, Object *pool, float *x, uint32_t rows,
                                   uint32_t slot, uint64_t position) {
    const ArcStageDesc *d = &o->desc;
    const uint32_t H = d->hidden, hd = d->head_dim, kv_heads = d->kv_heads;
    const uint32_t kv_dim = kv_heads * hd, n_heads = H / hd, gqa_group = n_heads / kv_heads;
    const uint32_t ffn = ikc_tf_ffn_dim(H);
    const size_t stride = (size_t)rows * H;
    const uint64_t row_elems = (uint64_t)kv_dim;
    const uint64_t k_total_elems = pool->bytes / 4u;
    float *ws, *xn, *q, *k, *v, *attn, *o_buf, *xn2, *gate, *up, *down;
    uint32_t l, r, j, h;
    uint32_t pos_u;

    if (ffn != H || stride > SIZE_MAX / (10u * sizeof(float))) return 0;
    ws = (float *)malloc(10u * stride * sizeof(float));
    if (!ws) return 0;
    xn = ws; q = xn + stride; k = q + stride; v = k + stride;
    attn = v + stride; o_buf = attn + stride; xn2 = o_buf + stride;
    gate = xn2 + stride; up = gate + stride; down = up + stride;

    if (position > UINT32_MAX - rows) { free(ws); return 0; }
    pos_u = (uint32_t)position;

    for (l = 0; l < d->layer_end - d->layer_begin; ++l) {
        const uint8_t *wq = o->layers[(size_t)l * IKC_TF_M_COUNT + IKC_TF_M_WQ].packed;
        const uint8_t *wk = o->layers[(size_t)l * IKC_TF_M_COUNT + IKC_TF_M_WK].packed;
        const uint8_t *wv = o->layers[(size_t)l * IKC_TF_M_COUNT + IKC_TF_M_WV].packed;
        const uint8_t *wo = o->layers[(size_t)l * IKC_TF_M_COUNT + IKC_TF_M_WO].packed;
        const uint8_t *wg = o->layers[(size_t)l * IKC_TF_M_COUNT + IKC_TF_M_WGATE].packed;
        const uint8_t *wu = o->layers[(size_t)l * IKC_TF_M_COUNT + IKC_TF_M_WUP].packed;
        const uint8_t *wd = o->layers[(size_t)l * IKC_TF_M_COUNT + IKC_TF_M_WDOWN].packed;
        const float *attn_norm = o->norms + (size_t)(2u * l) * H;
        const float *ffn_norm = o->norms + (size_t)(2u * l + 1u) * H;
        const uint64_t layer_off = (uint64_t)l * d->slots * d->kv_tokens * row_elems;
        const float inv_hd_scale = 1.0f / sqrtf((float)hd);


        /* 1. Pre-attn RMSNorm */
        for (r = 0; r < rows; ++r) {
            const float *xr = x + (size_t)r * H;
            float *xnr = xn + (size_t)r * H;
            float ms = 0.0f, inv;
            uint32_t c;
            for (c = 0; c < H; ++c) ms += xr[c] * xr[c];
            ms = ms / (float)H;
            inv = 1.0f / sqrtf(ms + IKC_TF_RMS_EPS);
            for (c = 0; c < H; ++c) xnr[c] = xr[c] * inv * attn_norm[c];
        }
        /* 2. Q/K/V projections */
        tf_matvec(o->layout, wq, xn, q, rows, H, H);
        tf_matvec(o->layout, wk, xn, k, rows, kv_dim, H);
        tf_matvec(o->layout, wv, xn, v, rows, kv_dim, H);

        /* 3. RoPE on adjacent pairs for Q and K */
        for (r = 0; r < rows; ++r) {
            for (j = 0; j < hd / 2u; ++j) {
                float freq = 1.0f / powf(IKC_TF_ROPE_THETA, (float)(2u * j) / (float)hd);
                float ang = (float)(pos_u + r) * freq;
                float c = cosf(ang), s = sinf(ang);
                for (h = 0; h < n_heads; ++h) {
                    size_t idx = (size_t)r * H + (size_t)h * hd + 2u * j;
                    float q0 = q[idx], q1 = q[idx + 1u];
                    q[idx] = q0 * c - q1 * s;
                    q[idx + 1u] = q0 * s + q1 * c;
                }
                for (h = 0; h < kv_heads; ++h) {
                    size_t idx = (size_t)r * kv_dim + (size_t)h * hd + 2u * j;
                    float k0 = k[idx], k1 = k[idx + 1u];
                    k[idx] = k0 * c - k1 * s;
                    k[idx + 1u] = k0 * s + k1 * c;
                }
            }
        }

        /* 4. KV Cache Store (bounds-checked 16-bit RNE write) */
        for (r = 0; r < rows; ++r) {
            uint64_t tok_base = layer_off + ((uint64_t)slot * d->kv_tokens + position + r) * row_elems;
            if (tok_base + row_elems > k_total_elems || k_total_elems + tok_base + row_elems > pool->bytes / 2u) {
                free(ws);
                return 0;
            }
            for (j = 0; j < kv_dim; ++j) {
                float kv_f = k[(size_t)r * kv_dim + j], vv_f = v[(size_t)r * kv_dim + j];
                uint16_t kh = d->kv_dtype == ARC_DT_BF16 ? ikc_tf_fp32_to_bf16(kv_f) : ikc_tf_fp32_to_fp16(kv_f);
                uint16_t vh = d->kv_dtype == ARC_DT_BF16 ? ikc_tf_fp32_to_bf16(vv_f) : ikc_tf_fp32_to_fp16(vv_f);
                memcpy((uint8_t *)pool->data + (tok_base + j) * 2u, &kh, 2);
                memcpy((uint8_t *)pool->data + (k_total_elems + tok_base + j) * 2u, &vh, 2);
            }
        }

        /* 5. Causal GQA with O(1)-scratch online softmax */
        for (r = 0; r < rows; ++r) {
            uint64_t max_t = position + r;
            for (h = 0; h < n_heads; ++h) {
                uint32_t kvh = h / gqa_group;
                float acc[IKC_TF_MAX_HEAD_DIM];
                float m = -INFINITY, l_sum = 0.0f;
                uint64_t t;
                for (j = 0; j < hd; ++j) acc[j] = 0.0f;
                for (t = 0; t <= max_t; ++t) {
                    uint64_t off = layer_off + ((uint64_t)slot * d->kv_tokens + t) * row_elems +
                                   (uint64_t)kvh * hd;
                    float dot = 0.0f, score, m_new, alpha, beta;
                    if (off + hd > k_total_elems || k_total_elems + off + hd > pool->bytes / 2u) {
                        free(ws);
                        return 0;
                    }
                    for (j = 0; j < hd; ++j) {
                        uint16_t kb;
                        float kf;
                        memcpy(&kb, (const uint8_t *)pool->data + (off + j) * 2u, 2);
                        kf = d->kv_dtype == ARC_DT_BF16 ? ikc_tf_bf16_to_fp32(kb) : ikc_tf_fp16_to_fp32(kb);
                        dot += q[(size_t)r * H + (size_t)h * hd + j] * kf;
                    }
                    score = dot * inv_hd_scale;
                    m_new = score > m ? score : m;
                    alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
                    beta = expf(score - m_new);
                    for (j = 0; j < hd; ++j) {
                        uint16_t vb;
                        float vf;
                        memcpy(&vb, (const uint8_t *)pool->data + (k_total_elems + off + j) * 2u, 2);
                        vf = d->kv_dtype == ARC_DT_BF16 ? ikc_tf_bf16_to_fp32(vb) : ikc_tf_fp16_to_fp32(vb);
                        acc[j] = acc[j] * alpha + beta * vf;
                    }
                    l_sum = l_sum * alpha + beta;
                    m = m_new;
                }
                for (j = 0; j < hd; ++j)
                    attn[(size_t)r * H + (size_t)h * hd + j] = acc[j] / l_sum;
            }
        }

        /* 6. O projection + residual */
        tf_matvec(o->layout, wo, attn, o_buf, rows, H, H);
        for (r = 0; r < rows; ++r)
            for (j = 0; j < H; ++j)
                x[(size_t)r * H + j] = x[(size_t)r * H + j] + o_buf[(size_t)r * H + j];

        /* 7. Pre-FFN RMSNorm */
        for (r = 0; r < rows; ++r) {
            const float *xr = x + (size_t)r * H;
            float *xnr = xn2 + (size_t)r * H;
            float ms = 0.0f, inv;
            uint32_t c;
            for (c = 0; c < H; ++c) ms += xr[c] * xr[c];
            ms = ms / (float)H;
            inv = 1.0f / sqrtf(ms + IKC_TF_RMS_EPS);
            for (c = 0; c < H; ++c) xnr[c] = xr[c] * inv * ffn_norm[c];
        }

        /* 8. SwiGLU + residual (ffn_dim == H) */
        tf_matvec(o->layout, wg, xn2, gate, rows, ffn, H);
        tf_matvec(o->layout, wu, xn2, up, rows, ffn, H);
        for (r = 0; r < rows; ++r)
            for (j = 0; j < ffn; ++j) {
                float g = gate[(size_t)r * ffn + j];
                gate[(size_t)r * ffn + j] = (g / (1.0f + expf(-g))) * up[(size_t)r * ffn + j];
            }
        tf_matvec(o->layout, wd, gate, down, rows, H, ffn);
        for (r = 0; r < rows; ++r)
            for (j = 0; j < H; ++j)
                x[(size_t)r * H + j] = x[(size_t)r * H + j] + down[(size_t)r * H + j];
    }
    free(ws);
    return 1;
}

/* Sequential non-FMA FP32 matvec over GGML F32/F16/Q5_0/Q5_1/Q8_0/Q4_K/Q6_K rows. */
static void real_matvec_cpu(const IkcRealTensorDesc *t, const float *in, float *out,
                            uint32_t rows, uint32_t n_out, uint32_t k_in) {
    uint32_t r, n, k;
    for (r = 0; r < rows; ++r) {
        const float *xr = in + (size_t)r * k_in;
        float *yr = out + (size_t)r * n_out;
        for (n = 0; n < n_out; ++n) {
            float acc = 0.0f;
            if (t->ggml_type == IKC_GGML_TYPE_F32) {
                const float *wrow = (const float *)t->data + (size_t)n * k_in;
                for (k = 0; k < k_in; ++k) acc += wrow[k] * xr[k];
            } else if (t->ggml_type == IKC_GGML_TYPE_F16) {
                const uint8_t *wrow = (const uint8_t *)t->data + (size_t)n * k_in * 2u;
                for (k = 0; k < k_in; ++k) {
                    uint16_t hb = (uint16_t)((uint16_t)wrow[2u * k] | ((uint16_t)wrow[2u * k + 1u] << 8));
                    float w = ref_fp16_to_fp32(hb);
                    acc += w * xr[k];
                }
            } else if (t->ggml_type == IKC_GGML_TYPE_Q8_0) {
                size_t rb = ((size_t)k_in / 32u) * 34u;
                const uint8_t *row_w = (const uint8_t *)t->data + (size_t)n * rb;
                uint32_t b;
                for (b = 0; b < k_in / 32u; ++b) {
                    const uint8_t *blk = row_w + (size_t)b * 34u;
                    const int8_t *qs = (const int8_t *)(blk + 2u);
                    uint16_t dh = (uint16_t)((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
                    float d = ref_fp16_to_fp32(dh);
                    uint32_t j;
                    for (j = 0; j < 32u; ++j) {
                        uint32_t idx = b * 32u + j;
                        float w = d * (float)qs[j];
                        acc += w * xr[idx];
                    }
                }
            } else if (t->ggml_type == IKC_GGML_TYPE_Q5_0) {
                size_t rb = ((size_t)k_in / 32u) * 22u;
                const uint8_t *row_w = (const uint8_t *)t->data + (size_t)n * rb;
                uint32_t b;
                for (b = 0; b < k_in / 32u; ++b) {
                    float w[32];
                    uint32_t j;
                    ikc_real_dequant_q5_0(row_w + (size_t)b * 22u, w);
                    for (j = 0; j < 32u; ++j) {
                        uint32_t idx = b * 32u + j;
                        acc += w[j] * xr[idx];
                    }
                }
            } else if (t->ggml_type == IKC_GGML_TYPE_Q5_1) {
                size_t rb = ((size_t)k_in / 32u) * 24u;
                const uint8_t *row_w = (const uint8_t *)t->data + (size_t)n * rb;
                uint32_t b;
                for (b = 0; b < k_in / 32u; ++b) {
                    float w[32];
                    uint32_t j;
                    ikc_real_dequant_q5_1(row_w + (size_t)b * 24u, w);
                    for (j = 0; j < 32u; ++j) {
                        uint32_t idx = b * 32u + j;
                        acc += w[j] * xr[idx];
                    }
                }
            } else if (t->ggml_type == IKC_GGML_TYPE_Q4_K) {
                size_t rb = ((size_t)k_in / 256u) * IKC_Q4_K_BLOCK_BYTES;
                const uint8_t *row_w = (const uint8_t *)t->data + (size_t)n * rb;
                for (k = 0; k < k_in; ++k) {
                    const uint8_t *blk = row_w + (size_t)(k / 256u) * IKC_Q4_K_BLOCK_BYTES;
                    float w = ikc_q4_k_dequant_elem(blk, k % 256u);
                    acc += w * xr[k];
                }
            } else { /* IKC_GGML_TYPE_Q6_K */
                size_t rb = ((size_t)k_in / 256u) * IKC_Q6_K_BLOCK_BYTES;
                const uint8_t *row_w = (const uint8_t *)t->data + (size_t)n * rb;
                for (k = 0; k < k_in; ++k) {
                    const uint8_t *blk = row_w + (size_t)(k / 256u) * IKC_Q6_K_BLOCK_BYTES;
                    float w = ikc_q6_k_dequant_elem(blk, k % 256u);
                    acc += w * xr[k];
                }
            }
            yr[n] = acc;
        }
    }
}

static void real_add_bias_cpu(float *buf, const IkcRealTensorDesc *bias, uint32_t rows, uint32_t stride) {
    const float *b = (const float *)bias->data;
    uint32_t r, c;
    if (!bias->data) return;
    for (r = 0; r < rows; ++r)
        for (c = 0; c < stride; ++c)
            buf[(size_t)r * stride + c] += b[c];
}

/* Full Transformer block stack for IKRW (mode 2) using real GGUF tensors. */
static ArcStatus cpu_real_forward(Object *o, Object *pool, float *x, uint32_t rows,
                                  uint32_t slot, uint64_t position) {
    const ArcStageDesc *d = &o->desc;
    const uint32_t H = d->hidden, hd = d->head_dim, kv_heads = d->kv_heads;
    const uint32_t kv_dim = kv_heads * hd, n_heads = o->n_heads, gqa_group = n_heads / kv_heads;
    const uint32_t ffn = o->ffn_dim, q_dim = o->q_dim, n_experts = o->n_experts;
    const uint32_t efd = o->expert_ffn_dim, top_k = o->top_k;
    uint32_t max_dim = H;
    size_t seg;
    const uint64_t row_elems = (uint64_t)kv_dim;
    const uint64_t k_total_elems = pool->bytes / 4u;
    float *ws, *xn, *q, *k, *v, *attn, *o_buf, *xn2, *gate, *up, *down;
    uint32_t l, r, j, h, c;
    const float inv_hd_scale = 1.0f / sqrtf((float)hd);

    if (q_dim > max_dim) max_dim = q_dim;
    if (ffn > max_dim) max_dim = ffn;
    if (efd > max_dim) max_dim = efd;
    seg = (size_t)rows * max_dim;

    if (position > UINT64_MAX - rows) return ARC_INVALID;
    if ((uint64_t)rows * max_dim > SIZE_MAX / (10u * sizeof(float))) return ARC_OOM;
    ws = (float *)malloc(10u * seg * sizeof(float));
    if (!ws) return ARC_OOM;
    xn = ws; q = xn + seg; k = q + seg; v = k + seg;
    attn = v + seg; o_buf = attn + seg; xn2 = o_buf + seg;
    gate = xn2 + seg; up = gate + seg; down = up + seg;

    for (l = 0; l < d->layer_end - d->layer_begin; ++l) {
        const IkcRealLayerDesc *L = &o->real_layers[l];
        const uint64_t layer_off = (uint64_t)l * d->slots * d->kv_tokens * row_elems;

        /* 1. Pre-attn RMSNorm */
        for (r = 0; r < rows; ++r) {
            const float *xr = x + (size_t)r * H;
            float *xnr = xn + (size_t)r * H;
            const float *w = (const float *)L->attn_norm.data;
            float ms = 0.0f, inv;
            for (c = 0; c < H; ++c) ms += xr[c] * xr[c];
            ms = ms / (float)H;
            inv = 1.0f / sqrtf(ms + o->rms_eps);
            for (c = 0; c < H; ++c) xnr[c] = (xr[c] * inv) * w[c];
        }

        /* 2. Q/K/V projections + optional bias */
        real_matvec_cpu(&L->wq, xn, q, rows, q_dim, H);
        real_matvec_cpu(&L->wk, xn, k, rows, kv_dim, H);
        real_matvec_cpu(&L->wv, xn, v, rows, kv_dim, H);
        real_add_bias_cpu(q, &L->bq, rows, q_dim);
        real_add_bias_cpu(k, &L->bk, rows, kv_dim);
        real_add_bias_cpu(v, &L->bv, rows, kv_dim);

        /* 2b. Optional Qwen3 per-head QK RMSNorm (before RoPE) */
        if (L->attn_q_norm.data) {
            const float *w = (const float *)L->attn_q_norm.data;
            for (r = 0; r < rows; ++r) {
                for (h = 0; h < n_heads; ++h) {
                    float *vh = q + (size_t)r * q_dim + (size_t)h * hd;
                    float ms = 0.0f, inv;
                    for (c = 0; c < hd; ++c) ms += vh[c] * vh[c];
                    ms = ms / (float)hd;
                    inv = 1.0f / sqrtf(ms + o->rms_eps);
                    for (c = 0; c < hd; ++c) vh[c] = (vh[c] * inv) * w[c];
                }
            }
        }
        if (L->attn_k_norm.data) {
            const float *w = (const float *)L->attn_k_norm.data;
            for (r = 0; r < rows; ++r) {
                for (h = 0; h < kv_heads; ++h) {
                    float *vh = k + (size_t)r * kv_dim + (size_t)h * hd;
                    float ms = 0.0f, inv;
                    for (c = 0; c < hd; ++c) ms += vh[c] * vh[c];
                    ms = ms / (float)hd;
                    inv = 1.0f / sqrtf(ms + o->rms_eps);
                    for (c = 0; c < hd; ++c) vh[c] = (vh[c] * inv) * w[c];
                }
            }
        }

        /* 3. RoPE on Q and K */
        for (r = 0; r < rows; ++r) {
            for (j = 0; j < hd / 2u; ++j) {
                float freq = 1.0f / powf(o->rope_theta, (float)(2u * j) / (float)hd);
                float ang = (float)(position + r) * freq;
                float cs = cosf(ang), sn = sinf(ang);
                for (h = 0; h < n_heads; ++h) {
                    size_t off = (size_t)r * q_dim + (size_t)h * hd + (o->rope_neox ? (size_t)j : (size_t)(2u * j));
                    size_t off2 = o->rope_neox ? off + hd / 2u : off + 1u;
                    float q0 = q[off], q1 = q[off2];
                    q[off] = q0 * cs - q1 * sn;
                    q[off2] = q0 * sn + q1 * cs;
                }
                for (h = 0; h < kv_heads; ++h) {
                    size_t off = (size_t)r * kv_dim + (size_t)h * hd + (o->rope_neox ? (size_t)j : (size_t)(2u * j));
                    size_t off2 = o->rope_neox ? off + hd / 2u : off + 1u;
                    float k0 = k[off], k1 = k[off2];
                    k[off] = k0 * cs - k1 * sn;
                    k[off2] = k0 * sn + k1 * cs;
                }
            }
        }

        /* 4. Store K/V in pool layout (RNE BF16/FP16) */
        for (r = 0; r < rows; ++r) {
            uint64_t tok_base = layer_off + ((uint64_t)slot * d->kv_tokens + position + r) * row_elems;
            if (tok_base + row_elems > k_total_elems || k_total_elems + tok_base + row_elems > pool->bytes / 2u) {
                free(ws);
                return ARC_INVALID;
            }
            for (j = 0; j < kv_dim; ++j) {
                float kv_f = k[(size_t)r * kv_dim + j], vv_f = v[(size_t)r * kv_dim + j];
                uint16_t kh = d->kv_dtype == ARC_DT_BF16 ? ikc_tf_fp32_to_bf16(kv_f) : ikc_tf_fp32_to_fp16(kv_f);
                uint16_t vh = d->kv_dtype == ARC_DT_BF16 ? ikc_tf_fp32_to_bf16(vv_f) : ikc_tf_fp32_to_fp16(vv_f);
                memcpy((uint8_t *)pool->data + (tok_base + j) * 2u, &kh, 2);
                memcpy((uint8_t *)pool->data + (k_total_elems + tok_base + j) * 2u, &vh, 2);
            }
        }

        /* 5. Causal online-softmax GQA */
        for (r = 0; r < rows; ++r) {
            uint64_t max_t = position + r;
            for (h = 0; h < n_heads; ++h) {
                uint32_t kvh = h / gqa_group;
                float acc[IKC_TF_MAX_HEAD_DIM];
                float m = -INFINITY, l_sum = 0.0f;
                uint64_t t;
                for (j = 0; j < hd; ++j) acc[j] = 0.0f;
                for (t = 0; t <= max_t; ++t) {
                    uint64_t off = layer_off + ((uint64_t)slot * d->kv_tokens + t) * row_elems +
                                   (uint64_t)kvh * hd;
                    float dot = 0.0f, score, m_new, alpha, beta;
                    if (off + hd > k_total_elems || k_total_elems + off + hd > pool->bytes / 2u) {
                        free(ws);
                        return ARC_INVALID;
                    }
                    for (j = 0; j < hd; ++j) {
                        uint16_t kb;
                        float kf;
                        memcpy(&kb, (const uint8_t *)pool->data + (off + j) * 2u, 2);
                        kf = d->kv_dtype == ARC_DT_BF16 ? ikc_tf_bf16_to_fp32(kb) : ikc_tf_fp16_to_fp32(kb);
                        dot += q[(size_t)r * q_dim + (size_t)h * hd + j] * kf;
                    }
                    score = dot * inv_hd_scale;
                    m_new = score > m ? score : m;
                    alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
                    beta = expf(score - m_new);
                    for (j = 0; j < hd; ++j) {
                        uint16_t vb;
                        float vf;
                        memcpy(&vb, (const uint8_t *)pool->data + (k_total_elems + off + j) * 2u, 2);
                        vf = d->kv_dtype == ARC_DT_BF16 ? ikc_tf_bf16_to_fp32(vb) : ikc_tf_fp16_to_fp32(vb);
                        acc[j] = acc[j] * alpha + beta * vf;
                    }
                    l_sum = l_sum * alpha + beta;
                    m = m_new;
                }
                for (j = 0; j < hd; ++j)
                    attn[(size_t)r * q_dim + (size_t)h * hd + j] = acc[j] / l_sum;
            }
        }

        /* 6. O projection + residual */
        real_matvec_cpu(&L->wo, attn, o_buf, rows, H, q_dim);
        for (r = 0; r < rows; ++r)
            for (c = 0; c < H; ++c)
                x[(size_t)r * H + c] += o_buf[(size_t)r * H + c];

        /* 7. Pre-FFN RMSNorm */
        for (r = 0; r < rows; ++r) {
            const float *xr = x + (size_t)r * H;
            float *xnr = xn2 + (size_t)r * H;
            const float *w = (const float *)L->ffn_norm.data;
            float ms = 0.0f, inv;
            for (c = 0; c < H; ++c) ms += xr[c] * xr[c];
            ms = ms / (float)H;
            inv = 1.0f / sqrtf(ms + o->rms_eps);
            for (c = 0; c < H; ++c) xnr[c] = (xr[c] * inv) * w[c];
        }

        if (n_experts == 0u) {
            /* 8. Dense SwiGLU + residual (real ffn_dim) */
            real_matvec_cpu(&L->w_gate, xn2, gate, rows, ffn, H);
            real_matvec_cpu(&L->w_up, xn2, up, rows, ffn, H);
            for (r = 0; r < rows; ++r)
                for (c = 0; c < ffn; ++c) {
                    float g = gate[(size_t)r * ffn + c];
                    gate[(size_t)r * ffn + c] = (g / (1.0f + expf(-g))) * up[(size_t)r * ffn + c];
                }
            real_matvec_cpu(&L->w_down, gate, down, rows, H, ffn);
            for (r = 0; r < rows; ++r)
                for (c = 0; c < H; ++c)
                    x[(size_t)r * H + c] += down[(size_t)r * H + c];
        } else {
            /* 8. Top-k MoE SwiGLU + residual */
            const size_t efd_sz = (size_t)efd;
            size_t gate_rb = 0, up_rb = 0, down_rb = 0;
            IkcRealTensorDesc gt = L->ffn_gate_exps, ut = L->ffn_up_exps, dt = L->ffn_down_exps;
            if (!ikc_real_row_bytes(gt.ggml_type, H, &gate_rb) ||
                !ikc_real_row_bytes(ut.ggml_type, H, &up_rb) ||
                !ikc_real_row_bytes(dt.ggml_type, efd, &down_rb) ||
                n_experts < 2u || n_experts > 256u ||
                top_k < 1u || top_k > 16u || top_k > n_experts) {
                free(ws);
                return ARC_INVALID;
            }
            for (r = 0; r < rows; ++r) {
                const float *xnr = xn2 + (size_t)r * H;
                const float *router_w = (const float *)L->ffn_router.data;
                float logits[256], sel_w[16], wsum = 0.0f, max_l, denom = 0.0f;
                uint32_t sel_id[16], e, s;
                uint8_t used[256];
                float *y = q, *mid = gate, *up_b = up, *out_e = down;

                for (e = 0; e < n_experts; ++e) {
                    const float *rw = router_w + (size_t)e * H;
                    float acc = 0.0f;
                    for (c = 0; c < H; ++c) acc += rw[c] * xnr[c];
                    if (!isfinite(acc)) { free(ws); return ARC_INVALID; }
                    logits[e] = acc;
                }
                max_l = logits[0];
                for (e = 1; e < n_experts; ++e)
                    if (logits[e] > max_l) max_l = logits[e];
                for (e = 0; e < n_experts; ++e) {
                    float p = expf(logits[e] - max_l);
                    logits[e] = p;
                    denom += p;
                }
                if (!isfinite(denom) || !(denom > 0.0f)) { free(ws); return ARC_INVALID; }
                for (e = 0; e < n_experts; ++e) logits[e] /= denom;

                memset(used, 0, (size_t)n_experts);
                for (s = 0; s < top_k; ++s) {
                    uint32_t best_e = UINT32_MAX;
                    float best_w = 0.0f;
                    for (e = 0; e < n_experts; ++e) {
                        if (!used[e] && (best_e == UINT32_MAX || logits[e] > best_w)) {
                            best_e = e;
                            best_w = logits[e];
                        }
                    }
                    if (best_e == UINT32_MAX) { free(ws); return ARC_INVALID; }
                    used[best_e] = 1u;
                    sel_id[s] = best_e;
                    sel_w[s] = best_w;
                }
                if (o->real_flags & IKC_REAL_FLAG_MOE_RENORM_TOPK) {
                    for (s = 0; s < top_k; ++s) wsum += sel_w[s];
                    if (!isfinite(wsum) || !(wsum > 0.0f)) { free(ws); return ARC_INVALID; }
                    for (s = 0; s < top_k; ++s) {
                        sel_w[s] /= wsum;
                        if (!isfinite(sel_w[s])) { free(ws); return ARC_INVALID; }
                    }
                }

                for (c = 0; c < H; ++c) y[c] = 0.0f;
                for (s = 0; s < top_k; ++s) {
                    const uint32_t e_id = sel_id[s];
                    const float w = sel_w[s];
                    gt.data = (const uint8_t *)L->ffn_gate_exps.data + (size_t)e_id * efd_sz * gate_rb;
                    ut.data = (const uint8_t *)L->ffn_up_exps.data + (size_t)e_id * efd_sz * up_rb;
                    dt.data = (const uint8_t *)L->ffn_down_exps.data + (size_t)e_id * (size_t)H * down_rb;
                    real_matvec_cpu(&gt, xnr, mid, 1u, efd, H);
                    real_matvec_cpu(&ut, xnr, up_b, 1u, efd, H);
                    for (j = 0; j < efd; ++j) {
                        float g = mid[j];
                        float m = (g / (1.0f + expf(-g))) * up_b[j];
                        if (!isfinite(m)) { free(ws); return ARC_INVALID; }
                        mid[j] = m;
                    }
                    real_matvec_cpu(&dt, mid, out_e, 1u, H, efd);
                    for (c = 0; c < H; ++c) {
                        y[c] += w * out_e[c];
                        if (!isfinite(out_e[c]) || !isfinite(y[c])) {
                            free(ws);
                            return ARC_INVALID;
                        }
                    }
                }
                for (c = 0; c < H; ++c) {
                    x[(size_t)r * H + c] += y[c];
                    if (!isfinite(x[(size_t)r * H + c])) { free(ws); return ARC_INVALID; }
                }
            }
        }
    }
    free(ws);
    return ARC_OK;
}

/* Single-vector non-FMA FP32 matvec over Q4_K / Q6_K rows. Decodes one 256-element
 * super-block into scratch at a time while preserving exact k-order accumulation. */
static void moe_matvec_one(uint32_t layout, const uint8_t *w, const float *in,
                           float *out, uint32_t n_out, uint32_t k_in) {
    const size_t blk_bytes = layout == IKC_MOE_LAYOUT_Q4_K
        ? (size_t)IKC_Q4_K_BLOCK_BYTES : (size_t)IKC_Q6_K_BLOCK_BYTES;
    const size_t row_bytes = (size_t)(k_in / 256u) * blk_bytes;
    float wblk[256];
    uint32_t n, b, j;
    for (n = 0; n < n_out; ++n) {
        const uint8_t *row_w = w + (size_t)n * row_bytes;
        float acc = 0.0f;
        for (b = 0; b < k_in / 256u; ++b) {
            const uint8_t *blk = row_w + (size_t)b * blk_bytes;
            for (j = 0; j < 256u; ++j)
                wblk[j] = layout == IKC_MOE_LAYOUT_Q4_K
                    ? ikc_q4_k_dequant_elem(blk, j) : ikc_q6_k_dequant_elem(blk, j);
            for (j = 0; j < 256u; ++j)
                acc += wblk[j] * in[(size_t)b * 256u + j];
        }
        out[n] = acc;
    }
}

/* Mode 3 (IKC_STAGE_MODE_MOE_TF): Transformer attention with manifest rms_eps /
 * rope_theta and interleaved RoPE, followed by top-k MoE SwiGLU FFN. */
static ArcStatus cpu_moe_forward(Object *o, Object *pool, float *x, uint32_t rows,
                                 uint32_t slot, uint64_t position) {
    const ArcStageDesc *d = &o->desc;
    const IkcMoeManifest *m = &o->moe;
    const uint32_t H = d->hidden, hd = d->head_dim, kv_heads = d->kv_heads;
    const uint32_t kv_dim = kv_heads * hd, n_heads = m->n_heads, gqa_group = n_heads / kv_heads;
    const uint32_t E = m->n_experts, top_k = m->top_k, ffn = m->expert_ffn;
    const uint64_t row_elems = (uint64_t)kv_dim;
    const uint64_t k_total_elems = pool->bytes / 4u;
    const float inv_hd_scale = 1.0f / sqrtf((float)hd);
    const size_t stride = (size_t)rows * H, kstride = (size_t)rows * kv_dim;
    uint64_t gate_expert_bytes = 0, up_expert_bytes = 0, down_expert_bytes = 0;
    float *ws = NULL, *xn, *q, *k, *v, *attn, *o_buf, *xn2, *gate, *up, *down;
    uint32_t l, r, j, h, c;
    uint32_t pos_u;
    ArcStatus st = ARC_OK;

    if (position > UINT32_MAX - rows ||
        stride > SIZE_MAX / (10u * sizeof(float)) ||
        !ikc_moe_mat_bytes(m->layout, ffn, H, &gate_expert_bytes) ||
        !ikc_moe_mat_bytes(m->layout, ffn, H, &up_expert_bytes) ||
        !ikc_moe_mat_bytes(m->layout, H, ffn, &down_expert_bytes))
        return ARC_INVALID;
    pos_u = (uint32_t)position;

    ws = (float *)malloc((5u * stride + 2u * kstride + 2u * (size_t)ffn + (size_t)H) * sizeof(float));
    if (!ws) return ARC_OOM;
    xn = ws; q = xn + stride; k = q + stride; v = k + kstride;
    attn = v + kstride; o_buf = attn + stride; xn2 = o_buf + stride;
    gate = xn2 + stride; up = gate + ffn; down = up + ffn;

    for (l = 0; l < d->layer_end - d->layer_begin; ++l) {
        const MoeLayerWeights *mw = &o->moe_layers[l];
        const uint64_t layer_off = (uint64_t)l * d->slots * d->kv_tokens * row_elems;

        /* 1. Pre-attn RMSNorm (manifest rms_eps). */
        for (r = 0; r < rows; ++r) {
            const float *xr = x + (size_t)r * H;
            float *xnr = xn + (size_t)r * H;
            float ms = 0.0f, mean, denom, inv;
            for (c = 0; c < H; ++c) ms += xr[c] * xr[c];
            mean = ms / (float)H;
            denom = mean + m->rms_eps;
            inv = isfinite(denom) && denom > 0.0f ? 1.0f / sqrtf(denom) : NAN;
            if (!isfinite(ms) || !isfinite(mean) || !isfinite(denom) || !isfinite(inv) || !(inv > 0.0f)) {
                st = ARC_INVALID; goto cleanup;
            }
            for (c = 0; c < H; ++c) {
                xnr[c] = (xr[c] * inv) * mw->attn_norm[c];
                if (!isfinite(xnr[c])) { st = ARC_INVALID; goto cleanup; }
            }
        }

        /* 2. Q/K/V projections */
        tf_matvec(m->layout, mw->wq, xn, q, rows, H, H);
        tf_matvec(m->layout, mw->wk, xn, k, rows, kv_dim, H);
        tf_matvec(m->layout, mw->wv, xn, v, rows, kv_dim, H);

        /* 3. Interleaved RoPE (neox = 0) using manifest rope_theta */
        for (r = 0; r < rows; ++r) {
            for (j = 0; j < hd / 2u; ++j) {
                float freq = 1.0f / powf(m->rope_theta, (float)(2u * j) / (float)hd);
                float ang = (float)(pos_u + r) * freq;
                float c0 = cosf(ang), s0 = sinf(ang);
                for (h = 0; h < n_heads; ++h) {
                    size_t idx = (size_t)r * H + (size_t)h * hd + 2u * j;
                    float q0 = q[idx], q1 = q[idx + 1u];
                    q[idx] = q0 * c0 - q1 * s0;
                    q[idx + 1u] = q0 * s0 + q1 * c0;
                }
                for (h = 0; h < kv_heads; ++h) {
                    size_t idx = (size_t)r * kv_dim + (size_t)h * hd + 2u * j;
                    float k0 = k[idx], k1 = k[idx + 1u];
                    k[idx] = k0 * c0 - k1 * s0;
                    k[idx + 1u] = k0 * s0 + k1 * c0;
                }
            }
        }

        /* 4. KV cache store (bounds-checked 16-bit RNE write) */
        for (r = 0; r < rows; ++r) {
            uint64_t tok_base = layer_off + ((uint64_t)slot * d->kv_tokens + position + r) * row_elems;
            if (tok_base + row_elems > k_total_elems || k_total_elems + tok_base + row_elems > pool->bytes / 2u) {
                st = ARC_INVALID; goto cleanup;
            }
            for (j = 0; j < kv_dim; ++j) {
                float kv_f = k[(size_t)r * kv_dim + j], vv_f = v[(size_t)r * kv_dim + j];
                uint16_t kh = d->kv_dtype == ARC_DT_BF16 ? ikc_tf_fp32_to_bf16(kv_f) : ikc_tf_fp32_to_fp16(kv_f);
                uint16_t vh = d->kv_dtype == ARC_DT_BF16 ? ikc_tf_fp32_to_bf16(vv_f) : ikc_tf_fp32_to_fp16(vv_f);
                memcpy((uint8_t *)pool->data + (tok_base + j) * 2u, &kh, 2);
                memcpy((uint8_t *)pool->data + (k_total_elems + tok_base + j) * 2u, &vh, 2);
            }
        }

        /* 5. Causal GQA with O(1)-scratch online softmax */
        for (r = 0; r < rows; ++r) {
            uint64_t max_t = position + r;
            for (h = 0; h < n_heads; ++h) {
                uint32_t kvh = h / gqa_group;
                float acc[IKC_TF_MAX_HEAD_DIM];
                float mscore = -INFINITY, l_sum = 0.0f;
                uint64_t t;
                for (j = 0; j < hd; ++j) acc[j] = 0.0f;
                for (t = 0; t <= max_t; ++t) {
                    uint64_t off = layer_off + ((uint64_t)slot * d->kv_tokens + t) * row_elems +
                                   (uint64_t)kvh * hd;
                    float dot = 0.0f, score, m_new, alpha, beta;
                    if (off + hd > k_total_elems || k_total_elems + off + hd > pool->bytes / 2u) {
                        st = ARC_INVALID; goto cleanup;
                    }
                    for (j = 0; j < hd; ++j) {
                        uint16_t kb;
                        float kf;
                        memcpy(&kb, (const uint8_t *)pool->data + (off + j) * 2u, 2);
                        kf = d->kv_dtype == ARC_DT_BF16 ? ikc_tf_bf16_to_fp32(kb) : ikc_tf_fp16_to_fp32(kb);
                        dot += q[(size_t)r * H + (size_t)h * hd + j] * kf;
                    }
                    score = dot * inv_hd_scale;
                    m_new = score > mscore ? score : mscore;
                    alpha = (mscore == -INFINITY) ? 0.0f : expf(mscore - m_new);
                    beta = expf(score - m_new);
                    for (j = 0; j < hd; ++j) {
                        uint16_t vb;
                        float vf;
                        memcpy(&vb, (const uint8_t *)pool->data + (k_total_elems + off + j) * 2u, 2);
                        vf = d->kv_dtype == ARC_DT_BF16 ? ikc_tf_bf16_to_fp32(vb) : ikc_tf_fp16_to_fp32(vb);
                        acc[j] = acc[j] * alpha + beta * vf;
                    }
                    l_sum = l_sum * alpha + beta;
                    mscore = m_new;
                }
                if (!isfinite(l_sum) || !(l_sum > 0.0f)) { st = ARC_INVALID; goto cleanup; }
                for (j = 0; j < hd; ++j) {
                    float av = acc[j] / l_sum;
                    if (!isfinite(av)) { st = ARC_INVALID; goto cleanup; }
                    attn[(size_t)r * H + (size_t)h * hd + j] = av;
                }
            }
        }

        /* 6. O projection + residual */
        tf_matvec(m->layout, mw->wo, attn, o_buf, rows, H, H);
        for (r = 0; r < rows; ++r)
            for (c = 0; c < H; ++c) {
                float xv = x[(size_t)r * H + c] + o_buf[(size_t)r * H + c];
                if (!isfinite(xv)) { st = ARC_INVALID; goto cleanup; }
                x[(size_t)r * H + c] = xv;
            }

        /* 7. Pre-FFN RMSNorm using ffn_norm and manifest rms_eps */
        for (r = 0; r < rows; ++r) {
            const float *xr = x + (size_t)r * H;
            float *xnr = xn2 + (size_t)r * H;
            float ms = 0.0f, mean, denom, inv;
            for (c = 0; c < H; ++c) ms += xr[c] * xr[c];
            if (!isfinite(ms)) { st = ARC_INVALID; goto cleanup; }
            mean = ms / (float)H;
            if (!isfinite(mean)) { st = ARC_INVALID; goto cleanup; }
            denom = mean + m->rms_eps;
            if (!isfinite(denom) || !(denom > 0.0f)) { st = ARC_INVALID; goto cleanup; }
            inv = 1.0f / sqrtf(denom);
            if (!isfinite(inv)) { st = ARC_INVALID; goto cleanup; }
            for (c = 0; c < H; ++c) {
                xnr[c] = (xr[c] * inv) * mw->ffn_norm[c];
                if (!isfinite(xnr[c])) { st = ARC_INVALID; goto cleanup; }
            }
        }

        /* 8. Router + top-k + ordered expert SwiGLU residuals per row */
        for (r = 0; r < rows; ++r) {
            const float *xnr = xn2 + (size_t)r * H;
            float logits[IKC_MOE_MAX_EXPERTS], probs[IKC_MOE_MAX_EXPERTS];
            float sel_w[IKC_MOE_MAX_TOPK], m_max, denom = 0.0f;
            uint32_t sel_e[IKC_MOE_MAX_TOPK];
            uint64_t used = 0;
            uint32_t e, s;
            for (e = 0; e < E; ++e) {
                float acc = 0.0f;
                const float *wr = mw->w_router + (size_t)e * H;
                for (c = 0; c < H; ++c) acc += wr[c] * xnr[c];
                if (!isfinite(acc)) { st = ARC_INVALID; goto cleanup; }
                logits[e] = acc;
            }
            m_max = logits[0];
            for (e = 1; e < E; ++e)
                if (logits[e] > m_max) m_max = logits[e];
            for (e = 0; e < E; ++e) {
                probs[e] = expf(logits[e] - m_max);
                denom += probs[e];
            }
            if (!isfinite(denom) || !(denom > 0.0f)) { st = ARC_INVALID; goto cleanup; }
            for (e = 0; e < E; ++e) probs[e] = probs[e] / denom;

            for (s = 0; s < top_k; ++s) {
                uint32_t best = UINT32_MAX;
                for (e = 0; e < E; ++e) {
                    if (used & (UINT64_C(1) << e)) continue;
                    if (best == UINT32_MAX || probs[e] > probs[best]) best = e;
                }
                if (best == UINT32_MAX || best >= 64u) { st = ARC_INVALID; goto cleanup; }
                used |= (UINT64_C(1) << best);
                sel_e[s] = best;
                sel_w[s] = probs[best];
            }
            if (m->flags & IKC_MOE_FLAG_RENORM_TOPK) {
                float wsum = 0.0f;
                for (s = 0; s < top_k; ++s) wsum += sel_w[s];
                if (!isfinite(wsum) || !(wsum > 0.0f)) { st = ARC_INVALID; goto cleanup; }
                for (s = 0; s < top_k; ++s) {
                    sel_w[s] = sel_w[s] / wsum;
                    if (!isfinite(sel_w[s])) { st = ARC_INVALID; goto cleanup; }
                }
            }

            for (s = 0; s < top_k; ++s) {
                const uint32_t e_sel = sel_e[s];
                moe_matvec_one(m->layout, mw->w_gate_all + (size_t)e_sel * (size_t)gate_expert_bytes,
                               xnr, gate, ffn, H);
                moe_matvec_one(m->layout, mw->w_up_all + (size_t)e_sel * (size_t)up_expert_bytes,
                               xnr, up, ffn, H);
                for (c = 0; c < ffn; ++c) {
                    float g = gate[c];
                    gate[c] = (g / (1.0f + expf(-g))) * up[c];
                }
                moe_matvec_one(m->layout, mw->w_down_all + (size_t)e_sel * (size_t)down_expert_bytes,
                               gate, down, H, ffn);
                for (c = 0; c < H; ++c)
                    x[(size_t)r * H + c] += sel_w[s] * down[c];
            }

            for (c = 0; c < H; ++c)
                if (!isfinite(x[(size_t)r * H + c])) { st = ARC_INVALID; goto cleanup; }
        }
    }

cleanup:
    free(ws);
    return st;
}

/* Multi-layer matvec (mode 0), Transformer block (mode 1), or MoE TF block (mode 3). */
static ArcStatus stage_forward(ArcStage stage, ArcBuffer activations, uint32_t rows,
                               uint32_t slot, uint64_t position, ArcStream stream, ArcEvent done) {
    Object *o, *b, *s, *e, *pool;
    const ArcStageDesc *d;
    float *x = NULL, *y = NULL;
    size_t count;
    uint32_t l, r, k;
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
    if (!layout_hidden_valid(o->layout, d->hidden) || !pool->layout || pool->layout != o->layout ||
        pool->mode != o->mode)
        FAIL(ARC_INVALID, "hidden_size, stage layout or mode is incompatible");
    if (o->mode == IKC_STAGE_MODE_TRANSFORMER && !mode_shape_valid(o->layout, o->mode, d))
        FAIL(ARC_INVALID, "Transformer geometry is invalid");
    if (!rows || rows > d->max_rows) FAIL(ARC_INVALID, "rows out of [1, max_rows] bounds");
    if (slot >= d->slots) FAIL(ARC_INVALID, "slot out of bounds");
    if (position > d->kv_tokens || rows > d->kv_tokens - position)
        FAIL(ARC_INVALID, "position + rows exceeds kv_tokens bounds");
    if ((uint64_t)rows * d->hidden > SIZE_MAX / sizeof(float))
        FAIL(ARC_INVALID, "activation byte count overflow");
    count = (size_t)rows * (size_t)d->hidden;
    if (b->bytes < count * sizeof(float)) FAIL(ARC_INVALID, "activation buffer smaller than rows*hidden*4");

    if (o->mode == IKC_STAGE_MODE_MOE_TF) {
        ArcStatus mst;
        size_t ci;
        float *xbuf = (float *)b->data;
        if ((o->layout != IKC_MOE_LAYOUT_Q4_K && o->layout != IKC_MOE_LAYOUT_Q6_K) ||
            pool->mode != IKC_STAGE_MODE_MOE_TF || pool->layout != o->layout ||
            memcmp(&pool->moe, &o->moe, sizeof(o->moe)) != 0 ||
            !ikc_moe_manifest_valid(&o->moe, d->layer_begin, d->layer_end, d->hidden,
                                    d->kv_heads, d->head_dim, (uint32_t)d->kv_dtype))
            FAIL(ARC_INVALID, "MoE stage/pool manifest invalid");
        if ((uint64_t)rows * (uint64_t)d->hidden > UINT32_MAX ||
            (uint64_t)rows * (uint64_t)o->moe.expert_ffn > SIZE_MAX / sizeof(float))
            FAIL(ARC_INVALID, "MoE activation element count overflow");
        for (ci = 0; ci < count; ++ci)
            if (!isfinite(xbuf[ci])) FAIL(ARC_INVALID, "nonfinite MoE input activation");
        mst = cpu_moe_forward(o, pool, xbuf, rows, slot, position);
        if (mst != ARC_OK)
            FAIL(mst, mst == ARC_OOM ? "MoE forward allocation failed" : "MoE forward invalid numerical state");
        e->recorded = 1;
        DONE();
    }

    if (o->mode == IKC_STAGE_MODE_TRANSFORMER) {
        if (!cpu_transformer_forward(o, pool, (float *)b->data, rows, slot, position))
            FAIL(ARC_OOM, "Transformer forward failed (allocation or KV bounds)");
        e->recorded = 1;
        DONE();
    }

    if (o->mode == IKC_STAGE_MODE_REAL_TF) {
        if (o->layout != IKC_REAL_LAYOUT_TAG || pool->layout != IKC_REAL_LAYOUT_TAG ||
            !mode_shape_valid(o->layout, o->mode, d))
            FAIL(ARC_INVALID, "IKRW stage or pool layout invalid");
        if ((uint64_t)rows * o->ffn_dim > SIZE_MAX / sizeof(float) ||
            (uint64_t)rows * o->expert_ffn_dim > SIZE_MAX / sizeof(float) ||
            (uint64_t)rows * o->q_dim > SIZE_MAX / sizeof(float) ||
            (uint64_t)rows * d->hidden > SIZE_MAX / sizeof(float))
            FAIL(ARC_INVALID, "IKRW activation byte count overflow");
        {
            ArcStatus rst = cpu_real_forward(o, pool, (float *)b->data, rows, slot, position);
            if (rst != ARC_OK)
                FAIL(rst, rst == ARC_OOM ? "IKRW forward allocation failed" : "IKRW forward invalid numerical state");
        }
        e->recorded = 1;
        DONE();
    }

    x = (float *)malloc(count * sizeof(float));
    y = (float *)malloc(count * sizeof(float));
    if (!x || !y) { free(x); free(y); FAIL(ARC_OOM, "matvec scratch allocation failed"); }
    memcpy(x, b->data, count * sizeof(float));

    for (l = 0; l < o->layer_count; ++l) {
        const uint8_t *base = o->layers[l].packed;
        for (r = 0; r < rows; ++r) {
            float *xr = x + (size_t)r * d->hidden;
            float *yr = y + (size_t)r * d->hidden;
            uint32_t n;
            if (o->layout == ARCANE_IKC_LAYOUT_Q4_K_PACKED || o->layout == ARCANE_IKC_LAYOUT_Q6_K_PACKED) {
                const uint32_t blk_bytes = o->layout == ARCANE_IKC_LAYOUT_Q4_K_PACKED
                    ? IKC_Q4_K_BLOCK_BYTES : IKC_Q6_K_BLOCK_BYTES;

                for (n = 0; n < d->hidden; ++n) {
                    const uint8_t *row_w = base + (size_t)n * (size_t)(d->hidden / IKC_Q4_K_BLOCK_ELEMS) * blk_bytes;
                    float acc = 0.0f;
                    for (k = 0; k < d->hidden; ++k) {
                        float w = o->layout == ARCANE_IKC_LAYOUT_Q4_K_PACKED
                            ? ikc_q4_k_dequant_elem(row_w + (size_t)(k / IKC_Q4_K_BLOCK_ELEMS) * IKC_Q4_K_BLOCK_BYTES,
                                                    k % IKC_Q4_K_BLOCK_ELEMS)
                            : ikc_q6_k_dequant_elem(row_w + (size_t)(k / IKC_Q6_K_BLOCK_ELEMS) * IKC_Q6_K_BLOCK_BYTES,
                                                    k % IKC_Q6_K_BLOCK_ELEMS);
                        acc += w * xr[k];
                    }
                    yr[n] = acc;
                }
            } else {
                const uint8_t *scales = base + (size_t)d->hidden * (size_t)d->hidden;
                const size_t blocks_per_row = (size_t)d->hidden / IKC_Q8_0_PLANAR_BLOCK_ELEMS;
                for (n = 0; n < d->hidden; ++n) {
                    float acc = 0.0f;
                    const int8_t *qs_row = (const int8_t *)(base + (size_t)n * d->hidden);
                    const uint8_t *sc_row = scales + (size_t)n * blocks_per_row * IKC_Q8_0_PLANAR_SCALE_BYTES;
                    for (k = 0; k < d->hidden; ++k) {
                        uint16_t hbits;
                        float w;
                        const uint8_t *scale = sc_row + (size_t)(k / IKC_Q8_0_PLANAR_BLOCK_ELEMS) *
                                                         IKC_Q8_0_PLANAR_SCALE_BYTES;
                        hbits = (uint16_t)(scale[0] | ((uint16_t)scale[1] << 8));
                        w = ref_fp16_to_fp32(hbits) * (float)qs_row[k];
                        acc += w * xr[k];
                    }
                    yr[n] = acc;
                }
            }
        }
        memcpy(x, y, count * sizeof(float));

        /* Write deterministic K/V observations into this layer's K and V regions. */
        {
            const uint64_t row_elems = (uint64_t)d->kv_heads * d->head_dim;
            const uint64_t k_total_elems = pool->bytes / 4u; /* half of uint16 pool is K */
            const uint64_t layer_off = (uint64_t)l * d->slots * d->kv_tokens * row_elems;
            uint32_t t, q;
            for (t = 0; t < rows; ++t) {
                uint64_t tok_base = layer_off + ((uint64_t)slot * d->kv_tokens + position + t) * row_elems;
                for (q = 0; q < row_elems && tok_base + q < k_total_elems; ++q) {
                    uint16_t kval, vval;
                    uint16_t raw_f;
                    memcpy(&raw_f, &x[(size_t)t * d->hidden + (q % d->hidden)], sizeof(raw_f));
                    kval = (uint16_t)(raw_f ^ (uint16_t)(0xA500u + l * 131u + q * 7u));
                    vval = (uint16_t)(raw_f ^ (uint16_t)(0x5A3Cu + position + t + q * 13u));
                    memcpy((uint8_t *)pool->data + (tok_base + q) * 2u, &kval, 2);
                    memcpy((uint8_t *)pool->data + (k_total_elems + tok_base + q) * 2u, &vval, 2);
                }
            }
        }
    }
    memcpy(b->data, x, count * sizeof(float));
    free(x);
    free(y);
    e->recorded = 1;
    DONE();
}

static ArcStatus lm_head_argmax_cpu(ArcStage stage, ArcBuffer activations, uint32_t rows,
                                   ArcStream stream, ArcEvent done,
                                   uint32_t *best_id_out, float *best_logit_out) {
    Object *o, *b, *s, *e;
    uint32_t H, vocab, v, best_id = 0;
    float *buf, *xn, *logits, best_logit = 0.0f;
    const float *x_last;
    const float *w;
    LOCK();
    o = lookup(stage, OBJ_STAGE);
    b = lookup(activations, OBJ_BUFFER);
    s = lookup(stream, OBJ_STREAM);
    e = lookup(done, OBJ_EVENT);
    REQUIRE(o && b && s && e);
    REQUIRE(o->owner == b->owner && o->owner == s->owner && o->owner == e->owner);
    REQUIRE(o->mode == IKC_STAGE_MODE_REAL_TF && o->has_lm_head);
    REQUIRE(o->desc.wire_dtype == ARC_DT_FP32);
    REQUIRE(rows >= 1u && rows <= o->desc.max_rows);
    REQUIRE(best_id_out && best_logit_out &&
            valid_host_range(best_id_out, sizeof(uint32_t)) &&
            valid_host_range(best_logit_out, sizeof(float)));
    H = o->desc.hidden;
    vocab = o->vocab_size;
    REQUIRE((uint64_t)rows * (uint64_t)H <= b->bytes / sizeof(float));

    x_last = (const float *)b->data + (size_t)(rows - 1u) * H;
    for (v = 0; v < H; ++v)
        if (!isfinite(x_last[v])) FAIL(ARC_INVALID, "nonfinite activation");

    if ((uint64_t)H + (uint64_t)vocab > SIZE_MAX / sizeof(float))
        FAIL(ARC_OOM, "lm_head scratch size overflow");
    buf = (float *)malloc(((size_t)H + (size_t)vocab) * sizeof(float));
    if (!buf) FAIL(ARC_OOM, "lm_head scratch allocation failed");
    xn = buf;
    logits = buf + H;

    w = (const float *)o->output_norm.data;
    {
        float sum = 0.0f, mean, denom, inv;
        for (v = 0; v < H; ++v) {
            if (!isfinite(x_last[v]) || !isfinite(w[v])) {
                free(buf);
                FAIL(ARC_INVALID, "nonfinite activation or output_norm");
            }
            sum += x_last[v] * x_last[v];
        }
        if (!isfinite(sum)) { free(buf); FAIL(ARC_INVALID, "nonfinite RMSNorm sum"); }
        mean = sum / (float)H;
        if (!isfinite(mean)) { free(buf); FAIL(ARC_INVALID, "nonfinite RMSNorm mean"); }
        denom = mean + o->rms_eps;
        if (!isfinite(denom)) { free(buf); FAIL(ARC_INVALID, "nonfinite RMSNorm denom"); }
        inv = 1.0f / sqrtf(denom);
        if (!isfinite(inv) || !(inv > 0.0f)) {
            free(buf);
            FAIL(ARC_INVALID, "nonfinite or nonpositive RMSNorm inverse");
        }
        for (v = 0; v < H; ++v) {
            xn[v] = x_last[v] * inv * w[v];
            if (!isfinite(xn[v])) {
                free(buf);
                FAIL(ARC_INVALID, "nonfinite normalized activation");
            }
        }
    }

    if (o->lm_head.ggml_type == IKC_GGML_TYPE_Q5_0 || o->lm_head.ggml_type == IKC_GGML_TYPE_Q5_1) {
        /* Match host loader's exact interleaved 0,16,1,17,... Q5 accumulation order. */
        size_t rb = 0;
        const uint8_t *base = (const uint8_t *)o->lm_head.data;
        if (!ikc_real_row_bytes(o->lm_head.ggml_type, H, &rb)) {
            free(buf);
            FAIL(ARC_INVALID, "invalid lm_head Q5 row stride");
        }
        for (v = 0; v < vocab; ++v) {
            const uint8_t *src = base + (size_t)v * rb;
            const uint32_t blocks = H / 32u;
            uint32_t b, j;
            float acc = 0.0f;
            if (o->lm_head.ggml_type == IKC_GGML_TYPE_Q5_0) {
                for (b = 0; b < blocks; ++b) {
                    const uint8_t *blk = src + (size_t)b * 22u;
                    uint16_t dh = (uint16_t)((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
                    uint32_t qh = (uint32_t)blk[2] | ((uint32_t)blk[3] << 8) |
                                  ((uint32_t)blk[4] << 16) | ((uint32_t)blk[5] << 24);
                    float d = ikc_real_fp16_to_float(dh);
                    const uint8_t *qs = blk + 6u;
                    uint32_t k0 = b * 32u;
                    for (j = 0; j < 16u; ++j) {
                        uint32_t xh0 = ((qh >> j) & 1u) << 4;
                        uint32_t xh1 = ((qh >> (j + 16u)) & 1u) << 4;
                        float w0 = d * (float)((int)((qs[j] & 15u) | xh0) - 16);
                        float w1 = d * (float)((int)((qs[j] >> 4u) | xh1) - 16);
                        acc += w0 * xn[k0 + j];
                        acc += w1 * xn[k0 + 16u + j];
                    }
                }
            } else {
                for (b = 0; b < blocks; ++b) {
                    const uint8_t *blk = src + (size_t)b * 24u;
                    uint16_t dh = (uint16_t)((uint16_t)blk[0] | ((uint16_t)blk[1] << 8));
                    uint16_t mh = (uint16_t)((uint16_t)blk[2] | ((uint16_t)blk[3] << 8));
                    uint32_t qh = (uint32_t)blk[4] | ((uint32_t)blk[5] << 8) |
                                  ((uint32_t)blk[6] << 16) | ((uint32_t)blk[7] << 24);
                    float d = ikc_real_fp16_to_float(dh), m = ikc_real_fp16_to_float(mh);
                    const uint8_t *qs = blk + 8u;
                    uint32_t k0 = b * 32u;
                    for (j = 0; j < 16u; ++j) {
                        uint32_t xh0 = ((qh >> j) & 1u) << 4;
                        uint32_t xh1 = ((qh >> (j + 16u)) & 1u) << 4;
                        float w0 = d * (float)((qs[j] & 15u) | xh0) + m;
                        float w1 = d * (float)((qs[j] >> 4u) | xh1) + m;
                        acc += w0 * xn[k0 + j];
                        acc += w1 * xn[k0 + 16u + j];
                    }
                }
            }
            logits[v] = acc;
        }
    } else {
        real_matvec_cpu(&o->lm_head, xn, logits, 1u, vocab, H);
    }
    for (v = 0; v < vocab; ++v) {
        float lg = logits[v];
        if (!isfinite(lg)) { free(buf); FAIL(ARC_INVALID, "nonfinite logit"); }
        if (v == 0u || lg > best_logit) { best_logit = lg; best_id = v; }
    }
    free(buf);
    *best_id_out = best_id;
    *best_logit_out = best_logit;
    e->recorded = 1;
    DONE();
}

static ArcStatus query(ArcDevice dev, const char *key, void *value, uint32_t *bytes) {
    static const ArcKvSnapshotV1 snapshots = {
        sizeof(ArcKvSnapshotV1), ARCANE_BACKEND_ABI_V1, snap_bytes, snap_save, snap_restore
    };
    static const IkcLmHeadV1 lm_heads = {
        sizeof(IkcLmHeadV1), ARCANE_BACKEND_ABI_V1, lm_head_argmax_cpu
    };
    static const uint32_t vendor = REF_IKC_VENDOR_ENUM;
    static const uint64_t caps = REF_IKC_CAPS;
    const uint64_t layouts = REF_IKC_LAYOUTS;
    const void *src = NULL;
    uint32_t n = 0;
    LOCK();
    REQUIRE(lookup(dev, OBJ_DEVICE) && key && bytes);
    if (strcmp(key, "vendor") == 0) { src = &vendor; n = sizeof(vendor); }
    else if (strcmp(key, "capability_flags") == 0) { src = &caps; n = sizeof(caps); }
    else if (strcmp(key, "supported_layouts_mask") == 0) { src = &layouts; n = sizeof(layouts); }
    else if (strcmp(key, "kv_snapshot_v1") == 0) { src = &snapshots; n = sizeof(snapshots); }
    else if (strcmp(key, IKC_LM_HEAD_CAP_KEY) == 0) { src = &lm_heads; n = sizeof(lm_heads); }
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
    ARCANE_BACKEND_ABI_V1, sizeof(ArcBackendV1), REF_IKC_BACKEND_NAME,
    probe, device_info, open_device, close_device, mem_info, allocate, deallocate,
    pin_alloc, pin_free, h2d, d2h, stream_create, stream_destroy, event_create,
    event_destroy, event_record, stream_wait_event, event_wait, synchronize,
    kv_pool_create, pool_destroy, stage_open, stage_close, stage_forward, query, last_error
};

ARCANE_BACKEND_EXPORT const ArcBackendV1 *arcane_backend_get_v1(uint32_t requested_abi) {
    return requested_abi == ARCANE_BACKEND_ABI_V1 ? &g_table : NULL;
}
