/* Host-only POSIX mock. All work completes synchronously. */
#define _POSIX_C_SOURCE 200809L
#define ARCANE_BACKEND_BUILD_PLUGIN
#include "arcane_backend_abi.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>

#ifndef MOCK_VENDOR_ID
#define MOCK_VENDOR_ID 0
#endif
#ifndef MOCK_VENDOR_ENUM
#define MOCK_VENDOR_ENUM ARCANE_VENDOR_MOCK
#endif
#ifndef MOCK_BACKEND_NAME
#define MOCK_BACKEND_NAME "mock-backend"
#endif

#define TOTAL (UINT64_C(32) << 30)
#define USABLE (UINT64_C(30) << 30)
#define CAPS (ARCANE_CAP_PINNED_HOST | ARCANE_CAP_ASYNC_DMA | ARCANE_CAP_BF16 | \
              ARCANE_CAP_FP16 | ARCANE_CAP_KV_SNAPSHOT | ARCANE_CAP_STAGE_FORWARD)

/* Each DSO has a distinct address range. Issue tokens once, never dereference
 * caller handles, and fail closed on mock exhaustion. The registry lock covers
 * lookup through last use, including close, so no handle can race destruction. */
enum Kind { DEVICE, STREAM, EVENT, BUFFER, PIN, POOL, STAGE };
typedef struct Object {
    enum Kind kind;
    uint64_t id, owner, bytes;
    void *data;
    ArcStageDesc desc;
    ArcKvPool pool;
    int recorded;
    struct Object *next;
} Object;
static unsigned char tokens[65536];
static size_t issued;
static Object *objects;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static __thread const char *error_text;

static const char *last_error(void) { return error_text ? error_text : ""; }

static ArcStatus finish(ArcStatus status, const char *message) {
    error_text = message;
    pthread_mutex_unlock(&lock);
    return status;
}

#define BEGIN() ((void)pthread_mutex_lock(&lock))
#define FAIL(code, msg) return finish((code), (msg))
#define DONE() return finish(ARC_OK, "")
#define REQUIRE(condition) do { if (!(condition)) FAIL(ARC_INVALID, #condition); } while (0)

static Object *lookup(uint64_t id, enum Kind kind) {
    Object *o;
    for (o = objects; o; o = o->next)
        if (o->id == id && o->kind == kind) return o;
    return NULL;
}

static Object *pinned(ArcDevice dev, const void *ptr) {
    Object *o;
    for (o = objects; o; o = o->next)
        if (o->kind == PIN && o->owner == dev && o->data == ptr) return o;
    return NULL;
}

static void release(Object *o) {
    Object **link = &objects;
    while (*link != o) link = &(*link)->next;
    *link = o->next;
    free(o->data);
    free(o);
}

/* One physical mock GPU, even across multiple open contexts. */
static uint64_t available(void) {
    uint64_t left = USABLE;
    Object *o;
    for (o = objects; o; o = o->next)
        if (o->kind == BUFFER || o->kind == POOL) left -= o->bytes;
    return left;
}

static Object *create(enum Kind kind, ArcDevice owner, uint64_t bytes, uint64_t alignment) {
    Object *o;
    if (issued == sizeof(tokens) || bytes > SIZE_MAX || bytes > USABLE ||
        (kind != PIN && bytes > available())) return NULL;
    o = malloc(sizeof(*o));
    if (!o) return NULL;
    *o = (Object){.kind = kind, .owner = owner, .bytes = bytes, .next = objects};
    if (bytes) {
        if (alignment > sizeof(void *)) {
            if (posix_memalign(&o->data, (size_t)alignment, (size_t)bytes) != 0) {
                free(o);
                return NULL;
            }
            memset(o->data, 0, (size_t)bytes);
        } else {
            o->data = calloc(1, (size_t)bytes);
            if (!o->data) { free(o); return NULL; }
        }
    }
    o->id = (uint64_t)(uintptr_t)&tokens[issued++];
    objects = o;
    return o;
}

static ArcStatus probe(uint32_t *count) {
    BEGIN();
    REQUIRE(count);
    *count = 1;
    DONE();
}

static ArcStatus device_info(uint32_t index, ArcDeviceInfo *out) {
    BEGIN();
    REQUIRE(!index && out && out->struct_size == sizeof(*out));
    *out = (ArcDeviceInfo){
        sizeof(*out), 0, MOCK_BACKEND_NAME,
        MOCK_VENDOR_ENUM == ARCANE_VENDOR_AMD_HIP || MOCK_VENDOR_ID == 2 ?
            "0000:83:00.0" : "0000:43:00.0",
        "mock-driver-1", "mock-v1", TOTAL, available(), 512, CAPS
    };
    DONE();
}

static ArcStatus open_device(uint32_t index, ArcDevice *out) {
    BEGIN();
    REQUIRE(!index && out);
    Object *o = create(DEVICE, 0, 0, 0);
    if (!o) FAIL(ARC_OOM, "device");
    *out = o->id;
    DONE();
}

static ArcStatus close_device(ArcDevice dev) {
    BEGIN();
    Object *o = lookup(dev, DEVICE), *child;
    REQUIRE(o);
    for (child = objects; child; child = child->next) REQUIRE(child->owner != dev);
    release(o);
    DONE();
}

static ArcStatus mem_info(ArcDevice dev, uint64_t *total, uint64_t *free_bytes) {
    BEGIN();
    REQUIRE(lookup(dev, DEVICE) && total && free_bytes);
    *total = TOTAL;
    *free_bytes = available();
    DONE();
}

static ArcStatus allocate(ArcDevice dev, uint64_t bytes, uint64_t alignment, ArcBuffer *out) {
    BEGIN();
    REQUIRE(lookup(dev, DEVICE) && out && bytes && alignment && alignment <= SIZE_MAX &&
            !(alignment & (alignment - 1)));
    if (alignment > (UINT64_C(1) << 20)) FAIL(ARC_UNSUPPORTED, "alignment");
    Object *o = create(BUFFER, dev, bytes, alignment);
    if (!o) FAIL(ARC_OOM, "device buffer");
    *out = o->id;
    DONE();
}

static ArcStatus deallocate(ArcDevice dev, ArcBuffer buf) {
    BEGIN();
    Object *o = lookup(buf, BUFFER);
    REQUIRE(o && o->owner == dev);
    release(o);
    DONE();
}

static ArcStatus pin_alloc(ArcDevice dev, uint64_t bytes, void **out) {
    BEGIN();
    REQUIRE(lookup(dev, DEVICE) && out && bytes);
    Object *o = create(PIN, dev, bytes, 0);
    if (!o) FAIL(ARC_OOM, "pinned buffer");
    *out = o->data;
    DONE();
}

static ArcStatus pin_free(ArcDevice dev, void *ptr) {
    BEGIN();
    Object *o = pinned(dev, ptr);
    REQUIRE(o);
    release(o);
    DONE();
}

static ArcStatus make_child(ArcDevice dev, enum Kind kind, uint64_t *out) {
    BEGIN();
    REQUIRE(lookup(dev, DEVICE) && out);
    Object *o = create(kind, dev, 0, 0);
    if (!o) FAIL(ARC_OOM, "stream/event");
    *out = o->id;
    DONE();
}

static ArcStatus destroy(uint64_t id, enum Kind kind) {
    BEGIN();
    Object *o = lookup(id, kind);
    REQUIRE(o);
    if (kind == POOL) {
        Object *s;
        for (s = objects; s; s = s->next) REQUIRE(s->pool != id);
    }
    release(o);
    DONE();
}

static ArcStatus stream_create(ArcDevice d, ArcStream *s) { return make_child(d, STREAM, s); }
static ArcStatus event_create(ArcDevice d, ArcEvent *e) { return make_child(d, EVENT, e); }
static ArcStatus stream_destroy(ArcStream s) { return destroy(s, STREAM); }
static ArcStatus event_destroy(ArcEvent e) { return destroy(e, EVENT); }
static ArcStatus pool_destroy(ArcKvPool p) { return destroy(p, POOL); }
static ArcStatus stage_close(ArcStage s) { return destroy(s, STAGE); }

static ArcStatus event_record(ArcStream stream, ArcEvent event) {
    BEGIN();
    Object *s = lookup(stream, STREAM), *e = lookup(event, EVENT);
    REQUIRE(s && e && s->owner == e->owner);
    e->recorded = 1;
    DONE();
}

static ArcStatus stream_wait_event(ArcStream stream, ArcEvent event) {
    BEGIN();
    Object *s = lookup(stream, STREAM), *e = lookup(event, EVENT);
    REQUIRE(s && e && s->owner == e->owner && e->recorded);
    DONE();
}

static ArcStatus event_wait(ArcEvent event, uint64_t timeout_ns) {
    (void)timeout_ns;
    BEGIN();
    Object *e = lookup(event, EVENT);
    REQUIRE(e && e->recorded);
    DONE();
}

static ArcStatus synchronize(ArcStream stream, uint64_t timeout_ns) {
    (void)timeout_ns;
    BEGIN();
    REQUIRE(lookup(stream, STREAM));
    DONE();
}

/* V1 mock copies accept only the base of an owned pinned allocation. */
static ArcStatus copy(ArcStream stream, ArcBuffer buf, const void *host,
                      uint64_t bytes, ArcEvent done, int to_host) {
    BEGIN();
    Object *s = lookup(stream, STREAM), *e = lookup(done, EVENT), *b = lookup(buf, BUFFER);
    REQUIRE(s && e && b && s->owner == e->owner && s->owner == b->owner);
    Object *h = pinned(s->owner, host);
    REQUIRE(h && bytes && bytes <= h->bytes && bytes <= b->bytes);
    if (to_host) memcpy(h->data, b->data, (size_t)bytes);
    else memcpy(b->data, h->data, (size_t)bytes);
    e->recorded = 1;
    DONE();
}

static ArcStatus h2d(ArcStream s, ArcBuffer b, const void *p, uint64_t n, ArcEvent e) {
    return copy(s, b, p, n, e, 0);
}
static ArcStatus d2h(ArcStream s, void *p, ArcBuffer b, uint64_t n, ArcEvent e) {
    return copy(s, b, p, n, e, 1);
}

/* One K and V tensor per layer, each with two bytes per element. */
static ArcStatus pool_create(ArcDevice dev, const ArcStageDesc *d, ArcKvPool *out) {
    BEGIN();
    REQUIRE(lookup(dev, DEVICE) && out && d && d->struct_size == sizeof(*d));
    REQUIRE(d->layer_begin < d->layer_end && d->hidden && d->max_rows && d->slots &&
            d->kv_tokens && d->kv_heads && d->head_dim &&
            (!d->weight_manifest_bytes || d->weight_manifest));
    if ((d->kv_dtype != ARC_DT_BF16 && d->kv_dtype != ARC_DT_FP16) ||
        d->wire_dtype != ARC_DT_FP32 || d->weight_manifest_bytes || d->scratch_bytes)
        FAIL(ARC_UNSUPPORTED, "mock requires 16-bit KV, FP32 wire and synthetic weights");
    const uint64_t factors[] = {d->layer_end - d->layer_begin, d->slots, d->kv_tokens,
                                d->kv_heads, d->head_dim};
    uint64_t bytes = 4;
    for (size_t i = 0; i < sizeof(factors)/sizeof(*factors); ++i) {
        if (factors[i] > USABLE / bytes) FAIL(ARC_OOM, "KV capacity");
        bytes *= factors[i];
    }
    Object *o = create(POOL, dev, bytes, 0);
    if (!o) FAIL(ARC_OOM, "KV pool");
    o->desc = *d;
    o->desc.weight_manifest = NULL;
    *out = o->id;
    DONE();
}

static ArcStatus snapshot_bytes(ArcKvPool pool, uint64_t *out) {
    BEGIN();
    Object *o = lookup(pool, POOL);
    REQUIRE(o && out);
    *out = o->bytes;
    DONE();
}

static ArcStatus save(ArcKvPool pool, void *dst, uint64_t bytes) {
    BEGIN();
    Object *o = lookup(pool, POOL);
    REQUIRE(o && dst && bytes == o->bytes);
    memcpy(dst, o->data, (size_t)bytes);
    DONE();
}

static ArcStatus restore(ArcKvPool pool, const void *src, uint64_t bytes) {
    BEGIN();
    Object *o = lookup(pool, POOL);
    REQUIRE(o && src && bytes == o->bytes);
    memcpy(o->data, src, (size_t)bytes);
    DONE();
}

static ArcStatus stage_open(ArcDevice dev, const ArcStageOpen *args, ArcStage *out) {
    BEGIN();
    REQUIRE(out && args && args->struct_size == sizeof(*args));
    Object *pool = lookup(args->kv_pool, POOL);
    const ArcStageDesc *d = args->desc;
    REQUIRE(pool && pool->owner == dev && d && d->struct_size == sizeof(*d));
    const ArcStageDesc *p = &pool->desc;
    REQUIRE(d->model_family == p->model_family && d->layer_begin == p->layer_begin &&
            d->layer_end == p->layer_end && d->hidden == p->hidden &&
            d->max_rows == p->max_rows && d->kv_heads == p->kv_heads &&
            d->head_dim == p->head_dim && d->slots == p->slots &&
            d->kv_dtype == p->kv_dtype && d->wire_dtype == p->wire_dtype &&
            d->kv_tokens == p->kv_tokens && !d->weight_manifest_bytes && !d->scratch_bytes);
    Object *o = create(STAGE, dev, 0, 0);
    if (!o) FAIL(ARC_OOM, "stage");
    o->pool = pool->id;
    o->desc = *p;
    *out = o->id;
    DONE();
}

static ArcStatus stage_forward(ArcStage stage, ArcBuffer activations, uint32_t rows,
                               uint32_t slot, uint64_t position, ArcStream stream, ArcEvent done) {
    BEGIN();
    Object *o = lookup(stage, STAGE), *b = lookup(activations, BUFFER);
    Object *s = lookup(stream, STREAM), *e = lookup(done, EVENT);
    REQUIRE(o && b && s && e && b->owner == o->owner &&
            s->owner == o->owner && e->owner == o->owner);
    const ArcStageDesc *d = &o->desc;
    const uint64_t count = (uint64_t)rows * d->hidden;
    REQUIRE(rows && rows <= d->max_rows && slot < d->slots && position <= d->kv_tokens &&
            rows <= d->kv_tokens - position && count <= b->bytes / sizeof(float));
    /* Byte access also supports pinned inputs populated as unsigned char. */
    unsigned char *data = b->data;
    for (uint32_t l = d->layer_begin; l < d->layer_end; ++l) {
        const float scale = 1.0f + 0.0005f * (float)((l % 9u) + 1u);
        const float bias = 0.0078125f * (float)((int)(l % 7u) - 3);
        for (size_t i = 0; i < count; ++i) {
            float x;
            memcpy(&x, data + i * sizeof(x), sizeof(x));
            volatile float prod = x * scale;
            x = prod + bias;
            memcpy(data + i * sizeof(x), &x, sizeof(x));
        }
    }
    e->recorded = 1;
    DONE();
}

static ArcStatus query(ArcDevice dev, const char *key, void *value, uint32_t *bytes) {
    static const ArcKvSnapshotV1 snapshots = {
        sizeof(ArcKvSnapshotV1), ARCANE_BACKEND_ABI_V1, snapshot_bytes, save, restore
    };
    static const uint32_t vendor = MOCK_VENDOR_ENUM;
    static const uint64_t caps = CAPS;
    const void *src;
    uint32_t n;
    BEGIN();
    REQUIRE(lookup(dev, DEVICE) && key && bytes);
    if (!strcmp(key, "vendor")) { src = &vendor; n = sizeof(vendor); }
    else if (!strcmp(key, "capability_flags")) { src = &caps; n = sizeof(caps); }
    else if (!strcmp(key, "kv_snapshot_v1")) { src = &snapshots; n = sizeof(snapshots); }
    else FAIL(ARC_UNSUPPORTED, "unknown capability");
    if (value && *bytes < n) {
        *bytes = n;
        FAIL(ARC_INVALID, "short capability buffer");
    }
    *bytes = n;
    if (value) memcpy(value, src, n);
    DONE();
}

static const ArcBackendV1 table = {
    ARCANE_BACKEND_ABI_V1, sizeof(ArcBackendV1), MOCK_BACKEND_NAME,
    probe, device_info, open_device, close_device, mem_info, allocate, deallocate,
    pin_alloc, pin_free, h2d, d2h, stream_create, stream_destroy, event_create,
    event_destroy, event_record, stream_wait_event, event_wait, synchronize,
    pool_create, pool_destroy, stage_open, stage_close, stage_forward, query, last_error
};

ARCANE_BACKEND_EXPORT const ArcBackendV1 *arcane_backend_get_v1(uint32_t requested_abi) {
    return requested_abi == ARCANE_BACKEND_ABI_V1 ? &table : NULL;
}
