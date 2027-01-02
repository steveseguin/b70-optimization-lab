# RFC: Phase 1 Hybrid Multi-Vendor Asymmetric Pipeline Parallelism (Intel B70 + NVIDIA CUDA + AMD HIP via IKC)

Status: Phase 1 CUDA/HIP design RFC (proposed); the **Windows 11 cross-vendor OpenCL PP2 backend** (`arcane/plugins/hybrid/ikc_opencl_plugin.c` + `tools/hybrid/arcane_hybrid_run.cpp`, Intel Arc Pro B70 + AMD Radeon RX 9060 XT `gfx1200`) has landed on `main` with measured dense and MoE receipts in [Section 7](#7-landed-win11-cross-vendor-opencl-pp2-receipts).

## 1. Executive Summary & Motivation

Phase 1 adds an optional, dynamically loaded backend boundary and uses it first for **two-stage,
contiguous-layer pipeline parallelism (PP2)**. The initial topology is intentionally asymmetric:
Intel remains the built-in SYCL/Level-Zero backend, while CUDA and HIP are separate runtime plugins.
The first objective is **model capacity with deterministic correctness**, not a promised speedup.

The verified TurinD8 topology is unusually valuable but also unusually hostile to assumptions:

- **Intel Arc Pro B70:** PCI `0000:03:00.0`, vendor/device `8086:e223`, `xe` driver,
  32 GiB VRAM, 32 GiB resizable BAR Region 2, NUMA node 0. It is behind root complex `0000:00`.
  The `00:01.1 <-> 01:00.0` link currently reports 16.0 GT/s x16, with a 32.0 GT/s x16 maximum.
  The internal downstream link `02:01.0 <-> 03:00.0` reports 2.5 GT/s x1 in idle/link-train sysfs
  state. That is a **link observation, not a measured device throughput ceiling**; it must be sampled
  again under verified DMA load before planner calibration.
- **NVIDIA TITAN RTX:** PCI `0000:e1:00.0`, `10de:1e02`, TU102, 24 GiB VRAM, 256 MiB BAR1,
  NUMA node 0. It is behind separate root complex `0000:e0`; `e0:01.1 <-> e1:00.0` has an
  8.0 GT/s x16 maximum and reports 2.5 GT/s x16 at idle. The card is currently bound to `nouveau`;
  the proprietary CUDA driver is not installed, so CUDA execution is not yet available.
- **Host:** single-socket AMD EPYC 9015, 8 cores, 15 GiB RAM and 36 GiB swap. Host memory is a
  constrained transport resource, not an extension of either GPU's VRAM.
- **Heterogeneous pool:** 32 GiB + 24 GiB = **56 GiB aggregate VRAM**, across two vendors and two
  CPU root complexes. “Aggregate” does not mean globally addressable or simultaneously usable without
  per-stage reserves, KV allocation, scratch, and transport headroom.

PP is the right first topology because a layer range can be owned and executed independently by each
vendor. Only the boundary hidden state crosses devices. Cross-vendor TP would instead require every
layer's sharded GEMMs, reductions, KV layout, and synchronization to agree numerically and temporally;
there is no safe assumption of direct CUDA/Level-Zero peer access across these root complexes.

This is a **capacity-driven reversal of scope, not a contradiction of the existing performance screen**.
`results/muse-665-pp2-vs-tp2-screen.md` rejects same-vendor PP2 as a speed optimization: it records one
PP boundary versus 104 Megatron TP2 allreduces for Muse, a theoretical 50% single-chunk decode bubble,
and an external xe-serve comparison favoring overlapped TP2. The screen reports no new Arcane runs.
Phase 1 is for models or context lengths that
do not fit on one card, and for a reusable multi-vendor backend seam. Single-request decode remains
serial across stages; independent replicas remain preferable when each replica fits.

## 2. Verified Codebase Baseline

### 2.1 Device and host-memory seams

- `arcane/include/runtime/device.hpp:2-12` states the hardware contract: a dedicated per-card SYCL
  context, a VRAM reserve, bounded host staging, and queue/free drain. These invariants must survive
  backend abstraction; a plugin must not create a cross-card Intel context or bypass tracked allocation.
- `DeviceContext` is directly SYCL-coupled (`arcane/include/runtime/device.hpp:476-489`): it owns
  `sycl::device`, `sycl::context`, `sycl::queue`, tracked allocations, VRAM accounting, and DMA
  quarantine state. The device-taking constructors build in-order queues
  (`:518-558`). The destructor calls `release_allocs_safe` (`:603-605`, implementation at `:491-516`).
- Memory queries and caps are also Intel/SYCL queries: `hw_total_mem`, `hw_free_mem`, `total_mem`,
  `effective_free_mem`, and `vram_limit` in `arcane/include/runtime/device.hpp:607-670`.
  A generic planner must consume reported bytes, never call these methods through a fake CUDA device.
- `DeviceContext::alloc_dev` checks the reserve before calling `sycl::malloc_device` and tracks bytes
  (`arcane/include/runtime/device.hpp:686-714`). `alloc_dev_aligned` and `alloc_host_pinned` use
  `sycl::aligned_alloc_device` and `sycl::malloc_host` respectively
  (`arcane/include/runtime/device.hpp:716-759`). These are useful Intel implementation seams, not
  vendor-neutral APIs.
- `upload_bytes_staged` performs bounded chunks through `q.memcpy` and `q.wait`
  (`arcane/include/runtime/device.hpp:761-774`).
  Phase 1 needs asynchronous, evented H2D/D2H operations rather than exposing `sycl::queue` in an ABI.
- `enumerate_intel_gpus` prefers `sycl::backend::ext_oneapi_level_zero` but falls back to **all**
  SYCL GPUs if none match (`arcane/include/runtime/device.hpp:1962-1969`). The hybrid planner must
  check backend and PCI identity before assigning ranks. `l0_device_pci_bdf` returns an empty string
  if Level Zero PCI lookup fails (`:450-474`). `make_bcs_copy_queue` attempts Level Zero copy-engine
  interop and falls back to an ordinary in-order SYCL queue (`:1981-2044`).
- In contrast, `arcane/include/runtime/platform.hpp:1-7` has zero SYCL dependency and supplies timing,
  environment, mapping, and host-buffer facilities. `PAGE_ALIGN_BYTES` and `PageAlignedBuffer`
  (`arcane/include/runtime/platform.hpp:105-165`) provide ordinary pageable 4096-byte-aligned RAM,
  explicitly **not** pinned or USM-host memory. It must not be relabeled as pinned staging.

There is a real design tension to resolve, not hide: `DeviceContext::alloc_host_pinned` exists, while
the shared platform contract forbids USM-host allocation. Phase 1 therefore requires a bounded,
transport-specific pin policy reviewed for both vendors. Until that policy and cleanup semantics are
implemented, transport initialization must fail rather than silently substituting pageable memory.

### 2.2 Existing ABI is not the new backend ABI

`arcane/include/runtime/pack_abi.hpp:1-4` explicitly describes an internal lockstep **C++ ABI**.
`PackV1` contains C++ function pointers, `InkOps` exposes STL-bearing signatures, and only symbol
lookup is C (`arcane/include/runtime/pack_abi.hpp:28-86`). `arcane::accepts` checks version, structure size,
family, ABI identifier, and required entry points (`arcane/include/runtime/pack_abi.hpp:90-121`).
`arcane_get_pack_v1` is the exported lookup (`arcane/include/runtime/pack_abi.hpp:124-132`).

This is a good fail-closed validation pattern but the wrong binary contract for independently built
CUDA/HIP plugins. The new ABI must contain only fixed-width scalars, opaque handles, C structs, pointers
to those structs, strings or byte buffers with explicit lifetimes, and function pointers with C linkage.
No C++ object, exception, STL container, SYCL type, or compiler-matched vtable may cross it.

### 2.3 Planner and graph seams

- `arcane/include/runtime/asym_tp2_partition.hpp:1-5` is already CPU-only C++20 with no SYCL, GPU, or
  disk dependency. `GpuRankProfile` carries name, VRAM bandwidth, total bytes, and reserve
  (`:168-182`). `AsymTp2ModelSpec` describes layers, SWA/global geometry, weights, KV, scratch,
  embeddings, and head placement (`:198-233`). `AsymTp2RankSlice` and `AsymTp2Plan` expose exact byte
  accounting, estimated time, imbalance, and fail-closed status (`:301-346`).
- Its arithmetic is reusable as a **reference** for PP.
  `asym_tp2_detail::compute_rank_slice` costs a given GQA head and FFN column split (`:373-516`).
  `plan_asym_tp2` searches TP assignments (`:523-680`). PP assigns contiguous whole layers without
  splitting GQA heads or FFN columns across stages.
- `ModelGraphBase` is the engine-facing graph contract (`arcane/src/models/model_graph.hpp:173-194`).
  Important whole-graph operations include `prepare_kv_append`, `forward_chunk`, position/VRAM queries
  (`:280-285`), host prefill and request lifecycle hooks (`:293-309`), and actual KV layout reporting
  (`:333-336`). There is no generic layer-range or stage-forward interface today.
- Muse is representative of the required refactor. `MuseGlimmerGraph` owns `DeviceContext` objects,
  per-rank `Layer` arrays, KV pointers, embeddings, and head state
  (`arcane/src/models/muse_glimmer_graph.hpp:806-936`). Its `forward` embeds tokens, runs layers
  `[0, cfg_.n_layers)` and evaluates the final norm/head when scores are requested (`:5666-5967`).
  Each PP stage should allocate only the layers and supporting tensors it owns.
- `b70::muse::validate_config` fixes Muse at 52 layers (39 SWA and 13 global), hidden width 6656,
  FF width 19968, two KV heads, and vocabulary 202048 (`arcane/src/models/muse_glimmer_graph.hpp:337-347`).
  `b70::muse::hc_plan::rank_snapshot_bytes` sums all layers for a rank (`:547-566`); PP snapshots
  must instead sum exactly the layers owned by each stage.

### 2.4 IKC is vendor-neutral operator evidence, not a runtime

`examples/ikc/README.md:4-25` says the kit has no Arcane-internal dependency and lists the portable
CUDA/HIP consumer. The kernel `ikc_xetile16_q4_k_gemv_f32` reads `xetile16_v0` Q4_K tiles directly
(`examples/ikc/cuda/xetile16_q4_k_gemv.cu:74-128`). It implements one GEMV operation. The proposed
plugin still needs a model executor and an entry point.

`docs/ikc-adoption-guide.md:40-74` defines deterministic layout/oracle checks and numerical bounds.
Its offline scanner supports NVIDIA ptxas logs and AMD HSACO artifacts
(`docs/ikc-adoption-guide.md:85-102`). The repository already tracks scanner fixtures in
`arcane/tests/ikc_profiles/`, including `ptxas_clean.log` and `amd_spill.hsaco`. This sparse checkout
omits them. Phase 1 needs separate evidence for the actual plugin kernels.

## 3. Phase 1 Dynamic Backend Plugin C ABI

### 3.1 Loading and lifecycle rules

Ship optional `libarcane_backend_cuda.so` and `libarcane_backend_hip.so` beside a versioned manifest.
The packaged Linux executable `bin/arcane` (`docs/release-notes/arcane-v2.7-universal.md:5`) keeps
its Intel oneAPI implementation and gains **no compile-time or link-time CUDA/HIP dependency**.
It uses `dlopen(..., RTLD_NOW | RTLD_LOCAL)` and one `dlsym` for
`arcane_backend_get_v1`; vendor SDK headers and libraries occur only in the corresponding plugin build.

A host-side adapter wraps the existing Intel `DeviceContext`. CUDA and HIP plugins own their contexts,
modules, streams, events, allocations, KV pools, and stage objects. Handles are backend-local and checked
for ownership on every call. No exception may cross the boundary. The host
quiesces streams and stages before destroying a context, and unloads a library only after all handles
from that library are gone.

The following is a concise contract sketch, not an existing header:

```c
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define ARCANE_BACKEND_ABI_V1 1u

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

extern const ArcBackendV1 *arcane_backend_get_v1(uint32_t requested_abi);

#ifdef __cplusplus
}
#endif
```

- **Versioning.** Both sides use the platform C ABI and default packing. The getter returns null
  for unsupported versions. For V1 it returns an immutable plugin-owned table valid until unload.
  Check `abi_version`, then exact `struct_size`, then `backend_id` and every function pointer before
  calling through it. The caller sets the leading `struct_size` of each other struct to its exact
  `sizeof`. Reject mismatches before accessing later fields. Layout or signature changes need a new ABI.
- **Discovery.** Check `probe` count and `device_info` index, PCI identity and required
  `capability_flags` before `open`. Queries taking `ArcDevice` require a successful open. For `query_capabilities`,
  a null value requests the byte count. Otherwise `*value_bytes` supplies capacity and receives the
  required size. Insufficient capacity returns `ARC_INVALID` without writing the value.
- **Ownership.** The plugin owns returned identity and device strings until unload. All strings are
  NUL-terminated UTF-8. The plugin copies any needed descriptor, string and manifest data before
  returning. Creation succeeds only with a nonzero handle or non-null allocation. Failure transfers
  no ownership. The host pairs each successful creation with one matching release on its originating
  backend. A stage borrows its matching KV pool until `stage_close`. Drain work before release,
  destroy dependents first and close the device last.
- **Execution.** `stage_forward` processes layers `[layer_begin, layer_end)` in place on the supplied
  stream. Its device buffer holds tightly packed row-major `[rows, hidden]` values of `wire_dtype`.
  Validate buffer size, `0 < rows <= max_rows`, `slot < slots` and the range starting at `position`
  against `kv_tokens` per slot. The final header still needs separate token embedding, head output
  and KV transaction operations.
- **Completion.** For copies and forwards, `ARC_OK` means submitted. The backend records the supplied
  event after the work on that stream. Handles in a call must belong to the same device. Keep buffers
  and pinned memory live until all uses complete. Reuse events only after completion and all waits.
  Host waits report deferred errors or `ARC_TIMEOUT` after the specified interval in nanoseconds.
- **Errors.** Other status calls return `ARC_OK` on success. Ignore failed outputs except the size
  result above. Copy the plugin's thread-local `last_error()` message before the next backend call
  on that thread or unload. On execution or cleanup failure stop submissions, drain safely and
  quarantine uncertain resources. Never retry a failed release or unload a plugin with live resources.

### 3.2 Failure and portability behavior

- Missing library, unresolved symbol, ABI mismatch, unsupported device, `nouveau`, or failed probe is a
  hard error for an explicitly requested hybrid run. It never becomes a partially initialized stage.
- If hybrid mode was not requested, plugin absence leaves Intel-only behavior untouched. If the model
  fits and the user explicitly requests automatic fallback, the planner may choose the complete B70
  graph; it must print that decision and never claim a 56 GiB hybrid run.
- CUDA and HIP are probed independently. A CUDA failure must not disable HIP or Intel discovery.
- No backend exception, automatic retry loop, driver reset, or silent dtype downgrade is permitted.

## 4. Asymmetric Layer Partitioning & Memory-Aware Planner

### 4.1 New whole-layer planner

Add a CPU-only PP planner alongside, not inside, the TP search. Inputs are ordered stage profiles,
per-layer cost records, non-layer tensors, context/slot geometry, transport measurements, and safety
reserves. A two-stage candidate is `stage0 = [0, k)`, `stage1 = [k, L)`, with `1 <= k < L`.
Every candidate must satisfy, using checked 64-bit arithmetic:

```text
resident(stage) = owned_weights + owned_KV + owned_norms + scratch
                  + embeddings_if_stage0 + final_norm_head_if_last
                  + vision_draft_if_assigned + transport_device_buffers
feasible(stage) = resident(stage) + runtime_reserve(stage) <= probed_usable_VRAM(stage)
```

The objective is lexicographic: reject overflow and unsupported operators; maximize feasible context;
then minimize `max(predicted_stage_time) + unhidden_transport_time`; then maximize minimum headroom.
Predictions are planning aids only. VRAM bandwidth alone is insufficient: profiles need measured decode
and prefill cost per operator family, attention cost, transfer latency/bandwidth, and backend-specific
scratch. When the faster card alone fits, the TP planner recommends TP2 only for a predicted speedup
strictly above `kAsymTp2MinCredibleSpeedup` (1.10) in `arcane/include/runtime/asym_tp2_partition.hpp:327-346`
and `:673-679`. Keep this comparison as a planning check. Performance claims require measurements.

For Muse's 52 layers on B70 + TITAN RTX, the planner should evaluate at least capacity-proportional
**30/22**, compute-shifted **32/20** and **34/18**, and nearby boundaries. These are search examples,
not selected splits: 30/22 follows the 32:24 capacity ratio before reserves, while a larger B70 share
may compensate for slower CUDA kernels, KV growth, or head placement. A model that fits only with a
non-obvious boundary is exactly why exhaustive `k` enumeration is cheap and preferable to a fixed ratio.

### 4.2 Embedding, head, hybrid, SWA, and MoE ownership

- **Embedding:** stage zero owns `token_embd` and produces `[M,H]` hidden states. Host embedding is a
  separate explicitly costed option; the existing Muse host path must not be silently replicated to a
  second GPU. Picture/vision inputs stay with stage zero unless their stage assignment is explicit.
- **LM head:** the final stage owns final norm, `output`, logits/argmax or sampling, and returns only
  the small selected-token result. A CUDA/HIP head is admitted only after numerical parity. Keeping the
  head on B70 would require a return hidden-state/logit transfer and must be a separately costed plan.
- **SWA/global hybrid layers:** each layer's cost record includes physical KV allocation and live decode
  reads separately. Global layers scale with context; SWA layers include mirrored ring allocation but
  scan only their live window. Preserve the distinction already documented in
  `arcane/include/runtime/asym_tp2_partition.hpp:17-23`.
- **MoE:** all experts assigned to a layer remain resident on that stage. Capacity accounts for every
  expert; decode-read estimates may use the actual top-k routing distribution only when deterministic
  worst-case memory and scratch still fit. Routing and expert compute never cross a stage mid-layer.
- **Full-precision KV:** Phase 1 uses BF16/FP16 KV only. Compressed KV is not a capacity escape hatch.

### 4.3 KV pools and prefix snapshots

The host assigns each stage a dedicated backend-managed `ArcKvPool` for its layers and slots.
KV bytes stay on that backend. A prefix checkpoint is a distributed transaction containing prompt digest, model
and weight digests, split point, KV dtype/layout, position, per-stage ring state, per-stage byte lengths,
and checksums. It becomes visible only after both stages finish their snapshot; restore succeeds only
after both validate and restore the same checkpoint. Cancellation or either stage's failure invalidates
the whole checkpoint, not just the local half.

Wide-slot prefill, reset, rewind, cancellation, and append reservation need orchestration around the
existing whole-graph methods. In particular, `prepare_kv_append` must reserve on both stages before
either commits rows, and current position advances only after the final stage succeeds. Snapshot size
calculations such as Muse's `rank_snapshot_bytes` need layer-range parameters and tests at both sides of
every candidate split.

## 5. Inter-Stage Activation Transport & IKC Alignment

### 5.1 Transport protocol

Use two bounded buffer sets per direction, each with producer and consumer events:

1. The source copy stream waits on the forward event `done` via `stream_wait_event` before D2H.
2. The host calls `event_wait` on the D2H event and publishes the pinned buffer only on success.
   Events stay local to their backend. If the backends cannot share a pinned allocation safely,
   the host copies between their pinned buffers through a bounded pageable buffer.
3. The destination enqueues H2D on its copy stream, records readiness, and makes its compute stream wait.
4. Reuse host staging only after the H2D event completes successfully. The source device buffer
   stays busy through D2H and the destination device buffer through its consuming forward.

No CPU thread busy-waits on GPU work, no next chunk overwrites a live buffer, and teardown waits or
quarantines uncertain DMA exactly once. Double buffering overlaps adjacent prefill chunks; it cannot
remove the serial dependency of a single decode token. Buffer counts and bytes are capped explicitly
because the host has only 15 GiB RAM and must not swap during inference.

The wire descriptor is row-major `[M,H]`, tightly packed, little-endian, with explicit dtype, byte
length, position, request/slot identity, and checksum in debug validation. BF16 and FP16 are the target
compact formats; FP32 is the mandatory reference/control format. Muse stores hidden states in FP32
(`Rank::x` in `arcane/src/models/muse_glimmer_graph.hpp:844-849`, used at `:5749-5769`).
A 16-bit conversion is **not presumed lossless**. Exact-output gates
must pass before any default use; changed output is recorded as lossy and is not silently adopted.

### 5.2 Concrete bandwidth and latency math

For Muse `H = 6656`, one BF16/FP16 decode row is `6656 * 2 = 13,312 B` (13.00 KiB); FP32 is 26.00 KiB.
Each estimate covers one copy of `M × 13,312` bytes at the assumed rate, excluding fixed overhead.

| Payload | PCIe Gen3 x16 at 12.5 GB/s usable | PCIe Gen4 x16 at 25 GB/s usable |
|---|---:|---:|
| Decode, `M=1`, BF16/FP16 | 1.06 microseconds | 0.53 microseconds |
| Prefill, `M=256`, BF16/FP16 (3.25 MiB) | 0.273 ms | 0.136 ms |
| Prefill, `M=4096`, BF16/FP16 (52 MiB) | 4.36 ms | 2.18 ms |

These are bandwidth floors, **not end-to-end predictions**. A cross-root-complex host bounce includes
at least source D2H, possible CPU copying between vendor-owned buffers, destination H2D, event latency,
and synchronization on both runtimes. Fixed launch/event latency dominates tens-of-KB decode transfers;
the TITAN RTX's Gen3-class maximum link also prevents treating both ends as Gen4. Neither vendor's idle
sysfs width/speed is a calibrated transfer rate. Acceptance must measure achieved D2H, CPU bounce, H2D,
and total stage-to-stage latency under load, including the B70 internal-link observation.

Decode is therefore latency-bound despite tiny payloads, while long prefill becomes bandwidth-sensitive.
Pipeline scheduling should use fixed causal micro-chunks and measured cost records; it must not hide a
regression by increasing batch size or reusing warmed prefixes.

### 5.3 IKC offline profiles and validator gates

The portable `.cu` reference is the common source seed for CUDA and HIP operators, but each backend
must compile and validate its own target artifact. Keep conformance records separate
from the scanner fixtures in `arcane/tests/ikc_profiles/`. Run the following subcommands with
`python3 -I -S ikc/ikc.pyz` from the repository root.

- **CUDA:** preserve the exact source hash, IKC layout, target (`sm_75` for TITAN RTX), PTX, ptxas
  resource log, and final loaded module hash. Run `scan <ptxas-log> --profile nvidia-cuda` on the ptxas
  evidence. PTX text alone is not proof of spill-free SASS or of runtime loading.
- **HIP:** preserve target ISA, HSACO, compiler metadata, and loaded module hash. Run
  `scan <hsaco> --profile amd-rocm`; unsupported artifacts exit unsupported rather than passing.
- **Both:** reject spills and compiler errors. Run `check-layout xetile16 --cmd <packer>` and all
  applicable oracles. `check-oracle xetile16_q4_k_gemv_fp32_v0 --cmd <runner>` tests only `M=1`
  at `N×K = 16×256` and `32×512` (`check-oracle --list`). Its FP64 reference bounds are
  `max_abs <= 5e-4` and `rel_l2 <= 1e-4`. Test row invariance separately for supported `M=1..8`.
- **Stage admission:** the host and `stage_open` verify the profile's backend, architecture, weight digest,
  kernel hash and IKC layout before weight upload. Missing or mismatched evidence fails closed.

The reference `ikc_xetile16_q4_k_gemv_f32` uses FP32 accumulation and FMA. Replacing it with a different
accumulation order, tensor-core path, or reduced-precision intermediate is a new numerical contract and
requires a new oracle/result, not an assumption based on equal weight bytes.

## 6. Packaging, Failure Isolation, Non-Goals & Deterministic Verification Plan

### 6.1 Packaging and isolation

- Intel-only distribution remains sufficient to run existing lanes. CUDA/HIP packages are optional,
  architecture-scoped plugins with ABI version, compiler/runtime identity, device target, hashes, and
  IKC evidence in their manifests.
- A package check inspects dynamic dependencies of the produced `bin/arcane`: no CUDA, HIP or ROCm
  library may appear. Only plugin libraries may carry those dependencies.
- Load plugins by explicit configured module name or trusted application-relative module directory;
  never search arbitrary working directories. Reject duplicate backend IDs and ambiguous device BDFs.
- Run non-Intel stage drivers in a supervised worker process where practical. IPC serializes metadata
  and shared-buffer identifiers. Pointers, handles and vtables stay process-local. A worker crash
  fails the request and shuts down the hybrid run without automatic restart. Shared host buffers
  must have explicit lifetime and size checks.
- Driver errors, OOM, invalid handles, unsupported profiles, and copy timeouts are surfaced with stage,
  BDF, operation, and request identity. Cleanup stops submissions, drains valid queues, quarantines
  unknown DMA, and unloads last. No reboot/reset recommendation follows from a software error alone.

### 6.2 Explicit non-goals for Phase 1

- No cross-vendor TP, expert parallelism, tensor-parallel collectives, or direct peer-memory requirement.
- More than two stages, dynamic load balancing during a request, and automatic migration are deferred.
- No claim that PP accelerates a model that already fits on B70, and no same-vendor PP re-litigation.
- No compressed KV, quantized activation transport presented as lossless, speculative-token shortcut,
  prompt/KV warming, or output-changing default.
- No resident model server, external publication, firmware/boot/power change, or host swap/cache tuning.
- No expectation that the current `nouveau` binding can run CUDA. TurinD8 hybrid execution waits for a
  correctly installed proprietary NVIDIA driver; all host-only and Intel-only gates can proceed first.

### 6.3 Deterministic acceptance gates

**G0 — Host-only ABI and planner.** A C-only consumer compiles against the final ABI without SYCL,
CUDA, or HIP headers. Tests cover wrong ABI, short/long structs, null required functions, duplicate
handles, invalid layer ranges, arithmetic overflow, zero free VRAM, missing plugins, and unsupported
dtypes. Planner enumeration is deterministic for every `k`, respects reserves, and reproduces its plan
and digest across repeated runs.

**G1 — Existing Intel behavior.** With no plugins installed, existing Intel-only graph construction,
memory accounting, prefix save/restore, and token output remain unchanged. Dependency inspection proves
that merely building plugin support did not add CUDA/HIP linkage.

**G2 — Offline operator admission.** CUDA PTX/ptxas and AMD HSACO evidence passes the IKC scan, layout,
oracle, target, and hash checks above. Unsupported artifacts fail closed. These gates are required even
when no corresponding physical GPU is attached.

**G3 — Layer-range parity.** For each flagship admitted model, run contiguous ranges against the
single-backend whole-graph reference where memory permits. Test every candidate split used by the
planner, positions around zero/context/SWA-ring boundaries, `M=1`, `M=2`, `M=8`, and maximum prefill
chunk. Compare boundary activations in FP32 and final greedy tokens; retain logits/ULP evidence where
the existing oracle defines it. A 16-bit wire is accepted only under its preregistered quality contract.

**G4 — Distributed state.** Save/restore prefixes with hits on neither, one, and both stages; verify that
one-sided checksum, position, KV-layout, or weight-digest mismatch rejects the checkpoint. Test cancel
and failure after stage zero append but before stage one commit, buffer reuse, reset, rewind, and two
slots sharing a prefix. No request may observe half-committed KV.

**G5 — TurinD8 CUDA bring-up, after driver installation.** Confirm `0000:e1:00.0` is bound to the NVIDIA
driver, plugin probe reports TU102 and 24 GiB at that BDF, and Intel still reports `0000:03:00.0`.
Probe failure with `nouveau` must remain a clean negative test. Allocate up to the planned usable bytes,
not the raw 56 GiB sum, and leave both runtime reserves intact.

**G6 — Loaded transport.** Measure pinned D2H, any CPU bounce, H2D, and end-to-end activation latency at
`M=1`, `M=256`, and long-prefill sizes with double buffering on and off. Re-sample every PCI link under
load, especially `02:01.0 <-> 03:00.0`; retain idle observations separately. Verify event ordering with
payload sequence numbers/checksums and prove that teardown cannot reuse a live pinned buffer.

**G7 — End-to-end acceptance.** First demonstrate a model/context that fails single-card VRAM planning
but fits the selected PP split, with exact deterministic output and full 16-bit KV. Then compare against
the fastest feasible single-card configuration using fresh processes and preregistered interleaved runs.
Report prefill time, decode latency, throughput, stage idle time, transport time, memory per stage, and
correctness together. Two fresh runs are the minimum for any speed observation; capacity success without
a speed win is still a valid Phase 1 result.

### 6.4 Completion criteria

Phase 1 is complete only when optional packaging, fail-closed discovery, whole-layer planning, CUDA/HIP
operator admission, contiguous stage execution, evented host transport, and distributed KV/prefix state
all pass their gates. A plugin that merely allocates memory or launches the IKC reference GEMV is not a
hybrid inference implementation. The first TurinD8 headline, if any, must state the exact split, wire
format, driver/module hashes, measured link/transport behavior, memory reserves, and quality result.

---

## 7. Landed Win11 Cross-Vendor OpenCL PP2 Receipts

While TurinD8 CUDA/HIP Phase 1 remains in RFC design, the Win11 cross-vendor OpenCL pipeline (`arcane/plugins/hybrid/ikc_opencl_plugin.c` + `tools/hybrid/arcane_hybrid_run.cpp`) on **Intel Arc Pro B70 + AMD Radeon RX 9060 XT (`gfx1200`, PAL `3661.0`)** has landed across three verified waves:

- **Initial bring-up (`75eadbcb64`) — [`results/hybrid-win11-b70-rx9060xt-ai5090.md`](../results/hybrid-win11-b70-rx9060xt-ai5090.md):**
  - `qwen2.5-0.5b-instruct-q8_0.gguf` (`20/4`, `ctx=64`): **`198.72 tok/s`** (`5.0322 ms/tok`, `3.14×` vs `63.27 tok/s` baseline), **`24/24` exact parity** (`rel_L2=5.58e-7`, `lm_host=24/24`).
  - Eliminated the `10.5×` AMD PAL 2-queue cliff (`borrowed_queue`), broken `cl_khr_subgroups` `136 vs 528` (`IKC_HAVE_WAVE32_LDS`), and `~64.8 MiB` PAL pool spill (lazy-grow `scratch_rows`).
- **Wave E1 (`faee88cc89`) — [`results/hybrid-win11-qwen3-8b-q4km-b70-rx9060xt.md`](../results/hybrid-win11-qwen3-8b-q4km-b70-rx9060xt.md):**
  - `Qwen3-8B-Q4_K_M.gguf` (`5,027,783,488` B, SHA-256 `d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785`): **`38.95 tok/s`** (`25.6722 ms/tok`, Hybrid B-GPU-2L `B70[0,34)+AMD[34,36)+AMD lm_head`, `ctx=128`), **`1.08×` faster than single-GPU B70 (`36.14 tok/s`)**.
  - Fixed the AMD PAL `<128 MiB` silent PCIe/host-read spill (`1.8 GB/s` at `64–112 MiB` vs `218.0–259.2 GB/s` at `>=128 MiB`, `267 GB/s` on `lm_head` in `34/2`, `259 GB/s` in `35/1`) via a single pure OpenCL 1.2 `>=128 MiB` `clCreateSubBuffer` `weight_arena` + wave32 LDS `Q4_K` (`q4_k_row_lane32`, `271.2 GB/s`) / `Q6_K` (`q6_k_row_lane32`, `294.2 GB/s`).
  - **`32/32` exact parity** vs single-stage B70 (`24/24` with `rel_L2=2.209e-7` on B-GPU `35/1`; `32/32` at `s=32`). `qwen2.5-0.5b-instruct-q8_0` (`20/4 ctx=64`) reached **`210.73 tok/s`** and **`30.7×` faster stage-1 prefill** (`71.79 → 2.34 ms`).
- **Wave F2 (`e877668627`) — [`results/hybrid-win11-qwen3-30b-a3b-q4km-b70-rx9060xt.md`](../results/hybrid-win11-qwen3-30b-a3b-q4km-b70-rx9060xt.md):**
  - `Qwen3-30B-A3B-Q4_K_M.gguf` (`18,556,686,912` B / `17.28 GiB`, SHA-256 `9f1a24700a339b09c06009b729b5c809e0b64c213b8af5b711b3dbdfd0c5ba48`, `qwen3moe`, `48L`, `128` experts, `top_k=8`): **`26.35 tok/s`** (`ctx=64 s=24`; `1.020×` vs solo B70 `25.84 tok/s`, and `26.28 tok/s` **`1.023×`** vs solo B70 `25.69 tok/s` at `ctx=64 s=32`).
  - Collapsed **`40 → 2` fused OpenCL 1.2 wave32 LDS MoE kernels per layer** (`ikc_real_moe_gu_swiglu_q4_k` `242 GB/s` / `58.56 us`, `ikc_real_moe_down_all_q6_k` `231 GB/s` / `44.72 us`) plus multi-WG `float4` router (`ikc_real_moe_router_logits_f32`) / 64-lane LDS top-k (`ikc_real_moe_topk_from_logits`), cutting marginal AMD MoE layer cost from `1.398` to **`0.493 ms/layer`** (**`2.84×` faster**, and **`1.52×` faster/layer than B70's `0.75 ms/layer`**).
  - **`32/32` exact parity** vs single-stage B70 (`46/2 ctx=128 s=32`, **`rel_L2=1.980e-6`**, `lm_head_host=32/32`).
