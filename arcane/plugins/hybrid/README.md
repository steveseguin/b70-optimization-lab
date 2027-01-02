# Hybrid Multi-Vendor Backend Plugins (`ARCANE_BACKEND_ABI_V1`)

Standalone shared libraries that plug real IKC `q8_0-planar` stage execution into the hybrid
multi-vendor pipeline through one pure C99/C11/C++20 ABI (`arcane/include/hybrid/arcane_backend_abi.h`).
The four implementations share a deterministic weight fixture, FP32 wire format, 16-bit KV
layout and snapshot contract. The [TurinD8 receipt](../../../results/hybrid-phase2a-b70-opencl-turind8.md)
covers OpenCL on one B70 paired with the CPU reference. CUDA and HIP have source review only.
Their explicit `fmaf` can round differently from the OpenCL kernel with contraction disabled.
Cross-vendor activation and KV byte parity remain unverified.

## Plugins

| Source | `backend_id` | `vendor` query | Runtime dependencies | Typical `.so` name |
| --- | --- | --- | --- | --- |
| `ref_ikc_cpu_plugin.c` | `ref_ikc_cpu` (default; rebranding macros below) | `ARCANE_VENDOR_MOCK` (4) by default | libc, libpthread (synchronous CPU execution) | `libref_ikc_cpu.so` |
| `ikc_opencl_plugin.c` | `ikc_opencl` | Classified from `CL_DEVICE_VENDOR`: Intel → `ARCANE_VENDOR_INTEL_L0` (1), NVIDIA → `ARCANE_VENDOR_NVIDIA_CUDA` (2), AMD → `ARCANE_VENDOR_AMD_HIP` (3), else `ARCANE_VENDOR_MOCK` | `libOpenCL.so.1` loaded at runtime with `dlopen` + `dlsym` (no `CL/cl.h` header, no `-lOpenCL` link dependency), libc, libdl, libpthread | `libikc_opencl.so` |
| `ikc_cuda_plugin.cu` | `ikc_cuda` (`ikc-cuda-1.0`) | `ARCANE_VENDOR_NVIDIA_CUDA` (2) | CUDA runtime, libc, libpthread | `libarcane_backend_cuda.so` |
| `ikc_hip_plugin.cpp` | `ikc_hip` (`ikc-hip-1.0`) | `ARCANE_VENDOR_AMD_HIP` (3) | HIP runtime, libc, libpthread | `libarcane_backend_hip.so` |

All four support `q8_0-planar` (`ikc:layout/q8_0-planar@1`), packed `Q4_K` and packed `Q6_K`
super-blocks (in matvec mode 0 and, for `Q4_K`/`Q6_K`, Transformer block mode 1), and advertise
`ARCANE_IKC_LAYOUT_BIT` bits for layout IDs `1`, `3` and `7` — i.e. mask bits `1 | 3 | 7`
(`(1u << 1) | (1u << 3) | (1u << 7) = 0x8A`, corresponding to `ARCANE_IKC_LAYOUT_Q8_0_PLANAR_V0`,
`ARCANE_IKC_LAYOUT_Q4_K_PACKED` and `ARCANE_IKC_LAYOUT_Q6_K_PACKED`), plus bit `0`
(`ARCANE_IKC_LAYOUT_ROW_MAJOR` on the CPU/CUDA/HIP tables) via
`query_capabilities("supported_layouts_mask", ...)`. Capabilities
include `ARCANE_CAP_PINNED_HOST | ARCANE_CAP_ASYNC_DMA | ARCANE_CAP_KV_SNAPSHOT |
ARCANE_CAP_STAGE_FORWARD`.
The CPU, CUDA and HIP tables also advertise `ARCANE_CAP_BF16 | ARCANE_CAP_FP16`.
OpenCL accepts those 16-bit storage types for KV without advertising native arithmetic.

`ref_ikc_cpu_plugin.c` can also be compiled with `-DREF_IKC_VENDOR_ENUM=ARCANE_VENDOR_NVIDIA_CUDA`
or `ARCANE_VENDOR_AMD_HIP` and custom `-DREF_IKC_BACKEND_NAME='"..."'` /
`-DREF_IKC_DEVICE_NAME='"..."'` to emulate heterogeneous backends on one host. Note that
`ARCANE_VENDOR_INTEL_L0` is only the numeric ABI vendor tag for Intel GPUs; the OpenCL plugin itself
uses OpenCL and does not call Level Zero or oneAPI.

## Build Commands

Run from the repository root. Every plugin source file defines `ARCANE_BACKEND_BUILD_PLUGIN` internally,
so it does not need to be passed on the command line. To keep the tree clean, pass an output path
under a scratch directory (for example `-o /tmp/hybrid-build/libref_ikc_cpu.so`) instead of `.`.

### Reference CPU plugin (gcc)

Pass `-ffp-contract=off` explicitly so GNU targets that enable FMA (`-march=haswell` or newer)
cannot fuse the sequential FP32 `acc += w * x[k]` accumulation; `-lm` links `sqrtf`/`powf`/
`sinf`/`cosf`/`expf` used by Transformer block mode.

```sh
gcc -std=c99 -O2 -Wall -Wextra -Werror -ffp-contract=off -fPIC -shared \
  -Iarcane/include/hybrid -Iarcane/plugins/hybrid -Ispec/ikc/reference \
  arcane/plugins/hybrid/ref_ikc_cpu_plugin.c -o libref_ikc_cpu.so -lpthread -lm
```

Mock heterogeneous pair (emulated NVIDIA + AMD brands on CPU):

```sh
gcc -std=c99 -O2 -Wall -Wextra -Werror -ffp-contract=off -fPIC -shared \
  -Iarcane/include/hybrid -Iarcane/plugins/hybrid -Ispec/ikc/reference \
  -DREF_IKC_VENDOR_ENUM=ARCANE_VENDOR_NVIDIA_CUDA \
  -DREF_IKC_BACKEND_NAME='"ref_ikc_cuda"' -DREF_IKC_DEVICE_NAME='"Mock-IKC-CUDA"' \
  arcane/plugins/hybrid/ref_ikc_cpu_plugin.c -o libref_ikc_cuda_mock.so -lpthread -lm

gcc -std=c99 -O2 -Wall -Wextra -Werror -ffp-contract=off -fPIC -shared \
  -Iarcane/include/hybrid -Iarcane/plugins/hybrid -Ispec/ikc/reference \
  -DREF_IKC_VENDOR_ENUM=ARCANE_VENDOR_AMD_HIP \
  -DREF_IKC_BACKEND_NAME='"ref_ikc_hip"' -DREF_IKC_DEVICE_NAME='"Mock-IKC-HIP"' \
  arcane/plugins/hybrid/ref_ikc_cpu_plugin.c -o libref_ikc_hip_mock.so -lpthread -lm
```

### OpenCL plugin (standalone build without the OpenCL SDK)

```sh
gcc -std=c99 -O2 -Wall -Wextra -Werror -ffp-contract=off -fPIC -shared \
  -Iarcane/include/hybrid -Iarcane/plugins/hybrid -Ispec/ikc/reference \
  arcane/plugins/hybrid/ikc_opencl_plugin.c -o libikc_opencl.so -ldl -lpthread -lm
```

`ikc_opencl_plugin.c` declares the minimal OpenCL 1.2 types, constants and function-pointer typedefs
itself, opens `libOpenCL.so.1` with `dlopen(..., RTLD_NOW | RTLD_LOCAL)` and resolves entry points
with `dlsym`. If the ICD loader or a usable GPU device is missing, it fails closed cleanly
with `ARC_DRIVER` and `last_error()` text. The plugin destructor closes the loader handle.
The embedded OpenCL C kernel decodes IEEE-754 binary16 scales with
integer bit math, so no `cl_khr_fp16` device extension is required.

### CUDA plugin (nvcc)

Proposed build from `ikc_cuda_plugin.cu` (`libarcane_backend_cuda.so` per RFC §3.1):

```sh
nvcc -O2 -std=c++17 -arch=sm_75 --ptxas-options=-v -Xcompiler -fPIC -shared \
  -Iarcane/include/hybrid -Ispec/ikc/reference \
  arcane/plugins/hybrid/ikc_cuda_plugin.cu -o libarcane_backend_cuda.so -lpthread
```

Blackwell targets (for example `sm_120`) may add `-gencode arch=compute_120,code=sm_120`. Because
scale decoding is a software `uint32_t` IEEE-754 binary16 → binary32 helper (normals, subnormals,
signed zero, `±Inf`, quieted NaN with payload), no `cuda_fp16.h` intrinsics or `sm_80+` features are
needed from Turing (`sm_75`) through Blackwell (`sm_120`).

### HIP plugin (hipcc)

Proposed build from `ikc_hip_plugin.cpp` (`libarcane_backend_hip.so` per RFC §3.1):

```sh
hipcc -O2 -std=c++17 -fPIC -shared -lpthread \
  -Iarcane/include/hybrid -Ispec/ikc/reference \
  arcane/plugins/hybrid/ikc_hip_plugin.cpp -o libarcane_backend_hip.so
```

Optional explicit targets (RDNA2/3/4 or CDNA, e.g. `gfx90a`, `gfx1100`, `gfx1200`): use
`--offload-arch=gfx1100` for a matching target. The scale decoder uses `uint32_t` bit operations.

### Optional `xetile16` Q4_K integration hook (CUDA / HIP only, off by default)

Both GPU sources accept `-DIKC_PLUGIN_ENABLE_XETILE16_Q4K` to compile and wire
`examples/ikc/cuda/xetile16_q4_k_gemv.cu` (`ikc_xetile16_q4_k_gemv_f32`, 16×256 tiles, `N % 16 == 0`,
`K % 256 == 0`). It is **not** advertised in `supported_layouts_mask` until a stage descriptor
selects that layout and the compiled artifact passes the offline IKC admission gates (`scan`
on the ptxas log `--profile nvidia-cuda` or HSACO `--profile amd-rocm`, `check-layout xetile16`,
`check-oracle xetile16_q4_k_gemv_fp32_v0`, plus target/module-hash evidence). The `xetile16` tiled
format is never advertised by that hook; the separately supported `Q4_K_PACKED` layout uses plain
row-major 144-byte `block_q4_K` super-blocks instead (see `Q4_K` below).

## `ARCANE_BACKEND_ABI_V1` Contract

- **Entry point and table validation.** A plugin exports
  `ARCANE_BACKEND_EXPORT const ArcBackendV1 *arcane_backend_get_v1(uint32_t requested_abi)`
  (symbol name macro `ARCANE_BACKEND_GET_TABLE_SYMBOL`, i.e. `"arcane_backend_get_v1"`). It returns
  the table only when `requested_abi == ARCANE_BACKEND_ABI_V1` (`1u`), otherwise `NULL`. Callers
  should also run `arcane_backend_validate_table(table, ARCANE_BACKEND_ABI_V1)`, which checks
  `abi_version`, `struct_size == sizeof(ArcBackendV1)`, non-empty `backend_id` and all mandatory
  function pointers. Plugins are loaded with `dlopen(path, RTLD_NOW | RTLD_LOCAL)` and the symbol
  resolved with `dlsym`.
- **Boundary hygiene.** Pure C ABI, default platform struct packing, fixed-width integers and opaque
  `uint64_t` handles (`ArcDevice`, `ArcStream`, `ArcEvent`, `ArcBuffer`, `ArcKvPool`, `ArcStage`).
  No STL, exceptions, SYCL, CUDA or HIP types cross the boundary. Every caller-populated struct sets
  `struct_size` to `sizeof` of its type; short/wrong sizes fail with `ARC_INVALID`. Strings and the
  vtable are plugin-owned until unload; copy `last_error()` before the next call on the same thread
  (it is thread-local). Handles are integer tokens looked up in a mutex-protected table by ID,
  object kind and owning device. A token is never cast to a pointer. Tokens are local to a
  backend and their numbers can coincide across plugins. Callers must supply valid memory for
  raw host pointers outside the tracked pins.
- **Lifecycle and ownership rules.** A stage borrows its matching KV pool (destroying a pool still
  borrowed by a stage fails). Device `close` fails while child handles exist. Wait for submitted
  work before reading outputs or releasing buffers; destroy dependents before their owners and
  close devices last; unload the `.so` only after every handle from it is gone. Never retry a failed
  release or unload when resources are uncertain. V1 submission semantics require copying and
  recording the supplied `done` event on submission. Creation failures transfer nothing, and the
  plugin copies or consumes any input data it retains (including descriptor and manifest bytes).
- **Capability and vendor queries.** `query_capabilities(device, key, value, &bytes)` supports:
  - `"vendor"` (`arcane_vendor_t` / `uint32_t`)
  - `"capability_flags"` (`uint64_t`)
  - `"supported_layouts_mask"` (`uint64_t` bitmask via `ARCANE_IKC_LAYOUT_BIT`)
  - `"kv_snapshot_v1"` (`ArcKvSnapshotV1`, see below)

  Pass `value == NULL` to query the required byte count. A non-NULL short buffer returns
  `ARC_INVALID`, writes the required size to `*value_bytes`, and performs no partial write. Unknown
  keys return `ARC_UNSUPPORTED`. `ArcDeviceInfo.capability_flags` also reports the device capability
  mask. On CUDA/HIP `stage_open`, `ArcStageOpen.ikc_profile` may be `NULL`/empty or the native
  profile (`"nvidia-cuda"` for CUDA, `"amd-rocm"` for HIP); a foreign profile string is rejected
  with `ARC_UNSUPPORTED`.
- **Dtypes and KV cache.** Wire activations are FP32 (`wire_dtype == ARC_DT_FP32`). KV pools are full
  16-bit raw storage (`kv_dtype == ARC_DT_BF16` or `ARC_DT_FP16`) only — never compressed KV. KV pool
  byte size is
  `(layer_end - layer_begin) * slots * kv_tokens * kv_heads * head_dim * 2 * 2`
  (K and V halves, two bytes per element), bounded and overflow-checked. `hidden` must be a positive
  multiple of `IKC_Q8_0_PLANAR_K_MULTIPLE` (`64`) and at most `32768`; `kv_heads`, `head_dim`,
  `max_rows`, `slots`, `kv_tokens` and `layer_begin < layer_end` must all be non-zero/valid. The
  `ArcStageDesc` passed to `stage_open` must match the borrowed pool's descriptor fields and seed.

### IKC `q8_0-planar` Wire & Weight Manifest Contract

- **Packed matrix layout (`ikc:layout/q8_0-planar@1`).** For an `N × K` matrix with `N > 0` and
  `K % 64 == 0`, packed size is `N * (K/32) * 34` bytes:
  - bytes `0 .. N*K` : codes plane `[N][K]` signed `int8` (row `n`, column `k` at `n*K + k`);
  - bytes `N*K .. N*K + N*K/16` : scale plane `[N][K/32]` little-endian IEEE-754 binary16, scale
    `(n, b)` at byte `N*K + 2*(n*(K/32) + b)`.

  Packing comes from standard row-major 34-byte Q8_0 blocks (`[2-byte LE FP16 scale][32 int8 codes]`)
  via `ikc_q8_0_planar_pack()` (`spec/ikc/reference/ikc_q8_0_planar.h`). It is a pure byte permutation
  with no header, padding or extra bytes. A partial row count `M < N` still addresses the scale plane
  at `N*K`, never `M*K`. Scales must be copied as bytes and decoded with exact software IEEE-754
  binary16 → binary32 conversion (subnormals, `±0`, `±Inf` and quieted NaNs preserved).
- **Deterministic built-in weights.** All four plugins build the same per-layer `hidden × hidden`
  packed weights from raw Q8_0 blocks and `ikc_q8_0_planar_pack()`: 8 fixed FP16 scale bit patterns
  (roughly `0.047..0.061`) and small integer codes in `[-4, 4]`, drawn by a deterministic SplitMix64
  stream seeded by global layer index (`layer_begin + i`), `hidden` and the manifest seed.
  The live test scales inputs by width as described below.
- **Optional `ArcStageDesc.weight_manifest`.** This is a seed-override structure, not an external
  weight file:
  ```c
  typedef struct RefIkcWeightManifest {
      uint32_t struct_size; /* sizeof(RefIkcWeightManifest) == 16 */
      uint32_t magic;       /* 'IKCM' = 0x4D434B49u (little-endian bytes 49 4B 43 4D) */
      uint32_t seed;        /* mixes with / XORs into the per-layer generator seed */
      uint32_t reserved;
  } RefIkcWeightManifest;
  ```
  - `weight_manifest == NULL` **and** `weight_manifest_bytes == 0`: valid, uses seed `0`.
  - Non-NULL `weight_manifest`: valid only when `weight_manifest_bytes == 16`, `struct_size == 16`,
    `magic == 0x4D434B49u`, and `reserved` encodes a supported layout/mode pair via
    `ikc_tf_decode_reserved` (`0`, `3` or `7` in the low 16 bits → layout `1`, `3` or `7` in matvec
    mode `0`; `(1u << 16) | 3` or `(1u << 16) | 7` selects Transformer mode `1` — see Q4_K, Q6_K and
    Transformer sections below). Invalid `reserved` values return `ARC_INVALID`. The pointer
    range must be safe (partial overlap with a tracked pinned host allocation is rejected, and a
    dangling pointer equal to a pin's exclusive end `pin + bytes` is rejected with `ARC_INVALID`).
    The plugins read it with `memcpy`, so unaligned pointers are legal. All four plugins use
    half-open ranges `[base, end)` for tracked pins, so adjacent pinned allocations never cause
    false boundary rejections.
  - Any size/magic/struct mismatch returns `ARC_INVALID` in `kv_pool_create` and `stage_open`. The
    same manifest seed must be used for the KV pool and the stage opened on it, and it is consumed at
    open time (the descriptor copy stored internally clears `weight_manifest`).
- **`stage_forward` math and KV observations.** For each layer in `[layer_begin, layer_end)` it
  computes the in-place FP32 matvec
  `y[n] = sum_k fp16_to_fp32(scale[n, k/32]) * (float)qs[n, k] * x[k]`
  (sequential `k`-ascending FP32 accumulation, CUDA/HIP kernels using `fmaf` with input/output
  ping-pong buffers so input and output do not alias), writes deterministic K/V observation words
  derived from activation bits XORed with layer/position/channel constants into this layer's K and V
  regions of the 16-bit KV pool, and leaves the final FP32 activations in the activation buffer.
  Validation enforces `wire_dtype == ARC_DT_FP32`, `1 <= rows <= max_rows`, `slot < slots`,
  `position + rows <= kv_tokens`, non-overflowing `rows * hidden` and an activation buffer of at
  least `rows * hidden * sizeof(float)` bytes. The CPU reference executes synchronously and records
  `done` before returning; GPU plugins enqueue real device work on the stream and record `done`
  (call `event_wait` / `synchronize` before reading results).
- **KV snapshots (`query_capabilities("kv_snapshot_v1")`).** Returns an `ArcKvSnapshotV1`
  `{ struct_size, abi_version = ARCANE_BACKEND_ABI_V1, bytes, save, restore }` for raw 16-bit pool
  bytes. `bytes(pool, &n)` reports the exact pool size; `save` and `restore` require exact byte-count
  equality and valid host ranges and copy the full K and V halves byte-for-byte.

### `Q4_K` (`ARCANE_IKC_LAYOUT_Q4_K_PACKED = 3`)

All four plugins accept GGML-style `Q4_K` super-blocks (`block_q4_K`) alongside `q8_0-planar`:

- **Manifest selection.** Layout is chosen by `RefIkcWeightManifest.reserved` in both
  `kv_pool_create` and `stage_open`:
  - `weight_manifest == NULL` with `weight_manifest_bytes == 0`: `q8_0-planar` (`1`), seed `0`
    (100% backward compatible with callers that never pass a manifest).
  - Valid 16-byte manifest (`struct_size == 16`, `magic == 0x4D434B49u`): `reserved == 0` selects
    `q8_0-planar` (`1`); `reserved == ARCANE_IKC_LAYOUT_Q4_K_PACKED` (`3`) selects `Q4_K` matvec;
    `reserved == ARCANE_IKC_LAYOUT_Q6_K_PACKED` (`7`) selects `Q6_K` matvec; `reserved ==
    (1u << 16) | layout` selects Transformer block mode (`layout` `3` or `7`); any other
    `reserved` value returns `ARC_INVALID`.
  - A stage's `layout` must equal its borrowed pool's `layout` (`pool->layout == layout`), and its
    manifest seed must match the pool seed, otherwise `stage_open` returns `ARC_INVALID`.
- **Shape.** `Q4_K` requires `hidden % 256 == 0` and `1 <= hidden <= 32768` (`hidden = 128` is
  rejected with `ARC_INVALID`). `q8_0-planar` keeps its existing `hidden % 64 == 0` rule.
- **Weight bytes (`144` per 256-element super-block).** Row `n` stores `hidden / 256` consecutive
  144-byte super-blocks. Row `n`'s byte offset within the layer is `n * (hidden / 256) * 144`,
  and total layer bytes = `hidden * (hidden / 256) * 144`:
  - bytes `[0..1]`: little-endian IEEE-754 FP16 `d` (super-scale);
  - bytes `[2..3]`: little-endian IEEE-754 FP16 `dmin` (super-min);
  - bytes `[4..15]`: `scales[12]`, packed 6-bit `scale`/`min` for 8 groups of 32 elements
    (`g < 4`: `scale = sc[g] & 63`, `min = sc[g+4] & 63`; `g >= 4`:
    `scale = (sc[g+4] & 15) | ((sc[g-4] >> 6) << 4)`,
    `min = (sc[g+4] >> 4) | ((sc[g] >> 6) << 4)`);
  - bytes `[16..143]`: `qs[128]`, packed 4-bit unsigned nibbles (`q = (qs[(g/2)*32 + l] >> (4*(g&1))) & 15`).
  - Weight `w[32*g + l] = (d * scale) * q - (dmin * min)` (decoded with exact software FP16→FP32,
    no `cl_khr_fp16` extension). All layouts execute sequential `k = 0..hidden-1` FP32 accumulation
    `acc += w * x[k]`; the `Q4_K` kernels disable FP contraction (`#pragma OPENCL FP_CONTRACT OFF`
    with `-cl-std=CL1.2` on OpenCL; non-FMA `__fmul_rn`/`__fadd_rn`/`__fsub_rn` intrinsics on CUDA/HIP)
    and reuse the same 16-bit KV observation writes and snapshots. This `Q4_K_PACKED` row-major
    format is distinct from the optional tiled `xetile16` hook described above.
    Deterministic built-in `Q4_K` matvec weights use `ikc_q4_k_common.h:ikc_q4_k_fill_layer`
    (Transformer mode uses the centered `ikc_transformer_common.h:ikc_tf_q4_k_fill_row` fixture).

### `Q6_K` (`ARCANE_IKC_LAYOUT_Q6_K_PACKED = 7`)

All four plugins also accept GGML-style `Q6_K` super-blocks (`block_q6_K`, `210` bytes per
`256`-element super-block, matching `IKC_XETILE16_Q6_K` and GGML `dequantize_row_q6_K`), laid
out and decoded by `ikc_q6_k_common.h`:

- **Manifest selection.** For matvec mode `0`, set manifest `reserved ==
  ARCANE_IKC_LAYOUT_Q6_K_PACKED` (`7`) in both `kv_pool_create` and `stage_open` (pool and
  stage layout/mode/seed must match). `hidden` must satisfy `hidden % 256 == 0` and
  `1 <= hidden <= 32768` (`hidden = 128` is rejected with `ARC_INVALID`).
- **Weight bytes (`210` per 256-element super-block).** Row `n` stores `hidden / 256`
  consecutive 210-byte super-blocks; row `n`'s byte offset is `n * (hidden / 256) * 210` and
  total layer bytes = `hidden * (hidden / 256) * 210`:
  - bytes `[0..127]`: `ql[128]` (low 4 bits of the 6-bit codes);
  - bytes `[128..191]`: `qh[64]` (high 2 bits of the 6-bit codes);
  - bytes `[192..207]`: `scales[16]` (signed `int8_t` 8-bit scales, 16 scales per super-block);
  - bytes `[208..209]`: little-endian IEEE-754 FP16 `d` (super-scale, decoded with exact
    software FP16→FP32).
  - Element `w = (d * (float)scale) * (float)(q6 - 32)` where `q6` in `[0, 63]` combines the
    `ql` low nibble and a 2-bit field of `qh` using GGML's four-quadrant mapping
    (`ikc_q6_k_dequant_elem` gives the exact `ql`/`qh`/scale index mapping for column
    `col_in_block` in `[0, 255]`). Like `Q4_K`, matvec accumulation is sequential FP32
    `acc += w * x[k]` with FP contraction disabled and uses the same 16-bit KV observation
    writes and snapshots. Deterministic built-in `Q6_K` weights come from
    `ikc_q6_k_common.h:ikc_q6_k_fill_row` (`d` normal positive FP16 in `~6.1e-5..7.6e-5`,
    non-zero signed scales in `[-64, 64]` with mixed signs, pseudo-random `ql`/`qh`).

### Transformer block mode (`IKC_STAGE_MODE_TRANSFORMER = 1`)

In addition to `IKC_STAGE_MODE_MATVEC` (`0`, multi-layer FP32 matvec), all four plugins
implement an autoregressive Transformer block stack over the stage's layers
`[layer_begin, layer_end)` in `ikc_transformer_common.h`:

- **Manifest mode selection.** `reserved = (1u << 16) | layout` (equivalently
  `IKC_MANIFEST_PACK_RESERVED(layout, IKC_STAGE_MODE_TRANSFORMER)`), with `layout` =
  `ARCANE_IKC_LAYOUT_Q4_K_PACKED` (`3`, so `reserved = 0x10003`) or
  `ARCANE_IKC_LAYOUT_Q6_K_PACKED` (`7`, so `reserved = 0x10007`). The low 16 bits hold the
  layout field (`0 -> q8_0-planar` layout `1`, `3 -> 3`, `7 -> 7`) and bits `31:16` hold the
  stage mode (`0` = `IKC_STAGE_MODE_MATVEC`, `1` = `IKC_STAGE_MODE_TRANSFORMER`). Mode `1` is
  valid only for `Q4_K` (`3`) and `Q6_K` (`7`); `q8_0-planar` mode `1` or unknown fields return
  `ARC_INVALID`. The same manifest `seed` and `reserved` must be passed to `kv_pool_create`
  and `stage_open`.
- **Geometry and dtypes (`ikc_tf_shape_valid`).** `hidden % 256 == 0` and `1 <= hidden <= 32768`;
  `head_dim` even with `2 <= head_dim <= IKC_TF_MAX_HEAD_DIM` (`512`) and `hidden % head_dim == 0`;
  `n_heads = hidden / head_dim`, `kv_heads > 0` and `n_heads % kv_heads == 0` (GQA group size
  `n_heads / kv_heads`); `kv_dtype` must be `ARC_DT_BF16` (`1`) or `ARC_DT_FP16` (`2`), while
  `wire_dtype` stays `ARC_DT_FP32`. Per `stage_forward`, `rows` in `[1, max_rows]`, `slot < slots`
  and `position + rows <= kv_tokens` as in mode `0`.
- **Block math (per local layer, in place on FP32 `x`).** Seven quantized weight matrices per
  layer — `WQ`, `WO`, `WGATE`, `WUP` (`hidden × hidden`), `WK`, `WV` (`kv_dim × hidden` where
  `kv_dim = kv_heads * head_dim`) and `WDOWN` (`hidden × ffn_dim`, `ikc_tf_ffn_dim(hidden) ==
  hidden`) — plus two norm vectors in `[0.85, 1.15)`:
  1. Pre-attention RMSNorm with `IKC_TF_RMS_EPS` (`1e-5f`).
  2. `Q`/`K`/`V` projections, then RoPE on adjacent pairs with `IKC_TF_ROPE_THETA` (`10000.0f`,
     `freq = theta^(-2j/head_dim)`, angle `(position + r) * freq`) applied to all `n_heads`
     `Q` heads and `kv_heads` `K` heads.
  3. Store real `K`/`V` into the KV pool as round-to-nearest-even BF16 or FP16 according to
     `kv_dtype` (mode `1` replaces mode `0`'s XOR observation words with real cached `K`/`V`;
     snapshots still save/restore the raw 16-bit pool bytes).
  4. Causal GQA over cached `K`/`V` positions `t = 0 .. position + r` with `1 / sqrt(head_dim)`
     scaling and online softmax (`kvh = h / (n_heads / kv_heads)`).
  5. `WO` projection + residual add, pre-FFN RMSNorm, SwiGLU (`(g / (1 + exp(-g))) * up` on
     `WGATE`/`WUP` outputs, `ffn_dim = hidden`), `WDOWN` projection + residual add.
- **CUDA/HIP `grid.y <= 65535` chunking.** CUDA and HIP row-parallel kernels index output rows
  by `row_offset + blockIdx.y`. Every launch (matvec and Transformer projections) is dispatched
  in a loop `for (row_off = 0; row_off < rows; row_off += 65535u)` with chunk size
  `min(65535u, rows - row_off)` and `dim3 grid(gx, chunk)`, so `grid.y` never exceeds the
  hardware limit of `65535` regardless of `rows` or matrix output width.

## Runtime dependencies

- **No oneAPI / SYCL / Level Zero dependency in any plugin.** None of the four sources includes
  oneAPI, SYCL or Level Zero headers, nor links `libsycl`, Level Zero loader or any Intel oneAPI
  runtime library:
  - `ref_ikc_cpu_plugin.c` uses only libc and POSIX threads.
  - `ikc_opencl_plugin.c` uses only libc, `libdl`/`libpthread` and runtime-loaded OpenCL 1.2 entry
    points from `libOpenCL.so.1`. It builds with plain `gcc` on a machine with **no** oneAPI, Level
    Zero or OpenCL SDK headers installed, and only needs the ICD loader plus the vendor's OpenCL
    runtime driver at run time.
  - `ikc_cuda_plugin.cu` depends only on CUDA, libc and libpthread.
  - `ikc_hip_plugin.cpp` depends only on HIP, libc and libpthread.
- **Host stays clean.** The host binary (`bin/arcane` or a test harness) never links a plugin's vendor
  runtime and never includes vendor SDK headers for them. Plugins are optional, isolated `.so` files
  loaded on demand with `dlopen(..., RTLD_NOW | RTLD_LOCAL)` and queried solely through
  `arcane_backend_get_v1`; a machine without CUDA or ROCm installed can still run the host and every
  other plugin without unresolved symbols. `RTLD_LOCAL` prevents vendor symbols from leaking into
  the global namespace of other coexisting plugins.

## Running `tests/hybrid/test_hybrid_b70_opencl_live.cpp`

Live heterogeneous test on the physical Intel Arc Pro B70 via OpenCL paired with the CPU reference
plugin. It requires `gcc`, `g++` (with C++20, AddressSanitizer and UndefinedBehaviorSanitizer) and
`libOpenCL.so.1` plus an OpenCL ICD driver exposing the B70 — no `icpx`, `ocloc` or oneAPI SDK is
needed to build or run it.

Build from the repository root. The live run used sanitizer instrumentation on **both shared
objects and the test**. Use the following commands for comparable diagnostic timings.

```sh
mkdir -p /tmp/hybrid_2a_build /tmp/hybrid_2a_out

gcc -std=c99 -O0 -Wall -Wextra -Werror -ffp-contract=off -fPIC -shared \
  -fsanitize=address,undefined -fno-omit-frame-pointer \
  -Iarcane/include/hybrid -Iarcane/plugins/hybrid -Ispec/ikc/reference \
  arcane/plugins/hybrid/ikc_opencl_plugin.c \
  -o /tmp/hybrid_2a_build/libikc_opencl.so -ldl -lpthread -lm

gcc -std=c99 -O0 -Wall -Wextra -Werror -ffp-contract=off -fPIC -shared \
  -fsanitize=address,undefined -fno-omit-frame-pointer \
  -Iarcane/include/hybrid -Iarcane/plugins/hybrid -Ispec/ikc/reference \
  arcane/plugins/hybrid/ref_ikc_cpu_plugin.c \
  -o /tmp/hybrid_2a_build/libref_ikc_cpu.so -lpthread -lm

g++ -std=c++20 -O0 -Wall -Wextra -Werror -ffp-contract=off \
  -fsanitize=address,undefined -fno-omit-frame-pointer \
  -Iarcane/include/hybrid -Iarcane/plugins/hybrid -Ispec/ikc/reference \
  tests/hybrid/test_hybrid_b70_opencl_live.cpp \
  -o /tmp/hybrid_2a_build/test_hybrid_b70_opencl_live -ldl -lpthread -lm
```

Pass the OpenCL plugin first, the CPU reference second and an optional JSON path last.
The test sets `ARCANE_IKC_OPENCL_DEVICE_NAME=B70` before probing. This selects the first
matching GPU by name. The PCI address comes from the run record.

```sh
ASAN_OPTIONS=detect_leaks=0 UBSAN_OPTIONS=halt_on_error=1 \
  /tmp/hybrid_2a_build/test_hybrid_b70_opencl_live \
  /tmp/hybrid_2a_build/libikc_opencl.so \
  /tmp/hybrid_2a_build/libref_ikc_cpu.so \
  /tmp/hybrid_2a_out/live_results.json
```

## Q4_K and Transformer Phase 2C live tests (B70 OpenCL + CPU)

`test_hybrid_q4k_b70_opencl_live.cpp` includes `ikc_q4_k_common.h` from
`arcane/plugins/hybrid`, so `-Iarcane/plugins/hybrid` is required alongside
`-Iarcane/include/hybrid`. Use `-ffp-contract=off` and link `-lm` for both the shared plugins
and the live tests (matching the Phase 2B receipt flags; `ASan`/`UBSan` flags may be added as
in the 2A block above). Build from the repository root without `icpx`/`ocloc`:

```sh
mkdir -p /tmp/hybrid_2c_build

gcc -std=c99 -O2 -Wall -Wextra -Werror -ffp-contract=off -fPIC -shared \
  -Iarcane/include/hybrid -Iarcane/plugins/hybrid -Ispec/ikc/reference \
  arcane/plugins/hybrid/ikc_opencl_plugin.c \
  -o /tmp/hybrid_2c_build/libikc_opencl.so -ldl -lpthread -lm

gcc -std=c99 -O2 -Wall -Wextra -Werror -ffp-contract=off -fPIC -shared \
  -Iarcane/include/hybrid -Iarcane/plugins/hybrid -Ispec/ikc/reference \
  arcane/plugins/hybrid/ref_ikc_cpu_plugin.c \
  -o /tmp/hybrid_2c_build/libref_ikc_cpu.so -lpthread -lm

g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off \
  -Iarcane/include/hybrid -Iarcane/plugins/hybrid -Ispec/ikc/reference \
  tests/hybrid/test_hybrid_q4k_b70_opencl_live.cpp \
  -o /tmp/hybrid_2c_build/test_hybrid_q4k_b70_opencl_live -ldl -lm -lpthread
```

Run with `<libikc_opencl.so> <libref_ikc_cpu.so> [json]` (OpenCL plugin first, CPU reference
second, optional JSON receipt path third; requires the physical B70). The Q4_K test also
checks a hand-coded 144-byte `block_q4_K` against an independent inline GGML decode
(`golden_q4k_pass`) and an unmatched `pin + bytes` endpoint rejection on the CPU plugin
(`unmatched_pin_endpoint_pass`); both flags are included in the JSON `pass` gate while keeping
all Phase 2B JSON keys intact.

For the Phase 2C Transformer block live test (Transformer mode `reserved = (1u << 16) | layout`
over `Q4_K`/`Q6_K`), use the same include paths, `-ffp-contract=off` and `-lm` (link order
`-ldl -lm -lpthread` or `-ldl -lpthread -lm` is equivalent):

```sh
g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off \
  -Iarcane/include/hybrid -Iarcane/plugins/hybrid -Ispec/ikc/reference \
  tests/hybrid/test_hybrid_transformer_b70_opencl_live.cpp \
  -o /tmp/hybrid_2c_build/test_hybrid_transformer_b70_opencl_live -ldl -lm -lpthread
```

## What passed on TurinD8

The physical `Intel(R) Arc(TM) Pro B70 Graphics` at `0000:03:00.0` reported
32,530,182,144 bytes (30.30 GiB) of OpenCL global memory. The planner assigned layers
`[0,5)` to the B70 and `[5,8)` to the CPU, with a double-buffered pinned ring between them.
The test passes a deliberately unaligned manifest and rejects bad strides and wire types.

| H | M | Input scale | FP64 relative L2 | FP64 maximum absolute error | Monolithic CPU FP32 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 128 | 4 | 1 | 5.1832732665951753e-07 | 4.3636260130597293e-05 | Byte-exact, 0 ULP |
| 512 | 8 | 1/256 | 1.1257646155710073e-06 | 0.00010432588099362761 | Byte-exact, 0 ULP |

Every forward in the two warmups and ten timed iterations must meet both FP64 bounds
(`relative_L2 <= 1e-4`, `max_abs_err <= 1e-3`) and match the monolithic CPU output byte for byte.
Both cases passed byte-exact KV snapshot restoration, rejection of a truncated snapshot,
cancellation after stage 0, recovery and teardown. Both plugins unloaded.
The [JSON receipt](../../../results/hybrid-phase2a-b70-opencl-turind8.json) includes all four
wall-clock intervals with medians and means. These are warm fixture diagnostics.

The corrected ASan/UBSan run exited 0 with leak detection disabled and no reported errors.
The separate pre-fix run with `detect_leaks=1` failed the forward check and reported 102 bytes
in three allocations. The first callers of `malloc` are unresolved. The stacks include loader
and test callers farther down. Attribution to the OpenCL ICD remains tentative.
The kernel journal fault count did not increase. Direct `dmesg` access was restricted.

## CUDA and HIP status

`ikc_cuda_plugin.cu` and `ikc_hip_plugin.cpp` are source-complete. Native compilation and
hardware checks are pending with `nvcc` and the proprietary NVIDIA driver for CUDA, and
`hipcc` and a compatible AMD ROCm driver stack for HIP. No CUDA or HIP hardware result is
claimed. The live test above requires the B70 and CPU backend IDs.
