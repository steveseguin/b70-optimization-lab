<!-- SPDX-License-Identifier: MIT-0 -->
# IKC Phase 3 — Tier B Q8 planar operations and the Vulkan backend profile

**Status:** internal freeze anchor `ikc-v0.9-internal` (base `6f505a6a54`, originally drafted 2026-12-29 against `6040586077`). **Phase 3 execution is handed off to `steve-b70s` (`1× B70 / 117.65 GiB RAM`)** per the 2026-12-29 fleet split (not abandoned). Internal: no external IKC claim or publication follows from it (`AGENTS.md`, Authorization Boundary #4).
**Parent:** [`ikc-consensus-plan.md`](ikc-consensus-plan.md), Phase 3.

| Piece | State at `ikc-v0.9-internal` |
| --- | --- |
| `ikc:layout/q8_0-planar@1` host packer | Written in Wave-73D1, SPDX aligned to `MIT-0 OR Apache-2.0` in Wave-73E, and registered as `q8_0_planar_v0`, `experimental`, in [`layouts_v0.json`](../arcane/include/kernels/registry/layouts_v0.json): [`q8_0_planar_v0.hpp`](../arcane/include/kernels/registry/q8_0_planar_v0.hpp), [hashes](../arcane/include/kernels/registry/q8_0_planar_v0_sha256.json), [CPU test](../arcane/tests/test_q8_0_planar_v0_cpu.cpp) (`402/0` ASan+UBSan+LSan) |
| Tier A Q8 planar GEMM | Exists and runs in four model families |
| `q8_planar_gemm`, `rms_norm_q8_planar_qkv` in Tier B | Do not exist yet (owned by `steve-b70s`) |
| Typed Level Zero handles in `arcane_tb_module_create` | Landed in Wave-IKC1B (`ze_context_handle_t`/`ze_device_handle_t` in [`arcane_tier_b_v0.h`](../arcane/include/tier_b/arcane_tier_b_v0.h)) |
| Offline `amd-rocm` / `nvidia-cuda` profiles | Landed in Wave-IKC1B (`offline-static-only`, `34/34` fixture tests) |
| `profiles/vulkan/` | Does not exist yet (owned by `steve-b70s`) |

No number below is a measurement of new code. Anything still to be measured is written `null` or "to be measured".

## 1. Layout: `ikc:layout/q8_0-planar@1`

For a stored matrix of `weight_rows` rows and `K` columns:

| Plane | Offset | Bytes |
| --- | --- | --- |
| int8 codes `[weight_rows][K]` | `0` | `weight_rows * K` |
| FP16 scales `[weight_rows][K/32]` | `weight_rows * K` | `weight_rows * (K/32) * 2` |

- The total is `weight_rows * (K/32) * 34` bytes, the same as GGUF `Q8_0`. Nothing is padded.
- The mapping needs only `K % 32 == 0`. The contract requires `K % 64 == 0`, the rule the device repacker already applies
  (`xe2_gemv.hpp:144`). It keeps each code row and the scale plane on a 64-byte boundary, for any row count.
- `mmap_policy` is `pack_on_upload`. A read-only GGUF mapping uses `pack_q8_0_to_planar` into a separate buffer. The
  in-place functions are for host buffers the caller owns; their scratch is the scale plane, 1/17 of the data.
- The layout oracle is `EXACT`, kind `byte_bijection`. That says nothing about the arithmetic of the kernels below.

## 2. Op 1a: `q8_planar_gemm`

`Y[M][N] = X[M][K] * W[N][K]^T`, optionally plus a bias `[N]` and the old `Y`. It wraps
[`xe2_q8p_dpas_m8.hpp`](../arcane/include/kernels/dpas/xe2_q8p_dpas_m8.hpp) without changing the kernel.

### 2.1 Two contracts, both kept

The header has two `launch_q8p_dpas_m8` overloads. They differ in where the scales are and in the reduction order, so
merging them would break one of them.

| | Shortlist (`weight_rows`, `:361-370`) | Generalized (`geometry_rows`, `:374-386`) |
| --- | --- | --- |
| Tier A callers | Qwen4, Qwen3.5, DeepSeek V4.1 | Gemma 4 |
| Rows written | `N <= weight_rows` | `N`, the whole matrix |
| Scale plane | `W + weight_rows * K` | `W + N * K` |
| Reduction order from | `select_wg_k(weight_rows, K)` | `select_config(geometry_rows, K)`, `geometry_rows >= N` |
| `K` | multiple of 256, `256 <= K <= 2^22` | multiple of 64, `64 <= K <= 2^22` |
| `N` | `16 <= N <= 2^24`, and a multiple of 4 when `M > 1` | `16 <= N <= 2^24`, any tail |
| Kernel variants | 14 (`RC` 4, 8 × 7 `WG_K`) | 20 (`RC` 4, 8 × 10 configurations) |

The ceilings are those of `is_q8p_dpas_eligible` and `can_launch_q8p_dpas_m8` (`:40-58`). The 2D block messages encode a
24-bit surface extent. `N` is the height of the weight surface, and `K` is also a pitch of `4 * K` bytes for the FP32 `X`.

Two traps the wrapper must close:

- **Scale offset.** With `N < weight_rows`, `W + N * K` points into the codes and gives plausible but wrong output.
- **Reduction order.** The `WG_K` partial sums are added in a fixed order. A shortlist call must use the geometry of the
  full matrix, or its logits differ in the last bits from the full head.

In C++ the overloads are told apart only by an `int` or a `sycl::event*` in the same position. The C interface names the
contract instead:

```c
typedef struct arcane_tb_q8_planar_gemm_desc {
    size_t   struct_size;    /* >= the prefix this version knows */
    uint32_t contract;       /* ARCANE_TB_Q8P_SHORTLIST or ARCANE_TB_Q8P_GENERALIZED; 0 is refused */
    uint32_t n, k, m;        /* 16 <= n <= 2^24; k <= 2^22, multiple by contract; 1 <= m <= 8 */
    uint32_t weight_rows;    /* SHORTLIST: stored rows, >= n.   GENERALIZED: must equal n */
    uint32_t geometry_rows;  /* SHORTLIST: must equal weight_rows.   GENERALIZED: >= n */
    uint32_t flags;          /* ARCANE_TB_Q8P_BIAS, ARCANE_TB_Q8P_ADD_TO_Y; unknown bits are refused */
} arcane_tb_q8_planar_gemm_desc_t;
```

### 2.2 Facade rules

- **One append is one launch**, as for the v0 operations. Tier A cuts `M > 8` into slices of 8; the Tier B caller does that.
- **Buffers.** `W`, `X`, `Y` and the bias are 64-byte aligned (Tier A accepts 16 bytes for `Y` and the bias).
  `W` must hold `weight_rows * (K/32) * 34` bytes. `Y` must not overlap `W`, `X` or the bias. The Tier A launcher checks
  neither. The facade's `validate()` checks both for every operand once the operation gives it the byte counts.
- **Optional bias.** `validate()` refuses every null operand today. It has to accept a null bias exactly when
  `ARCANE_TB_Q8P_BIAS` is not set, and refuse a non-null one then.
- **Unsupported shape.** Tier A returns `false` and its caller falls back. Tier B returns `ARCANE_TB_ERR_SHAPE` at plan
  creation, before any launch. The engine then uses its own kernel and reports the bucket as `native_fallback`.
- **Range before narrowing.** The descriptor is `uint32_t` and Tier A takes `int`. The facade checks `n <= 2^24`,
  `k <= 2^22` and `weight_rows, geometry_rows <= INT32_MAX` on the unsigned values, and computes byte counts in 64 bits.
- **Workspace is 0.** The reduction uses SLM only.
- **Kernel mask.** `arcane_tb_module_kernels` returns 32 bits, and there are 34 variants. Use one bit per operation. The
  `.zebin` declares which variants it holds, and a plan that needs a missing one gets `ARCANE_TB_ERR_KERNEL_MISSING`.
- **First set of variants.** Only those that the captured real-weight shapes select. Add others with their own evidence.
- **Module.** The kernels are ESIMD, so they need the `sycl-post-link` step and a separate `.zebin` from the SIMT kernels.
  ESIMD metadata omits `required_work_group_size`; the facade sets and checks it.

### 2.3 Oracle: `BOUNDED`, never lossless

The canonical ID is **`q8_planar_gemm_fp16_dpas_v0`**. The FP32 `X` is clamped to ±65504 and rounded to FP16 before the DPAS
(`load_x_tile_hf`, `xe2_q8p_dpas_m8.hpp:69-74`). That is not the arithmetic of the unchanged model.

```json
{
  "oracle_id": "q8_planar_gemm_fp16_dpas_v0",
  "status": "experimental",
  "mode": "BOUNDED",
  "oracle_kind": "arithmetic",
  "reference_arithmetic_bound": false,
  "lossless": false,
  "called_lossless": false,
  "reference_spec": "FP64: y[m][n] = sum over blocks b of d[n][b] * sum over i of q[n][32b+i] * x[m][32b+i], plus bias and old y",
  "intermediate_rounding": "x: FP32 clamped to +-65504, then FP16; block dot products: FP32; scale and accumulate: FP32 fma; WG_K partial sums: FP32",
  "nan_policy": "finite_domain_only",
  "rel_l2": null,
  "max_abs": null,
  "error_bound_status": "declared_limit_unmeasured",
  "task_gate_id": "q8_planar_gemm_real_weight_tasks_v0",
  "reference_impl_bindings": [
    {
      "engine": "arcane",
      "symbol": "launch_q8p_dpas_m8",
      "file": "arcane/include/kernels/dpas/xe2_q8p_dpas_m8.hpp"
    }
  ]
}
```

- The binding names the kernel that computes the operation. `q8_0_planar_v0.hpp` only moves bytes and has its own `EXACT`
  oracle, so it must not be bound here.
- `rel_l2` and `max_abs` come from a run on captured Qwen4 and dense-model weights plus a pinned PRNG domain with outliers.
  While they are `null` the entry stays `experimental` and does not pass `N`.
- **`q8_planar_gemm_real_weight_tasks_v0` is a proposed ID.** It is not registered and has not passed. The gate has to run
  the model with the operation on and off, on the same 16-bit KV cache, and compare greedy tokens and task scores.
  Prompts and thresholds are fixed before the first run.
- Shortlist against full head, and `M = 1` against each row of `M = 2..8`, are separate bit-equality checks. The error
  bound does not cover them.

**Lossless mode.** The kernel cannot see the engine's quality mode, and the launcher does not refuse Lossless. The callers
do: Qwen4 (`use_q8p_m8`), Qwen3.5 (`q8p_dpas_active`) and Gemma 4 (`project`) test the mode, and DeepSeek V4.1 keeps the
raw `Q8_0` layout in Lossless. A Tier B adapter must do the same: in Lossless it does not create the plan. A test has to
count zero launches of this operation in a Lossless run.

## 3. Op 1b: `rms_norm_q8_planar_qkv`

RMSNorm of the residual, then the Q, K and V projections, in one launch.

### 3.1 Provenance

This is a **new kernel**. Two existing pieces look similar and are not it:

- [`xe2_q8p_qkv_grouped_m8.hpp`](../arcane/include/kernels/dpas/xe2_q8p_qkv_grouped_m8.hpp) is included only by Qwen4 and
  runs only for `M = 5..8`. It takes activations that are already normalized. **It has no RMSNorm prologue.** What can
  be reused is its grouping: one ND-range over the Q, K and V rows, allowed only when all three select the same `WG_K`.
- **`post_add_rmsnorm` is not an alias.** `PostAddRmsnormKernel`
  ([`muse_glimmer_fused.hpp:133`](../arcane/src/models/muse_glimmer_fused.hpp#L133)) does two RMS norms with 256-lane
  reductions, updates `x` in place and has no projection. The Tier B `fused_residual_rms_norm` does one 32-lane norm and
  forbids overlap. An in-place version would need its own operation and oracle, for example `inplace_residual_rms_norm_v0`.

### 3.2 Kernel design

Work-groups of one ND-range cannot wait for each other. So no group can compute the norm for the others, and each group
computes the `M` scalars itself:

1. Thread `t` of `WG_K` reads its column pairs of `X` and sums the squares per row in FP32.
2. The `WG_K` partial sums meet in SLM: one barrier, then a fixed reduction tree.
3. `inv[m] = 1 / sqrt(sum[m] / K + eps)`.
4. Thread `t` reads the same columns again, forms `(x * inv[m]) * gamma[k]` in FP32, clamps, rounds to FP16 and continues
   with the DPAS loop of Op 1a.

The cost is a second pass over `X` and one more barrier in every group. The gain is fewer launches and no write and re-read
of a normalized buffer. Which is larger is **to be measured**, against the fastest unfused path Arcane has for that `M`:

| `M` | Unfused baseline | Launches: unfused | Launches: fused |
| --- | --- | --- | --- |
| `1..4` | norm + 3 separate GEMMs (Qwen4 gates `launch_q8p_dpas_m8` to `M = 5..8` and uses its normalized GEMM fallback below 5, `qwen4_graph.hpp:6845-6847,6889-6891,8234-8245`; use the model's actual `M = 1..4` unfused kernel) | 4 | 1 |
| `5..8` | norm + grouped QKV (`launch_q8p_qkv_grouped_m8`) | 2 | 1 |

- The grouped kernel runs only when `can_launch_q8p_qkv_grouped_m8` (`xe2_q8p_qkv_grouped_m8.hpp:161-177`) accepts: `M = 5..8`,
  all three matrices pass the shortlist rules, and all three select the same `WG_K`. Real shapes for `M = 5..8` are chosen
  from those it accepts. If it declines a captured shape, that shape falls back to norm + 3 GEMMs (4 launches) and is
  reported as its own bucket, never mixed with the 2-launch one.
- The `M = 5..8` verdict is never taken against the 4-launch path where the 2-launch path is available.
- Each `M` range gets its own verdict. If the fused kernel does not beat its baseline in a range, the lever closes for that
  range with that result.

Rejected for v0: applying `inv[m]` after the projection. It saves the first pass, but un-normalized `x * gamma` would
then go through FP16, where large residuals saturate and small ones lose bits.

**Registers.** At `RC = 8` the live values are about 72 GRFs: four FP16 input tiles 16, two weight tiles 16, VNNI tile 8,
accumulator and sub-accumulator 16, scales 3, one FP32 input tile 8, gamma 4, `inv` 1. This is a byte count, not a compiler
result. The build has to show `0` spill, `0` private memory and no per-thread buffer at 128 GRFs (section 6).

### 3.3 Its own oracle

`rms_norm_q8_planar_qkv_fp16_dpas_v0` is a second `BOUNDED` entry. It does not inherit the bound of Op 1a.

| Field | Value |
| --- | --- |
| `lossless`, `called_lossless`, `reference_arithmetic_bound` | `false` |
| `compose` | `rms_norm`, then `q8_planar_gemm` three times |
| `intermediate_rounding` | `fp16`: the normalized activation is FP32, clamped to ±65504, rounded once to FP16 and never stored. Sums of squares, `inv` and `x * inv * gamma` are FP32 |
| Reference | FP64 norm and projections, no intermediate rounding |
| `rel_l2`, `max_abs` | `null` until measured, one pair each for Q, K and V |
| `task_gate_id` | `rms_norm_q8_planar_qkv_real_weight_tasks_v0` (proposed, not registered, not passed) |

The sum of squares is added in a different order than in `launch_rmsnorm` (256 lanes) and `rms_norm_row` (32 lanes).
**Fused and unfused results are therefore not expected to be bit-equal**, and nothing may claim it. The difference is
measured and reported. Within the operation, a row must have the same bits for every `M`.

Aliasing: none of the three outputs may overlap `x`, `gamma`, a weight or another output. The operation is off in Lossless.

## 4. Tier B interface work

### 4.1 Typed Level Zero handles

`arcane_tb_module_create` takes `void* ze_context, void* ze_device`
([`arcane_tier_b_v0.h:156-161`](../arcane/include/tier_b/arcane_tier_b_v0.h#L156-L161)). Swapping the two compiles today.

```c
ARCANE_TB_API arcane_tb_status_t arcane_tb_module_create(const arcane_tb_l0_ops_t* ops_or_null,
                                                         ze_context_handle_t context, ze_device_handle_t device,
                                                         const uint8_t* zebin, size_t zebin_bytes,
                                                         arcane_tb_module_t** out_module);
```

- **Binary:** unchanged. The handles are pointers, and the function is `extern "C"`.
- **Source:** breaking for C++ callers that pass `void*` or another pointer type. The change covers the header, the two
  casts in `arcane_tier_b_v0.cpp:716-725`, and the callers. Two tests stop compiling until they are changed:
  `test_ikc_phase0a_cpp_negatives.cpp` passes `int*`, `test_tier_b_facade_cpu.cpp` passes its own mock structs.
- **Tests:** C99, C11 `-fshort-enums` and C++ builds, and one compile-fail case with context and device swapped.
- Must land before Tier B leaves `experimental`. It is not enough for that: a non-Arcane engine also has to generate
  real tokens through Tier B.

### 4.2 `ocloc` N / N+1 check

One SPIR-V module per kernel kind, compiled by both releases, compared with
[`check_tier_b_abi.py`](../arcane/tests/tier_b_spike/check_tier_b_abi.py). The pair used in Wave-65 is `26.22.38646.7` and
`26.44.40734.8`.

- Required: exit code 0 for every variant, so equal payload arguments (implicit ones included) and no spill in either file.
- A difference in explicit arguments blocks the release. A difference only in implicit arguments or byte offsets is still
  a failure, because `arcane_tb_zebin_check` compares exact offsets.
- Repeat on every `icpx` or `ocloc` update. A pass for one pair says nothing about the next.
- Keep `ocloc` stdout and stderr. Spill warnings have been seen on stdout only.

### 4.3 Fault injection

The new operations keep the behavior of the v0 facade
([`arcane_tier_b_v0.cpp`](../arcane/src/tier_b/arcane_tier_b_v0.cpp): `status_of` `:96-108`, `validate` `:643-664`, `append`
`:666-686`). There are three groups of cases, and each has a different expectation. "Mock" is the ops table in the CPU test.
"Live" is the driver on a B70.

#### A. Refused before submit

Each case returns the listed status, sets no kernel argument, records **no** launch and leaves every buffer unchanged.

`validate()` stops at the first failure, in this order: null pointers and event lists, 64-byte alignment, overlap, list and
event affinity, then owner and size of each buffer. A case must be valid in everything that is checked earlier, or it tests
the wrong rule. **An overlap case therefore uses 64-byte aligned addresses.** An overlap by one byte is misaligned and
returns `ERR_ALIGNMENT`; it never reaches the overlap check.

| Fault | Expected | Where |
| --- | --- | --- |
| Any buffer off by 1, 4 or 32 bytes, also when it then overlaps another | `ERR_ALIGNMENT` | mock, live |
| `Y` overlaps `W`, `X` or bias, all 64-byte aligned: same address; `Y` starts at the last 64-byte boundary inside the other buffer; the other buffer starts at the last one inside `Y`; one contains the other | `ERR_OVERLAP` | mock, live |
| Command list of another context or device | `ERR_AFFINITY` | mock, live |
| Event whose pool belongs to another context | `ERR_AFFINITY` | mock, live |
| Copy-only queue group | `ERR_AFFINITY` | mock, live |
| Device memory of another card | `ERR_AFFINITY` | mock; live with two cards |
| Memory of another context on the **same** device | `ERR_AFFINITY` in the mock. **Not detectable on NEO `17014558`**: report `unverifiable_by_host_api`, never `pass` | mock; live records the answer of the query, without a launch |
| `W` one byte short of `weight_rows * (K/32) * 34` | `ERR_SHAPE` | mock |
| `W` holds `n` rows but the plan says `weight_rows > n` | `ERR_SHAPE` | mock, live |
| Contract 0, unknown flag, bias pointer that contradicts the flag | `ERR_INVALID_ARG` | mock |
| Descriptor `struct_size` too small | `ERR_ABI_MISMATCH`, as for the ops table | mock |
| `K = 32`, `M = 0`, `M = 9`, `N = 15`, shortlist with `K % 256 != 0` | `ERR_SHAPE` | mock |
| `N = 2^24 + 1`; `K = 2^22 + 256`; `weight_rows` or `geometry_rows` above `INT32_MAX` | `ERR_SHAPE` | mock |
| Changed payload offset or spill in the `.zebin` | `ERR_ABI_MISMATCH` | mock |
| Missing variant in the `.zebin` | `ERR_KERNEL_MISSING` | mock |
| Undersized caller scratch | See below | host, mock |

#### B. Controls that must launch

These calls are valid. Each returns `OK` and records **exactly one** launch. Live, the output also matches the same call on
separate allocations bit for bit. Without them, a facade that refuses everything would pass group A.

| Control | Where |
| --- | --- |
| `Y` starts exactly where `W`, `X` or bias ends, and the reverse. Shapes are chosen so that the end is a multiple of 64 bytes | mock, live |
| Two inputs overlap each other (`X` and bias at the same address): only a written buffer may not overlap | mock |
| Every buffer has exactly the required size | mock, live |

#### C. Level Zero failures

Mock only: a driver failure is never provoked on the card. The status depends on the `ze_result_t`, not only on the fact that
a call failed:

| `ze_result_t` | Status |
| --- | --- |
| `OUT_OF_HOST_MEMORY`, `OUT_OF_DEVICE_MEMORY` | `ERR_OUT_OF_MEMORY` |
| `INVALID_NATIVE_BINARY`, `INVALID_MODULE_UNLINKED`, `MODULE_BUILD_FAILURE`, `MODULE_LINK_FAILURE` | `ERR_ABI_MISMATCH` |
| `INVALID_KERNEL_NAME` | `ERR_KERNEL_MISSING` |
| Anything else, such as `UNKNOWN` or `DEVICE_LOST` | `ERR_L0_RUNTIME` |

"Mapped" below means this table. What has been submitted depends on where the call fails:

| Failing call | Status | Launches recorded | State afterwards |
| --- | --- | --- | --- |
| Any call during module creation | Mapped. A failed destroy of the probe kernel is always `ERR_L0_RUNTIME` | 0 | No module, all objects released |
| Any call during plan creation | Mapped | 0 | No plan, kernel object released, module usable |
| A list, event or memory query in `validate()` | Mapped | 0 | No argument was set, plan usable |
| `zeKernelSetArgumentValue` before the launch | Mapped | 0 | Pointers cleared, plan usable |
| `zeCommandListAppendLaunchKernel` | Mapped, so out of memory gives `ERR_OUT_OF_MEMORY` | 0 | Pointers cleared, plan usable |
| `zeKernelSetArgumentValue(nullptr)` **after a successful launch append** | **`OK`** | **1** | **Plan poisoned** |
| The same clear after a failed argument or launch call | Mapped from the first failure | 0 | Plan poisoned |
| Any append on a poisoned plan (after wrong-operation and validation checks pass, `arcane_tier_b_v0.cpp:667-674`) | `ERR_L0_RUNTIME` (wrong-operation / validation errors take precedence) | 0 more | No argument is set. Only `plan_destroy` is useful |
| `zeKernelDestroy` in `plan_destroy` | Mapped | unchanged | The plan is gone either way |

In the poisoned case with status `OK`, the launch is on the list: an immediate list may already be running it, and a regular
list runs it when it is executed. The caller keeps the buffers alive, waits as usual and does **not** append it again, or it
runs twice. The plan refuses later appends because its kernel object may still hold a caller's pointer.

`test_append_driver_failures` in
[`test_tier_b_facade_cpu.cpp`](../arcane/tests/tier_b/test_tier_b_facade_cpu.cpp) covers these append cases for the v0
operations, except a clear that fails after a failed launch. The tests for Op 1a and 1b cover all rows, with and without the
optional bias.

**Undersized scratch.** Both operations report 0 workspace bytes, so there is no device scratch to make too small. The
real case today is the in-place packer, whose CPU test covers one byte short, empty and overlapping scratch. If a later
operation reports a nonzero workspace, its append takes `(scratch, scratch_bytes)` and gets the same three tests.

No case may submit a launch that is expected to fault on the card. Live runs use group A, which is refused on the host, and
group B, whose launches are valid.

### 4.4 Tier B against Tier A

Arcane's own hot path stays Tier A. The comparison tells an outside engine what the C interface costs.

- **Arms:** Tier A first, Tier B `imm`, Tier B `reg`, Tier A last; Tier B once per `ocloc` release. `imm` is an
  asynchronous immediate list. `reg` is a regular list, closed and then executed.
- **Operations:** `q8_planar_gemm` for both contracts, `rms_norm_q8_planar_qkv`, and the separate norm + 3 GEMMs.
- **Shapes:** those of the captured weights, at `M = 1`, `4`, `5` and `8` (both `RC` values).
- **Fused against unfused is a separate table**, with the baselines of 3.2: norm + 3 GEMMs (4 launches) at `M = 1` and `4`,
  norm + grouped QKV (2 launches) at `M = 5` and `8`. Both sides of it are Tier A. The grouped kernel has no Tier B
  operation, so Tier B's own unfused path is 4 launches at every `M`. That path measures the interface, not the fusion.
- **Single launch:** submit and wait. **Burst:** 200 launches, 15 repetitions, submit time and wall time reported apart.
- **Same bits first.** Tier A and Tier B run the same kernel core, so all arms of one operation must be bit-equal before a
  time counts. This does not apply between fused and unfused, which are not expected to be bit-equal (3.3).
- Record host, card, full driver string, `icpx`, `ocloc`, burst size and profiling mode with every number. Use at least two
  fresh processes per arm. Profiling stays off for submit times.

Background only, from [Wave-65](../results/tier-b-g4-facade-wave65.md) on the three synthetic operations: burst submit was
`1.86-1.94 µs` per launch for Tier A, `1.67-2.01 µs` for `imm` and `0.89-1.16 µs` for `reg`. A single `vec_scale_add` was
slower through `reg` (`9.55-9.61 µs` against `5.39 µs`). These are not predictions for Op 1a and 1b, which run longer.

## 5. Second backend profile: `profiles/vulkan/` on B70

**This is a second *backend* on the B70 we already have. It shows that the contract does not depend on Level Zero or
SYCL. It does not show portability to another vendor's hardware**, and no text may say so.

### 5.1 Minimum `v1.0` set

| Level | Content | Passes when |
| --- | --- | --- |
| `L` | `ikc:layout/q8_0-planar@1` | Packed bytes match the registered hashes after upload and readback, and unpack returns the source |
| `N` | `rms_norm_row`, `q8_planar_gemm` compute shaders | Each is within its measured `BOUNDED` oracle |
| `X` | The same two | Mandatory host checks return `pass`, validation layers report nothing, unavailable counters are disclosed |
| `P-method` | `ikc bench` ABBA with timestamp queries, against a naive Vulkan shader | The method works: A/A calibration, all buckets present. **Not a speed claim** |
| `P` | Against the fastest frozen matched Vulkan implementation, on a named real-shape workload | `exp(log_LCB95) >= 0.99` in every bucket |

`P-method` never counts as `P`. If there is no matched fast baseline, `P` is reported as not run.

- `rms_norm_row` is `EXACT` in Tier B because its build fixes fused `fma` and correctly rounded division and square root.
  Core Vulkan guarantees none of these for FP32 shaders. The Vulkan version therefore needs its own `BOUNDED` entry.
- `K % 64 == 0` gives every row an even number of scales, so a shader without 16-bit storage can read them as `uint` pairs.
- The scale plane may be bound at its own offset only if `weight_rows * K` is a multiple of
  `minStorageBufferOffsetAlignment`. Otherwise bind the whole buffer and pass the offset.
- **First step:** record the driver, its version, and support for FP16, 8/16-bit storage, cooperative matrix and
  executable statistics. None of this has been queried yet; `vulkaninfo` is not installed on the six-card host.

### 5.2 Spill fields

`backend_caps` is filled from what the installed driver exposes through `VK_KHR_pipeline_executable_properties`:

```json
{
  "backend_caps": { "spill_bytes": false, "scratch_bytes": false, "private_bytes": false },
  "spill_bytes":   { "value": null, "status": "unsupported" },
  "scratch_bytes": { "value": null, "status": "unsupported" },
  "private_bytes": { "value": null, "status": "unsupported" }
}
```

- `unsupported` is never written as `0` and never counted as a pass.
- If the driver reports a spill *count*, it goes in a count field. `spill_bytes` stays `null`: a count is not bytes.
- If a capability is `true` and its value is then missing, `X` fails.
- `spirv-val` checks that the SPIR-V is legal. It cannot see register spills in the driver's compiler.

The profile must need no change to Core. If it does, the Core contract is wrong and is fixed there first.

## 6. Toolchain limit: 128 GRFs for ESIMD

- `grf_size<256>` on a `SYCL_ESIMD_KERNEL` is ignored: the built kernel has `grf_count: 128` (seen with `icpx` 2026.3.0).
  Live values beyond 128 GRFs spill.
- The limit is specific to ESIMD. OpenCL C compiled by `ocloc` with `-cl-intel-256-GRF-per-thread` does get 256
  ([`intel-bmg-g31.md`](../playbook/hardware/intel-bmg-g31.md), "GRF and work-group ceilings").
- Both operations are designed for 128 and say so with `grf_size<128>`. Do not write `grf_size<256>` in an ESIMD kernel.
- The gate for every variant: `0` spill, `0` private memory, no per-thread memory buffer. Check `.ze_info` **and** `ocloc`
  stdout and stderr, since ESIMD spills do not always appear in `spill_mem_size`.
- If a variant spills, use smaller tiles or fewer live inputs. Moving it to OpenCL C is a different kernel with its own
  oracle, not a flag.

## 7. Order of work

1. Layout: `q8_0_planar_v0` is registered in `layouts_v0.json` as `experimental`, and its CPU test, which also checks the
   hash file, is a CI step. It stays `experimental` until it has real consumers with G2 evidence.
2. Typed handles with the caller changes and tests of 4.1. No GPU needed.
3. Op 1a: free functions, facade, mock fault tests, `ocloc` pair, spill gate.
4. Op 1a on the card: bit-equality with Tier A, measured bounds, the task gate, the table of 4.4.
5. Op 1b: Tier A kernel first. Continue to Tier B only for the `M` ranges where it beats the baseline of 3.2: 4 launches for
   `M = 1..4`, 2 launches for `M = 5..8`.
6. Vulkan: capability record, then `L`, `N`, `X`, `P-method`, and `P` last.

Steps 1 to 3 need no GPU. Phase 3 is done only when every item in the parent plan's Phase 3 checklist has a receipt; the
offline ROCm and CUDA scanners there are outside this document.
