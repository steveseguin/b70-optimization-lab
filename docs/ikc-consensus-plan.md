# Inference Kernel Contract (IKC) — Vendor-Neutral Consensus Plan, Spec Outline, DoD & GTM Strategy

**Status:** Draft v0.3 — 4-Model Full-Tree Audited Consensus (pre-publication; external publishing requires explicit owner approval per `AGENTS.md` Authorization Boundary #4)  
**Date:** 2026-12-28 (verified against repository commit `112315301ea3`)  
**Consensus Panel:** Codex Astra 6.3 (`xhigh`) · Claude Opus 5.6 (`high`) · Gemini 4 Carbon Pro · Kimi K3.2 Flash (`high`)  
**Lineage:** Evolves [Intel Xe Kernel Blueprint](intel-xe-kernel-blueprint.md) (Draft v0.1, 2026-12-27) into a **vendor-neutral open inference kernel contract & conformance kit**, with Arcane as the first `intel-xe` reference implementation.

**Baseline Snapshot (`112315301ea3`):**
- `5 / 12` model families consume graduated Blueprint headers (`3` direct `xetile16_v0`: Muse Glimmer, Qwen4, NemoChonk; `2` `xe2_video_ops`: LTX 2.5, MiniMax-H3).
- `89` kernel headers under `arcane/include/kernels/`: `24` non-allowlisted (env-clean), `65` allowlisted legacy (`22` direct `getenv`, `40` direct `getenv`/`env_*`, `25` transitive-only via `#include`; `0` violations, `0` stale entries against [`kernel_gate_env_allowlist.json`](../arcane/tests/kernel_gate_env_allowlist.json)).
- Tier B (`G4`) landed in Wave-65 as `@status: experimental` on 3 synthetic ops (`rms_norm_row`, `vec_scale_add`, `fused_residual_rms_norm`) — receipt: [`tier-b-g4-facade-wave65.md`](../results/tier-b-g4-facade-wave65.md).
- Existing unified engine binary spill baseline (`results/lfm25-dspark-wave66.md`): **`6` spills / `19` private / `31` PTMB** (tracked and eliminated separately from new/contracted IKC kernels, which must be `0/0/0`).

**Non-Negotiable Core Principle:** **Lead with a zero-friction verification tool, not a manifesto.** Standardize observable contracts (bytes, numerics, memory/event invariants, statistical evidence). Never force a single runtime, tile monopoly, or cross-vendor C ABI onto engine hot paths.

---

## 1. Official Name, Namespace & Vendor-Neutrality Boundaries

- **Official Name:** **Inference Kernel Contract (`IKC`)** *(4/4 panel convergence: #1 pick of Astra & Opus, runner-up of Carbon & Kimi).*
- **Pre-Publication Gate:** Complete trademark, GitHub, PyPI, crates.io, and domain collision checks before any public release.

| Surface | Convention | Notes |
| --- | --- | --- |
| **CLI Tool** | `ikc` (single-file pure-Python-3-stdlib zipapp `ikc.pyz`) | Zero GPU, zero oneAPI/CUDA, and zero Arcane checkout needed for static/offline validation. Profile-specific parsers (e.g., the minimal stdlib `.ze_info` YAML subset parser) live inside `profiles/<id>/` (e.g., `profiles/intel-xe/`), never in Core Python (no PyYAML). External binaries (`ocloc`, `cuobjdump`, etc.) are optional profile probes emitting `value: null, status: "unsupported"` when absent. |
| **C / Macro Prefix (Core & Profile ABI)** | `ikc_` / `IKC_` (e.g., `ikc_status_t`, `IKC_OK`, `IKC_ERR_AFFINITY`) | Arcane keeps `arcane_tb_*` ([`arcane_tier_b_v0.h`](../arcane/include/tier_b/arcane_tier_b_v0.h)) as Arcane's own `intel-xe` Tier B implementation. Core never mandates a cross-vendor untyped `void*` GPU handle ABI. |
| **JSON Schema Prefix** | `ikc.<kind>.v<N>` (`ikc.layout.v1`, `ikc.oracle.v1`, `ikc.contract.v1`, `ikc.plan.v1`, `ikc.receipt.v1`, `ikc.hw-profile.v1`, `ikc.profile.v1`) | Independent SemVer namespaces (`core_version`, `layout_id`, `oracle_id`, `profile_version`, `tier_b_abi_version`). |
| **Qualified IDs** | Core: `ikc:layout/q8_0-planar@1` · Profile: `intel-xe:layout/xetile16@0` | Competing layouts are first-class peers; no `xetile16` monopoly. |
| **Profile Directory Layout** | `profiles/<profile-id>/` (`profiles/intel-xe/`, `profiles/vulkan/`, `profiles/amd-rocm/`, `profiles/nvidia-cuda/`) | Uniform hyphenated IDs across docs, directories, manifests (`profiles/<id>/profile.json`), and CLI flags. |
| **Web Home (Initial)** | `https://neural.download/ikc` | **Proposed URL** (owner approval pending under `AGENTS.md` Authorization Boundary #4). Standalone repo/domain only after external engine CI adoption plus a non-lab co-maintainer. |

- **Arcane's Role:** Arcane is strictly the **first `intel-xe` reference implementation** (Tier A source + optional Tier B modules), audited under the exact same `ikc` gates as any external engine.
- **Vendor-Neutral CI Lint & Dynamic Profile Discovery:**
  - Word-boundary CI lint bans all vendor, backend, and engine tokens (`arcane`, `b70`, `intel`, `xe2_`, `sycl`, `dpas`, `esimd`, `grf`, `slm`, `.ze_info`, `ocloc`, `bmg_`, `nvidia`, `cuda`, `ptxas`, `rocm`, `hip`, `amd`, `hsaco`, `vulkan`, `spirv`, `metal`, `msl`) inside `IKC` Core specs, schemas, and Core Python logic outside `profiles/<profile-id>/` and `bindings/`.
  - `ikc` CLI discovers `--profile <id>` choices and help text **dynamically** from bundled `profiles/<id>/profile.json` manifests via `importlib.resources` / `zipfile` (never `Path(__file__).glob`, which breaks inside a zipapp) instead of hardcoding vendor lists inside Core CLI source.

---

## 2. Spec Architecture & Requirements Outline (Core vs. Pluggable Backend Profiles)

**Core makes NO blanket `>= 99%` performance promise.** Core defines the statistical method, evidence schema, and honesty rules. Performance is strictly a **per-bucket, per-profile claim** against a **frozen best baseline** (never chained against the previous version, preventing $0.99^{10} \approx 0.90$ compounding drift).

### 2.1 Core vs. Pluggable Backend Profiles

| Layer | Vendor-Neutral Core (`v0.3` → `v1.0`) | Pluggable Backend Profiles (`intel-xe`, `vulkan`, `amd-rocm`, `nvidia-cuda`, `metal`) |
| --- | --- | --- |
| **Conformance Levels (Orthogonal)** | Four independently claimable levels: **`L`** (Layout bijection), **`N`** (Numerics/Oracles), **`X`** (Execution/Host/Resource safety), **`P`** (Performance `>= 99%` per bucket). Terminal states: `pass`, `fail`, `inconclusive`, `unsupported`, `native_fallback`, `skipped`. **Only `pass` counts as passing; `unsupported` / `inconclusive` NEVER silently pass or masquerade as `0`.** | Each profile declares `backend_caps` distinguishing Core-mandatory checks from API-optional telemetry. |
| **Core-Mandatory vs. Capability-Gated `X` Metrics** | Mandatory Core `X` invariants (host ownership, workspace/aliasing, env/global purity, detectable handle checks, valid receipts) MUST return `pass`. Optional hardware telemetry (e.g., driver-JIT register spill counts) checks `backend_caps.<metric>`: if `false`, emit `value: null, status: "unsupported"` explicitly without falsely failing `X` OR silently passing as `0`. If any mandatory check, **or any metric whose `backend_caps.<metric> == true`**, returns `unsupported`, `X` **FAILS**. **Omitted-zero distinction:** where a compiler format omits zero-valued counters inside valid kernel metadata (e.g., IGC/NEO `26.44` omitting zero `.ze_info` spill keys while keeping valid `execution_env`), the profile parser records `value: 0, status: "pass", source: "omitted_zero_in_valid_metadata"` — never confusing that with `unsupported` (API/driver cannot expose the metric at all) or with unparseable/missing metadata (which fails closed). | `intel-xe` AOT (`.ze_info`), `amd-rocm` (HSACO/ELF), and `nvidia-cuda` (`ptxas -v`) claim spill visibility (`backend_caps.spill_bytes: true`). `vulkan` / `metal` disclose `false` when the driver does not expose spill counters. |
| **Layouts (`ikc.layout.v1`) & Schema Bridge** | Symbolic `type_key` (`type_name` + `block_elems` + `block_bytes` + `type_namespace`, where `block_bytes` is **native format block bytes** — e.g., `Q2_0 = 18 B / 64 elems`, NOT `block_bytes_256 = 72 B`; fixes Arcane-local `Q2_0=42`). Declarative bit/byte-mapping grammar (`field` with bit offset/width, `permute`, `tile`, `pad`, `plane_split`) verifiable from JSON alone against C reference (`unpack(pack(x)) == x`, valid-range/canonical-padded equality). Per-type `status`, `alignment_bytes`, `tail_policy` (`pad_zero` \| `pad_canonical` \| `fail_closed_reject`), `extra_resident_bytes`, evaluable `host_temp_bytes` + `device_temp_bytes` formulas, `failure_atomicity` (`atomic_no_mutation` vs `invalidate_on_midflight_error`), `mmap_policy` (`pack_on_upload` vs `in_place_allowed`), streaming rule. **First vendor-neutral Core layout:** `ikc:layout/q8_0-planar@1` (with explicit byte mapping and reference `pack_on_upload` from GGUF `Q8_0`). **Schema bridge rule:** Arcane keeps its existing `arcane-*-v0` JSON field names (`called_lossless`, `rel_l2_bound`, `extra_resident_vram_bytes`, `temp_device_scratch_bytes`) untouched internally and translates inside `profiles/intel-xe/` / `bindings/` to canonical `ikc.*.v1` names (`lossless`, `rel_l2`, `extra_resident_bytes`, `device_temp_bytes`); `g0-validate` accepts and validates both `lossless` and `called_lossless` during the migration window. | Hardware-specific tile/VNNI/MMA layouts (`intel-xe`: `xetile16@0` for `xe2_bmg_g31`, `xe2_bmg_g21`, future Xe3; `nvidia-cuda`: Marlin/WGMMA; `amd-rocm`: MFMA/WMMA; `vulkan`: coopmat2). |
| **Named Oracles (`ikc.oracle.v1`)** | **Per-entry `status`** (`draft` \| `experimental` \| `stable` \| `deprecated`). Three modes: (1) **`EXACT`** (`oracle_kind`: `byte_bijection` vs `arithmetic`): `byte_bijection` covers layout pack/unpack identity and never requires `reference_arithmetic_bound`; `arithmetic` with `reference_arithmetic_bound: true` (bound strictly to the **unchanged model's reference arithmetic**, never a self-chosen fast-kernel oracle) is the **only** mode permitted to set `lossless: true`; `arithmetic` with `reference_arithmetic_bound: false` (e.g., synthetic standalone Tier B kernels) is allowed **only** when `lossless: false`; (2) **`BOUNDED`** (`lossless: false` enforced; requires `rel_l2`, `max_abs`, pinned `input_domain` PRNG/outlier spec, and passing `task_gate_id`); (3) **`LOSSY`** (`lossless: false` enforced; requires `act_dtype`, measured `error_metric`/`error_bound`, **pinned `input_domain`**, and either passing `task_gate_id` for `stable` or explicit `task_gate_policy: "waived_with_rationale"` for `experimental` microbench-only entries). **`declared_limit_unmeasured` is capped at `experimental` and fails conformance.** Abstract `fma_policy` enum (never engine env vars like `B70_NO_FMA`). Separate portable `reference_spec` + CPU-runnable reference program (with SHA-256) from engine-specific `reference_impl_bindings[]`. Explicit `compose()` with `intermediate_rounding` dtype for fused ops; explicit `denormals`, `signed_zero`, `nan_policy`. No cross-vendor 0-ULP demand for compute: layouts are `EXACT` everywhere; compute is `EXACT` (bound to unchanged model reference arithmetic) or `BOUNDED`/`LOSSY` vs FP64 reference. | Backend rounding/FTZ/FMA flags (`intel-xe`: `-fp-model=precise -ffp-contract=off -foffload-fp32-prec-{div,sqrt}`, VC `mad` traps; `nvidia-cuda`: `--fmad=false`, TF32 off; `metal`: FP32 denorm flush). |
| **Host & Event Policy (`HostPolicy`)** | **Hard Invariants:** caller owns device/context/queue/memory/events; explicit `workspace_bytes()` + alignment + per-op aliasing matrix (no heap allocation when caller scratch is provided, fail-closed on overlapping scratch/data); fail-closed before submit/mutation; documented poisoned-handle rule on late post-launch failure; explicit wait/signal events; zero hidden allocs, waits, `getenv`/`secure_getenv`/`environ`/env reads, mutable static/global state (including function-local `static` pools, mutex caches, and `thread_local` scratch), or `sysfs`/clock/power writes; tensor view descriptor (`contiguous_only` or explicit strides). **Advisory Platform Guardrails:** queried, never forced process-globally onto foreign runtimes. | Native handle checks + **mandatory `unverifiable_by_host_api` disclosure & caller-enforcement contract**: `intel-xe` discloses L0 v1.x lacks `zeMemGetContextHandle` & `zeEventPoolGetDevices`, NEO `17014558` tracks device USM driver-wide across same-device contexts ([Wave-65 receipt](../results/tier-b-g4-facade-wave65.md)), and immediate-list `DEFAULT`/`SYNCHRONOUS` mode is caller-checked. Wrong-context mutation tests scope to **detectable violations** (Core descriptor-tagged handle contract / mock ops vtable + real device pointer span overlap). BMG `512 MiB` reserve / 1-ctx-per-card / `20 ms` drain are advisory for foreign runtimes (strict inside Arcane). |
| **Performance Gate (`>= 99%` Per Bucket)** | Every `ikc.plan.v1` preregistration SHA-256-locks: frozen `baseline_artifact_sha256`, `oracle_id`, `profile_id`, `host_id`, full `driver_version` string, `compiler_version`, `ocloc_version` (where applicable), `timing_domain` (`device_timestamp`), complete bucket list (every bucket MUST appear in receipt), and `max_n_pairs` / wall-clock cap (terminating as `inconclusive` when noise makes target MDE unreachable). **`P` claims automatically expire and require re-qualification whenever `driver_version` or `compiler_version` changes.** Ratio `frozen_best_baseline / candidate` analyzed via **paired log-ratios** (`log(t_base / t_cand)`) on identical oracle mode, KV dtype, and shape, requiring **`exp(log_LCB95) >= 0.99`**. Two routes: (1) `zero_diff_isa` (only when ISA, launch geometry, ND-range, register-file mode, local mem, resource counts, launch count, and barriers/events are ALL identical); (2) `abba` with mandatory A/A noise calibration first (fixes MDE, `n_pairs`, stopping rule before candidate runs), **independent randomized `ABBA`/`BAAB` blocks**, high-entropy PRNG inputs (anti-FlatCCS/compression), **read-only cold-DRAM flush** (never L2-uncached writes or self-cancelling even-count XORs), device-side timestamps only (never mixed with host-wall fallbacks), one-sided 95% Student-$t$ `exp(log_LCB95) >= 0.99` cross-checked by deterministic paired bootstrap resampling over **independent `ABBA`/`BAAB` block means** (disagreement → `inconclusive`). Under **both** routes, run `>= 2` fresh processes/arm strictly as a **gross-regression + exact-hash smoke gate** against a **matched E2E A/A-calibrated threshold** (NOT an arbitrary threshold, and NOT a `>= 99%` LCB95 proof at `df=2`). **Permanent `native_fallback`** on `fail` or `inconclusive`. Separate reporting of startup, peak VRAM/host RAM, host submit cost, single-launch latency, and burst latency — every figure tagged with host, driver, compiler, burst size, and profiling mode. | Timer API, cache-flush method, ISA-diff eligibility: `intel-xe` (L0 timestamps, `.ze_info` + EU ISA), `vulkan` (timestamp queries, **ABBA-only** due to driver JIT — in-house 2nd real *backend* profile on B70), `amd-rocm` (HIP events, HSACO offline scan until live hardware joins), `nvidia-cuda` (`cudaEvent`, `ptxas -v` / `cuobjdump`), `metal` (GPU counters, ABBA-only). **Zero paper profiles:** profiles without live hardware runs remain labeled `offline-static-only` or `draft`. |
| **Consumption Tiers (A & B)** | **Delivery methods, not quality grades; Core mandates neither.** Tier A = source/header templates with compile-time specialization (`constexpr`), zero boundary tax (Arcane hot path stays 100% Tier A forever). Tier B = optional backend-typed C99 `module -> plan -> append`, fixed-width `int32_t` status (`-fshort-enums` safe), **prefix-extensible `struct_size`-versioned** (`>=` minimum, not exact `==`) mockable ops vtable, zero caller buffer pointers retained in `plan()`, explicit wait/signal events, zero mandatory runtime linkage. Tier B stays `@status: experimental` until a **non-Arcane engine** generates real tokens through it. | Profile-typed C headers (never untyped `void*` soup): `intel-xe` types `ze_command_list_handle_t`/`ze_event_handle_t` (note: [`arcane_tier_b_v0.h`](../arcane/include/tier_b/arcane_tier_b_v0.h) `L155–156` currently uses opaque `void* ze_context/ze_device` — migrate to typed L0 handles before leaving `experimental`) + `.zebin` SIMT/ESIMD module split + `sycl-post-link` + `ocloc` N/N+1 payload ABI check; `nvidia-cuda` would type `CUstream`/`CUevent`; `vulkan` would type `VkCommandBuffer`. |
| **Static Resource Audit Plugin** | Abstract `artifact_probe(binary, log) -> {spill_bytes, spill_fill_bytes, scratch_bytes, private_bytes, ptmb, reg_count, lds_bytes, abi_payload_digest, status}`. Unexposed metrics emit `null` + `unsupported`. | `intel-xe`: `.ze_info` + `ocloc` stderr + driver-compiled/embedded SPIR-V modules (`xe2_video_l0_{gemm,fa2}.hpp`); `amd-rocm`: offline HSACO/ELF metadata; `nvidia-cuda`: `ptxas -v` / `cuobjdump` (`lmem == 0`); `vulkan`: `VK_KHR_pipeline_executable_properties` when exposed by driver, else `null` + `unsupported`. **Explicit note:** `spirv-val` / raw SPIR-V only checks IR legality and **cannot** detect driver-JIT register spills — it is NOT a spill probe. |

### 2.2 Mapping Between Arcane Graduation Gates (`G0–G4`) and IKC Levels (`L`/`N`/`X`/`P`)

| Arcane Gate | IKC Requirement | Additional Rule / Status |
| --- | --- | --- |
| **`G0`** (Registry & Contract Registration) | Static schema + cross-ref lint (`ikc check --static`) | All top-level and nested `layout_id` / `oracle_id` references resolve; per-entry `status` valid; `NaN`/unmeasured bounds flagged. |
| **`G1`** (Correctness & Host Safety) | **`L` + `N` + `X`** `pass` | Layout bijection, oracle parity, host/event/env/global/spill safety (capability-gated telemetry respected). Demoted single-model headers in `arcane/src/models/` satisfy `G1` via model-local manifests validated by `ikc check --level L,N,X`. |
| **`G2`** (Performance Qualification) | **`G1` + `P`** `pass` (per preregistered bucket) | `zero_diff_isa` or A/A-calibrated `exp(log_LCB95) >= 0.99` vs frozen best baseline (tagged with host + driver + compiler), or explicit tested `native_fallback` (reported separately, never counted as `pass`). |
| **`G3`** (Shared-Kernel Graduation) | **`G2`** + reuse & purity rules | `>= 2` distinct model families directly consuming the shared header, `0` unmeasured oracles, `0` allowlisted env reads, `0` mutable static/global state → eligible for `@status: stable`. |
| **`G4`** (Optional Tier B C-ABI Facade) | **`G1`** + Tier B ABI / fault-injection / no-SYCL-linkage gates | Stays `@status: experimental` until `>= 1` **non-Arcane engine** generates real tokens through Tier B. |

### 2.3 Conformance Kit CLI (`ikc.pyz`)

Pure Python 3 stdlib single-file zipapp (bundled profile discovery via `importlib.resources` / `zipfile`). Subprocess JSON/raw-buffer adapter protocol so external engines never link `IKC` code.

- **Exit codes & terminal states:** `0=pass`, `1=fail`, `2=usage/schema_error`, `3=safety/env_refusal`, `4=inconclusive`, `5=unsupported`. `native_fallback` and `skipped` are **per-bucket receipt states** (a run containing `pass` plus preregistered `native_fallback`/`skipped` exits `0` only when coverage/non-empty-migration gates are met, otherwise `1`; at engine runtime, `inconclusive` triggers `native_fallback`).
- `ikc scan <binary|code-object|log> [--profile <id>] [--sarif out.sarif]` — **zero GPU, zero manifest, zero code change** spill/private-mem/ABI scanner. (`--profile` choices discovered dynamically from `profiles/<id>/profile.json`; raw SPIR-V or missing probe binaries emit `unsupported` rather than false `pass`; a binary scan alone cannot prove numerical parity.)
- `ikc check --demo` — offline `< 5 MB` synthetic PRNG self-test demonstrating real catches (corrupted packing, FMA drift, spill, invalid timing).
- `ikc check --static <manifest-or-dir>` / `ikc check --level L,N,X <contract.json>` — schema + cross-ref validator, layout bijection vectors, env-check (`getenv`/`secure_getenv`/`environ`/`env_*`, `#include <...>` local hops, nonexistent-file fail, separate shrink-only mutable-state allowlist), oracle check.
- `ikc bench --plan <plan.json> --adapter <cmd>` — preregistered A/A + independent randomized `ABBA`/`BAAB` device-time runner with paired log-ratio Student-$t$ + block-mean bootstrap LCB (adapter-dependent; outside the zero-code hook).
- `ikc verify <receipt.json>` — recomputes all ratios, LCBs, bucket completeness, host/driver/compiler tags, and hashes from raw evidence (**never trusts producer `ok: true`**).
- `ikc calib --profile <id>` — generalized calibration tool emitting `ikc.hw-profile.v1` (preserving `xe-calib.v1` compatibility) with read-only cold-DRAM flush, high-entropy PRNG inputs, `compiler_version`/`ocloc_version`, and strict device-timestamp separation.
- `ikc report <receipt.json> --md` — generates paste-ready Markdown PR receipt tables showing `pass`, `native_fallback`, `inconclusive`, `unsupported`, `skipped`, and `fail` rows honestly.
- **Backward-compat shim:** `arcane/tests/arcane_kernel_gate.py` remains a thin shim re-exporting `build_parser` and `cmd_*` so existing CI workflows and tests stay green.

---

## 3. Phased Porting & Rollout Plan (Arcane First at `>= 99%`, Zero Vanity Rewrites)

Each phase gates the next; no fake calendar dates.

### 3.1 GPU Step-Time Share Accounting (Two Separate Ledgers per Family)

Tracked **per model family** across the canonical `12/12` roster frozen in Phase 0c (exact model, quant, workload IDs, host, full driver string, compiler version — never fleet-averaged):

- **Denominator (`T_total_dev`):** **Stage wall span on device timestamps** (with explicit separate accounting columns for GPU busy union, multi-card collective waits such as EP=6, host-RAM expert H2D staging such as NemoChonk, demoted model-local kernels kept in the denominator so demotion never inflates the score, `native_fallback` kernels, and unattributed gap time).
- **Two Separate Ledgers (Zero Lossless Laundering):**
  1. **Lossless (`EXACT`) Ledger:** `S_contracted` and `S_g2_passed` count **only** `EXACT` (`lossless: true`) non-fallback kernels — `BOUNDED`/`LOSSY` kernels can never inflate Lossless coverage.
  2. **Opt-In (`BOUNDED`/`LOSSY`) Ledger:** tracked independently with its own `S_contracted` and `S_g2_passed` shares.
- **Targets (for each applicable ledger):**
  $$S_{\text{contracted}} = \frac{T(\text{G1-passing kernels})}{T_{\text{total\_dev}}} \qquad S_{\text{g2\_passed}} = \frac{T(\text{G2-passing kernels, excl. native\_fallback})}{T(\text{G1-passing kernels})}$$
  - **LLM targets:** `S_contracted >= 90%` decode, `>= 85%` prefill; `S_g2_passed >= 85%` of contracted stage time.
  - **Video targets (LTX 2.5, MiniMax-H3):** `S_contracted >= 90%` DiT denoiser step time, `>= 85%` VAE decode time (TextEncoder reported separately); `S_g2_passed >= 85%` of contracted stage time.

### 3.2 Three Explicit Mechanisms to Reach `0` Allowlisted Headers in `arcane/include/kernels/`

Because `40` of the `65` allowlisted headers read env vars directly (including multi-model headers like `xe2_gemv.hpp` and `xe2_ops.hpp` that cannot be demoted), reaching `0` allowlisted headers requires **all three** mechanisms:

1. **Chokepoint split (`gguf.hpp → platform.hpp`, `device.hpp`):** Clears transitive-only allowlisted headers (exact list fixed by Phase 0a triage) with zero ISA diff.
2. **Typed `PlanConfig` / options hoisting:** The host engine parses env vars outside `arcane/include/kernels/` and passes typed option structs into shared multi-model headers (`xe2_gemv.hpp`, shared `xe2_ops.hpp` slices, `xe2_q8p_dpas_m8`, `xe2_dense_kquant_iq4xs_dpas_m8`, etc.), verified with **both** an `isa-diff` receipt **and** host dispatch-table / env unset-vs-set token-hash checks (device `isa-diff` alone cannot catch host-side env dispatch changes).
3. **Single-model demotion + dead-header retirement:** Move single-model headers back to `arcane/src/models/` (keeping local `G1` manifests and staying inside `T_total_dev`) and delete verified dead headers.

### Phase 0 — Trustworthy Gates, Registries, Existing Blueprint Fixes, Global Pools & Live Baselines

#### Phase 0a — Strictly Zero-GPU Host, Schema, Registry, Gate & Calibration Fixes
Every gate bug fix requires **1 negative regression test that fails on today's code**.

1. **Layout, oracle & manifest registry fixes:**
   - Migrate [`layouts_v0.json`](../arcane/include/kernels/registry/layouts_v0.json) from single-layout to a multi-layout `layouts[]` schema and register `bf16_row_major_2d_and_vnni_bf16_weight_pack_v0` alongside `xetile16_v0` (add `nemochonk_mxfp4` `temp_scratch` entry matching `nemochonk_mxfp4_g0_manifest.json:53–55`; keep per-type `status: experimental` on `MXFP4`; define `type_key.block_bytes` as native GGML block bytes).
   - Fix [`oracles_v0.json`](../arcane/include/kernels/registry/oracles_v0.json): expand byte-identity oracle domain **`12 → 13`** to include `MXFP4` (`layouts_v0.json` already has 13 types and [`packed_bytes_v0_sha256.json`](../arcane/include/kernels/registry/packed_bytes_v0_sha256.json) already has 26 hashes); fix `IQ4_XS` missing from the 8-type reference binding and ordinary `Q4_K M>=8` domain gap.
   - Replace bare `ggml_id` with symbolic `type_key` (resolving Arcane-local `Q2_0=42`), move `status` to **per-entry**, downgrade unmeasured `qwen4_iq3_iq12_moe_dpas` (`declared_limit_unmeasured`) to `experimental`, and strip `B70_NO_FMA` / C++ template symbols out of portable `reference_spec` into `reference_impl_bindings[]`.
   - Fix `EXACT` / `reference_arithmetic_bound` / `byte_bijection` validation (`arcane_kernel_gate.py:647–651`) and register `tier_b_v0.*` ([`tier_b_v0_kernels.hpp`](../arcane/include/kernels/tier_b/tier_b_v0_kernels.hpp)) plus all **11** unresolved video `oracle_id`s (top-level `ltx25_cpu_reference_video_ops_bundle` + 10 nested `downstream_compute_oracle_bindings` in [`video_ops_v0_g0_manifest.json`](../arcane/include/kernels/video/video_ops_v0_g0_manifest.json)).
   - Fix [`video_ops_v0_g0_manifest.json`](../arcane/include/kernels/video/video_ops_v0_g0_manifest.json) defects: remove duplicate `status`/`@status`, fix `reference_arithmetic_bound: true` on `BOUNDED`, raise top-level `0.005` bound to match nested `0.01`, document narrow BF16 16-col vs 32-col geometry ([`xe2_video_ops.hpp`](../arcane/include/kernels/video/xe2_video_ops.hpp)) and 256-GRF sibling kernels ([`xe2_video_l0_gemm.hpp`](../arcane/include/kernels/video/xe2_video_l0_gemm.hpp), [`xe2_video_l0_fa2.hpp`](../arcane/include/kernels/video/xe2_video_l0_fa2.hpp) — noting their L0 immediate-list ordering constraint!), pin PRNG seed/algo, and re-scope or re-qualify deferred real-weight parity before claiming `@status: stable` (also distinguish FP32 refs vs FP64 qualification).
   - Auto-discover and CI-validate **every** `*_g0_manifest.json` (including [`nemochonk_mxfp4_g0_manifest.json`](../arcane/include/kernels/registry/nemochonk_mxfp4_g0_manifest.json) and [`video_ops_v0_g0_manifest.json`](../arcane/include/kernels/video/video_ops_v0_g0_manifest.json)) resolving top-level AND nested `oracle_id` and `layout_id` references.
2. **Gate & scanner bug fixes ([`arcane_kernel_gate.py`](../arcane/tests/arcane_kernel_gate.py) & [`arcane_zeinfo.py`](../arcane/tests/arcane_zeinfo.py)):**
   - `spill-check`: reject missing-key, schema-v2, and unrelated JSON (reproduced: `layouts_v0.json` passed as zero-spill!); fail closed when given neither `--baseline` nor `--require-zero-all`; define unparseable log via exit status/sentinel (not zero spill-line matches, since clean builds often omit spill lines); catch `spilled around N` (`build_xe_calib.sh:161`).
   - `env-check`: follow `#include <...>` local includes, fail on nonexistent headers, catch `secure_getenv`/`environ`, fix custom `--root` repo-relative key paths, run stale-allowlist checks consistently, and add a **separate shrink-only mutable-state allowlist** covering all 7+ existing mutable-state sites (`xe2_gqa_splitk.hpp:362`, `xe2_mla_attn.hpp:466`, `xe2_gemv.hpp:2762,11382`, `xe2_xebit4.hpp:339,362,384`, `xe2_gdn_xmx.hpp:1047`, `xe2_iquant_gguf.hpp:94–95`, `xe2_dsv41_iquant_moe_dpas.hpp:1685` `thread_local`; excluding `static const` caches like `xe2_gemv.hpp:9745`, never `--write-allowlist` to clear).
   - `isa-diff`: fail on two empty files; verify `grf_count`, `simd_size`, `slm_size`, `required_work_group_size`, resource counts, launch count, and barriers/events.
   - `abba-ci`: reject `n=2`, `NaN`/`Inf` timings, and `sigma_aa == 0 → n_req = 0`; require A/A calibration, randomized block order, bucket completeness, `exp(log_LCB95) >= 0.99`, and block-mean bootstrap agreement.
   - `g0-validate`: reject `NaN`/`Inf` bounds; resolve top + nested `oracle_id`/`layout_id`; check both `lossless` and `called_lossless`.
   - `arcane_zeinfo.py`: fix `spill_fill\b` → match IGC's `spill_fill_space`; fix CRLF silent drops and 6-space-only PTMB parsing; include `scratch_bytes` + new `private`/`ptmb` regressions in baseline diff; reject malformed counters & duplicate manifest targets; default `allow_unlisted: false` (`reject_unlisted: true`) in `--strict-g2`; exit nonzero on spills in gate mode; anchor `_OCLLOC_BAD_RE` so `"0 spills"` or kernel names containing `spill` never false-positive; encode IGC-omitted-zero cleanly.
3. **Existing Blueprint code fixes (zero GPU):**
   - [`xetile16_v0.hpp`](../arcane/include/kernels/registry/xetile16_v0.hpp) (`L213–217, L233–243`): remove heap `std::vector` allocation when caller scratch is supplied; fail closed on overlapping scratch/data before `memcpy`.
   - [`arcane_tier_b_v0.cpp`](../arcane/src/tier_b/arcane_tier_b_v0.cpp) (`L164–166, L270, L360–368, L390–414, L488`): support extended ELF `e_shnum == 0` / `e_shstrndx == 0xffff`, enforce `access_type` / unknown attribute / per-thread payload rules, make vtable `struct_size` prefix-extensible (`>=` minimum), and add `SPDX-License-Identifier` headers (`xetile16_v0.hpp`, `tier_b_v0_kernels.hpp`, `arcane_tier_b_v0.h`).
   - `tools/xe_calib/` ([`xe_calib.cpp`](../tools/xe_calib/xe_calib.cpp), [`render_hardware_md.py`](../tools/xe_calib/render_hardware_md.py), [`build_xe_calib.sh`](../tools/xe_calib/build_xe_calib.sh)): strictly separate host-fallback vs device-timestamp samples (no mixed `gpu_ms_stats` or false `"device"` tags on dropped events); replace L2-uncached write flush + even-count XOR self-cancellation with **read-only cold-DRAM flush** and high-entropy PRNG inputs (replacing uniform `0x3c`); emit `compiler_version` + `ocloc_version` in `ikc.hw-profile.v1` (preserving `xe-calib.v1` compat); fix `render_hardware_md.py` (`64 MiB` GDDR ceiling mislabel, `n=0.0`/`false` rendering, legacy PRNG label); fix `build_xe_calib.sh` (`bmg_g21` `ocloc 26.44` check + stale `.zeinfo.json` cleanup).
4. **Timing provenance & Blueprint §1 item 2 correction:**
   - Tag every latency figure with its exact host, full driver string, burst size, profiling mode, and measurement type — do NOT collapse them into one number:
     - [`PATTERNS.md`](../playbook/PATTERNS.md) (`L432`) & [`xe-blueprint-tierb-xecalib-wave52.md`](../results/xe-blueprint-tierb-xecalib-wave52.md) (`L44`) — `N=200` burst, NEO `1.15.38646+7`: **`2.03 µs`/k burst wall** (`1.46 µs` GPU gap).
     - [`b70_hw_calib.json`](../data/inference-results/hardware/intel-b70-230w-20261227/b70_hw_calib.json) — NEO `1.18.40734+11`, profiling ON: `N=500` **`19.751 µs` burst wall**, **`19.723 µs` burst submit**, **`19.063 µs` inter-kernel gap** (`gpu_kernel_dur_us=0.521 µs`; `N=200` `19.816 µs` burst wall / `19.773 µs` burst submit); **`24.476 µs` single submit-and-wait**.
     - [`tier-b-g4-facade-wave65.md`](../results/tier-b-g4-facade-wave65.md) — Card 4, `200 ops × 15 reps`, SYCL `1.18.40734+8` / L0 `17014558`, profiling OFF: Tier A **`1.94–1.98 µs` burst wall** / **`1.86–1.94 µs` burst submit**, Tier B `imm` **`1.67–2.01 µs`**, Tier B `reg` **`0.89–1.16 µs`**.
   - **Open anomaly:** Both `b70_hw_calib.json` and Wave-65 ran on **NEO build `40734`**, yet differ by **~10×** (profiling ON vs OFF, host, `+8` vs `+11`, kernel). Root cause is currently **unexplained** — re-measure side-by-side in Phase 0c.
5. **Standalone scaffold, CI lints & header triage:**
   - Refactor into `tools/ikc/` (`ikc.pyz` using `importlib.resources`/`zipfile` + `profiles/intel-xe/`, thin compatibility shim at `arcane_kernel_gate.py` re-exporting `build_parser`/`cmd_*`).
   - Add Core zero-vendor word-boundary CI lint and per-path SPDX license-header CI validator.
   - Re-run header/env triage on all `89` headers (`graduate`, `demote-to-model-src`, `retire`) fixing the **exact Phase 1 chokepoint-freed header list**.

#### Phase 0b — HostPolicy Defect Fix (`xe2_gqa_splitk` Pool Removal)
- Remove the process-wide mutable global scratch pool in [`xe2_gqa_splitk.hpp`](../arcane/include/kernels/attention/xe2_gqa_splitk.hpp) (`L362`) across all **13 direct model-side acquisitions in 5 headers** — per-queue caller-owned workspace sized for the largest chunk, outliving in-flight work, tested with overlapping queues.
- Keep the remaining 6+ mutable-state sites inside the shrink-only allowlist created in Phase 0a and retire them to **`0` entries** in Phase 2.

#### Phase 0c — Live GPU Baselines & Anomaly Re-Measurement (Under `systemd-run --user`)
- Freeze the canonical **12-family roster** (exact model, quant, workload IDs, and collective/H2D/gap attribution rules) before taking timings.
- Record host/driver/compiler-pinned baseline GPU step-time profiles for all `12/12` families (separate Lossless `EXACT` vs Opt-In `BOUNDED`/`LOSSY` ledgers; driver fast-fail journal checks active).
- Re-measure the ~10× NEO `40734` launch-latency gap on a single host with profiling ON vs OFF, checking command-list mode (`imm` async vs `reg`).

### Phase 1 — Cut Header Chokepoint & Qualify Existing `5/12` Families

1. **Chokepoint split (zero ISA diff + host dispatch verification):** Split pure GGML type descriptors + caller-supplied profiling hook out of `gguf.hpp → platform.hpp` and execution caps out of `device.hpp`, freeing the **exact header list fixed in Phase 0a triage** (measured mechanically by `env-check` non-allowlisted header count). Preserve physical scale-plane offsets separately from reduction geometry (e.g., `xe2_q8p_dpas_m8.hpp:345–379` dual contracts; test shortlist `N < weight_rows`).
2. **Qualify all `5/12` direct consumers with full `G0–G2` receipts:** Muse Glimmer, Qwen4 (measure `rel_l2` + `IQ1_S` on `qwen4_iq3_iq12_moe_dpas`), NemoChonk (`MXFP4` stays `experimental` until a 2nd distinct model family consumes it), LTX 2.5, MiniMax-H3.

### Phase 2 — Graduate Shared Families (`5/12 → 10–12/12`), Retire Allowlists & Mutable State

1. **Typed `PlanConfig` hoisting (zero-diff `isa-diff` + host dispatch/token-hash check) + reuse priority (`>= 5%` step time & `>= 2` consumers):**
   - [`xe2_q8p_dpas_m8.hpp`](../arcane/include/kernels/dpas/xe2_q8p_dpas_m8.hpp) (4 families; honest `BOUNDED` non-`EXACT` oracle, disabled in Lossless), [`xe2_df2_attn.hpp`](../arcane/include/kernels/attention/xe2_df2_attn.hpp) (3 families, already env-clean), [`xe2_dense_kquant_iq4xs_dpas_m8.hpp`](../arcane/include/kernels/dpas/xe2_dense_kquant_iq4xs_dpas_m8.hpp) (5 families), `xe2_vit_ops` + `xe2_vit_preproc` (3 families), `xe2_gqa_splitk` (pool already removed in Phase 0b), `norm_hc` / `sampling` / shared `moe` / `ssm` (`xe2_gdn_fused`), and shared slices of `xe2_ops` / `xe2_gemv` (never rewriting giant legacy monolithic headers wholesale).
   - Extract clean `q8_planar_gemm` foundation and prepare fused `rms_norm_q8_planar_qkv` prerequisites for Phase 3.
2. **Retire both allowlists cleanly:** Apply all three §3.2 mechanisms so `arcane/include/kernels/` reaches **`0` allowlisted env-reading headers** AND **`0` entries in the shrink-only mutable-state allowlist**, while meeting both Lossless (`EXACT`) and Opt-In (`BOUNDED`/`LOSSY`) `S_contracted` / `S_g2_passed` targets.
3. **Whole-binary vs contracted spill accounting:** Every graduated/contracted IKC kernel must be **`0/0/0`** (`spills=0, priv=0, ptmb=False`); whole-binary inventory runs with **`allow_unlisted: false`** (including driver-compiled/embedded SPIR-V video modules `xe2_video_l0_{gemm,fa2}.hpp`) allowing **zero new regressions** while remaining legacy debt (`6/19/31` in Wave-66) is budgeted and eliminated separately.

### Phase 3 — Real Tier B Op, In-House 2nd Backend Profile (`vulkan` on B70) & Offline ROCm/CUDA Scanners

1. **Tier B's First Real Graduating Ops (Arcane hot path stays 100% Tier A):**
   - **Op 1 — `q8_planar_gemm` + newly built fused `rms_norm_q8_planar_qkv`:**
     - *Honest provenance:* Neither symbol exists today. [`xe2_q8p_dpas_m8.hpp`](../arcane/include/kernels/dpas/xe2_q8p_dpas_m8.hpp) is cleaned/graduated in Phase 2 (not Phase 1) and is non-`EXACT` (disabled under Lossless); [`xe2_q8p_qkv_grouped_m8.hpp`](../arcane/include/kernels/dpas/xe2_q8p_qkv_grouped_m8.hpp) is Qwen4-only (`M=5..8`) accepting precomputed activations with **no fused RMSNorm prologue**.
     - Uses portable Core `ikc:layout/q8_0-planar@1` (`pack_on_upload` from GGUF `Q8_0` with reference packer), and requires a **separately qualified `BOUNDED` oracle** declaring explicit `intermediate_rounding` dtype + passing `task_gate_id`. Tested on real captured Qwen4/Dense weights.
   - **No false `post_add_rmsnorm` alias:** [`muse_glimmer_fused.hpp`](../arcane/src/models/muse_glimmer_fused.hpp#L133) performs two 256-lane RMS norms and updates `x` in place, whereas [`tier_b_v0_kernels.hpp`](../arcane/include/kernels/tier_b/tier_b_v0_kernels.hpp#L12-L26) performs one 32-lane norm and forbids overlap. Drop the alias claim; if an in-place alias test is added later, register a distinct `inplace_residual_rms_norm_v0` op and oracle.
   - **Optional Op 2:** `fa2_prefill` (BF16/FP16 row-major) and/or `rms_norm_q4k_qkv` (`M <= 7` `EXACT`).
2. **Second Real *Backend* Profile (`profiles/vulkan/` on B70 silicon):**
   - Explicitly labeled a **second *backend* profile on existing B70 silicon** — it proves API/toolchain neutrality, NOT cross-vendor silicon portability.
   - **Named minimum `v1.0` op set & baselines:**
     - `L`: `ikc:layout/q8_0-planar@1` bijection.
     - `N` + `X`: `rms_norm_row` + `q8_planar_gemm` Vulkan compute shaders (unavailable spill counters emit `null` + `unsupported` per `backend_caps`).
     - **`P-method` (methodology validation):** `ikc bench` ABBA using Vulkan timestamp queries against a naive Vulkan compute baseline is explicitly labeled **methodology validation** (`P-method`). True **`P` qualification** is reserved for the fastest frozen matched Vulkan implementation on a named real-shape E2E micro-workload (no paper baselines).
3. **Offline Static Scanners (`offline-static-only`):**
   - Ship `profiles/amd-rocm/` (HSACO/ELF metadata) and `profiles/nvidia-cuda/` (`ptxas -v` log) with checked-in fixture tests. Clearly marked `offline-static-only` until hardware owners run live profiles.

### Phase 4 — External Adapter #1 (`llama.cpp` SYCL) & `IKC v1.0` Freeze

- Build local pinned `llama.cpp` SYCL Tier A adapter (`xetile16_v0` / `q8_0-planar` `pack_on_upload` from read-only `mmap`, plugging into `test-backend-ops`, one-flag rollback, permanent `native_fallback` per bucket on `fail` **or `inconclusive`**, full FP16 KV on lossless runs).
- **Anti-gaming requirement:** Adoption qualification requires **demonstrated migrated dispatch and verified tokens in eligible buckets** — an adapter that falls back everywhere fails qualification.
- **Intentional Tier B Status at `v1.0`:** Because Phase 4's `llama.cpp` SYCL adapter is Tier A, **Tier B intentionally remains `@status: experimental` at `IKC v1.0`** until an external design partner generates real tokens through it.
- Freeze **`IKC v1.0`** once `intel-xe` + `vulkan` (B70) + `llama.cpp` SYCL all pass with zero Core patches. External publication and upstream PRs remain owner-gated (`AGENTS.md`).

---

## 4. Definition of Done (DoD) Checklists (Mechanical Pass/Fail)

### Per-Phase Exit Gates

- [x] **Phase 0a (Zero GPU):** Every §3 Phase 0a defect has a negative regression test failing on today's code; `layouts_v0.json` (`layouts[]` incl. video layout + `MXFP4` experimental) ↔ `oracles_v0.json` (`13`-type byte identity incl. `MXFP4`, `IQ4_XS`/`Q4_K` domain fixes, `tier_b_v0.*`, and all `11` video oracle IDs) ↔ ALL `*_g0_manifest.json` cross-lint exits `0` (distinct from conformance failing on unmeasured entries); `xetile16_v0.hpp`, `arcane_tier_b_v0.cpp`, and `tools/xe_calib/` Phase 0a fixes pass host tests; Core zero-vendor CI lint & SPDX lint exit `0`; timing provenance corrected with NEO `40734` anomaly logged; `89/89` headers triaged with exact Phase 1 chokepoint list; `ikc check --demo` runs offline in `< 10s`. — Receipt: [`results/ikc-phase0a-wave68.md`](../results/ikc-phase0a-wave68.md) (`113/113` negatives after `84/84` pre-fix FAILs, `ikc.pyz` `0.05 s`, `ICPX_SYNTAX_OK`, `4,019/0` C++ ASan+UBSan+LSan).
- [x] **Phase 0b:** `xe2_gqa_splitk.hpp:362` process-wide global scratch pool removed across all 13 direct acquisitions in 5 headers; per-queue caller-owned workspace tested with overlapping queues. — Receipt: [`results/ikc-phase0b-wave69.md`](../results/ikc-phase0b-wave69.md) (`13 → 12` mutable-state sites, `5,174/0` 0-ULP 2-queue async overlap GPU, `105/105` M-invariance, `41,275/0` CPU ASan+UBSan+LSan, `.ze_info` `+0/+0/+0`, `new_or_changed=[]`, `TOTAL_NEW_GPU_FAULTS=0`).
- [x] **Phase 0c:** Canonical 12-family roster frozen; driver/compiler/host-pinned baselines recorded under `systemd-run --user` (separate Lossless `EXACT` vs Opt-In ledgers); NEO `40734` ~10× burst-launch gap re-measured on one host (profiling ON vs OFF). — Receipt: [`results/ikc-phase0c-wave71.md`](../results/ikc-phase0c-wave71.md) (`12/12` roster frozen, `11/12` live + pinned `nemochonk`, `TOTAL_NEW_GPU_FAULTS=0`, `probe_neo40734_launch` `empty_kernel N=500` `0.328–1.961 µs/k` submit across both `26.22` and `26.44.40734.8` on `steve-TURIND8-2L2T`; `19.751 µs/k` originated in `steve-b70s` / `icpx 2026.3.0` / `26.44.40734.11` and was not reproduced here).
- [ ] **Phase 1:** Every header in the exact Phase-0a-triaged chokepoint list is removed from `kernel_gate_env_allowlist.json` (`env-check` non-allowlisted count) with zero-diff ISA + host dispatch/token-hash verification; all `5/12` direct families have complete `G0–G2` receipts (`MXFP4` explicitly `experimental`, `qwen4_iq3_iq12_moe_dpas` measured); `0` new allowlist entries.
- [ ] **Phase 2:** Every shared kernel at `>= 5%` step time & `>= 2` consumers passes `G0–G3`; all `12/12` families meet GPU step-time ledgers (`S_contracted >= 90%` decode/DiT, `>= 85%` prefill/VAE; `S_g2_passed >= 85%` of contracted time excluding `native_fallback`, with Lossless `EXACT` and Opt-In ledgers reported separately); Lossless token-hash + full 16-bit KV gates pass; `arcane/include/kernels/` has **`0` allowlisted env-reading headers** AND **`0` entries in the mutable-state allowlist**; contracted/graduated kernels pass **`0/0/0`**, whole-binary inventory passes with `allow_unlisted: false` & zero new regressions (including embedded SPIR-V video modules; legacy `6/19/31` debt tracked separately).
- [ ] **Phase 3:** Tier B real-weight replay (`q8_planar_gemm` + newly built `rms_norm_q8_planar_qkv`) passes its separately qualified `BOUNDED` oracle (explicit intermediate rounding + passing `task_gate_id`) with published single+burst Tier B vs Tier A tables (both `imm` and `reg`), `ocloc` N/N+1 ABI check, and fault-injection tests; `vulkan` on B70 passes Core `L`, `N`, `X` (honest `null`/`unsupported` for driver-unexposed spill fields), `P-method` (naive baseline methodology validation), and `P` (fastest frozen matched Vulkan implementation) with zero Core hacks; `amd-rocm` and `nvidia-cuda` offline scanner fixtures pass.
- [ ] **Phase 4:** Local pinned `llama.cpp` SYCL adapter demonstrates migrated dispatch and verified tokens in eligible buckets (not all-fallback!) with intact read-only `mmap` SHA-256, `exp(log_LCB95) >= 0.99` or `native_fallback` (on `fail` or `inconclusive`) per bucket, full 16-bit KV on lossless presets, and one-flag rollback.

### Milestone Checklists

- **Arcane Port Complete:**
  - [ ] `12/12` model families have host/driver/compiler-tagged Lossless (`EXACT`) and Opt-In (`BOUNDED`/`LOSSY`) step-time share ledgers (`S_contracted >= 90%` decode/DiT, `>= 85%` prefill/VAE; `S_g2_passed >= 85%` of contracted time excluding `native_fallback`; demoted headers kept in `T_total_dev`).
  - [ ] Every shared kernel at `>= 5%` step time & `>= 2` consumers passes `G0–G3`; `0` allowlisted env-reading headers and `0` mutable static/global state entries in `arcane/include/kernels/`.
  - [ ] Every migrated bucket passes `zero_diff_isa` (incl. geometry/GRF/SLM/barriers + matched E2E A/A smoke) or `exp(log_LCB95) >= 0.99` against a **frozen best baseline** (paired log-ratios, Student-$t$ + block-mean bootstrap agree), or uses tested `native_fallback` (reported separately, never counted as `pass`).
  - [ ] `0` unmeasured entries marked `stable`; Lossless lanes preserve exact token hashes (`>= 2` fresh processes/arm smoke gate) and full 16-bit KV; graduated/contracted kernels `0/0/0`, whole-binary `allow_unlisted: false` with zero regressions, `TOTAL_NEW_GPU_FAULTS=0`.
- **Conformance Kit v1.0 Ready (requires Phase 4 external adapter for `IKC v1.0` freeze):**
  - [ ] Single-file `ikc.pyz` (Python 3 stdlib only; `importlib.resources`/`zipfile` discovery; profile-specific minimal YAML subset parser inside `profiles/intel-xe/`) passes all Core tests on a clean host with **no GPU, no oneAPI, and no Arcane checkout**.
  - [ ] All `ikc.*.v1` schemas frozen with written SemVer compatibility policy; independent implementer reproduces a layout's golden bytes from `ikc.layout.v1` JSON alone.
  - [ ] Mutation/negative test suite catches `100%` of seeded faults: wrong byte, FMA drift, `lossless: true` AND `called_lossless: true` on non-`EXACT`/unbound op, unmeasured bound, `NaN`/`Inf` bound, unresolved nested `downstream_compute_oracle_bindings` oracle, `secure_getenv`/`environ`, `#include <...>` env bypass, nonexistent header to `env-check`, hidden mutable static/global pool, `xetile16_v0` caller-scratch heap alloc / overlap, `4 B` spill, `spill_fill_space`, `spilled around N`, missing-key/v2 JSON (`layouts_v0.json` fed to `spill-check`), unparseable spill log, benign `"0 spills"` log (must NOT false-fail!), empty `isa-diff` files, dropped preregistered bucket, chained baseline, missing A/A or `n=2`/undersized `n_pairs`, `NaN`/`Inf` ABBA timing, `sigma_aa == 0`, Student-$t$ vs. block-mean bootstrap disagreement, `LCB=0.9899`, mixed host+device `xe_calib` samples, `bool` in int field, `unsupported` disguised as `pass`, and detectable wrong-context/overlapping Tier B args (raw L0 limitations disclosed as `unverifiable_by_host_api`).
  - [ ] `>= 2` real backend profiles (`intel-xe` + `vulkan` on B70) pass Core conformance end-to-end with zero Core modifications.
  - [ ] `IKC v1.0` freeze gate: Phase 4's `>= 1` non-Arcane engine (`llama.cpp` SYCL adapter, see `External Adoption Ready` below) demonstrates migrated dispatch and passes with zero Core patches.
- **External Adoption Ready:**
  - [ ] Clean-host timed quickstart reaches a useful report in **`<= 5 minutes`** with zero model downloads.
  - [ ] `>= 1` non-Arcane engine (`llama.cpp` SYCL) passes conformance in reproducible CI/local run with zero Arcane internal dependencies and verified non-trivial migrated dispatch.
  - [ ] Split licenses + SPDX CI check, GGML quant-table MIT attribution audit, name/trademark collision check, `CONTRIBUTING.md`, and "IKC Conformant" mark policy (must link passing `ikc.receipt.v1` hash) complete.
  - [ ] Explicit owner sign-off recorded (`AGENTS.md` Authorization Boundary #4).

---

## 5. Go-To-Market (GTM), `neural.download/ikc` & Licensing

### 5.1 The "5-Minute Zero-Code Hook" (Zero Model Download, Zero Adapter)

```bash
# Step 1 (Zero code change): static spill/ABI scan + offline synthetic self-test
python3 ikc.pyz scan ./build/my_engine --sarif out.sarif
python3 ikc.pyz check --demo

# Step 2 (Optional engine adapter): preregistered A/A + ABBA bench & PR table
python3 ikc.pyz bench --plan 3bucket.json --adapter ./my_adapter --out receipt.json
python3 ikc.pyz report receipt.json --md
```

- `scan` inspects supported compiled code objects / compiler logs (Intel AOT/JIT SPIR-V binary cache, AMD HSACO/ELF, NVIDIA `ptxas -v` logs) in `< 10s` offline and emits **SARIF** for GitHub Code Scanning. Raw SPIR-V alone returns `unsupported` for final driver-JIT spills, and a binary scan alone cannot establish numerical parity.
- `check --demo` runs `< 5 MB` synthetic PRNG fixtures showing real catches (corrupted packing, FMA drift, spill, invalid timing).
- `bench` + `report --md` (adapter-dependent, outside the zero-code hook) produces a paste-ready PR table showing per-bucket `EXACT`/`BOUNDED`/`LOSSY`, spill count (or `unsupported`), `LCB95`, host/driver/compiler tags, and honest `native_fallback` rows.

### 5.2 Adoption Sequence

1. **`llama.cpp` SYCL (Anchor):** Lead with a real bug/spill finding + `test-backend-ops` integration + optional Tier A `xetile16_v0`/`q8_0-planar` read-only `mmap` `pack_on_upload` with one-flag rollback (local pinned patch first; upstream PR owner-gated).
2. **`b-line` & `xe-serve` (Design Partners):** Offer free `ikc scan` spill/ABI reports + `ikc calib` B50/B70 hardware profiles + optional zero-`libsycl` Tier B `.zebin` modules (`q8_planar_gemm` / `rms_norm_q8_planar_qkv`), inviting *their* layouts as peer `ikc.layout.v1` entries.
3. **`vLLM-XPU`:** After `llama.cpp` proves Core survives foreign runtimes — enter via conformance CI + advisory `HostPolicy` + PyTorch custom-op shim (never impose Arcane's host-RAM/single-context guardrails).
4. **Non-Intel Engines (`llama.cpp` Vulkan/ROCm/CUDA, `vLLM`, `SGLang`, `MLX`):** Lead with `vulkan` on B70 + offline ROCm/CUDA scanners; pitch **BYO-kernel conformance** (honest `EXACT`/`BOUNDED`/`LOSSY` labels, spill CI, A/A-calibrated ABBA) — never try to force Intel tiles onto CUDA/ROCm maintainers.

### 5.3 `neural.download/ikc` & Repo Spin-Out

- **Now (Phase 0–2):** Develop inside `b70-optimization-lab` under `spec/ikc/` + `tools/ikc/` (CI-enforced zero Arcane imports).
- **Proposed Alpha (`v0.3`, pending explicit owner sign-off under `AGENTS.md` Boundary #4):** Publish `https://neural.download/ikc` with the 5-minute quickstart, single-file `ikc.pyz` download, versioned JSON schemas & registry explorer, `ikc calib` hardware profiles (`bmg_g31` live calibrated; `bmg_g21` clearly labeled AOT-build evidence until live hardware calibration runs), and an **honest per-bucket qualification matrix** explicitly displaying `pass`, `native_fallback`, `inconclusive`, `unsupported`, `skipped`, and `fail` rows (**no composite leaderboard!**).
- **Standalone Repo / Domain:** Spin out a dedicated repo ONLY when a non-Arcane engine runs `ikc` in CI and an external co-maintainer steps up; neutral domain only upon multi-vendor co-governance.

### 5.4 Split Licensing (Zero Ambiguity, SPDX-Enforced)

| Component | License | Rationale |
| --- | --- | --- |
| **Spec prose, JSON schemas, synthetic PRNG golden vectors** | **`MIT-0`** | Zero copy/attribution friction (resolves earlier `CC0-1.0 or MIT-0` ambiguity). |
| **Reference Tier A headers & Tier B C ABI header** | **`MIT-0 OR Apache-2.0`** | Seamless copy into MIT `llama.cpp`; explicit patent grant for corporate GPU vendors. |
| **Standalone `ikc` Conformance Kit (`tools/ikc/`, `ikc.pyz`)** | **`Apache-2.0`** | Explicit patent grant/retaliation for multi-vendor tooling. |
| **Existing Arcane repository code** | **`MIT-0`** (unchanged) | Preserve existing repo license. |

- **Contribution licensing:** External contributions follow the destination component's license.
- **Enforcement:** Add per-path `SPDX-License-Identifier` headers (starting with `xetile16_v0.hpp`, `tier_b_v0_kernels.hpp`, `arcane_tier_b_v0.h`) and a CI SPDX validator before any split-licensed files land. Audit any GGML-derived quant tables for MIT attribution prior to external publication.

### 5.5 Anti-Patterns Explicitly Blocked

XKCD 927 (one runtime/layout monopoly), paper profiles (untested CUDA/Metal claims), compounding $0.99^k$ baselines, driver-untagged `P` claims, vanity header-count gaming (or demoting headers out of the denominator), Lossless laundering of `BOUNDED`/`LOSSY` ops, FlatCCS uniform-buffer bandwidth illusions, "lossless" laundering of unmeasured/lossy ops, platform-guardrail imperialism, false `spirv-val` spill claims, all-fallback adapter gaming, and leaderboards before trust.

---

## 6. 4-Model Consensus Sign-Off Record (Rounds 1–3)

| Model | Round 1 | Round 2 | Round 3 Full-Tree Audit | Key Findings & Fixes Folded Into v0.3 |
| --- | --- | --- | --- | --- |
| **Codex Astra 6.3** (`xhigh`) | `#1 IKC` | `SIGN_OFF_WITH_CHANGES` (10/10 applied) | `RECOMMEND_CHANGES` (all folded) | Split Phase 0a/0b/0c; `xetile16_v0.hpp` heap-alloc/overlap bug; `arcane_kernel_gate.py` `layouts_v0.json` false spill pass & nonexistent-header pass; `oracles_v0.json` `IQ4_XS`/`Q4_K` gaps; `video_ops` 16-col BF16 geometry; `xe_calib` mixed host/GPU stats, XOR self-cancellation & `render_hardware_md` GDDR mislabel; `arcane_tier_b_v0.cpp` attribute/access_type checks; Wave-66 `6/19/31` legacy spill debt; `exp(log_LCB95) >= 0.99` + block-mean bootstrap + E2E A/A smoke threshold; naive Vulkan `P-method` vs `P`; Phase 4 anti-fallback requirement; 13 `splitk` callers across 5 headers. |
| **Claude Opus 5.6** (`high`) | `#1 IKC` | `SIGN_OFF` (full-text + 5 fixes) | `RECOMMEND_CHANGES` (all folded) | Full mutable-state inventory (7+ sites incl. `thread_local`, mutex LUT cache, atomics) + shrink-only allowlist; `layouts_v0.json` `layouts[]` migration + video layout; `EXACT` / `reference_arithmetic_bound: false` rule; NEO `40734` single-build unexplained ~10× gap (`+8` vs `+11`, profiling ON vs OFF); `arcane_zeinfo.py` `spill_fill_space` regex, `added_spills` blind spot, `allow_unlisted: false`; `spilled around N` & missing-key JSON; video manifest `0.005` vs `0.01` bound & 256-GRF omission; Tier B `struct_size >=`; `read-only` flush; `build_parser`/`cmd_*` shim contract. |
| **Gemini 4 Carbon Pro** | `#1 kspec` (runner-up `IKC`) | `SIGN_OFF_WITH_CHANGES` (7/7 applied) | `RECOMMEND_CHANGES` (all folded) | `PATTERNS.md L432` & `112315301ea3` pin; `oracles_v0.json` `12→13` precision; 6 extra mutable-global sites; `called_lossless` vs `lossless` migration; IGC-omitted-zero vs `unsupported`; `xe_calib` `compiler_version`/`ocloc_version`; `gpu_inter_kernel_gap_us=19.063 µs` clue; CRLF & `_OCLLOC_BAD_RE` `"0 spills"` false positive; `xe2_video_l0_{gemm,fa2}.hpp` 256-GRF / L0 ordering trap; `arcane_tier_b_v0.cpp` extended ELF `e_shnum`; missing `SPDX` headers; collective/H2D accounting in `T_total_dev`. |
| **Kimi K3.2 Flash** (`high`) | `#1 okc` (runner-up `IKC`) | `SIGN_OFF_WITH_CHANGES` (7/7 applied) | `RECOMMEND_CHANGES` (all folded) | Removed premature "owner-approved" wording (`§1`, `§5.3`); complete 6-state exit-code mapping + `inconclusive → native_fallback`; native GGML `type_key.block_bytes`; two separate ledgers (Lossless `EXACT` vs Opt-In) preventing Lossless laundering; schema bridge rule (`arcane-*-v0` → `ikc.*.v1`); `importlib.resources`/`zipfile` zipapp discovery; `env-check` `<...>` includes & custom `--root` paths; `build_xe_calib.sh` `bmg_g21` `26.44` check & stale `.zeinfo.json` cleanup; `arcane_tier_b_v0.h` opaque `void*` migration note. |
