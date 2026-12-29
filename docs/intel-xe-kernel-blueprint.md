# Intel Xe Kernel Blueprint

**Status:** Draft v0.1 (4-model consensus vision — post-commit audit tightened; incremental "promote on graduation", no big-bang rewrite)
**Date:** 2026-12-27
**Consensus panel:** Claude Opus 5.6, Codex Astra 6.3, Gemini 4 Carbon Pro, Kimi K3.2 Flash (unanimous Round-2 `SIGN_OFF` + post-commit `v0.1` review; Round-3 full-tree errata applied 2026-12-28 at `112315301ea3`)

> **Evolution Notice (`IKC v0.3`):** This document (Draft v0.1) is the Intel Xe foundation now evolved into the vendor-neutral **Inference Kernel Contract (`IKC`)** specification and porting plan in [`ikc-consensus-plan.md`](ikc-consensus-plan.md). Inline errata below align v0.1 with the `112315301ea3` tree while preserving historical Wave-51..65 receipts.

Related docs: [Own XPU runtime objective](own-xpu-runtime-objective.md) · [Arcane architecture](../arcane/ARCHITECTURE.md) · [Shared headers (`arcane/include/`)](../arcane/include/README.md) · [Optimization patterns](../playbook/PATTERNS.md) · [Anti-patterns](../playbook/ANTI-PATTERNS.md) · [Intel BMG-G31 hardware profile](../playbook/hardware/intel-bmg-g31.md)

---

## 1. Objective & Non-Negotiables

Many teams are optimizing inference kernels for Intel Xe GPUs in isolation, re-inventing tile layouts, quantization contracts, spill checks, and benchmark harnesses. This blueprint defines how Arcane can become a **reference blueprint for Intel Xe kernels** without rewriting working code or sacrificing peak speed.

1. **Specification first, binary SDK optional.** The primary durable deliverable is an **open specification + conformance/benchmark suite + Arcane (`arcane/include/kernels/`) as the reference implementation**. A shared binary library is an optional distribution mechanism, never a mandatory execution boundary.
2. **Arcane NEVER routes its own hot path through a C facade.** Observed BMG-G31 launch overhead varies sharply across runs and must be tagged by driver, burst size, and profiling mode: `19.751 µs` `N=500` burst wall (`19.723 µs` submit, `24.476 µs` single submit-and-wait) in `b70_hw_calib.json` on NEO `1.18.40734+11` (profiling ON), vs `1.94–1.98 µs` burst wall in Wave-65 Tier A on `1.18.40734+8` / L0 `17014558` (profiling OFF), vs `2.03 µs` `N=200` burst wall in Wave-52 on `1.15.38646+7` (unexplained ~10× gap on NEO build `40734` — to be re-measured side-by-side in IKC Phase 0c). Regardless, a **flat single-op C `.so` boundary** threatens `>= 99%` whenever it splits fused spans (adding launches) or blocks compile-time `constexpr` specialization (risking private-memory promotion in IGC). Arcane stays exclusively on **Tier A** (Section 2).
3. **`>= 99%` of peak hand-tuned speed, per workload bucket.** The `>= 99%` noninferiority bar applies independently to every supported workload bucket against the fastest matched native kernel, with **permanent native fallback** for any bucket that falls below `99%` or is inconclusive.
4. **Incremental "promote on graduation" only.** Prototype fast inside model translation units (`arcane/src/models/`). Graduate stabilized kernels into the **existing** `arcane/include/kernels/` tree — do **not** create a separate top-level `arcane-kernels/` source tree.
5. **External publication requires owner approval.** Local prototyping (including local pinned external adapters) is pre-authorized; publishing anything outside the lab repository (spec site, binary SDK, upstream PR) requires explicit owner approval first (`AGENTS.md`, Authorization Boundary item 4).

---

## 2. Two-Tier Consumption Architecture (One Source)

Both tiers compile from the same source tree in `arcane/include/kernels/`:

| Tier | Consumer | Mechanism | Guarantees & Rules |
| --- | --- | --- | --- |
| **Tier A — Peak Core (`>= 99%`)** | Arcane and C++/SYCL/ESIMD engines willing to include headers | Header-only C++20/SYCL/ESIMD templates with compile-time epilogue hooks (`if constexpr`), compile-time `M`-buckets, and swappable arch traits (`xe2_bmg_g31`, future `Xe3`) | Holds the `>= 99%` guarantee. Caller-owned USM + explicit `workspace_bytes()`. **Zero transitive `getenv()` / `env_*()` reads**, zero hidden allocations, zero hidden waits, zero mutable globals. Options arrive via typed config/plan structs. |
| **Tier B — Optional External Facade** | External engines preferring a binary/C boundary (`llama.cpp`, later PyTorch/`vLLM-XPU`) | Prebuilt 1-family-per-TU Level Zero / AOT modules exposing immutable `plan()` (setup) + hot-path `append()` onto the caller's Level Zero command list | Separate C/L0 and C++/SYCL bindings — **SYCL C++ objects never cross the C ABI**. `plan()` holds **no caller scratch/buffer pointers across calls**. `append()` accepts **explicit wait/signal event handles**, performs zero implicit sync, and verifies context/device/queue affinity. Publishes measured overhead vs Tier A separately for every op and span (including host submission costs). |

### Existing Env-Read Debt in Shared Headers (Allowlist)
At initial v0.1 audit (`77` tracked `.hpp` headers): `22/77` called `getenv()`, `40/77` called `getenv()`/`env_*()`, and `62/77` reached env reads transitively. **Updated `112315301ea3` audit (`89` tracked `.hpp` headers under `arcane/include/kernels/`):**
- `24 / 89` are non-allowlisted (env-clean), and
- `65 / 89` are allowlisted (`22` directly call `getenv()`, `40` directly call `getenv()` or `env_*()` wrappers, and `25` are transitive-only via `#include`, matching `arcane/tests/arcane_include.py`).

Those existing headers are grandfathered via an explicit allowlist at [`arcane/tests/kernel_gate_env_allowlist.json`](../arcane/tests/kernel_gate_env_allowlist.json). **All newly graduated headers under Tier A/G1 must be transitively free of `getenv()` and `env_*()` reads** (they cannot bypass the ban by `#include`-ing a grandfathered header), enforced by [`arcane/tests/arcane_kernel_gate.py`](../arcane/tests/arcane_kernel_gate.py).

### Required Tier B Feasibility Spike — **Wave-52 Verdict: `GO` (with `sycl-post-link` ESIMD lowering)**
Validated on Card 4 (`0000:a3:00.0`, `icpx 2026.1.1`, `driver 1.15.38646+7`, zero `libsycl`/`libur_` linkage in pure Level Zero host binary `libze_loader.so.1`, `TOTAL_NEW_GPU_FAULTS=0`; [`arcane/tests/tier_b_spike/`](../arcane/tests/tier_b_spike/), [`results/xe-blueprint-tierb-xecalib-wave52.md`](../results/xe-blueprint-tierb-xecalib-wave52.md)):
- **SIMT free-function kernels (`rms_norm_row`):** `SYCL_EXT_ONEAPI_FREE_FUNCTION_KERNELS` compiles cleanly to SPIR-V → `.zebin` via both `ocloc 26.22.38646.7` and `ocloc 26.44.40734.8` (`0` spills/priv/ptmb). `.ze_info` `payload_arguments` are **byte-for-byte identical** across both `ocloc` versions (offsets `0, 8, 16, 24, 28`, `0` hidden args, `required_work_group_size: [32, 1, 1]`).
- **ESIMD free-function kernels (`vec_scale_add`):** `icpx -fsycl-device-only` skips `sycl-post-link`, so `ocloc` rejects raw device-only ESIMD SPIR-V (`Unsupported required sub group size`). After **`sycl-post-link` lowering** (`-save-offload-code`), both `ocloc 26.22.38646.7` and `ocloc 26.44.40734.8` emit `0`-spill `.zebin`s with **identical** `.ze_info` `payload_arguments` (explicit offsets `24, 32, 40, 48`, implicit `local_size` at `0` and `private_base_stateless` at `16`; note ESIMD omits `required_work_group_size`, so `TierBPlan::validate()` enforces it).
- **Parity & Latency (`0-ULP`, `0` bit/signed-zero/NaN/repeat mismatches across all 8 Tier B arms `imm`/`reg` × `26.22`/`26.44` × SIMT/ESIMD):**

| Kernel (`N=200` burst, `reps=15`) | Tier A single | Tier B `imm` single | Tier B `reg` single | Tier A burst submit | Tier B `imm` submit | Tier B `reg` submit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SIMT `rms_norm_row` | `27.99 µs` | `16.16–16.49 µs` | `18.75–19.54 µs` | `2.16 µs/k` | `2.18–2.24 µs/k` | **`1.12–1.19 µs/k`** |
| ESIMD `vec_scale_add` | `5.51 µs` | `7.19–9.39 µs` | `10.58–10.80 µs` | `2.01 µs/k` | `2.24 µs/k` | **`1.16–1.19 µs/k`** |

- **Caveat:** Single-process-per-arm feasibility timing (not a speed verdict); ABI stability across major `icpx` upgrades (beyond `ocloc 26.22 → 26.44`) should still be re-checked by `check_tier_b_abi.py` in CI on each compiler bump. Note `arcane_zeinfo.py` parses `per_thread_memory_buffers`, but its legacy `spill_fill\b` regex misses IGC's `spill_fill_space` token (`check_tier_b_abi.py` enforces it; tracked for IKC Phase 0a fix in [`ikc-consensus-plan.md`](ikc-consensus-plan.md)).

### Tier B Operation Surface
- Start with canonical standalone ops (for easy drop-in) plus **one** coarse fused span proven with a real consumer.
- The following fused spans are **illustrative roadmap candidates** — **not** a frozen `v0` ABI list — and ship only as each individually passes G2 with a real consumer:
  - `rms_norm + qkv`
  - `rms_norm + gate_up_silu`
  - `q8_quant + down + residual`
  - `fa2_prefill`
  - `gqa_decode_splitk`
  - `lm_head_topk`

---

## 3. Standardized vs. Engine/Model-Specific

An engine should be able to adopt the specification and verification suite while retaining its own kernels and runtime.

| Standardize across Intel Xe engines | Keep engine/model-specific |
| --- | --- |
| Layout IDs, byte mappings, tail/pad rules, and conversion bijection tests | Preferred layout and checkpoint loading strategy |
| Operation semantics and named-oracle numerical contracts | Fusion boundaries, tile geometry, and dispatch thresholds |
| Memory, alignment, scratch, lifetime, aliasing, and event-dependency contracts | Allocator policy, graph capture, and queue scheduling |
| Conformance vectors, benchmark protocol, spill-audit gates, and evidence schema | KV cache management, speculative decoding, and multi-GPU topology |
| Hardware calibration methodology | Architecture-specific micro-tuning and compiler workarounds |

---

## 4. Separate Version Namespaces: Layouts (`v0`) & Numerics

Layout compatibility and numerical identity evolve on **separate, independent version namespaces**. Never tie a tile format version to an arithmetic contract, and never conflate an instruction name (such as `DPAS`) with a numerical guarantee.

**Canonical registry location (starting with Pilot #1):** `arcane/include/kernels/registry/` holding machine-readable `layouts_v0.json` and `oracles_v0.json` paired with pure-CPU C++20 headers.

### 4.1 Multi-Layout Registry (`v0` — `xetile16_v0` `@status: stable`, Registry Extensible)
- `XeTile16` is the **first registered layout family**, not a monopoly. Future architectures and workloads remain free to register competing layouts (for example, `q8p_m8`, `q4k_muse_vnni`, `unsloth_bal_m16`/`m32`).
- Every registered layout descriptor is:
  - **Arch-tagged** (e.g., `xe2_bmg_g31`) and **quant-type-tagged** (e.g., `band_map(type, K)`).
  - **Bijective** with pure-CPU/C `pack` and `unpack` reference functions asserting `unpack(pack(x)) == x` using **valid-range / canonical-padded equality** whenever `K` requires padding.
  - **Tail-explicit**: `band_map(type, K)` must document either an exact pad rule or fail-closed rejection for non-divisible dimensions.
  - **Streaming-capable**: pack per shard or per expert on low-RAM hosts instead of requiring a full second host copy.
- **Honest memory claim:** **`0 B` extra resident weight VRAM beyond declared padding**. Peak temporary **device** and **host** repack scratch must be declared and recorded separately, with documented failure semantics (`atomic_no_mutation` rollback or `invalidate_on_midflight_error` discard/reload — matching `layouts_v0.json`, never leaving half-converted weights active).
- **Read-only `mmap` engines** (such as `llama.cpp`) **pack-on-upload** into device buffers without mutating the host `mmap` region.

### 4.2 Named-Oracle Numerics Namespace
Bare labels like `EXACT_0ULP` or `FAST_DPAS` are retired from the specification because multi-oracle cases already exist in production (e.g., `IQ4_XS` decode/verify vs prefill). Every kernel contract uses one of three modes — and **only `EXACT` may be called lossless**:

| Contract Mode | Required Fields | Rule |
| --- | --- | --- |
| `EXACT(oracle_id, input_domain)` | `oracle_kind`: `byte_bijection` (pack/unpack identity; no arithmetic binding needed) vs `arithmetic` (`reference_arithmetic_bound: true` bound strictly to the unchanged model's reference arithmetic — never a self-chosen fast-kernel oracle — required for `lossless: true`). Reduction tree, abstract `fma_policy` enum (backend flags live in profiles, not env var names), denormals, signed zero, explicit NaN handling, declared input domain (see [`ikc-consensus-plan.md`](ikc-consensus-plan.md)) | **Bitwise equality** within `input_domain`. Only `EXACT` (`arithmetic`) bound to the unchanged model's reference arithmetic may be labeled lossless. |
| `BOUNDED(oracle_id, input_domain, rel_l2, max_abs, task_gate_id)` | Named oracle, activation/outlier distribution in `input_domain`, tensor bounds, and a named passing task-quality gate | Never labeled lossless (tensor bounds alone do not prove task equivalence). Requires owner approval to become a default. |
| `LOSSY(oracle_id, input_domain, act_dtype, error_bound)` | Named oracle, activation/outlier distribution, reduced activation/KV dtype, and error bound | Explicit lossy mode (e.g., INT8/FP8/FP4 activation or KV quantization). Opt-in or owner-approved default only. |

---

## 5. The `>= 99%` Performance Gate & Verification Standard

- **Per-bucket independence:** `>= 99%` applies independently to **every supported workload bucket** (decode `M=1..32`, verify, prefill). **Publish the bucket list before measuring** so failing buckets cannot be silently dropped.
- **Ratio definition:** Consistently defined as `native_time / candidate_time`.
- **Permanent native fallback:** Any bucket that falls below `99%` or is statistically inconclusive retains native dispatch.
- **Qualification route (pick one) + E2E sanity:**
  1. **Zero-diff ISA** — valid **only** when launch geometry, ND-range, GRF mode, SLM usage, resource counts, launch count, and barriers/events are **also identical**.
  2. **Paired device-time ABBA** — preregister **A/A noise calibration per bucket first** to publish the smallest detectable difference and fix the ABBA sample size & stopping rule before seeing candidate timings; measure cold-DRAM with realistic activations; compute the one-sided `95%` lower confidence bound on paired `log(native_time / candidate_time)` via paired Student-$t$ (cross-checked with deterministic bootstrap) and require lower bound **`>= 0.99`**.
  - Under **either** route, run a **fresh-process E2E sanity check** with **`>= 2` fresh processes per arm** against a **preregistered gross-regression threshold** derived from the bucket's A/A E2E noise band (capturing host-side descriptor and launch-cadence overhead on `< 50 µs` decode kernels without expecting two fresh processes to resolve `1%`).
- **Mandatory static & runtime gates** (implemented in [`arcane/tests/arcane_kernel_gate.py`](../arcane/tests/arcane_kernel_gate.py)):
  - `arcane/tests/arcane_zeinfo.py` + `ocloc` stderr spill parsing (`Spill memory used`) across **every instantiated kernel variant** (not only default build flags).
  - `priv=0`, `ptmb=False` (zero `per_thread_memory_buffers` entries — key absent or empty list `[]` in `.ze_info`, matching `arcane_zeinfo.py`), `TOTAL_NEW_GPU_FAULTS=0`.
  - Transitive env-read gate banning `getenv()` and `env_*()` inside newly graduated `arcane/include/kernels/` headers against [`arcane/tests/kernel_gate_env_allowlist.json`](../arcane/tests/kernel_gate_env_allowlist.json).

---

## 6. Host & Driver Safety Policy (`HostPolicy`)

Split execution correctness from machine-specific operating guardrails so foreign runtimes (PyTorch, `vLLM-XPU`) are not broken by process-global constraints:

- **Hard Execution Invariants (portable contract, all consumers):**
  - Caller owns context, device, queue, USM allocations, and event lifecycle.
  - Explicit same-device, driver-compatibility, and context-affinity checks — no cross-context USM dereference.
  - Explicit scratch size, alignment, and buffer-aliasing rules.
  - Fail closed **before** kernel submission or output-buffer mutation.
  - Kernels never write `sysfs`, clocks, power limits, or host `sysctl` settings.
- **Advisory Platform Guardrails (foreign runtimes; enforced inside Arcane):**
  - Examples documented in [`playbook/hardware/intel-bmg-g31.md`](../playbook/hardware/intel-bmg-g31.md): BMG-G31 `512 MiB` VRAM reserve, single `sycl::context` per card, FlatCCS/pageable-staging rules, and Arcane's `20 ms` destructor copy-engine drain.
  - Exposed via capability/advisory query rather than imposed as process-global requirements on foreign runtimes.
  - **Arcane itself continues to strictly enforce** its single-`sycl::context`-per-card and pre-load VRAM safety checks (critical on the 6-card host with `15 GiB` system RAM to prevent driver VRAM→host-RAM spilling), and lab-run consumers still follow `AGENTS.md` host safety rules.

---

## 7. Incremental "Promote on Graduation" Gates (G0–G4)

| Gate | Requirement | Exit Evidence |
| --- | --- | --- |
| **G0 — Spec & Contract** | Layout ID and/or oracle ID, supported shapes, tail/pad rule, scratch/aliasing contract, CPU golden vectors, and upfront workload bucket list | Validated G0 manifest (`arcane_kernel_gate.py g0-validate`) + golden test vectors |
| **G1 — Header Isolation** | Lives in `arcane/include/kernels/<family>/`; zero model includes, zero transitive `getenv()`/`env_*()` reads, zero mutable static/global state (including function-local `static` pools, mutex caches, and `thread_local` scratch) | Passes `-DB70_SHARED_HOST_ONLY` CPU test + `arcane_kernel_gate.py env-check` + decoupled `< 30`-kernel `< 60s` GPU test |
| **G2 — Dual-Contract Proof** | Named-oracle `EXACT`/`BOUNDED`/`LOSSY` checks, `>= 99%` per bucket (Section 5), 0 spill (`.ze_info` + `ocloc` stderr across all variants), 0 GPU faults | ISA-equivalence + identical dispatch receipt, **or** paired-timing receipt (`abba-ci`) + all-variant spill audit + `>= 2` fresh processes per arm E2E sanity |
| **G3 — Consumer & Shelf** | **`stable`** requires **`>= 2` real consumers**, where one consumer = a distinct model graph/family (within Arcane) or an external adapter (multiple quant paths inside one model count as **1** consumer). Single-consumer G2-passing headers sit on an explicit **`@status: experimental`** shelf (no premature ABI promise). | Recorded consumer list (`>= 2` for `stable`, `1` for `@status: experimental`) passing G0–G2 |
| **G4 — Optional Tier B Facade** | Post-feasibility-spike (including compiler-upgrade ABI check) 1-family-per-TU L0/AOT module (`plan()`/`append()`), starting with 1 fused span + canonical ops | Measured Tier B vs Tier A overhead table (including host submission cost) per op and span |

**Deduplication & fallback retention policy:**
- **Experimental-shelf deduplication (Pilot #1):** Once a single-consumer header passes G1+G2 (with zero-diff ISA and identical packed bytes), callers inside that consumer may deduplicate onto the shared header while retaining a clean pre-refactor rollback path.
- **G3 `stable` pruning:** After 1 clean wave, delete redundant local copies **only for workload buckets that passed G2**. Always retain distinct native kernels registered and tested for failed or inconclusive buckets.

---

## 8. Phased Roadmap, Pilot #1 & External Adapter #1

> **Status summary (Wave-65 / current tree):** Pilot #1, Pilot #2, the `AGENTS.md` trim, G3 video ops graduation, the strict per-variant G2 gate, and **G4 (Tier B L0/AOT facade, `@status: experimental`)** are all **DONE**. External Adapter #1 (`llama.cpp` SYCL) remains **upcoming / not started**.

1. **Pilot #1 — Internal, `@status: experimental` — DONE (Dec 27 `bb67ac6df3`):**
   - Landed [`xetile16_v0.hpp`](../arcane/include/kernels/registry/xetile16_v0.hpp) (`xetile16_v0`) on the `@status: experimental` shelf across Muse `iqfast`, `k23fast`, and `q4kraw` (`1` consumer: Muse), deduplicating the shared `band_map` / tile-permutation & descriptor contract with a clean pre-refactor rollback path.
   - Passed the Section 5 G2 criteria: valid-range / canonical-padded `unpack(pack(x)) == x`, packed weight bytes matching each path's own pre-refactor baseline, explicit tail/divisibility handling, streaming memory-cap accounting with separate peak host/device scratch, fail-closed rollback on error, zero-diff ISA + identical launch geometry across all 3 GPU paths, all-variant spill audit, and `>= 2` fresh-process E2E sanity per arm.
2. **Pilot #2 — Second Internal Consumer → First `stable` Graduation — DONE (Wave-51 `30222d9ef9`):**
   - `xetile16_v0` graduated to **`@status: stable`** across **Muse Glimmer + Qwen4** (`2` distinct model families; receipts in [`results/qwen4-1x-pilot2-wave51.md`](../results/qwen4-1x-pilot2-wave51.md)).
   - **`AGENTS.md` trim — DONE (Wave-51 `30222d9ef9`):** trimmed from `35,143` B to `30,181` B (under Codex's `32,768`-B default instruction cap).
3. **G3 Video Ops Graduation — DONE (Wave-59 `681aa099dc`):**
   - [`xe2_video_ops.hpp`](../arcane/include/kernels/video/xe2_video_ops.hpp) graduated to **`@status: stable`** across **LTX 2.5 + MiniMax-H3** (`ltx25` + `minimax_h3` consumers, odd-`M` `BidirAttn` padding and G0 manifest binding).
4. **Strict Per-Variant G2 Spill Gate — DONE (`#707`, Wave-62 `fbc05dc165` / `dc677d509e`):**
   - [`arcane_zeinfo.py`](../arcane/tests/arcane_zeinfo.py) gained `--strict-g2` for per-variant `.ze_info` / `ocloc` spill enforcement across all kernel variants, and passes on the real `arcane_minimax_h3` binary (**`49/49`** variants clean).
5. **External Adapter #1 — `llama.cpp` SYCL — UPCOMING / NOT STARTED (Local Prototype First; Publication Owner-Gated):**
   - Targets **Tier A headers first** (C++/SYCL codebase) or **Tier B** if consuming prebuilt AOT modules.
   - Local development as a pinned outbound patch (GGUF-native, pack-on-upload from read-only `mmap`; never a base for Arcane code) is pre-authorized. External PRs or publication outside the lab repo require owner approval.
   - Defer PyTorch/`vLLM-XPU` adapters until the contract survives `llama.cpp`.
6. **G4 — Optional Tier B Facade — DONE (Wave-65, `@status: experimental`):**
   - Landed [`arcane_tier_b_v0.h`](../arcane/include/tier_b/arcane_tier_b_v0.h), [`tier_b_v0_kernels.hpp`](../arcane/include/kernels/tier_b/tier_b_v0_kernels.hpp), [`tier_b_v0_free_funcs.cpp`](../arcane/src/tier_b/tier_b_v0_free_funcs.cpp), and [`arcane_tier_b_v0.cpp`](../arcane/src/tier_b/arcane_tier_b_v0.cpp) (`plan()`/`append()` C-ABI facade linking neither `libsycl` nor `libur_`, plus standalone runners under `arcane/tests/tier_b/`).
   - Verified on Card 4 (`0000:a3:00.0`, NEO driver `17014558`, `icpx 2026.1.1`, `ocloc 26.22`/`26.44` × `imm`/`reg`) across `rms_norm_row`, `vec_scale_add`, and `fused_residual_rms_norm`: `20/20` gates pass, `0-ULP` parity across all arms/oracles/signed-zero/finite + edge-value parity/event-chain (narrowed from NaN-payload wording per `tier_b_v0_kernels.hpp`), `abi_identical=true`, `0/0/0` spills/priv/ptmb, `0` GPU faults, `36,384` ASan/UBSan/LSan CPU checks, and Tier B `reg` halving burst submit cost (`~1.9 -> ~0.9 µs/launch`). Empirically verified Intel NEO `17014558` tracks device USM per driver/device across same-device contexts, so cross-context USM isolation stays caller-enforced on NEO alongside `zeEventPoolGetDevices` (detectable affinity checks & late-error poisoning aligned with [`ikc-consensus-plan.md`](ikc-consensus-plan.md)). Receipts: [`results/tier-b-g4-facade-wave65.md`](../results/tier-b-g4-facade-wave65.md) and [`results/tier-b-g4-facade-wave65.json`](../results/tier-b-g4-facade-wave65.json).
7. **Companion Open Tooling:**
   - Live static/CI gate: [`arcane/tests/arcane_kernel_gate.py`](../arcane/tests/arcane_kernel_gate.py) + [`arcane/tests/kernel_gate_env_allowlist.json`](../arcane/tests/kernel_gate_env_allowlist.json) + [`arcane/tests/arcane_zeinfo.py`](../arcane/tests/arcane_zeinfo.py).
   - Promote the `b70_hw_calib` methodology (whose verified measurements already populate [`playbook/hardware/intel-bmg-g31.md`](../playbook/hardware/intel-bmg-g31.md)) into the portable in-repo [`tools/xe_calib/`](../tools/xe_calib/README.md) tool (**DONE in Wave-52** — `bmg_g31` & `bmg_g21` `0/0/0` spills, `xe-calib.v1`, auto VRAM/PCIe safety clamps, Markdown renderer; note [`ikc-consensus-plan.md`](ikc-consensus-plan.md) Phase 0a tracks hardening `compiler_version`/`ocloc_version`, read-only flush, high-entropy PRNG inputs, and strict device-timestamp separation).
   - Hardware-decoupled `playbook/` (`PATTERNS.md`, `ANTI-PATTERNS.md`, `hardware/<arch>.md`).

---

## 9. Four-Model Consensus Sign-Off Record (`2026-12-27`)

All four panel models completed Round-1 independent critiques, unanimously signed off in Round 2 (`VERDICT: SIGN_OFF`, zero remaining blockers), and completed post-commit reviews folded into Draft `v0.1`:

| Model | Round-2 Verdict | Key Design Contributions Incorporated |
| --- | --- | --- |
| **Claude Opus 5.6** | `SIGN_OFF` | Launch-count budget (`~19.75 µs`/kernel); caught `22/77` `getenv()` headers; Tier B feasibility spike; `1`-span start; `BOUNDED` rename & unchanged-model oracle requirement; `0 B` beyond declared padding; A/A noise calibration; bucket-scoped deletion; `>= 2` fresh processes per arm; strict Arcane enforcement |
| **Codex Astra 6.3** | `SIGN_OFF` | Spec-first deliverable with optional binary SDK; independent layout vs numerics namespaces; `native_time / candidate_time` ratio + one-sided 95% Student-$t$ CI `>= 0.99`; separate peak host/device temp scratch accounting; `EXACT` NaN + `BOUNDED` task gate; per-path baseline bytes clarification; retain native fallback implementations |
| **Gemini 4 Carbon Pro** | `SIGN_OFF` | Dual-surface Tier A / Tier B split; `plan()` stores zero caller pointers + `append()` takes explicit wait/signal events; `input_domain` pinned on `BOUNDED`/`LOSSY`; `band_map` tail/divisibility rule; transitive `getenv()` ban; all-variant spill audit; `ptmb=False` & compiler-upgrade ABI checks; canonical `registry/` location |
| **Kimi K3.2 Flash** | `SIGN_OFF` | Multi-layout registry instead of rigid `XeTile16` monopoly; streaming per-shard/expert packing; illustrative fused-span candidate list; non-lossless naming (`BOUNDED`); valid-range/canonical-padded tail equality; legacy env allowlist; bit-identical packed bytes check; no kernel `sysfs`/clock/power/sysctl writes; explicit Tier B affinity checks |
