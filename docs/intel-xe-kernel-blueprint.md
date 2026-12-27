# Intel Xe Kernel Blueprint

**Status:** Draft v0 (4-model consensus vision — incremental "promote on graduation", no big-bang rewrite)
**Date:** 2026-12-27
**Consensus panel:** Claude Opus 5.6, Codex Astra 6.3, Gemini 4 Carbon Pro, Kimi K3.2 Flash (unanimous Round-2 `SIGN_OFF`)

Related docs: [Own XPU runtime objective](own-xpu-runtime-objective.md) · [Arcane architecture](../arcane/ARCHITECTURE.md) · [Shared headers (`arcane/include/`)](../arcane/include/README.md) · [Optimization patterns](../playbook/PATTERNS.md) · [Anti-patterns](../playbook/ANTI-PATTERNS.md) · [Intel BMG-G31 hardware profile](../playbook/hardware/intel-bmg-g31.md)

---

## 1. Objective & Non-Negotiables

Many teams are optimizing inference kernels for Intel Xe GPUs in isolation, re-inventing tile layouts, quantization contracts, spill checks, and benchmark harnesses. This blueprint defines how Arcane can become a **reference blueprint for Intel Xe kernels** without rewriting working code or sacrificing peak speed.

1. **Specification first, binary SDK optional.** The primary durable deliverable is an **open specification + conformance/benchmark suite + Arcane (`arcane/include/kernels/`) as the reference implementation**. A shared binary library is an optional distribution mechanism, never a mandatory execution boundary.
2. **Arcane NEVER routes its own hot path through a C facade.** A flat single-op C `.so` boundary breaks fusion, blocks compile-time `constexpr` specialization (risking private-memory promotion in IGC), and pays launch overhead (~`19.75 µs`/kernel on BMG-G31). Arcane stays exclusively on **Tier A** (Section 2).
3. **`>= 99%` of peak hand-tuned speed, per workload bucket.** The `>= 99%` noninferiority bar applies independently to every supported workload bucket against the fastest matched native kernel, with **permanent native fallback** for any bucket that fails or is inconclusive.
4. **Incremental "promote on graduation" only.** Prototype fast inside model translation units (`arcane/src/models/`). Graduate stabilized kernels into the **existing** `arcane/include/kernels/` tree — do **not** create a separate top-level `arcane-kernels/` source tree.
5. **External publication requires owner approval.** Publishing anything outside this repository (spec site, binary SDK, upstream PR) requires explicit owner approval first (`AGENTS.md` rule #4).

---

## 2. Two-Tier Consumption Architecture (One Source)

Both tiers compile from the same source tree in `arcane/include/kernels/`:

| Tier | Consumer | Mechanism | Guarantees & Rules |
| --- | --- | --- | --- |
| **Tier A — Peak Core (`>= 99%`)** | Arcane and C++/SYCL/ESIMD engines willing to include headers | Header-only C++20/SYCL/ESIMD templates with compile-time epilogue hooks (`if constexpr`), compile-time `M`-buckets, and swappable arch traits (`xe2_bmg_g31`, future `Xe3`) | Holds the `>= 99%` guarantee. Caller-owned USM + explicit `workspace_bytes()`. **Zero `getenv()`**, zero hidden allocations, zero hidden waits, zero mutable globals. Options arrive via typed config/plan structs. |
| **Tier B — Optional External Facade** | External engines preferring a binary/C boundary (`llama.cpp`, later PyTorch/`vLLM-XPU`) | Prebuilt 1-family-per-TU Level Zero / AOT modules exposing immutable `plan()` (setup) + hot-path `append()` onto the caller's Level Zero command list | Separate C/L0 and C++/SYCL bindings — **SYCL C++ objects never cross the C ABI**. `plan()` holds **no caller scratch/buffer pointers across calls**. `append()` accepts **explicit wait/signal event handles**, performs zero implicit sync, and verifies context/device/queue affinity. Publishes measured overhead vs Tier A separately for every op and span (including host submission costs). |

### Existing `getenv()` Debt in Shared Headers
An audit during Round 1 found `22` of `77` tracked files under `arcane/include/kernels/` currently call `getenv()`. Those existing model-wired headers are grandfathered until refactored; **newly graduated headers under Tier A/G1 must be strictly `getenv()`-free**, accepting typed config or plan structs from the host layer instead.

### Required Tier B Feasibility Spike
"One source → two tiers" is **unproven** for Level Zero C-ABI entry points because standard SYCL lambda kernels do not guarantee a stable argument layout. Before promising any Tier B binary ABI, run a small feasibility spike using `SYCL_EXT_ONEAPI_FREE_FUNCTION_KERNELS` (or an equivalent stable-ABI kernel export). If the spike fails, **only Tier B is affected** — Tier A and the open spec proceed unaffected.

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

### 4.1 Multi-Layout Registry (`v0` Draft — Not Frozen)
- `XeTile16` is the **first registered layout family**, not a monopoly. Future architectures and workloads remain free to register competing layouts (for example, `q8p_m8`, `q4k_muse_vnni`, `unsloth_bal_m16`/`m32`).
- Every registered layout descriptor is:
  - **Arch-tagged** (e.g., `xe2_bmg_g31`) and **quant-type-tagged** (e.g., `band_map(type, K)`).
  - **Bijective** with pure-CPU/C `pack` and `unpack` reference functions asserting `unpack(pack(x)) == x` byte-for-byte.
  - **Tail-explicit**: `band_map(type, K)` must document either an exact pad rule or fail-closed rejection for non-divisible dimensions.
  - **Streaming-capable**: pack per shard or per expert on low-RAM hosts instead of requiring a full second host copy.
- **Honest memory claim:** **`0 B` extra resident weight VRAM**. Peak temporary **device** and **host** repack scratch must be declared and recorded separately, with fail-closed rollback on conversion error so weights are never left half-converted.
- **Read-only `mmap` engines** (such as `llama.cpp`) **pack-on-upload** into device buffers without mutating the host `mmap` region.

### 4.2 Named-Oracle Numerics Namespace
Bare labels like `EXACT_0ULP` or `FAST_DPAS` are retired from the specification because multi-oracle cases already exist in production (e.g., `IQ4_XS` decode/verify vs prefill). Every kernel contract uses one of three modes — and **only `EXACT` may be called lossless**:

| Contract Mode | Required Fields | Rule |
| --- | --- | --- |
| `EXACT(oracle_id, input_domain)` | Named reference function, reduction tree, FMA behavior (`B70_NO_FMA`/`INK_NO_FMA`), denormals, signed zero, explicit NaN handling, declared input domain | **Bitwise equality** within `input_domain`. Only `EXACT` may be labeled lossless. |
| `BOUNDED(oracle_id, input_domain, rel_l2, max_abs, task_gate_id)` | Named oracle, activation/outlier distribution in `input_domain`, tensor bounds, and a named passing task-quality gate | Never labeled lossless (tensor bounds alone do not prove task equivalence). Requires owner approval to become a default. |
| `LOSSY(oracle_id, input_domain, act_dtype, error_bound)` | Named oracle, activation/outlier distribution, reduced activation/KV dtype, and error bound | Explicit lossy mode (e.g., INT8/FP8/FP4 activation or KV quantization). Opt-in or owner-approved default only. |

---

## 5. The `>= 99%` Performance Gate & Verification Standard

- **Per-bucket independence:** `>= 99%` applies independently to **every supported workload bucket** (decode `M=1..32`, verify, prefill). **Publish the bucket list before measuring** so failing buckets cannot be silently dropped.
- **Ratio definition:** Consistently defined as `native_time / candidate_time`.
- **Permanent native fallback:** Any bucket that fails `< 99%` or is statistically inconclusive retains native dispatch.
- **Qualification route (pick one) + E2E sanity:**
  1. **Zero-diff ISA** — valid **only** when launch geometry, ND-range, GRF mode, SLM usage, resource counts, launch count, and barriers/events are **also identical**.
  2. **Paired device-time ABBA** — cold-DRAM + realistic activations, requiring **one-sided 95% CI lower bound `>= 0.99`**.
  - Under **either** route, run a **fresh-process E2E sanity check** with **`>= 2` fresh processes per arm**, capturing host-side descriptor and launch-cadence overhead (critical for `< 50 µs` decode kernels).
- **Mandatory static & runtime gates:**
  - `arcane/tests/arcane_zeinfo.py` checking **both** `.ze_info` **and** `ocloc` stderr (`Spill memory used`) across **every instantiated kernel variant** (not only default build flags).
  - `priv=0`, `ptmb=False`, `TOTAL_NEW_GPU_FAULTS=0`.
  - Automated grep/AST gate banning `getenv()` inside graduated `arcane/include/kernels/` headers.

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
| **G0 — Spec & Contract** | Layout ID and/or oracle ID, supported shapes, tail/pad rule, scratch/aliasing contract, CPU golden vectors, and upfront workload bucket list | Reviewed contract section + golden test vectors |
| **G1 — Header Isolation** | Lives in `arcane/include/kernels/<family>/`; zero model includes, zero `getenv()`, zero mutable namespace-scope globals | Passes `-DB70_SHARED_HOST_ONLY` CPU test + decoupled `< 30`-kernel `< 60s` GPU test |
| **G2 — Dual-Contract Proof** | Named-oracle `EXACT`/`BOUNDED`/`LOSSY` checks, `>= 99%` per bucket (Section 5), 0 spill (`.ze_info` + `ocloc` stderr across all variants), 0 GPU faults | Paired receipt + spill audit + `>= 2` fresh processes per arm |
| **G3 — Consumer & Shelf** | **`stable`** requires **`>= 2` real consumers**, where one consumer = a distinct model engine or external adapter (multiple quant paths in one model count as **1** consumer). Single-consumer G2-passing headers sit on an explicit **`@status: experimental`** shelf (no premature ABI promise). | After 1 clean wave, delete redundant local copies **only for workload buckets that passed G2**; keep distinct native kernels for failed/inconclusive buckets |
| **G4 — Optional Tier B Facade** | Post-feasibility-spike 1-family-per-TU L0/AOT module (`plan()`/`append()`), starting with 1 fused span + canonical ops | Measured Tier B vs Tier A overhead table (including host submission cost) per op and span |

---

## 8. Phased Roadmap, Pilot #1 & External Adapter #1

1. **Pilot #1 — Internal, `@status: experimental` (after in-flight Muse Wave-2AM settles):**
   - Deduplicate the shared `band_map` / tile-permutation & descriptor contract across Muse `iqfast`, `k23fast`, and `q4kraw` (resolve uncommitted changes in `muse_glimmer_iquant_fast.hpp` and `muse_glimmer_k23_fast.hpp` first).
   - Counts as **1 consumer** (Muse), so it lands on the `@status: experimental` shelf.
   - Required checks: byte-exact `unpack(pack(x)) == x`, bit-identical packed weight bytes across all 3 paths, explicit tail/divisibility handling, streaming memory-cap check with separate peak host/device scratch accounting, fail-closed rollback on error, **and** zero-diff ISA across all 3 GPU paths (to prove shared-header inclusion did not perturb codegen).
2. **Pilot #2 — Second Internal Consumer → First `stable` Graduation:**
   - Adopt the descriptor/layout contract in a second model family (e.g., Qwen4, Gemma-4, or DeepSeek-V4.1) to earn `stable` status.
   - Once Pilot #1 lands, add a concise 1–2 line pointer in `AGENTS.md` (deferred today to avoid growing `AGENTS.md` past Codex's `32,768`-byte instruction budget — currently `35,143` bytes).
3. **External Adapter #1 — `llama.cpp` SYCL (Outbound Only, Owner-Approved):**
   - Ship as a pinned outbound patch (GGUF-native, pack-on-upload from read-only `mmap`). Never use `llama.cpp` as a base for Arcane code.
   - Defer PyTorch/`vLLM-XPU` adapters until the contract survives `llama.cpp`.
4. **Companion Open Tooling:**
   - Portable `xe-calib` evolved from `b70_hw_calib` (calibration methodology + hardware profiles in `playbook/hardware/`).
   - Standalone `arcane_zeinfo.py` spill-gate CI checking both `.ze_info` and `ocloc` stderr.
   - Hardware-decoupled `playbook/` (`PATTERNS.md`, `ANTI-PATTERNS.md`, `hardware/<arch>.md`).

---

## 9. Four-Model Consensus Sign-Off Record (`2026-12-27`)

All four panel models completed Round-1 independent critiques and unanimously signed off in Round 2 (`VERDICT: SIGN_OFF`, zero remaining blockers):

| Model | Round-2 Verdict | Key Design Contributions Incorporated |
| --- | --- | --- |
| **Claude Opus 5.6** | `SIGN_OFF` | Launch-count quantitative budget (`~19.75 µs`/kernel); caught `22/77` `getenv()` headers; Tier B feasibility spike for stable L0 arg layout; start Tier B with 1 fused span; `BOUNDED` rename (only `EXACT` is lossless); delete local copies only for G2-passing buckets; `>= 2` fresh processes per arm; consumer = distinct engine/adapter; Arcane keeps strict single-context + VRAM checks |
| **Codex Astra 6.3** | `SIGN_OFF` | Spec-first deliverable with optional binary SDK; independent layout vs numerics version namespaces; `native_time / candidate_time` ratio + one-sided 95% CI `>= 0.99`; separate peak temporary device vs host scratch accounting; `EXACT` NaN handling + `BOUNDED` named task gate; retain native fallback implementations when pruning duplicates; canonical `docs/intel-xe-kernel-blueprint.md` path |
| **Gemini 4 Carbon Pro** | `SIGN_OFF` | Dual-surface Tier A / Tier B split; `plan()` stores zero caller pointers + `append()` takes explicit wait/signal events; `input_domain` / outlier distribution pinned on `BOUNDED` and `LOSSY`; tail/divisibility rules on `band_map`; spill audit across every instantiated variant; host-side descriptor overhead in E2E sanity; same-device/driver compatibility in Hard Invariants and `20 ms` drain in Advisories |
| **Kimi K3.2 Flash** | `SIGN_OFF` | Multi-layout registry instead of rigid `XeTile16` monopoly; streaming per-shard/expert packing; illustrative (non-frozen) fused-span candidate list; non-lossless naming (`BOUNDED`); bit-identical packed bytes check for Pilot #1; explicit prohibition on kernels writing `sysfs`/clocks/power/sysctls; explicit Tier B context/queue affinity checks |
