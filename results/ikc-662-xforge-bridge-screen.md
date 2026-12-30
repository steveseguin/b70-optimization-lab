# Issue `#662` — Intel Labs X-Forge External-Benchmark Bridge Stage 1 Architecture & Boundary Screen

- **Date (UTC):** `2026-12-30`
- **Issue:** `#662` — Research intake: Intel Labs X-Forge (`IntelLabs/X-Forge` @ pinned commit `c1f4f73dca798a77174a3a9b9924bbe1bd9fb389`, Apache-2.0) external-benchmark bridge for bounded native Xe2 kernel experiments, plus companion read-only tracking of Intel `gpu-ai-skills` (`intel/gpu-ai-skills` @ `d97cd4f5495e2d74546182b678fb27352fe0fd2c`).
- **Scope:** Stage 1 architecture, boundary, and IKC compatibility screen only (**zero downloads, zero code edits, zero package installs, zero GPU dispatch**).
- **Stage 1 Verdict:** **`STAGE 1 CONDITIONAL GO (Bounded Offline Adapter Prototype Only — Defer Production Integration)`**

---

## 1. Executive Verdict

**Conditional Go for a strictly isolated Stage 2A CPU-only adapter contract proof; Defer live GPU loop adoption until adapter ROI beats the existing native IKC workflow.**

Why **not** reject outright:
- X-Forge's external-benchmark callback contract (`docs/KERNEL.md` L207–269 in `IntelLabs/X-Forge@c1f4f73d`) explicitly allows the native host project (Arcane / IKC) to retain **100% ownership of compilation, correctness oracles, spill/register auditing, and timing**.
- Its Apache-2.0 license is compatible with `tools/ikc/` (which enforces `SPDX-License-Identifier: Apache-2.0` via [`lint_core.py`](../tools/ikc/lint_core.py)).
- Its structured search ledger + roofline/counter-guided trial loop could reduce wasted agent iteration cycles on a single already-profiled kernel seam.

Why **Defer** direct or autonomous integration:
- X-Forge's headline `2.8×` geomean / `13.3×` peak numbers are measured against unoptimized Triton FlashAttention / vLLM baselines — **not** Arcane's hand-tuned XMX / DPAS / SLM kernels — so they are **not** a speedup prediction for Arcane.
- X-Forge defaults to **tolerance-based** numerical checks, which cannot prove Arcane `--mode lossless` bit/ULP/token-ID/state parity.
- Our existing 4-profile multi-vendor IKC harness ([`tools/ikc/cli.py`](../tools/ikc/cli.py), [`tools/ikc/offline.py`](../tools/ikc/offline.py), [`tools/ikc/timing.py`](../tools/ikc/timing.py), [`tools/ikc/layouts.py`](../tools/ikc/layouts.py)) **already** provides what X-Forge lacks: zero-overhead offline artifact scanning (`intel-xe`, `nvidia-cuda`, `amd-rocm`, `vulkan`), strict 0-spill / ZeInfo / ptxas / HSACO / Vulkan executable-properties enforcement, exact C99 layout test vectors (`q8_0-planar`, `xetile16`), preregistered A/A-calibrated `abba-ci` paired Student-t + bootstrap statistical gating, and a standalone zero-dependency zipapp ([`ikc/ikc.pyz`](../ikc/ikc.pyz)).

---

## 2. Capability & Boundary Comparison: Existing IKC Harness vs. X-Forge Bridge

| Dimension | Existing 4-Profile IKC Harness (`tools/ikc/`) | X-Forge External-Benchmark Bridge (`#662`) | Non-Negotiable Boundary Rule |
| --- | --- | --- | --- |
| **Execution Model** | Offline-first, zero-overhead, stdlib-only (`ikc.pyz` runs with `python -I -S`) | Iterative agentic kernel-search orchestrator calling a host benchmark command | **Zero X-Forge dependency inside `tools/ikc/` core or `ikc.pyz`**; any adapter lives outside `tools/ikc/` core so [`lint_core.py`](../tools/ikc/lint_core.py) and portable offline operation stay untouched. |
| **Multi-Vendor Profiles** | 4 profiles: `intel-xe` (ZeInfo / AOT / compiler logs, `spill_bytes` + `ptmb`), `nvidia-cuda` (`ptxas -v` / `cuobjdump`), `amd-rocm` (HSACO/ELF AMDGPU metadata), `vulkan` (`VK_KHR_pipeline_executable_properties` honest `spill_count` with `spill_bytes=null/unsupported`) | Primarily SYCL / OpenCL Intel Xe kernel search + framework capture | **IKC profiles remain the single source of truth** for spill, scratch, stack, SIMD width, and honest unsupported-field reporting across all 4 backends. |
| **0-Spill / Resource Gate** | Mandatory hard fail (`code=1`, `status=fail`) on any spill (`spill_bytes`, `spill_fill_bytes`, `spill_registers`, `spill_count`); SARIF 2.1.0 output | Advisory / optional compiler diagnostics | **Hard veto:** X-Forge candidate trials MUST invoke `ikc scan` on every compiled artifact/log; any spill > 0 or unapproved scratch warning immediately disqualifies the trial before GPU timing. |
| **Correctness Authority** | Native Arcane exact oracles + bit-exact C99 layout vectors (`q8_0-planar`, `xetile16`) + `--mode lossless` byte/ULP/token-ID/state checks | Tolerance-based default checks (`rtol`/`atol`) | **Native exact oracle is sole authority.** X-Forge tolerance passes are treated as non-binding pre-filters only and NEVER satisfy Lossless proof. |
| **Timing & Statistical Rigor** | Preregistered `ikc plan` + `ikc abba-ci` (A/A noise calibration, 80% power check, one-sided 95% Student-t LCB **and** bootstrap LCB agreement, paired AB/BA block ordering) | Single-run / repeated microbenchmark wall-time comparison | **Paired unprofiled AB/BA timing + `ikc abba-ci` gate required** for promotion; raw X-Forge timings only rank hypotheses inside the trial ledger. |
| **Hardware / Environment Scope** | Pure CPU offline checks (`verify`, `scan`, `check-layout`, `compare`, `abba-ci`) + optional hardware-pinned receipts | Expects live GPU workspace + optional vLLM / framework capture | **Ban full vLLM capture / framework setup on production hosts.** Use isolated temporary checkout + one pre-existing profiled microbenchmark seam + explicit allowlisted file/commands only. |
| **Intel `gpu-ai-skills` (`d97cd4f5`)** | Native Arcane preflight, `unitrace`/Level Zero checks, and hardware calibration sheets | Framework-oriented preflight, fit, unitrace, and VTune skills | **Read-only methodology reference only.** Never install global skills or run automated remediation scripts on lab hosts. |

---

## 3. Authoritative Host Callback Contract & Required Stage 2A Fake-CPU Failure Matrix

Before any GPU or real compiler is ever touched, Stage 2A must implement a pure-CPU external-command adapter wrapper (`ikc` host callback shim outside `tools/ikc/` core) and prove it cleanly classifies **all 10 failure/outcome classes** enumerated in `#662` using deterministic fake-CPU fixtures:

| # | Fake-CPU Fixture Scenario | Expected Adapter Verdict | Required Fail-Closed Action |
| ---: | --- | --- | --- |
| 1 | **Exact / Pass** (0 spills, native exact oracle match, `DONE` sentinel, valid timing, faster than baseline) | `ACCEPT_CANDIDATE` | Record in ledger; still requires paired `ikc abba-ci` before PR promotion |
| 2 | **Slower** (exact + 0 spills, valid timing worse than baseline) | `REJECT_SLOWER` | Keep in failed-variants ledger so search does not revisit |
| 3 | **Noise** (exact + 0 spills, delta within A/A noise floor / `INCONCLUSIVE_NOISE`) | `INCONCLUSIVE_NOISE` | Do not promote; log `sigma_aa_log` / MDD boundary |
| 4 | **Mismatched Capture / Binary** (wrong binary SHA-256, stale artifact, wrong shape/layout/seed) | `REJECT_ARTIFACT_MISMATCH` | Hard fail; verify `baseline_sha256` + compiled artifact SHA-256 every trial |
| 5 | **Partial Output** (truncated stdout/JSON or missing oracle fields) | `REJECT_PARTIAL_OUTPUT` | Hard fail; never coerce missing fields to `0` or `pass` |
| 6 | **Bad Exit Status** (non-zero process exit despite partial JSON) | `REJECT_BAD_STATUS` | Hard fail; exit code overrides stdout text |
| 7 | **Missing `DONE` Sentinel** (process exited `0` without explicit completion marker) | `REJECT_MISSING_DONE` | Hard fail; prevents silent truncation acceptance |
| 8 | **Timeout** (trial exceeds wall-clock cap) | `REJECT_TIMEOUT` | Bounded kill + zero orphan verification; record timeout in ledger |
| 9 | **Malformed Timing** (`NaN`, `Inf`, `<= 0`, non-numeric, or missing paired baseline) | `REJECT_MALFORMED_TIMING` | Hard fail via `tools/ikc/common.py` `number(..., positive=True)` rules |
| 10 | **Spill / Gate Relaxation Attempt** (candidate introduces spill > 0 or tries to loosen oracle/env flags) | `REJECT_GATE_VIOLATION` | Hard fail via `ikc scan` (`code=1`); reject any edit outside allowlisted kernel file |

---

## 4. Safety, Isolation & Spend Guardrails (If Stage 2B GPU Trial Is Later Approved)

1. **Seam selection:** Exactly **one** already-profiled, non-active single-card kernel seam (never a concurrent active lane or closed-negative dead end), using existing W25T/W1H profiles and microbenchmarks as the immutable baseline.
2. **Workspace isolation:** Isolated temporary checkout with read-only baseline & reference binary, strict single-file write allowlist, zero autonomous edits to the main working tree, zero network access, zero credentials/private data, and explicit owner approval for one single-GPU lease.
3. **Hard resource caps:** Fixed upper bounds on trial count, per-trial and total wall time, host RAM, disk usage, and model/API token spend.
4. **Full parity & hygiene gates:** Current compiler/driver, unchanged quality-mode math, actual shape distribution, identical input/layout/seed, full byte/ULP/ID/state parity, `ikc scan` 0-spill check, `TOTAL_NEW_GPU_FAULTS=0`, and paired unprofiled `ikc abba-ci` timings.
5. **ROI exit gate (Stage 2C):** Measure **useful validated trials per hour** and **validated improvements per agent/token budget** (counting failed builds and rejected trials) against the current native lab loop. If adapter overhead exceeds benefit, archive the bridge and retain X-Forge + `gpu-ai-skills` strictly as read-only public references for kernel ideas and roofline methodology.

---

## 5. Recommended Next Action

- **Now:** Keep `tools/ikc/` and `ikc/ikc.pyz` completely untouched; no downloads, no installs, no GPU dispatch.
- **Next (only when scheduled in a dedicated IKC wave):** Implement the pure-CPU Stage 2A external-benchmark callback shim + 10-case fake-CPU unittest gate, verifying 0 core-lint regressions (`lint_core.py`) and 0 impact on `test_ikc_phase2d_tooling.py`, before deciding whether a bounded single-seam Stage 2B GPU trial is justified.
