# Issue `#662` — Intel Labs X-Forge External-Benchmark Bridge Stage 1 Screen & Stage 2A Offline Adapter

- **Date (UTC):** `2026-12-30`
- **Issue:** `#662` — Research intake: Intel Labs X-Forge (`IntelLabs/X-Forge` @ pinned commit `c1f4f73dca798a77174a3a9b9924bbe1bd9fb389`, Apache-2.0) external-benchmark bridge for bounded native Xe2 kernel experiments, plus companion read-only tracking of Intel `gpu-ai-skills` (`intel/gpu-ai-skills` @ `d97cd4f5495e2d74546182b678fb27352fe0fd2c`).
- **Scope:** Stage 1 architecture/boundary screen + Stage 2A isolated pure-CPU offline bridge adapter & exhaustive unittest gate (**zero downloads, zero package installs, zero GPU dispatch, zero edits to `tools/ikc/` core or `ikc/ikc.pyz`**).
- **Stage 1 Verdict:** **`STAGE 1 CONDITIONAL GO (Bounded Offline Adapter Prototype Only — Defer Production Integration)`**
- **Stage 2A Verdict:** **`STAGE 2A COMPLETE (CPU-Only Fail-Closed Adapter & 36/36 Unittest Gate PASS on Windows & Linux WSL; 0 Core/License Lint Errors)`**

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

## 5. Stage 2A Implementation & Verification Closeout (CPU-Only)

Stage 2A is implemented strictly outside `tools/ikc/` core and `ikc/ikc.pyz` with zero competing profiler/ranker logic, reusing existing `#746` primitives ([`tools/ikc/common.py`](../tools/ikc/common.py), [`tools/ikc/offline.py`](../tools/ikc/offline.py), [`tools/ikc/timing.py`](../tools/ikc/timing.py)):

- **Adapter:** [`tools/ikc/bindings/xforge_bridge_adapter.py`](../tools/ikc/bindings/xforge_bridge_adapter.py) (`SPDX-License-Identifier: Apache-2.0`, schema `ikc.xforge_bridge.stage2a.v1`).
- **CPU Test Suite:** [`arcane/tests/test_ikc_xforge_bridge_662.py`](../arcane/tests/test_ikc_xforge_bridge_662.py) — **36/36 tests PASS** (Windows & Linux WSL), registered in [`.github/workflows/repository-hygiene.yml`](../.github/workflows/repository-hygiene.yml).

### Fail-Closed Stage 2A Contract Enforced

1. **Stdout-only parsing:** `stderr` is preserved strictly under `stderr_diagnostics` and NEVER concatenated into or allowed to supply/override stdout fields or `DONE`.
2. **Unique canonical recognized fields:** Rejects exact duplicates, case-variant duplicates, alias collisions (e.g., `CANDIDATE_MS` vs `OPTIMIZED_MS`, `CORRECTNESS` vs `ORACLE`, `SPEEDUP` vs `RATIO`), duplicate `SHAPE_RESULT` shape IDs, and duplicate JSON keys via `common.unique_keys` (`REJECT_DUPLICATE_KEY`).
3. **Finite positive timings:** Validates `BASELINE_MS`, `CANDIDATE_MS`, and `SPEEDUP` strictly via `common.number(..., positive=True)`, rejecting `NaN`, `Inf`, `-Inf`, `0`, negative, non-numeric, and overflow values (`REJECT_MALFORMED_TIMING`).
4. **Ratio consistency:** Requires `abs(speedup - baseline_ms / candidate_ms) / (baseline_ms / candidate_ms) <= 1e-3` (default `ratio_rtol`); rejects forged/inconsistent `SPEEDUP` (`REJECT_MALFORMED_TIMING`).
5. **Status & bounded timeout override:** Requires exact `exitcode == 0` (`REJECT_BAD_STATUS`) and `timed_out == False` (`REJECT_TIMEOUT`). `run_external_benchmark()` keeps `stdout`/`stderr` separate (never `shell=True`) and kills + reaps timed-out child processes cleanly.
6. **Strict `DONE` framing:** Requires `DONE` strictly as the last non-empty stdout line with zero trailing non-empty output and zero duplicate `DONE` lines (`REJECT_MISSING_DONE`).
7. **Exact oracle authority:** Requires exact canonical `CORRECTNESS: pass` (rejecting `CORRECTNESS: fail` even when timing is valid and faster, rejecting `CORRECTNESS: fail` on stdout even when `CORRECTNESS: pass` appears on stderr, and honoring `native_oracle_passed=False`) (`REJECT_ORACLE_FAIL`).
8. **Authoritative 0-spill scan provenance & mandatory allowlist diff veto:** Never accepts callback self-claimed stdout `SCAN_STATUS: pass` / `SPILL_COUNT: 0` without an authoritative `ikc.offline.scan` report or live scanned artifact whose `sha256` matches independently hashed `expected_candidate_sha256`, whose `profile_id` matches the expected profile (and optional `plan_sha256`), with `status == "pass"`, zero spills across `_SPILL_FIELDS` + `_diagnostic_spills`, and zero `unsupported`/`unknown` coverage fields. Requires explicit non-empty host `modified_files` diff evidence strictly within `allowlisted_files` (rejecting `None`, empty diff, path traversal, and forbidden gate-relaxation env/flags) (`REJECT_GATE_VIOLATION`).
9. **Mandatory per-shape measurements & rare-shape regression veto:** Rejects bare `SHAPE_COVERAGE` name lists lacking actual `SHAPE_RESULT` records (`REJECT_PARTIAL_OUTPUT`). Requires an actual `SHAPE_RESULT` measurement (finite positive `baseline_ms`, `candidate_ms`, consistent `speedup`, and `correctness == "pass"`) for every expected shape and rejects whenever any covered shape regresses below `min_shape_ratio` (default `0.98`, configurable e.g. `1.0`) despite positive weighted aggregate speedup (`REJECT_RARE_SHAPE_REGRESSION`).
10. **Mandatory independently hashed baseline/candidate identity & shape coverage:** Requires valid 64-hex independently hashed `expected_baseline_sha256` AND `expected_candidate_sha256` (rejecting `None`/missing/malformed/mismatched hashes) plus exact `SHAPE_COVERAGE` match against expected preregistered shapes (`REJECT_ARTIFACT_MISMATCH`).
11. **`#746` plan/receipt + sealed candidate/shape identity + `abba-ci` promotion gate:** `evaluate_promotion_gate()` reuses `offline._validate_plan_doc()` and `offline.verify()` -> `timing.cmd_abba_ci()` / `_bucket()`, verifying `plan_sha256`, `baseline_artifact_sha256`, `oracle_id`, `profile_id`, `host_id`, scan provenance, cryptographically sealed `evidence.candidate_sha256` (preventing candidate B substitution with candidate A's receipt), and covered trial shape identities (`REJECT_PLAN_MISMATCH`), classifying slower runs as `REJECT_SLOWER`, A/A noise or underpowered runs as `INCONCLUSIVE_NOISE` / `INCONCLUSIVE_UNDERPOWERED`, and promoting (`PROMOTE_ELIGIBLE`) only when all buckets pass Student-t LCB, bootstrap LCB, and 80%-power A/A calibration.

### Verification Summary

- `python -B arcane/tests/test_ikc_xforge_bridge_662.py -v` (Windows) -> **36/36 PASS**
- `python3 -B arcane/tests/test_ikc_xforge_bridge_662.py -v` (Linux WSL) -> **36/36 PASS**
- `python -B tools/ikc/lint_core.py` -> **0 errors** (`tools/ikc/` core and `ikc/ikc.pyz` untouched)
- `python -B arcane/tests/test_ikc_lints.py` -> **12/12 PASS**
- `python -B -m unittest arcane/tests/test_ikc_phase2d_tooling.py` -> **63/63 PASS**
- `python -B tools/check-doc-links.py results/ikc-662-xforge-bridge-screen.md` -> **0 broken links**

---

## 6. Recommended Next Action

- **Stage 2A (Done):** Keep `tools/ikc/` core and `ikc/ikc.pyz` untouched; CI now runs `test_ikc_xforge_bridge_662.py` on every push/PR via `repository-hygiene.yml`.
- **Stage 2B (Deferred pending explicit owner approval & single-GPU lease):** Only proceed to a bounded single-seam GPU trial if an already-profiled non-active seam justifies evaluating Stage 2C ROI against the native IKC workflow under the Section 4 guardrails.
