# Arcane v2.12-universal Release Notes (Draft)

> **Status: DRAFT** — pending Dell T2 R7 clean-room verification (`[PENDING_R7_VERIFICATION]`) for the freshly built Win11 `bmg_g21` ZIP and final Linux / additional target bundle SHA-256 sign-off (`[PENDING_FINAL_SHA]`). Earlier base `d502c7272d` / `f54261f1da` Linux and Wave P0-1..P0-3 receipts are archived in [`arcane-v2.12-universal.md`](arcane-v2.12-universal.md).

**Target release line:** `Arcane v2.12-universal` (highlights landed on `main` since `v2.11-universal`)  
**Platforms:** Windows 11 x86_64 (`bmg_g31`, `bmg_g21`, cross-vendor OpenCL hybrid) and Ubuntu 24.04 x86_64 (`bmg_g31`, `bmg_g21`)

---

## 1. Highlights Landed Since `v2.11-universal`

### Gemma-4 26B Long-Context Serving & Multi-Slot Prefill (`WCB`)
- **Win11 Intel Arc Pro B70 `12×4K` circular SWA ring + `WCB` burst** ([P0-2 WCB](../../results/win11-b70-p0-2-wcb-ai5090.md), [P0-3 final](../../results/win11-b70-p0-3-final-ai5090.md)):
  - Circular SWA ring (`25` SWA layers, `W=1024`, `1,280` ring rows/slot) cuts static SWA KV by **3.42 GiB** (`3,670,999,040 B`), enabling `12×4K` on a single 32 GiB B70 without OOM ([P0-1](../../results/win11-b70-p0-1-swa-ring-ai5090.md)).
  - `WCB ON` short-burst aggregate decode hits **293.71 tok/s** (`+33.2%` vs `WC` `220.47 tok/s`), TTFT p50/max **0.5296 / 0.5312 s** (`0.530 / 0.531 s`, `1.22×` staircase spread vs `3.76×`), **52/52** quality, **12/12** FULL-4K exact reply parity (`43,958` unique tokens, `28.147 GiB` peak).
  - With P0-3 `--draft` (`mtp-gemma-4-26B-A4B-it.gguf`, `461.8 MB`, `k=4`): `12×4K --draft` burst hits **293.32 tok/s** (TTFT `0.5264 / 0.528 s`, **52/52** quality, **12/12** exact parity vs HP-7 `WC`, **28.583 GiB** (`28.58 GiB`) peak B70 VRAM).

### Gemma-4 Multi-Slot Batched MTP (`Wide MTP`, `e9ae80187f`)
- Extends Gemma-4 MTP from single-active-slot drafting to concurrent multi-slot batched drafting & verification (`WM`, `slots > 1`, linear and circular SWA rings) with `0` spill/private/thread-buffer regressions and `3,256` Card-0 GPU parity cases (`0` bit diffs; `61,872` CPU/ASan/UBSan checks) ([`results/gemma4-wide-mtp-steve-b70s.md`](../../results/gemma4-wide-mtp-steve-b70s.md)).
- Reported live hardware check on 12-slot server: **`145.39 tok/s` (`+90.9%` vs `76.17 tok/s`) at 1-slot**; however, at **`B=12` saturated concurrency** throughput drops to **`148.20` vs `284.44 tok/s`** without gating (recommend gating `WM` to **`B <= 3..4`**; `B70_GEMMA4_WIDE_MTP=0` disables cleanly). *(Note: `steve-b70s` did not pull 26B+MTP weights locally due to disk floor; keep the live `B=1`/`B=12` figures distinct from the Card-0 kernel receipt.)*

### Offline `/ui` & 2027 API Conformance (`1537421400`)
- Zero-CDN, fully offline built-in `/ui` served directly from `universal_server.py`.
- 2027 OpenAI / Anthropic / Ollama API conformance upgrades: `HEAD /api/hello`, `POST /v1/messages/count_tokens`, SSE `: ping` keepalives, strict `tool_choice` enforcement, and **`preserve_thinking` defaulting to `True`** across chat-formatting, `/apply-template`, `/v1/messages/count_tokens`, and built-in Qwen4 Jinja templates (while honoring explicit `preserve_thinking=False` via `chat_template_kwargs` or top-level request field).
- Covered by `arcane/tests/test_api_conformance_2027.py` and `arcane/tests/test_preserve_thinking_default.py`.

### `b70d` Security Hardening, Native `--lora`, `b70 doctor --json` v2 & `GET /v1/fit` (`1537421400`, `f7737b8ace`, `7ebaca8e54`)
- **`b70d` security hardening:** CSRF / `Origin` / `Content-Type` / CSP protections and `--api-key`-gated `/ui`.
- **Native `--lora` (`#868`):** Repeatable `--lora <path>[:scale]` wired through CLI, planner, and `universal_server.py` (Studio mode rejects `--lora` prior to startup).
- **`b70 doctor --json` v2 & `GET /v1/fit`:** Read-only, bounded (`<= 3 s`) diagnostics covering Linux NEO version, Win11 Arc Pro B70 driver allowlist, `ze_loader.dll` shadowing, `SYCL_UR_USE_LEVEL_ZERO_V2`, Intel `#138123` `2×BMG + iGPU`, WHEA-17 & PCIe ASPM AC, `NEO_CACHE_DIR`, Dell T2 Win11 WDDM commit budget formula (`ceil(1.011*(vram+vmm_reserved_va)+hpc_budget+1000)`), and the AMD OpenCL PAL `3661.0` subgroup-528 canary.
- **`GET /v1/fit` advisories:** Surfaces the Dell T2 R6B `Qwen3.5` `--mode balanced` slowdown (**`2.33×` slower prefill**; `--kv q8_0 --mode lossless` silently forces `balanced` — default `--mode lossless --kv f16` recommended) and filled long-context multi-slot (`4×8K` / `4×32K`) advisories (`cli/b70_cli/doctor.py`).
- **HTTP `503` hang isolation:** Non-blocking failure reporting when workers stall or saturate.
- Installer fix (`7ebaca8e54`): includes `b70_cli/doctor.py` in `install-b70.sh`.

### IKC v2 MIT-0 Pure C99 SDK, SARIF 2.1.0 & Subgroup-528 Canary (`1537421400`, `2eeb7cc05f`)
- Zero-allocation, vendor-neutral **MIT-0** pure C99 headers (`spec/ikc/reference/ikc_core.h`, `ikc_conformance.h`, `ikc_selftest.c`) paired with **SARIF 2.1.0** + badge JSON/SVG reporting (`tools/ikc/reporting.py`, `ikc/ikc.pyz`).
- Adds the **OpenCL subgroup-528 canary** (`sub_group_reduce_add(1..32)` expected `528.0f`, catching half-wave `136.0f` miscompilation on Windows AMD-APP `3661.0 (PAL,LC)` `gfx1200`).
- Selftest suite passes **`101/101` checks** under C99/C11 (`gcc` `-Wall -Wextra -Werror -pedantic` and MSVC `/W4 /WX`, host-only no-FMA and default configs).

### 2-Vendor Windows Cross-Vendor Hybrid (`75eadbcb64`)
- Live Win11 (`ai5090`) **Intel Arc Pro B70 + AMD Radeon RX 9060 XT (`gfx1200`)** pipeline on `qwen2.5-0.5b-instruct-q8_0.gguf` ([`results/hybrid-win11-b70-rx9060xt-ai5090.md`](../../results/hybrid-win11-b70-rx9060xt-ai5090.md)):
  - **`198.72 tok/s`** (`5.0322 ms/tok`, `3.14×` vs `63.27 tok/s` baseline) on `20/4`, `ctx=64`, **`24/24` exact parity** (`rel_L2=5.58e-7`, `lm_host=24/24`).
  - **`12.3×` AMD stage-1 fast path** (`9.0416 → 0.7350 ms`) and **`4.1×` AMD `lm_head`** (`2.9736 → 0.7254 ms`) via `borrowed_queue` single-queue lending (eliminating the `10.5×` 2-queue PAL cliff), pure OpenCL 1.2 **wave32 LDS reduction** (avoiding broken `cl_khr_subgroups` `136 vs 528`), and **lazy-grow scratch** (avoiding the `~64.8 MiB` PAL fast-pool cliff).

### Zero-Python Win11 Portable ZIP, Security Tooling, Schemas & Fast CPU CI (`f7737b8ace`, `2eeb7cc05f`)
- **Zero-Python Win11 portable ZIP:** Ships `arcane-serve.cmd` with optional official embeddable Python 3.12.10 support (`arcane/scripts/make_windows_release.ps1`, `arcane/tests/test_win_embed_python_bundle.py`), verified under bare `PATH` without oneAPI or a preinstalled system Python.
- **Zero-PII `contrib_kit`** (`tools/contrib_kit.sh`, `tools/contrib_kit.ps1`) for sanitized community diagnostic bundles.
- **Pure-Python GGUF & Jinja AST security preflight** (`tools/gguf_security_preflight.py`, zero pip deps).
- **Xe2 pack & SPIR-V auditor** (`tools/audit_xe2_pack.py`).
- **Draft 2020-12 JSON Schemas** (`schemas/doctor-v2`, `fit-v1`, `catalog-v2`, `release-receipts-v1`, `gguf-preflight-v1`) + stdlib validator (`tools/validate_schemas.py`).
- **`<3 m` Fast CPU CI** (`.github/workflows/fast-cpu-ci.yml`) running IKC lint/selftest, Xe2 auditor, `contrib_kit` zero-PII self-test, Draft 2020-12 schema validation, and pure-CPU unit suites.

---

## 2. Release Artifacts & Verification Status

| Platform / Target | Artifact | Size (bytes / MiB) | SHA-256 | Verification Status |
| --- | --- | ---: | --- | --- |
| Win11 `bmg_g31` (x86_64) | `arcane-v2.12-universal-bmg_g31-win64-x86_64.zip` | `99,116,777` (`94.5 MiB`) | `4f4a574221ca3793e802ef6f7e2cfc08cb31ff67e03542868c98c903806607e4` | Clean-room verified `24/24` SHA-256 on Win11 Home Dell T2 |
| Win11 `bmg_g21` (x86_64) | `arcane-v2.12-universal-bmg_g21-win64-x86_64.zip` | `99,082,431` (`94.5 MiB`) | `60806485b00b90a648d1eb899149076eaf38b395883db56fd8b0baeb1381e79d` | Bare-PATH verified `25/25` SHA-256 (incl. `arcane-serve.cmd` + `9/9` serve modules); Dell T2 R7 clean-room check: `[PENDING_R7_VERIFICATION]` |
| Win11 `xelpg` / additional targets | `arcane-v2.12-universal-xelpg-win64-x86_64.zip` | `[PENDING_FINAL_SHA]` | `[PENDING_FINAL_SHA]` | `[PENDING_FINAL_SHA]` |
| Linux `bmg_g31` (Ubuntu 24.04, x86_64) | `arcane-v2.12-universal-bmg_g31-ubuntu2404-x86_64.tar.gz` | `[PENDING_FINAL_SHA]` | `[PENDING_FINAL_SHA]` | Final post-E3 bundle pending (`d502c7272d` / `f54261f1da` tarballs documented in [`arcane-v2.12-universal.md`](arcane-v2.12-universal.md)) |
| Linux `bmg_g21` (Ubuntu 24.04, x86_64) | `arcane-v2.12-universal-bmg_g21-ubuntu2404-x86_64.tar.gz` | `[PENDING_FINAL_SHA]` | `[PENDING_FINAL_SHA]` | Final post-E3 bundle pending (`f54261f1da` tarball documented in [`arcane-v2.12-universal.md`](arcane-v2.12-universal.md)) |

---

## 3. Honest Caveats

- **Unsigned Windows binaries:** Windows executables and DLLs in the portable ZIPs are not Authenticode-signed; Windows SmartScreen or corporate application-control policies may prompt on first run. Always verify archive SHA-256 digests above before running.
- **Wide MTP `B=12` gating recommendation:** While Gemma-4 Wide MTP boosts 1-slot decode on a 12-slot server (`145.39` vs `76.17 tok/s`), saturated `B=12` throughput regresses (`148.20` vs `284.44 tok/s`). Gate `WM` to `B <= 3..4` (or set `B70_GEMMA4_WIDE_MTP=0`) for high-concurrency workloads until adaptive gating lands.
- **Draft release status:** This document is a draft pending Dell T2 R7 clean-room verification (`[PENDING_R7_VERIFICATION]`) of `arcane-v2.12-universal-bmg_g21-win64-x86_64.zip` and final SHA-256 sign-off (`[PENDING_FINAL_SHA]`) for Linux and additional platform bundles.
- **`Qwen3.5` `--mode balanced` & multi-slot advisories:** `GET /v1/fit` flags `qwen35` `--mode balanced` (and `--kv q8_0 --mode lossless`, which forces `balanced`) due to the `2.33×` prefill regression, as well as filled `4×8K`/`4×32K` multi-slot runs; prefer `--mode lossless --kv f16` on `qwen35`.
- **Win32 HIP plugin not built on `ai5090`:** `ikc_hip_plugin.dll` was not compiled in the Win11 hybrid validation because no HIP/ROCm compiler SDK was installed on that host (OpenCL and CUDA `sm_75` DLLs built cleanly with `0` spills).
- **Compressed KV & scope limits:** Multi-slot Gemma-4 `12×4K` receipts used compressed `Q8_0` KV unless stated otherwise, and Gemma-4-26B vision on TurinD8 remained skipped for lack of a 26B `mmproj` (see [`arcane-v2.12-universal.md`](arcane-v2.12-universal.md)).

---

## 4. Receipt Index

- [`results/win11-b70-p0-1-swa-ring-ai5090.md`](../../results/win11-b70-p0-1-swa-ring-ai5090.md)
- [`results/win11-b70-p0-2-wcb-ai5090.md`](../../results/win11-b70-p0-2-wcb-ai5090.md)
- [`results/win11-b70-p0-3-final-ai5090.md`](../../results/win11-b70-p0-3-final-ai5090.md)
- [`results/gemma4-wide-mtp-steve-b70s.md`](../../results/gemma4-wide-mtp-steve-b70s.md)
- [`results/hybrid-win11-b70-rx9060xt-ai5090.md`](../../results/hybrid-win11-b70-rx9060xt-ai5090.md)
- [`docs/release-notes/arcane-v2.12-universal.md`](arcane-v2.12-universal.md)
