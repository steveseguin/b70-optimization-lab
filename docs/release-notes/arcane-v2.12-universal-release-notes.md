# Arcane v2.12-universal Release Notes (Draft)

> **Status: DRAFT** — Dell T2 clean-room Win11 Home R7/R8A (`4/4` engine checks) and R8B zero-Python overlay (`arcane-v2.12-win11-zero-python-overlay-r8b.zip`) are **VERIFIED PASS**; final Linux / additional target bundle SHA-256 sign-off remains `[PENDING_FINAL_SHA]`. Earlier base `d502c7272d` / `f54261f1da` Linux and Wave P0-1..P0-3 receipts are archived in [`arcane-v2.12-universal.md`](arcane-v2.12-universal.md).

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

### Offline `/ui`, 2027 API Conformance & Serve Regressions (`1537421400`, `faee88cc89`, `e877668627`)
- Zero-CDN, fully offline built-in `/ui` served directly from `universal_server.py`.
- 2027 OpenAI / Anthropic / Ollama API conformance upgrades: `HEAD /api/hello`, `POST /v1/messages/count_tokens`, SSE `: ping` keepalives, strict `tool_choice` enforcement, and **`preserve_thinking` defaulting to `True`** across chat-formatting, `/apply-template`, `/v1/messages/count_tokens`, and built-in Qwen4 Jinja templates (while honoring explicit `preserve_thinking=False` via `chat_template_kwargs` or top-level request field).
- Covered by `arcane/tests/test_api_conformance_2027.py`, `arcane/tests/test_preserve_thinking_default.py`, **`1,264/1,264`** `arcane/serve` tests PASS (`e877668627`, Wave F1), and **`13/13`** pure-CPU PRO-KV / KeepL0 / Gumbel reference tests (`arcane/tests/test_pro_kv_keepl0_gumbel_ref.py`).

### `b70d` Security Hardening, Native `--lora`, `b70 doctor --json` v2, `GET /v1/fit` & Dell T2 R8 Fixes (`1537421400`, `f7737b8ace`, `7ebaca8e54`, `e877668627`)
- **`b70d` security hardening:** CSRF / `Origin` / `Content-Type` / CSP protections and `--api-key`-gated `/ui`.
- **Native `--lora` (`#868`):** Repeatable `--lora <path>[:scale]` wired through CLI, planner, and `universal_server.py` (Studio mode rejects `--lora` prior to startup).
- **`b70 doctor --json` v2 & `GET /v1/fit`:** Read-only, bounded (`<= 3 s`) diagnostics covering Linux NEO version, Win11 Arc Pro B70 driver allowlist, `ze_loader.dll` shadowing, `SYCL_UR_USE_LEVEL_ZERO_V2`, Intel `#138123` `2×BMG + iGPU`, WHEA-17 & PCIe ASPM AC, `NEO_CACHE_DIR`, Dell T2 Win11 WDDM commit budget formula (`ceil(1.011*(vram+vmm_reserved_va)+hpc_budget+1000)`), and the AMD OpenCL PAL `3661.0` subgroup-528 canary.
- **`GET /v1/fit` advisories:** Surfaces the Dell T2 R6B `Qwen3.5` `--mode balanced` slowdown (**`2.33×` slower prefill**; `--kv q8_0 --mode lossless` silently forces `balanced` — default `--mode lossless --kv f16` recommended) and filled long-context multi-slot (`4×8K` / `4×32K`) advisories (`cli/b70_cli/doctor.py`).
- **Dell T2 R8A `4/4` fixes (`e877668627`):**
  - `GET /v1/fit` wired directly into `arcane/serve/universal_server.py` (including pure-stdlib fallback when `b70_cli` is absent), validated against `schemas/fit-v1.schema.json`.
  - `tools/gguf_security_preflight.py` `5/5` real HF GGUFs `0`-error preflight (allowing Gemma-4 `../ ../` BPE merges, literal RTL/bidi in `tokens`/`merges`, `prop['type']`/`msg['type']`, and loop-guarded `format_parameters`/`format_argument` macros while preserving strict blocks on SSTI, unguarded recursive macros, bidi in `chat_template`, and spoofed token `248068`).
  - Compact Win11 `b70 doctor --json` v2 (omitting large `ze_loader` export arrays by default in favor of `export_count` + `missing_required_exports` with `--verbose` opt-in, cutting output from `2,748` lines to `355` in R8A / `341` in R8B) + `Microsoft-Windows-WHEA-Logger` `Event[0]:?` parsing.
  - Portable bundle root discovery (`hardware.resolve_selected_universal_engine_root` checking `parents[2]` + `universal_server.resolve_helper_spec` checking overlay `parents[1]/cli`).
- **HTTP `503` hang isolation:** Non-blocking failure reporting when workers stall or saturate.
- Installer fix (`7ebaca8e54`): includes `b70_cli/doctor.py` in `install-b70.sh`.

### IKC v2 MIT-0 Pure C99 SDK, SARIF 2.1.0 & Subgroup-528 Canary (`1537421400`, `2eeb7cc05f`, `faee88cc89`)
- Zero-allocation, vendor-neutral **MIT-0** pure C99 headers (`spec/ikc/reference/ikc_core.h`, `ikc_conformance.h`, `ikc_selftest.c`) paired with **SARIF 2.1.0** + badge JSON/SVG reporting (`tools/ikc/reporting.py`, `ikc/ikc.pyz`).
- Adds the **OpenCL subgroup-528 canary** (`sub_group_reduce_add(1..32)` expected `528.0f`, catching half-wave `136.0f` miscompilation on Windows AMD-APP `3661.0 (PAL,LC)` `gfx1200`).
- Selftest suite passes **`101/101` checks** under C99/C11 (`gcc` `-Wall -Wextra -Werror -pedantic` and MSVC `/W4 /WX`, host-only no-FMA and default configs, including GCC 14 fix in `faee88cc89`).

### 2-Vendor Windows Cross-Vendor Hybrid (`75eadbcb64`, `faee88cc89`, `e877668627`)
- **`75eadbcb64` (`qwen2.5-0.5b-instruct-q8_0.gguf`):** Live Win11 (`ai5090`) **Intel Arc Pro B70 + AMD Radeon RX 9060 XT (`gfx1200`)** pipeline ([`results/hybrid-win11-b70-rx9060xt-ai5090.md`](../../results/hybrid-win11-b70-rx9060xt-ai5090.md)) hit **`198.72 tok/s`** (`5.0322 ms/tok`, `3.14×` vs `63.27 tok/s` baseline) on `20/4`, `ctx=64`, **`24/24` exact parity** (`rel_L2=5.58e-7`, `lm_host=24/24`), via `borrowed_queue` single-queue lending (eliminating the `10.5×` 2-queue PAL cliff), pure OpenCL 1.2 wave32 LDS reduction, and lazy-grow scratch.
- **`faee88cc89` (Wave E1 — `Qwen3-8B-Q4_K_M`):** Win11 B70 + AMD RX 9060 XT reached **`38.95 tok/s`** (`25.6722 ms/tok`, Hybrid B-GPU-2L `B70[0,34)+AMD[34,36)+AMD lm_head`, `ctx=128`, **`1.08×` faster than single-GPU B70 `36.14 tok/s`**; [`results/hybrid-win11-qwen3-8b-q4km-b70-rx9060xt.md`](../../results/hybrid-win11-qwen3-8b-q4km-b70-rx9060xt.md)):
  - Diagnosed and fixed AMD PAL `<128 MiB` silent PCIe/host-read spill (`1.8 GB/s` at `64–112 MiB` vs `218.0–259.2 GB/s` at `>=128 MiB`, `267 GB/s` on `lm_head` in `34/2`, `259 GB/s` in `35/1`) via a single pure OpenCL 1.2 `>=128 MiB` `clCreateSubBuffer` `weight_arena` + wave32 LDS `Q4_K` (`q4_k_row_lane32`, `271.2 GB/s`) / `Q6_K` (`q6_k_row_lane32`, `294.2 GB/s`).
  - **`32/32` exact parity** vs single-stage B70 (`24/24` with `rel_L2=2.209e-7` on `35/1`; `32/32` at `s=32`); `qwen2.5-0.5b-instruct-q8_0` (`20/4 ctx=64`) reached **`210.73 tok/s`** and **`30.7×` faster stage-1 prefill** (`71.79 → 2.34 ms`).
- **`e877668627` (Wave F2 — `Qwen3-30B-A3B-Q4_K_M` MoE):** Win11 B70 + AMD RX 9060 XT on `17.28 GiB` MoE (`48L`, `128` experts, `top_k=8`) hit **`26.35 tok/s`** (`46/2 ctx=64 s=24`; `1.020×` vs solo B70 `25.84 tok/s`, and `26.28 tok/s` **`1.023×`** vs solo B70 `25.69 tok/s` at `ctx=64 s=32`; [`results/hybrid-win11-qwen3-30b-a3b-q4km-b70-rx9060xt.md`](../../results/hybrid-win11-qwen3-30b-a3b-q4km-b70-rx9060xt.md)):
  - Collapsed **`40 → 2` fused OpenCL 1.2 wave32 LDS MoE kernels per layer** (`ikc_real_moe_gu_swiglu_q4_k` `242 GB/s` / `58.56 us`, `ikc_real_moe_down_all_q6_k` `231 GB/s` / `44.72 us`) + multi-WG `float4` router (`ikc_real_moe_router_logits_f32`) / 64-lane LDS top-k (`ikc_real_moe_topk_from_logits`), cutting marginal AMD MoE layer cost from `1.398` to **`0.493 ms/layer`** (**`2.84×` faster**, and **`1.52×` faster/layer than B70's `0.75 ms/layer`**).
  - **`32/32` exact parity** vs single-stage B70 (`46/2 ctx=128 s=32`, **`rel_L2=1.980e-6`**, `lm_head_host=32/32`).

### Zero-Python Win11 Portable ZIP & Overlay, Security Tooling, Schemas & Fast CPU CI (`f7737b8ace`, `2eeb7cc05f`, `faee88cc89`, `e877668627`)
- **Zero-Python Win11 portable ZIP & Dell T2 R7/R8A/R8B clean-room verification:** Ships `arcane-serve.cmd` with optional official embeddable Python 3.12.10 support (`arcane/scripts/make_windows_release.ps1`, `arcane/tests/test_win_embed_python_bundle.py`), verified under bare `PATH` without oneAPI or a preinstalled system Python:
  - **Dell T2 R7/R8A clean-room Win11 Home (`4/4` engine checks):** Unsloth 26B `Q5_1` `81.45 tok/s` (`260/260`), Bartowski 26B slot-3 fixed (`260/260`), Ajax-9B `82.92 tok/s` + `13 ms` vision, `0` new WHEA-17 events (`11,802` is cumulative across prior testing; R6 alone = `6,837`); earlier R8A overlay `/ui=200` + E4B chat `11.45 ms`.
  - **Dell T2 R8B zero-Python overlay ZIP (`arcane-v2.12-win11-zero-python-overlay-r8b.zip`, `11,805,415` B, SHA-256 `3f33851d87045118fc67605f34a554ad49b5cbdffb0e83ea55c6ab2acb0adb2f`) — VERIFIED PASS:** `100%` green in `11 s` on bare-PATH Win11 Home + B70 (`where python = NOT FOUND`, `64/64` SHA256SUMS ok): `b70 doctor --json` `341` lines, `b70_count=1`, `sycl_ok=True`, `l0_ok=True` (`DriverStore ze_intel_gpu64.dll`), `ze_loader_conflict=pass`, `whea_17_cold_ramp=fail` (caught `20` real `Microsoft-Windows-WHEA-Logger` ID17 events), `aspm_ac=warn (0x2)`, `wddm_commit_budget=fail (18770 < 35153 MiB)`; `gguf_security_preflight.py` (`qwen2.5-0.5b` & `mmproj-Agent-Venus`) both `rc=0 ok=True err=0 warn=0`; live `arcane-serve.cmd`: `/ui=200 (17481 B)`, `/v1/models=200`, `HEAD /api/hello=200`, `GET /v1/fit?model_gb=16&slots=4&ctx=32768&kv=f16=200` (`no_fit`, `35929 MiB` commit, `r6-v2` formula), `POST /v1/chat/completions=200`.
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
| Win11 `bmg_g21` (x86_64) | `arcane-v2.12-universal-bmg_g21-win64-x86_64.zip` | `99,082,431` (`94.5 MiB`) | `60806485b00b90a648d1eb899149076eaf38b395883db56fd8b0baeb1381e79d` | Bare-PATH verified `25/25` SHA-256 (incl. `arcane-serve.cmd` + `9/9` serve modules); Dell T2 R7/R8A clean-room Win11 Home verified (`4/4` engine checks) |
| Win11 Zero-Python R8B Overlay (x86_64) | `arcane-v2.12-win11-zero-python-overlay-r8b.zip` | `11,805,415` (`11.3 MiB`) | `3f33851d87045118fc67605f34a554ad49b5cbdffb0e83ea55c6ab2acb0adb2f` | **VERIFIED PASS** on bare-PATH Win11 Home + B70 (`where python = NOT FOUND`, `64/64` SHA256SUMS, `11 s` end-to-end) |
| Win11 `xelpg` / additional targets | `arcane-v2.12-universal-xelpg-win64-x86_64.zip` | `[PENDING_FINAL_SHA]` | `[PENDING_FINAL_SHA]` | `[PENDING_FINAL_SHA]` |
| Linux `bmg_g31` (Ubuntu 24.04, x86_64) | `arcane-v2.12-universal-bmg_g31-ubuntu2404-x86_64.tar.gz` | `[PENDING_FINAL_SHA]` | `[PENDING_FINAL_SHA]` | Final post-E3 bundle pending (`d502c7272d` / `f54261f1da` tarballs documented in [`arcane-v2.12-universal.md`](arcane-v2.12-universal.md)) |
| Linux `bmg_g21` (Ubuntu 24.04, x86_64) | `arcane-v2.12-universal-bmg_g21-ubuntu2404-x86_64.tar.gz` | `[PENDING_FINAL_SHA]` | `[PENDING_FINAL_SHA]` | Final post-E3 bundle pending (`f54261f1da` tarball documented in [`arcane-v2.12-universal.md`](arcane-v2.12-universal.md)) |

---

## 3. Honest Caveats

- **Unsigned Windows binaries:** Windows executables and DLLs in the portable ZIPs are not Authenticode-signed; Windows SmartScreen or corporate application-control policies may prompt on first run. Always verify archive SHA-256 digests above before running.
- **Wide MTP `B=12` gating recommendation:** While Gemma-4 Wide MTP boosts 1-slot decode on a 12-slot server (`145.39` vs `76.17 tok/s`), saturated `B=12` throughput regresses (`148.20` vs `284.44 tok/s`). Gate `WM` to `B <= 3..4` (or set `B70_GEMMA4_WIDE_MTP=0`) for high-concurrency workloads until adaptive gating lands.
- **Draft release status:** This document is a draft pending final SHA-256 sign-off (`[PENDING_FINAL_SHA]`) for Linux and `xelpg` platform bundles. Dell T2 clean-room Win11 Home R7/R8A (`4/4` engine checks) and R8B zero-Python overlay (`arcane-v2.12-win11-zero-python-overlay-r8b.zip`) verification are complete (**VERIFIED PASS**). Note that Dell T2's `11,802` WHEA-17 count is cumulative across prior test runs (`6,837` in R6 alone; `0` new WHEA-17 events in R7/R8A).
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
- [`results/hybrid-win11-qwen3-8b-q4km-b70-rx9060xt.md`](../../results/hybrid-win11-qwen3-8b-q4km-b70-rx9060xt.md)
- [`results/hybrid-win11-qwen3-30b-a3b-q4km-b70-rx9060xt.md`](../../results/hybrid-win11-qwen3-30b-a3b-q4km-b70-rx9060xt.md)
- [`docs/release-notes/arcane-v2.12-universal.md`](arcane-v2.12-universal.md)
