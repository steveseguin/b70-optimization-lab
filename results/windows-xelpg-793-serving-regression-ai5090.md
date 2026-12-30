# Live Windows 11 Xe-LPG `#793` Serving Regression Check (`AI-5090`)

- **Date (UTC):** `2026-12-30T15:05:52Z`
- **Issue:** `#793` — Hardware-exclusive live Windows 11 regression check of post-Wave-CA `../arcane/serve/universal_server.py` against real `arcane.exe` (`B70_XE_LPG`) serving `gemma-4-E4B-it-Q8_0.gguf` (`--slots 1 --ctx 4096`), verifying single-slot greedy, seeded non-greedy repeatability, streaming SSE, `/health` `client_capabilities`, zero worker resets, zero orphans, and zero new Windows GPU/WHEA/Display faults.
- **Machine-Readable Receipt:** [`windows-xelpg-793-serving-regression-ai5090.json`](windows-xelpg-793-serving-regression-ai5090.json)
- **Result:** **`PASS`** (`worker_resets = 0`, `orphans_after = 0`, `TOTAL_NEW_GPU_FAULTS = 0`).

---

## 1. Environment & Binary Provenance

| Property | Exact Observed Value |
| --- | --- |
| **Host / OS** | `AI-5090` · Intel Core Ultra 7 265K · Windows 11 Pro 25H2 `26200.7840` x64 |
| **GPU / Driver** | Intel Graphics Xe-LPG (`8086:7D67`, 64 CUs, `pci_bdf=0000:00:02.0`), driver `32.0.101.9261`, `ONEAPI_DEVICE_SELECTOR=level_zero:0` |
| **Engine Binary** | `arcane/build/windows-xe-lpg/arcane.exe` (`23,316,480 B`, SHA-256 `642e07c3621993a1112c4955d206eb39f555441988e9ad5e9c764eb00d0eb3be`) |
| **Model Checkpoint** | `gemma-4-E4B-it-Q8_0.gguf` (`8,192,951,456 B`, SHA-256 `a2232a649523c36bf530f1dc3614eb8c800645c4227390381c8b05d4d6eee05a`) |
| **Server Launch** | `python -B arcane/serve/universal_server.py --engine-bin arcane/build/windows-xe-lpg/arcane.exe --model <gemma-4-E4B-it-Q8_0.gguf> --host 127.0.0.1 --port <ephemeral> --slots 1 --ctx 4096` |
| **Startup to `/health` Ready** | `4,096.7 ms` (`status=ready`, `arch=gemma4`, `total_slots=1`, `mode=lossless`, `kv=f16`, `VRAM=5.07 GiB`) |

---

## 2. Live HTTP Serving Checks

| Check | HTTP Status | Elapsed (ms) | Observed Details | Result |
| --- | :---: | ---: | --- | :---: |
| **`/health` `client_capabilities`** | `200` | — | `chat=true`, **`sampling=true`**, **`json_schema=false`** *(honestly reflects native Xe-LPG `@@CAP json_schema=0` on `gemma4`; `sampling=1`, `wide_sampling=0`, `cancel=1`, `host_cache=1`)* | **PASS** |
| **Greedy (`T=0.0`, non-streaming)** | `200` | `1,332.7` | `finish_reason=stop`, `prompt=22 / completion=6`, output: `"Two plus two equals four."`, `X-Arcane-Warning: null` | **PASS** |
| **Seeded Non-Greedy Repeat 1 (`T=0.6, top_p=0.95, seed=42`, cold)** | `200` | `1,919.9` | `cached_tokens=0`, `completion=10`, output: `"Crimson Beacon, Ares Spire, Dust Sentinel"`, `X-Arcane-Warning: null` | **PASS** |
| **Seeded Non-Greedy Repeat 2 (`T=0.6, top_p=0.95, seed=42`, warm)** | `200` | `1,398.5` | `cached_tokens=23`, `completion=10`, output: `"Crimson Beacon, Ares Spire, Dust Sentinel"` (**exact match with Repeat 1!**) | **PASS** |
| **Non-Greedy Stochasticity Control (`seed=99`)** | `200` | `1,548.1` | Output: `"Crimson Beacon, Solitude Spire, Ares Lantern"` (`differs_from_seed_42 = true`, confirming real seeded sampling!) | **PASS** |
| **Streaming SSE (`T=0.6, top_p=0.95, seed=42, stream=true`)** | `200` | `1,386.2` | `Content-Type: text/event-stream`, `11` chunks + `data: [DONE]`, exact match with non-streaming `seed=42` output | **PASS** |
| **Unavailable `json_schema=0` Fail-Closed Check** | `400` | `14.3` | `response_format={"type":"json_object"}` cleanly rejected (`error.code="unsupported_input"`), `0` worker resets | **PASS** |
| **Final `/health` & Teardown** | `200` | — | `status=ready`, **`worker_resets=0`**, `worker_restarts=0`, `http_500=0`, `http_502_503=0`, **`orphans_after=0`** | **PASS** |

---

## 3. Windows Event Log / GPU Fault Accounting

| Windows Event Counter | Before | After | New Events |
| --- | ---: | ---: | ---: |
| `Microsoft-Windows-WHEA-Logger` (System) | `2` | `2` | **`0`** |
| `Display` Warning/Error (System, Level 2–3) | `0` | `0` | **`0`** |
| Display TDR (`Event ID 4101`, System) | `0` | `0` | **`0`** |
| Application Crash (`Event ID 1000`, `arcane.exe`) | `0` | `0` | **`0`** |
| **`TOTAL_NEW_GPU_FAULTS`** | — | — | **`0`** |
