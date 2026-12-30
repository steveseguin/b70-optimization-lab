# Live Windows 11 Xe-LPG `#742` Interactive Prefill Chunk & Cancellation Qualification (`AI-5090`)

- **Date (UTC):** `2026-12-30T15:34:33Z`
- **Issue:** `#742` — Hardware-exclusive live Windows 11 Intel Xe-LPG (`AI-5090`, Intel Core Ultra 7 265K iGPU `8086:7D67`, 64 CUs) qualification of lossless single-slot interactive prefill chunk sizes (`B70_PREFILL_CHUNK` across `256, 512, 128, 64, 32`), greedy continuation token-ID parity, mid-prefill wire & HTTP client abort/cancel recovery latency, and Windows GPU/process hygiene.
- **Machine-Readable Receipt:** [`windows-xelpg-742-prefill-chunk-ai5090.json`](windows-xelpg-742-prefill-chunk-ai5090.json)
- **Overall Verdict:** **`PASS`** — **5/5 chunk sizes** achieved **100% exact greedy token-ID parity (`SHA-256: 9670d7846dc4ab7dcce32fbbe27aec4d38e732c80aa17e554be81c08dcfa74b7`)**, **100% HTTP greedy text parity**, **100% mid-prefill wire cancel (15/15 trials)**, **100% mid-prefill HTTP client abort → follow-up HTTP `200` on the SAME `arcane.exe` PID**, **`worker_resets = 0`**, **`orphans_after = 0`**, and **`TOTAL_NEW_GPU_FAULTS = 0`**.

---

## 1. Environment, Control Mechanism & Hardware Findings

| Property | Exact Observed Value |
| --- | --- |
| **Host / OS** | `AI-5090` · Intel Core Ultra 7 265K · Windows 11 Pro 25H2 `26200.7840` x64 |
| **GPU / Driver** | Intel Graphics Xe-LPG (`8086:7D67`, 64 CUs, `pci_bdf=0000:00:02.0`), driver `32.0.101.9261`, `ONEAPI_DEVICE_SELECTOR=level_zero:0` |
| **Engine Binary** | `arcane/build/windows-xe-lpg/arcane.exe` (`23,316,480 B`, SHA-256 `642e07c3621993a1112c4955d206eb39f555441988e9ad5e9c764eb00d0eb3be`) |
| **Model Checkpoint** | `gemma-4-E4B-it-Q8_0.gguf` (`8,192,951,456 B`, SHA-256 `a2232a649523c36bf530f1dc3614eb8c800645c4227390381c8b05d4d6eee05a`) |
| **Serving Config** | `--kv f16 --mode lossless --slots 1 --ctx 4096`, `B70_HOST_CACHE=0`, `B70_HOST_CACHE_MB=0` |
| **Prefill Chunk Control** | `B70_PREFILL_CHUNK=<N>` environment variable *(Note: `universal_server.py` has no `--prefill-chunk` CLI flag; `gemma4_graph.hpp` `MAX_PREFILL_CHUNK=256` clamps values `>256`, empirically confirmed by `chunk=512` matching `chunk=256`)* |
| **Prompt** | Deterministic `P=2049` tokens (`SHA-256: 06875edc7202ee5c646e01ea687338086afd4275362bcf1f3bae8648792e809b`). `P=4096` was omitted from the 5-chunk sweep because `P=2049` already takes `~38.8 s` (`52.8 tok/s`) on 64-CU Xe-LPG (`P=4097` is exercised in [`windows-xelpg-568-prefill-timeout-ai5090.md`](windows-xelpg-568-prefill-timeout-ai5090.md)). |

### Headline Windows 11 Xe-LPG Recommendation
- On the 64-CU Xe-LPG iGPU, default `B70_PREFILL_CHUNK=256` incurs a **`~4.3 s`** single-chunk compute quantum (`wire cancel p50 = 2,722.95 ms`, HTTP mid-prefill abort → follow-up HTTP 200 **`7,408.15 ms`**).
- Setting opt-in **`B70_PREFILL_CHUNK=32`** for interactive Windows 11 Desktop/Studio turns cuts mid-prefill wire cancel latency by **`12.6×`** (**`216.78 ms` p50**, `220.02 ms` max) and HTTP abort → follow-up HTTP 200 by **`6.3×`** (**`1,166.77 ms`**, including the follow-up generation itself) at only **`+4.45%`** cold prefill wall-time overhead (`50.59` vs `52.84 tok/s`), with **100% bit-exact lossless token-ID parity**.
- **`B70_PREFILL_CHUNK=64`** is a strong middle ground: **`6.2×`** faster wire cancel (`436.94 ms` p50) and **`3.9×`** faster HTTP abort recovery (`1,920.77 ms`) for just **`+2.19%`** wire / **`+1.42%`** HTTP TTFT overhead.
- The user-facing **`60.0 ms`** cancel target is preserved honestly (not loosened); at `~51–53 tok/s` on 64-CU Xe-LPG, even `chunk=32` has an estimated compute floor `T_chunk ≈ 623 ms`, so sub-60 ms prefill cancellation on this iGPU requires either smaller chunks (`<= 4`) or faster prefill kernels.

---

## 2. Native `EngineWorker` (`KP` + `G2`) Exact Token-ID Parity & Wire Cancel (`P=2049`, Lossless FP16 KV)

| Requested `B70_PREFILL_CHUNK` | Effective Chunk | Cold Prefill (ms) | Prefill (tok/s) | Overhead vs 256 | Est. `T_chunk` (ms) | Wire Cancel p50 (ms) | Wire Cancel max (ms) | Mid-Prefill Cancel OK | Exact ID Parity vs 256 (29 IDs) | Post-Cancel Follow-up OK |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| **`256`** *(control)* | `256` | `38,776.22` | `52.84` | `0.00%` | `4,308.47` | `2,722.95` | `3,445.93` | `3/3` | **YES** | **YES** |
| **`512`** *(clamped)* | `256` | `38,763.23` | `52.86` | `-0.03%` | `4,307.03` | `2,714.33` | `3,443.30` | `3/3` | **YES** | **YES** |
| **`128`** | `128` | `38,930.05` | `52.63` | `+0.40%` | `2,290.00` | `1,083.07` | `1,258.59` | `3/3` | **YES** | **YES** |
| **`64`** | `64` | `39,624.01` | `51.71` | `+2.19%` | `1,200.73` | `436.94` | `477.71` | `3/3` | **YES** | **YES** |
| **`32`** | `32` | `40,501.66` | `50.59` | `+4.45%` | `623.10` | **`216.78`** | **`220.02`** | `3/3` | **YES** | **YES** |

- **Exact Greedy Continuation Token IDs (identical across all 5 chunk sizes, 29 tokens through EOS):**
  `[818, 1458, 563, 13761, 12567, 17934, 4981, 607, 20433, 11775, 193527, 3418, 16333, 25583, 236764, 64745, 99161, 24968, 236764, 532, 179555, 18224, 236772, 3947, 2307, 236772, 2394, 126209, 236761]`
- **Completion IDs SHA-256:** `9670d7846dc4ab7dcce32fbbe27aec4d38e732c80aa17e554be81c08dcfa74b7`

---

## 3. Live `universal_server.py` HTTP Cold Prefill & Mid-Prefill Client Abort Recovery (`P=2049`)

Each row launches a fresh live Windows 11 `universal_server.py` + `arcane.exe` (`--slots 1 --ctx 4096 --kv f16 --mode lossless`), runs a cold `P=2049` streaming SSE completion (`cached_tokens=0`), then sends a second cold `P=2049` request, abruptly closes the TCP socket (`SO_LINGER=0` RST) `350 ms` into prefill, and immediately sends a short follow-up HTTP request (`"what is 2 + 2?"`) on the same server.

| Requested Chunk | Effective Chunk | HTTP Cold `P=2049` TTFT (ms) | TTFT Overhead vs 256 | HTTP Text Parity vs 256 | Abort → Follow-up HTTP `200` (ms) | Same `arcane.exe` PID | `worker_resets` |
| ---: | ---: | ---: | ---: | :---: | ---: | :---: | ---: |
| **`256`** | `256` | `38,770.54` | `0.00%` | **YES** | `7,408.15` | **YES** (`29928`) | `0` |
| **`512`** | `256` | `38,797.60` | `+0.07%` | **YES** | `7,381.19` | **YES** (`32200`) | `0` |
| **`128`** | `128` | `38,982.17` | `+0.55%` | **YES** | `3,563.93` | **YES** (`21936`) | `0` |
| **`64`** | `64` | `39,321.96` | `+1.42%` | **YES** | `1,920.77` | **YES** (`25408`) | `0` |
| **`32`** | `32` | `40,439.69` | `+4.31%` | **YES** | **`1,166.77`** | **YES** (`22196`) | `0` |

- **HTTP Cold `P=2049` Greedy Text SHA-256 (all 5 chunks identical):** `21eff1526d6067f57d728e255580bcaef05293c7f97b1b685ae98b8d39136006`
- **Post-Abort Follow-up Response (all 5 chunks):** HTTP `200`, `"Four."`, `http_500 = 0`, `http_502_503 = 0`, `worker_resets = 0`.

---

## 4. Windows Event Log / GPU Fault & Process Hygiene

| Counter | Before | After | New Events |
| --- | ---: | ---: | ---: |
| `Microsoft-Windows-WHEA-Logger` (System) | `2` | `2` | **`0`** |
| `Display` Warning/Error (System, Level 2–3) | `0` | `0` | **`0`** |
| Display TDR (`Event ID 4101`, System) | `0` | `0` | **`0`** |
| Application Crash (`Event ID 1000`, `arcane.exe`) | `0` | `0` | **`0`** |
| **`TOTAL_NEW_GPU_FAULTS`** | — | — | **`0`** |
| Running `arcane.exe` Processes (`orphans`) | `0` | `0` | **`0`** |
