# Live Windows 11 Xe-LPG `#568` `--prefill-stall-timeout` Verification (`AI-5090`)

- **Date (UTC):** `2026-12-30T15:38:19Z`
- **Issue:** `#568` — Live Windows 11 Intel Xe-LPG (`AI-5090`, Intel Core Ultra 7 265K iGPU `8086:7D67`, 64 CUs) verification of `universal_server.py`'s separate single-slot `--prefill-stall-timeout` budget against real `arcane.exe` (`gemma-4-E4B-it-Q8_0.gguf`, `--kv f16 --mode lossless --slots 1`, `B70_HOST_CACHE=0`, `B70_HOST_CACHE_MB=0`).
- **Machine-Readable Receipt:** [`windows-xelpg-568-prefill-timeout-ai5090.json`](windows-xelpg-568-prefill-timeout-ai5090.json)
- **Overall Verdict:** **`PASS`** — Case (a) healthy cold `P=2049` prefill (`38,880.14 ms`, `19.4×` longer than `--stall-timeout 2.0`) succeeded with HTTP `200` + same-PID follow-up HTTP `200`; Case (b) intentionally tiny `--prefill-stall-timeout 0.5` on cold `P=4097` tripped in `1,073.68 ms` with explicit HTTP `502` (`"b70_engine stdout reply timed out (prefill)"`), clean worker teardown (`0` orphans), fail-closed HTTP `503` + `/health` `status=error` on the retired single-replica instance, and clean supervisor restart HTTP `200` on the same GPU (`TOTAL_NEW_GPU_FAULTS = 0`).

---

## 1. Environment & Binary Provenance

| Property | Exact Observed Value |
| --- | --- |
| **Host / OS** | `AI-5090` · Intel Core Ultra 7 265K · Windows 11 Pro 25H2 `26200.7840` x64 |
| **GPU / Driver** | Intel Graphics Xe-LPG (`8086:7D67`, 64 CUs, `pci_bdf=0000:00:02.0`), driver `32.0.101.9261`, `ONEAPI_DEVICE_SELECTOR=level_zero:0` |
| **Engine Binary** | `arcane/build/windows-xe-lpg/arcane.exe` (`23,316,480 B`, SHA-256 `642e07c3621993a1112c4955d206eb39f555441988e9ad5e9c764eb00d0eb3be`) |
| **Model Checkpoint** | `gemma-4-E4B-it-Q8_0.gguf` (`8,192,951,456 B`, SHA-256 `a2232a649523c36bf530f1dc3614eb8c800645c4227390381c8b05d4d6eee05a`) |
| **Serving Config** | `--kv f16 --mode lossless --slots 1`, `B70_HOST_CACHE=0`, `B70_HOST_CACHE_MB=0` |

---

## 2. Case (a) — Healthy Long Cold Prefill Honors `--prefill-stall-timeout` Independently

- **Launch flags:** `--ctx 4096 --stall-timeout 2.0 --prefill-stall-timeout 90.0`
- **Test:** Cold `P=2049` SSE request (`cached_tokens=0`, `temperature=0.0`, `max_tokens=24`) followed immediately by a short follow-up request (`"what is 2 + 2?"`) on the same live server.

| Metric | Observed Value | Verdict |
| --- | --- | :---: |
| **Cold `P=2049` HTTP Status** | **`200`** (`done_seen=true`) | **PASS** |
| **Cold `P=2049` TTFT (ms)** | **`38,880.14 ms`** (`19.4×` greater than `--stall-timeout 2.0`!) | **PASS** |
| **Cold `P=2049` Total (ms)** | `42,865.38 ms` (`prompt=2049`, `completion=24`) | **PASS** |
| **Greedy Output Text SHA-256** | `21eff1526d6067f57d728e255580bcaef05293c7f97b1b685ae98b8d39136006` *(exact match with [`#742`](windows-xelpg-742-prefill-chunk-ai5090.md))* | **PASS** |
| **Immediate Same-PID Follow-up** | HTTP **`200`** in `799.37 ms`, output: `"Four."` | **PASS** |
| **Worker PID & Resets** | PID `36024` unchanged (`same_worker_pid=true`), `worker_resets=0`, `http_502_503=0` | **PASS** |

---

## 3. Case (b) — Tiny `--prefill-stall-timeout 0.5` Bounded Retirement & Clean Recovery

- **Launch flags:** `--ctx 5120 --stall-timeout 30.0 --prefill-stall-timeout 0.5`
- **Test:** Cold `P=4097` request (`temperature=0.0`, `max_tokens=16`) to force a prefill stall timeout, inspect teardown & retired-instance behavior, then restart `universal_server.py` on the same Xe-LPG GPU and send a short follow-up request.

| Step | Observed Behavior | Verdict |
| --- | --- | :---: |
| **1. Stall Detection & HTTP Error** | Returned **`HTTP 502`** in **`1,073.68 ms`** (`handler elapsed_ms=1061`): `{"error": {"message": "b70_engine stdout reply timed out (prefill)", "type": "server_error"}}` | **PASS** |
| **2. Structured Diagnostic Log** | `[universal_server] ERROR engine stdout reply stalled for 0.5s phase=prefill cmd=KP cards=0 pid=17600, retiring worker` *(explicit phase/cmd/timeout/pid; zero user prompt text leaked)* | **PASS** |
| **3. Bounded Worker Teardown** | Initial `arcane.exe` PID **`17600`** reaped cleanly (`pids_immediately_after_stall = []`, **`0` orphans**) | **PASS** |
| **4. Retired Single-Replica Fail-Closed Behavior** | Follow-up on the retired standalone `--model` instance returns immediate **`HTTP 503`** (`13.58 ms`, `"No usable replicas remain, restart the worker"`) and `/health` reports `"status": "error"` — matching `universal_server.py` single-replica permanent-retirement contract (`_retire_locked()` / `ReplicaPool.acquire` raises `WorkerUnavailable` rather than auto-respawning in-place, preventing any queued caller from consuming late replies) | **PASS** |
| **5. Clean Supervisor Restart Recovery** | Fresh `universal_server.py` on the same Xe-LPG GPU (`level_zero:0`) becomes `/health` `ready` in **`3,991.72 ms`** (new worker PID `36932`) and serves `"what is 2 + 2?"` with **`HTTP 200`** in **`789.81 ms`** (`"Four."`, `worker_resets=0`) | **PASS** |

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
