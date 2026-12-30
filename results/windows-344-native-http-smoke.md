# Issue #344 — Native Windows 11 Xe-LPG End-to-End HTTP Serving Smoke

> **Scope note:** This receipt validates native Windows 11 end-to-end HTTP serving (`universal_server.py` + native Windows `arcane.exe`) on **Intel Xe-LPG (`8086:7d67`)**. Physical Windows Arc Pro B70 (`BMG-G31`) hardware qualification remains a separate milestone.

- **Date (UTC):** `2026-12-30T09:58:49Z` – `2026-12-30T09:59:06Z`
- **Machine-readable receipt:** [windows-344-native-http-smoke.json](windows-344-native-http-smoke.json)
- **Server implementation:** [universal_server.py](../arcane/serve/universal_server.py)
- **Verdict:** **PASS** (`passed: true`, `0` worker restarts, `0` orphan `arcane.exe` processes, `0` Windows GPU/WHEA/Display/crash events)

## Hardware, Driver, and Artifact Identity

| Field | Value |
|---|---|
| Host OS | Windows 11 Pro 25H2 |
| CPU | Intel Core Ultra 7 265K |
| GPU | Intel(R) Graphics Xe-LPG (`8086:7d67`, 64 CUs) |
| Intel GPU Driver | `32.0.101.9261` |
| Native Binary | `arcane/build/windows-xe-lpg/arcane.exe` (`23,171,072` bytes) |
| Binary SHA-256 | `ca59393fd850b8033c2329f5d319553a4554e49e2ba132014257026c18e6d3dc` |
| Model File | `gemma-4-E4B-it-Q8_0.gguf` (`8,192,951,456` bytes) |
| Model SHA-256 | `a2232a649523c36bf530f1dc3614eb8c800645c4227390381c8b05d4d6eee05a` |
| Server Startup (`ready_s`) | `4.109 s` |
| Worker PID Continuity | `[20044]` before disconnect → `[20044]` after disconnect (`zero_worker_restarts: true`) |

## `/health` Snapshot

- **HTTP status:** `200`, `status: "ready"`, `version: "0.5.0-arcane"`
- **Model / Architecture:** `model: "gemma-4-e4b-q8"`, `arch: "gemma4"`, `mode: "lossless"`, `effective_kv: "f16"`, `max_context: 4096`, `slots: 1`, `tokenizer: "native"`, `tool_dialect: "gemma4"`
- **Reported worker capabilities:** `g2=true`, `sampling=true`, `host_cache=true`, `cancel=true`
- **Error counters:** `http_400=0`, `http_500=0`, `http_502_503=0`, `context_length_exceeded=0`, `worker_resets=0`

## Verified HTTP & Lifecycle Matrix

| Check | Endpoint | HTTP | Latency / TTFT | Finish / Output | Usage (`prompt` / `completion`) | Result |
|---|---|---:|---:|---|---:|---|
| 1. Readiness | `GET /health` | `200` | `4.109 s` cold ready | `status="ready"`, worker PID `20044` | — | **PASS** |
| 2. Model list | `GET /v1/models` | `200` | `32.0 ms` | `["gemma-4-e4b-q8"]` | — | **PASS** |
| 3. Non-streaming greedy | `POST /v1/chat/completions` | `200` | `781.0 ms` | `finish_reason="stop"`, `"PONG"` | `20` / `2` | **PASS** |
| 4. Non-streaming sampled (`temp=0.7, top_k=40, top_p=0.95, seed=4242`) | `POST /v1/chat/completions` | `200` | `2594.0 ms` | `finish_reason="stop"`, `"Eleven is a prime number between 10 and 20."` | `26` / `14` | **PASS** |
| 5. Streaming SSE | `POST /v1/chat/completions` (`stream=true`) | `200` | TTFT `515.0 ms`, total `2250.0 ms` | `13` delta frames, `finish_reason="stop"`, `[DONE]` observed, `"1, 2, 3, 4, 5"` | `20` / `13` | **PASS** |
| 6. Client-disconnect TCP RST + follow-up | `POST /v1/chat/completions` (stream → `SO_LINGER(1,0)` RST → follow-up) | `200` | Abort after `3` frames (`906.0 ms`); follow-up `1281.0 ms` | Follow-up `finish_reason="stop"`, `"RECOVERED_OK"`, worker PID unchanged (`20044`, `0` restarts) | `18` / `5` | **PASS** |
| 7. Clean shutdown & hygiene | Process teardown + Windows Event Log | — | `shutdown_s=0.015 s` | `0` orphan `arcane.exe` PIDs; `0` System GPU/WHEA/Display events; `0` Application Arcane crash events | — | **PASS** |

## Reproduction Command

```powershell
python arcane/serve/universal_server.py `
  --binary arcane/build/windows-xe-lpg/arcane.exe `
  --model C:\Users\Steve\models\gemma-4-E4B-it-Q8_0.gguf `
  --model-name gemma-4-e4b-q8 `
  --port 18344 `
  --max-context 4096
```

## Remaining Scope

- This receipt covers native Windows 11 HTTP serving on **Xe-LPG (`8086:7d67`)** with single-slot `gemma-4-E4B-it-Q8_0.gguf`.
- Physical Windows **Arc Pro B70 (`BMG-G31`)** qualification remains tracked separately under `#344` until run on physical Windows B70 silicon.
