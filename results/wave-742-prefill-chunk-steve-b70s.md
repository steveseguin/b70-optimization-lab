# Issue #742 — Lossless Interactive `B70_PREFILL_CHUNK` Qualification (`1× Intel Arc Pro B70`, Card 0)

- **Date (UTC):** 2026-12-30
- **Host:** `steve-b70s` (`1× Intel Arc Pro B70`, Card 0 `0000:43:00.0`, `32 GiB` VRAM, `117 GiB` RAM)
- **Engine:** `arcane/build/b70_engine` (`SHA-256: 774fc3ef80c9ca3d4b0cf5f2c5abe55f80bcacf2640b70f3730e7ddf78a0777c`, `ctx=16384`, `kv=f16`, `--mode lossless`, `B70_HOST_CACHE=0`, `mtp=0`)
- **Harness:** `arcane/tests/bench_wave_742_prefill_chunk.py` (`--self-test`: `48/48 OK`, hardened after Codex Astra 6.3 `high` audit `task-1355`) + fixed `_worker_pipe_spy` 2-arg forwarding in `arcane/tests/bench_wave_p0_cancel_live.py` (`--self-test`: `88/88 OK`)
- **Raw receipts:** `/tmp/wave742_qwen35/wave742_prefill_chunk_receipt.{json,md}`, `/tmp/wave742_muse/wave742_prefill_chunk_receipt.{json,md}`, hardened smoke `/tmp/wave742_hardened_smoke/wave742_prefill_chunk_receipt.{json,md}`
- **models:** `opus=n/a(zero-cpp-edit) kimi=task-1102+task-1103+task-1370+task-1371 astra=task-1355 carbon=f77e5a74`

## Summary & Key Findings

- **Overall functional & Lossless exactness verdict: `PASS`.** All **`12/12`** chunk rows (`8, 16, 32, 64, 128, 256` on both `qwen35-4b` and `muse-glimmer-30b`) passed **`sha_exact_vs_256=yes`**, **`cont_sha_exact=yes`** (both same-chunk and vs-`256` live-VRAM `KP` continuation), **`ragged_sha_exact=yes`** (`257`-token tail), stale-`X` while idle, and sampling-rewind parity (`R` → `S reset` → `F`).
- **GPU & process hygiene (both clean split receipts):** `TOTAL_NEW_GPU_FAULTS=0`, `faults_clean=True`, `journal_ok=True`, `unreaped_processes=False`, `leftover=0`, `unsuccessful_teardowns=0`, `aborted=False`. *(An earlier combined run `task-1154` completed `16/18` rows cleanly before hitting `timeout 900`, and both killed runs `task-1138`/`task-1154` produced expected Xe engine-reset lines at their exact SIGKILL timestamps `23:42:17` and `23:57:25`; `0` faults occurred during actual execution.)*
- **User-facing cancel latency target preserved:** **`60.0 ms` (`p95` nearest-rank)** is never loosened; measured single-chunk Lossless compute floors (`T_chunk`) are reported separately alongside `cancel / T_chunk`.
- **Headline hardware discovery on `muse-glimmer-30b` (`GSQ-RCO-IQ3_XXS`):**
  - **`chunk=8`** hits **`p95=55.93 ms <= 60 ms`** (`18.9×` faster cancel than `chunk=256`'s `1,055.51 ms`), **`worker KP p50=18.42 / p95=19.34 ms`**, at **`123.4 tok/s`** (`+89.96%` prefill ms vs `256`).
  - **`chunk=16`** is **strictly worse than `chunk=8` on BOTH latency AND throughput** (`87.2 tok/s`, `+168.92%` vs `256`, `p95=85.20 ms`, `T_chunk=183.52 ms`, `worker KP p95=71.32 ms`) because `muse::iqfast::launch_exact_fp32` switches tile `8 → 16` at `M > 8` before the Lossless SLM team (`M >= 32`) engages. **Avoid `chunk=16` on Muse GSQ Lossless.**
  - **`chunk=32`** recovers **`90.9%` of `256` throughput** (`213.2 tok/s`, `+9.99%` ms vs `256`) with **`9.2×` lower cancel latency** (`p95=114.86 ms`, `worker KP p50=40.08 / p95=61.43 ms`).

## `qwen35-4b` (`Qwen3.5-4B-Q4_K_M`, `VRAM=3.18 GiB`, `4096` tokens, `--mode lossless --kv f16`)

| Chunk | Prefill tok/s | Prefill ms | Overhead vs 256 (%) | `T_chunk` (ms) | TTFT (ms) | Cancel p50 (ms) | Cancel p95 (ms) | Cancel max (ms) | `<=60ms` | `Cancel/T_chunk` med/max | `sha_exact_vs_256` | `cont_sha_exact` | `ragged_sha_exact` | Status |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|---|---|
| 256 | 2266.7 | 1807.01 | 0.00 | 112.94 | 1807.70 | 46.90 | 86.36 | 86.36 | no | 0.55 / 0.76 | yes | yes | yes | LOSSLESS OK (>60ms) |
| 8 | 269.8 | 15184.54 | 740.31 | 29.66 | 15185.23 | 8.13 | 18.03 | 18.03 | yes | 0.33 / 0.61 | yes | yes | yes | PASS |
| 16 | 456.6 | 8971.34 | 396.47 | 35.04 | 8971.99 | 13.32 | 25.75 | 25.75 | yes | 0.51 / 0.73 | yes | yes | yes | PASS |
| 32 | 829.0 | 4940.88 | 173.43 | 38.60 | 4941.57 | 12.10 | 33.47 | 33.47 | yes | 0.49 / 0.87 | yes | yes | yes | PASS |
| **64** | **1412.6** | **2899.68** | **60.47** | **45.31** | **2900.31** | **13.79** | **40.04** | **40.04** | **yes** | **0.48 / 0.88** | **yes** | **yes** | **yes** | **PASS** |
| **128** | **2058.8** | **1989.48** | **10.10** | **62.17** | **1990.12** | **27.42** | **57.82** | **57.82** | **yes** | **0.55 / 0.93** | **yes** | **yes** | **yes** | **PASS** |

### `qwen35-4b` Raw `F` and `EngineWorker KP` Cancel

| Chunk | Path | n | p50 (ms) | p95 (ms) | max (ms) | `cancelled_ok_all` | `<=60ms` | Status |
|---:|---|---:|---:|---:|---:|---|---|---|
| 32 | raw `F` | 2 | 11.67 | 12.24 | 12.24 | yes | yes | PASS |
| 32 | `EngineWorker KP` | 2 | 12.75 | 13.21 | 13.21 | yes | yes | PASS |
| 64 | raw `F` | 2 | 14.14 | 14.24 | 14.24 | yes | yes | PASS |
| 64 | `EngineWorker KP` | 2 | 14.64 | 15.09 | 15.09 | yes | yes | PASS |
| 128 | raw `F` | 2 | 18.95 | 19.48 | 19.48 | yes | yes | PASS |
| 128 | `EngineWorker KP` | 2 | 19.49 | 19.69 | 19.69 | yes | yes | PASS |

## `muse-glimmer-30b` (`GSQ-RCO-IQ3_XXS`, `VRAM=12.39 GiB`, `4096` tokens, `--mode lossless --kv f16`)

| Chunk | Prefill tok/s | Prefill ms | Overhead vs 256 (%) | `T_chunk` (ms) | TTFT (ms) | Cancel p50 (ms) | Cancel p95 (ms) | Cancel max (ms) | `<=60ms` | `Cancel/T_chunk` med/max | `sha_exact_vs_256` | `cont_sha_exact` | `ragged_sha_exact` | Status |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|---|---|
| 256 | 234.4 | 17470.45 | 0.00 | 1091.90 | 17471.16 | 534.45 | 1055.51 | 1055.51 | no | 0.66 / 0.97 | yes | yes | yes | LOSSLESS OK (>60ms) |
| **8** | **123.4** | **33187.54** | **89.96** | **64.82** | **33188.34** | **28.40** | **55.93** | **55.93** | **yes** | **0.54 / 0.86** | **yes** | **yes** | **yes** | **PASS** |
| 16 | 87.2 | 46982.08 | 168.92 | 183.52 | 46982.94 | 53.15 | 85.20 | 85.20 | no | 0.32 / 0.46 | yes | yes | yes | LOSSLESS OK (>60ms) |
| **32** | **213.2** | **19215.87** | **9.99** | **150.12** | **19216.72** | **62.23** | **114.86** | **114.86** | **no** | **0.56 / 0.77** | **yes** | **yes** | **yes** | **LOSSLESS OK (>60ms)** |
| 64 | 227.8 | 17980.10 | 2.92 | 280.94 | 17981.05 | 134.06 | 246.72 | 246.72 | no | 0.62 / 0.88 | yes | yes | yes | LOSSLESS OK (>60ms) |
| 128 | 232.1 | 17649.58 | 1.02 | 551.55 | 17650.33 | 263.10 | 514.72 | 514.72 | no | 0.64 / 0.93 | yes | yes | yes | LOSSLESS OK (>60ms) |

### `muse-glimmer-30b` Raw `F` and `EngineWorker KP` Cancel

| Chunk | Path | n | p50 (ms) | p95 (ms) | max (ms) | `cancelled_ok_all` | `<=60ms` | Status |
|---:|---|---:|---:|---:|---:|---|---|---|
| **8** | raw `F` | 2 | **18.09** | **18.98** | **18.98** | yes | **yes** | **PASS** |
| **8** | `EngineWorker KP` | 2 | **18.42** | **19.34** | **19.34** | yes | **yes** | **PASS** |
| 16 | raw `F` | 2 | 60.84 | 63.16 | 63.16 | yes | no | PASS |
| 16 | `EngineWorker KP` | 2 | 64.36 | 71.32 | 71.32 | yes | no | PASS |
| 32 | raw `F` | 2 | 61.10 | 63.55 | 63.55 | yes | no | PASS |
| 32 | `EngineWorker KP` | 2 | 40.08 | 61.43 | 61.43 | yes | no | PASS |

## Opt-In Policy & Unsupported Capabilities

- **Batch / CLI default unchanged:** `B70_PREFILL_CHUNK` remains unset by default (`256` Lossless / `512` Balanced on supported single-slot graphs).
- **Interactive Studio opt-in recommendations:**
  - **`qwen35-4b` (single-slot `--slots 1`):** opt-in `"B70_PREFILL_CHUNK": "64"` (strict worst-case `T_chunk=45.31 ms < 60 ms`, `p95=40.04 ms`, `worker KP p95=15.09 ms`, `1,412.6 tok/s`, `+60.47%` ms vs `256`) — added to `qwen3.5-4b-q4km.env` in `arcane/serve/examples/arcane-studio.phase3.example.json` (`test_residency_cpu.py`: `64/64 OK`). Alternative for long-prompt throughput: `"128"` (`+10.10%` ms vs `256`, `2,058.8 tok/s`, sampled `p95=57.82 ms`, `T_chunk=62.17 ms`).
  - **`muse-glimmer-30b` (single-slot `--slots 1`):** opt-in `"B70_PREFILL_CHUNK": "8"` (`p95=55.93 ms <= 60 ms`, `T_chunk=64.82 ms`, `worker KP p95=19.34 ms`, `123.4 tok/s`), or `"32"` (`213.2 tok/s`, `+9.99%` ms vs `256`, `p95=114.86 ms`). **Do not use `"16"`** on Muse GSQ Lossless (`87.2 tok/s`, `p95=85.20 ms`).
- **Unsupported graphs / no claim made:** No `#742` claim is made for `deepseek41`, `qwen4exp`, native `inkling2`, or wide multi-slot graphs (`--slots > 1`, e.g. `muse-gsq-iq3xxs` `slots: 4` and `qwen3-4b-q4km` `slots: 8` in `arcane-studio.phase3.example.json`, which are governed by `B70_WIDE_PREFILL_CHUNK` rather than `B70_PREFILL_CHUNK`).
- **Divergent host-cache suffix TTFT kept separate:** Wave-P0's `176`-token divergent host-cache suffix TTFT on 30B (`743–751 ms`, genuine new Lossless prefill work) is tracked separately from cancellation latency.

## Audit & Harness Hardening

- **Read-only Codex Astra 6.3 (`high`, `task-1355`):** `VERDICT: FAIL (P0=0 P1=10 P2=10)` — `bench_wave_p0_cancel_live.py:1190-1192` and `arcane-studio.phase3.example.json:68-70` were verified clean; all findings were inside the two new Python harnesses and were fixed in `task-1370` (`bench_wave_742_prefill_chunk.py --self-test`: `48/48 OK`) and `task-1371` (`bench_studio_coresident_b70.py --self-test`: `31/31 OK`).
- **Honest phase-label caveat:** The `early` / `mid` / `late` phase labels in the full sweep tables above are delay-scheduled from average `T_chunk` (`delay_scheduled_from_avg_t_chunk`), not exact intra-chunk hardware timestamps; hardened receipts also record `eval_tokens`, `eval_chunks`, `chunk_idx_at_stop`, and `unique_eval_chunks`.
- **Hardened live Card-0 smoke (`qwen35-4b`, `chunks=64,256`, `worker-chunks=64`, `/tmp/wave742_hardened_smoke/`):** `SMOKE742_EXIT=0`, `WAVE_742_PASS=1`, `TOTAL_NEW_GPU_FAULTS=0`, `faults_clean=True`, `chunk=256` (`2,281.33 tok/s`, `p95=79.8 ms`, `sha_exact=True cont_exact=True`, `sampling_rewind_ok=True`, `sampling_rewind_post_reset_sha_exact_vs_256=True`), `chunk=64` (`1,428.53 tok/s`, `p95=40.24 ms`, `sha_exact=True cont_exact=True`, `sampling_rewind_ok=True`, `sampling_rewind_post_reset_sha_exact_vs_256=True`), `worker KP chunk=64` (`p50=14.42 ms`, `0 < eval < len(prompt)`, `wire_ok`).

