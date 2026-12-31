# DeepSeek-V4.1 6x B70 EP6 — Shared-Prefix Team Caching (16x32K) & 8x3 Multi-Turn Conversations (TurinD8)

- **Wave:** `b70-dsv41-ep6-shared-prefix-and-multiturn-turind8`
- **Host:** `steve-TURIND8-2L2T` (`6x Intel Arc Pro B70 32 GiB BMG-G31`, AMD EPYC 9015 8-core, `15 GiB` RAM)
- **Engine:** `b70_engine` (`sha256=19b0c3d90312...`, zero compile, base commit `ce07ce36`)
- **Server:** Single managed `cli/b70 serve --cards 0,1,2,3,4,5 --slots 16 --ctx 65536 --quality balanced --kv fp4 --tool-dialect deepseek_dsml` (`B70_PROF=0`, `B70_HOST_CACHE_MB=1024`; `capabilities: wide_cache=1, host_cache=false, prefix_ckpt=false`).
- **Headline Result:** **Shared-prefix 16-user team burst hit `82.2%` prefix restore (`434,882` restored tokens)** → **`35.92 s` wall (`4.10x` faster than `f8d6361d8c` cold `147.26 s`!)**, **`14,733.11 tok/s` `e2e_input_goodput_tok_s` (`4.21x`)**, **`21.94 tok/s` agg decode (`4.50x`)**, **`16/16 PASS`**, **`0/16` cross-slot contamination**; **8x3 multi-turn (`24` requests)** scored **`24/24 PASS`, `0/24` bleed** on the same engine PID (`0` resets/faults) — and surfaced an actionable `v2.12` finding that `wide_cache` only restores the shared system+tools prefix (`~1,398t/user`), not per-user multi-turn history.

## Part 1 — `16` Simultaneous Users Sharing `~30K` Repo Prefix (`Barrier(17)`)
- **Cold seed request (disclosed separately):** `HTTP 200`, `prompt_tokens=31,080`, `ttft=9331.93 ms`, `total=9513.96 ms`, `content='READY_OK'`, `wide_cache_restored_tokens=0`.

| Metric | Cold Disjoint Baseline (`f8d6361d8c`) | Shared-Prefix Burst (this wave) | Gain |
|---|---:|---:|---:|
| HTTP 200 / PASS / Cross-Contam | `16/16` / `16/16` / `0` | **`16/16` / `16/16` / `0`** | — |
| Prompt / Completion Tokens | `515,536` / `719` | `529,151` / `788` | — |
| `wide_cache_restored_tokens` (%) | `5,584` (`1.1%`) | **`434,882` (`82.2%`)** | **`77.9x` tokens** |
| Fresh `wide_prefill_positions` | `509,952` | **`94,269`** | **`-81.5%`** |
| Wall Time (burst only) | `147.26 s` | **`35.92 s`** | **`4.10x` faster** |
| Wall Time (incl. `9.51 s` cold seed) | `147.26 s` | **`45.43 s`** | **`3.24x` faster** |
| `e2e_input_goodput_tok_s` (NOT isolated PF) | `3,500.93 t/s` | **`14,733.11 t/s`** | **`4.21x`** |
| `agg_decode_goodput_tok_s` | `4.88 t/s` | **`21.94 t/s`** | **`4.50x`** |
| Mean / Min / Max SSE `ttft_ms` | N/A (non-SSE) | `30,234.1 / 28,093.3 / 32,489.1` | `max_batch_seen=16` |

## Part 2 — `8` Concurrent `3`-Turn Agent Conversations (`24` SSE Requests, Same Engine PID)

| Turn | HTTP / PASS / Bleed | Wall (s) | Prompt Toks | Comp Toks | `wide_cache_restored` (%) | Mean / Min / Max SSE `ttft_ms` | `e2e_input_goodput_tok_s` |
|---|---|---:|---:|---:|---:|---|---:|
| Turn `1` | `8/8` / **`8/8`** / **`0`** | `20.30` | `72,931` | `104` | `9,786` (`13.4%`) | `19,367.1 / 18,574.3 / 19,813.6` | `3,593.07` |
| Turn `2` | `8/8` / **`8/8`** / **`0`** | `39.17` | `135,293` | `120` | `11,184` (`8.3%`) | `38,124.4 / 37,692.9 / 38,585.0` | `3,453.76` |
| Turn `3` | `8/8` / **`8/8`** / **`0`** | `58.51` | `197,799` | `632` | `11,184` (`5.7%`) | `54,826.6 / 54,400.3 / 55,340.4` | `3,380.41` |

> **Key `v2.12` finding (honest multi-turn cache disclosure):** All `24/24` requests passed with `0/24` cross-session bleed (including Turn 3 DSML `create_ticket` referencing both Turn 1's `codename` and Turn 2's `shard` + `total`). However, with `host_cache=false` and `prefix_ckpt=false`, `wide_cache` restored only the **global shared system+tools prefix** (`9,786` tok on Turn 1, `11,184` tok = `1,398 tok/user` on Turns 2 & 3 — `8.3%` and `5.7%`), NOT each session's prior `~8K`/`~16K` unique conversation history. Enabling per-session multi-turn radix/checkpoint KV caching is a clear step-function opportunity for `v2.12`.

## Server Telemetry & Hygiene
- **Process stability:** `same_engine_pid=True`, `resets=0→0`, `orphans=0`, total runtime `214.3 s` across `41` HTTP requests (`1` seed + `16` shared burst + `24` multi-turn).
- **`fdinfo` VRAM (`r0..r5` GiB):** ready `r0=26.969, r1=26.423, r2=26.604, r3=26.937, r4=26.728, r5=27.158` (`160.819` GiB); post `r0=27.027, r1=26.481, r2=26.662, r3=26.996, r4=26.775, r5=27.205` (`161.146` GiB).
- **`MemAvailable` (MiB):** `5813.3 / 2580.9 / 1121.6 / 8057.9`.
- Engine orphans after exit: `0` (`NO_ENGINE_PROCS`).
- Local optimization lab dirty files: `0` (pushed strictly via clean temporary sparse clone).
- `journalctl -k --after-cursor` fault delta: `0` (baseline `14`, cursor unchanged).
- `dmesg_fault_delta`: `null` (`Operation not permitted`).
- Strict RFC 8259 JSON (`allow_nan=False`, constant-rejecting round-trip parse); zero absolute user or mount path substrings in `.json` or `.md`; validated with `tools/v211_receipt_audit.py --strict`.
