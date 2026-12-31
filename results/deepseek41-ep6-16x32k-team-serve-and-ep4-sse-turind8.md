# DeepSeek-V4.1 Managed Team Serving: 6x B70 EP6 16x32K (~515.5K Live Tokens) & 4x B70 EP4 64K HTTP SSE (TurinD8)

- **Wave:** `b70-dsv41-ep6-16x32k-team-serve-and-ep4-sse-turind8`
- **Host:** `steve-TURIND8-2L2T` (`6x Intel Arc Pro B70 32 GiB BMG-G31`, AMD EPYC 9015 8-core, `15 GiB` RAM)
- **Engine:** `b70_engine` (`sha256=19b0c3d90312...`, zero compile, base commit `fb0d578160`)
- **Headline Result:** **16/16 concurrent ~32K-context users (`515,536` live occupied prompt tokens!)** completed cleanly on managed `cli/b70 serve --slots 16 --ctx 65536 --kv fp4` under a true `0 ms` `threading.Barrier(17)` burst (**`16/16 HTTP 200 / PASS`**, **`0` cross-slot needle contamination**, **`e2e_input_goodput=3,500.93 tok/s`**, `max_batch_seen=15`, `0` resets/faults) — **plus** managed **`4x B70 EP4` (`cards 0,1,2,3`, `r4/r5=0.002 GiB` idle)** auto-DSpark `64K` HTTP SSE (**`47.11 tok/s`** sustained `309t` code + `POLICY_SUM=4145` & **`PASS`** DSML `tool_calls`).

## Part 1 — `6x B70 EP6` Managed `cli/b70 serve` Heavy-Context `16x32K` Team Coding Burst
- **Config:** `--cards 0,1,2,3,4,5 --slots 16 --ctx 65536 --quality balanced --kv fp4 --tool-dialect deepseek_dsml`, `B70_PROF=0`, `B70_HOST_CACHE_MB=1024`, plain target (auto-DSpark disabled for `slots > 1`).
- **Burst:** True `0 ms` `threading.Barrier(17)` releasing `16` completely distinct `~32K` prompts (`6` cfg extraction, `5` math audit, `5` DSML `create_ticket` tool calls; `chat_template_kwargs={'thinking': False}`).

| Metric | Value |
|---|---:|
| HTTP 200 / Functional PASS | **`16/16` / `16/16`** (`6/6` cfg, `5/5` math, `5/5` DSML `tool_calls`) |
| Cross-Slot Needle Contamination | **`0/16`** (`0` decoys) |
| Wall Time (`0 ms` barrier release → last complete) | `147.26 s` |
| Total Occupied Prompt / Completion Tokens | **`515,536`** / `719` |
| `e2e_input_goodput_tok_s` (`sum(pt) / wall_s`, NOT isolated PF) | **`3,500.93 tok/s`** |
| `agg_decode_goodput_tok_s` (`sum(ct) / wall_s`, prefill-dominated) | `4.88 tok/s` |
| Live Scheduler Telemetry (`/health` `replica_status[0]`) | `max_batch_seen=15`, `max_wide_slot_id_seen=15`, `wide_steps=1108`, `wide_prefill_positions=509,952`, `wide_cache_restored_tokens=5,584` (`1.1%` shared prefix) |
| `same_engine_pid` / `resets` / `orphans` | `True` / `0→0` / `0` |
| `fdinfo` VRAM Ready / Post (`r0..r5` GiB) | `160.819` GiB (`r0=26.969, r1=26.423, r2=26.604, r3=26.937, r4=26.728, r5=27.158`) / `161.146` GiB (`r0=27.027, r1=26.481, r2=26.662, r3=26.996, r4=26.775, r5=27.205`) |
| Host `MemAvailable` (before / ready / min / after MiB) | `6530.3 / 3229.3 / 1615.8 / 7606.6` |

> **Offload telemetry note:** `b70d` stdout does not forward child `b70_engine` `offload=0` stderr lines; zero-offload `6x B70 EP6` residency is corroborated by `fdinfo` (`160.819 GiB` ready / `161.146 GiB` post across `r0..r5`, matching prior zero-offload EP6 footprints).

## Part 2 — `4x B70 EP4` (`cards 0,1,2,3`) Managed `cli/b70 serve` `64K` DSpark HTTP SSE Proof
- **Config:** `--cards 0,1,2,3 --slots 1 --ctx 131072 --quality balanced --kv fp4 --tool-dialect deepseek_dsml`, `B70_PROF=0`. `cli/b70 plan` (`rc=0`) auto-enabled `spec=dspark`, `observed_spec_depth=5`, draft=`DeepSeek-V4.1-Flash-1214-DSpark.gguf`.
- **Process stability & idle cards:** `same_engine_pid=True`, `resets=0→0`, `orphans=0`, **`r4=0.002 GiB, r5=0.002 GiB` idle confirmed**.
- **`fdinfo` VRAM (`r0..r5` GiB):** ready `r0=30.849, r1=30.884, r2=30.897, r3=30.936, r4=0.002, r5=0.002` (`123.570` GiB); post `r0=30.916, r1=30.955, r2=30.964, r3=31.004, r4=0.002, r5=0.002` (`123.843` GiB).
- **`MemAvailable` (MiB):** `7813.1 / 5152.9 / 2689.2 / 7414.2`.

| Request | HTTP | Prompt Toks | Comp Toks | SSE `ttft_ms` | Decode Span (ms) | Total (ms) | Sustained Decode (t/s) | `finish_reason` | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `sse_64k_code` (`thinking=false`, `max_tokens=512`) | `200` | `63,317` | `309` | `32828.45` | `6537.20` | `39365.65` | **`47.11`** (`47.27` incl. 1st) | `stop` | **Functional PASS** (`class ExponentialBackoff`, 3 `assert`s, `POLICY_SUM=4145`; raw substring matched `9999` inside prose `the 9999/99 entry is DEPRECATED and ignored`) |
| `sse_64k_tool` (DSML `tools`) | `200` | `64,498` | `123` | `34234.72` | `1913.91` | `36148.63` | N/A (tool call) | `tool_calls` | **PASS** (`create_ticket`, `service=arc-kv-router-06`, `priority=P1`, `summary=fp4 kv cache stall on shard r3`, decoys=`0`) |

## Hygiene
- Engine orphans after exit: `0` (`NO_ENGINE_PROCS`).
- Local optimization lab dirty files: `0` (pushed strictly via clean temporary sparse clone).
- `journalctl -k --after-cursor` fault delta: `0` (baseline `14`, cursor unchanged).
- `dmesg_fault_delta`: `null` (`Operation not permitted`).
- Strict RFC 8259 JSON (`allow_nan=False`, constant-rejecting round-trip parse); zero absolute user or mount path substrings in `.json` or `.md`; validated with `tools/v211_receipt_audit.py --strict`.
