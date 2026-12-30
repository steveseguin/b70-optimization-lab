# DeepSeek-V4.1 EP6 Multi-Slot Native HTTP & Managed CLI Capability Verification (`#672`)

- **Wave:** `b70-672-706-turind8`
- **Verdict:** **`PASS`** (`all_ok=true`, `total_new_gpu_faults=0`)
- **Timestamp (UTC):** `2026-12-30T12:48:09Z`
- **Host:** `steve-TURIND8-2L2T` (`6x Intel Arc Pro B70 32 GiB`, PCI BDFs `0000:03:00.0,0000:23:00.0,0000:43:00.0,0000:83:00.0,0000:a3:00.0,0000:e3:00.0`, `15 GiB` RAM)
- **Pinned Binary:** `b70_engine` SHA-256 `b56a8655fb9af6987d6558134357b3aab396cba8ce6c895b2a5f72d5e5657143` (zero C++ rebuild)
- **Model:** `DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS` (6 shards) + `DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file`
- **Server Config:** `universal_server.py`, `ctx=4096`, `kv=f16`, `mode=balanced`, `EP=6`, `B70_DSV41_VRAM_LOG=1`, `B70_HOST_CACHE_MB=0`

## Managed CLI Capability Planning (`b70_cli plan`)

| `--slots` | Speculative Path | Warning Emitted | Banner |
|---:|---|---|---|
| `1` | `DSpark k=5` (`--draft ... --spec 5`) | None | `BALANCED | FP16 KV | XMX dense prefill (can change tokens) | DSpark k=5 | 6xB70 EP=6` |
| `32` | `plain` (no `--draft`) | `WARNING: Multi-slot DeepSeek-V4.1 (--slots 32) runs the plain target (auto-DSpark disabled; DSpark requires --slots 1).` | `BALANCED | FP16 KV | XMX dense prefill (can change tokens) | plain | 6xB70 EP=6` |
| `64` | `plain` (no `--draft`) | `WARNING: Multi-slot DeepSeek-V4.1 (--slots 64) runs the plain target (auto-DSpark disabled; DSpark requires --slots 1).` | `BALANCED | FP16 KV | XMX dense prefill (can change tokens) | plain | 6xB70 EP=6` |

Sanitized command (`slots=64`):

```text
/usr/bin/python3 <repo>/arcane/serve/universal_server.py --engine-bin <engine_b56a8655> --tokhelper native --on-card '' --model <models>/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf --model-name deepseek-v4.1-flash-1214-ud-iq2-xxs-00001-of-00006 --card 0 --cards 0,1,2,3,4,5 --ctx 4096 --kv f16 --host 127.0.0.1 --port 8001 --mode balanced --slots 64 --ple <models>/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file
```

## Live Multi-Slot HTTP Results (`universal_server.py`)

| Tier | Burst HTTP 200 | Total Tokens | Wall (s) | Agg tok/s | p50 / p95 / max (s) | Finish Reasons | Content / Reasoning Non-Empty |
|---:|---:|---:|---:|---:|---|---|---|
| `slots=32` | `32/32` | `768` | `5.033` | `152.59` | `4.508 / 4.978 / 5.027` | `{"length": 32}` | `0 / 32` |
| `slots=64` | `64/64` | `1536` | `7.833` | `196.11` | `6.234 / 7.741 / 7.82` | `{"length": 64}` | `0 / 64` |

## SSE Streaming, Mid-Flight Disconnect & Same-PID Follow-Ups

| Tier | SSE Stream | SSE Abort | Follow-Up (default, `max_tokens=32`) | Follow-Up (`enable_thinking=false`) | Resets / Orphans / Warns / Stderr Faults |
|---:|---|---|---|---|---|
| `slots=32` | `HTTP 200`, `20` events, `done=true`, `0.529s` | `HTTP 200`, `3` events, `aborted=true`, `0.161s` (`BrokenPipeError` logged) | `HTTP 200`, `29` tok, `finish=stop`, `content="OK."`, `reasoning_ne=true`, `0.787s` | `HTTP 200`, `1` tok, `finish=stop`, `content="OK"`, `0.064s` | `0 / 0 / 0 / 0` |
| `slots=64` | `HTTP 200`, `20` events, `done=true`, `0.546s` | `HTTP 200`, `3` events, `aborted=true`, `0.152s` (`BrokenPipeError` logged) | `HTTP 200`, `29` tok, `finish=stop`, `content="OK."`, `reasoning_ne=true`, `0.791s` | `HTTP 200`, `1` tok, `finish=stop`, `content="OK"`, `0.064s` | `0 / 0 / 0 / 0` |

Both tiers served `/health` with `continuous_batching=true`, `ready_replicas=1`, `wide_cone=1`, `wide_mask=1`, `slot_chunk=1`, `thinking_control=true`, `error_counts.worker_resets=0`, and `/v1/models` id `b70-model`.

## Per-Rank VRAM & Host RAM Headroom

| Tier | Loaded VRAM (GiB) | `r0..r5` Free (GiB) | `r0..r5` USM (GiB) | `min_free` (GiB) | Host `MemAvailable` before / min (MiB) |
|---:|---:|---|---|---:|---|
| `slots=32` | `159.55` | `{'r0': 4.9, 'r1': 5.493, 'r2': 5.312, 'r3': 5.086, 'r4': 5.303, 'r5': 4.857}` | `{'r0': 26.807, 'r1': 26.259, 'r2': 26.44, 'r3': 26.679, 'r4': 26.464, 'r5': 26.905}` | `4.857` | `5063.3 / 840.7` |
| `slots=64` | `160.45` | `{'r0': 4.77, 'r1': 5.372, 'r2': 5.191, 'r3': 4.895, 'r4': 5.127, 'r5': 4.649}` | `{'r0': 26.921, 'r1': 26.365, 'r2': 26.545, 'r3': 26.871, 'r4': 26.64, 'r5': 27.112}` | `4.649` | `6022.7 / 1914.3` |

## v1 Diagnostic Note

An initial harness pass (`v1`) passed `max_tokens=16` on the post-abort follow-up without inspecting `reasoning_content` or `usage.completion_tokens`. Because DeepSeek-V4.1 enables thinking by default (`thinking_control=true`), `v1` returned HTTP `200` in `0.439s` / `0.438s` with empty `message.content` (`non_empty=false`), matching the burst observation where `max_tokens=24` fell entirely inside `reasoning_content` (`32/32` and `64/64`). Re-running with `max_tokens=32` plus full field logging confirmed both default (`29` tok, `content="OK."`) and `enable_thinking=false` (`1` tok, `content="OK"`) succeed cleanly on the same child PID after client disconnect.

## Fault Gate

- `journal_ok`: `true`
- `journal_fault_count`: `0` (cursor spans both v1 and v2 runs)
- `stderr_fault_count`: `0`
- `total_new_gpu_faults`: `0`
- `dmesg_fault_delta`: `null` (`dmesg: read kernel buffer failed: Operation not permitted`)
