# `6× B70` Crown-Jewel Coding-Agent E2E: `DeepSeek-V4.1-Flash-1214` (`UD-IQ2_XXS` + `DSpark k=5`)

- **Wave:** `turind8-deepseek-v41-6x-v211-coding-e2e`
- **Verdict:** **`13/13` PERFECT PASS across ALL 3 coding-agent APIs (`0` GPU faults across all 6 cards!)**
- **Server:** `universal_server.py` @ `906b552163` (`python3 -B`, clean `env -i`, HEAD `173db7d899`) driving shipped `arcane-v2.11-universal` `bin/arcane`
- **EP6 Topology:** `blocks=0-7|8-13|14-19|20-27|28-31|32-39`, `experts=64×6`, `dspark=22/22/21/21/21/21`, `p2p_edges=30/30`, `ctx=65536`, `kv=fp4`, `HC=1024 MiB`
- **Load / VRAM:** **`47.05 s`** (`45.77 s` engine log), **`167.253 GiB`** `fdinfo` (`r0=28.05`, `r1=27.51`, `r2=27.64`, `r3=27.80`, `r4=27.60`, `r5=28.66 GiB`)
- **DSpark (`k=5`):** `252` verify steps, `1,290` drafted, **`1,110` accepted (`86.0%`)**, **`5.40` tok/step**, `0` empty drafts (`draft=0.850 s`, `verify=8.600 s`)

## 1. Claude Code `POST /v1/messages` (`5/5` PASS)

| Check | HTTP | TTFT / Total (`ms`) | Blocks | Verdict |
|---|---:|---:|---|---|
| `thinking=disabled` | `200` | `—` / `1528.7` | `['text']` (`0` th) | **PASS** |
| `thinking=enabled` (`256`) | `200` | `—` / **`414.0`** | `['thinking', 'text']` (`36` ch, `'391'`) | **PASS** |
| `stream_tool_auto` | `200` | `371.0` / `1380.3` | `['text', 'tool_use']` (`\n\n` prefix), exact 5 args | **PASS** |
| `stream_tool_forced` | `200` | `298.7` / `1302.8` | `['text', 'tool_use']` (`\n\n` prefix), exact 5 args | **PASS** |
| `nonstream_tool_auto` | `200` | `—` / `1002.0` | **`['tool_use']`**, exact 5 args | **PASS** |

## 2. Codex CLI `POST /v1/responses` (`5/5` PASS)

| Check | HTTP | TTFT / Total (`ms`) | Key Details | Verdict |
|---|---:|---:|---|---|
| `plain_text` (`effort=none`) | `200` | `—` / `484.3` | `['message']`, `completed` | **PASS** |
| `reasoning_toggle` (`effort=medium`) | `200` | `—` / **`155.1`** | `['reasoning', 'message']`, **`reasoning_tokens=14`**, `'391'`, `cached=41/41` | **PASS** |
| `flat_function_tool_call` | `200` | `—` / `1002.6` | `['function_call']`, `fc_*`/`call_*`, exact 5 args, `cached=542/542` | **PASS** |
| `multiturn_function_call_output` | `200` | `—` / `852.2` | `cached=542/740`, `'Ticket: ARC-8821'` | **PASS** |
| `stream_tool_call` SSE | `200` | **`2.70`** / `1001.9` | `13` events, `wire/seq/usage/delta==done=True`, `cached=542/542` | **PASS** |

## 3. OpenCode / Cursor `POST /v1/chat/completions` (`22K`, `HC=1024 MiB`, `kv=fp4`, `3/3` PASS)

| Turn | `pt` | `cached` | TTFT (`ms`) | Speedup | Decode (`t/s`) | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `T1` cold audit | `21,600` | `0 (0.0%)` | `6,085.1` | `1.00×` | **`123.66`** | `stop` / **PASS** |
| `T2` `ShardAllocator` | `21,822` | **`21,640 (99.17%)`** | **`153.12`** | **`39.74×`** | **`149.94`** | **`24/24` AST PASS** |
| `T3` `report_defect` | `22,107` | **`21,997 (99.50%)`** | **`157.33`** | **`38.68×`** | **`155.19`** | `tool_calls` / **PASS** |

## Hygiene

- `load_s=47.05 s` | `total_process_elapsed_s=69.33 s` | `mem_before=3,930.6` / `mem_min=1,673.6` / `mem_after=7,552.5 MiB` | `swap_after=19,105.5 MiB`
- `SIGTERM 1.215 s` (`rc=0`, `orphans=0`), `zero_repo_edits=true`, `zero_compiles=true`, local lab dirty files: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`): **`journal_fault_delta=0`** across all 6 cards. `dmesg_fault_delta=null` (`Operation not permitted`).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
