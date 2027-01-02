# Live B70 Silicon Reverify: AI-5090 Wave HF-1 (`5df011971e`)

- **Wave:** `turind8-wave-hf1-live-reverify`
- **Verdict:** **`18/18` PERFECT PASS live on BMG-G31 silicon (`431.98 s`, `0` GPU faults across all cards!)**
- **Server:** `universal_server.py` @ `5df011971e` (**`python3 -I -B` isolated mode**, clean `env -i`) driving shipped `arcane-v2.11-universal` `bin/arcane`

## Before vs After (`Wave HF-1 5df011971e`)

| Fix Verified | Before | After (*live B70 silicon*) |
|---|---|---|
| MiniCPM-o 5.5 tool calls (duplicate `<function=...>`) | `0/6` parsed (`396c53f63`) | **`6/6` SPOTLESS** `['tool_use']` / `['function_call']` + `ARC-8821` + `20.9 ms` SSE |
| MiniCPM-o 5.5 4-tower `python3 -I` `/v1/realtime` | `HTTP 501` (`173db7d89`) | **`HTTP 101 OK`** (`has_video=True`, `policy="full"`) |
| Gemma 4 26B-A4B TP2 tool calls (`<\|tool_call\|>`) | `0/6` parsed (`5e49dea0d`) | **`6/6` SPOTLESS** `['tool_use']` / `['function_call']` + `ARC-8821` + `33.63 ms` SSE |
| Gemma 4 `<\|channel>thought\n<channel\|>` leak | leaked on every text output | **`0/10` leaks** across all Anthropic/Codex/OpenAI calls |

## Detailed Results

### Part 1a: `MiniCPM-o-5_5-Q4_K_M` Text (Card 4, `10.41 s` load, `20.136 GiB` `fdinfo`, `7/7` PASS)
- Anthropic `stream_tool_auto` / `stream_tool_forced` / `nonstream_tool_auto`: **`['tool_use']`**, `raw=''`, exact 5 args → **3/3 PASS**
- Codex `resp_ns_tool`: **`['function_call']`**, `fc_*`/`call_*`, exact 5 args → **PASS**
- Codex `resp_ns_roundtrip`: `'Defect reported successfully. Ticket ARC-8821 created with status open.'` → **PASS**
- Codex `resp_sse_tool`: **`20.90 ms` TTFT**, `wire=True`, `seq=True`, exact 5 args → **PASS**
- OpenAI `oai_tool_call`: **`finish_reason=tool_calls`**, `content=''`, exact 5 args → **PASS**

### Part 1b: `MiniCPM-o-5_5` Full 4-Tower Under `python3 -I -B` (Card 4, `32.01 s` load, `24.156 GiB` `fdinfo`, `1/1` PASS)
- `GET /v1/realtime`: **`HTTP 101 OK`**, `session.created`, `has_video=True`, `policy="full"` → **PASS**

### Part 2: `Gemma-4-26B-A4B-it-UD-Q8_K_XL` `2× B70 TP2` (Cards `4+5`, `360.90 s` load, `13.877 / 13.877 GiB` `fdinfo`, `10/10` PASS)
- `anth_thinking_disabled` / `anth_thinking_enabled` (`'391'`, empty model thought → `th=0`) / `resp_ns_text`: **`0` channel leaks** → **3/3 PASS**
- Anthropic `stream_tool_auto` / `stream_tool_forced` / `nonstream_tool_auto`: **`['tool_use']`**, `raw=''`, exact 5 args, `0` leaks → **3/3 PASS**
- Codex `resp_ns_tool` (`['function_call']`) + `resp_ns_roundtrip` (`ARC-8821`) + `resp_sse_tool` (**`33.63 ms` TTFT**): `0` leaks → **3/3 PASS**
- OpenAI `oai_tool_call`: **`finish_reason=tool_calls`**, `content=''`, exact 5 args, `0` leaks → **PASS**

## Hygiene

- `total_process_elapsed_s=431.98 s` | `mem_before=6,157.7` / `mem_min=4,200.3` / `mem_after=7,366.4 MiB` | `swap_after=22,086.6 MiB`
- `SIGTERM` 1a `0.564 s` (`0` orphans) / 1b `0.664 s` (`0` orphans) / 2 `0.764 s` (`0` orphans), `zero_repo_edits=true`, `zero_compiles=true`, local lab dirty files: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`): **`journal_fault_delta=0`** across all cards. `dmesg_fault_delta=null` (`Operation not permitted`).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
