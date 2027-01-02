# `1× B70` (Card 4) Live Silicon Reverify: AI-5090 Wave HD (`906b552163`)

- **Wave:** `turind8-wave-hd-live-reverify`
- **Verdict:** **`10/10` PASS live on BMG-G31 silicon (`78.3 s`, `0` GPU faults)**
- **Server:** `universal_server.py` @ `906b552163` (HEAD `5e49dea0d1`) driving shipped `arcane-v2.11-universal` `bin/arcane` under clean `env -i` on Card 4 (`0000:a3:00.0`)

## Before vs After (`Wave HD 906b552163`)

| Fix Verified | Before | After (*live B70 silicon*) |
|---|---|---|
| Muse default DFlash-2 (`k=15`, no `--dflash-spec`) | Startup crash (`mtp=15 > 7`) | **PASS** (`7.84 s`, `spec=dflash2(k=15)`, `16.054 GiB`) |
| Muse `/v1/messages` `thinking=disabled` | `th=1` (`297 ch`) | **PASS** (`0` thinking blocks: text + auto/forced `tool_use`) |
| Muse `/v1/responses` `effort=none` | `['reasoning', 'message']` | **PASS** (`['message']` only, `0` reasoning) |
| Muse `/v1/responses` `effort=medium` `reasoning_tokens` | `0` | **PASS** (`reasoning_tokens=143`, `'391'`, `151` out tok) |
| Inkling `/v1/messages` `thinking=disabled` | `th=1` (`331 ch`), `['thinking','tool_use']` | **PASS** (`['text']` & spotless `['tool_use']`) |
| Inkling OpenAI `tool_call` raw tag leak | `<\|content_invoke_tool_json\|>...<\|end_message\|>` | **PASS** (`content=''`, exact 5 args, `leak=False`) |

## Detailed Checks

### Part 1: `Muse-Glimmer-1.5-30B-INT4-Q4_K + DFlash-2` (`k=15` default, `HC=1024`, `7/7` PASS)
- `default_k15_boot`: `READY in 7.84 s`, `spec=dflash2(k=15)`, `16.054 GiB` `fdinfo` → **PASS**
- `anth_thinking_disabled_text`: `HTTP 200`, `610.1 ms`, `['text']` (`0` th) → **PASS**
- `anth_stream_tool_auto`: `HTTP 200`, `482.3 ms` TTFT, `['text', 'tool_use']` (`0` th), exact 5 args → **PASS**
- `anth_stream_tool_forced`: `HTTP 200`, `497.5 ms` TTFT, `['text', 'tool_use']` (`0` th), exact 5 args → **PASS**
- `responses_effort_none`: `HTTP 200`, `477.0 ms`, `['message']` → **PASS**
- `responses_effort_medium`: `HTTP 200`, `1,092.8 ms`, `['reasoning', 'message']`, **`reasoning_tokens=143`**, `'391'` → **PASS**
- `responses_sse_tool_call`: `HTTP 200`, **`24.80 ms` TTFT**, `23` events, `['message', 'function_call']`, `wire/seq/delta==done=True`, `cached=912/912`, exact 5 args → **PASS**

### Part 2: `Inkling-2-Mini-UD-IQ4_XS + DFlash-2` (`k=7`, `HC=512 / INK_SNAP_MAX_MB=512`, `3/3` PASS)
- `anth_thinking_disabled_text`: `HTTP 200`, `651.6 ms`, `['text']` (`0` th) → **PASS**
- `anth_stream_tool_auto`: `HTTP 200`, `376.5 ms` TTFT, **`['tool_use']`** (spotless!), exact 5 args → **PASS**
- `openai_tool_call_no_leak`: `HTTP 200`, `finish_reason=tool_calls`, exact 5 args, **`raw_tag_leak_found=False`**, **`content=''`** → **PASS**

## Hygiene

- `total_process_elapsed_s=78.3 s` | `mem_before=5,201.5` / `mem_min=4,346.6` / `mem_after=5,179.1 MiB` | `swap_after=22,256.3 MiB`
- `SIGTERM` Muse `0.614 s` (`rc=0`, `0` orphans between parts) / Inkling `0.664 s` (`rc=0`, `0` orphans after exit), `zero_repo_edits=true`, `zero_compiles=true`, local lab dirty files: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`): **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted`).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
