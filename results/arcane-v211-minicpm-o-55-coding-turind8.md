# `1× B70` (Card 4) `MiniCPM-o-5_5-Q4_K_M` All-3-API Coding E2E

- **Wave:** `turind8-minicpm-o55-v211-coding-e2e` *(authorized fallback for `turind8-glm47-flash-v211-coding-e2e`: `GLM-4.7-Flash` and `Gemma-4-12B` absent on TurinD8)*
- **Server:** `universal_server.py` @ `906b552163` (Wave HD, HEAD `bd611e5733`) driving shipped `arcane-v2.11-universal` `bin/arcane` under clean `env -i`
- **Model:** `MiniCPM-o-5_5-Q4_K_M.gguf` (`20 GiB` NVMe, `arch=qwen35moe`, `L=40`, `gdn_stack=30`, `kv=q8_0`, `mode=balanced`, `ctx=32768`, `B70_HOST_CACHE_MB=1024`)
- **Card 4 (`0000:a3:00.0`):** loaded in **`10.21 s`**, **`20.386 GiB`** `fdinfo` (`20.28 GiB` engine log)

## Key Real-Silicon Findings for AI-5090 / Arcane Desktop

1. **Duplicate `<function=report_defect>` header broke ALL `6/6` tool calls:**
   - Across Anthropic (`3/3`), Codex (`2/2`), and OpenAI `T3` (`1/1`), the model emitted all 5 exact verbatim args wrapped as:
     `<tool_call>\n<function=report_defect>\n<function=report_defect>\n<parameter=file_path>...</parameter></function></tool_call>`.
   - `tool_dialect="chatml_qwen"` left all `6/6` unparsed as plain text (`blocks=['text']`, `tool_name=None`, `finish_reason='stop'`).
2. **Short prompts hit `100%` prefix cache (`356/356`), `24K` returned `cached=0%` (`HC=1024`):**
   - `resp/ns_reason` hit `23/23` and `resp/ns_tool` / `resp/sse_tool` hit **`356/356` (`5.58 ms` TTFT)**.
   - Yet `24K` `T2`/`T3` returned `cached=0%`, even though pure full-attention `q8_0` KV (`10` layers, `H_kv=2`, `HD=256`) is only **`246.2 MiB`** (`340.0 MiB` at `32K`). Recommend checking 30-layer GDN state snapshot sizing and setting `B70_HOST_CACHE_MB >= 2048` in Desktop.
3. **Thinking toggles & Codex `reasoning_tokens` telemetry passed `4/4`:**
   - Anthropic `thinking=disabled` (`309.4 ms`, `['text']`) & `thinking=enabled` (`1,514.3 ms`, `454 ch`, `'391'`), Codex `effort=none` (`190.5 ms`, `['message']`) & `effort=medium` (`1,475.0 ms`, **`reasoning_tokens=195`**, `'391'`).

## Per-API Results

### 1. Anthropic `/v1/messages` (Claude Code)
- `thinking=disabled`: `HTTP 200`, `309.4 ms`, `['text']` (`0` th) → **PASS**
- `thinking=enabled` (`256`): `HTTP 200`, `1,514.3 ms`, `['thinking','text']` (`454` ch, `'391'`) → **PASS**
- `stream_tool_auto` / `stream_tool_forced` / `nonstream_tool_auto`: `HTTP 200` (`132.3 / 115.0 ms` TTFT), `['text']` (duplicate `<function=...>`) → **FAIL** (parser miss)

### 2. OpenAI `/v1/responses` (Codex Wave HB+HD)
- `plain_text` (`effort=none`): `HTTP 200`, `190.5 ms`, `['message']` → **PASS**
- `reasoning_toggle` (`effort=medium`): `HTTP 200`, `1,475.0 ms`, `['reasoning','message']`, **`reasoning_tokens=195`**, `'391'`, `cached=23/23` → **PASS**
- `flat_function_tool_call` / `stream_tool_call`: `HTTP 200`, **`cached=356/356`**, `['message']` (duplicate `<function=...>`) → **FAIL** (parser miss)

### 3. OpenAI `/v1/chat/completions` (`24K`, `HC=1024 MiB`)
| Turn | `pt` | `cached` | TTFT (`ms`) | Decode (`t/s`) | Verdict |
|---|---:|---:|---:|---:|---|
| `T1` cold audit | `23,726` | `0 (0.0%)` | `5,838.1` | **`57.10`** | `stop` / **PASS** |
| `T2` `ShardAllocator` | `23,951` | `0 (0.0%)` | `6,016.9` | **`57.72`** | **`24/24` AST PASS** |
| `T3` `report_defect` | `24,243` | `0 (0.0%)` | `8,498.7` | *withheld* (`17.33 ms` burst) | `stop` / **FAIL** (duplicate `<function=...>`) |

## Hygiene

- `load_s=10.21 s` | `total_process_elapsed_s=46.27 s` | `mem_before=5,041.7` / `mem_min=3,332.3` / `mem_after=4,936.7 MiB` | `swap_after=22,256.3 MiB`
- `SIGTERM 0.714 s` (`rc=0`, `orphans=0`), `zero_repo_edits=true`, `zero_compiles=true`, local lab dirty files: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`): **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted`).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
