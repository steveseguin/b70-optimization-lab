# `2× B70 TP2` (Cards `4+5`) `Gemma-4-26B-A4B-it-UD-Q8_K_XL` Coding-Agent E2E

- **Wave:** `turind8-gemma4-26b-tp2-v211-coding-e2e`
- **Server:** `universal_server.py` @ `>=7630c28674` (Wave HB, HEAD `771aaa0433`) driving shipped `arcane-v2.11-universal` `bin/arcane` under clean `env -i`
- **Topology:** `2× B70 TP2` Direct GPU P2P AllReduce (`0000:a3:00.0` + `0000:e3:00.0`, static per-rank KV, `ctx=32768`, `kv=q8_0`, `mode=balanced`, `B70_HOST_CACHE_MB=1024`)
- **Load / VRAM:** **`354.11 s`** (spinning HDD; `352.51 s` engine log), **`15.246 GiB / 15.246 GiB`** `fdinfo` (`30.492 GiB` total = **`~16.6 GiB` FREE per B70 card!**)

## TP2 vs Single-Card (`3fc84dced2`)

| Config | Per-Card VRAM (`fdinfo`) | Load (`s`) | Result |
|---|---:|---:|---|
| `1× B70` Card 4 (`3fc84dced2`) | `26.308 GiB` | `349.52` | `HTTP 502` `VMM device VRAM reserve exceeded` (`34,219` tok) |
| **`2× B70 TP2` Cards `4+5`** (*this run*) | **`15.246 / 15.246 GiB`** | `354.11` | **PASS** (`29.21×` warm `26K` cache, `45.2–45.8 t/s`, `24/24` AST PASS, `0` faults) |

## Critical `gemma4` Parser Bugs Caught for AI-5090 (Model Got 100% of Args Right!)

1. **`tool_dialect="gemma4"` missed ALL `6/6` tool calls across Anthropic, Codex, and OpenAI:**
   - The model emitted exact verbatim 5-arg JSON wrapped in:
     `<|tool_call|>call:report_defect{error_code:<|"|>ERR-32K-7419-ORBIT<|"|>,...}<|tool_call|>` *(notice the **closing** tag is `<|tool_call|>`!)*.
   - **Smoking gun (`universal_server.py:144`):** `"gemma4": ("<|tool_call>", "<tool_call|>")` — missing `|` before `>` on the open tag! All `6/6` calls were left unparsed as plain text (`blocks=['text']`, `tool_name=None`, `finish_reason='stop'`).
2. **Empty thought-channel header leaked verbatim:**
   - Every text response started with `<|channel>thought\n<channel|>`. On `anth/on` (`thinking=enabled`), it emitted `<|channel>thought\n<channel|>391` with `thinking_blocks=0` (`pass=False`).

## Exact `Catalog.cs` KV Sizing (`Gemma-4-26B-A4B`, `q8_0`, `swa_tail=1`)

- Observed `[Gemma4-HC]` delta for `T1` (`pos=25,648`, `2` entries: prefill + finish): **`744.0 MiB`** (~`372.0 MiB`/entry = **`15,208.8 B/tok`** = `~14.5 KiB/tok`!).
- Peak ring usage hit **`966.9 MiB / 1,024 MiB`** (`evictions=12` on `T2`, `14` on `T3`) — **`98.99%` / `98.68%` warm hit rate**!
- **Recommended `Catalog.cs`:** `B70_HOST_CACHE_MB >= 1024` for single-session `26K` warm cache; **`>= 2048`** for multi-turn `32K` without eviction.

## Per-API Results

### 1. Anthropic `/v1/messages` (Claude Code)
- `thinking=disabled`: `HTTP 200`, `511.8 ms`, `th=0`, leaked `<|channel>` header → **PASS** (text present, 0 th)
- `thinking=enabled`: `HTTP 200`, `106.3 ms`, `th=0`, `'<|channel>thought\n<channel|>391'` → **FAIL** (channel not split)
- `stream_tool_auto` / `stream_tool_forced` / `nonstream_tool_auto`: `HTTP 200` (`164.9 / 167.0 ms` TTFT), **`blocks=['text']`**, all 5 args present in raw `<|tool_call|>...<|tool_call|>` → **FAIL** (parser miss)

### 2. OpenAI `/v1/responses` (Codex Wave HB)
- `plain_text`: `HTTP 200`, `307.1 ms`, `items=['message']`, leaked `<|channel>` header → **PASS**
- `flat_function_tool_call`: `HTTP 200`, `1,404.6 ms`, `cached=379/379`, `items=['message']` → **FAIL** (parser miss; roundtrip skipped)
- `stream_tool_call`: `HTTP 200`, `8.54 ms` TTFT, `120` events, `seq=True`, `cached=379/379`, `wire=False` → **FAIL** (parser miss)

### 3. OpenAI `/v1/chat/completions` (`~26K`, `HC=1024 MiB`, `swa_tail=1`)
| Turn | `pt` | `cached` | TTFT (`ms`) | `hc_restore` | Decode (`t/s`) | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `T1` cold audit | `25,597` | `0 (0.0%)` | `20,704.0` | `—` | **`45.22`** | `stop` / **PASS** |
| `T2` `ShardAllocator` | `25,859` | **`25,597 (98.99%)`** | **`708.7` (`29.21×`)** | `31.69 ms` | **`45.76`** | **`24/24` AST PASS** |
| `T3` `report_defect` | `26,206` | **`25,859 (98.68%)`** | **`867.7` (`23.86×`)** | `24.65 ms` | **`45.30`** | `stop` / **FAIL** (parser miss) |

## Hygiene

- `load_s=354.11 s` | `total_process_elapsed_s=396.32 s` | `mem_before=4,593.5` / `mem_min=4,246.0` / `mem_after=6,540.2 MiB` | `swap_after=22,256.3 MiB`
- `SIGTERM 0.814 s` (`rc=0`, `orphans=0`), `zero_repo_edits=true`, `zero_compiles=true`, local lab dirty files: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`): **`journal_fault_delta=0`** across both cards. `dmesg_fault_delta=null` (`Operation not permitted`).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
