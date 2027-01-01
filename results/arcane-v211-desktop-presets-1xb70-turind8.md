# `1× B70` (`card0`) Arcane Desktop Warm-Cache Presets Live Verification

- **Wave:** `turind8-1xb70-desktop-presets-live-verify`
- **Host / Topology:** `steve-TURIND8-2L2T` post-card-move dedicated **`1× Intel Arc Pro B70 32 GiB`** (`card0` / `renderD128` / `pci-0000:03:00.0`, `ZE_AFFINITY_MASK=0`)
- **Stack:** `universal_server.py @ 7d5f6ff3b6` (`python3 -I -B`, clean `env -i`) driving shipped `arcane-v2.11-universal` `bin/arcane` (`621bfc1ca1f6...`, zero compiles, zero local lab edits)
- **Verdict:** **Inkling-2-Mini `12/12` PERFECT PASS (`99.42%` / `98.70%` warm cache, `13.80×` / `17.56×` TTFT speedup, `0` leaks)**; **Qwen3.8-27B `HC=4096` SMOKING GUN (still `0.0%` cached despite `VmRSS` climbing `215.3 → 4,203.8 MiB`!)**

## Before vs After (`Catalog.cs` Desktop Presets)

| Model & Preset | Metric | Before | After (*live `card0`*) |
|---|---|---:|---:|
| **`Inkling-2-Mini + DFlash-2 k=7`** | `B70_HOST_CACHE_MB / INK_SNAP_MAX_MB` | `512 / 512` (waiver) | **`1536 / 1536`** |
| `Inkling-2-Mini` `T2` (`25.6K`) | Warm cache `%` / TTFT (`ms`) | `0.0%` / `19,942.9` | **`99.42%` / `1,537.3` (`13.80×`)** |
| `Inkling-2-Mini` `T3` (`25.9K`) | Warm cache `%` / TTFT (`ms`) | `0.0%` / `20,350.3` | **`98.70%` / `1,208.1` (`17.56×`)** |
| `Inkling-2-Mini` `anth/off` | Thinking blocks emitted | `1` (ignored!) | **`0`** (**PASS**) |
| `Inkling-2-Mini` raw tags | `<\|content_invoke_tool_json\|>` leaks | `1` (`T3`) | **`0/12`** (**PASS**) |
| **`Qwen3.8-27B-Q4_K_M` (`kv=q8_0`)** | `B70_HOST_CACHE_MB` | `1024` | **`4096`** |
| `Qwen3.8-27B` `T2` (`23.8K`) | Warm cache `%` / TTFT (`ms`) | `0.0%` / `83,317.6` | **`0.0%` / `77,888.1` (`0.99×`)** |
| `Qwen3.8-27B` `T3` (`24.1K`) | Warm cache `%` / TTFT (`ms`) | `0.0%` / `85,889.3` | **`0.0%` / `81,107.4` (`0.95×`)** |
| `Qwen3.8-27B` `VmRSS` | `READY → T1 → T2 → T3` (`MiB`) | *untracked* | **`215.3 → 1,514.9 → 3,391.2 → 4,203.8`** |

## Key Findings

1. **`Inkling-2-Mini` (`HC=1536, INK_SNAP_MAX_MB=1536`) is `12/12` SHIP-READY:**
   - Engine logged `snapshot: 25453 positions kept (1034.4 MiB, 0.241 s)` → restored **`25,453 / 25,601` in `0.123 s`** (`T2`) and **`25,601 / 25,937` in `0.122 s`** (`T3`).
   - DFlash-2 (`k=7`): `T1` `53.1%` kept (`3.43` tok/chk), `T2` `74.9%` kept (`5.46` tok/chk), `T3` `61.4%` kept (`4.45` tok/chk).
   - **SSE buffering note:** `T1` (`ct=160`, `77.42 ms` burst) is withheld as `null`; `T2` reported `475.37 t/s` over `767.83 ms` (partially buffered inside `ttft_ms=1,537.27 ms`; true end-to-end decode over `total_ms=2,305.26 ms` after `0.123 s` restore is `~200 t/s`, matching the `210.90 t/s` baseline); `T3` measured `297.98 t/s`.
   - Zero raw dialect tag leaks across all `12/12` calls, spotless `['tool_use']` on all `3/3` Anthropic tool calls, `th=0` on `thinking=disabled`, and `4/4` Codex `/v1/responses` (`ARC-8821`, `fc_*`/`call_*`, monotonic SSE).
   - Minor note: even without passing `--kv q8_0`, `bin/arcane` logs `WARN: --kv q8_0 ignored (FP16 KV)` under `--mode balanced` and loads `kv=f16`.

2. **SMOKING GUN — `Qwen3.8-27B` `HC=4096` does NOT fix `24K` warm cache:**
   - Exact `23,661`-token dense `q8_0` KV is `3,142.4 MiB`, which fits inside `B70_HOST_CACHE_MB=4096`.
   - Engine `VmRSS` climbed **`215.3 → 1,514.9 → 3,391.2 → 4,203.8 MiB`** across `T1 → T2 → T3`, proving the `qwen35` host prefix cache **IS storing**, yet `cached=0 (0.0%)` on both `T2` and `T3`!
   - The **exact same runner and prompt** hit `99.42%` / `98.70%` on `Inkling-2-Mini`, ruling out a runner prompt-mismatch bug. This matches the `qwen35`/`qwen35moe` `24K` store-without-restore bug being investigated on `MiniCPM-o 5.5`!
   - Also confirmed: all **`5/5`** unforced `auto` tool calls on `Qwen3.8-27B` (OpenAI `T3`, Anthropic stream/non-stream, Responses non-stream/SSE) emitted `report_defect({})`, while forced `tool_choice` returned exact verbatim 5 args (`['tool_use', 'text']`).

## Detailed API Checks

### Part 1: `Qwen3.8-27B-Q4_K_M` (`card0`, `9.53 s` load, `19.153 GiB` `fdinfo`)
- **OpenAI `24K`:** `T1` (`pt=23,661`, `0%`, `76.91 s`, `17.27 t/s`, **PASS**), `T2` (`pt=23,812`, `0%`, `77.89 s`, `17.63 t/s`, **`24/24` AST PASS**), `T3` (`pt=24,091`, `0%`, `81.11 s`, `tool_calls`, `args={}` → **FAIL**).
- **Anthropic `/v1/messages`:** `anth_off` (`th=0`, **PASS**), `anth_on` (`th=1`, `'391'`, **PASS**), `stream_tool_auto` (`args={}`), `stream_tool_forced` (`exact=True`, `['tool_use', 'text']`), `nonstream_tool_auto` (`args={}`).
- **Codex `/v1/responses`:** `resp_ns_text` (**PASS**), `resp_ns_tool` (`id_ok=True`, `args={}`), `resp_ns_roundtrip` (`ARC-8821`, `1,399.15 ms`, **PASS**), `resp_sse_tool` (`ttft=865.83 ms`, `wire=True`, `seq=True`, `args={}`).

### Part 2: `Inkling-2-Mini-UD-IQ4_XS + DFlash-2 k=7` (`card0`, `56.54 s` load, `20.031 GiB` `fdinfo`)
- **OpenAI `24K`:** `T1` (`pt=25,453`, `0%`, `21.22 s`, `fin=length`, **PASS**), `T2` (`pt=25,601`, **`99.42%`**, **`1.54 s`**, **`24/24` AST PASS**), `T3` (`pt=25,937`, **`98.70%`**, **`1.21 s`**, **`297.98 t/s`**, **`exact=True`**, `0` leaks → **PASS**).
- **Anthropic `/v1/messages` (`5/5` PASS):** `anth_off` (`th=0`), `anth_on` (`th=1`, `'391'`), `stream_tool_auto` / `stream_tool_forced` / `nonstream_tool_auto` (all spotless `['tool_use']`, **`exact=True`**, `0` leaks).
- **Codex `/v1/responses` (`4/4` PASS):** `resp_ns_text` (`['message']`), `resp_ns_tool` (`fc_*`/`call_*`, **`exact=True`**), `resp_ns_roundtrip` (`ARC-8821`, `607.53 ms`), `resp_sse_tool` (`ttft=1,014.96 ms`, `wire=True`, `seq=True`, **`exact=True`**).

## Hygiene

- `total_process_elapsed_s=371.10 s` | `mem_before=13,527.0` / `mem_min=8,867.6` / `mem_after=13,565.8 MiB` | `swap_after=36,864.0 MiB`
- `SIGTERM`: Part 1 `0.464 s` (`rc=0`, `0` orphans) | Part 2 `0.714 s` (`rc=0`, `0` orphans)
- `zero_repo_edits=true`, `zero_compiles=true`, local lab dirty files: `0`
- `journalctl -k --after-cursor` (baseline `i=7c22b5`): **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted`).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
