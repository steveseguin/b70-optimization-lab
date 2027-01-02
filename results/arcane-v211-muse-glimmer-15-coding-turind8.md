# `1× B70` (Card 4) `Muse-Glimmer-1.5-30B` All-3-API Coding E2E & 4-Way Flagship Matrix

- **Wave:** `turind8-muse-glimmer-15-v211-coding-e2e`
- **Server:** `universal_server.py` @ `>=7630c28674` (Wave HB, HEAD `a97ca1aa2f`) driving shipped `arcane-v2.11-universal` `bin/arcane` (`621bfc1ca1f6...`) under clean `env -i`
- **Model:** `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` + `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`--dflash-spec 7` workaround, `kv=q8_0`, `mode=balanced`, `ctx=32768`, `B70_HOST_CACHE_MB=1024`)
- **Card 4 (`0000:a3:00.0`):** loaded in **`8.03 s`**, **`16.210 GiB`** `fdinfo` (**smallest VRAM footprint of all 4 flagships!**)

## 4-Way Tier-1 Single-Card Flagship Coding Matrix (`1× B70` Card 4, `env -i`)

| Model | Load / VRAM | KV / HC (`MiB`) | Anth `off` | Anth `tools` | Codex `/v1/responses` | OpenAI `T1 → T2` TTFT (`cached %`) | `T2` Decode (`t/s`) | `T2` AST / `T3` Tool |
|---|---:|---|---:|---:|---|---:|---:|---|
| **`Qwen4-35B-A3B-XeBit4 + DBlaze-V4`** (`4ed8b483` / `a97ca1aa`) | `14.01 s` / `20.21 GiB` | `q8_0` / `1024` | PASS | **`3/3`** | **`6/6` PASS** | `3,089.3 →` **`344.5 ms`** (`99.24%`, `8.97×`) | **`472.53`** | `24/24` / **PASS** |
| **`Muse-Glimmer-1.5-30B + DFlash-2 (k=7)`** (*this run*) | **`8.03 s`** / **`16.21 GiB`** | `q8_0` / `1024` | FAIL (`th=1`) | **`3/3`** | `3/4` (`ns_text` rsn) | `12,287.9 →` **`395.4 ms`** (**`98.99%`, `31.07×`!**) | **`200.10`** | `24/24` / **PASS** |
| **`Inkling-2-Mini-UD-IQ4_XS + DFlash-2 (k=7)`** (`97e6c80b`) | `56.84 s` / `20.03 GiB` | `f16`* / `512`* | FAIL (`th=1`) | **`3/3`** | — | `19,724.0 → 19,942.9 ms` (`0%`*) | **`210.90`** | `24/24` / **PASS** |
| **`Qwen3.8-27B-Q4_K_M` plain** (`987ba6d2`) | `9.63 s` / `19.15 GiB` | `q8_0` / `1024` | PASS | `1/3` (forced) | — | `81,720.0 → 83,317.6 ms` (`0%`, `3.08 GiB` KV) | `17.38` | `24/24` / FAIL (`{}`) |

> `*` Inkling-2-Mini ran under a temporary RAM-safety waiver (`INK_SNAP_MAX_MB=512`, skipping `981–1,000 MiB` `24K` snapshots) and ignored `--kv q8_0` → fell back to `f16`. All 4 flagships used identical prompt text (`pt_t1 = 20,976` Muse / `23,726` Qwen3.8 / `23,745` Inkling / `24,197` Qwen4) and recorded `journal_fault_delta=0`.

## Critical Bugs Caught for AI-5090 / Arcane Desktop

1. **Startup crash when omitting `--dflash-spec` on Muse-Glimmer-1.5 + DFlash-2 (`universal_server.py:8359`):**
   - `bin/arcane` upgraded Muse's `bal_m16_q4k` default draft depth to **`15`** (`@@READY reported spec='dflash2' mtp=15, requested 15`), **but** `universal_server.py:8359` still hardcodes **`1 <= depth <= 7`** → instant startup crash (`RuntimeError: ... Rebuild the worker`). Workaround: pass `--dflash-spec 7` (loaded cleanly in `8.03 s`).
2. **`thinking={"type":"disabled"}` & `reasoning={"effort":"none"}` ignored on Muse-Glimmer-1.5:**
   - All `4/4` disabled Anthropic calls emitted thinking blocks (`anth/off`: `1` block / `297` ch → `pass=False`; tool calls emitted `['thinking', 'text', 'tool_use']`), and Codex `/v1/responses` `plain_text` (`effort='none'`) emitted `['reasoning', 'message']` → `pass=False`.

## Exact `Catalog.cs` KV Sizing (`Muse-Glimmer-1.5`, `q8_0`)

- Full-attention `q8_0` upper bound (`L=52, H_kv=2, HD=128`): **`28,288 B/tok` (`27.6 KiB/tok`)** → `21K = 565.9 MiB`, `24K = 647.5 MiB`, `32K = 884.0 MiB`.
- Observed `[Muse-HC]` delta for `T1` (`pos=21,025`, `2` entries: prefill + finish): **`446.1 MiB`** (~`223.1 MiB` per entry); ring peak hit **`989.7 MiB / 1,024 MiB`** (`evictions=10` on `T2`, `14` on `T3`).
- **Recommended `Catalog.cs`:** `B70_HOST_CACHE_MB >= 1024` for `24K` single-session warm cache; **`>= 2048`** for multi-turn `32K` without evicting older entries.

## Per-API Results

### 1. Anthropic `/v1/messages` (Claude Code)
- `thinking=disabled`: `HTTP 200`, `852.3 ms`, `1` thinking (`297` ch) → **FAIL** (toggle ignored)
- `thinking=enabled` (`256`): `HTTP 200`, `1,376.1 ms`, `1` thinking (`645` ch), `'391'` → **PASS**
- `stream_tool_auto`: `HTTP 200`, `484.8 ms` TTFT, `['thinking','text','tool_use']`, exact 5 args → **PASS**
- `stream_tool_forced`: `HTTP 200`, `498.8 ms` TTFT, `['thinking','text','tool_use']`, exact 5 args → **PASS**
- `nonstream_tool_auto`: `HTTP 200`, `973.0 ms`, `['thinking','text','tool_use']`, exact 5 args → **PASS**

### 2. OpenAI `/v1/responses` (Codex Wave HB `7630c28674`)
- `plain_text` (`effort=none`): `HTTP 200`, `517.8 ms`, `['reasoning','message']` → **FAIL** (effort=none ignored)
- `flat_function_tool_call`: `HTTP 200`, `960.5 ms`, `fc_*`/`call_*`, exact 5 args, **`cached=912/912`** → **PASS**
- `multiturn_function_call_output`: `HTTP 200`, `437.5 ms`, **`cached=912/1,107`**, `'Defect reported: ARC-8821'` → **PASS**
- `stream_tool_call` SSE: `HTTP 200`, **`36.28 ms` TTFT**, `37` events, `wire/seq/usage/delta==done=True`, **`cached=912/912`** → **PASS**

### 3. OpenAI `/v1/chat/completions` (`~21K` Muse tokens, `HC=1024 MiB`)
| Turn | `pt` | `cached` | TTFT (`ms`) | `hc_restore` | Decode (`t/s`) | DFlash-2 (`k=7`) | Verdict |
|---|---:|---:|---:|---:|---:|---|---|
| `T1` cold audit | `20,976` | `0 (0.0%)` | `12,287.9` | `—` | **`189.44`** | `73.2%` kept | `stop` / **PASS** |
| `T2` `ShardAllocator` | `21,190` | **`20,976 (98.99%)`** | **`395.4` (`31.07×`)** | `55.52 ms` | **`200.10`** | **`85.7%` kept** | **`24/24` AST PASS** |
| `T3` `report_defect` | `21,465` | **`21,190 (98.72%)`** | **`455.9` (`26.96×`)** | `55.39 ms` | **`176.13`** | `72.3%` kept | `tool_calls` / **PASS** |

## Hygiene

- `load_s=8.03 s` | `total_process_elapsed_s=35.18 s` | `mem_before=4,342.2` / `mem_min=2,705.0` / `mem_after=4,195.7 MiB` | `swap_after=22,256.3 MiB`
- `SIGTERM 0.664 s` (`rc=0`, `orphans=0`), `zero_repo_edits=true`, `zero_compiles=true`, local lab dirty files: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`): **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted`).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
