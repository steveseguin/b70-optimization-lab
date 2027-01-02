# `1× B70` (Card 4) `Qwen3.8-27B-Q4_K_M` Shipped `arcane-v2.11-universal` Coding-Agent E2E

- **Wave:** `turind8-qwen38-27b-v211-coding-e2e`
- **HEAD commit:** `4ed8b48397ac56ada90023ec35ff2304b819e5fb` | **Bundle:** shipped `arcane-v2.11-universal` (`bin/arcane` `621bfc1ca1f6...`, zero compiles, zero repo edits)
- **Model:** `Qwen3.8-27B-Q4_K_M.gguf` (plain, no MTP, `arch=qwen35`, `L=64`, `H=24/4`, `HD=256`, `gdn_stack=0`, `kv=q8_0`, `mode=balanced`, `ctx=32768`, `B70_HOST_CACHE_MB=1024`)
- **Card 4 (`0000:a3:00.0`):** loaded in **`9.63 s`**, **`19.153 GiB`** `fdinfo` (`19.01 GiB` engine log)

## Key Real-Silicon Findings

1. **`24K` dense `q8_0` KV (`3,151.1 MiB` = `3.08 GiB`) exceeds `B70_HOST_CACHE_MB=1024`:**
   - Exact formula: `64 × 4 × 256 × 2 × 23,726 × (34/32) B = 3,151.1 MiB` (`3.08×` the `1,024 MiB` cache budget).
   - That explains **`cached=0 (0.0%)`** on `T2`/`T3` even though `[Qwen35] Host prefix cache enabled` logged cleanly! **Arcane Desktop preset tip:** set `B70_HOST_CACHE_MB >= 4096` for `24K+` warm cache on `Qwen3.8-27B`.
2. **Unforced `auto` `tool_choice` returned `args={}` (forced returned exact verbatim 5 args!):**
   - Anthropic `/v1/messages` emitted clean `['tool_use']` blocks (zero stray `</think>` tags!) on all 3 tests, **but** both unforced `auto` calls (stream + non-stream) and OpenAI `T3` (`auto`) emitted `report_defect({})`. Forced `tool_choice` returned all 5 verbatim args (`match=True`).
3. **Dense plain `Qwen3.8-27B` vs hybrid MoE `Qwen4-35B-A3B-XeBit4 + DBlaze-V4` (`4ed8b48397`, same Card 4, `HC=1024`):**
   - `Qwen4-35B-A3B` (`4ed8b483`): `99.24%` cached, `T2` TTFT **`344.5 ms` (`8.97×`)**, decode **`472.53 t/s`**, `24/24` AST + exact `report_defect`.
   - `Qwen3.8-27B` (*this run*): `0%` cached (`3.08 GiB` > `1 GiB` cap), `T2` TTFT `83,317.6 ms`, decode **`17.38 t/s`**, `24/24` AST `PASS`.

## 1. Anthropic `/v1/messages` (Claude Code)

| Check | HTTP | TTFT / Total (`ms`) | Blocks | Exact 5-arg Match | Verdict |
|---|---:|---:|---|---|---|
| Non-stream `thinking=disabled` | `200` | `—` / `1503.2` | `0` thinking | `—` | **PASS** |
| Non-stream `thinking=enabled` (`256`) | `200` | `—` / `1808.0` | `1` thinking (`44` ch), `'391'` | `—` | **PASS** |
| Stream `tool_use` (auto) | `200` | `1074.2` / `1985.3` | `['tool_use']` | `False` (`input={}`) | **FAIL** (empty args) |
| Stream `tool_use` (forced `tool_choice`) | `200` | **`1050.2`** / `6621.1` | `['tool_use']` | **`True`** | **PASS** |
| Non-stream `tool_use` (auto) | `200` | `—` / `912.6` | `['tool_use']` | `False` (`input={}`) | **FAIL** (empty args) |

## 2. OpenAI `/v1/chat/completions` (`24K`, `B70_HOST_CACHE_MB=1024`)

| Turn | `pt` | `cached` | TTFT (`ms`) | Decode (`t/s`) | Verdict | `rsn` |
|---|---:|---:|---:|---:|---|---:|
| `T1` cold audit | `23,726` | `0 (0.0%)` | `81,720.0` | `17.17` | `stop` / **PASS** | `0` |
| `T2` `ShardAllocator` | `23,951` | `0 (0.0%)` | `83,317.6` | `17.38` | `stop` / **`24/24` AST PASS** | `0` |
| `T3` `report_defect` | `24,243` | `0 (0.0%)` | `85,889.3` | *withheld* (`57.23 ms` burst) | `tool_calls` / **FAIL** (`args={}`) | `0` |

## Hygiene

- `load_s=9.63 s` | `total_process_elapsed_s=288.49 s` | `mem_before=5,891.3` / `mem_min=4,175.7` / `mem_after=7,281.9 MiB` | `swap_after=22,256.7 MiB`
- `SIGTERM 0.464 s` (`rc=0`, `orphans=0`), `zero_repo_edits=true`, `zero_compiles=true`, local lab dirty files: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`): **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted`).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
