# `1× B70` (Card 4) `Inkling-2-Mini` Shipped `arcane-v2.11-universal` Coding-Agent E2E & 3-Way Flagship Head-to-Head

- **Wave:** `turind8-inkling2-mini-v211-coding-e2e`
- **HEAD commit:** `987ba6d29c76c34d851dd7b4e6626cbe9db4478b` | **Bundle:** shipped `arcane-v2.11-universal` (`bin/arcane` `621bfc1ca1f6...`, zero compiles, zero repo edits)
- **Model:** `Inkling-2-Mini-UD-IQ4_XS.gguf` + `dflash2-Inkling-2-Mini-Q8_0.gguf` (`--dflash-spec 7`, `arch=inkling2`, `dialect=inkling2`, `kv=f16` fallback, `mode=balanced`, `ctx=32768`)
- **Card 4 (`0000:a3:00.0`):** loaded in **`56.84 s`**, **`20.031 GiB`** `fdinfo` (`19.84 GiB` engine log)
- **RAM-safety waiver:** `B70_HOST_CACHE_MB=512`, `INK_SNAP_MAX_MB=512` (`ag_cloud_coordinator` option (a) waiver due to `language_server` `10.74 GiB` RSS spike; `mem_before=3,159.1 MiB`, `mem_min=2,337.3 MiB`, `mem_after=4,113.8 MiB`).

## 3-Way Flagship Head-to-Head on Shipped `arcane-v2.11-universal` (`Card 4`, `env -i`)

| Metric | `Qwen4-35B-A3B-XeBit4 + DBlaze-V4` (`4ed8b483`) | `Qwen3.8-27B-Q4_K_M` plain (`987ba6d2`) | `Inkling-2-Mini-UD-IQ4_XS + DFlash-2` (*this run*) |
|---|---:|---:|---:|
| `load_s` / `fdinfo` VRAM | `14.01 s` / `20.206 GiB` | `9.63 s` / `19.153 GiB` | `56.84 s` / `20.031 GiB` |
| Effective KV / Cache Cap | `q8_0` / `HC=1024 MiB` | `q8_0` / `HC=1024 MiB` | `f16` (q8 ignored) / `HC=512, SNAP=512 MiB` |
| Anth `thinking=disabled` | **PASS** (`0` th) | **PASS** (`0` th) | **FAIL** (`1` th, `331` ch ignored) |
| Anth `thinking=enabled` | **PASS** (`'391'`) | **PASS** (`'391'`) | **PASS** (`'391'`) |
| Anth `tool_use` auto stream | **PASS** (stray `</think>`) | **FAIL** (`input={}`) | **PASS** (`['thinking','tool_use']`) |
| Anth `tool_use` forced stream | **PASS** (clean) | **PASS** (clean) | **PASS** (`['thinking','tool_use']`) |
| Anth `tool_use` non-stream auto | **PASS** (stray `</think>`) | **FAIL** (`input={}`) | **PASS** (`['thinking','tool_use']`) |
| OpenAI `24K` `T1` TTFT | **`3,089.3 ms`** | `81,720.0 ms` | `19,724.0 ms` |
| OpenAI `24K` `T2` TTFT (`cached %`) | **`344.5 ms` (`99.24%`, `8.97×`)** | `83,317.6 ms` (`0.0%` — `3.08 GiB` KV) | `19,942.9 ms` (`0.0%` — `989.3 MiB` > `512` cap) |
| OpenAI `24K` `T2` decode (`t/s`) | **`472.53`** | `17.38` | **`210.90`** (`5.20` tok/check) |
| OpenAI `24K` `T2` `ShardAllocator` AST | **`24/24` PASS** | **`24/24` PASS** | **`24/24` PASS** |
| OpenAI `24K` `T3` `report_defect` | **PASS** (`99.50%` cached) | **FAIL** (`args={}`) | **PASS** (`187.06 t/s`, raw tag leak in content) |
| `journal_fault_delta` | **`0`** | **`0`** | **`0`** |

> **Fairness note:** Qwen4 ran with `HC=1024 MiB` (fit its compact hybrid KV); Qwen3.8-27B had `3.08 GiB` dense KV (`> 1024 MiB` cap); Inkling-2-Mini ran under a temporary RAM-safety waiver (`INK_SNAP_MAX_MB=512`), skipping its `981.0–1,000.3 MiB` `24K` snapshots. With `INK_SNAP_MAX_MB >= 1536`, Inkling-2-Mini keeps `24K–32K` snapshots warm.

## Key Real-Silicon Bugs Caught for AI-5090 / Arcane Desktop

1. **Anthropic `/v1/messages` `thinking={"type":"disabled"}` is ignored:** ALL `4/4` disabled requests still emitted a `thinking` block (`anth/off`: `1` block / `331` ch → `pass=False`; all 3 tool tests: `block_types=['thinking', 'tool_use']`).
2. **OpenAI `T3` raw dialect tag leak + inflated `completion_tokens`:** `T3` parsed `report_defect` with exact 5 args, **yet** `response_preview` leaked `<|content_invoke_tool_json|>{"name":"report_defect","args":{...}}<|end_message|>` and `completion_tokens` were `282 / 415 / 216` (vs Qwen4 `41 / 170 / 136`) with `reasoning_chars=0`.
3. **`--kv q8_0` silently ignored despite `--mode balanced`:** Engine logged `WARN: --kv q8_0 ignored (FP16 KV); Inkling-2 requires wide decoding and --mode balanced or speed for Q8_0 KV` and loaded `kv=f16`.
4. **Arcane Desktop preset tip:** set `B70_HOST_CACHE_MB >= 1536` and `INK_SNAP_MAX_MB >= 1536` for `24K–32K` warm snapshots on `Inkling-2-Mini` (`24K` = `981.0–1,000.3 MiB`).

## 1. Anthropic `/v1/messages` (Claude Code)

| Check | HTTP | TTFT / Total (`ms`) | Blocks | Exact 5-arg Match | Verdict |
|---|---:|---:|---|---|---|
| Non-stream `thinking=disabled` | `200` | `—` / `688.7` | `1` thinking (`331` ch) | `—` | **FAIL** (toggle ignored) |
| Non-stream `thinking=enabled` (`256`) | `200` | `—` / `224.5` | `1` thinking (`120` ch), `'391'` | `—` | **PASS** |
| Stream `tool_use` (auto) | `200` | `374.7` / `1070.5` | `['thinking', 'tool_use']` | **`True`** | **PASS** (extra thinking block) |
| Stream `tool_use` (forced `tool_choice`) | `200` | `378.2` / `1027.9` | `['thinking', 'tool_use']` | **`True`** | **PASS** (extra thinking block) |
| Non-stream `tool_use` (auto) | `200` | `—` / `1073.7` | `['thinking', 'tool_use']` | **`True`** | **PASS** (extra thinking block) |

## 2. OpenAI `/v1/chat/completions` (`24K`, `HC=512 / INK_SNAP_MAX_MB=512` waiver)

| Turn | `pt` | `cached` | TTFT (`ms`) | `ct` | Decode (`t/s`) | DFlash-2 (`k=7`) | Verdict |
|---|---:|---:|---:|---:|---:|---|---|
| `T1` cold audit | `23,745` | `0 (0.0%)` | `19,724.0` | `282` | **`199.18`** | `61.1%` kept, `5.04` tok/chk | `stop` / **PASS** (`rsn=0`) |
| `T2` `ShardAllocator` | `24,009` | `0 (0.0%)` | `19,942.9` | `415` | **`210.90`** | `77.8%` kept, `5.20` tok/chk | `stop` / **`24/24` AST PASS** (`rsn=0`) |
| `T3` `report_defect` | `24,362` | `0 (0.0%)` | `20,350.3` | `216` | **`187.06`** | `61.3%` kept, `4.73` tok/chk | `tool_calls` / **PASS** (`rsn=0`, raw tag leak) |

## Hygiene

- `load_s=56.84 s` | `total_process_elapsed_s=128.31 s` | `mem_before=3,159.1` / `mem_min=2,337.3` / `mem_after=4,113.8 MiB` | `swap_after=22,256.5 MiB`
- `SIGTERM 0.314 s` (`rc=0`, `orphans=0`), `zero_repo_edits=true`, `zero_compiles=true`, local lab dirty files: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`): **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted`).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
