# Shipped `arcane-v2.11-universal` Day-1 Coding-Agent E2E Qualification (`env -i`, Card 4)

- **Wave:** `turind8-arcane-v211-coding-agent-e2e`
- **HEAD commit:** `3fc84dced2d386ea8e3920e743dba4950fa15f2e` | **Bundle:** shipped `arcane-v2.11-universal` (`bin/arcane` `621bfc1ca1f6...`, zero compiles, zero repo edits)
- **Model:** `Qwen4-35B-A3B-XeBit4 + DBlaze-V4` (`spec=7`, `kv=q8_0`, `mode=balanced`, `B70_HOST_CACHE_MB=1024`, `ZE_AFFINITY_MASK=4`, `0000:a3:00.0`, `r4=20.206 GiB`)
- **Day-1 Summary:**
  - **Claude Code (`POST /v1/messages`):** **PASS** (thinking-off, thinking-on toggle, `3/3` verbatim `tool_use` w/ system prompt at `83.6–96.0 ms` TTFT; minor stray `</think>` leading text block on unforced `tool_use`).
  - **OpenCode / Cursor (`POST /v1/chat/completions`):** **`3/3` PASS (`rsn=0`)** — **`8.97×` (`T2`) & `4.50×` (`T3`) warm prefix cache speedup**, **`99.24–99.50%` cached**, **`472.53 t/s` decode**, `24/24` AST `PASS`, exact `report_defect`.
  - **Codex (`POST /v1/responses`):** **`HTTP 404` (`Unsupported endpoint`)** — listed in `_GENERATION_PATHS` at `universal_server.py:14236` but no route handler exists yet!

## 1. Anthropic `/v1/messages` (Claude Code)

| Check | HTTP | TTFT / Total (`ms`) | `stop_reason` | Blocks / Tool | Verdict |
|---|---:|---:|---|---|---|
| Non-stream `thinking=disabled` | `200` | `—` / `202.7` | `end_turn` | `0` thinking | **PASS** |
| Non-stream `thinking=enabled` (`256`) | `200` | `—` / `195.1` | `end_turn` | `1` thinking (`60` ch), `'391'` | **PASS** |
| Stream `tool_use` (auto, w/ sys prompt) | `200` | `96.0` / `381.3` | `tool_use` | `['text','tool_use']`, exact 5-arg (*stray `</think>`*) | **PASS** (*polish*) |
| Stream `tool_use` (forced `tool_choice`) | `200` | **`83.6`** / `352.3` | `tool_use` | `['tool_use']`, exact 5-arg | **PASS** |
| Non-stream `tool_use` (auto, w/ sys prompt) | `200` | `—` / `357.3` | `tool_use` | `['text','tool_use']`, exact 5-arg (*stray `</think>`*) | **PASS** (*polish*) |

*Note:* Initial stream `tool_use` attempt without a system prompt returned `HTTP 200` `end_turn` (`tool_name=null`). With a system prompt, all `3/3` returned exact verbatim `report_defect` arguments.

## 2. OpenAI `/v1/chat/completions` + `24K` Warm Prefix Cache (OpenCode / Cursor)

| Turn | `pt` | `cached` (`%`) | `pr_hdr` | TTFT (`ms`) | **Speedup vs `T1`** | Decode (`t/s`) | Verdict | `rsn` |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `T1` cold audit | `24,197` | `0` (`0.0%`) | `0` | `3,089.3` | `1.00×` | `220.96` | `stop` / **PASS** | `0` |
| `T2` warm `ShardAllocator` | `24,424` | **`24,238` (`99.24%`)** | `24238` | **`344.5`** | **`8.97×`** | **`472.53`** | `stop` / **`24/24` AST PASS** | `0` |
| `T3` warm `report_defect` | `24,718` | **`24,594` (`99.50%`)** | `24594` | **`687.1`** | **`4.50×`** | `withheld` | `tool_calls` / **exact 5-arg PASS** | `0` |

## 3. OpenAI `/v1/responses` (Codex)

| Check | HTTP | Total (`ms`) | Body |
|---|---:|---:|---|
| Non-stream text | **`404`** | `0.77` | `{"error": {"message": "Unsupported endpoint"}}` |
| Stream `function_call` | **`404`** | `0.37` | `{"error": {"message": "Unsupported endpoint"}}` |

**Actionable finding:** `universal_server.py:14236` lists `"/v1/responses"` in `_GENERATION_PATHS`, but no handler is implemented in the shipped server yet.

## Hygiene

- Main run: `load_s=14.01 s`, `total_process_elapsed_s=22.80 s`, `mem_before=5,030.5` / `mem_min=3,034.9` / `mem_after=4,626.7 MiB`, `SIGTERM 0.764 s` (`rc=0`), `orphans=0`, `journal_fault_delta=0`.
- Follow-up Anthropic tool check: `SIGTERM 0.364 s` (`rc=0`), `orphans=0`, `journal_fault_delta=0`.
- `zero_repo_edits=true`, `zero_compiles=true`, local lab dirty files: `0`, `dmesg_fault_delta=null` (`Operation not permitted`).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
