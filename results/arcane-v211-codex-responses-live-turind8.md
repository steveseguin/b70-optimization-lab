# `1× B70` (Card 4) Live Silicon Verification: Codex `/v1/responses` & Stray `</think>` Fix (Wave HB `7630c28674`)

- **Wave:** `turind8-codex-responses-live-smoke`
- **Verdict:** **`8/8` PASS on live BMG-G31 silicon (`0` GPU faults)**
- **Server:** `arcane/serve/universal_server.py` @ `7630c28674` (Wave HB, HEAD `97e6c80bb2`) driving shipped `arcane-v2.11-universal` `bin/arcane` (`621bfc1ca1f6...`) under clean `env -i`
- **Model:** `Qwen4-35B-A3B-XeBit4 + DBlaze-V4` (`spec=7`, `kv=q8_0`, `mode=balanced`, `ctx=32768`, `B70_HOST_CACHE_MB=1024`), loaded in **`13.21 s`**, **`20.206 GiB`** `fdinfo`

## Before vs After (`4ed8b483` → Wave HB `7630c28674`)

| Surface | Shipped `v2.11` (`4ed8b483`) | Wave HB (`7630c28674`, *live B70*) |
|---|---|---|
| `POST /v1/responses` non-stream | `HTTP 404` `Unsupported endpoint` (`0.77 ms`) | **`4/4` `HTTP 200` PASS** (`185.6–498.8 ms`, `fc_*`/`call_*`, `cached=367`) |
| `POST /v1/responses` `stream=true` | `HTTP 404` `Unsupported endpoint` (`0.37 ms`) | **`2/2` `HTTP 200` PASS** (`54.32 ms` / `19.74 ms` TTFT, monotonic `sequence_number`, `delta==done`) |
| `POST /v1/messages` `auto` `thinking=disabled` | `['text', 'tool_use']` (stray `</think>`) | **SPOTLESS `['tool_use']`**, `raw=''` (stream **`9.37 ms` TTFT**, non-stream **`291.86 ms`**) |

## 1. OpenAI `POST /v1/responses` (Non-Stream)

| Check | HTTP | Total (`ms`) | Output Items | Key Details | Verdict |
|---|---:|---:|---|---|---|
| Plain text (`effort=none`) | `200` | `185.63` | `['message']` | `resp_*` ID, `status=completed`, `30` out tok | **PASS** |
| Reasoning toggle (`effort=medium`) | `200` | `187.30` | `['reasoning', 'message']` | `60` ch summary, `'391'`, `53` out tok *(note: `reasoning_tokens=0`)* | **PASS** |
| Flat `function_call` (`auto`) | `200` | `385.05` | `['function_call']` | `fc_de6f062ae1274014b9d7f5ff`, `call_*`, exact 5 args | **PASS** |
| Multi-turn `function_call_output` | `200` | `498.80` | `['message']` | `cached=367/585`, echoed `ARC-8821`, `status=completed` | **PASS** |

## 2. OpenAI `POST /v1/responses` (`stream=true` SSE)

| Check | HTTP | TTFT / Total (`ms`) | Events | Wire / Seq / Usage | Key Details | Verdict |
|---|---:|---:|---:|---|---|---|
| Stream text | `200` | **`54.32`** / `67.48` | `12` | `True` / `True` / `True` | `'Codex SSE OK'`, `cached=0` | **PASS** |
| Stream `function_call` | `200` | **`19.74`** / `301.41` | `7` | `True` / `True` / `True` | `fc_*`/`call_*`, `delta==done`, exact 5 args, **`cached=367/367`** | **PASS** |

## 3. Anthropic `POST /v1/messages` (`auto` `tool_use`, `thinking=disabled`)

| Check | HTTP | TTFT / Total (`ms`) | `block_types` | `raw_text_preview` | Exact 5-arg Match | Verdict |
|---|---:|---:|---|---|---|---|
| Stream `auto` | `200` | **`9.37`** / `291.44` | **`['tool_use']`** | **`''`** | **`True`** | **PASS** |
| Non-stream `auto` | `200` | `—` / `291.86` | **`['tool_use']`** | **`''`** | **`True`** | **PASS** |

## Minor Telemetry Note & Hygiene

- Minor non-blocking note: on `reasoning_toggle`, `output` correctly contained `['reasoning', 'message']` (`60` ch summary, `53` out tok), while `usage.output_tokens_details.reasoning_tokens` reported `0`.
- `load_s=13.21 s` | `total_process_elapsed_s=17.86 s` | `mem_before=4,586.0` / `mem_min=3,216.2` / `mem_after=4,421.0 MiB` | `swap_after=22,256.5 MiB`
- `SIGTERM 0.414 s` (`rc=0`, `orphans=0`), `zero_repo_edits=true`, `zero_compiles=true`, local lab dirty files: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`): **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted`).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
