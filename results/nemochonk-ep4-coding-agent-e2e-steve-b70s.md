# Wave `[steve-b70s-mistral5-nano-ep4-coding-agent-e2e]` — `4× B70 EP4` `NemoChonk-Nano-95B-A7B-Preview` `universal_server.py` 3-API Coding-Agent E2E & Parser Diagnostics

- **Host / Devices:** `steve-b70s` — `4× Intel Arc Pro B70` (`BMG-G31`, `0000:23/27/43/47`, `EP4 p2p=1`)
- **HEAD / Binary SHA-256:** `0bf8def462` · dual-installed `4924ff0aff1495aa057e3c3445185d2d34650b29646ebfcf4feda27fec075342` (`zero_repo_edits=true`, `zero_compiles=true`)
- **Server:** unmodified `python3 -I -B arcane/serve/universal_server.py` (`--cards 0,1,2,3 --ctx 32768 --kv f16 --mode lossless --slots 1`, **`spec=0`**, `B70_HOST_CACHE_MB=2048 B70_HOST_CACHE_STATS=1`)
- **Result JSON:** [results/nemochonk-ep4-coding-agent-e2e-steve-b70s.json](nemochonk-ep4-coding-agent-e2e-steve-b70s.json)
- models: opus=none(e2e-qual) kimi=none(e2e-qual) astra=none(e2e-qual) carbon=paused(credit-directive) self=e2e-qual

## Top Findings for AI-5090 & Arcane Desktop

1. **`DRAFT_ARCHS` blocks NemoChonk MTP (`RC=2`, `universal_server.py:7802`):**
   Passing `--draft mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf --dflash-spec 3` failed immediately before engine launch:
   ```text
   universal_server.py: error: --draft (Inkling-2 or Muse DFlash-2 / Gemma-4 / Qwen3.5-3.8 MTP / DeepSeek-V4.1 or LFM2.5 MoE DSpark drafter) requires an Inkling-2, Muse Glimmer, Gemma-4, Qwen3.5/3.8, DeepSeek-V4.1 or LFM2.5 MoE (lfm2moe) model, but the engine loaded arch='nemochonk' (use --dflash for Qwen4)
   ```
   *(Note: `universal_server.py` also has `--dflash-spec`, not `--spec`, and `max_slots_for('nemochonk')` returns `64` while `b70_engine` enforces `--slots 1`.)*
2. **Mistral v15 `[TOOL_CALLS]<name>[ARGS]{...}` causes double tool calls & raw tag leaks (`5/5` short tool calls):**
   - `universal_server.py` has **`0` hits** for `[ARGS]` (only parses `[TOOL_CALLS][{...}]`, lines `160, 1289, 18176`) and renders tool history as `[TOOL_CALLS][{...}]` (lines `3438–3450`).
   - All `5` short tool calls (`anth` `3/3`, `resp` `2/2`) consumed **`177` output tokens** (vs **`89`** clean tokens on `24K` `T3`): the model emitted **both** an unparsed `[TOOL_CALLS]report_defect[ARGS]{...}` (leaked verbatim into a parallel `text` / `message` block) **and** a parsed `[TOOL_CALLS][{...}]` call with all `5` exact args!
   - Verbatim leaked `raw_text` on `anth/stream_tool_auto`, `anth/stream_tool_forced`, `anth/nonstream_tool_auto`, `resp/ns/flat_function_tool_call`, and `resp/sse/stream_tool_call`:
     ```text
     [TOOL_CALLS]report_defect[ARGS]{"file_path": "arcane/src/runtime/kv_ring_03.cpp", "symbol": "evict_oldest_slot_32k", "error_code": "ERR-32K-7419-ORBIT", "severity": "P1", "summary": "active defect ERR-32K-7419-ORBIT in arcane/src/runtime/kv_ring_03.cpp"}
     ```
   - Real `ARC-8821` multiturn (`resp/ns/multiturn_function_call_output`) returned `"The report_defect tool returned ticket ARC-8821 with status open."` **plus** an extra unrequested `function_call` (`output_tokens=126`, `call_2b8ed110f3a143e2b18aebcffdfb3a62`).
   - By contrast, `24K` `T3` emitted a **spotless single `89`-token `tool_calls` response** (`raw_text=""`, exact `5` args).
3. **Thinking toggle not wired (`client_capabilities.thinking_control: false`):**
   - `universal_server.py` has **`0` hits** for `[THINK]`/`[/THINK]`. Both `anth/nonstream_thinking_enabled` and `resp/ns/reasoning_toggle` returned exact `'391'` (`output_tokens=6`) with `0` thinking blocks and `reasoning_tokens=0`.
4. **No host prefix cache yet (`capabilities.host_cache: false`):**
   - `nemochonk_graph.hpp:80` keeps `supports_host_prefill() == false`. All 3 `24K` turns returned `cached=0 (0.0%)` (`TTFT 68.24 / 68.35 / 71.12 s`, `~340–349 tok/s` prefill).
5. **Exact `Catalog.cs` `24K` / `32K` KV MiB sizing (`40` layers = `8` DSA full-attn `[3, 7, 12, 17, 22, 27, 32, 36]` + `32` GDP recurrent):**
   - FP16 per full-attn layer (`kv_k[256] + kv_v[256] + kv_ix[128]`): `1,280 B/tok/layer` → **`10.0 KiB/tok` trunk KV** (`40.0 MiB` @ `4K`, **`240.0 MiB` @ `24K`**, **`320.0 MiB` @ `32K`**).
   - With MTP `blk.40`: **`+30.0 MiB` @ `24K`**, **`+40.0 MiB` @ `32K`**. Fixed `32`-layer GDP + conv state: **`24.00 + 6.19 = 30.19 MiB`**.
   - **Observed `32K` vs `4K` Card-0 VRAM delta (`spec=0`):** `17,010.9 − 16,723.9 =` **`+287.0 MiB`** (`+280.0 MiB` exact KV + `+7.0 MiB` `d_scores` scratch).

## Per-API Results (`ctx=32768`, `kv=f16`, `mode=lossless`, `spec=0`, `tool_dialect=mistral_deepseek`)

### 1. Anthropic `/v1/messages` (Claude Code)

| Check | HTTP | TTFT / Total (`ms`) | Blocks | Exact 5 Args | Verdict / Notes |
|---|---:|---:|---|---|---|
| `nonstream_thinking_disabled` | `200` | `—` / `829.96` | `['text']` | `—` | **PASS** (clean KV explanation, `0` think tags) |
| `nonstream_thinking_enabled` (`256`) | `200` | `—` / `227.27` | `['text']` | `—` | **FAIL** (`'391'`, `output_tokens=6`, `0` thinking blocks) |
| `stream_tool_auto` | `200` | `2103.45` / `3479.78` | `['tool_use', 'text']` | **`True`** | **PASS*** (leaked raw `[TOOL_CALLS]...[ARGS]...` text) |
| `stream_tool_forced` | `200` | `2100.42` / `3475.41` | `['tool_use', 'text']` | **`True`** | **PASS*** (leaked raw `[TOOL_CALLS]...[ARGS]...` text) |
| `nonstream_tool_auto` | `200` | `—` / `3477.25` | `['text', 'tool_use']` | **`True`** | **PASS*** (leaked raw `[TOOL_CALLS]...[ARGS]...` text) |

### 2. OpenAI `/v1/responses` (Codex)

| Check | HTTP | TTFT / Total (`ms`) | Items | Exact / `rsn` | Verdict / Notes |
|---|---:|---:|---|---|---|
| `plain_text` (`effort=none`) | `200` | `—` / `723.32` | `['message']` | `rsn=0` | **PASS** |
| `reasoning_toggle` (`effort=medium`) | `200` | `—` / `227.49` | `['message']` | `'391'`, `rsn=0` | **FAIL** (`0` reasoning tokens) |
| `flat_function_tool_call` | `200` | `—` / `3480.03` | `['message', 'function_call']` | **`True`**, `fc_*/call_*` | **PASS*** (177 tok, leaked raw `[TOOL_CALLS]...[ARGS]...`) |
| `multiturn_function_call_output` (`ARC-8821`) | `200` | `—` / `3294.94` | `['message', 'function_call']` | real round-trip | **PASS*** (`ARC-8821`/`open`, extra `function_call` emitted) |
| `stream_tool_call` (SSE) | `200` | `2105.65` / `3482.1` | `['function_call', 'message']` | **`True`**, `seq/delta/usage=True` | **PASS*** (177 tok, leaked raw `[TOOL_CALLS]...[ARGS]...`) |

### 3. OpenAI `/v1/chat/completions` (`24K` 3-Turn, `B70_HOST_CACHE_MB=2048`)

| Turn | `pt` | `cached` | TTFT (`ms`) | Sustained Decode (`t/s`) | Verdict / Raw Output |
|---|---:|---:|---:|---:|---|
| `T1` cold audit | `23,699` | `0 (0.0%)` | `68,242.93` | `54.46` | **FAIL** (`raw_text`: `'<system>Success. </system>\n\n'`, `13` tok) |
| `T2` `ShardAllocator` | `23,861` | `0 (0.0%)` | `68,347.97` | `54.35` | **FAIL** (`0/24` AST, same `'<system>Success. </system>\n\n'`, `13` tok) |
| `T3` `report_defect` | `24,121` | `0 (0.0%)` | `71,119.82` | *withheld* (`18.44 ms` burst) | **PASS** (spotless `89` tok, `raw_text=""`, exact 5 args!) |

*Note: Initial run used 180 synthetic snippets (`36,728 / 36,882 / 37,134` prompt tokens > `ctx=32768`) and cleanly returned `HTTP 400 ContextLengthExceeded` with zero crashes. `T1`/`T2` raw output on the deterministic `116`-snippet synthetic C++ context is reported verbatim above.*

## Hardware, Health & Teardown Hygiene

- **EP4 VRAM & Load:** `load_s=32.08 s` (`engine 29.79 s`, `pack 23.5 s`), **`50.12 GiB` total** (`0:17010.9, 1–3:11436.1 MiB`), `p2p=1`, `host_experts=0`.
- **Expert Cache Stats:** `slots=14336 resident=14336 hits=6,008,809 misses=0 evictions=0 overflow=0 hit_rate=100.00%` **`expert-weight pcie_h2d_MiB=0.0`**.
- **Memory & Teardown:** `total_process_elapsed_s=264.87 s`, `MemAvailable 113,600.8 → min 113,016.7 → 113,602.9 MiB`, `SIGTERM 0.865 s` (`rc=0`, `forced_sigkill=False`), **`orphans=0`**, **`dmesg_fault_delta=0`**.
- **Sanitization:** strict RFC 8259 JSON (`allow_nan=False`), `PATH_LEAKS=0`.
