# Wave `[steve-b70s-nemochonk-serve-v15-tools-mtp-and-reverify]` — `4× B70 EP4` `NemoChonk-Nano-95B-A7B-Preview` Mistral v15 Serving, MTP `k=3` over HTTP, Thinking Control & 3-API Re-Verification

- **Host / Devices:** `steve-b70s` — `4× Intel Arc Pro B70` (`BMG-G31`, `0000:23/27/43/47`, `EP4 p2p=1`)
- **Base / Binary SHA-256:** base `656ead5d49` · **unchanged dual-installed `78143e088d9e1e973a66ab5c50efcc83738a785b98ad28f35dc3dcdd568623fb`** (`zero_cpp_rebuilds=true`)
- **Launch Command:** `B70_HOST_CACHE_MB=2048 B70_HOST_CACHE_STATS=1 python3 -I -B arcane/serve/universal_server.py --engine-bin arcane/build/b70_engine --model <model-dir>/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf --draft <model-dir>/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf --spec 3 --cards 0,1,2,3 --ctx 32768 --kv f16 --mode lossless --slots 1 --host 127.0.0.1 --port <port>`
- **Result JSON:** [results/nemochonk-ep4-v15-tools-mtp-reverify-steve-b70s.json](nemochonk-ep4-v15-tools-mtp-reverify-steve-b70s.json)
- **PR #539 Boundary:** `67` hunks (`git diff`) / `113` hunks (`git diff -U0`) in `arcane/serve/universal_server.py`, **`PR539_OVERLAP=0`** (HEAD lines `5764–6230` byte-identical)
- **Overall Live E2E v3 Verdict:** **`ALL_PASS=False`** (`12/13` checks PASS)
- models: opus=claude-opus-5-6(high,impl+audit-fixes) kimi=k3.2-flash(high,tests+ro-audit-v4:PASS-with-notes-0/0/1-stamp) astra=gpt-6.3-astra(xhigh,ro-audit-v4:PASS-with-notes-0/0/2-docs) carbon=none(budget-policy)
- playbook: no-change(reuses existing ToolCallParser/ThinkStreamSplitter/DRAFT_ARCHS patterns strictly outside PR #539)

## Summary of Fixes (`arcane/serve/universal_server.py`, zero C++ edits)

1. **`max_slots_for("nemochonk") = 1`:** Matches `NemoChonkGraph`'s strict single-slot guard (rejects `--slots 2`).
2. **`DRAFT_ARCHS` + `--spec 1..3` (`NEMOCHONK_MTP_SPEC_MAX = 3`):** Added `"nemochonk"` to `DRAFT_ARCHS`, plumbed `draft_spec_max("nemochonk") = 3` (matching `b70_engine.cpp:3925` `--spec 1..3`; internal `NemoChonkGraph::kMaxSpec = 5`), rejected `--mtp > 0` and bare `--spec` (without `--draft`/`--dflash`) outside `L5764–6230`, updated CLI help to `1..3 for NemoChonk MTP (default 3)`, and formatted `spec_label("nemochonk-mtp", 3) == "nemochonk-mtp(k=3)"`.
3. **Native Mistral v15 Chat Formatting & `[TOOL_CALLS]<name>[ARGS]{...}` Parsing + History:**
   - Added explicit `arch == "nemochonk"` branch in `format_chat_segments()` emitting `<s>`, `[SYSTEM_PROMPT]`, `[AVAILABLE_TOOLS]`, `[MODEL_SETTINGS]` (including `json_schema` on constrained requests), `[INST]`/`[/INST]`, `[TOOL_RESULTS]`/`[/TOOL_RESULTS]` (outside `[INST]`), `[THINK]`/`[/THINK]` (including inline assistant thinking parts), `prefix=true` (omits `</s>`), and `</s>`.
   - Added streaming + non-streaming Mistral v15 `[TOOL_CALLS]<name>[ARGS]{...}` parser with atomic consumption of malformed JSON arrays/strings (prevents inner markers from spawning tool calls), Markdown inline/fenced code tracking, DeepSeek-frame isolation (`allow_mistral_v15=False`), consecutive/unquoted `[TOOL_CALLS]` recovery, strict UTF-8 lone-surrogate rejection, and whitespace buffering between back-to-back calls on Responses SSE.
   - Updated `ToolPrompt` history rendering to preserve validated JSON argument strings verbatim and keep `role == "tool"` so round-trip calls emit zero spurious duplicate calls.
4. **Mistral v15 `[THINK]...[/THINK]` Splitter + `thinking_control`:**
   - Extended `ThinkStreamSplitter` with `open_tag="[THINK]"`, `end_tag="[/THINK]"`, `suppress_thinking`, opener detection preserved past `4,096` leading spaces, and consecutive leading `[THINK]...[/THINK]` block handling.
   - Added `_resolve_nemochonk_thinking()` (note: deliberate serving default `"low"` in `"auto"` mode vs GGUF template default `"high"`), registered `[THINK]`, `[/THINK]`, `[TOOL_CALLS]`, `[ARGS]` in `marker_ids` whenever `nemochonk_chat`, wired `client_capabilities.thinking_control=true`, and made `reasoning_tokens` counting token-boundary accurate even when `_StopStrings` filtering is active.

## Unit & Loopback Mock HTTP Verification

- `arcane/serve/test_nemochonk_v15_serve.py`: **`41 / 41 PASS`** (`0` failures; includes `13` dedicated regression tests covering all v1 + v2 audit P1/P2 fixes).
- Full discovery (`unittest discover -s arcane/serve -p 'test_*.py'`): **`1264` ran — `1253` passed, `11` skipped, `0` failures**.
- Opus audit-fix probes: **`103 / 103 PASS`** (`75` failed on pre-fix code); **`20,000`** random chunk-split fuzz iterations (`0` mismatches); `6,000` random histories matched GGUF `jinja2` template exactly.

## Live `4× B70 EP4` (`MTP k=3`, `B70_HOST_CACHE_MB=2048`) 3-API E2E v3

*Provenance note:* Live E2E v3 ran on the v2 `universal_server.py` (`56` u3 / `88` u0 hunks) before the final residual CPU edge-case fixes (malformed single-quoted dict/scalar, `U+00A0` leading/between-block whitespace, blockquoted/list-nested Markdown fences, escaped backticks, `mistral_deepseek` markdown guard, and duplicate JSON key rejection). The final `universal_server.py` (`67` u3 / `113` u0 hunks, `PR539_OVERLAP=0`) is verified by full `unittest` discovery (`1253` passed, `11` skipped, `0` failures) and `20,000` chunk-split fuzz iterations. *(Documented CommonMark limits: indented code blocks, fences opened at 4+ spaces, and fences inside list items started on earlier lines remain out of scope.)*

**Server `/health` (`READY in 32.59 s`):** `arch=nemochonk`, `tp=4`, `slots=1`, `kv=f16`, `mode=lossless`, **`observed_spec_kind=nemochonk-mtp`**, **`observed_spec_depth=3`**, **`capabilities.host_cache=True`**, **`capabilities.cancel=True`**, **`client_capabilities.thinking_control=True`**.

### 1. Anthropic `/v1/messages` (Claude Code) — **`5/5 PASS`**

| Check | HTTP | TTFT / Total (`ms`) | Blocks | Exact 5 Args | Leaks | Verdict |
|---|---:|---:|---|---|---|---|
| `thinking_disabled` | `200` | `—` / `235.62` | `['text']` | `—` | `[]` | **PASS** (`'OK'`) |
| `thinking_enabled` (`512`) | `200` | `—` / `1419.67` | `['thinking', 'text']` | `—` | `[]` | **PASS** (`thinking_len=326`, extracted answer contains `'391'`) |
| `stream_tool_auto` | `200` | `865.68` / `1490.05` | `['thinking', 'tool_use']` | **`True`** | `[]` | **PASS** (`raw_text=''`) |
| `stream_tool_forced` | `200` | `897.1` / `1481.49` | `['thinking', 'tool_use']` | **`True`** | `[]` | **PASS** (`raw_text=''`) |
| `nonstream_tool_auto` | `200` | `—` / `672.5` | `['thinking', 'tool_use']` | **`True`** | `[]` | **PASS** (`raw_text=''`) |

### 2. OpenAI `/v1/responses` (Codex) — **`5/5 PASS`**

| Check | HTTP | TTFT / Total (`ms`) | Items | `rsn` / Exact | Leaks | Verdict |
|---|---:|---:|---|---|---|---|
| `plain_text` (`effort=none`) | `200` | `—` / `26.9` | `['message']` | `rsn=0` | `[]` | **PASS** (`'OK'`) |
| `reasoning_toggle` (`effort=medium`) | `200` | `—` / `1281.97` | `['reasoning', 'message']` | **`rsn=108`**, extracted answer contains `'391'` | `[]` | **PASS** |
| `flat_function_tool_call` | `200` | `—` / `655.58` | `['reasoning', 'function_call']` | `rsn=13`, **`True`**, `ids_ok=True` | `[]` | **PASS** (`raw_text=''`) |
| `multiturn_function_call_output` (`ARC-8821`) | `200` | `—` / `806.44` | `['reasoning', 'message']` | `rsn=41`, **`extra=0`** | `[]` | **PASS** (`'Ticket ARC-8821 is open.'`) |
| `stream_tool_call` (SSE) | `200` | `665.17` / `665.3` | `['reasoning', 'function_call']` | `rsn=13`, **`True`**, `req=True/seq=True/delta=True/usage=True` | `[]` | **PASS** (`raw_text=''`) |

### 3. OpenAI `/v1/chat/completions` (`24K` 3-Turn Warm Cache + MTP `k=3`, `reasoning_effort="none"`) — **`2/3 PASS`**

| Turn | `pt` | `cached` | TTFT / Decode / Total (`ms`) | Speedup | `ct` / `deltas` / Decode (`t/s`) | Verdict / Notes |
|---|---:|---:|---|---:|---|---|
| `T1` cold audit (`max_tokens=256`) | `24236` | `0 (0.0%)` | `69835.83` / `2910.86` / `72746.7` | `1.00×` | `256` / `256` / `87.6` | **FAIL** (`finish=length`, `leaks=['[THINK]', '[/THINK]']`) |
| `T2` warm `ShardAllocator` (`max_tokens=512`) | `24581` | **`24234 (98.59%)`** | **`1456.74`** / `2218.69` / `3675.43` | **`47.94×`** | `237` / `237` / **`106.37`** | **PASS** (`24/24` textual structural checks, `cpp20_syntax_ok=True`, `finish=stop`, `leaks=[]`) |
| `T3` warm `report_defect` (`max_tokens=256`) | `24922` | **`24579 (98.62%)`** | **`1996.52`** / `0.27` / `1996.79` | **`34.98×`** | `88` / `1` / **`None`** | **PASS** (`exact_5_args=True`, `finish=tool_calls`, `leaks=[]`) |

*Timing semantics note:* `T3` emits its validated tool call as a single buffered SSE delta (`n_delta_events=1`), so `T3.ttft_ms` (`1996.52 ms`) measures time to tool-call delivery (`decode_ms=0.27 ms`, `decode_tps=None`). On `/v1/responses` SSE, the harness watched `response.reasoning_text.delta` rather than `response.reasoning_summary_text.delta`, so `stream_tool_call.ttft_ms` (`665.17 ms`) likewise reflects time to buffered tool-call delivery.

*Note on `T1` raw harness flag (`all_pass=False`):* `T1`'s `find_leaks` check flagged `` `[THINK]`/`[/THINK]` `` because the summary legitimately quoted those literal token names in inline Markdown backticks while describing `nemochonk_hc_policy.hpp`'s GGUF header scanner (not an unparsed reasoning delimiter leak). Raw `T1_cold.pass=false` and `all_pass=false` are preserved unaltered in the JSON.

*Note on `T2` code verification:* `24/24` are **textual structural heuristics** (not an AST parser or functional test), paired with `g++ -std=c++20 -fsyntax-only` (`cpp20_syntax_ok=True`, LIFO check `if (offset + bytes != used_) throw std::logic_error(...)`).

## Hardware, Expert Cache & Teardown Hygiene

- **Expert Cache:** `[nemochonk] expert cache: slots=14336 resident=14336 hits=2201685 misses=0 evictions=0 overflow=0 hit_rate=100.00% pcie_h2d_MiB=0.0` *(expert-weight H2D only; routing tables and host-cache snapshots still cross PCIe)*
- **Final Host-Cache Line:** `[NemoChonk-HC] req_done: pos=25010 restored=24579 eval=343 restore_ms=17.87 keep_ms=317.96 finish_keep_ms=156.05 entries=6 used_bytes=1904510976 max_bytes=2147483648 hits=10 misses=5 evictions=15 skips_oversize=0 skips_protected=0 prot_len=24920`
- **T2 / T3 Host-Cache Lines:**
  - `[NemoChonk-HC] req_done: pos=24818 restored=24234 eval=347 restore_ms=25.04 keep_ms=257.59 finish_keep_ms=142.66 entries=13 used_bytes=2125301248 max_bytes=2147483648 hits=9 misses=5 evictions=5 skips_oversize=0 skips_protected=0 prot_len=24579`
  - `[NemoChonk-HC] req_done: pos=25010 restored=24579 eval=343 restore_ms=17.87 keep_ms=317.96 finish_keep_ms=156.05 entries=6 used_bytes=1904510976 max_bytes=2147483648 hits=10 misses=5 evictions=15 skips_oversize=0 skips_protected=0 prot_len=24920`
- **MTP `k=3` Request Lines (all `14` lines from JSON):**
  - `[nemochonk] mtp=3 spec=nemochonk-mtp(k=3) hnorm_post=1 draft=<model-dir>/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf: 1953.2 MiB on the card (dense 84.64, 512 experts 1632.00, kv 40.00, rollback 90.56)`
  - `[nemochonk] mtp=3 request: steps=1 drafted=3 accepted=0 (0.00%) tok/step=1.000`
  - `[nemochonk] mtp=3 request: steps=57 drafted=171 accepted=101 (59.06%) tok/step=2.772`
  - `[nemochonk] mtp=3 request: steps=29 drafted=87 accepted=72 (82.76%) tok/step=3.483`
  - `[nemochonk] mtp=3 request: steps=27 drafted=81 accepted=75 (92.59%) tok/step=3.778`
  - `[nemochonk] mtp=3 request: steps=29 drafted=87 accepted=72 (82.76%) tok/step=3.483`
  - `[nemochonk] mtp=3 request: steps=1 drafted=3 accepted=0 (0.00%) tok/step=1.000`
  - `[nemochonk] mtp=3 request: steps=57 drafted=171 accepted=101 (59.06%) tok/step=2.772`
  - `[nemochonk] mtp=3 request: steps=29 drafted=87 accepted=72 (82.76%) tok/step=3.483`
  - `[nemochonk] mtp=3 request: steps=21 drafted=63 accepted=28 (44.44%) tok/step=2.333`
  - `[nemochonk] mtp=3 request: steps=29 drafted=87 accepted=72 (82.76%) tok/step=3.483`
  - `[nemochonk] mtp=3 request: steps=109 drafted=326 accepted=146 (44.79%) tok/step=2.339`
  - `[nemochonk] mtp=3 request: steps=83 drafted=249 accepted=154 (61.85%) tok/step=2.855`
  - `[nemochonk] mtp=3 request: steps=23 drafted=69 accepted=65 (94.20%) tok/step=3.826`
- **Teardown:** `total_elapsed_s=120.68 s`, `SIGTERM 0.714 s` (`rc=0`, `forced_sigkill=False`), **`orphans=0`**, **`dmesg_rc=0`**, **`dmesg_fault_delta=0`**.
- **Memory (`MemAvailable`):** `113259.8 → min 111031.7 → 113002.3 MiB`.
- **Sanitization:** strict RFC 8259 JSON (`allow_nan=False`), `PATH_LEAKS=0`.

## Dual Read-Only Audits

- **Kimi K3.2 Flash (`high` v4):** **`PASS-with-notes (0 P0 / 0 P1 / 1 P2-stamp, folded)`** — verified all 4 targeted fixes, `41/41` v15 tests, `1,264` ran / `1,253` passed / `11` skipped / `0` failures, `PR539_OVERLAP=0`, `PATH_LEAKS=0`, strict JSON, and receipt parity.
- **Codex Astra 6.3 (`xhigh` v4):** **`PASS-with-notes (0 P0 / 0 P1 / 2 P2-docs, folded)`** — verified all 4 targeted fixes, `2,932/2,932` extra parser checks, `41/41` v15 tests, `PR539_OVERLAP=0`, `PATH_LEAKS=0`, strict JSON, and honest live-v3 provenance.
