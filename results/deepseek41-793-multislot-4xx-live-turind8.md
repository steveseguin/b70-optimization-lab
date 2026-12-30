# Issue #793 — LIVE 6x B70 DeepSeek-V4.1 `--slots 8` HTTP 400 Verification (TurinD8)

- **Verdict:** **`PASS`**
- **Lane:** `b70-793-multislot-4xx-turind8`
- **Host / GPUs:** `steve-TURIND8-2L2T`, `6x Intel Arc Pro B70 32 GiB BMG-G31` (`EP6`, `0000:03:00.0` .. `0000:e3:00.0`)
- **Server Under Test:** unmodified `arcane/serve/universal_server.py` @ `2e8329a4c97f1b8a12587b807f055995333edb7a` (post-Wave-CA `262f1e740c`; Wave CK `HEAD`, zero edits)
- **Pinned Engine Binary:** SHA-256 `b56a8655fb9af6987d6558134357b3aab396cba8ce6c895b2a5f72d5e5657143` (same binary as `efef011d5a`, zero C++ compilation)
- **Model:** `DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS` + `MXFP8` engram PLE (`--mode balanced --kv f16`, `B70_DSV41_Q8P_INT8_XMX=1`)
- **Results JSON:** `results/deepseek41-793-multislot-4xx-live-turind8.json` (includes full raw emitted token-ID arrays, full `/health` snapshots, and all 24 rejection records)

## 1. `--slots 8` Capability Advertisement (`/health` vs Raw `@@CAP`)

- **Server PID:** `1004920` | **Child Engine PID:** `1004925` (unchanged end-to-end: `True`)
- **Raw `@@CAP`:** `sampling=1`, `json_schema=1`, `wide_sampling=0`, `wide_cache=1`, `wide_mask=1`, `slot_chunk=1`, `wide_cone=1`
- **Honest `/health` `client_capabilities`:**
  - `sampling`: **`False`** (matches `cap_checks.sampling_is_false = True`)
  - `json_schema`: **`False`**
  - `max_concurrent_generations`: **`8`**
- **End-of-run `/health` `error_counts`:** `http_400=28` (24 Phase B + 4 Phase C), `http_500=0`, `http_502_503=0`, `worker_resets=0`

## 2. Phase B — 24/24 Sampled Rejection Cases (`T=0.6, top_p=0.95`, OpenAI/Ollama `seed=42`)

Summary: **`24/24 PASS`** — `http_400=24`, `http_502=0`, `application/json=24`, `no_sse_or_ndjson_header=24`, `expected_793_error=24`, `zero_engine_cmds=24`, `sum(IN S)=0`, `sum(IN WS)=0`, `sum(IN F)=0`, `sum(OUT @@ERR)=0`, `worker_resets=0`.

| # | Case ID | Route | Stream | HTTP | Content-Type | Tap `S/WS/F/ERR` | Resets | Result |
|---:|---|---|---|---:|---|---|---:|---|
| 01 | `openai_nonstream_pell_math_r1` | `/v1/chat/completions` | `False` | 400 | `application/json` | 0/0/0/0 | 0 | PASS |
| 02 | `openai_nonstream_arithmetic_r1` | `/v1/chat/completions` | `False` | 400 | `application/json` | 0/0/0/0 | 0 | PASS |
| 03 | `openai_nonstream_strict_json_r1` | `/v1/chat/completions` | `False` | 400 | `application/json` | 0/0/0/0 | 0 | PASS |
| 04 | `openai_nonstream_code_algo_r1` | `/v1/chat/completions` | `False` | 400 | `application/json` | 0/0/0/0 | 0 | PASS |
| 05 | `openai_nonstream_pell_math_r2` | `/v1/chat/completions` | `False` | 400 | `application/json` | 0/0/0/0 | 0 | PASS |
| 06 | `openai_nonstream_arithmetic_r2` | `/v1/chat/completions` | `False` | 400 | `application/json` | 0/0/0/0 | 0 | PASS |
| 07 | `openai_nonstream_strict_json_r2` | `/v1/chat/completions` | `False` | 400 | `application/json` | 0/0/0/0 | 0 | PASS |
| 08 | `openai_nonstream_code_algo_r2` | `/v1/chat/completions` | `False` | 400 | `application/json` | 0/0/0/0 | 0 | PASS |
| 09 | `openai_sse_pell_math_r1` | `/v1/chat/completions` | `True` | 400 | `application/json` | 0/0/0/0 | 0 | PASS |
| 10 | `openai_sse_arithmetic_r1` | `/v1/chat/completions` | `True` | 400 | `application/json` | 0/0/0/0 | 0 | PASS |
| 11 | `openai_sse_strict_json_r1` | `/v1/chat/completions` | `True` | 400 | `application/json` | 0/0/0/0 | 0 | PASS |
| 12 | `openai_sse_code_algo_r1` | `/v1/chat/completions` | `True` | 400 | `application/json` | 0/0/0/0 | 0 | PASS |
| 13 | `openai_sse_pell_math_r2` | `/v1/chat/completions` | `True` | 400 | `application/json` | 0/0/0/0 | 0 | PASS |
| 14 | `openai_sse_arithmetic_r2` | `/v1/chat/completions` | `True` | 400 | `application/json` | 0/0/0/0 | 0 | PASS |
| 15 | `openai_sse_strict_json_r2` | `/v1/chat/completions` | `True` | 400 | `application/json` | 0/0/0/0 | 0 | PASS |
| 16 | `openai_sse_code_algo_r2` | `/v1/chat/completions` | `True` | 400 | `application/json` | 0/0/0/0 | 0 | PASS |
| 17 | `ollama_nonstream_pell_math` | `/api/chat` | `False` | 400 | `application/json` | 0/0/0/0 | 0 | PASS |
| 18 | `ollama_nonstream_arithmetic` | `/api/chat` | `False` | 400 | `application/json` | 0/0/0/0 | 0 | PASS |
| 19 | `ollama_stream_strict_json` | `/api/chat` | `True` | 400 | `application/json` | 0/0/0/0 | 0 | PASS |
| 20 | `ollama_stream_code_algo` | `/api/chat` | `True` | 400 | `application/json` | 0/0/0/0 | 0 | PASS |
| 21 | `anthropic_nonstream_pell_math` | `/v1/messages` | `False` | 400 | `application/json` | 0/0/0/0 | 0 | PASS |
| 22 | `anthropic_nonstream_arithmetic` | `/v1/messages` | `False` | 400 | `application/json` | 0/0/0/0 | 0 | PASS |
| 23 | `anthropic_stream_strict_json` | `/v1/messages` | `True` | 400 | `application/json` | 0/0/0/0 | 0 | PASS |
| 24 | `anthropic_stream_code_algo` | `/v1/messages` | `True` | 400 | `application/json` | 0/0/0/0 | 0 | PASS |

*(Note: Anthropic `/v1/messages` does not accept a `seed` field in `universal_server.py`; its 4 cases send valid `max_tokens=256, temperature=0.6, top_p=0.95` with `anthropic-version: 2023-06-01` and hit the exact `#793` multi-slot exclusive-F rejection.)*

## 3. Phase C — Same-PID Concurrent Mixed Burst (4 Greedy Survivors + 4 Sampled 400s)

- **Greedy survivors (`SHARED_SYS_PROMPT`, `T=0`, `max_tokens=1024`):** **`4/4` HTTP 200 & strict oracle PASS** (`pell_math`, `arithmetic`, `strict_json`, `code_algo`)
- **Concurrent sampled rejections (`T=0.6, top_p=0.95, seed=42`, 2 non-stream + 2 SSE):** **`4/4` HTTP 400** (`application/json`, no SSE header)
- **Wire tap during burst:** `wr_restored=2876`, `wc_events=4`, `w_steps=260`, `in_S=0`, `in_WS=0`, `in_F=0`, `out_ERR=0`
- **`/health` `wide_cache_restored_tokens`:** `1438` -> **`4314`** (`worker_resets=0`, `child_engine_pid_unchanged=True`)

## 4. Phase A vs Phase D — Same-PID Warm-vs-Warm Greedy Token-ID Parity (`WR=719`)

After Phase A0 (`arithmetic`, `code_algo`) populated the shared 719-token system prefix in `B70_HOST_CACHE_MB=1024`, both Phase A (pre-rejection) and Phase D (post-rejection, post-burst) hit `WR restored=719` on the exact same server and engine PIDs:

| Task | Phase A `WR` | Phase A Toks | Phase A SHA-256 | Phase D `WR` | Phase D Toks | Phase D SHA-256 | Exact Token IDs Match | Strict Pass |
|---|---:|---:|---|---:|---:|---|---|---|
| `pell_math` | 719 | 261 | `85b4d220e45de653...` | 719 | 261 | `85b4d220e45de653...` | **`True`** | `True`/`True` |
| `strict_json` | 719 | 65 | `6f18aba54d9f36a5...` | 719 | 65 | `6f18aba54d9f36a5...` | **`True`** | `True`/`True` |

Full wire-tap totals across the entire `--slots 8` run: `in_S=0`, `in_WS=0`, `in_F=0`, `in_G=0`, `in_G2=0`, `out_ERR=0`, `in_WR=10` (`5752` tokens restored), `in_WC=13`, `in_WN=1342`.

### Note on Run 1 Cold (`WR=0`) vs Warm (`WR=719`) Disambiguation

In the initial Run 1 (`server_pid=1003908`, `child_engine_pid=1003912` — also `24/24` HTTP 400, `4/4` concurrent survivors, `0` resets), Phase A ran cold (`WR=0`, `WC pos0=0`) while Phase D ran warm (`WR=719`, `WC pos0=719`). `strict_json` matched bit-identically (`65` toks, `sha=6f18aba54d9f36a5...`), while `pell_math` diverged at token index `68` (`cold=554` vs `warm=31`, `221` vs `261` toks, both `strict_pass=True`, both exact `'PAIRS: (3,2), (17,12), (99,70)'`). In Run 2 above, warming the prefix cache first proved `pell_math` matches bit-identically across pre- and post-rejection on the same PID **and** across separate server processes (`cross_process_warm_pell_math_matches_run2=True`, `sha=85b4d220e45de653...`), isolating the Run 1 difference cleanly to Balanced cold-vs-warm chunk-boundary rounding rather than `#793` rejections.

## 5. `--slots 1` Seeded Sampling Control

- **Server PID:** `1004230` | **Child Engine PID:** `1004234`
- **`/health` `client_capabilities.sampling`:** **`True`** (`max_concurrent_generations=1`)
- **Run 1 (`pell_math`, `T=0.6, top_p=0.95, seed=42`):** HTTP `200`, `strict_pass=True`, `toks=298`, `sha=5738642a60c73a7a...`, `in_S=1`
- **Run 2 (`pell_math`, `T=0.6, top_p=0.95, seed=42`):** HTTP `200`, `strict_pass=True`, `toks=298`, `sha=5738642a60c73a7a...`, `in_S=1`
- **Determinism (`run1_token_ids == run2_token_ids`):** **`det=True`**, `worker_resets=0`

## 6. Hygiene & Host Telemetry

- **Kernel fault check (`journalctl -k --after-cursor`, broad regex `xe.*fault|pagefault|catastrophic|ban|reset failed|engine reset|gpu hang|page fault`):** pre=`14`, post=`14`, **`PRE/POST DIFF=0`**
- **`dmesg_fault_delta`:** `null` (`dmesg` restricted: Operation not permitted)
- **Orphans after graceful `SIGTERM` teardown:** `0` (`exit_code=0` on all 3 servers)
- **Host RAM (`MemAvailable`):**
  - `--slots 8` Run 2 (warm-vs-warm): before `6961.0` MiB, min `1331.5` MiB, after `6945.8` MiB
  - `--slots 8` Run 1 (cold-vs-warm): before `5390.2` MiB, min `1269.4` MiB, after `6735.3` MiB
  - `--slots 1` control: before `6735.3` MiB, min `2548.4` MiB, after `8519.5` MiB
- **Repo hygiene:** zero edits to `universal_server.py`, zero C++ compilation, local checkout untouched, strict JSON (`allow_nan=False`), zero forbidden path leaks.
