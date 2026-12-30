# Issue #541 — Qwen4 Tool-Stream SSE Decode-Path & Abort-Drain Isolation Audit

Date: 2026-12-30
Host: AI-5090 (Windows 11 + WSL2 Ubuntu 24.04)
Scope: Code audit and deterministic loopback HTTP SSE + abort-drain regression verification of [`arcane/serve/universal_server.py`](../arcane/serve/universal_server.py) (strictly disjoint from wide prefill progress lines in draft PR #539).

## 1. Verdict

**No silent buffering, flush suppression, or abort-drain deadlock bug was found in the Qwen4 (`chatml_qwen`) SSE decode, reasoning splitter, tool parser, or single-slot/wide abort-drain paths of [`arcane/serve/universal_server.py`](../arcane/serve/universal_server.py).**

Specifically:
1. **Incremental SSE during long `<think>...</think>` reasoning (`no-tools` vs `tool_choice="auto"` vs `tool_choice="required"`):**
   - `ThinkStreamSplitter.push()` (`universal_server.py:1744-1767`) buffers at most `len("</think>") - 1 = 7` trailing bytes while inside `<think>` and emits every reasoning delta immediately as tokens arrive.
   - `_emit(rc, txt)` (`universal_server.py:14441-14459`) routes `rc` (`reasoning_content`) directly to `_emit_tool_delta({"reasoning_content": rc})`, bypassing `ToolCallParser.feed()` completely. As a result, `tool_choice="auto"` and `tool_choice="required"` do **not** buffer reasoning behind `ToolCallParser`; only the short `<tool_call>...</tool_call>` block after `</think>` is framed by `ToolCallParser` before emitting structured OpenAI `delta.tool_calls` (preserving `index`, `call_...` ID, `type`, `function.name`, and JSON `function.arguments`).
   - `_flush_frames()` (`universal_server.py:14415-14420`) writes and flushes `self.wfile` immediately after every read batch (single-slot) or token (wide).
   - Verified with a live loopback `ThreadingHTTPServer` synchronization gate in [`arcane/serve/test_qwen4_tool_stream_541.py`](../arcane/serve/test_qwen4_tool_stream_541.py): the scripted worker pauses after the first 64 reasoning tokens and only releases the remaining 1,984 / 4,032 reasoning tokens + `</think>` + `<tool_call>` **after** the unbuffered HTTP client has already received live `reasoning_content` SSE frames (`streamed_before_think_close: true` across all 6 cases).
2. **Abort-drain isolation without supervisor restart or watchdog changes:**
   - **Single-slot cancellable (`supports_cancel=True`, `KP -> G2 -> X`):** On deliberate abortive TCP close (`SO_LINGER(1, 0)`), `_generate_cancellable` sends `X\n` via `_send_cancel_tx()`, drains to terminal `@@DONE ... reason=cancelled`, keeps `ready=True, broken=False, pool_retired=False, recovery_resets=0`, and immediately serves a queued short follow-up request with HTTP `200`.
   - **Single-slot non-cancellable (`supports_cancel=False`, `R+F+G2`):** `_recover_request` drains to `@@DONE`, executes `_reset_locked` (`recovery_resets=1`), keeps `ready=True, broken=False, pool_retired=False`, and immediately serves a queued short follow-up request with HTTP `200`.
   - **Wide-slot (`ContinuousBatchScheduler`, `slots=2`):** Disconnected streaming slot cancels cleanly via `_cancel_active(slot)` with `scheduler_recovery_resets=0` and `active_slots_after=0` without disrupting the worker, and a concurrent/queued short follow-up request completes with HTTP `200`.

## 2. Deterministic Redacted Loopback SSE Timelines (Windows 11, `--emit-redacted-json`)

Zero HTTP headers, prompt text, or reasoning text are recorded — only frame counts, byte counts, relative timestamps (ms), first nonempty delta indices, tool-call structural summaries, finish reasons, and completion counts.

| Mode | Reasoning tokens | HTTP | Streamed before `</think>`? | `reasoning_delta` frames | `content_delta` | `tool_calls_delta` | Total SSE bytes | First reasoning idx / ms | First answer/tool idx / ms | Tool call (`id`, `name`, valid JSON) | `finish_reason` | `completion_tokens` |
|---|---:|---:|:---:|---:|---:|---:|---:|---|---|---|---:|---:|
| `no_tools` | 2,048 | 200 | **true** | 2,048 | 1 | 0 | 399,877 | `0` / 15.0 ms | `2048` / 46.0 ms | — | `stop` | 2,051 |
| `tool_choice="auto"` | 2,048 | 200 | **true** | 2,048 | 0 | 1 | 430,764 | `0` / 16.0 ms | `2048` / 47.0 ms | `call_*`, `get_weather`, valid JSON (18 B) | `tool_calls` | 2,053 |
| `tool_choice="required"` | 2,048 | 200 | **true** | 2,048 | 0 | 1 | 430,764 | `0` / 0.0 ms | `2048` / 31.0 ms | `call_*`, `get_weather`, valid JSON (18 B) | `tool_calls` | 2,053 |
| `no_tools` | 4,096 | 200 | **true** | 4,096 | 1 | 0 | 799,237 | `0` / 16.0 ms | `4096` / 47.0 ms | — | `stop` | 4,099 |
| `tool_choice="auto"` | 4,096 | 200 | **true** | 4,096 | 0 | 1 | 860,844 | `0` / 15.0 ms | `4096` / 62.0 ms | `call_*`, `get_weather`, valid JSON (18 B) | `tool_calls` | 4,101 |
| `tool_choice="required"` | 4,096 | 200 | **true** | 4,096 | 0 | 1 | 860,844 | `0` / 16.0 ms | `4096` / 63.0 ms | `call_*`, `get_weather`, valid JSON (18 B) | `tool_calls` | 4,101 |

## 3. Separate Abort-Drain Gate Results (Solo & Queued Follow-Up)

| Lane | Queued follow-up | Frames before RST | Terminal worker replies | Drain / resets | Worker healthy (`ready`, `!broken`, `!retired`) | Follow-up HTTP / `finish_reason` / chars / `[DONE]` |
|---|:---:|---:|---|---|:---:|---|
| `single_slot_cancel_x` | No | 2 (1,136 B) | `@@DONE 4 10 reason=cancelled`, `@@DONE 1 5` | `X` cancel (`recovery_resets=0`) | **PASS** | `200` / `stop` / `8` / `1` |
| `single_slot_cancel_x` | Yes | 2 (1,136 B) | `@@DONE 4 10 reason=cancelled`, `@@DONE 1 5` | `X` cancel (`recovery_resets=0`) | **PASS** | `200` / `stop` / `8` / `1` |
| `single_slot_recover_drain` | No | 2 (1,136 B) | `@@DONE 40 20`, `@@DONE 1 5` | drain + `R` (`recovery_resets=1`) | **PASS** | `200` / `stop` / `8` / `1` |
| `single_slot_recover_drain` | Yes | 2 (1,136 B) | `@@DONE 40 20`, `@@DONE 1 5` | drain + `R` (`recovery_resets=1`) | **PASS** | `200` / `stop` / `8` / `1` |
| `wide_scheduler` (`slots=2`) | No | 2 (1,136 B) | slot cancelled, `active_slots_after=0` | `scheduler_recovery_resets=0` | **PASS** | `200` / `stop` / `8` / `1` |
| `wide_scheduler` (`slots=2`) | Yes | 2 (1,136 B) | slot cancelled, `active_slots_after=0` | `scheduler_recovery_resets=0` | **PASS** | `200` / `stop` / `8` / `1` |

## 4. Verification Commands & CI Coverage

- **WSL2 Ubuntu (full `arcane/serve` suite):** `python3 -B -m unittest discover -s arcane/serve -p 'test_*.py'` → **`Ran 1139 tests in 85.434s — OK (skipped=11)`** (includes `test_qwen4_tool_stream_541.py` automatically).
- **Windows 11 (`test_qwen4_tool_stream_541.py` standalone + Windows CI serve suite):**
  - `python -B -m unittest -v arcane.serve.test_qwen4_tool_stream_541` → **3/3 test methods (12 subtests) OK in 2.583s**.
  - Added `test_qwen4_tool_stream_541.py` to the `windows-engine-pipe` job in [`.github/workflows/repository-hygiene.yml`](../.github/workflows/repository-hygiene.yml) (Linux `arcane/serve` `unittest discover` already picks it up automatically).
