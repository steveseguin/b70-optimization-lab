# Wave-P2C — `POST /v1/translate/live` Multi-Language SSE Fan-Out

- **Date:** 2026-12-29 (UTC)
- **Base commit:** `37001fc3cb` (Wave-P2A)
- **models:** `opus=none(track-b-p2d) kimi=impl+r1-fix+r2-fix+r3-fix astra=r1+r2+r3+r4-xhigh-audit(PASS) carbon=scout+r1+r2+r3+r4-audit(PASS)`
- **playbook:** `updated(playbook/PATTERNS.md)`

## Summary
Implemented pure Python stdlib `POST /v1/translate/live` (both SSE streaming and `stream=false` JSON) on top of Wave-P2A's `WC` + `FK` + `WN` batched KV slot fork, with automatic sequential fallback when `fork_kv=0` or `slots < 2`. Zero GPU rebuilds, zero edits outside `arcane/serve/universal_server.py` and `arcane/serve/test_translate_live_cpu.py`, and zero protected-file changes.

## Hardening & Audit Closure (R1 → R4)
- **R1:** Carbon Pro (`1/5/7 FAIL`) + Astra `xhigh` (`0/8/8 FAIL`)
- **R2:** Carbon Pro (`0/1/4 FAIL`) + Astra `xhigh` (`0/3/11 FAIL`)
- **R3:** Carbon Pro (`0/2/3 FAIL`) + Astra `xhigh` (`0/1/4 FAIL`)
- **R4 Final Sign-Off:**
  - **Carbon Pro R4 (`1bbeea55`):** `P0=0 P1=0 P2=0` — **`VERDICT: PASS`**
  - **Codex Astra 6.3 `xhigh` R4 (`task-23540`):** `P0=0 P1=0 P2=1` — **`VERDICT: PASS`** (one non-blocking P2 test-coverage nit at `test_translate_live_cpu.py:1936-1947`, while independent probes verified final `need=1` step cancellation including malformed replies).

Key invariants locked in by R3/R4 fixes:
1. Queue drain on `queue.Empty` + `job.done.is_set()` routes every remaining delta/finish/error through `process_fork_ev` (no dropped errors, no fake HTTP 200).
2. `worker_touched` gates `_recover_worker()` so `not ready`, `broken`, and pre-command `ContextLengthExceeded` preserve `reset_calls == 0` and `slot_last_ws`.
3. `_LinkedCancel` isolates child cancel per language and updates `_next_poll` strictly on the owning HTTP thread.
4. `start_stream()` wraps `self.end_headers()` inside `_ClientWriteError` (zero second write on header-flush `BrokenPipeError`).
5. Fallback `on_tok` gates SSE emission on decoded `str` (`if delta:`) to avoid empty deltas on split multi-byte UTF-8.
6. Immediate post-`wide_step_masked()` cancellation check prevents fake HTTP 200 during shutdown on a final WN step.
7. Per-slot `slot_last_ws.pop(slot, None)` only after acknowledged `wide_set_sampling(slot, None)`, and `job.done.wait()` before releasing `ModelRegistry` lease/replica.

## Verification
- **CPU tests (`test_translate_live_cpu.py`):** `55/55` passed (`10/10` repeats = **`550/550 OK`**); Astra R4 repeated stress `150/150 OK`.
- **Serve regressions:** `test_residency_cpu` + `test_muse_wide_sampling_serve` + `test_universal_server` = **`269/269 OK`**.
- **Env gate:** `env-check --strict-allowlist` `ok: true (65/22/7/0/0)`.
- **Binary:** unchanged Wave-P2A dual-installed `b70_engine` (`762729616df091e724ece11e35c7dda56be6663dc4b673d37c18196d44f73a4d`).

## Live Card-0 Smoke (`LIVE_SMOKE_P2C=PASS`)
`Qwen3-4B-Q4_K_M.gguf`, `--slots 8 --ctx 4096 --kv f16 --mode lossless`, 8 target languages (Spanish, French, German, Italian, Portuguese, Dutch, Polish, Japanese), `journal_new_gpu_faults=0`:

| Metric | Fallback (`B70_OTHER_FORK_KV=0`) | `fork_kv` (`WC`/`FK`/`WN`) | Speedup |
|---|---:|---:|---:|
| p50 TTFT | `1320.39 ms` | **`268.29 ms`** (`268.26–268.31 ms` spread) | **`4.92×`** |
| Total SSE (`256` tokens) | `2543.53 ms` | **`1205.31 ms`** (`212.4 agg tok/s`) | **`2.11×`** |
| Exact parity vs fallback | baseline | **`8/8` (`all_parity_match: true`)** | exact |

*Honest note vs aspirational `<= 40 ms` target:* Lossless `f16` shared prefix prefill + 7-token lockstep `WN` suffix floor is `~268 ms` on Card-0 `Qwen3-4B`; all 8 languages emit their first token within `0.05 ms` of each other.
