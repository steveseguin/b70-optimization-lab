# Wave-P3A — Pure-Stdlib RFC 6455 WebSocket + OpenAI `/v1/realtime` Bridge

- **Date (UTC):** 2026-12-29
- **Base commit:** `15f7b20f14` (Wave-P2F)
- **models:** `opus=impl+r2-fix+r3-fix kimi=none(track-a-p2f) astra=r1+r2+r3+r4+r5+r6-xhigh-audit(PASS) carbon=scout+r1+r2+r3+r4+r5+r6-audit(PASS)`
- **playbook:** `updated(playbook/PATTERNS.md)`

## Scope
Strictly 3 new pure-stdlib Python files inside `arcane/serve/` (zero edits to `universal_server.py`, zero GPU rebuild, zero third-party deps, zero `.sleep`, zero bare `assert`s):
- `arcane/serve/ws_stdlib.py` — RFC 6455 server/client framing, incremental UTF-8 validation, `Sec-WebSocket-Protocol` token extraction (non-echoing), `drain()` tracking both outbound queue and in-flight `sendall()`, `ws_connect()`, and `ws_reverse_proxy()` (`last_rx` idle check, `1011` upstream drop mapping, `_same_origin` `http`/`https` restriction).
- `arcane/serve/realtime_bridge.py` — OpenAI `/v1/realtime` voice-to-voice session state machine (`IDLE..CLOSED`), private `turn.halted` separate from shared LLM cancel `Event`, per-turn `audio:<epoch>` tags + `drain()` before `response.done(completed)`, chronological conversation snapshots, active `truncate` applied inside `_end_turn()`, sequenced `reset`/`reset_ack` stale-STT gating, FIFO expired manual-commit tombstones, commit/transcribe-only error popping, per-utterance `response.create` attachment with overlapping rejection, immediate `_maybe_respond()` in skip-ahead loop, rollover final timestamp accumulation, nested `<think>` depth stripper, strict `int` `sample_rate`, `X-Arcane-Audio-*` validation, explicit VAD defaults, total 2 s HTTP connect deadline.
- `arcane/serve/test_ws_realtime_cpu.py` — 104 deterministic CPU/loopback regression tests covering RFC 6455, barge-in, spoken-only accounting, drain/write ordering, reset/tombstone/rollover/VAD edges, and stdlib-only / no-sleep enforcement.

## Audit Progression
- R1: Carbon `0/1/12` (test scheduling race) / Astra `xhigh` `0/7/14`
- R2: Carbon `0/0/7 PASS` / Astra `xhigh` `0/6/10`
- R3: Carbon `0/0/5 PASS` / Astra `xhigh` `0/3/1`
- R4: Carbon `0/0/0 PASS` / Astra `xhigh` `0/2/2`
- R5: Carbon `0/0/0 PASS` / Astra `xhigh` `0/1/2`
- **R6: Astra `xhigh` `task-24227` `P0=0 P1=0 P2=0 VERDICT: PASS`** (`104/104` normal/`-O`/`setswitchinterval(1e-6)` + 2/2 in-memory revert checks). Carbon R6 `26a27f83` caught 1 coupled 1-char mismatch at `realtime_bridge.py:987` (`t1_ms > self._start_ms` → `t1_ms >= self._start_ms` for uncommitted listening B at exact `start_ms`); fixed + added `test_listening_vad_final_at_exact_start_ms_is_kept` (`105` tests) → **Carbon R6 re-audit `P0=0 P1=0 P2=0 VERDICT: PASS`**.

## Verification
- `PYTHONDONTWRITEBYTECODE=1 python3 -B -m unittest arcane.serve.test_ws_realtime_cpu`: **`105/105 OK` × 5** (`~3.5 s` each), `0` leaked threads, `0` resource warnings.
- `python3 -O`: **`105/105 OK`**.
- `sys.setswitchinterval(1e-6)`: **`105/105 OK` × 3**.
- Next: **Phase-3B** wires `--voice-server`, 3-line `on_tx_id`, `/v1/realtime`, and `/v1/audio/transcriptions/stream` reverse proxy into `universal_server.py` + `test_ecosystem_bridges.py` + live `1× B70` + `arcane-voice --serve` co-residency smoke & soak.
