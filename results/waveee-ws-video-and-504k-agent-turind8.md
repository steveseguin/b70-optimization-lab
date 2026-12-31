# Wave EE Unfragmented `>1 MiB` WS Video (`1009` Bound) & `6× B70 EP6` `504K` Agent (`375.99×` TTFT!) (`TurinD8`)

- **Wave:** `b70-waveee-unfragmented-ws-video-and-504k-agent-turind8`
- **Host:** `steve-TURIND8-2L2T` (Part 1: Card `4` `0000:a3:00.0`; Part 2: `6× B70 EP6`, zero-compile track)
- **HEAD commit:** `97933e5a` (includes Wave EE `8e51c506` & Wave EC `eb979fb9`)
- **Pinned engine binary:** `b70_engine` SHA-256 prefix `19b0c3d90312` *(pre-Wave-2/3 binary disclosed for Part 1 protocol/correctness only — **no vision speed claims**)*

---

## Executive Summary

1. **Part 1 — Card-4 Wave EE (`8e51c506`) Unfragmented High-Res WS Video + `1009` Bound (`PASS`):**
   - **Connection 1 (single UNFRAGMENTED `1,228,968 B` RFC-6455 frame through `b70d` `256 KiB` bounded tunnel):** `640×480` RGB (`921,600 B` raw → `1,228,968 B` JSON, zero manual fragmentation) → `appended → committed → processed` (`221.38 ms`, `0` errors) → **`'There is a red circle on the left and a blue square on the right. The text reads "ARCANE-1080".'`** (`vis_ok=True`, `ttft=236.78 ms`) → `input_video_buffer.reset` (`cancel_epoch=1`) → **`'OK_AFTER_RESET, no new frame attached.'`** (`post_reset_pass=True`), `in_flight` drained to `0` in **`379.4 ms`**.
   - **Connection 2 (`12,587,008 B` = `12 MiB + 4 KiB` oversized single frame):** rejected immediately on the header with **`RFC-6455 1009` (`"message too big"`)**, server remained `status=ready`, `resets=0/0`, `drain=376.6 ms`, `same_engine_pids=True`, `orphans=0`.
2. **Part 2 — `6× B70 EP6` `DeepSeek-V4.1` Half-Million Token (`504K`) 3-Turn Coding-Agent Session (`--slots 1 --ctx 524288 --kv fp4 --tool-dialect deepseek_dsml`, `spec=dspark`):**
   - **`3/3 PASS`** (`stop` / `stop` / `tool_calls`), `0` resets, `0` orphans, `0` kernel faults!
   - **T1 (`503,085t` cold):** `ttft=181,137.35 ms`, **`64.39 tok/s`** DSpark (`723t`, `ShardAllocator`, `PASS`).
   - **T2 (`503,991t` warm edit):** **`503,808/503,991 (99.96%)` cached** — **`ttft=481.76 ms` (`375.991×` FASTER!)**, **`59.22 tok/s`** DSpark (`655t`, `ShardPlanner`, `PASS`).
   - **T3 (`504,738t` warm DSML tool call):** **`503,808/504,738 (99.82%)` cached** — **`ttft=877.46 ms` (`206.434×` FASTER!)**, **`88.16 tok/s`** DSpark (`90t`, `create_ticket(service="arc-kv-router-06", priority="P1", summary="fp4 kv cache stall on shard r3 [SP-504]")`, `PASS`).

---

## Part 1 — Card-4 Wave EE (`8e51c506`) Unfragmented WS Video & `1009` Bound

> **Binary disclosure:** Run against pinned pre-Wave-2/3 `b70_engine` (`19b0c3d90312`) for protocol/correctness only; **no vision speed claims**.

| Connection | Test | Result | Key Details |
|---|---|---|---|
| Conn 1 | Unfragmented `640×480` RGB (`1,228,968 B`) | **`PASS`** | `fragmented=False`, `send_to_commit=221.38 ms`, `'There is a red circle on the left and a blue square on the right. The text reads "ARCANE-1080".'`, `reset_ack` (`cancel_epoch=1`), `'OK_AFTER_RESET, no new frame attached.'`, `drain=379.4 ms` |
| Conn 2 | Oversized `12 MiB + 4 KiB` (`12,587,008 B`) | **`PASS`** | `got_close_frame=True`, **`close_code=1009`**, `reason='message too big'`, `POST_1009 status=ready`, `resets=0`, `drain=376.6 ms` |

- **Residency & RAM:** `fd_ready r4=23.962 GiB → fd_post r4=24.080 GiB` (`r0..r3,r5=0.002 GiB`), `mem_ready=5014.5 MiB`, `mem_min=4671.7 MiB`, `same_engine_pids=True`, `resets=0/0`, `orphans=0`.

---

## Part 2 — `6× B70 EP6` `504K` 3-Turn Coding-Agent Session (`--ctx 524288`)

| Turn | Role | Prompt | Cached (%) | Out Tok | TTFT (ms) | vs T1 Cold | DSpark Decode (t/s) | Finish | Pass |
|---:|---|---:|---:|---:|---:|---:|---:|---|---|
| 1 | `~503K` cold (`ShardAllocator`) | 503,085 | 0 (0.00%) | 723 | 181137.35 | 1.000× | **64.39** | `stop` | `True` |
| 2 | Warm edit (`ShardPlanner`) | 503,991 | **503,808 (99.96%)** | 655 | **481.76** | **`375.991×`** | **59.22** | `stop` | `True` |
| 3 | Warm DSML `create_ticket` | 504,738 | **503,808 (99.82%)** | 90 | **877.46** | **`206.434×`** | **88.16** | `tool_calls` | `True` |

- **VRAM & RAM:** `fd_ready={'r0': 28.124, 'r1': 27.581, 'r2': 27.71, 'r3': 27.953, 'r4': 27.751, 'r5': 29.879}`, `fd_post={'r0': 28.174, 'r1': 27.631, 'r2': 27.76, 'r3': 28.003, 'r4': 27.793, 'r5': 29.903}`, `mem_before=5464.5 MiB`, `mem_ready=1959.7 MiB`, `mem_min=921.9 MiB`, `mem_after=7797.6 MiB`, `same_engine_pids=True`, `resets=0/0`, `orphans=0`.

---

## Hygiene & Audit

- Zero repo/engine/CLI/server edits; zero C++ compiles; `LOCAL_LAB_DIRTY=0`.
- `0` orphaned engine processes across both runs.
- `journalctl -k --after-cursor` fault delta: **`0`** (count unchanged at `14` across baseline and post-wave).
- `dmesg_fault_delta`: `null` (`Operation not permitted`).
- Post-wave `MemAvailable`: `7,842 MiB`.
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in `.json` or `.md`.
