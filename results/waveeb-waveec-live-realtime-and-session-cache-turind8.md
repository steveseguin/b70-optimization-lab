# Live Card-4 Wave EB (`#803` + WS Video) & Wave EC (Unified 4-Header `--slots 1` Cache) Receipt (`TurinD8`)

- **Wave:** `b70-waveeb-waveec-live-realtime-and-session-cache-turind8`
- **Host:** `steve-TURIND8-2L2T` (Card `4` `0000:a3:00.0`, zero-compile track)
- **HEAD commit:** `0f2bd7bf` (includes Wave EB `76c8c36d` & Wave EC `eb979fb9`)
- **Pinned engine binary:** `b70_engine` SHA-256 prefix `19b0c3d90312` *(pre-Wave-2/3 binary disclosed for Part 1 protocol/correctness only — **no vision speed claims**)*

---

## Executive Summary

1. **Part 1 — Card-4 Managed `cli/b70 serve minicpm-o-5.5 --omni → b70d WS Proxy → /v1/realtime` (Wave EB `76c8c36d`, NO `--voice-server`):**
   - **(a) Live `#803` Cancel History Isolation (`PASS`):** Turn 1 stored `AMBER-88` (`'STORED'`, `208.67 ms`) → Turn 2 sent `response.cancel` after `3` deltas (`status=cancelled` in **`40.94 ms`**, delivered text stopped cleanly at `"Four is the fourth number we have reached. "`) → Turn 3 answered **`"The exact secret codeword was AMBER-88. The highest number word that appeared in my previous reply was Four."`** (`84.56 ms`, `0` undelivered suffix leaks), `in_flight` drained to `0` in **`378.9 ms`**.
   - **(b) Live Auto-Wired `MiniCpmOEngineVideoAdapter` (`PASS`):** Streamed `320×240` RGB frame (`red circle / blue square / ARCANE-77`, RFC-6455 fragmented ≤ `128 KiB`) via `input_video_buffer.append` (`appended → committed → processed`, `0` errors) → **`'There is a red circle on the left and a blue square on the right. The text reads "ARCANE-77".'`** (`ttft=90.28 ms`, **`vis_ok=True`**) → `input_video_buffer.reset` (`cancel_epoch=1`) → **`'OK_AFTER_RESET, No new frame attached.'`** (`post_reset_pass=True`), `in_flight` drained to `0` in **`379.0 ms`**, `0` resets, `0` orphans.
2. **Part 2 — Card-4 Wave EC (`eb979fb9`) Unified 4-Header `--slots 1 --prefix-cache-dir` Proof (`Muse-Glimmer-1.5`, `ctx=32768`, `kv=f16`):**
   - **ALL FOUR session headers interoperated on `ec-unified-01` with `100.0%` prior-turn restoration:**
     - `T1` (`X-Arcane-Session-Id`): `8,273` prompt, `0` restored, `ttft=4,790.78 ms`, `PASS` (`CODENAME=ZENITH-73 QUOTA_A=415`).
     - `T2` (`X-Session-Id`): `15,126` prompt, **`8,273` restored (`100.0%` of T1)**, **`ttft=4,301.15 ms` (`2.036×` vs proj cold `8,759.26 ms`)**, `PASS`.
     - `T3` (`X-Arcane-Session`): `15,181` prompt, **`15,126` restored (`100.0%` of T2)**, **`ttft=383.61 ms` (`22.917×` vs proj cold `8791.11 ms`)**, `PASS`.
     - `T4` (`X-OpenAI-Session-Id`): `15,217` prompt, **`15,181` restored (`100.0%` of T3)**, **`ttft=395.99 ms` (`22.253×` vs proj cold `8811.95 ms`)**, `PASS`.
   - **Disagreement rejection (`PASS`):** Both `X-Arcane-Session` vs `X-Session-Id` and `X-Arcane-Session-Id` vs `X-OpenAI-Session-Id` returned **HTTP `400`** before hitting the worker.
   - **Important binary honesty note:** `prefix_checkpoint.enabled` is `false` on pinned `19b0c3d90312` (`prefix_ckpt=0`, `prefix_cache_dir` stayed empty at `0` files), yet Wave EC's unified header extraction unlocked `X-Arcane-Session` across all 4 spellings and drove `100.0%` single-slot engine KV prefix reuse (`0 → 8,273 → 15,126 → 15,181`).

---

## Part 1 — Card-4 Wave EB (`76c8c36d`) `/v1/realtime` Proof

> **Binary disclosure:** Run against pinned pre-Wave-2/3 `b70_engine` (`19b0c3d90312`) for protocol/correctness only; **no vision speed claims**.

- **Client framing finding:** `ws_stdlib.py` enforces `MAX_FRAME_BYTES=256 KiB` / `MAX_MESSAGE_BYTES=2 MiB`. An initial unfragmented `320×240` RGB base64 JSON frame (`~307 KiB`) closed with `1009`; RFC 6455 continuation fragmentation (≤ `128 KiB`/frame) streamed cleanly through `b70d` and `ws_stdlib`.
- **Section (a) `#803` Cancel History Isolation:** `T1='STORED'` → `T2` `status=cancelled` (`3` deltas, `40.94 ms`, stopped at `"Four is the fourth number we have reached. "`) → `T3='The exact secret codeword was AMBER-88. The highest number word that appeared in my previous reply was Four.'` (`pass_803=True`, `0` leaks, `drain=378.9 ms`).
- **Section (b) Auto-Wired `MiniCpmOEngineVideoAdapter` + Reset:** `VIDEO_EVENTS=['input_video_buffer.appended', 'input_video_buffer.committed']` + `input_video_buffer.processed` → **`'There is a red circle on the left and a blue square on the right. The text reads "ARCANE-77".'`** (`vis_ok=True`, `ttft=90.28 ms`) → `input_video_buffer.reset` (`cancel_epoch=1`) → **`'OK_AFTER_RESET, No new frame attached.'`** (`post_reset_pass=True`, `drain=379.0 ms`).
- **Residency & RAM:** `fd_ready r4=23.962 GiB` (`r0..r3,r5=0.002 GiB`), `mem_ready=4228.6 MiB`, `mem_min=3873.5 MiB`, `same_engine_pids=True`, `resets=0/0`, `orphans=0`.

---

## Part 2 — Card-4 Wave EC (`eb979fb9`) Unified 4-Header `--slots 1` Proof

| Turn | Request Header | HTTP | Prompt | Restored (`cached`) | `X-Arcane-Session` | TTFT (ms) | vs Proj Cold | Pass | Output |
|---|---|---:|---:|---:|---|---:|---:|---|---|
| `T1` | `X-Arcane-Session-Id: ec-unified-01` | 200 | 8,273 | 0 | `ec-unified-01` | 4,790.78 | 1.000× | `True` | `CODENAME=ZENITH-73 QUOTA_A=415` |
| `T2` | `X-Session-Id: ec-unified-01` | 200 | 15,126 | **8,273** | `ec-unified-01` | **4,301.15** | **`2.036×`** | `True` | `CODENAME=ZENITH-73 SHARD=r4 TOTAL=500` |
| `T3` | `X-Arcane-Session: ec-unified-01` | 200 | 15,181 | **15,126** | `ec-unified-01` | **383.61** | **`22.917×`** | `True` | `ZENITH-73 500` |
| `T4` | `X-OpenAI-Session-Id: ec-unified-01` | 200 | 15,217 | **15,181** | `ec-unified-01` | **395.99** | **`22.253×`** | `True` | `r4` |

| Disagreement Case | Headers | HTTP | Error Message |
|---|---|---:|---|
| `arcane_vs_session` | `X-Arcane-Session=ec-alpha`, `X-Session-Id=ec-beta` | **`400`** | `"X-Arcane-Session and X-Session-Id disagree"` |
| `arcane_id_vs_openai_id` | `X-Arcane-Session-Id=ec-alpha`, `X-OpenAI-Session-Id=ec-beta` | **`400`** | `"X-Arcane-Session-Id and X-OpenAI-Session-Id disagree"` |

- **Residency & RAM:** `fd_ready r4=14.713 GiB` (`r0..r3,r5=0.002 GiB`), `mem_ready=3992.9 MiB`, `mem_min=3183.0 MiB`, `same_engine_pids=True`, `resets=0/0`, `orphans=0`.

---

## Hygiene & Audit

- Zero repo/engine/CLI/server edits; zero C++ compiles; `LOCAL_LAB_DIRTY=0`.
- `0` orphaned engine processes across all runs.
- `journalctl -k --after-cursor` fault delta: **`0`** (count unchanged at `14` across baseline and post-wave).
- `dmesg_fault_delta`: `null` (`Operation not permitted`).
- Post-wave `MemAvailable`: `4,130 MiB`.
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in `.json` or `.md`.
