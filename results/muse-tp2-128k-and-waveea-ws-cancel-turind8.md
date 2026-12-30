# Muse Glimmer 1.5 `2× B70 TP2` `8K/64K/124K` (Pre-`#580` `HD=128` Anchor) & Card-4 Wave EA `#802` WS Cancel Proof (`TurinD8`)

- **Wave:** `b70-muse-tp2-128k-and-waveea-ws-cancel-turind8`
- **Host:** `steve-TURIND8-2L2T` (Part 1: `cards 0,1` TP2 + Card `4` TP1 `n8k` ref; Part 2: Card `4` `MiniCPM-o-5.5 --omni`)
- **HEAD commit:** `976f5566` (includes Wave EA `8585a51a` nonblocking `_tunnel_websocket` & Wave DZ `e908817c`)
- **Pinned engine binary:** `b70_engine` SHA-256 prefix `19b0c3d90312` *(pre-`#580` `HD=128` TP2 baseline anchor; pre-Wave-2/3 binary disclosed for Part 2 — no vision speed claims)*

---

## Executive Summary

1. **Part 1 — `2× B70 TP2` `Muse-Glimmer-1.5` `8K/64K/124K` (Pre-`#580` `HD=128` Baseline Anchor):**
   - **`6/6 PASS`** (`Balanced` + `Lossless` × `8K/64K/124K`), cards `2..5` completely idle (`0.002 GiB` each); `TP2 fdinfo`: `r0=10.921 GiB`, `r1=10.576 GiB` (vs `TP1 r4=15.931 GiB`).
   - **`Lossless`:** **`3/3` `100.0%` BIT-EXACT `TP2 == TP1`** across `8K` (`365/365`, `sha=8f0a0f14592d`), `64K` (`365/365`, `sha=33936908d224`), and **`124K` (`383/383`, `sha=fad6535c6fc0`)**, scaling **`1.45×–1.49×` prefill** and **`1.40×–1.62×` decode**!
   - **`Balanced`:** **`3/3` `content_exact=True`** (`reasoning` diverges at `first_diff=267/296/273`), scaling **`1.39×–1.42×` prefill** and **`1.57×` (`8K`) / `1.16×` (`64K`) / `0.929×` (`124K`) decode** — highlighting the pre-`#580` `HD=128` attention/TP-exchange ceiling where `TP2 Balanced` decode (`29.48 t/s`) drops slightly below `TP1` (`31.73 t/s`) and nearly converges with `TP2 Lossless` (`28.89 t/s`) at `124K`.
2. **Part 2 — Live Card-4 Wave EA (`#802` Nonblocking `_tunnel_websocket`) Managed `b70d → /v1/realtime` Proof:**
   - **Upgrade & session:** `HTTP/1.1 101 Switching Protocols`, `session.created=True`, `session.updated=True`.
   - **Multi-turn recall over nonblocking WS tunnel:** Turn 1 → **`STORED`** (`status=completed`, `ttft=207.2 ms`); Turn 2 → **`COBALT-42`** (`status=completed`, `ttft=88.67 ms`, `multiturn_recall_pass=True`).
   - **Real mid-stream `response.cancel`:** Sent after **`3` `response.output_text.delta` frames** (`max_output_tokens=256`); server returned **`response.done` `status=cancelled`** in **`40.78 ms`** (`total=486.12 ms`, stopped mid-word at `"...Thre"`).
   - **Post-cancel recovery:** Next turn returned **`POST_CANCEL_OK`** (`status=completed`, `ttft=87.09 ms`, `recovery_pass=True`).
   - **Disconnect drain:** `b70d /admin/stats` `slots[0].in_flight` transitioned **`0 → 1 → 0` within `378.4 ms`** of WS close (`requests_active=0`, `worker_resets=0/0`, `same_engine_pids=True`, `orphans=0`).

---

## Part 1 — `2× B70 TP2` vs `TP1` (`f9a3c1f760` + Live `n8k` Ref, Pre-`#580` `HD=128` Anchor)

| Mode | Prompt (`pt`) | PF `TP1 → TP2` (t/s) | Dec `TP1 → TP2` (t/s) | Bit-Exact (`fd`) | `content` Exact | `TP1` / `TP2` SHA-12 | `TP2` Pass |
|---|---|---|---|---|---|---|---|
| `balanced` | `n8k` (`8264`) | `1785.24` → **`2531.61`** (`1.418×`) | `36.19` → **`56.89`** (`1.572×`) | `False` (`267`) | `True` | `e403cbdd542d` / `edc445982a8d` | `True` |
| `balanced` | `n64k` (`63424`) | `1465.60` → **`2048.95`** (`1.398×`) | `33.92` → **`39.27`** (`1.158×`) | `False` (`296`) | `True` | `33936908d224` / `ba44416d6767` | `True` |
| `balanced` | `n124k` (`121737`) | `1213.22` → **`1688.69`** (`1.392×`) | `31.73` → **`29.48`** (`0.929×`) | `False` (`273`) | `True` | `236d35923945` / `4f66c1ae6d64` | `True` |
| `lossless` | `n8k` (`8264`) | `743.46` → **`1107.96`** (`1.490×`) | `33.68` → **`54.44`** (`1.616×`) | `True` (`None`) | `True` | `8f0a0f14592d` / `8f0a0f14592d` | `True` |
| `lossless` | `n64k` (`63424`) | `653.94` → **`969.67`** (`1.483×`) | `25.75` → **`38.24`** (`1.485×`) | `True` (`None`) | `True` | `33936908d224` / `33936908d224` | `True` |
| `lossless` | `n124k` (`121737`) | `583.01` → **`846.27`** (`1.452×`) | `20.67` → **`28.89`** (`1.398×`) | `True` (`None`) | `True` | `fad6535c6fc0` / `fad6535c6fc0` | `True` |

- **`TP2` VRAM & Host RAM:** `r0=10.921 GiB`, `r1=10.576 GiB`, `r2..r5=0.002 GiB` (`Balanced` & `Lossless`); `mem_min` clean above swap pressure (`TP2` `MemAvailable` recovered to `6,566 MiB` during `Lossless` `124K`).
- **Full raw token ID arrays** + SHA-256 digests saved in the companion `.json` receipt for exact replay against post-`#580` `HD=128` builds.

---

## Part 2 — Live Card-4 Wave EA (`#802`) Managed `b70d → /v1/realtime` Proof

> **Binary disclosure:** Executed against pinned pre-Wave-2/3 `b70_engine` (`19b0c3d90312`) symlink-bundled with HEAD `cli/b70` + `arcane/serve`. No vision speed claims are made.

| Step | Result | Details |
|---|---|---|
| WS Upgrade | **`PASS`** | `HTTP/1.1 101 Switching Protocols`, `session.created=True`, `session.updated=True` |
| `in_flight` while open | **`PASS`** | `slots[0].in_flight`: `0 → 1` (`total_in_flight=1`) |
| Turn 1 (store) | **`PASS`** | `text='STORED'`, `status=completed`, `ttft=207.2 ms` |
| Turn 2 (recall) | **`PASS`** | `text='COBALT-42'`, `status=completed`, `ttft=88.67 ms` |
| Mid-stream `response.cancel` | **`PASS`** | Sent after `3` `response.output_text.delta` frames (`max_output_tokens=256`); **`status=cancelled`**, `cancel_to_done_ms=40.78 ms`, `total_ms=486.12 ms` |
| Post-cancel recovery | **`PASS`** | `text='POST_CANCEL_OK'`, `status=completed`, `ttft=87.09 ms` |
| Disconnect drain | **`PASS`** | `slots[0].in_flight`: **`1 → 0`** in **`378.4 ms`**, `resets=0/0`, `same_engine_pids=True`, `orphans=0` |

- Note: `/admin/stats` tracks active daemon slots under `slots[0].in_flight` (top-level `requests_active` is absent; nested under `daemon`/active counters).
- **Card-4 residency & RAM:** `fd_ready r4=23.962 GiB` (`r0..r3,r5=0.002 GiB`), `mem_ready=5426.4 MiB`, `mem_min=5126.2 MiB`.

---

## Hygiene & Audit

- Zero repo/engine/CLI/server edits; zero C++ compiles; `LOCAL_LAB_DIRTY=0`.
- `0` orphaned engine processes across all runs.
- `journalctl -k --after-cursor` fault delta: **`0`** (count unchanged at `14` across baseline and post-wave).
- `dmesg_fault_delta`: `null` (`Operation not permitted`).
- Post-wave `MemAvailable`: `5,021 MiB`.
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in `.json` or `.md`.
