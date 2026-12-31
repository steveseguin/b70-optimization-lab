# Wave EC DeepSeek-V4.1 `EP6 252K` (`213.78×` TTFT) & `EP4 64K` (`49.91×` TTFT) 3-Turn Agent Sessions (`TurinD8`)

- **Wave:** `b70-waveec-dsv41-252k-and-ep4-64k-agent-session-turind8`
- **Host:** `steve-TURIND8-2L2T` (`6× Intel Arc Pro B70 32 GiB`, `15 GiB` RAM, zero-compile track)
- **HEAD commit:** `a77bbafc` (includes Wave EC `eb979fb9` unified 4-header `--slots 1` session cache)
- **Pinned engine binary:** `b70_engine` SHA-256 prefix `19b0c3d90312`

---

## Executive Summary

1. **Part 1 — `6× B70 EP6` `DeepSeek-V4.1` `252K` 3-Turn Coding-Agent Session (`--slots 1 --ctx 262144 --kv fp4 --tool-dialect deepseek_dsml`, `spec=dspark`):**
   - **`3/3 PASS`** (`stop` / `stop` / `tool_calls`), `0` resets, `0` orphans, `0` kernel faults!
   - **T1 (`255,120t` cold):** `ttft=80,018.88 ms`, **`86.69 tok/s`** DSpark (`737t`, `ShardAllocator`, `PASS`).
   - **T2 (`256,040t` warm edit):** **`255,857/256,040 (99.93%)` cached** — **`ttft=417.77 ms` (`191.538×` FASTER!)**, **`84.53 tok/s`** DSpark (`607t`, `ShardPlanner`, `PASS`).
   - **T3 (`256,739t` warm DSML tool call):** **`256,647/256,739 (99.96%)` cached** — **`ttft=374.31 ms` (`213.777×` FASTER!)**, **`108.73 tok/s`** DSpark (`90t`, `create_ticket(service="arc-kv-router-06", priority="P1", summary="fp4 kv cache stall on shard r3 [SP-168]")`, `PASS`).
2. **Part 2 — `4× B70 EP4` `DeepSeek-V4.1` `64K` 3-Turn Coding-Agent Session (`cards 0,1,2,3`, `r4/r5=0.002 GiB` idle, `--slots 1 --ctx 131072 --kv fp4 --tool-dialect deepseek_dsml`, `spec=dspark`):**
   - **`3/3 PASS`** (`stop` / `stop` / `tool_calls`), `0` resets, `0` orphans, `0` kernel faults!
   - **T1 (`64,730t` cold):** `ttft=34,671.33 ms`, **`48.34 tok/s`** DSpark (`290t`, `ExponentialBackoff`, `PASS`).
   - **T2 (`65,208t` warm edit):** **`65,020/65,208 (99.71%)` cached** — **`ttft=1,056.03 ms` (`32.832×` FASTER!)**, **`45.69 tok/s`** DSpark (`481t`, `RetryBudget`, `PASS`).
   - **T3 (`65,782t` warm DSML tool call):** **`65,689/65,782 (99.86%)` cached** — **`ttft=694.69 ms` (`49.909×` FASTER!)**, **`58.05 tok/s`** DSpark (`91t`, `create_ticket(service="arc-kv-router-06", priority="P1", summary="fp4 kv cache stall on shard r3 [RB-4005]")`, `PASS`).

---

## Part 1 — `6× B70 EP6` `252K` Coding-Agent Table

| Turn | Role | Prompt | Cached (%) | Out Tok | TTFT (ms) | vs T1 Cold | DSpark Decode (t/s) | Finish | Pass |
|---:|---|---:|---:|---:|---:|---:|---:|---|---|
| 1 | `~255K` cold (`ShardAllocator`) | 255,120 | 0 (0.00%) | 737 | 80018.88 | 1.000× | **86.69** | `stop` | `True` |
| 2 | Warm edit (`ShardPlanner`) | 256,040 | **255,857 (99.93%)** | 607 | **417.77** | **`191.538×`** | **84.53** | `stop` | `True` |
| 3 | Warm DSML `create_ticket` | 256,739 | **256,647 (99.96%)** | 90 | **374.31** | **`213.777×`** | **108.73** | `tool_calls` | `True` |

- **VRAM & RAM:** `fd_ready={'r0': 28.08, 'r1': 27.538, 'r2': 27.666, 'r3': 27.866, 'r4': 27.664, 'r5': 29.792}`, `fd_post={'r0': 28.13, 'r1': 27.587, 'r2': 27.716, 'r3': 27.915, 'r4': 27.705, 'r5': 29.816}`, `mem_before=7074.7 MiB`, `mem_ready=3594.7 MiB`, `mem_min=1269.5 MiB`, `mem_after=7956.8 MiB`, `same_engine_pids=True`, `resets=0/0`, `orphans=0`.
- **Note:** An initial `252K` run with `max_tokens=512` on T1/T2 reached `159.84×` (`503.60 ms`) on T2 and `202.38×` (`397.74 ms`, `PASS`) on T3, clipping T1/T2 right before their trailing checksum/tag lines; bumping T1/T2 to `768` tokens produced the clean `3/3 PASS` table above.

---

## Part 2 — `4× B70 EP4` `64K` Coding-Agent Table (`r4/r5` Idle)

| Turn | Role | Prompt | Cached (%) | Out Tok | TTFT (ms) | vs T1 Cold | DSpark Decode (t/s) | Finish | Pass |
|---:|---|---:|---:|---:|---:|---:|---:|---|---|
| 1 | `~65K` cold (`ExponentialBackoff`) | 64,730 | 0 (0.00%) | 290 | 34671.33 | 1.000× | **48.34** | `stop` | `True` |
| 2 | Warm edit (`RetryBudget`) | 65,208 | **65,020 (99.71%)** | 481 | **1056.03** | **`32.832×`** | **45.69** | `stop` | `True` |
| 3 | Warm DSML `create_ticket` | 65,782 | **65,689 (99.86%)** | 91 | **694.69** | **`49.909×`** | **58.05** | `tool_calls` | `True` |

- **VRAM & RAM:** `fd_ready={'r0': 30.849, 'r1': 30.884, 'r2': 30.897, 'r3': 30.931, 'r4': 0.002, 'r5': 0.002}`, `fd_post={'r0': 30.916, 'r1': 30.954, 'r2': 30.963, 'r3': 30.999, 'r4': 0.002, 'r5': 0.002}`, `mem_before=6485.8 MiB`, `mem_ready=4672.2 MiB`, `mem_min=2738.1 MiB`, `mem_after=7129.8 MiB`, `same_engine_pids=True`, `resets=0/0`, `orphans=0`.

---

## Hygiene & Audit

- Zero repo/engine/CLI/server edits; zero C++ compiles; `LOCAL_LAB_DIRTY=0`.
- `0` orphaned engine processes across both runs.
- `journalctl -k --after-cursor` fault delta: **`0`** (count unchanged at `14` across baseline and post-wave).
- `dmesg_fault_delta`: `null` (`Operation not permitted`).
- Post-wave `MemAvailable`: `7,844 MiB`.
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in `.json` or `.md`.
