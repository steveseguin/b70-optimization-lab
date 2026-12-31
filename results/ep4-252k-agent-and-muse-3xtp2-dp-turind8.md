# `4× B70 EP4` `252K` Coding-Agent (`171.56×` TTFT) & `6× B70` Muse `3× TP2 DP` Matrix (`TurinD8`)

- **Wave:** `b70-ep4-252k-agent-and-muse-3xtp2-dp-turind8`
- **Host:** `steve-TURIND8-2L2T` (`6× Intel Arc Pro B70 32 GiB`, `15 GiB` RAM, zero-compile track)
- **HEAD commit:** `5854504f` (includes `2690be8312`, Wave EE `8e51c506`, Wave EC `eb979fb9`)
- **Pinned engine binary:** `b70_engine` SHA-256 prefix `19b0c3d90312` *(pre-`#580` `HD=128`; zero C++ compiles)*

---

## Executive Summary

1. **Part 1 — `4× B70 EP4` `252K` 3-Turn Coding-Agent (`r4/r5=0.002 GiB` idle, `3/3 PASS`, `0` resets):**
   - **T1 (`255,120t` cold):** `ttft=134,147.13 ms` (`134.15 s`), **`53.33 tok/s`** DSpark (`644t`, `ShardAllocator`, exact `6*(32-4)=168`, `stop`, `PASS`).
   - **T2 (`255,947t` warm edit):** **`255,764/255,947 (99.93%)` cached** — **`ttft=1,160.77 ms` (`115.567×` FASTER!)**, **`49.91 tok/s`** DSpark (`743t`, `ShardPlanner`, `SP-168`, `stop`, `PASS`).
   - **T3 (`256,782t` warm DSML tool call):** **`256,690/256,782 (99.96%)` cached** (two snapshots fit inside `1,024 MiB` on EP4!) — **`ttft=781.91 ms` (`171.563×` FASTER!)**, **`65.45 tok/s`** DSpark (`89t`, `create_ticket(service="arc-kv-router-06", priority="P1", summary="fp4 kv cache stall on shard r3 (SP-168)")`, `tool_calls`, `PASS`).
2. **Part 2 — `6× B70` `Muse-Glimmer-1.5` `3× TP2 DP` Capability Gate & Live Matrix:**
   - **Capability gate confirmed:** `cli/b70 plan` and `universal_server.py` (`planner.py:2757,2975`, `universal_server.py:5326-5328`) reject `--slots > 1` on ANY multi-card Muse replica (`rc=1`, `"Muse Glimmer --slots > 1 requires 1 card per replica"`), ruling out both `3× TP2 DP --slots 8` and `2× B70 TP2 --slots 8`.
   - **Live `6× B70 3× TP2 DP --slots 1` (`0,1;2,3;4,5`, `23.03s` startup, `59.943 GiB` total VRAM, `9/9/9` exact balance, `0` resets):**
     - **Subtest 2a (`Barrier(4)`, 3 concurrent slots):** **`3/3 PASS`**, `wall=20.611s`, **`62.35 tok/s`** aggregate, per-req decode **`23.73`** (`14.70–28.79`) t/s, `ttft mean=1115.41 ms`.
     - **Subtest 2b (`Barrier(25)`, 24 mixed requests):** **`24/24 PASS`**, `wall=171.645s`, **`49.18 tok/s`** aggregate, per-req decode **`17.23`** (`14.43–22.62`) t/s, `ttft mean=84,506.54 ms` (queued 8-deep per single-slot replica).
   - **Takeaway vs `6× TP1 DP --slots 8` (`dcb02a9ab3` / `976f55660e`):** `6× TP1 DP` hits **`745.73 tok/s` @ 48 slots** — **`15.16×`** higher aggregate burst goodput than `3× TP2 DP --slots 1` (`49.18 tok/s`) and **`11.96×`** vs 3-slot peak (`62.35 tok/s`).

---

## Part 1 — `4× B70 EP4` `252K` 3-Turn Coding-Agent (`--ctx 262144`)

| Turn | Role | Prompt | Cached (%) | Out Tok | TTFT (ms) | vs T1 Cold | DSpark Decode (t/s) | Finish | Pass |
|---:|---|---:|---:|---:|---:|---:|---:|---|---|
| 1 | `~255K` cold (`ShardAllocator`) | 255,120 | 0 (0.00%) | 644 | 134,147.13 | 1.000× | **53.33** | `stop` | `True` |
| 2 | Warm edit (`ShardPlanner`) | 255,947 | **255,764 (99.93%)** | 743 | **1,160.77** | **`115.567×`** | **49.91** | `stop` | `True` |
| 3 | Warm DSML `create_ticket` | 256,782 | **256,690 (99.96%)** | 89 | **781.91** | **`171.563×`** | **65.45** | `tool_calls` | `True` |

- **VRAM & RAM:** `fd_ready={'r0': 30.85, 'r1': 30.89, 'r2': 30.897, 'r3': 30.933, 'r4': 0.002, 'r5': 0.002}` (`r4/r5=0.002 GiB` idle!), `fd_post={'r0': 30.917, 'r1': 30.962, 'r2': 30.963, 'r3': 31.001, 'r4': 0.002, 'r5': 0.002}`, `mem_before=5332.4 MiB`, `mem_ready=3287.1 MiB`, `mem_min=2233.9 MiB`, `mem_after=7647.4 MiB`, `swap_free_min=21571.4 MiB`, `total_process_elapsed_s=203.98`, `same_engine_pids=True`, `resets=0/0`, `orphans=0`.

### Workstation `EP4` Ladder & `EP4` vs `EP6` `252K`

| Config | Commit | T1 Cold TTFT (ms) | T1 Dec (t/s) | T2 Cached (%) | T2 TTFT (ms) | T2 vs Cold | T3 Cached (%) | T3 TTFT (ms) | T3 vs Cold | T3 Dec (t/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `EP4 64K` | `97933e5a62` | 34,671.33 | 48.34 | 99.71% | 1,056.03 | `32.83×` | 99.86% | 694.69 | `49.91×` | 58.05 |
| **`EP4 252K`** | `this_commit` | **134,147.13** | **53.33** | **99.93%** | **1,160.77** | **`115.57×`** | **99.96%** | **781.91** | **`171.56×`** | **65.45** |
| `EP6 252K` | `97933e5a62` | 80,018.88 | 86.69 | 99.93% | 417.77 | `191.54×` | 99.96% | 374.31 | `213.78×` | 108.73 |

- **`EP6` vs `EP4` at `252K`:** `EP6` is **`1.68×`** faster on cold prefill (`80.02s` vs `134.15s`) and **`1.63×`** faster on T1 DSpark decode (`86.69` vs `53.33 t/s`).

---

## Part 2 — `6× B70` `Muse-Glimmer-1.5` `3× TP2 DP` Capability Gate & Live Matrix

### `--slots > 1` Capability Gate (Programmatic Proof)

- `cli/b70 plan --cards 0,1,2,3,4,5 --replicas 3 --replica-cards 0,1;2,3;4,5 --slots 8` → **`rc=1`**, `"b70 error: Muse Glimmer --slots > 1 requires 1 card per replica"` (`planner.py:2757,2975`, `universal_server.py:5326-5328`).
- `cli/b70 plan --cards 0,1 --slots 8` → **`rc=1`**, `"b70 error: Muse Glimmer --slots > 1 requires 1 card per replica"`.

### Live `6× B70 3× TP2 DP --slots 1` vs `6× TP1 DP --slots 8`

| Config | Replicas × Slots | Burst | PASS | Wall (s) | Prompt / Comp Tok | Aggregate (t/s) | Per-Req Dec Mean (Min–Max) | TTFT Mean / Max (ms) | Balance |
|---|---|---|---|---:|---|---:|---|---|---|
| **`3× TP2 DP`** (`0,1;2,3;4,5`) | `3 × 1 = 3` | `Barrier(4)` (3 req) | `3/3` | 20.611 | 4,029 / 1,285 | **62.35** | 23.73 (14.70–28.79) | 1115.41 / 1661.72 | `[1, 1, 1]` |
| **`3× TP2 DP`** (`0,1;2,3;4,5`) | `3 × 1 = 3` | `Barrier(25)` (24 req) | `24/24` | 171.645 | 32,229 / 8,441 | **49.18** | 17.23 (14.43–22.62) | 84,506.54 / 157,223.35 | `[8, 8, 8]` |
| `6× TP1 DP` (`dcb02a9ab3`) | `6 × 8 = 48` | `Barrier(49)` (48 req) | `48/48` | `22.65` | `64,336` / `16,893` | **`745.73`** | — | — | `[8, 8, 8, 8, 8, 8]` |

- **VRAM & RAM (`3× TP2 DP --slots 1`):** `ready_s=23.03`, `fd_ready={'r0': 10.163, 'r1': 9.818, 'r2': 10.163, 'r3': 9.818, 'r4': 10.163, 'r5': 9.818}` (`59.943 GiB` total), `fd_post={'r0': 10.21, 'r1': 9.865, 'r2': 10.21, 'r3': 9.865, 'r4': 10.21, 'r5': 9.865}` (`60.225 GiB` total), `mem_before=7789.0 MiB`, `mem_ready=5419.7 MiB`, `mem_min=4356.5 MiB`, `mem_after=8036.2 MiB`, `swap_free_min=21909.6 MiB`, `total_process_elapsed_s=219.12`, `same_engine_pids=True`, `resets=0/0`, `orphans=0`.
- **Binary disclosure:** `b70_engine` (`19b0c3d90312`) is pre-`#580` `HD=128`; TP2 single-stream decode is limited both by the `--slots 1` gate and pre-`#580` attention throughput.

---

## Hygiene & Audit

- Zero repo/engine/CLI/server edits; zero C++ compiles; `LOCAL_LAB_DIRTY=0`.
- `0` orphaned engine processes across both runs (`NO_ENGINE_PROCS`).
- `journalctl -k --after-cursor` fault delta: **`0`** (count unchanged at `14` across baseline and post-wave).
- `dmesg_fault_delta`: `null` (`Operation not permitted`).
- Post-wave `MemAvailable`: `7,988 MiB`; `SwapFree`: `21,913 MiB`.
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in `.json` or `.md`.
