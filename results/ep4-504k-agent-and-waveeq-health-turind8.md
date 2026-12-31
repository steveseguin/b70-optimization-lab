# Wave EQ (`c75ef813f2`) `/health` Telemetry & `4× B70 EP4` **`504K`** Coding-Agent (`228.53×` TTFT) (`TurinD8`)

- **Wave:** `b70-ep4-504k-agent-and-waveeq-health-turind8`
- **Host:** `steve-TURIND8-2L2T` (`cards 0,1,2,3`, `r4/r5` idle, `15 GiB` RAM, zero-compile track)
- **HEAD commit:** `d8a46761` (includes Wave EQ `c75ef813f2`, Wave EP `a4db9bba`, Wave EM `260006c8`, Wave EL `5854504f`)
- **Pinned engine binary:** `b70_engine` SHA-256 prefix `19b0c3d90312` *(zero C++ compiles)*

---

## Executive Summary

1. **Part 1 — Live Wave EQ (`c75ef813f2`) `/health` Telemetry (`2/2 PASS`):**
   - `4× TP1` Muse (`--ctx 32768`, `B70_HOST_CACHE_MB` UNSET, zero inference): **`prefill_stall_timeout_s=300.0`**, **`explicit_override=False`**, `per_replica_cap_mib=448`, `status='ok'`, `r4/r5=0.008 GiB` idle, `0` resets, `0` orphans.
   - `4× B70 EP4` (`--ctx 524288`, ALL 3 timeout/cache env vars UNSET): **`prefill_stall_timeout_s=1200.0`**, **`explicit_override=False`**, `per_replica_cap_mib=1024`, `estimated_snapshot_bytes_per_replica=466,616,320`, `estimated_snapshot_basis='compressed_row_lower_bound'`, `estimated_snapshot_is_lower_bound=True`!
2. **Part 2 — `4× B70 EP4` `504K` (`--ctx 524288`) 3-Turn Coding-Agent (ALL 3 env vars UNSET, `r4/r5=0.002 GiB` idle, `3/3 PASS`):**
   - **T1 (`503,085t` cold):** `ttft=286,459.14 ms` (`286.46 s`), **`62.67 tok/s`** DSpark (`768t`, `fin=length` at `max_tokens=768`, `pass=True`).
   - **T2 (`504,036t` warm edit):** **`503,852/504,036 (99.96%)` cached** — **`ttft=1,253.49 ms` (`228.529×` FASTER!)**, **`50.85 tok/s`** DSpark (`739t`, `stop`, `PASS`).
   - **T3 (`504,867t` warm DSML tool call):** **`503,852/504,867 (99.80%)` cached** — **`ttft=3,693.69 ms` (`77.554×` FASTER!)**, **`62.38 tok/s`** DSpark (`90t`, `create_ticket(service="arc-kv-router-06", priority="P1", summary="fp4 kv cache stall on shard r3 [SP-504]")`, `tool_calls`, `PASS`).

---

## Part 1 — Live Wave EQ (`c75ef813f2`) `/health` Verification

| Config | `--ctx` | `B70_HOST_CACHE_MB` | `prefill_stall_timeout_s` | `explicit_override` | Auto Cap | Status | Result |
|---|---:|---|---:|---|---|---|
| `4× TP1` Muse (0 req) | `32,768` | UNSET | **`300.0`** | **`False`** | `448 MiB/rep` (`1,792` agg) | `ok` | **`PASS`** |
| `4× B70 EP4` DSV4.1 | `524,288` | UNSET | **`1200.0`** | **`False`** | `1,024 MiB` total | `ok` | **`PASS`** |

---

## Part 2 — `4× B70 EP4` `504K` 3-Turn Coding-Agent (`--ctx 524288`, ALL Env Vars UNSET)

| Turn | Role | Prompt | Cached (%) | Out Tok | TTFT (ms) | vs T1 Cold | DSpark Decode (t/s) | Finish | Pass |
|---:|---|---:|---:|---:|---:|---:|---:|---|---|
| 1 | `~503K` cold (`ShardAllocator`) | 503,085 | 0 (0.00%) | 768 | 286,459.14 | 1.000× | **62.67** | `length` | `True` |
| 2 | Warm edit (`ShardPlanner`, `SP-504`) | 504,036 | **503,852 (99.96%)** | 739 | **1,253.49** | **`228.529×`** | **50.85** | `stop` | `True` |
| 3 | Warm DSML `create_ticket` | 504,867 | **503,852 (99.80%)** | 90 | **3,693.69** | **`77.554×`** | **62.38** | `tool_calls` | `True` |

- **Disclosure on T1 `finish_reason=length`:** T1 hit `max_tokens=768` right at the end while passing all runner assertions (`class ShardAllocator`, `168`, `>=200t`, `HTTP 200`).
- **Real-world confirmation of Wave EP's lower-bound label:** `T3` reused `T1`'s `503,852t` snapshot instead of caching `T2`'s snapshot — compressed FP4 rows alone are `445.0 MiB` (`2 × 445 = 890 MiB < 1,024 MiB`), but full snapshot size including SWA/pending/DSpark rings exceeded `512 MiB` each!
- **VRAM & RAM:** `fd_ready={'r0': 30.849, 'r1': 30.885, 'r2': 30.893, 'r3': 30.934, 'r4': 0.002, 'r5': 0.002}` (`r4/r5=0.002 GiB` idle!), `fd_post={'r0': 30.916, 'r1': 30.957, 'r2': 30.96, 'r3': 31.002, 'r4': 0.002, 'r5': 0.002}`, `mem_before=4950.9 MiB`, `mem_ready=3544.2 MiB`, `mem_min=2352.9 MiB`, `mem_after=7224.6 MiB`, `swap_free_min=20789.1 MiB`, `total_process_elapsed_s=359.20`, `same_engine_pids=True`, `resets=0/0`, `orphans=0`.

### Complete `4× B70 EP4` Workstation Ladder (`64K → 252K → 504K`) & `EP4` vs `EP6` `504K`

| Config | Commit | T1 Cold TTFT (ms) | T1 Dec (t/s) | T2 Cached (%) | T2 TTFT (ms) | T2 vs Cold | T3 Cached (%) | T3 TTFT (ms) | T3 vs Cold | T3 Dec (t/s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `EP4 64K` | `97933e5a62` | 34,671.33 | 48.34 | 99.71% | 1,056.03 | `32.83×` | 99.86% | 694.69 | `49.91×` | 58.05 |
| `EP4 252K` | `83c6636883` | 134,147.13 | 53.33 | 99.93% | 1,160.77 | `115.57×` | 99.96% | 781.91 | `171.56×` | 65.45 |
| **`EP4 504K`** | `this_commit` | **286,459.14** | **62.67** | **99.96%** | **1,253.49** | **`228.53×`** | **99.80%** | **3,693.69** | **`77.55×`** | **62.38** |
| `EP6 504K` | `856fff888a` | 181,137.35 | 64.39 | 99.96% | 481.76 | `375.99×` | 99.82% | 877.46 | `206.43×` | 88.16 |

- **`EP6` vs `EP4` at `504K`:** `EP6` is **`1.58×`** faster on cold prefill (`181.14s` vs `286.46s`) and **`1.03×`** faster on T1 decode (`64.39` vs `62.67 t/s`).

---

## Hygiene & Audit

- Zero repo/engine/CLI/server edits; zero C++ compiles; `LOCAL_LAB_DIRTY=0`.
- `0` orphaned engine processes across both runs (`NO_ENGINE_PROCS`).
- `journalctl -k --after-cursor` fault delta: **`0`** (count unchanged at `14` across baseline and post-wave).
- `dmesg_fault_delta`: `null` (`Operation not permitted`).
- Post-wave `MemAvailable`: `7,188 MiB`; `SwapFree`: `21,865 MiB`.
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in `.json` or `.md`.
