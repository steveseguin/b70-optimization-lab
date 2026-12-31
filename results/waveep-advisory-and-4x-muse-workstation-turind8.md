# Wave EP (`a4db9bbaec`) Advisory-Only Check & `4× B70` Workstation Muse Qualification (`TurinD8`)

- **Wave:** `b70-waveep-advisory-and-4x-muse-workstation-turind8`
- **Host:** `steve-TURIND8-2L2T` (Part 1: `6× B70 EP6`; Part 2: `4× B70` cards `0,1,2,3`, `r4/r5` idle; zero-compile track)
- **HEAD commit:** `241e2858` (includes Wave EP `a4db9bbaec`, Wave EL `5854504f`, Wave EC `eb979fb9`)
- **Pinned engine binary:** `b70_engine` SHA-256 prefix `19b0c3d90312` *(zero C++ compiles)*

---

## Executive Summary

1. **Part 1 — Wave EP (`a4db9bbaec`) Advisory-Only Check (`6× B70 EP6 --ctx 1048576 --kv fp4`, `B70_HOST_CACHE_MB` UNSET, zero inference):**
   - **`auto_env={}`**, **`per_replica_cap_mib=1024`**, **`explicit_override=False`** (no silent auto-raise to `2048`!)
   - **`estimated_snapshot_basis='compressed_row_lower_bound'`**, **`estimated_snapshot_is_lower_bound=True`**, `estimated_snapshot_bytes_per_replica=1,679,818,752`
   - Explicit `1M` advisory emitted in `cli/b70 plan` stderr, live serve log (`warning_in_log=True`), AND live `/health`, recommending opt-in `B70_HOST_CACHE_MB=2048` when host RAM permits (`resets=0`, `orphans=0`).
2. **Part 2a — `4× B70` `Muse-Glimmer-1.5` `4× TP1 DP --slots 8` (`Barrier(33)` 32-Slot Burst, `r4/r5=0.008 GiB` idle):**
   - **`32/32 HTTP 200` | `32/32 PASS`**, `wall=20.664s`, **`544.18 tok/s`** aggregate (**`136.04 t/s` per card** — beats `6×` `745.73/6 = 124.29 t/s` per card!), `e2e_in=2,057.59 t/s`, per-req decode **`29.13`** (`26.14–32.00`) t/s, exact **`[8, 8, 8, 8]`** balance (`maxB=8×4`), `host_cache_budget=448 MiB/rep × 4`, `0` resets, `0` orphans!
3. **Part 2b — `4× B70` `Muse-Glimmer-1.5` `4× TP1 DP --slots 1` (`4×3` Multi-Turn `8K → 16K → 24K`, `B70_HOST_CACHE_MB` UNSET):**
   - **`12/12 PASS`**, **`0/12` bleed**, **`sticky_hits=8/8 (100%)`**, `sticky_fallbacks=0`, `r4/r5=0.008 GiB` idle, `0` resets, `0` orphans!
   - **T2 restored `100.0%` of T1 (`33,642/66,127 = 50.87%`)** under `#804`'s auto-budgeted `448 MiB/rep` (`~8.4K × 55 KiB ≈ 440 MiB <= 448 MiB`; **`1.90×`** vs projected cold TTFT `9,336.13 ms`!).
   - **T3 cached `0%` (`17.991s`):** `T2`'s `~16.5K` f16 KV (`~880 MiB`) exceeded `#804`'s safe `448 MiB/rep` cap (honest confirmation that `B70_HOST_CACHE_MB=960` opt-in is required on `Muse f16` once turns cross `~8.4K → 16.5K`).

---

## Part 1 — Wave EP (`a4db9bbaec`) Advisory-Only Verification

| Field | `cli/b70 plan` / Python Probe | Live `/health` (0 inference) |
|---|---|---|
| `auto_env` | `{}` | (no silent raise) |
| `per_replica_cap_mib` | `1024` | `1024` |
| `explicit_override` | `False` | `False` |
| `estimated_snapshot_bytes_per_replica` | `1,679,818,752` | `1,679,818,752` |
| `estimated_snapshot_basis` | `compressed_row_lower_bound` | `compressed_row_lower_bound` |
| `estimated_snapshot_is_lower_bound` | `True` | `True` |
| `status` / `fits` / `warning_in_log` | `ok` / `True` / stderr advisory | `ok` / `True` / `True` |

- `fd_ready={'r0': 28.211, 'r1': 27.668, 'r2': 27.797, 'r3': 28.127, 'r4': 27.925, 'r5': 30.053}` (`169.781 GiB` total), `mem_before=4426.1 MiB`, `mem_after=4843.5 MiB`, `resets=0`, `orphans=0`.

---

## Part 2a — `4× B70` `4× TP1 DP --slots 8` (`Barrier(33)` 32-Slot Burst)

| Metric | `4× B70` (`32` slots) | `6× B70` ref (`dcb02a9ab3`, `48` slots) |
|---|---:|---:|
| HTTP 200 / PASS | **`32/32` / `32/32`** | `48/48` / `48/48` |
| Wall (s) | **`20.664`** | `22.65` |
| Prompt / Completion Tok | `42,518` / `11,245` | `64,336` / `16,893` |
| Aggregate Goodput | **`544.18 tok/s`** | `745.73 tok/s` |
| Per-Card Goodput | **`136.04 tok/s/card`** | `124.29 tok/s/card` |
| Per-Req Decode Mean (Min–Max) | `29.13 (26.14–32.00) t/s` | — |
| TTFT Mean / Max (ms) | `2,360.77 / 3,281.44` | — |
| Balance (`maxB`) | **`[8, 8, 8, 8]`** (`8×4`) | `[8, 8, 8, 8, 8, 8]` (`8×6`) |

- `fd_ready={'r0': 17.258, 'r1': 17.258, 'r2': 17.258, 'r3': 17.258, 'r4': 0.008, 'r5': 0.008}` (`r4/r5=0.008 GiB` idle!), `mem_before=4925.5 MiB`, `mem_ready=3520.3 MiB`, `mem_min=1437.1 MiB`, `mem_after=4531.5 MiB`, `swap_free_min=20970.2 MiB`, `ready_s=28.0`, `resets=0/0`, `orphans=0`.

---

## Part 2b — `4× B70` `4× TP1 DP --slots 1` (`4×3` Heavy Multi-Turn, `B70_HOST_CACHE_MB` UNSET → `448 MiB/rep`)

| Turn | Prompt Sum | Cached Sum (%) | Wall (s) | Mean TTFT (ms) | Sticky (`hit,fb`) | Bleed | PASS |
|---:|---:|---:|---:|---:|---|---:|---|
| 1 | 33,642 | 0 (0.00%) | 6.555 | 4,749.74 | `(0, 0)` | 0 | `4/4` |
| 2 | 66,127 | **33,642 (50.87%)** | **6.797** | **4,907.39** (`1.90×` vs proj cold) | **`(4, 0)`** | 0 | `4/4` |
| 3 | 98,494 | 0 (0.00%) *(T2 ~880 MiB > 448 MiB cap)* | 17.991 | 14,474.06 | **`(4, 0)`** | 0 | `4/4` |

- `fd_ready={'r0': 14.719, 'r1': 14.719, 'r2': 14.719, 'r3': 14.719, 'r4': 0.008, 'r5': 0.008}` (`r4/r5=0.008 GiB` idle!), `mem_before=5398.5 MiB`, `mem_ready=4371.9 MiB`, `mem_min=2489.7 MiB`, `mem_after=5091.5 MiB`, `swap_free_min=20939.3 MiB`, `resets=0/0`, `orphans=0`.

---

## Hygiene & Audit

- Zero repo/engine/CLI/server edits; zero C++ compiles; `LOCAL_LAB_DIRTY=0`.
- `0` orphaned engine processes across all runs (`NO_ENGINE_PROCS`).
- `journalctl -k --after-cursor` fault delta: **`0`** (count unchanged at `14` across baseline and post-wave).
- `dmesg_fault_delta`: `null` (`Operation not permitted`).
- Post-wave `MemAvailable`: `5,414 MiB`; `SwapFree`: `20,939 MiB`.
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in `.json` or `.md`.
