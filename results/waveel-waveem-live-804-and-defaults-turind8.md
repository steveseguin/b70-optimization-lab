# Live Proof: Wave EL (`#804`) Host-RAM Budgeting & Wave EM (`260006c8`) Out-of-the-Box `1M` Defaults (`TurinD8`)

- **Wave:** `b70-waveel-waveem-live-804-and-longctx-defaults-turind8`
- **Host:** `steve-TURIND8-2L2T` (`6× Intel Arc Pro B70 32 GiB`, `15 GiB` RAM, zero-compile track)
- **HEAD commit:** `83c66368` (includes Wave EL `5854504f` & Wave EM `260006c8`)
- **Pinned engine binary:** `b70_engine` SHA-256 prefix `19b0c3d90312` *(zero C++ compiles)*

---

## Executive Summary

1. **Part 1 — Wave EL (`#804`) Multi-Replica Host-RAM Budgeting (`6× TP1` Muse, `PASS`):**
   - **1a (`B70_HOST_CACHE_MB=1024`, zero inference):** `cli/b70 plan` stderr, live serve log, AND live `/health` all emitted the explicit `#804` warning WITHOUT silently overriding the user's cap (`6 × 1024 = 6,144 MiB` vs `usable=4295 MiB`, `headroom=-1849 MiB`, `status='unsafe'`, `fits=False`, `recommended<=715 MiB`, `resets=0`, `orphans=0`).
   - **1b (`B70_HOST_CACHE_MB` UNSET):** Live `/health` exposed auto-sized **`448 MiB/rep × 6 = 2688 MiB`** (`headroom=+1676 MiB`, `status='ok'`, `fits=True`, `warning=None`); `Barrier(7)` 6-request mixed sanity burst cleared **`6/6 PASS`** (`wall=16.968s`, **`117.34 tok/s`** aggregate, **`35.81`** t/s mean per-req decode, `0` resets, `0` orphans).
2. **Part 2 — Wave EM (`260006c8`) Out-of-the-Box `1M` Defaults (`6× B70 EP6 --ctx 1048576`, ALL 3 env vars UNSET, `2/2 PASS`):**
   - With `B70_PREFILL_STALL_TIMEOUT`, `B70_SERVER_PREFILL_STALL_TIMEOUT`, and `B70_HOST_CACHE_MB` **ALL UNSET**:
     - `default_prefill_stall_timeout(1048576, 300.0)` = **`1200.0 s`**
     - `b70d` `_upstream_read_timeout(ctx=1048576)` = **`1260.0 s`**
     - Auto-sized `host_cache_budget` in planner & live `/health` = **`2048 MiB`** (`estimated_snapshot_bytes_per_replica=1,679,818,752`, `headroom=+2541 MiB`, `status='ok'`, `fits=True`)
   - Live 2-turn `~504K` check (`fd_ready=169.779 GiB`): **`T1` (`503,085t` cold)** `180,670.47 ms` / **`64.34 t/s`** DSpark (`stop`, `PASS`) → **`T2` (`503,991t`, `503,808 = 99.96%` cached)** **`977.50 ms` (`184.829×` FASTER!)** / **`59.65 t/s`** (`stop`, `PASS`), `0` HTTP 502, `0` resets, `0` orphans!

---

## Part 1 — Wave EL (`#804`) `6× TP1` Muse Host-Cache Budgeting

| Check | `B70_HOST_CACHE_MB` | Aggregate Cap | Usable RAM | Headroom | `fits` / `status` | Recommended Per-Rep | Warning Emitted | Result |
|---|---|---:|---:|---:|---|---:|---|---|
| `1a` (`cli/b70 plan` / py probe) | `1024` (explicit) | `6,144 MiB` | `4,403 MiB` | `-1,741 MiB` | `False` / `unsafe` | `<= 733 MiB` | **Yes** (stderr) | **`PASS`** (cap preserved) |
| `1a` (live `/health`, 0 req) | `1024` (explicit) | `6,144 MiB` | `4295 MiB` | `-1849 MiB` | `False` / `unsafe` | `<= 715 MiB` | **Yes** (serve log) | **`PASS`** (`resets=0`, `orph=0`) |
| `1b` (live `/health` + `Barrier(7)`) | **UNSET** (default) | `2688 MiB` | `4364 MiB` | `+1676 MiB` | `True` / `ok` | `448 MiB` | `None` | **`6/6 PASS`**, `117.34 t/s` |

- **1b `Barrier(7)` RAM/VRAM:** `ready_s=40.02`, `fd_ready=101.130 GiB`, `mem_before=5549.9 MiB`, `mem_ready=3936.4 MiB`, `mem_min=3157.8 MiB`, `mem_after=5657.1 MiB`, `swap_free_min=21913.6 MiB`, `total_process_elapsed_s=60.85`, `same_engine_pids=True`, `resets=0/0`, `orphans=0`.

---

## Part 2 — Wave EM (`260006c8`) Out-of-the-Box `1M` Defaults (`--ctx 1048576`, ALL Env Vars UNSET)

| Turn | Role | Prompt | Cached (%) | Out Tok | TTFT (ms) | vs T1 Cold | DSpark Decode (t/s) | Finish | Pass |
|---:|---|---:|---:|---:|---:|---:|---:|---|---|
| 1 | `~503K` cold (`ShardAllocator`) | 503,085 | 0 (0.00%) | 723 | 180,670.47 | 1.000× | **64.34** | `stop` | `True` |
| 2 | Warm edit (`ShardPlanner`, `SP-504`) | 503,991 | **503,808 (99.96%)** | 655 | **977.50** | **`184.829×`** | **59.65** | `stop` | `True` |

- **VRAM & RAM:** `fd_ready={'r0': 28.21, 'r1': 27.668, 'r2': 27.797, 'r3': 28.126, 'r4': 27.925, 'r5': 30.053}` (`169.779 GiB` total), `mem_before=5527.3 MiB`, `mem_ready=2385.6 MiB`, `mem_min=1201.7 MiB`, `mem_after=8474.1 MiB`, `swap_free_min=20496.5 MiB`, `total_process_elapsed_s=255.69`, `same_engine_pids=True`, `resets=0/0`, `orphans=0`.

---

## Minor Telemetry Observations (Non-Blocking)

1. In both Part 1b and Part 2, `planner.evaluate_plan_host_cache_budget()` reported `explicit_override=False`, while live `/health` reported `explicit_override=True` (likely because the launcher injects the auto-sized `B70_HOST_CACHE_MB` env var before spawning `universal_server.py`).
2. Live `/health` did not expose a top-level `prefill_stall_timeout` field (`None`).

---

## Hygiene & Audit

- Zero repo/engine/CLI/server edits; zero C++ compiles; `LOCAL_LAB_DIRTY=0`.
- `0` orphaned engine processes across all runs (`NO_ENGINE_PROCS`).
- `journalctl -k --after-cursor` fault delta: **`0`** (count unchanged at `14` across baseline and post-wave).
- `dmesg_fault_delta`: `null` (`Operation not permitted`).
- Post-wave `MemAvailable`: `8,144 MiB`; `SwapFree`: `21,878 MiB`.
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in `.json` or `.md`.
