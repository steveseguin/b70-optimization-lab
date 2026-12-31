# Wave EC `6× B70 EP6` `DeepSeek-V4.1` **1,000,000-Token** Coding-Agent (`562.17×` TTFT!) & Full `64K → 1M` Scaling Ladder (`TurinD8`)

- **Wave:** `b70-waveec-dsv41-1m-coding-agent-turind8`
- **Host:** `steve-TURIND8-2L2T` (`6× Intel Arc Pro B70` `EP6`, `15 GiB` RAM, zero-compile track)
- **HEAD commit:** `856fff88` (includes Wave EE `8e51c506` & Wave EC `eb979fb9`)
- **Pinned engine binary:** `b70_engine` SHA-256 prefix `19b0c3d90312` *(zero C++ compiles)*
- **Config:** managed `cli/b70 serve --cards 0,1,2,3,4,5 --slots 1 --ctx 1048576 --quality balanced --kv fp4 --tool-dialect deepseek_dsml` (auto-DSpark `spec=dspark`, `k=5`, `X-Arcane-Session-Id: dsv41-1m-agent-01` via `b70d`, `B70_PREFILL_STALL_TIMEOUT=1200`, `B70_HOST_CACHE_MB=2048`)

---

## Executive Summary

1. **`6× B70 EP6` `DeepSeek-V4.1` completes a managed 3-turn coding-agent session at ~1,000,000 tokens (`3/3 PASS`, `0` resets, `0` orphans, `0` kernel faults):**
   - **T1 (`998,724t` cold):** `ttft=447,445.53 ms` (`447.45 s`), **`86.49 tok/s`** DSpark (`221t`, `ShardAllocator`, `HELIOS-1M-K9`, `fin=stop`, `PASS`).
   - **T2 (`999,098t` warm edit):** **`998,945/999,098 (99.98%)` cached** — **`ttft=795.92 ms` (`562.174×` FASTER!)**, **`88.24 tok/s`** DSpark (`204t`, `ShardPlanner`, `SP-1M-168`, `fin=stop`, `PASS`).
   - **T3 (`999,391t` warm DSML tool call):** **`998,945/999,391 (99.96%)` cached** — **`ttft=861.39 ms` (`519.446×` FASTER!)**, **`61.23 tok/s`** DSpark (`105t`, `create_ticket(service="arc-kv-1m-node06", priority="P1", summary="fp4 mla 1m kv audit seal=HELIOS-1M-K9 planner_tag=SP-1M-168")`, `fin=tool_calls`, `PASS`).
2. **Two real `v2.12` `1M` UX findings surfaced and verified workarounds applied** (see below): `300s` default `prefill_stall_timeout` and `1024 MiB` total-across-ranks `B70_HOST_CACHE_MB` default.

---

## `1,000,000`-Token 3-Turn Session (`--ctx 1048576`)

| Turn | Role | Prompt | Cached (%) | Out Tok | TTFT (ms) | vs T1 Cold | DSpark Decode (t/s) | Finish | Pass |
|---:|---|---:|---:|---:|---:|---:|---:|---|---|
| 1 | `~999K` cold (`ShardAllocator`) | 998,724 | 0 (0.00%) | 221 | 447,445.53 | 1.000× | **86.49** | `stop` | `True` |
| 2 | Warm edit (`ShardPlanner`) | 999,098 | **998,945 (99.98%)** | 204 | **795.92** | **`562.174×`** | **88.24** | `stop` | `True` |
| 3 | Warm DSML `create_ticket` | 999,391 | **998,945 (99.96%)** | 105 | **861.39** | **`519.446×`** | **61.23** | `tool_calls` | `True` |

- **Exact T3 tool call:** `create_ticket(service="arc-kv-1m-node06", priority="P1", summary="fp4 mla 1m kv audit seal=HELIOS-1M-K9 planner_tag=SP-1M-168")`
- **Note on T1 code body:** Turn 1 satisfied all runner assertions (`class ShardAllocator`, `HELIOS-1M-K9`, `168`, `finish_reason=stop`, `221t`), though `usable_gib()` returned `num_shards * vram_gib_per_shard - reserve_gib` (`188`) rather than `num_shards * (vram_gib_per_shard - reserve_gib)` (`168`).
- **Host-cache snapshot reuse:** `T2` and `T3` both restored the `998,945t` `T1` snapshot (`~1,526 MiB` total across 6 ranks at `1,602 B/tok`), since `2 × ~1,526 MiB > 2,048 MiB` — the exact same single-snapshot fit behavior seen at `504K` (`503,808t` under `1,024 MiB`).
- **VRAM & RAM:** `fd_ready={'r0': 28.211, 'r1': 27.668, 'r2': 27.797, 'r3': 28.127, 'r4': 27.925, 'r5': 30.053}` (total `169.781 GiB`), `fd_post={'r0': 28.261, 'r1': 27.719, 'r2': 27.847, 'r3': 28.177, 'r4': 27.967, 'r5': 30.078}` (total `170.049 GiB`), `mem_before=5941.0 MiB`, `mem_ready=2315.9 MiB`, `mem_min=1161.2 MiB`, `mem_after=7999.9 MiB`, `swap_free_min=20735.1 MiB`, `total_process_elapsed_s=507.09`, `same_engine_pids=True`, `resets=0/0`, `orphans=0`.

---

## Complete `6× B70 EP6` Coding-Agent Scaling Ladder (`64K → 256K → 504K → 1M`)

| Tier | `--ctx` | `HOST_CACHE_MB` | Commit | T1 Prompt | T1 TTFT (ms) | T1 Dec (t/s) | T2 Cached (%) | T2 TTFT (ms) | T2 vs Cold | T3 Cached (%) | T3 TTFT (ms) | T3 vs Cold | T3 Dec (t/s) | Pass |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `64K` | `131,072` | `1024` | `a77bbafc56` | 64,730 | 18,524.45 | **107.20** | **65,032 (99.71%)** | **228.87** | **`80.94×`** | **65,670 (99.86%)** | **157.15** | **`117.88×`** | 124.70 | `3/3` |
| `256K` | `262,144` | `1024` | `97933e5a62` | 255,120 | 80,018.88 | **86.69** | **255,857 (99.93%)** | **417.77** | **`191.54×`** | **256,647 (99.96%)** | **374.31** | **`213.78×`** | 108.73 | `3/3` |
| `504K` | `524,288` | `1024` | `856fff888a` | 503,085 | 181,137.35 | **64.39** | **503,808 (99.96%)** | **481.76** | **`375.99×`** | **503,808 (99.82%)** | **877.46** | **`206.43×`** | 88.16 | `3/3` |
| `1M` | `1,048,576` | `2048` | `this_commit` | 998,724 | 447,445.53 | **86.49** | **998,945 (99.98%)** | **795.92** | **`562.17×`** | **998,945 (99.96%)** | **861.39** | **`519.45×`** | 61.23 | `3/3` |

---

## `v2.12` `1M` UX Findings (Attempts 1 & 2)

1. **Default `prefill_stall_timeout = 300s` kills healthy `1M` cold prefill (`Attempt 1`):**
   - Managed `cli/b70 serve --ctx 1048576` hit HTTP `502` at `300,593 ms` (`"b70_engine stdout reply timed out (prefill)"`), from `universal_server.py:8022,12850` (note `b70d` already uses `timeout=600s` at `daemon.py:1271`).
   - **Verified workaround:** `B70_PREFILL_STALL_TIMEOUT=1200` allowed clean `T1` completion in `447.45 s`.
   - **Recommended fix:** Auto-scale `prefill_stall_timeout` with `--ctx` (e.g., `>= 900s` for `--ctx >= 524288`).
2. **Default `B70_HOST_CACHE_MB=1024` is summed across all 6 ranks and oversize-skips `1M` FP4 KV (`Attempt 2`):**
   - Attempt 2 passed `T1` (`998,724t`, `447.81 s`, `86.98 t/s`), but `T2` missed host cache and started cold-recomputing (cancelled cleanly after `107 s`, `0` orphans, `0` faults).
   - **Byte math (`deepseek41_graph.hpp` / `xe2_host_cache.hpp:265`):** `(1.5 + 3.0) × 356 = 1,602 bytes/token` total across all 6 ranks → `504K` (`503,808t`) `≈ 770 MiB` fits `1` snapshot in `1,024 MiB`, while `1M` (`998,945t`) `≈ 1,526 MiB > 1,024 MiB` oversize-skips!
   - **Verified workaround:** `B70_HOST_CACHE_MB=2048` delivered `99.98%` / `562.174×` on `T2` and `99.96%` / `519.446×` on `T3`.
   - **Recommended fix:** Auto-size `B70_HOST_CACHE_MB` from `ctx` and rank count, or log a clear warning whenever a single snapshot exceeds the budget.

---

## Hygiene & Audit

- Zero repo/engine/CLI/server edits; zero C++ compiles; `LOCAL_LAB_DIRTY=0`.
- `0` orphaned engine processes after Attempts 1, 2, and final run.
- `journalctl -k --after-cursor` fault delta: **`0`** (count unchanged at `14` across baseline and post-wave).
- `dmesg_fault_delta`: `null` (`Operation not permitted`).
- Post-wave `MemAvailable`: `7,741 MiB`; `SwapFree`: `21,914 MiB`.
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in `.json` or `.md`.
