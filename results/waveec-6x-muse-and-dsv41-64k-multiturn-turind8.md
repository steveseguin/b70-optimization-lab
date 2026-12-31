# Wave EC Flagship Proof: `6× B70` `Muse 6×1` (`2.55×`) & `DeepSeek-V4.1 EP6 64K` (`117.88×` TTFT + `124.7 t/s` DSpark) (`TurinD8`)

- **Wave:** `b70-waveec-6x-muse-and-dsv41-64k-multiturn-turind8`
- **Host:** `steve-TURIND8-2L2T` (`6× Intel Arc Pro B70 32 GiB`, `15 GiB` RAM, zero-compile track)
- **HEAD commit:** `a89b82c9` (includes Wave EC `eb979fb9` unified 4-header `--slots 1` session cache)
- **Pinned engine binary:** `b70_engine` SHA-256 prefix `19b0c3d90312`

---

## Executive Summary

1. **Part 1 — `6× B70` `Muse-Glimmer-1.5` `6×3` (`--slots 1, ctx=32768`, `~8K → ~16K → ~24K`, `X-Arcane-Session-Id` + `B70_HOST_CACHE_MB=960`):**
   - **`18/18 HTTP 200`, `18/18 PASS`, `0/18` bleed**, **`sticky_hits=12/12 (100%)`**, `sticky_fallbacks=0`, `6/6` pinned (`reps=[1..1] → [2..2] → [3..3]`), `0` resets, `0` orphans.
   - **Turn 2:** **`48,937/95,784 (51.09% = 100.0% of T1)`** restored — wall **`10.97 → 7.27 s` (`-33.69%`)**, mean TTFT **`9,055.20 → 5,252.51 ms` (`1.724×`)**.
   - **Turn 3:** **`95,784/142,448 (67.24% = 100.0% of T1+T2)`** restored — wall **`17.26 → 8.54 s` (`-50.54%`)**, mean TTFT **`13,861.69 → 5,445.06 ms` (`2.546×`)**.
2. **Part 2 — `6× B70 EP6` `DeepSeek-V4.1` Flagship 3-Turn `~64K` Coding-Agent Session (`--slots 1 --ctx 131072 --kv fp4 --tool-dialect deepseek_dsml`, auto-DSpark `spec=dspark`):**
   - **`3/3 PASS`**, `0` resets, `0` orphans, `0` kernel faults!
   - **Turn 1 (`64,730t` cold):** `ttft=18,524.45 ms`, **`107.20 tok/s`** DSpark (`302t`, `ExponentialBackoff`, `PASS`).
   - **Turn 2 (`65,220t` warm edit):** **`65,032/65,220 (99.71%)` restored** — **`ttft=228.87 ms` (`80.939×` FASTER!!)**, **`110.87 tok/s`** DSpark (`450t`, `RetryBudget`, `PASS`).
   - **Turn 3 (`65,763t` warm DSML tool call):** **`65,670/65,763 (99.86%)` restored** — **`ttft=157.15 ms` (`117.878×` FASTER!!)**, **`124.70 tok/s`** DSpark (`91t`, `create_ticket(service="arc-kv-router-06", priority="P1", summary="fp4 kv cache stall on shard r3 [RB-4005]")`, `PASS`).

---

## Part 1 — `6× B70` `Muse 6×3` (`--slots 1`) Before vs After (`976f55660e` Part 1a vs Wave EC)

> **Config delta disclosure:** Relative to `976f55660e` Part 1a, **both** Wave EC `X-Arcane-Session-Id` header unification **and** `B70_HOST_CACHE_MB` sizing (`256 → 960 MiB`) changed. `Muse-Glimmer-1.5` `f16` KV is `~55 KiB/tok` (`~8.2K ≈ 440 MiB`, `~16.0K ≈ 880 MiB`), so `256 MiB` caused oversize-skip. An initial `1024 MiB` run starting at `MemAvailable=4,282 MiB` restored `100.0%` of T1 on T2 (`7.06 s` / `5,089.14 ms`) before `earlyoom` fired (`mem avail 693 MiB`, `swap free 49.84%` vs `50.00%` threshold); re-running at `960 MiB` with `MemAvailable=6,901 MiB` completed all 3 turns cleanly (`mem_min=587.7 MiB`, `0` resets, `0` orphans).

| Turn | Metric | Pre-EC (`976f55660e`, `256 MiB`) | Wave EC (`960 MiB`) | Delta / Speedup |
|---:|---|---:|---:|---:|
| 1 (`~8.2K`) | Cached / Prompt (%) | 0 / 48,937 (0.00%) | 0 / 48,937 (0.00%) | cold baseline |
| 1 (`~8.2K`) | Wall (s) / Mean TTFT (ms) | 6.54 / 4,738.00 | 6.38 / 4662.38 | ~parity |
| 2 (`~16.0K`) | Cached / Prompt (%) | 0 / 95,784 (0.00%) | **48,937 / 95,784 (51.09%)** | **`100.0%` of T1** |
| 2 (`~16.0K`) | Wall (s) / Mean TTFT (ms) | 10.97 / 9,055.20 | **7.27 / 5252.51** | **`-33.69%` / `1.724×`** |
| 3 (`~23.7K`) | Cached / Prompt (%) | 0 / 142,448 (0.00%) | **95,784 / 142,448 (67.24%)** | **`100.0%` of T1+T2** |
| 3 (`~23.7K`) | Wall (s) / Mean TTFT (ms) | 17.26 / 13,861.69 | **8.54 / 5445.06** | **`-50.54%` / `2.546×`** |

- `fd_ready`: `14.723 GiB × 6`; `mem_before=6160.9 MiB`, `mem_ready=4319.5 MiB`, `mem_min=587.7 MiB`, `mem_after=6666.3 MiB`.

---

## Part 2 — `6× B70 EP6` `DeepSeek-V4.1` Flagship 3-Turn `~64K` Coding-Agent Session

Config: managed `cli/b70 serve --cards 0,1,2,3,4,5 --slots 1 --ctx 131072 --quality balanced --kv fp4 --tool-dialect deepseek_dsml` (`spec=dspark`, `X-Arcane-Session-Id: dsv41-agent-01`).

| Turn | Role | Prompt | Cached (%) | `X-Arcane-Prefix-Restored` | Out Tok | TTFT (ms) | vs T1 Cold | DSpark Decode (t/s) | Finish | Pass |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| 1 | `~64K` cold code (`ExponentialBackoff`) | 64,730 | 0 (0.00%) | 0 | 302 | 18524.45 | 1.000× | **107.20** | `stop` | `True` |
| 2 | Warm follow-up edit (`RetryBudget`) | 65,220 | **65,032 (99.71%)** | 65032 | 450 | **228.87** | **`80.939×`** | **110.87** | `stop` | `True` |
| 3 | Warm DSML `create_ticket` (`T1+T2`) | 65,763 | **65,670 (99.86%)** | 65670 | 91 | **157.15** | **`117.878×`** | **124.70** | `tool_calls` | `True` |

- **T3 DSML tool call:** `create_ticket(service="arc-kv-router-06", priority="P1", summary="fp4 kv cache stall on shard r3 [RB-4005]")`
- **VRAM & RAM:** `fd_ready={'r0': 28.058, 'r1': 27.516, 'r2': 27.645, 'r3': 27.822, 'r4': 27.621, 'r5': 29.748}`, `fd_post={'r0': 28.108, 'r1': 27.565, 'r2': 27.694, 'r3': 27.872, 'r4': 27.662, 'r5': 29.773}`, `mem_before=6959.7 MiB`, `mem_ready=3541.4 MiB`, `mem_min=1304.1 MiB`, `mem_after=6887.9 MiB`, `same_engine_pids=True`, `resets=0/0`, `orphans=0`.

---

## Hygiene & Audit

- Zero repo/engine/CLI/server edits; zero C++ compiles; `LOCAL_LAB_DIRTY=0`.
- `0` orphaned engine processes across both runs.
- `journalctl -k --after-cursor` fault delta: **`0`** (count unchanged at `14` across baseline and post-wave).
- `dmesg_fault_delta`: `null` (`Operation not permitted`).
- Post-wave `MemAvailable`: `6,761 MiB`.
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in `.json` or `.md`.
