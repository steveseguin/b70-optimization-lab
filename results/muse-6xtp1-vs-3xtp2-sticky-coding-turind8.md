# Muse-Glimmer-1.5 `6x TP1` vs `3x TP2` Sticky Coding-Agent Head-to-Head (`steve-TURIND8-2L2T`)

- **Wave:** `b70-muse-6xtp1-vs-3xtp2-sticky-coding-turind8`
- **HEAD commit:** `22f7547d6ae59be39ac89e7a802e9a24a9ddc440` | **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b`
- **Config:** `6x Arc Pro B70` (`cards 0..5`), `--ctx 32768 --kv f16 --quality balanced --no-vision --tool-dialect muse_atem`, `B70_HOST_CACHE_MB=256` (`1,536 MiB` max on `6x TP1`, `768 MiB` max on `3x TP2`), `X-Arcane-Session-Id` sticky routing, byte-identical `report_defect` tool schema.
- **Prompt Bank:** 18 disjoint `~8K` coding-audit sessions (`7,842–7,938` user tokens, mean `7,892.7`; `~8,716` total prompt tokens on `T1`), so `u12/T1` is strictly cold with zero carryover from `u6`.
- **Plan Constraint:** `b70 plan` rejects `--slots > 1` on Muse TP2 (`rc=1`, `b70 error: Muse Glimmer --slots > 1 requires 1 card per replica`).
- **Totals:** **`126/126` PASS** (`42/42` per arm), **`0`** cross-session bleed, **`0`** decoys, **`0`** errors, **`0`** worker resets, **`journal_fault_delta=0`**.

## Arm Summary

| Arm | Topology | Slots | Load | VRAM Ready → Post | Sticky Hits / Fallbacks | `wide_cache` Restored (`u6` / `u12`) | `SIGTERM` |
|---|---|---:|---:|---:|---:|---:|---:|
| `6x_tp1_s1` | `0;1;2;3;4;5` | `6` | `39.47 s` | `88.338` → `88.992` GiB | **`16` / `8`** | `0` / `0` | `1.766 s` (`rc=0`) |
| `3x_tp2_s1` | `0,1;2,3;4,5` | `3` | `26.46 s` | `60.855` → `61.137` GiB | **`12` / `12`** | `0` / `0` | `1.515 s` (`rc=0`) |
| `6x_tp1_s4` | `0;1;2;3;4;5` | `24` | `33.94 s` | `101.130` → `101.778` GiB | **`24` / `0`** | `104,592` / `52,752` | `1.816 s` (`rc=0`) |

## Per-Turn Head-to-Head (`6-user T1→T2→T3` & `12-user T1→T2`)

| Arm | Phase/Turn | PASS | Wall | Cached % (toks) | TTFT `p50` / `p95` | User Decode `p50` | Agg Decode | Sticky `hit/fb` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `6x_tp1_s1` | `u6/T1` | **6/6** | `7.54 s` | `0.0%` (`0`) | `5062.7` / `5149.3` ms | `37.01` t/s | **`67.25`** t/s | `+0` / `+0` |
| `3x_tp2_s1` | `u6/T1` | **6/6** | `17.05 s` | `0.0%` (`0`) | `8477.6` / `13056.8` ms | `18.89` t/s | **`29.74`** t/s | `+0` / `+0` |
| `6x_tp1_s4` | `u6/T1` | **6/6** | `8.03 s` | `0.0%` (`0`) | `5429.0` / `5510.1` ms | `34.59` t/s | **`63.16`** t/s | `+0` / `+0` |
| `6x_tp1_s1` | `u6/T2` | **6/6** | `6.50 s` | `0.0%` (`0`) | `5089.6` / `5137.4` ms | `37.56` t/s | **`47.96`** t/s | `+6` / `+0` |
| `3x_tp2_s1` | `u6/T2` | **6/6** | `9.32 s` | `0.0%` (`0`) | `5863.2` / `8337.7` ms | `57.50` t/s | **`33.49`** t/s | `+3` / `+3` |
| `6x_tp1_s4` | `u6/T2` | **6/6** | `1.75 s` | `98.7%` (`52,296`) | `292.0` / `300.0` ms | `35.14` t/s | **`177.90`** t/s | `+6` / `+0` |
| `6x_tp1_s1` | `u6/T3` | **6/6** | `9.97 s` | `0.0%` (`0`) | `5143.9` / `5184.2` ms | `36.49` t/s | **`104.80`** t/s | `+6` / `+0` |
| `3x_tp2_s1` | `u6/T3` | **6/6** | `21.75 s` | `0.0%` (`0`) | `7013.4` / `10788.2` ms | `35.98` t/s | **`48.01`** t/s | `+1` / `+5` |
| `6x_tp1_s4` | `u6/T3` | **6/6** | `5.66 s` | `97.5%` (`52,296`) | `520.2` / `534.0` ms | `34.05` t/s | **`184.67`** t/s | `+6` / `+0` |
| `6x_tp1_s1` | `u12/T1` | **12/12** | `14.74 s` | `0.0%` (`0`) | `8226.7` / `12429.2` ms | `36.92` t/s | **`70.16`** t/s | `+0` / `+0` |
| `3x_tp2_s1` | `u12/T1` | **12/12** | `27.58 s` | `0.0%` (`0`) | `13468.9` / `25799.5` ms | `33.48` t/s | **`37.17`** t/s | `+0` / `+0` |
| `6x_tp1_s4` | `u12/T1` | **12/12** | `13.24 s` | `4.7%` (`4,956`) | `10245.0` / `10415.9` ms | `33.08` t/s | **`80.42`** t/s | `+0` / `+0` |
| `6x_tp1_s1` | `u12/T2` | **12/12** | `13.31 s` | `0.0%` (`0`) | `7960.8` / `11817.3` ms | `37.38` t/s | **`50.47`** t/s | `+4` / `+8` |
| `3x_tp2_s1` | `u12/T2` | **12/12** | `24.84 s` | `0.0%` (`0`) | `13268.8` / `22370.7` ms | `21.43` t/s | **`27.06`** t/s | `+8` / `+4` |
| `6x_tp1_s4` | `u12/T2` | **12/12** | `11.68 s` | `45.1%` (`47,796`) | `5702.6` / `10023.2` ms | `33.48` t/s | **`57.52`** t/s | `+12` / `+0` |

## Key Takeaways

1. **`6x TP1 (--slots 4)` dominates multi-turn coding agents at RAM-safe `B70_HOST_CACHE_MB=256`:**
   - **Sticky routing:** **`24/0` (`100%`)** hits vs `16/8` (`6x_tp1_s1`) and `12/12` (`3x_tp2_s1`, saturation fallbacks whenever `users > total_engine_slots`).
   - **`u6/T2` warm follow-up:** **`98.7%` cached (`52,296/52,992`)**, `TTFT p50` **`292.0 ms`** (**`18.6×`** faster than cold `5,429 ms`, **`17.4×`** faster than `6x_tp1_s1`, **`20.1×`** faster than `3x_tp2_s1`), `wall` **`1.75 s`**, `agg_decode` **`177.90 t/s`**.
   - **`u6/T3` warm `tool_calls`:** **`97.5%` cached (`52,296/53,622`)**, `TTFT p50` **`520.2 ms`**, `wall` **`5.66 s`**, `agg_decode` **`184.67 t/s`** (**`3.85×`** `3x_tp2_s1`).
   - **`u12/T2` capacity knee:** **`100%` sticky (`+12/+0`)**, **`45.1%` cached (`47,796/106,020`)** — with 2 concurrent `~189 MiB` sessions per replica under a `256 MiB` per-replica cap, ~1 stays warm (`min TTFT 652.5 ms`) and ~1 evicts (`max TTFT 10,040.0 ms`).
2. **`6x TP1 (--slots 1)` vs `3x TP2 (--slots 1)` apples-to-apples:**
   - **`3x TP2`** wins **uncontended single-stream decode** (`u6/T2` `p50=57.50 t/s` vs `37.56 t/s`, **`1.53×`**; range `55.97–58.75 t/s` when all 3 pairs decode cleanly). Under overlapped `T1`/`T3`/`u12` waves, `3x TP2` per-user decode spans `15.66–57.95 t/s` (`u6/T1` `16.16–21.06 t/s`, `u6/T3` `15.68–57.36 t/s`).
   - **`6x TP1 (--slots 1)`** delivers **`1.87×–2.26×`** faster wall completion and aggregate decode across `u6/T1`, `u6/T3`, `u12/T1`, and `u12/T2` (`u6/T1` `7.54` vs `17.05 s`, `67.25` vs `29.74 t/s`; `u12/T1` `14.74` vs `27.58 s`, `70.16` vs `37.17 t/s`).
3. **Why both `--slots 1` arms showed `0.0%` cached at `B70_HOST_CACHE_MB=256`:**
   - At `~8,716` prompt tokens (`~189 MiB`/snapshot for `78 MiB` SWA + `~111 MiB` global `f16` KV), `--slots 1` saves both prompt-end and decode-end (`~378 MiB > 256 MiB` cap), self-evicting prompt-end. `--slots 4` uses its shared wide-batch cache (`101.130 GiB` vs `88.338 GiB` VRAM) and retains `98.7%/97.5%` hits at 6 users and `45.1%` at 12 users.

## Hygiene

- `zero_repo_edits=true`, `zero_compiles=true`, `orphans_after_exit=0` on all 3 arms, `same_engine_pids=true` on all 3 arms.
- Wave EV parent-to-child graceful `SIGTERM`: `6x_tp1_s1` **`1.766 s`**, `3x_tp2_s1` **`1.515 s`**, `6x_tp1_s4` **`1.816 s`** (all `rc=0`, `forced_sigkill=false`).
- `journalctl -k --after-cursor` (`i=7be3d1`): 2 non-fault lines only (1 apparmor audit, 1 UFW multicast block); **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted` for unprivileged user).
- Post-wave host memory: **`MemAvailable=7,685.3 MiB` (`7.51 GiB`)**, **`SwapFree=21,900.4 MiB` (`21.39 GiB`)**.
