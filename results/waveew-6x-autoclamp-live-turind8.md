# Wave EW (`eeb948478b` / `#804` Comment #7) Live `6× B70` Auto-Clamp & Explicit Invariance (`steve-TURIND8-2L2T`)

- **Wave:** `b70-waveew-6x-autoclamp-live-turind8`
- **HEAD commit:** `1abdc48573117b68f448d1b38510131fe871929b` (includes Wave EW `eeb948478b`)
- **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (zero C++ compiles)
- **Result:** **PASS** — **`18/18` live 6-card smoke PASS (`315.07 t/s`), `6/6` worker env lockstep, explicit `2048 MiB` invariance PASS, `18/18` CPU `#804` tests PASS, graceful `SIGTERM` across ALL 6 active cards in `1.766 s` (`rc=0`, `orphans=0`, `journal_fault_delta=0`)**.

## Test 1 — `6× TP1` Muse (`B70_HOST_CACHE_MB` UNSET, All 6 Cards `0..5`)

- **`/health` `host_cache_budget`:** `status="ok"`, `unsafe=False`, `fits=True`, `cap_source="planner_auto"`, `explicit_override=False`, `per_replica_cap_mib=448`, `aggregate_cap_mib=2688`, `mem_available_mib=4372`, `live_mem_available_mib=3041`, `usable_mib=3348`, **`headroom_after_cap_mib=+660 MiB`**, `warning=null`.
- **Spawned worker `/proc/<pid>/environ` lockstep (`6/6` match):** `{'1691555': '448', '1693830': '448', '1696105': '448', '1698377': '448', '1700659': '448', '1702935': '448'}`.
- **Live 18-request smoke (`Barrier(19)`, `3` per replica):** **`18/18 PASS`**, `wall=20.199 s`, **`315.07 t/s`** (`e2e_in=1196.99 t/s`), distribution `{'0': 3, '1': 3, '2': 3, '3': 3, '4': 3, '5': 3}`.
- **Wave EV graceful `SIGTERM` across all 6 active cards:** `sigterm_to_exit_s=1.766 s`, `rc=0`, `forced_sigkill=False`, `orphans=0`, **`journal_fault_delta=0`**.
- **Natural RAM note:** At natural pre-launch `MemAvailable=4372 MiB` (`usable=3348 >= 2688`), `planner_auto` did not need to clamp below `448 MiB/rep` (`headroom=+660 MiB`). The downward clamp branch (`MemAvailable=3543 MiB → 419 MiB/rep`, aggregate `2514 MiB`, `headroom=+5 MiB`, `status="ok"`) was verified directly by the Wave EW CPU unit test suite below (`18/18 OK`).

## Test 2 — `2× TP1` Muse Explicit Override Invariance (`B70_HOST_CACHE_MB=2048`, Cards `4,5`)

- **`/health` `host_cache_budget`:** `status="unsafe"`, `unsafe=True`, `fits=False`, `cap_source="user_explicit"`, `explicit_override=True`, **`per_replica_cap_mib=2048`**, **`aggregate_cap_mib=4096`** (NOT silently clamped), `mem_available_mib=4597`, `usable_mib=3573`, **`headroom_after_cap_mib=-523 MiB`**, **`recommended_per_replica_cap_mib=1786`** (`aggregate<=3573 MiB`).
- **Spawned worker `/proc/<pid>/environ` lockstep (`2/2` match):** `{'1705381': '2048', '1705382': '2048'}`.
- **Graceful `SIGTERM`:** `sigterm_to_exit_s=0.864 s`, `rc=0`, `forced_sigkill=False`, `orphans=0`, **`journal_fault_delta=0`**.

## CPU Unit Test Confirmation (`#804` + Wave EW Clamp)

- `python3 arcane/serve/test_host_cache_ram_budget_804_cpu.py -v`: **`18/18 OK` (`rc=0`)**, including `test_wave_ew_auto_cap_clamps_to_prelaunch_headroom_while_preserving_explicit_overrides` (`3543 MiB → 419 MiB/rep`, `2514 MiB` aggregate, `headroom=+5 MiB`, `status="ok"`, `cap_source="planner_auto"`).

## Hygiene

- `zero_repo_edits`: `true`; `zero_compiles`: `true`; local lab dirty files: `0`; `orphans_after_exit`: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`, pre-count `16`, post-T1 `16`, post-T2 `16`): **`journal_fault_delta=0`**.
- `dmesg_fault_delta`: `null` (`Operation not permitted` for unprivileged user).
- `MemAvailable post=4564.7 MiB`, `SwapFree post=21792.1 MiB`.
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
