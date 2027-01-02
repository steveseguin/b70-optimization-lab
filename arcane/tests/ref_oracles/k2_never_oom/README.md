# `k2_never_oom_governor_ref` — K2 `Never-OOM` Split-Axis Pressure Governor & Win11 Commit Oracle

Pure **ISO C99**, **MIT-0**, **zero-heap**, **zero-`libm`** reference oracle implementing backlog item **`K2`** (`BACKLOG_2027.md:91–92`) and calibrated Win11 commit prediction from `research/spec_b70_doctor_and_never_oom.md` (`§2.1–§2.5`).

Uses distinct namespace `k2g_` / `K2G_` and caller-owned structs only (no `malloc`/`calloc`/`realloc`/`free`, no `<math.h>`, no OS/GPU calls).

## Files & Exact Sizes

| File | Bytes | Role |
| :--- | ---: | :--- |
| `k2_never_oom.h` | 15,026 | Public C99 API (`extern "C"` safe), constants, flags, fail-closed status codes |
| `k2_never_oom.c` | 39,160 | Pure C99 implementation, portable 64×64→128-bit multiply, overflow-checked `uint64_t` math |
| `test_k2_never_oom.c` | 38,073 | 9 test functions (653 assertions), optional `--trace` synthetic sim runner |
| `README.md` | (see directory listing) | Verification proofs, `[MODEL_ASSUMPTION]` notes, integration checklist |

## Implemented Semantics

1. **Split-Axis Pressure Governor (`250 ms` default polling cadence):**
   - Three independent axes: **VRAM headroom** (driver free, DXGI `Budget - Usage`, and `compute-runtime#1047` cumulative ledger minimum), **Host RAM headroom**, and **Win11 System Commit headroom** (free MiB *or* exact integer permille ratio via portable 128-bit multiply).
   - **Per-axis asymmetric hysteresis:** instant escalation (`GREEN -> YELLOW/ORANGE/RED`), dwell-guarded single-step recovery (`RED -> ORANGE -> YELLOW -> GREEN`, default `4` clean polls = `1.0 s/step`, `3.0 s` full unwind).
   - **Split-axis action masks:** healthy VRAM prefix cache and idle `mmproj` are never evicted solely for Host RAM `RED`, and healthy Host RAM pools are not dropped solely for VRAM `ORANGE`.
2. **Card-Calibrated Thresholds (configurable & validated fail-closed):**
   - VRAM `<= 16384 MiB` (`B580`, `B50`, `A770`): `640 / 384 / 192 MiB` (`YELLOW / ORANGE / RED`).
   - VRAM `> 16384 MiB` (`B60`, `B70`, `B65`): `1536 / 1024 / 512 MiB`.
   - Host RAM: `4096 / 2560 / 1536 MiB` (`< 64 GiB`), `5120 / 3584 / 2048 MiB` (`>= 64 GiB`).
   - Win11 Commit: free `< 4608 / 3072 / 1536 MiB` OR ratio `>= 820 / 900 / 950‰` (`0.82 / 0.90 / 0.95`).
   - Rejects `NULL`, zero totals/dwell/ctx, `poll_ms` outside `[1, 60000]`, non-monotonic thresholds, thresholds `>=` total, and `vram_free > vram_total` / `ram_avail > ram_total`. Leaves caller outputs untouched on any error.
3. **Telemetry-Absent Abstain Rule:**
   - Missing counters, `is_igpu_or_wsl2 == true`, non-Windows commit axis, or `commit_limit_mib == 0` return `K2G_TELEMETRY_ABSENT` (zero division-by-zero, zero fabricated `RED` eviction).
   - When Win11 PDH GPU process commit is absent but `GetPerformanceInfo()` is present, votes using `GetPerformanceInfo()` with reason `K2G_REASON_PDH_MISSING_PERFINFO_USED`.
   - When `voting_axes == 0`, `telemetry_status = K2G_TELEMETRY_ABSENT`, `actions = K2G_ACT_NONE`, and current state is preserved without false escalation or false recovery (stays `GREEN` indefinitely from initial `GREEN`).
4. **Deadlock-Free `running == 0` Idle-Admission Invariant:**
   - When `running_requests == 0`, sheds **prefix cache FIRST**, then **reclaimable pools SECOND** (overflow-safe subtraction-only planner), and **always admits request `#1`** if `base + req_1 <= ceiling - hard_reserve` (clamping `ctx` to `min_guaranteed_ctx` under `RED` and flagging `unload_idle_mmproj` only if `!request_needs_vision` and VRAM is `RED`).
   - Fails closed by returning **`K2G_ADMIT_REJECT_TOO_LARGE`** (leaving `*out` sentinel untouched and `deadlocks_prevented_total` unchanged) **only** when request `#1` alone exceeds ceiling minus hard reserve.
5. **Calibrated Win11 Commit Formula & `HostPinBudget` Guard:**
   - Exact overflow-safe integer math:
     `predicted_mib = (1011 * (vram_mib + vmm_reserved_va_mib) + 999) / 1000 + hpc_budget_mib + intercept_mib`
     (default `intercept_mib = 1000`; reference legacy v1 constant `K2G_WDDM_LEGACY_V1_INTERCEPT_MIB = 825`).
   - Verified Dell T2 Round-6 point (`spec_b70_doctor_and_never_oom.md:1594`):
     `vram=11736, vmm_va=2048, hpc=0, intercept=1000` → **`14936 MiB`** (`+ 2086 MiB` PF double-step = **`17022 MiB`**).
   - `HostPinReserve_MiB = max(12288, ceil(0.22 * ram_total_mib))`, `HostPinBudget_MiB = floor_gib(ram_total_mib - reserve)`, capped at **`<= 4096 MiB`** (`4 GiB`) on `<= 16384 MiB` RAM (`3072 MiB` on `15.5 GiB` / `15872 MiB`).
   - System-managed Win11 `pagefile.sys` auto-grow (`2060–2086 MiB` double-steps in `51.9%` of Dell T2 Round-6 events; single-step max `1106 MiB`) raises advisory warning `K2G_WARN_PAGEFILE_AUTOGROW` (plus `K2G_WARN_COMMIT_LIMIT_EXCEEDED_WITH_STEP`, `K2G_WARN_HOST_PIN_CAPPED_4G`, `K2G_WARN_HOST_PIN_CLAMPED`, `K2G_WARN_RING0_COMMIT_PENALTY`), rather than conflating auto-grow with `K2G_ADMIT_REJECT_TOO_LARGE`.

## Verification Proof (gcc 13.3.0, Ubuntu 24.04)

Compiled binaries and `.o` files were deleted after verification.

```text
gcc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0

$ gcc -std=c99 -O2 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off -c k2_never_oom.c -o k2_never_oom.o
$ nm -u k2_never_oom.o
                 U __stack_chk_fail

$ gcc -std=c99 -O2 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off -ffreestanding -c k2_never_oom.c -o k2_never_oom_fs.o
$ nm -u k2_never_oom_fs.o
(empty — 0 undefined symbols)

$ size k2_never_oom.o
   text    data     bss     dec     hex filename
   8427       0       0    8427    20eb k2_never_oom.o

$ gcc -std=c99 -O2 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off -fsanitize=address,undefined k2_never_oom.c test_k2_never_oom.c -lm -o test_k2_never_oom
$ ./test_k2_never_oom --trace
K2G tests run: 9, assertions: 653, failures: 0
```

- **Zero heap proof:** `nm -u` contains zero `malloc`/`calloc`/`realloc`/`free` (and zero `libc`/`libm` symbols; only compiler stack-canary `__stack_chk_fail` in hosted mode, empty under `-ffreestanding`).
- **FP64 parity:** `test_k2_never_oom.c` checks `(1011 * sum + 999) / 1000` vs IEEE-754 `ceil(1.011 * (double)sum)` across every integer `sum` in `0..200000` plus high-magnitude edges up to `1048576 MiB` (`1 TiB`) with `0` diffs (`-ffp-contract=off`).
- **Reproduce:**
  ```bash
  gcc -std=c99 -O2 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off -fsanitize=address,undefined \
      k2_never_oom.c test_k2_never_oom.c -lm -o test_k2_never_oom && ./test_k2_never_oom --trace
  rm -f test_k2_never_oom
  ```

## `[MODEL_ASSUMPTION]` Synthetic Simulation Trace

> All test scenarios and the trace below are deterministic oracle simulations (`[MODEL_ASSUMPTION]`), **not** live GPU or Win11 silicon receipts. Native `B580` / `B50` / `B60` / `B65 Super` silicon receipts remain `N/A` until collected on real hardware.

Verbatim output of `./test_k2_never_oom --trace` (`B580 12 GiB + 15.5 GiB Win11`, `250 ms` ticks, `recovery_clean_polls = 4`):

```text
[MODEL_ASSUMPTION] Synthetic B580 12 GiB + 15.5 GiB Win11 250ms tick trace:
tick | t_ms | vram_free | raw    | state  | streak | axes | actions
   0 |    0 |       800 | GREEN  | GREEN  |      0 | 0x00 | 0x0000
   1 |  250 |       639 | YELLOW | YELLOW |      0 | 0x01 | 0x0003
   2 |  500 |       642 | GREEN  | YELLOW |      1 | 0x01 | 0x0003
   3 |  750 |       641 | GREEN  | YELLOW |      2 | 0x01 | 0x0003
   4 | 1000 |       638 | YELLOW | YELLOW |      0 | 0x01 | 0x0003
   5 | 1250 |       383 | ORANGE | ORANGE |      0 | 0x01 | 0x200f
   6 | 1500 |       190 | RED    | RED    |      0 | 0x01 | 0x207f
   7 | 1750 |      1200 | GREEN  | RED    |      1 | 0x01 | 0x207f
   8 | 2000 |      1200 | GREEN  | RED    |      2 | 0x01 | 0x207f
   9 | 2250 |      1200 | GREEN  | RED    |      3 | 0x01 | 0x207f
  10 | 2500 |      1200 | GREEN  | ORANGE |      0 | 0x01 | 0x200f
  11 | 2750 |      1200 | GREEN  | ORANGE |      1 | 0x01 | 0x200f
  12 | 3000 |      1200 | GREEN  | ORANGE |      2 | 0x01 | 0x200f
  13 | 3250 |      1200 | GREEN  | ORANGE |      3 | 0x01 | 0x200f
  14 | 3500 |      1200 | GREEN  | YELLOW |      0 | 0x01 | 0x0003
  15 | 3750 |      1200 | GREEN  | YELLOW |      1 | 0x01 | 0x0003
  16 | 4000 |      1200 | GREEN  | YELLOW |      2 | 0x01 | 0x0003
  17 | 4250 |      1200 | GREEN  | YELLOW |      3 | 0x01 | 0x0003
  18 | 4500 |      1200 | GREEN  | GREEN  |      0 | 0x00 | 0x0000
```

Action bit key: `0x0003 = PAUSE_PLE_WARM | STOP_PREFIX_PREFETCH`; `0x200f` adds `VRAM_EVICT_COLD_PREFIX_L1 | VRAM_SHRINK_MOE_LRU_25 | THROTTLE_NEW_CONCURRENCY`; `0x207f` adds `VRAM_SHED_ALL_PREFIX | VRAM_UNLOAD_IDLE_MMPROJ | VRAM_CAP_BATCH`.

### Key `[MODEL_ASSUMPTION]` Design Notes

- **Per-axis vs global hysteresis:** `spec_b70_doctor_and_never_oom.md §2.3` sketches one shared `clean_streak_`. This oracle tracks hysteresis per axis (`axes[3]`) so an overloaded axis can never be prematurely cleared by a different axis turning healthy, while preserving identical `4`-tick (`1.0 s/step`, `3.0 s` full unwind) behavior on single-axis traces.
- **Mid-`RED` telemetry dropout:** If all axes vanish after escalating to `RED`, abstaining holds `current_state = RED` and emits `K2G_ACT_NONE` rather than escalating or fabricating `GREEN` recovery.
- **Empirical constants:** Win11 commit scale (`1011/1000`), intercept (`1000 MiB`), and PF step sizes (`1106 / 2060–2086 MiB`) come from Dell T2 Round-6 measurements (`Win11 Home 26300`). Thresholds and `4`-poll dwell remain `[MODEL_ASSUMPTION]` tuning defaults until validated on real `B580`/`B50`/`B60`/`B70` bursts.
- **`HostPinBudget` rounding:** `ceil(0.22 * ram_total_mib)` is slightly more conservative than unrounded float multiplication; whole-GiB `floor` matches `spec_b70_doctor_and_never_oom.md §2.2`.
- **Single-threaded oracle:** Engine integration owns synchronization around `k2g_governor_step()` and `k2g_governor_plan_admission()`.

## Integration Checklist

### `steve-b70s` (Linux Engine Core & Admission Scheduler)
- [ ] Vendor `k2_never_oom.{h,c}` (MIT-0) or mirror exact semantics inside `include/arcane/never_oom_governor.hpp` with mutex/atomic snapshot export.
- [ ] Wire Linux collectors on a dedicated `250 ms` host thread (zero GPU launches): `/proc/meminfo` (`MemAvailable`, never `MemFree`), `zesMemoryGetState()` / DRM `fdinfo`, plus WSL2 (`/proc/version` `"Microsoft"` / `/dev/dxg`) and iGPU detection setting `is_igpu_or_wsl2 = true`.
- [ ] Keep `ARC_ZE_DEFER_BACKING=0` and feed the atomic cumulative VRAM allocation ledger (`has_ledger_budget`, `has_ledger_committed`) to guard against `compute-runtime#1047`.
- [ ] Connect `k2g_governor_plan_admission()` to scheduler admission: execute `shed_prefix_*_mib` **before** `shed_pools_*_mib`, enforce `min_guaranteed_ctx` clamp under `RED`, and return startup exit code `2` (`EXIT_VRAM_CAP_EXCEEDED`, never `0`) if `B70_VRAM_CAP_MIB` cannot fit `min_guaranteed_ctx`.
- [ ] Export `{state, voting_axes, active_axes, clean_streak, vram_vote, ram_vote, commit_vote, deadlocks_prevented_total}` on `GET /health` and `/ui` telemetry strip.
- [ ] Run real-hardware `12/16 GiB` cap stress (`F15`/`F16`-equivalent) and confirm `0` OOMs, `0` idle deadlocks, and clean recovery.

### `AI-5090` (Win11 WDDM Telemetry, Commit Guard & CI)
- [ ] Hook Win11 collectors: `IDXGIAdapter3::QueryVideoMemoryInfo` (`Budget - CurrentUsage`), `GlobalMemoryStatusEx` (`ullAvailPhys`), `GetPerformanceInfo` (`CommitTotal`, `CommitLimit`), and English-locale-independent `PdhAddEnglishCounterW` (`L"\\GPU Process Memory(pid_<PID>_*)\\Total Committed"`, sum wildcard array, fallback to `GetPerformanceInfo` only on failure).
- [ ] Wire `k2g_evaluate_win11_commit()` into `b70 fit --json` / `GET /v1/fit` and pre-flight admission: size `zeVirtualMemReserve` strictly to effective max KV capacity, enforce `HostPinBudget <= 4096 MiB` (`<= 3072 MiB` on `15.5 GiB` Win11 Home), prefer `2 × moe_wave` bounce ring + `FILE_FLAG_NO_BUFFERING` NVMe MoE tier, and emit `WIN11_PAGEFILE_WARNING` / `RING0_COMMIT_PENALTY` badges.
- [ ] Keep Win11 `pagefile.sys` auto-grow as an advisory `warn` (distinct from hard `K2G_ADMIT_REJECT_TOO_LARGE` / exit code `2` on oversized req `#1` or load-time cap failure).
- [ ] Add CI job compiling `k2_never_oom.c` + `test_k2_never_oom.c` with `-std=c99 -O2 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off -fsanitize=address,undefined` and checking `nm -u` for zero heap/`libm`.
- [ ] Replay Dell T2 Round-6 `e4b-long32k-ring0` (`vmm_va=2048, hpc=1024`) on real Win11 `15.5–16 GiB` hardware (`F15`: `0` commit undercounts; `F16`: exit code `2`, zero `3,982–8,134 MiB` `pagefile.sys` bloat).
