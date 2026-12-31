# `6× B70` Multi-Model Co-Residency: `DeepSeek-V4.1` + `MiniCPM-o-5.5 --omni` + `Muse-Glimmer-1.5` (`steve-TURIND8-2L2T`)

- **Wave:** `b70-6x-multimodel-coresidency-dsv41-omni-muse-turind8`
- **HEAD commit:** `6eacd73122eb6ec43669b604ed9b1e5cf18300d8`
- **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (symlink-bundled with HEAD `cli/b70` and `arcane/serve`; zero C++ compiles)
- **Card-4 Binary Disclosure:** Pre-Wave-2/3 pinned `b70_engine` (`19b0c3d90312`); **protocol/correctness only — NO vision speed claims**.
- **Result:** **PASS** — **All 3 flagship models co-resident on ONE `b70d` daemon** (`164.799 → 165.297 GiB / 192 GiB`, **`86.09%` VRAM active**), **`12/12` HTTP 200 / WS 101**, **`11/12` strict grade PASS** (`dsv41_dsml_t00` hit `max_tokens=512`), **Card-5 Muse `8/8 PASS` at `139.94 tok/s` while cards `0..4` were actively firing**, **`0` routing errors, `0` worker resets, `0` slot leaks, `0` orphans, and `0` kernel faults**.

## Sequential Slot Load (Single `b70d`, `B70_HOST_CACHE_MB=256`, `B70_PROF=0`, `>=2048 MiB` RAM Guardrail)

| Slot Alias | Cards | Loaded | Load (s) | MemAvail Before → After (MiB) | Cumulative VRAM (GiB) |
|---|---|---|---:|---:|---:|
| `dsv41` | `0,1,2,3` | YES | 35.81 | 4312.0 → 2674.7 | 123.565 |
| `omni` | `4` | YES | 15.29 | 2675.0 → 2449.2 | 147.537 |
| `muse` | `5` | YES | 8.33 | 2448.5 → 1952.2 | 164.799 |

- **`/v1/models` IDs:** `['dsv41', 'deepseek-v4.1-flash-1214-ud-iq2-xxs-00001-of-00006', 'omni', 'minicpm-o-5-5-q4-k-m', 'muse', 'muse-glimmer-1.5-30b-int4-q4-k']`
- **Engine PIDs (unchanged pre/post traffic):** `[1670295, 1670469, 1670565]` (`same_engine_pids=True`, ready RSS total `758.0 MiB`).
- **Per-card `fdinfo` VRAM (`r0..r5`, GiB):**
  - Ready: `r0=30.854`, `r1=30.895`, `r2=30.889`, `r3=30.939`, `r4=23.966`, `r5=17.256` (**`164.799 / 192 GiB` = `85.83%`**)
  - Post-traffic: `r0=30.920`, `r1=30.966`, `r2=30.956`, `r3=31.007`, `r4=24.085`, `r5=17.363` (**`165.297 / 192 GiB` = `86.09%`**)
- **Host RAM/Swap:** `MemAvailable` before `4352.1` → min `1146.0` → after `6125.4 MiB`; `SwapFree` before `20826.9` → min `19550.0` → after `19550.0 MiB`; `total_process_elapsed_s=95.62 s`.

## Simultaneous Cross-Model Traffic (`threading.Barrier(11)`, Single `b70d` Endpoint)

Total burst window: `31.288 s`. All 3 model slots started within `0.1–1.2 ms` of barrier release.

| Slot (Cards) | Request | Start (ms) | Status | Key Output / Telemetry | Decode / Goodput | Grade |
|---|---|---:|---|---|---:|---|
| `dsv41` (`0,1,2,3` EP4) | `dsv41_dsml_t00` | 0.1 | HTTP 200 | `finish=length` (`512` tok cap hit before closing tool call), TTFT `5813.4 ms` | `24.01 t/s` | FAIL (cap) |
| `dsv41` (`0,1,2,3` EP4) | `dsv41_codegen` | 27094.3 | HTTP 200 | `def is_prime`, `finish=stop` (`129` tok), TTFT `890.7 ms` | `38.76 t/s` | **PASS** |
| `omni` (`4`, pre-Wave-2/3) | `omni_sse_vision` | 0.2 | HTTP 200 | `ARCANE-77` + red circle + blue square; Wave DM headers (`rows=203`, `chunks=63,70,70`, `cached=0`) | protocol/correctness only | **PASS** |
| `omni` (`4`, pre-Wave-2/3) | `omni_realtime_ws` | 863.6 | WS `101` | `session.created` → `response.done`, text=`"OMNI_WS_OK"` (`100.66 ms`) | protocol/correctness only | **PASS** |
| `muse` (`5`, `--slots 8`) | `8` simultaneous (`3 math + 3 json + 2 ATEM tool`) | `0.3–1.2` | `8/8` HTTP 200 | `2,920` ct / `10,362` pt in `20.866 s` (`e2e_in=496.60 t/s`) | **`139.94 t/s`** | **`8/8` PASS** |

- **Disclosure on `dsv41_dsml_t00`:** Returned HTTP 200 with zero server errors, `prompt_tokens=1441`, `completion_tokens=512`, `finish_reason=length` (hit the harness `max_tokens=512` cap before closing its DSML tool call; `24.01 t/s`). `dsv41_codegen` (`38.76 t/s`, DSpark `k=5`) passed cleanly right after.

## Graceful Unload & Error Counters

| Slot Alias | Exit Code | Unload Duration (s) |
|---|---:|---:|
| `muse` | `0` | 0.76 |
| `omni` | `0` | 0.86 |
| `dsv41` | `0` | 0.86 |

- Post-traffic `b70 ps --json` confirmed `in_flight=0` on all 3 slots (`dsv41`, `omni`, `muse`).
- Post-traffic `/health` `error_counts`: `{'http_400': 0, 'http_500': 0, 'http_502_503': 0, 'context_length_exceeded': 0, 'last_error': None, 'worker_resets': 0}`.
- `orphans_after_exit`: `0`.

## Hygiene

- `zero_repo_edits`: `true`; `zero_compiles`: `true`; local lab dirty files: `0`; `orphans_after_exit`: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`, pre-count `16`, post-count `16`): **`journal_fault_delta=0`**.
- `dmesg_fault_delta`: `null` (`Operation not permitted` for unprivileged user).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
