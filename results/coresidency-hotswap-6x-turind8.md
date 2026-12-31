# `6× B70` Zero-Downtime Hot-Swap & Unfragmented `>1 MiB` WS Video (`steve-TURIND8-2L2T`)

- **Wave:** `b70-6x-coresidency-hotswap-and-ws-video-turind8`
- **HEAD commit:** `cc5e10f3004dafcc2036e0bc2e1c72d9c5594da1`
- **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (symlink-bundled with HEAD `cli/b70` and `arcane/serve`; zero C++ compiles)
- **Card-4 Binary Disclosure:** Pre-Wave-2/3 pinned `b70_engine` (`19b0c3d90312`); **protocol/correctness only — NO vision speed claims**.
- **Result:** **PASS** — **`24/24` HTTP 200 / WS 101**, **`23/24` strict PASS** (`12/12` Phase 2 PASS, `11/12` Phase 1 PASS), **Card-4 single unfragmented `1,228,968 B` (`1.17 MiB`) WS video (`ARCANE-1080`) + reset PASS**, **Card-5 live hot-swap (`8×8K → 4×16K`) in `0.88 s + 9.00 s` with `dsv41` & `omni` PIDs UNCHANGED, `0` dropped requests, `0` resets, `0` orphans, and `0` kernel faults**.

## Cluster Boot (`fdinfo`: `164.799 GiB` ready / `163.972 GiB` post-swap)

- `dsv41` (`cards 0,1,2,3` EP4, `--slots 1 --ctx 65536 --kv fp4`, DSpark `k=5`): `35.31 s`, `PID 1673905`
- `omni` (`card 4`, `--omni --slots 1 --ctx 8192 --kv f16`, `max_slice_nums=9`): `15.29 s`, `PID 1674077`
- `muse` (`card 5`, `--slots 8 --ctx 8192 --kv f16 --no-vision`): `8.35 s`, `PID 1674169`
- `MemAvailable`: `5163.9` → min `1089.4` → after `7462.3 MiB`; `SwapFree`: `19642.0` → min `19485.5` → after `21469.1 MiB`; `total_process_elapsed_s=126.81 s`.

## Phase 1 — Simultaneous `Barrier(11)` (`wall=27.877 s`)

| Slot (Cards) | Request | Status | Result / Telemetry | Speed | Grade |
|---|---|---|---|---:|---|
| `dsv41` (`0..3`) | `dsv41_dsml_t00` | HTTP 200 | `finish=stop`, `950` tok, `tool_calls_count=0` (emitted text instead of structured tool call) | `48.92 t/s` | FAIL (format) |
| `dsv41` (`0..3`) | `dsv41_codegen` | HTTP 200 | `def is_prime`, `finish=stop`, `129` tok | `46.60 t/s` | **PASS** |
| `omni` (`4`, pre-Wave-2/3) | `omni_sse_vision` | HTTP 200 | `ARCANE-77` + red circle + blue square (`rows=203`, `chunks=63,70,70`) | protocol only | **PASS** |
| `omni` (`4`, pre-Wave-2/3) | `omni_ws_unfrag_video_and_reset` | WS `101` | Single unfragmented **`1,228,968 B` (`1.17 MiB`)** RGB frame → `ARCANE-1080` (`red circle`, `blue square`), `reset` ack → `OK_AFTER_RESET` | protocol only | **PASS** |
| `muse` (`5`, `8×8K`) | `8` simultaneous (`3 math + 3 json + 2 ATEM`) | `8/8` HTTP 200 | `2,944` ct / `10,362` pt in `20.960 s` (`e2e_in=494.37 t/s`) | **`140.46 t/s`** | **`8/8` PASS** |

## Phase 2 — Zero-Downtime Live Hot-Swap on Card 5 UNDER LOAD (`8×8K → 4×16K`)

- **Swap window:** `[1.000 s, 10.887 s]` (`unload muse`: **`0.88 s`**, `hot-load muse 4×16384`: **`9.00 s`**).
- **PID continuity:**
  - `dsv41` (`0..3`): `1673905 → 1673905` (**UNCHANGED = `True`**)
  - `omni` (`4`): `1674077 → 1674077` (**UNCHANGED = `True`**)
  - `muse` (`5`): `1674169 → 1676588` (**REPLACED = `True`**, `slots=4`, `ctx=16384`, `r5=16.037 GiB`)
- **Hot-swapped Card-5 `4×16K` burst:** **`4/4 PASS`**, `1419` ct / `5141` pt in `19.050 s`, **`74.49 t/s`** (`e2e_in=269.87 t/s`).

### Overlapping Live Requests During Hot-Swap (`2/2` `dsv41` + `6/6` `omni` PASS, `0` Dropped)

| Request | Window | Status | Telemetry | Grade |
|---|---|---|---|---|
| `p2_dsv41_1` | `0.000–4.303 s` | HTTP 200 | `43.90 t/s` | PASS |
| `p2_dsv41_2` | `4.303–14.951 s` | HTTP 200 | `46.17 t/s` | PASS |
| `p2_omni_ws_1` | `0.000–0.080 s` | WS `101` | `80.0 ms` (`OMNI_WS_OK`) | PASS |
| `p2_omni_ws_2` | `0.380–0.456 s` | WS `101` | `75.0 ms` (`OMNI_WS_OK`) | PASS |
| `p2_omni_ws_3` | `0.756–0.828 s` | WS `101` | `72.2 ms` (`OMNI_WS_OK`) | PASS |
| `p2_omni_ws_4` | `1.128–1.757 s` | WS `101` | `628.7 ms` (`OMNI_WS_OK`) | PASS |
| `p2_omni_ws_5` | `2.057–2.221 s` | WS `101` | `163.2 ms` (`OMNI_WS_OK`) | PASS |
| `p2_omni_ws_6` | `2.521–10.765 s` | WS `101` | `8244.4 ms` (`OMNI_WS_OK`) | PASS |

Note: `p2_omni_ws_6` (`2.521–10.765 s`) spanned the CPU-heavy Card-5 hot-load and still completed cleanly with `OMNI_WS_OK` (elevated latency `8,244.4 ms` vs `~75 ms` idle, zero drop/error/reset).

## Final Unload & Hygiene

| Slot Alias | Exit Code | Unload Duration (s) |
|---|---:|---:|
| `muse` | `0` | 0.96 |
| `omni` | `0` | 0.66 |
| `dsv41` | `0` | 1.16 |

- Final `/health` `error_counts`: `{'http_400': 0, 'http_500': 0, 'http_502_503': 0, 'context_length_exceeded': 0, 'last_error': None, 'worker_resets': 0}`; `orphans_after_exit`: `0`.
- `zero_repo_edits`: `true`; `zero_compiles`: `true`; local lab dirty files: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`, pre-count `16`, post-count `16`): **`journal_fault_delta=0`**.
- `dmesg_fault_delta`: `null` (`Operation not permitted` for unprivileged user).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
