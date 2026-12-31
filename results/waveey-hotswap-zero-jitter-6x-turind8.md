# Wave EY (`4966aa0d4e` / `#810` + `#807`) Zero-Jitter `6× B70` Live Hot-Swap (`steve-TURIND8-2L2T`)

- **Wave:** `b70-waveey-hotswap-zero-jitter-6x-turind8`
- **HEAD commit:** `a07a9e48c3257a8f03d841a97e4648ee77b2b7f7` (includes Wave EY `4966aa0d4e`)
- **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (**pre-Wave-2/3 binary on Card 4 — protocol/correctness only, NO vision speed claims**)
- **Result:** **PASS** — **`#810` eliminated the `8,244.43 ms` hot-swap `RLock` stall (`38.59×` lower max, `-97.41%`)**, **`358/358` (`100.00%`) PASS across ALL routes + post-swap Muse burst**, **`dsv41` & `omni` PIDs UNCHANGED**, **`muse` hot-swapped `8×8K → 4×16K` (`74.53 tok/s`)**, and **full `b70d` `SIGTERM` across all 3 models / 6 cards exited in `2.366 s` (`rc=0`, `orphans=0`, `journal_fault_delta=0`)**.

## Before vs After (`f065fc46d2` vs Wave EY `4966aa0d4e`)

| Metric | Pre-Fix (`f065fc46d2`) | Wave EY (`4966aa0d4e`) | Improvement |
|---|---:|---:|---|
| `omni` WS `/v1/realtime` **max** during Card-5 hot-swap | `8,244.43 ms` | **`213.66 ms`** | **`38.59×` lower (`-97.41%`)** |
| `omni` WS `/v1/realtime` **p50** during Card-5 hot-swap | (blocked by `RLock`) | **`73.07 ms`** (`+2.24 ms` vs pre-swap) | **`112.83×` vs old max** |

## Pre-Swap / During-Swap (`[3.001 s, 16.784 s]`) / Post-Swap Latency Matrix

Hot-swap window: `POST /admin/models/unload` `muse` (`0.897 s`) → `POST /admin/models/load` `muse` `4×16K` (`12.886 s`).

| Route | Pre-Swap (p50 / max) | During-Swap (p50 / p95 / max) | Post-Swap (p50 / max) | Pass Rate |
|---|---:|---:|---:|---|
| `omni` WS `/v1/realtime` (`card 4`) | `70.83` / `293.57 ms` | **`73.07` / `88.51` / `213.66 ms`** | `70.55` / `71.52 ms` | **`86/86`** (`60/60` during) |
| `dsv41` SSE (`cards 0..3` EP4) | `2592.31` / `2592.31 ms` | **`1872.08` / `2490.97` / `2650.93 ms`** | `2001.47` / `2443.14 ms` | **`10/10`** (`7/7` during) |
| `GET /v1/models` | `0.84` / `3.42 ms` | **`1.19` / `4.23` / `145.68 ms`** | `0.82` / `1.71 ms` | **`192/192`** (`132/132` during) |
| `GET /admin/status` | `186.34` / `256.48 ms` | **`192.45` / `258.70` / `409.68 ms`** | `185.91` / `188.00 ms` | **`66/66`** (`46/46` during) |
| Post-swap `muse` (`card 5`, `4×16K`) | — | — | `74.53 tok/s` (`1419` ct / `19.039 s`) | **`4/4`** |

## PID Continuity, VRAM & `#807` Full `b70d` `SIGTERM` Teardown

- **PIDs:** `dsv41` `1712362 → 1712362` (UNCHANGED), `omni` `1712539 → 1712539` (UNCHANGED), `muse` `1712631 → 1715201` (REPLACED, `4×16384`).
- **Per-card `fdinfo` VRAM (`GiB`):**
  - Ready: `r0=30.849`, `r1=30.891`, `r2=30.897`, `r3=30.937`, `r4=23.966`, `r5=17.256` (**`164.796 GiB`**).
  - Post-swap: `r0=30.916`, `r1=30.962`, `r2=30.964`, `r3=31.005`, `r4=24.041`, `r5=16.037` (**`163.925 GiB`**).
- **`MemAvailable`:** before `5363.8` → min `1242.1` → after `6789.2 MiB`; `total_process_elapsed_s=102.90 s`.
- **Full `b70d` `SIGTERM` teardown (all 3 models / 6 cards):** `sigterm_to_exit_s=2.366 s`, `rc=0`, `forced_sigkill=False`, `orphans=0`, **`journal_fault_delta=0`**.

## Hygiene

- `zero_repo_edits`: `true`; `zero_compiles`: `true`; local lab dirty files: `0`; `orphans_after_exit`: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`, pre-count `16`, post-count `16`): **`journal_fault_delta=0`**.
- `dmesg_fault_delta`: `null` (`Operation not permitted` for unprivileged user).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
