# `Qwen4-35B-A3B-XeBit4 + DBlaze-V4` (`DFlash-2`) `6× TP1` Burst — **`3,990.06 tok/s`** Record (`steve-TURIND8-2L2T`)

- **Wave:** `b70-qwen4-6x-tp1-burst-turind8`
- **HEAD commit:** `2ee1a51c02801f552e87b2c8fb97895f2b7ca3e0`
- **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (zero compiles, zero repo edits)
- **Model:** `Qwen4-35B-A3B-XeBit4` + `DBlaze-V4-Qwen4-35B-A3B` (`DFlash-2`, `--kv q8 --quality balanced --no-vision`, `B70_HOST_CACHE_MB=256`).
- **NEW ALL-TIME `6× B70` RECORD:** **`3,990.06 tok/s`** aggregate decode (`48` concurrent requests in **`3.49 s`**, `TTFT p50=314.8 ms`, `p95=613.7 ms`, `reps=[8,8,8,8,8,8]`) — **`4.50×`** the prior `LFM2.5-24B` `887.05 t/s` record and **`4.85×`** `Muse 823.44 t/s`!

## `1× B70` (Card 4) Anchor (`--slots 1 --ctx 32768`, `max_tokens=1024`)

| Prompt Tok | `ct` | TTFT (`ms`) | **Decode (`t/s`)** | Finish | `#805` AST / Code | Load / VRAM / `SIGTERM` |
|---:|---:|---:|---:|---|---|---|
| `6,733` | `183` | `968.38` | **`464.88`** | `stop` | **`24/24 AST_PASS`**, `ERR-QW4K-7129` | `14.86 s` / `20.204 GiB` / `0.965 s` |

## `6× TP1` Wide-Batch `DFlash-2` Concurrent Bursts (`cards 0..5`, `--ctx 8192`, `max_tokens=512`)

| Arm (`slots`) | Burst | HTTP `200` / `stop` (`PASS`) | Wall (`s`) | Total `ct` | **Agg Decode** | User Decode `p50` | TTFT `p50` / `p95` | Dispatch (`reps`) | VRAM (`GiB`) | `SIGTERM` |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `6x_tp1_s4_dblaze` (`24`) | `burst24` | `24/24` / `22` (`22`) | `2.61` | `7,361` | **`2,819.95 t/s`** | `184.07 t/s` | `409.1` / `510.2 ms` | `[4, 4, 4, 4, 4, 4]` | `123.312` | `2.016 s` |
| `6x_tp1_s4_dblaze` (`24`) | `burst48` | `48/48` / `45` (`45`) | `4.18` | `13,975` | **`3,340.84 t/s`** | `172.40 t/s` | `572.0` / `2703.7 ms` | `[8, 8, 8, 8, 8, 8]` | `123.312` | `2.016 s` |
| `6x_tp1_s8_dblaze` (`48`) | `burst24` | `24/24` / `23` (`23`) | `2.45` | `7,358` | **`3,008.04 t/s`** | `181.79 t/s` | `305.1` / `429.9 ms` | `[4, 4, 4, 4, 4, 4]` | `127.692` | `2.016 s` |
| `6x_tp1_s8_dblaze` (`48`) | `burst48` | `48/48` / `46` (`46`) | `3.49` | `13,930` | **`3,990.06 t/s`** | `116.71 t/s` | `314.8` / `613.7 ms` | `[8, 8, 8, 8, 8, 8]` | `127.692` | `2.016 s` |

> **Truncated-at-`512` note:** `145/145` total requests returned HTTP `200` with `0` errors and `0` worker resets. A few `LruCache`/`TokenBucket` replies hit `max_tokens=512` (`s4 burst24: 2`, `s4 burst48: 3`, `s8 burst24: 1`, `s8 burst48: 2`).

## Hygiene

- `zero_repo_edits`: `true`; `zero_compiles`: `true`; local lab dirty files: `0`; `orphans_after_exit`: `0`; `same_engine_pids`: `true` on all 3 arms.
- Wave EV graceful `SIGTERM`: `1x` **`0.965 s`**, `6x s4` **`2.016 s`**, `6x s8` **`2.016 s`** (all `rc=0`, `forced_sigkill=false`).
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`): **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted` for unprivileged user).
- Post-wave memory: `MemAvailable=7,166.4 MiB` (`7.00 GiB`), `SwapFree=21,777.5 MiB` (`21.27 GiB`).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
