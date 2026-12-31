# `6× B70 EP6` DeepSeek-V4.1 `504K` Warm-Hit `#805` Grand Slam (`steve-TURIND8-2L2T`)

- **Wave:** `b70-dsv41-ep6-504k-warm-805-turind8`
- **HEAD commit:** `9acc1f7eaa43fb21cf050436d138adaf514b230e`
- **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (zero compiles, zero repo edits)
- **Config:** `DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS`, `6× B70 EP6` (`cards 0..5`), `--slots 1 --ctx 524288 --kv fp4 --quality balanced --tool-dialect deepseek_dsml`, `spec=dspark(k=5)`, **`B70_HOST_CACHE_MB=2560`**, `max_tokens=1024`, loaded in **`47.10 s`**.
- **Result:** **`3/3` (`100.00%`) PASS**, **`#805` `PASS | CONTRACT_PASS | clean_quality_pass=YES`** (**`24/24` pure-AST `ShardAllocator` vectors PASS**, **DSML `create_ticket` exact match**), **`0` length truncations**, **`b70d SIGTERM` `2.316 s` (`rc=0`, `orphans=0`, `journal_fault_delta=0`)**.

## `504K` Warm-Hit Turn Telemetry (`B70_HOST_CACHE_MB=2560`, `spec=dspark(k=5)`)

| Turn | Role | Prompt Tok | Cached (`x-arcane-prefix-restored`) | TTFT (ms) | Speedup vs `T1` | Decode (t/s) | Finish / `#805` Gate |
|---|---|---:|---:|---:|---:|---:|---|
| `504k_T1` | Cold audit | 498,428 | `0` (`0.00%`) | 177,984.86 | `1.00×` | 50.12 | `stop`, PASS (`53 B`) |
| `504k_T2` | Warm `ShardAllocator` | 498,636 | **`498,428` (`99.96%`)** | **`1,344.70`** | **`132.36×`** | **`77.70`** | `stop`, **`AST_PASS` (`24/24`)** |
| `504k_T3` | Warm DSML `create_ticket` | 498,876 | **`498,636` (`99.95%`)** | **`885.60`** | **`200.98×`** | **`115.33`** | `tool_calls`, **`CONTRACT_PASS`** |

## `6× B70 EP6` `#805` Grand Slam Ladder

| Rung / Receipt | `B70_HOST_CACHE_MB` | Warm `T2` Hit | Warm `T2` TTFT (Speedup) | Warm `T3` TTFT (Speedup) | Warm `T2` / `T3` Decode | `#805` Verdict |
|---|---:|---:|---:|---:|---:|---|
| `64K` (`6db9068f0`, interleaved `A/B`) | `2048` | `99.67%` (`A2`) | `296.69 ms` (`61.13×`) | `280.06 ms` (`64.76×`) | `118.52` / `144.11 t/s` (`B2`: `210.65 ms`, `83.75×`) | `PASS` / `CONTRACT_PASS` / `YES` |
| `256K` (`d8ba7649f`) | `1024` | `99.92%` | `616.54 ms` (`127.55×`) | `643.61 ms` (`122.19×`) | `98.88` / `125.79 t/s` | `PASS` / `CONTRACT_PASS` / `YES` |
| `504K` partial-cache baseline (`d8ba7649f`) | `1024` | `0.08%` (`413` tok) | `177,859.81 ms` (`1.00×`) | `160,058.98 ms` (`1.11×`, `13.14%`) | `75.20` / `104.41 t/s` | `PASS` / `CONTRACT_PASS` / `YES` |
| **`504K` warm Grand Slam (this wave)** | **`2560`** | **`99.96%`** | **`1,344.70 ms` (`132.36×`)** | **`885.60 ms` (`200.98×`)** | **`77.70` / `115.33 t/s`** | **`PASS` / `CONTRACT_PASS` / `YES`** |

## VRAM, RAM & Teardown

- **Ready `fdinfo` (`GiB`):** `r0=28.124`, `r1=27.581`, `r2=27.71`, `r3=27.953`, `r4=27.751`, `r5=29.879` (**`168.998 GiB`**).
- **Post `fdinfo` (`GiB`):** `r0=28.174`, `r1=27.631`, `r2=27.76`, `r3=28.003`, `r4=27.792`, `r5=29.903` (**`169.263 GiB`**, drift **`+0.265 GiB`**).
- **`MemAvailable`:** before `5585.3` → min `1307.9` → after **`7962.4 MiB`** (`SwapFree min`: `19870.6 MiB`, after: `22166.4 MiB`).
- **PIDs:** `[1879930]` (`same_engine_pids=True`).
- **Teardown:** `sigterm_to_exit_s=2.316 s`, `rc=0`, `forced_sigkill=False`, `orphans=0`, **`journal_fault_delta=0`**.
- **Elapsed:** `total_process_elapsed_s=239.64 s`.

## Hygiene

- `zero_repo_edits`: `true`; `zero_compiles`: `true`; local lab dirty files: `0`; `orphans_after_exit`: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`): **`journal_fault_delta=0`**.
- `dmesg_fault_delta`: `null` (`Operation not permitted` for unprivileged user).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
