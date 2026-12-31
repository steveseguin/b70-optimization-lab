# `4× B70 EP4` DeepSeek-V4.1 `64K` & `252K` `#805`-Verified Coding Agent (`steve-TURIND8-2L2T`)

- **Wave:** `b70-dsv41-ep4-64k-252k-805-verified-turind8`
- **HEAD commit:** `d8ba7649f24f3e7f90e1152ba69f1c4cf7110508`
- **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (zero compiles, zero repo edits)
- **Config:** `DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS`, `4× B70 EP4` (`cards 0..3`, `r4/r5` idle at `0.002 GiB`, `12/12` P2P), `--slots 1 --ctx 262144 --kv fp4 --quality balanced --tool-dialect deepseek_dsml`, `spec=dspark(k=5)`, `B70_HOST_CACHE_MB=2048`, `max_tokens=1024`, loaded in **`35.90 s`**.
- **Result:** **`6/6` (`100.00%`) PASS**, **BOTH `64K` & `252K` achieve `#805` `clean_quality_pass=YES`** (**`48/48` pure-AST `ShardAllocator` vectors PASS**, **`2/2` DSML `CONTRACT_PASS`**), **`0` length truncations**, **`169.72×` warm `252K` TTFT (`1,370.60 ms`)**, **`b70d SIGTERM` `1.616 s` (`rc=0`, `orphans=0`, `journal_fault_delta=0`)**.

## `64K` & `252K` Turn Telemetry (`spec=dspark(k=5)`)

| Turn | Role | Prompt Tok | Cached (`x-arcane-prefix-restored`) | TTFT (ms) | Speedup vs `T1` | Decode (t/s) | Finish / `#805` Gate |
|---|---|---:|---:|---:|---:|---:|---|
| `64k` `T1` | Cold audit | 62,584 | `0` (`0.00%`) | 55,392.67 | `1.00×` | 56.81 | `stop`, PASS |
| `64k` `T2` | Warm `ShardAllocator` | 62,792 | **62,584 (`99.67%`)** | **1,238.60** | **`44.72×`** | 38.08 | `stop`, **`AST_PASS` (`24/24`)** |
| `64k` `T3` | Warm DSML `create_ticket` | 63,034 | **62,792 (`99.62%`)** | **1,256.43** | **`44.09×`** | **71.79** | `tool_calls`, **`CONTRACT_PASS`** |
| `252k` `T1` | Cold audit | 250,831 | `0` (`0.00%`) | 232,610.58 | `1.00×` | 54.96 | `stop`, PASS |
| `252k` `T2` | Warm `ShardAllocator` | 251,039 | **250,831 (`99.92%`)** | **1,370.60** | **`169.71×`** | 38.57 | `stop`, **`AST_PASS` (`24/24`)** |
| `252k` `T3` | Warm DSML `create_ticket` | 251,279 | **251,039 (`99.90%`)** | **1,463.56** | **`158.93×`** | **70.35** | `tool_calls`, **`CONTRACT_PASS`** |

## VRAM, RAM & Teardown

- **Ready `fdinfo` (`GiB`):** `r0=30.849`, `r1=30.890`, `r2=30.894`, `r3=30.930`, `r4=0.002`, `r5=0.002` (**`123.567 GiB`**).
- **Post `fdinfo` (`GiB`):** `r0=30.916`, `r1=30.961`, `r2=30.961`, `r3=30.998`, `r4=0.002`, `r5=0.002` (**`123.840 GiB`**, drift **`+0.273 GiB`**).
- **`MemAvailable`:** before `6298.3` → min `1554.0` → after `7841.7 MiB` (`SwapFree min`: `21892.7 MiB`).
- **PIDs:** `[1793212]` (`same_engine_pids=True`).
- **Teardown:** `sigterm_to_exit_s=1.616 s`, `rc=0`, `forced_sigkill=False`, `orphans=0`, **`journal_fault_delta=0`**.
- **Elapsed:** `total_process_elapsed_s=351.97 s`.

## Hygiene

- `zero_repo_edits`: `true`; `zero_compiles`: `true`; local lab dirty files: `0`; `orphans_after_exit`: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`, pre-count `16`, post-count `16`): **`journal_fault_delta=0`**.
- `dmesg_fault_delta`: `null` (`Operation not permitted` for unprivileged user).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
