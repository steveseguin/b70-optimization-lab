# `6× B70 EP6` DeepSeek-V4.1 `256K` & `504K` `#805`-Verified Coding Agent (`steve-TURIND8-2L2T`)

- **Wave:** `b70-dsv41-ep6-256k-504k-805-verified-turind8`
- **HEAD commit:** `e81fd05460ef6254b98df6ac7f171e12ed194592`
- **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (zero compiles, zero repo edits)
- **Config:** `DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS`, `6× B70 EP6` (`cards 0..5`), `--slots 1 --ctx 524288 --kv fp4 --quality balanced --tool-dialect deepseek_dsml`, `spec=dspark(k=5)`, `B70_HOST_CACHE_MB=1024`, `max_tokens=1024`, loaded in **`46.68 s`**.
- **Result:** **`6/6` (`100.00%`) PASS**, **BOTH `256K` & `504K` achieve `#805` `clean_quality_pass=YES`** (**`48/48` pure-AST `ShardAllocator` vectors PASS**, **`2/2` DSML `CONTRACT_PASS`**), **`0` length truncations**, **`b70d SIGTERM` `2.067 s` (`rc=0`, `orphans=0`, `journal_fault_delta=0`)**.

## `256K` & `504K` Turn Telemetry (`spec=dspark(k=5)`)

| Turn | Role | Prompt Tok | Cached (`x-arcane-prefix-restored`) | TTFT (ms) | Speedup vs `T1` | Decode (t/s) | Finish / `#805` Gate |
|---|---|---:|---:|---:|---:|---:|---|
| `256k` `T1` | Cold audit | 250,831 | `0` (`0.00%`) | 78,640.15 | `1.00×` | 61.97 | `stop`, PASS |
| `256k` `T2` | Warm `ShardAllocator` | 251,039 | **250,831 (`99.92%`)** | **616.54** | **`127.55×`** | **98.88** | `stop`, **`AST_PASS` (`24/24`)** |
| `256k` `T3` | Warm DSML `create_ticket` | 251,279 | **250,831 (`99.82%`)** | **643.61** | **`122.19×`** | **125.79** | `tool_calls`, **`CONTRACT_PASS`** |
| `504k` `T1` | Cold audit | 498,428 | `0` (`0.00%`) | 177,541.70 | `1.00×` | 47.93 | `stop`, PASS |
| `504k` `T2` | Warm `ShardAllocator` | 498,636 | **413 (`0.08%`)** | **177,859.81** | **`1.00×`** | **75.20** | `stop`, **`AST_PASS` (`24/24`)** |
| `504k` `T3` | Warm DSML `create_ticket` | 498,876 | **65,536 (`13.14%`)** | **160,058.98** | **`1.11×`** | **104.41** | `tool_calls`, **`CONTRACT_PASS`** |

> **504K `B70_HOST_CACHE_MB=1024` note:** `256K` stayed fully resident in the `1,024 MiB` host cache (`99.92%` / `99.82%` hit, **`127.55×` / `122.19×`** TTFT speedup). At `504K`, `1,024 MiB` was insufficient for full-context FP4 snapshot retention (`T2` restored `413` tok / `0.08%`, `T3` restored `65,536` tok / `13.14%`), while semantic accuracy remained `100%` (`24/24` AST + DSML `CONTRACT_PASS`).

## VRAM, RAM & Teardown

- **Ready `fdinfo` (`GiB`):** `r0=28.124`, `r1=27.581`, `r2=27.710`, `r3=27.953`, `r4=27.751`, `r5=29.879` (**`168.998 GiB`**).
- **Post `fdinfo` (`GiB`):** `r0=28.174`, `r1=27.631`, `r2=27.760`, `r3=28.003`, `r4=27.792`, `r5=29.903` (**`169.263 GiB`**, drift **`+0.265 GiB`**).
- **`MemAvailable`:** before `5416.6` → min `1016.0` → after `7971.2 MiB` (`SwapFree min`: `19863.5 MiB`).
- **PIDs:** `[1791603]` (`same_engine_pids=True`).
- **Teardown:** `sigterm_to_exit_s=2.067 s`, `rc=0`, `forced_sigkill=False`, `orphans=0`, **`journal_fault_delta=0`**.
- **Elapsed:** `total_process_elapsed_s=659.78 s`.

## Hygiene

- `zero_repo_edits`: `true`; `zero_compiles`: `true`; local lab dirty files: `0`; `orphans_after_exit`: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`, pre-count `16`, post-count `16`): **`journal_fault_delta=0`**.
- `dmesg_fault_delta`: `null` (`Operation not permitted` for unprivileged user).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
