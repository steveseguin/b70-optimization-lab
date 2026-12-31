# `6× B70 EP6` DeepSeek-V4.1 `#805`-Verified Interleaved 2-Session `64K` Coding Agent (`steve-TURIND8-2L2T`)

- **Wave:** `b70-dsv41-ep6-805-verified-coding-turind8`
- **HEAD commit:** `6c0916aa64869b4431309146dd784f6d4dc8f9b7`
- **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (zero compiles, zero repo edits)
- **Config:** `DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS`, `6× B70 EP6` (`cards 0..5`, `30/30` P2P), `--slots 1 --ctx 131072 --kv fp4 --quality balanced --tool-dialect deepseek_dsml`, `spec=dspark(k=5)`, `B70_HOST_CACHE_MB=2048`, `max_tokens=1024`, loaded in **`47.15 s`**.
- **Result:** **`5/5` (`100.00%`) PASS**, **`0` length truncations**, **`0` cross-session contamination**, **`#805` pure-AST `ShardAllocator` `PASS` (`A2`)**, **DSML `CONTRACT_PASS` (`B2` & `A3`)**, **`clean_quality_pass=True` (`0` errors, `0` warnings)**, **`b70d SIGTERM` `2.166 s` (`rc=0`, `orphans=0`, `journal_fault_delta=0`)**.

## Interleaved Execution Trace (`A1 → B1 → A2 → B2 → A3`)

| Step | Session | Label | Prompt Tok | Cached (`x-arcane-prefix-restored`) | TTFT (ms) | Speedup vs Cold | Decode (t/s) | Finish / Gate |
|---|---|---|---:|---:|---:|---:|---:|---|
| **`A1`** | `alpha` | `cold_64k_audit` | 62,584 | `0` (`0.00%`) | 18,136.64 | `1.00×` | 100.76 | `stop`, PASS |
| **`B1`** | `beta` | `cold_64k_audit` | 63,542 | `0` (`0.00%`) | 17,642.88 | `1.00×` | 97.20 | `stop`, PASS |
| **`A2`** | `alpha` | `warm_codegen_shard_allocator` | 62,792 | **`62,584` (`99.67%`)** | **`296.69`** | **`61.13×`** | 118.52 | `stop`, **`AST_PASS`** (`595 B`) |
| **`B2`** | `beta` | `warm_dsml_tool_call` | 63,628 | **`63,542` (`99.86%`)** | **`210.65`** | **`83.75×`** | **`142.96`** | `tool_calls`, **`CONTRACT_PASS`** |
| **`A3`** | `alpha` | `warm_dsml_tool_call` | 63,034 | **`62,792` (`99.62%`)** | **`280.06`** | **`64.76×`** | **`144.11`** | `tool_calls`, **`CONTRACT_PASS`** |

## VRAM, RAM & Teardown

- **Ready `fdinfo` (`GiB`):** `r0=28.058`, `r1=27.516`, `r2=27.645`, `r3=27.822`, `r4=27.621`, `r5=29.748` (**`168.410 GiB`**).
- **Post `fdinfo` (`GiB`):** `r0=28.108`, `r1=27.565`, `r2=27.694`, `r3=27.872`, `r4=27.662`, `r5=29.773` (**`168.674 GiB`**, drift **`+0.264 GiB`**).
- **`MemAvailable`:** before `4495.3` → min `1038.8` → after `7607.0 MiB` (`SwapFree min`: `19225.5 MiB`).
- **PIDs:** `[1778718]` (`same_engine_pids=True`).
- **Teardown:** `sigterm_to_exit_s=2.166 s`, `rc=0`, `forced_sigkill=False`, `orphans=0`, **`journal_fault_delta=0`**.
- **Elapsed:** `total_process_elapsed_s=92.34 s`.

## Hygiene

- `zero_repo_edits`: `true`; `zero_compiles`: `true`; local lab dirty files: `0`; `orphans_after_exit`: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`, pre-count `16`, post-count `16`): **`journal_fault_delta=0`**.
- `dmesg_fault_delta`: `null` (`Operation not permitted` for unprivileged user).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
