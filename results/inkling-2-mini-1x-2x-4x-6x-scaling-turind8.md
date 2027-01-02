# `Inkling-2-Mini-UD-IQ4_XS + DFlash-2` Matched `1× → 2× → 4× → 6×` DP Scaling Ladder — **`5.43×` / `90.6%` Linear!**

- **Wave:** `turind8-inkling2-1x-2x-4x-dp-scaling-805`
- **HEAD commit:** `1971d811de495dd9ffb991e15a1ae25a4ae82c9e` | **Ref `6×` receipt:** `65843bc8125ceb921879bf52c6622a371bfcc2d1` | **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (zero compiles, zero repo edits)
- **Config:** `TP1` DP replicas, `--profile concurrent`, `--slots 16`, `--ctx 8192`, `--quality balanced`, `--no-vision`, `B70_HOST_CACHE_MB=0`, `INK_SNAP=0`, **fixed `16` reqs/card**, `reasoning_effort='none'`, `max_tokens=512`, `temp=0`.
- **Verdict:** **Completes TRIPLE `1× → 6×` linear DP scaling matrix (`Qwen4` + `Muse` + `Inkling-2-Mini`)!** **`207/208` (`99.5%`) `HTTP 200` + `stop` + AST-verified `PASS`**, `0` `<think>` tags, scaling **`401.60` (`1×`)** → **`772.14` (`2×`, `1.92×`, `96.1%`)** → **`1,478.58` (`4×`, `3.68×`, `92.0%`)** → **`2,182.65` (`6×`, `5.43×`, `90.6%`)**, **`journal_fault_delta=0`**.
- **Single `4×` miss disclosure:** `burst64_ast_06` (`ShardAllocatorV2`) hit `completion_tokens=512`, `finish_reason=length`, `reasoning_chars=966`, `no_python_fence` (`pass_only=1,446.42 t/s` vs `total=1,478.58 t/s`).
- **Honest `rsn0` disclosure:** `Inkling-2-Mini` shortens (does not zero) `reasoning_content` when tools are absent (`1×`: `283–842`, mean `674.0`; `2×`: `283–809`, mean `579.1`; `4×`: `283–1077`, mean `609.1`; `6×`: `283–1068`, mean `600.1`). `0` `<think>` tags leaked.

## Matched `1× → 2× → 4× → 6×` Scaling Table (`16` Reqs / Active Card)

| Cards (Idle) | Burst | `HTTP 200` / `AST` / `tag` | Wall (`s`) | `ct` | **Total (`t/s`)** | Pass-Only (`t/s`) | Tasks/s | `usr_p50` (`t/s`) | `ttft` `p50`/`p95` (`ms`) | `reps` | VRAM (`GiB`) | **`×` vs `1×`** | **Eff.** |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **`1×`** (`r4`; `r0..3,5` idle) | `burst16_ast` | **`16/16` / `16/16` / `0`** | `15.638` | `6,280` | **`401.60`** | `401.60` | `1.023` | `31.63` | `1510.2` / `2334.2` | `[16]` | `21.471` | `1.00×` | **`100.0%`** |
| **`2×`** (`r4,5`; `r0..3` idle) | `burst32_ast` | **`32/32` / `32/32` / `0`** | `14.844` | `11,462` | **`772.14`** | `772.14` | `2.156` | `32.48` | `1526.5` / `2368.1` | `[16, 16]` | `42.942` | **`1.92×`** | **`96.1%`** |
| **`4×`** (`r2..5`; `r0,1` idle) | `burst64_ast` | **`64/64` / `63/64` / `0`** | `15.921` | `23,540` | **`1,478.58`** | `1446.42` | `3.957` | `32.62` | `1559.0` / `2401.4` | `[16, 16, 16, 16]` | `85.884` | **`3.68×`** | **`92.0%`** |
| **`6×`** (*ref `65843bc81`*) | `burst96_s16` | **`96/96` / `96/96` / `0`** | `15.904` | `34,714` | **`2,182.65`** | `2182.65` | `6.036` | `32.25` | `1860.7` / `2788.7` | `[16, 16, 16, 16, 16, 16]` | `128.826` | **`5.43×`** | **`90.6%`** |

## Triple `1× → 6×` Linear DP Scaling Matrix (`steve-TURIND8-2L2T`)

| Model | `1×` (`t/s`) | `6×` (`t/s`) | **`×` vs `1×`** | **Eff.** | Receipt |
|---|---:|---:|---:|---:|---|
| **`Qwen4-35B-A3B-XeBit4 + DBlaze-V4`** | `881.41` | **`5,192.71`** | **`5.89×`** | **`98.2%`** | `78a373066` |
| **`Muse-Glimmer-1.5-30B-INT4-Q4_K`** | `202.83` | **`1,195.00`** | **`5.89×`** | **`98.2%`** | `1971d811d` |
| **`Inkling-2-Mini-UD-IQ4_XS + DFlash-2`** | `401.60` | **`2,182.65`** | **`5.43×`** | **`90.6%`** | *this wave* |

## Per-Rung Isolation, Memory & Shutdown

- `1×`: `load=26.64 s`, idle cards `0.002 GiB`, `mem_before=6,063.4` / `mem_min=4,695.4` / `mem_after=5,855.9 MiB`, `SIGTERM 0.814 s` (`rc=0`), `orphans=0`, `delta=0`.
- `2×`: `load=39.71 s`, idle cards `0.004 GiB`, `mem_before=5,855.9` / `mem_min=3,710.9` / `mem_after=5,858.4 MiB`, `SIGTERM 1.215 s` (`rc=0`), `orphans=0`, `delta=0`.
- `4×`: `load=100.36 s`, idle cards `0.008 GiB`, `mem_before=5,858.4` / **`mem_min=3,386.8`** / `mem_after=7,134.3 MiB`, `SIGTERM 1.715 s` (`rc=0`), `orphans=0`, `delta=0`.

## Hygiene

- `zero_repo_edits=true`, `zero_compiles=true`, local lab dirty files: `0`, `orphans_after_exit=0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`): **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted` for unprivileged user).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
