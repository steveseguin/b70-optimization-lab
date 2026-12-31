# `6× B70 EP6` `DeepSeek-V4.1-Flash 748B` Pure-AST Verified Goodput — **`487.30 t/s`** (`steve-TURIND8-2L2T`)

- **Wave:** `b70-dsv41-ep6-ast-verified-goodput-turind8`
- **HEAD commit:** `58e717d4186c51e7f277a985b774e750161f5f26` | **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (zero compiles, zero repo edits)
- **Topology:** Managed `cli/b70 serve` `6× B70 EP6` (`cards 0,1,2,3,4,5`, `--slots 64`, `--ctx 8192`, `--kv fp4`, `--quality balanced`, `--tool-dialect deepseek_dsml`, `B70_HOST_CACHE_MB=256`).
- **Verdict:** **NEW `748B` `EP6` RECORD — `487.30 t/s` (`+64.3%` vs prior `296.52 t/s`)**, **`96/96` (`100%`) `HTTP 200` + `stop` + `rsn=0` + PURE-AST `PASS`**, `0` `<think>` leaks, `0.000 GiB` drift `burst32→burst64`, `SIGTERM 2.066 s`, `0` orphans, **`journal_fault_delta=0`**.

## Pure-AST Verified Results (`reasoning_effort='none'`, `enable_thinking=False`, `max_tokens=512`, `temp=0`)

| Burst | HTTP `200` | `stop` / `rsn=0` / `AST PASS` | Wall (`s`) | Total `ct` (`pass_ct`) | Total & Pass-Only (`t/s`) | Tasks/s | `usr_p50` (`t/s`) | `ttft` `p50`/`p95` (`ms`) | VRAM (`GiB`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Prior `EP6` baseline* | *—* | *—* | *—* | *—* | *`296.52`* | *—* | *—* | *—* | *—* |
| **`burst32_ast`** | **`32/32`** | **`32/32` / `32/32` / `32/32`** | `13.281` | `4,899` (`4,899`) | **`368.87`** | **`2.409`** | `17.43` | `3554.6` / `5621.9` | `160.707` |
| **`burst64_ast`** | **`64/64`** | **`64/64` / `64/64` / `64/64`** | `20.008` | `9,750` (`9,750`) | **`487.30`** | **`3.199`** | `11.19` | `4597.7` / `9376.5` | `160.707` |

- **Load & VRAM:** loaded in **`44.12 s`** (`slots=64`, `kv=fp4`, `160.394 GiB`: `26.384–27.075 GiB/card`), `160.707 GiB` post-`burst32_ast` → `160.707 GiB` post-`burst64_ast` (**`0.000 GiB` drift**, `worker_resets_delta=0`).
- **Shutdown:** graceful 6-card `SIGTERM` in **`2.066 s`**, `rc=0`, `orphans=0`.

## Complete 5-Model `6× B70` Pure-AST Verified Goodput Table (`steve-TURIND8-2L2T`)

| Rank | Model | AST-Verified Peak (`t/s`) | Verified Tasks/s | `AST PASS` | `rsn=0` | Receipt |
|---:|---|---:|---:|---|---|---|
| **1** | **`Qwen4-35B-A3B-XeBit4 + DBlaze-V4`** (`TP1 s8`, `burst96_ast`) | **`5,192.71`** | **`35.982`** | `144/144` | `144/144` | `8d462803d` |
| **2** | **`Inkling-2-Mini-UD-IQ4_XS`** (`TP1 s16`, `burst96`) | **`2,182.65`** | **`6.036`** | `144/144` | `0/144` (shortened) | `65843bc81` |
| **3** | **`LFM2.5-24B-A2B-Q8_0 + DSpark-F16`** (`TP1 s1`, explicit `b24`) | **`1,208.50`** | **`8.021`** | `24/24` | `24/24` | `d5b69af9b` |
| **4** | **`Muse-Glimmer-1.5-30B-INT4-Q4_K`** (`TP1 s8`, `burst96_ast`) | **`1,195.00`** | **`6.804`** | `144/144` | `0/144` (ATEM `low`) | `58e717d41` |
| **5** | **`DeepSeek-V4.1-Flash 748B`** (`EP6 s64`, `fp4` KV, `burst64_ast`) | **`487.30`** | **`3.199`** | `96/96` | `96/96` | *this wave* |

## Hygiene

- `zero_repo_edits`: `true`; `zero_compiles`: `true`; local lab dirty files: `0`; `orphans_after_exit`: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`): **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted` for unprivileged user).
- Host memory: `mem_before=5,014.7 MiB`, `mem_min=1,236.2 MiB`, `mem_after=6,627.5 MiB` (`6.47 GiB`), `SwapFree=21,104.1 MiB` (`20.61 GiB`).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
