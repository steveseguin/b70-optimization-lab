# `6× TP1` `Muse-Glimmer-1.5-30B-INT4-Q4_K` Pure-AST Verified Goodput — **`1,195.00 t/s`** (`steve-TURIND8-2L2T`)

- **Wave:** `b70-muse-6x-tp1-ast-verified-goodput-turind8`
- **HEAD commit:** `8d462803d0245d34a8be85b802f2ca71e2d5bf3a` | **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (zero compiles, zero repo edits)
- **Topology:** Managed `cli/b70 serve` `6× TP1` (`--replicas 6 --replica-cards "0;1;2;3;4;5" --slots 8 --ctx 8192 --quality balanced` [`kv=f16`], `B70_HOST_CACHE_MB=256`).
- **Verdict:** **NEW `Muse-Glimmer-1.5` `6× B70` RECORD — `1,195.00 t/s` (`+45.1%` vs prior `823.44 t/s`)**, **`144/144` (`100%`) `HTTP 200` + `stop` + AST-VERIFIED `PASS`**, `0` `<think>` leaks, `0.000 GiB` drift `burst48` → `burst96`, `SIGTERM 1.916 s`, `0` orphans, **`journal_fault_delta=0`**.
- **Honest ATEM `low` Disclosure:** `Muse-Glimmer-1.5`'s ATEM template maps `enable_thinking=False` / `reasoning_effort='none'` to its lowest strength (`low`), not `off`. All `144/144` replies emitted compact `reasoning_content` (`burst48_ast`: `109–235` chars, mean `127.4`; `burst96_ast`: `109–237` chars, mean `130.4`), with `0` `<think>` tags in visible `content` and `144/144` `stop` + valid Python AST (`strict_rsn0_pass=0/48` and `0/96`).

## Pure-AST Verified Results (`reasoning_effort='none'`, `enable_thinking=False`, `max_tokens=512`, `temp=0`)

| Burst | HTTP `200` | `stop` / `AST PASS` | `rsn=0` / `strict_rsn0` | Wall (`s`) | Total `ct` (`pass_ct`) | Total & Pass-Only (`t/s`) | Tasks/s | `usr_p50` (`t/s`) | `ttft` `p50`/`p95` (`ms`) | `reps` | VRAM (`GiB`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| *Prior Muse `48`-slot* | *—* | *—* | *—* | *—* | *—* | *`823.44`* | *—* | *—* | *—* | *—* | *—* |
| **`burst48_ast`** | **`48/48`** | **`48/48` / `48/48`** | `0/48` / `0/48` | `7.689` | `8,398` (`8,398`) | **`1,092.19`** | **`6.243`** | `33.83` | `1401.3` / `1543.8` | `[8, 8, 8, 8, 8, 8]` | `104.214` |
| **`burst96_ast`** | **`96/96`** | **`96/96` / `96/96`** | `0/96` / `0/96` | `14.110` | `16,861` (`16,861`) | **`1,195.00`** | **`6.804`** | `31.16` | `3784.5` / `7713.2` | `[16, 16, 16, 16, 16, 16]` | `104.214` |

- **Load & VRAM:** loaded in **`39.15 s`** (`ready=6/6`, `103.572 GiB` = `17.262 GiB/card`), `104.214 GiB` post-`burst48_ast` → `104.214 GiB` post-`burst96_ast` (**`0.000 GiB` drift**, `worker_resets_delta=0`).
- **Shutdown:** graceful 6-card `SIGTERM` in **`1.916 s`**, `rc=0`, `orphans=0`.

## Completed 4-Model `6× TP1` Pure-AST Verified Goodput Leaderboard (`steve-TURIND8-2L2T`)

| Rank | Model | AST-Verified Peak (`t/s`) | Verified Tasks/s | `AST PASS` | `rsn=0` | Receipt |
|---:|---|---:|---:|---|---|---|
| **1** | **`Qwen4-35B-A3B-XeBit4 + DBlaze-V4`** (`s8`, `burst96_ast`) | **`5,192.71`** | **`35.982`** | `144/144` | `144/144` | `8d462803d` |
| **2** | **`Inkling-2-Mini-UD-IQ4_XS`** (`s16`, `burst96`) | **`2,182.65`** | **`6.036`** | `144/144` | `0/144` (shortened) | `65843bc81` |
| **3** | **`LFM2.5-24B-A2B-Q8_0 + DSpark-F16`** (`s1`, explicit `burst24`) | **`1,208.50`** | **`8.021`** | `24/24` | `24/24` | `d5b69af9b` |
| **4** | **`Muse-Glimmer-1.5-30B-INT4-Q4_K`** (`s8`, `burst96_ast`) | **`1,195.00`** | **`6.804`** | `144/144` | `0/144` (ATEM `low`) | *this wave* |

## Hygiene

- `zero_repo_edits`: `true`; `zero_compiles`: `true`; local lab dirty files: `0`; `orphans_after_exit`: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`): **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted` for unprivileged user).
- Host memory: `mem_before=5,708.7 MiB`, `mem_min=879.4 MiB`, `mem_after=5,529.6 MiB` (`5.40 GiB`), `SwapFree=21,469.0 MiB` (`20.97 GiB`).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
