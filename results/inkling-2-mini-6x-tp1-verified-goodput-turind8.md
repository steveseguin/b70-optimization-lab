# `6× TP1` `Inkling-2-Mini-UD-IQ4_XS` True AST-Verified Goodput (`steve-TURIND8-2L2T`)

- **Wave:** `b70-inkling-thinking-off-verified-goodput-turind8`
- **HEAD commit:** `d5b69af9b633122bd657fae77fe410aa47d1fe54` | **Wave FR/FT ref:** `4db8927b4e485588fa1e9c9f62f686636308bdb0` | **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (zero compiles, zero repo edits)
- **Result:** **`144/144` (`100%`) `HTTP 200` + `stop` + AST-VERIFIED `PASS`** across `s8` (`48` slots: **`1,464.03 t/s`**, **`4.017` task/s**) and `s16` (`96` slots: **`2,182.65 t/s`**, **`6.036` task/s**, **`83.9%`** of prior `01f0d083f` `<think>`-capped `2,601.43 t/s`), `0` orphans, **`journal_fault_delta=0`**.
- **Honest `#813` Template Disclosure:** Inkling-2-Mini's chat template **shortens** reasoning rather than eliminating it to `rsn=0`. Passing `reasoning_effort='none'`, `enable_thinking=False`, or `enable_thinking='false'` produces identical output (`pt=213` vs `215`, `ct=398` vs `499` [`-20.2%`], `reasoning_chars=588` vs `797` [`-26.2%`], `finish_reason='stop'`, `think_tag=False`, `24/24` AST `PASS`). Commit `4db8927b4` only covers `_THINKING_EFFORT_OFF`/`_ON` aliases and `_RealtimeTurn` LFM2.5 defaults — it does not modify Inkling's template. Both `ast_stop_pass` (`48/48`, `96/96`) and `strict_rsn0_pass` (`0/48`, `0/96`) are reported below.

## Part 1 — Card-4 `Inkling-2-Mini + DFlash-2 Q8_0 (spec=7)` `#813` Anchor (`ctx=32768`, `max_tokens=512`, `load 66.21 s`, `20.013 GiB`, `SIGTERM 1.265 s`)

| Case | HTTP | `pt` | `ct` | Finish | `reasoning_chars` | `think_tag` | Decode (`t/s`) | `ShardAllocator` AST |
|---|---:|---:|---:|---|---:|---|---:|---|
| `1a_reasoning_effort_none` | `200` | `213` | `398` | `stop` | `588` | `False` | `250.92` | **`PASS` (`24/24`)** |
| `1b_enable_thinking_false_bool` | `200` | `213` | `398` | `stop` | `588` | `False` | `251.78` | **`PASS` (`24/24`)** |
| `1c_enable_thinking_false_str` | `200` | `213` | `398` | `stop` | `588` | `False` | `251.65` | **`PASS` (`24/24`)** |
| `1d_default_unset_control` | `200` | `215` | `499` | `stop` | `797` | `False` | `267.66` | n/a (control) |

## Part 2 & 3 — `6× TP1` `--profile concurrent` AST-Verified Goodput (`ctx=8192`, `reasoning_effort='none'`, `max_tokens=512`, `B70_HOST_CACHE_MB=256`)

| Arm | Slots (`burst`) | HTTP `200` | `stop` / `AST PASS` | `rsn=0` / `strict_rsn0` | Wall (`s`) | `ct` (`pass_ct`) | Total & Pass-Only (`t/s`) | Tasks/s | `usr_p50` (`t/s`) | `ttft` `p50`/`p95` (`ms`) | `reps` | VRAM (`GiB`) | `SIGTERM` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| *Prior `01f0d083f` `s8`* | *`48`* | *`48/48`* | *capped `<think>`* | *—* | *—* | *—* | *`1,797.75`* | *—* | *—* | *—* | *—* | *—* | *—* |
| **`s8` (`burst48`)** | **`48`** | **`48/48`** | **`48/48` / `48/48`** | `0/48` / `0/48` | `11.951` | `17,496` (`17,496`) | **`1,464.03`** (`81.4%`) | **`4.017`** | `42.88` | `1072.4` / `1346.8` | `[8, 8, 8, 8, 8, 8]` | `117.828` | `2.817 s` |
| *Prior `01f0d083f` `s16`* | *`96`* | *`96/96`* | *capped `<think>`* | *—* | *—* | *`48,751`* | *`2,601.43`* | *—* | *—* | *—* | *—* | *—* | *—* |
| **`s16` (`burst96`)** | **`96`** | **`96/96`** | **`96/96` / `96/96`** | `0/96` / `0/96` | `15.904` | `34,714` (`34,714`) | **`2,182.65`** (`83.9%`) | **`6.036`** | `32.25` | `1860.7` / `2788.7` | `[16, 16, 16, 16, 16, 16]` | `128.826` | `3.418 s` |

- `s8` (`part2_6x_s8_burst48`): `load=150.53 s`, `mem_before=6,048.6 MiB`, `mem_min=1,927.1 MiB`, `mem_after=7,855.6 MiB`, `orphans=0`, `worker_resets_delta=0`, `journal_fault_delta=0`.
- `s16` (`part3_6x_s16_burst96`): `load=108.33 s`, `mem_before=7,868.0 MiB`, `mem_min=1,808.5 MiB`, `mem_after=7,684.1 MiB`, `orphans=0`, `worker_resets_delta=0`, `journal_fault_delta=0`.
- **Combined:** `144/144` HTTP `200`, `144/144` `stop`, `144/144` Python `ast.parse` + class-name verified (`0` `<think>` tags leaked into visible `content`).

## Hygiene

- `zero_repo_edits`: `true`; `zero_compiles`: `true`; local lab dirty files: `0`; `orphans_after_exit`: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`): **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted` for unprivileged user).
- Post-wave memory: `MemAvailable=7,684.1 MiB` (`7.50 GiB`), `SwapFree=21,747.9 MiB` (`21.24 GiB`).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
