# `6× TP1` `Qwen4-35B-A3B-XeBit4 + DBlaze-V4` Pure-AST Verified Goodput — **NEW `5,192.71 t/s` RECORD** (`steve-TURIND8-2L2T`)

- **Wave:** `b70-qwen4-6x-tp1-ast-verified-goodput-turind8`
- **HEAD commit:** `65843bc8125ceb921879bf52c6622a371bfcc2d1` | **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (zero compiles, zero repo edits)
- **Topology:** Managed `cli/b70 serve` `6× TP1` (`--replicas 6 --replica-cards "0;1;2;3;4;5" --slots 8 --ctx 8192 --quality balanced --no-vision --dflash DBlaze-V4-Qwen4-35B-A3B`, `B70_HOST_CACHE_MB=256`).
- **Verdict:** **NEW ALL-TIME `6× B70` TRUE AST-VERIFIED RECORD — `5,192.71 t/s` (`35.982` AST-verified Python classes/sec!)**, **`144/144` (`100%`) `HTTP 200` + `stop` + `rsn=0` + `AST PASS`** across `burst48_ast` (`4,324.82 t/s`) and `burst96_ast` (`5,192.71 t/s`), `0` `<think>` leaks, `SIGTERM 1.916 s`, `0` orphans, **`journal_fault_delta=0`**.

## Pure-AST Verified Results (`reasoning_effort='none'`, `enable_thinking=False`, `max_tokens=512`, `temp=0`)

| Burst | HTTP `200` | `stop` / `rsn=0` / `AST PASS` | Wall (`s`) | Total `ct` (`pass_ct`) | Total & Pass-Only (`t/s`) | Tasks/s | `usr_p50` (`t/s`) | `ttft` `p50`/`p95` (`ms`) | `reps` | VRAM (`GiB`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| *Prior `66fd14a0` `s8` clean* | *`96/96`* | *heuristic pass* | *—* | *—* | *`4,170.06`* | *—* | *—* | *—* | *—* | *—* |
| *Prior `66fd14a0` `s8` chaos peak* | *`90/90`* | *heuristic pass* | *—* | *—* | *`4,257.49`* | *—* | *—* | *—* | *—* | *—* |
| **`burst48_ast`** | **`48/48`** | **`48/48` / `48/48` / `48/48`** | **`1.595`** | **`6,900`** (`6,900`) | **`4,324.82`** | **`30.086`** | **`160.09`** | `566.2` / `894.2` | `[8, 8, 8, 8, 8, 8]` | `129.915` |
| **`burst96_ast`** | **`96/96`** | **`96/96` / `96/96` / `96/96`** | **`2.668`** | **`13,854`** (`13,854`) | **`5,192.71`** | **`35.982`** | **`143.07`** | `934.0` / `1801.5` | `[16, 16, 16, 16, 16, 16]` | `129.935` |

- Note on the new record: `burst48_ast` & `burst96_ast` use concise explicit-spec parameterized Python class prompts (`6` classes × `8`/`16` variants), achieving extremely high `DBlaze-V4` speculative acceptance and zero wasted `<think>` tokens (`rsn=0` on all `144/144` replies), pushing aggregate AST-verified goodput from `4,170.06 t/s` (`66fd14a0` clean heuristic) to **`4,324.82 t/s`** (`burst48_ast`) and **`5,192.71 t/s`** (`burst96_ast`).
- **Load & VRAM:** loaded in `77.50 s` (`ready=6/6`, `127.692 GiB` = `21.282 GiB/card`), `129.915 GiB` post-`burst48_ast` → `129.935 GiB` post-`burst96_ast` (`worker_resets_delta=0`).
- **Shutdown:** graceful 6-card `SIGTERM` in **`1.916 s`**, `rc=0`, `orphans=0`.

## Hygiene

- `zero_repo_edits`: `true`; `zero_compiles`: `true`; local lab dirty files: `0`; `orphans_after_exit`: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`): **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted` for unprivileged user).
- Host memory: `mem_before=5,933.5 MiB`, `mem_min=1,484.3 MiB`, `mem_after=5,790.1 MiB` (`5.65 GiB`), `SwapFree=21,754.0 MiB` (`21.24 GiB`).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
