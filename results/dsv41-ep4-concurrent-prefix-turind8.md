# `4× B70 EP4` `DeepSeek-V4.1` 16-Slot Concurrent Shared-Prefix Qualification (`steve-TURIND8-2L2T`)

- **Wave:** `b70-dsv41-ep4-concurrent-prefix-turind8`
- **HEAD commit:** `e1171b28e8d9debe1d4a86ab275c28379f361aee`
- **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (zero C++ compiles)
- **Topology & Disclosure:** `4× B70 EP4` (`cards 0,1,2,3`; `r4/r5` idle at `0.002 GiB`), `--slots 16 --ctx 32768 --kv fp4 --mode balanced --tool-dialect deepseek_dsml`, zero manual cache env (`budget=1024 MiB` pageable default). **Note:** multi-slot `--slots 16` runs the plain target (`spec=none`; auto-DSpark `k=5` requires `--slots 1`).
- **Result:** **PASS (with honest saturation/length-cap disclosures)** — **`16/16` HTTP 200, `max_batch_seen=16`, `0` cross-contamination, `0` decoy hits, `0` resets, `5/5` DSML `tool_calls` PASS, `11/11` finished requests PASS** (`5` misses + cold/seed hit `max_tokens=96`/`16` length cap), **`68.09%` prefix cache restore (`239,856 / 352,239` tokens), `2,747.27 tok/s` e2e input throughput (`2.18×` vs cold `1,261.18 tok/s`), graceful `SIGTERM` in `1.015 s` (`rc=0`, `orphans=0`, `journal_fault_delta=0`)**.

## Cold Baseline vs Shared Seed vs 16-User `Barrier(17)` Swarm

| Cohort | Reqs | Prompt Tok | Comp Tok | TTFT p50 / p95 (ms) | vs Cold 1× | Input Rate (t/s) | Decode Goodput (t/s) | Restored Tokens (%) | Grade |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Cold baseline (`unique ~20K`) | 1 | 22,159 | 96 | 17569.99 | `1.00×` | 1261.18 | 28.13 | `0` (`0.00%`) | `finish=length` (`max=96`) |
| Shared seed (`shared ~19.9K`) | 1 | 19,933 | 16 | 15669.59 | — | 1272.08 | — | `0` (`0.00%`) | `finish=length` (`max=16`) |
| **`16`-user `Barrier(17)` swarm** | **16** | **352,239** | **1,760** | **109813.45 / 117346.57** | **`0.16×`** | **`2747.27`** (`2.18×`) | **`13.73`** | **`239,856` (`68.09%`)** | **`11/16` (`11/11` finished, `5/5` tool)** |

### Key Technical Finding (`4`-Card `EP4 --slots 16` Saturation & `1024 MiB` Cache)

- **`239,856 / 352,239` (`68.09%`) restored** corresponds to `~12/16` users restoring the `~19.9K` shared prefix while `4` users missed and re-prefilled cold (`wide_prefill_positions = 112,383`).
- Because the wide-batch scheduler prefilled all `112,383` uncached tokens before starting decode (`max_batch_seen=16`), all `16` users saw TTFT clustered at `102.1–117.4 s` (`p50=109.81 s`, `0.16×` vs single-user cold `17.57 s`), while aggregate **e2e input throughput jumped `2.18×` to `2,747.27 tok/s`**.
- **By category:** `tool: 5/5` (**100%**), `cfg: 4/6` (`2` clipped at `max_tokens=96`), `math: 2/5` (`3` clipped at `max_tokens=96`). Zero cross-contamination, zero decoy hits.

## Per-Card VRAM (`fdinfo`), RAM & Graceful `SIGTERM`

- **Ready (`34.03 s`):** `r0=30.843`, `r1=30.890`, `r2=30.897`, `r3=30.937`, **`r4=0.002`, `r5=0.002`** (total `123.571 GiB`).
- **Post-swarm:** `r0=30.908`, `r1=30.952`, `r2=30.959`, `r3=30.991`, **`r4=0.002`, `r5=0.002`** (total `123.814 GiB`).
- **`MemAvailable`:** before `4966.7` → ready `2709.3` → min `2074.6` → after `7157.6 MiB`; `total_process_elapsed_s=200.76 s`.
- **Wave EV graceful `SIGTERM`:** `sigterm_to_exit_s=1.015 s`, `rc=0`, `forced_sigkill=False`, `orphans=0`, **`journal_fault_delta=0`**.

## Hygiene

- `zero_repo_edits`: `true`; `zero_compiles`: `true`; local lab dirty files: `0`; `orphans_after_exit`: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`, pre-count `16`, post-count `16`): **`journal_fault_delta=0`**.
- `dmesg_fault_delta`: `null` (`Operation not permitted` for unprivileged user).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
