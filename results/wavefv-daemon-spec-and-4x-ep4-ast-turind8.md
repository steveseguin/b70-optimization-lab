# Wave FV (`0e59bcd70a`) `b70d --spec` Seal & `4× B70 EP4` vs `6× EP6` AST Goodput (`steve-TURIND8-2L2T`)

- **Wave:** `b70-wavefv-daemon-spec-and-4x-ep4-ast-turind8`
- **Wave FV commit:** `0e59bcd70afca0a670bc1251a6ad9969f000d45a` | **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (zero compiles, zero repo edits)
- **Result:** **ALL PASS** — `b70d --spec 5` forwarded cleanly (`226.53–228.08 t/s`, `24/24` AST `PASS`, `rsn=0`), invalid `--spec 8` returned clean `HTTP 400` without touching the live Card-4 worker, and `4× B70 EP4` (`r4/r5` idle) hit **`96/96` (`100%`) pure-AST + `rsn=0`** (`112.50` / **`118.66 t/s`**, quantifying **`3.28×` / `4.11×` superlinear `EP6` speedup** for `1.5×` cards!), **`journal_fault_delta=0`**.

## Part 1 — Live Wave FV (`0e59bcd70a`) Card-4 `b70d --spec` Proof (`LFM2.5-24B-A2B + DSpark-F16`)

| Check | Result | Detail |
|---|---|---|
| `cli/b70 serve --draft ... --spec 5` | **PASS** | Loaded in `13.53 s` (`24.634 GiB`), **`argv_has_spec5=True`** in `/proc/<pid>/cmdline` |
| `clean_SA` (`reasoning_effort='none'`) | **PASS** | `HTTP 200`, `ct=174`, `stop`, `rsn=0`, **`24/24` AST `PASS`**, **`228.08 t/s`** (matches prior `k=5` probe `227.33 t/s` vs default `k=7` `256.65 t/s`) |
| Invalid `cli/b70 switch ... --spec 8` | **PASS** | `rc=1` — **`b70 error: HTTP 400: LFM2.5 MoE (lfm2moe) --spec must be an integer in 1..7`** |
| Active Card-4 worker post-rejection | **PASS** | **`same_engine_pid=True`**, `HTTP 200`, `ct=174`, `stop`, `rsn=0`, **`24/24` AST `PASS`**, **`226.53 t/s`** |
| Graceful `SIGTERM` / `delta` | **PASS** | `0.914 s` / `0.814 s`, `rc=0`, `orphans=0`, `journal_fault_delta=0` |

## Part 2 — `4× B70 EP4` (`cards 0..3`, `r4/r5` idle) vs `6× EP6` (`f7d58b626`) `DeepSeek-V4.1-Flash 748B`

- **EP4 config:** `--cards 0,1,2,3 --slots 32 --ctx 8192 --kv fp4 --quality balanced --moe-host-gb auto --tool-dialect deepseek_dsml` (`B70_HOST_CACHE_MB=256`).
- **Load & idle isolation:** loaded in **`36.26 s`**, `123.599 GiB` (`r0: 30.845`, `r1: 30.903`, `r2: 30.905`, `r3: 30.942`, **`r4: 0.002`**, **`r5: 0.002`**).

| Suite | Tokens (`ct`) | `4× EP4` (`s32`, NVMe offload) | `6× EP6` (`s64`, all-VRAM, `f7d58b626`) | **`EP6 / EP4` Speedup** |
|---|---:|---:|---:|---:|
| **`burst32_ast`** (`32/32` AST+`rsn0`) | `4,899` | **`112.50 t/s`** (`0.735` task/s, `wall=43.545 s`, `usr_p50=5.28 t/s`) | **`368.87 t/s`** (`2.409` task/s, `wall=13.281 s`, `usr_p50=17.43 t/s`) | **`3.28×`** |
| **`burst64_ast`** (`64/64` AST+`rsn0`) | `9,750` | **`118.66 t/s`** (`0.779` task/s, `wall=82.170 s`, `usr_p50=3.92 t/s`) | **`487.30 t/s`** (`3.199` task/s, `wall=20.008 s`, `usr_p50=11.19 t/s`) | **`4.11×`** |

- **`96/96` (`100%`) `HTTP 200` + `stop` + `rsn=0` + pure-AST `PASS`**, `0` `<think>` tags, `123.843 → 123.843 GiB` (**`0.000 GiB` drift** `burst32→burst64`), `worker_resets_delta=0`, **`SIGTERM 1.215 s`**, `orphans=0`.
- **Why superlinear (`3.28×`–`4.11×` for `1.5×` cards):** adding `2` cards (`+64 GiB` VRAM) moves `DeepSeek-V4.1-Flash 748B` out of Tier-3 NVMe expert offload (`EP4`) into all-VRAM execution (`EP6`).

## Hygiene

- `zero_repo_edits`: `true`; `zero_compiles`: `true`; local lab dirty files: `0`; `orphans_after_exit`: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`): **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted` for unprivileged user).
- Post-wave memory: `mem_min=2,353.6 MiB`, `MemAvailable=6,127.0 MiB` (`5.98 GiB`), `SwapFree=21,090.1 MiB` (`20.60 GiB`).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
