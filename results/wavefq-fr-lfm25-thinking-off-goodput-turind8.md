# Wave FQ (`1d0b14e746`) & Wave FR (`3af4ea1b6c`) Live `LFM2.5-24B-A2B` Verification (`steve-TURIND8-2L2T`)

- **Wave:** `b70-wavefq-fr-lfm25-thinking-off-goodput-turind8`
- **HEAD commit:** `01f0d083f04e84a7fb7909fb6f2de66b02537af1` | **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (zero compiles, zero repo edits)
- **Result:** **ALL SEALS PASS** — `#813` thinking-off **`4/4`**, managed `--draft` DSpark **`256.14 t/s` (`1.71×` exact text match!)**, and `6× TP1` **TRUE VERIFIED GOODPUT `802.99 t/s`** (`24/24` HTTP `200`, `24/24` `rsn_empty`, `23/24` `stop`+PASS, `SIGTERM 1.465 s`, `delta=0`).

## Part 1 — Card-4 `#813` Thinking-Off Seal (Clean `ShardAllocator`, `max_tokens=512`)

| Case | HTTP | `ct` | Finish | `reasoning_chars` | Decode (`t/s`) | `ShardAllocator` AST | Result |
|---|---:|---:|---|---:|---:|---|---|
| `1a_reasoning_effort_none` | `200` | `174` | `stop` | **`0`** | `150.07` | `PASS` (`24/24`) | **PASS** |
| `1b_enable_thinking_false_bool` | `200` | `174` | `stop` | **`0`** | `155.03` | `PASS` (`24/24`) | **PASS** |
| `1c_enable_thinking_false_str` | `200` | `174` | `stop` | **`0`** | `155.04` | `PASS` (`24/24`) | **PASS** |
| `1d_default_unset_control` | `200` | `256` | `length` | **`943`** | `156.83` | n/a (control) | **PASS** |

- **4K repo-snapshot note:** `1a/1b/1c` all returned identical `finish_reason='stop'`, `reasoning_chars=0`, `ct=28` (vs default unset `reasoning_chars=870`), confirming `#813` at `4K` as well.

## Part 2 — Card-4 Managed `cli/b70 serve --draft LFM2.5-24B-A2B-DSpark-F16.gguf`

- **Post-load `rc=2` FIXED:** loaded cleanly in **`13.51 s`** (`24.897 GiB` VRAM, default depth `5` — note daemon rejects explicit `--spec`).
- **`2a_dspark_reasoning_effort_none`:** HTTP `200`, `ct=174`, `finish_reason='stop'`, `reasoning_chars=0`, **`256.14 t/s`** (**`1.71×`** vs plain `150.07 t/s`, **exact text match: `True`**), **`24/24` `ShardAllocator` AST `PASS`**, `SIGTERM` **`0.914 s`** (`rc=0`, `delta=0`).

## Part 3 — `6× TP1` `LFM2.5-24B-A2B` TRUE VERIFIED GOODPUT (`burst24`, `reasoning_effort='none'`, `max_tokens=512`)

| Metric | Wave FQ/FR Verified (`reasoning_effort='none'`) | Prior `<think>`-Capped Run (`2ee1a51c0`) |
|---|---:|---:|
| HTTP `200` / `rsn_empty` | **`24/24` / `24/24`** | `24/24` / `0/24` |
| `stop` + verified class (`PASS`) | **`23/24` (`23/24`)** | `0/24` (`length` inside `<think>`) |
| Wall (`s`) / Total `ct` | **`8.16 s` / `6,554`** | `10.39 s` / `9,216` |
| **Aggregate Decode Goodput** | **`802.99 t/s`** (`90.5%` of peak) | `887.05 t/s` |
| User Decode `p50` / TTFT `p50` | **`154.50 t/s` / `3,025.9 ms`** | `155.72 t/s` / `4,093.1 ms` |
| Dispatch (`reps`) / `SIGTERM` | **`[4, 4, 4, 4, 4, 4]` / `1.465 s`** | `[4,4,4,4,4,4]` / `1.515 s` |

- Only `b24_22` (`PrefixIndex`) hit `max_tokens=512` (still `reasoning_chars=0`). VRAM: `143.436 GiB` (`23.906 GiB`/card), `0` resets, `0` orphans.

## Hygiene

- `zero_repo_edits`: `true`; `zero_compiles`: `true`; local lab dirty files: `0`; `orphans_after_exit`: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`): **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted` for unprivileged user).
- Post-wave memory: `MemAvailable=6,562.7 MiB` (`6.41 GiB`), `SwapFree=21,771.1 MiB` (`21.26 GiB`).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
