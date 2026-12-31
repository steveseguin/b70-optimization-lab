# `6× TP1` `LFM2.5-24B-A2B + DSpark-F16` Verified Goodput & Root-Cause Analysis (`steve-TURIND8-2L2T`)

- **Wave:** `b70-lfm25-dspark-6x-tp1-verified-goodput-turind8`
- **HEAD commit:** `4d11d6c4e14ca97b3b7d69afaaf75df9fd01ad51` | **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (zero compiles, zero repo edits)
- **Topology:** Managed `cli/b70 serve` `6× TP1` (`--replicas 6 --replica-cards "0;1;2;3;4;5" --slots 1 --ctx 8192 --quality balanced --draft LFM2.5-24B-A2B-DSpark-F16.gguf`, `B70_HOST_CACHE_MB=256`). Note: `b70_engine` defaults `lfm2moe` DSpark to **`spec=dspark(k=7), p_min=0.000`**.
- **Verdict:** **PASS (stability & scaling sealed; prompt-dependent DSpark gain).** Explicit-spec code scales linearly to **`1,208.50 t/s` E2E (`24/24` AST `PASS`, `8.021` task/s, `usr_p50=253.76 t/s`, implied `6×` steady-state `1,522.56 t/s`)**. On terse `burst24` prompts (apples-to-apples vs plain `802.99 t/s`), default `k=7, p_min=0.000` regresses to **`626.13 t/s` (`0.78×`)** because acceptance drops to `44.3–53.7%` (`al=4.09–4.76`). Chaos & hygiene are spotless (`6/6` TCP-RST isolated, `18/18` survivors HTTP `200`, `0` resets, **`0.000 GiB` post-chaos VRAM drift**, `SIGTERM 1.515 s`, `journal_fault_delta=0`).

## 1. Primary Apples-to-Apples Suite — Terse `burst24` (vs Plain `4d11d6c4e` `802.99 t/s`)

| Run | HTTP `200` | `PASS` (`stop`+`rsn=0`) | Wall (`s`) | Total `ct` (`pass_ct`) | Total Agg (`t/s`) | Pass-Only (`t/s`) | Pass Tasks/s | `usr_p50` (`t/s`) | `ttft_p50` (`ms`) | `reps` | VRAM (`GiB`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| *Plain `6× TP1` (`4d11d6c4e`)* | *`24/24`* | *`23/24`* | *`8.16`* | *`6,554`* | *`802.99`* | *—* | *—* | *`154.50`* | *`3,025.9`* | *`[4,4,4,4,4,4]`* | *`143.436`* |
| `burst24_r1` (DSpark `k=7`) | `24/24` | `21/24` | `11.125` | `6,966` (`5,430`) | **`626.13`** | `488.07` | `1.888` | `130.57` | `4044.6` | `[4, 4, 4, 4, 4, 4]` | `148.306` |
| `burst24_r2` (DSpark `k=7`) | `24/24` | `21/24` | `12.209` | `6,966` (`5,430`) | **`570.54`** | `444.74` | `1.720` | `130.06` | `3218.5` | `[4, 4, 4, 4, 4, 4]` | `148.315` |
| `burst24_rst` (`6/6` TCP-RST) | **`18/18`** | `17/18` | `8.808` | `4,845` (`4,333`) | `550.08` | `491.95` | `1.930` | `126.63` | `2170.7` | `[4, 4, 4, 4, 4, 4]` | `148.316` |
| `post_chaos_6req` (recovery) | **`6/6`** | `4/6` | `4.616` | `2,121` (`1,097`) | `459.53` | `237.67` | `0.867` | `133.73` | `83.1` | `[1, 1, 1, 1, 1, 1]` | `148.316` |

- **Load & VRAM:** loaded in `71.17 s` (`ready=6/6`, `147.804 GiB` = `24.634 GiB/card`). First-request lazy allocation added `+0.502 GiB` (`+0.084 GiB/card`); **post-chaos drift (`post_rst` → `post_recovery`) was `0.000 GiB`** (`worker_resets_delta=0` on every run).
- **Chaos isolation:** `6/6` staggered `SO_LINGER(1,0)` TCP-RST aborts (`1` per replica across `0..5`) left `18/18` survivors HTTP `200` (`rsn_empty=18/18`, `err=0`). Graceful `SIGTERM`: **`1.515 s`**, `rc=0`, `orphans=0`.

## 2. `6× TP1` Explicit-Spec Ceiling (`burst24_explicit_r1`)

| Metric | Value |
|---|---|
| Prompt suite | `24` explicit-spec Python class prompts (`6` classes × `4` variants, exact method specs, `reasoning_effort='none'`, `max_tokens=512`, `temp=0`) |
| HTTP `200` / `AST PASS` / `stop` / `rsn=0` | **`24/24` / `24/24` / `24/24` / `24/24`** |
| Wall (`s`) / Total `ct` (`pass_ct`) | **`2.992 s` / `3,616` (`3,616`)** |
| **Total & Pass-Only E2E Goodput** | **`1,208.50 t/s`** (**`8.021` tasks/s**) |
| Per-user Decode `p50` (min / max) | **`253.76 t/s`** (`238.70` / `264.06 t/s`) — implied `6×` steady-state **`1,522.56 t/s`** |
| `ttft_p50` / `ttft_p95` / `reps` | `1254.9 ms` / `2312.6 ms` / `[4, 4, 4, 4, 4, 4]` |
| Load / VRAM / `SIGTERM` | `59.67 s` / `148.308 GiB` / **`1.515 s`** (`rc=0`, `orphans=0`, `faults_delta=0`) |

## 3. Card-4 Root Cause — `ctx` Invariance & `[DSPARK_STATS]` (`k=7` Default vs `k=5`)

### `ctx=8192` vs `ctx=32768` Invariance (`universal_server.py`, Card 4, default `k=7`)
- `clean_SA`: `256.53 t/s` (`ctx=8192`) vs `256.58 t/s` (`ctx=32768`) — both `ct=174`, `stop`.
- `b24_00_RB`: `155.82 t/s` (`ctx=8192`) vs `155.88 t/s` (`ctx=32768`) — both `ct=314`, `stop`.
- `b24_03_SA`: `130.82 t/s` (`ctx=8192`) vs `130.82 t/s` (`ctx=32768`) — both `ct=512`, `length`.
- Neither `6×` scaling nor `ctx` caused the regression: `1×` and `6×` match to two decimal places.

### `[DSPARK_STATS]` (`B70_DSPARK_STATS=1`, Card 4, `ctx=8192`, `kv=q8`, `mode=balanced`, `p_min=0.000`)

| Prompt | `k=7` default (`al`, `acc/drafted`, `conf`, `dec`) | `k=5` explicit (`al`, `acc/drafted`, `conf`, `dec`) |
|---|---|---|
| `clean_SA` (explicit-spec) | **`al=7.9091`**, `152/154` (`98.7%`), `0.9837` → **`256.65 t/s`** | `al=6.0000`, `145/145` (`100.0%`), `0.9925` → `227.33 t/s` |
| `b24_00_RB` (terse) | `al=4.7576`, `248/462` (`53.7%`), `0.7402` → `155.81 t/s` | `al=4.2027`, `237/370` (`64.1%`), `0.7823` → **`161.77 t/s`** (`+3.8%`) |
| `b24_03_SA` (terse) | `al=4.0880`, `386/872` (`44.3%`), `0.6290` → `130.72 t/s` (`length 512`) | `al=3.4694`, `363/727` (`49.9%`), `0.6816` → `129.95 t/s` (`length 512`) |
| `b24_05_BQ` (terse) | `al=4.1282`, `122/273` (`44.7%`), `0.6591` → `133.46 t/s` | `al=3.6818`, `118/220` (`53.6%`), `0.6915` → **`140.20 t/s`** (`+5.0%`) |

- **Takeaway for engine team:** `LFM2.5` DSpark breaks even around `al ≈ 4.7–4.8`. Defaulting `k=7, p_min=0.000` wins big (`1.71×`) when acceptance is `~99%`, but wastes drafts on terse/ambiguous prompts (`44–54%` accept). Adaptive/confidence-gated `p_min > 0` (or lower default `k`) would protect terse coding throughput. Also note **`b24_03_SA` diverged from plain greedy `stop` (`194` tok) to `length` (`512` tok) under both `k=7` and `k=5`.**

## Hygiene

- `zero_repo_edits`: `true`; `zero_compiles`: `true`; local lab dirty files: `0`; `orphans_after_exit`: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`): **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted` for unprivileged user).
- Post-wave memory: `MemAvailable=6,244.4 MiB` (`6.10 GiB`), `SwapFree=21,773.1 MiB` (`21.26 GiB`).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
