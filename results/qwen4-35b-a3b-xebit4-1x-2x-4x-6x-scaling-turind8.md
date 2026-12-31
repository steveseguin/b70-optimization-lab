# `Qwen4-35B-A3B-XeBit4 + DBlaze-V4` Matched `1× → 2× → 4× → 6×` DP Scaling Ladder (`steve-TURIND8-2L2T`)

- **Wave:** `b70-qwen4-1x-2x-4x-6x-scaling-turind8`
- **HEAD commit:** `77d67dea04508590d744d5657788a7c33c9a090b` | **Ref `6×` receipt:** `8d462803d0245d34a8be85b802f2ca71e2d5bf3a` | **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (zero compiles, zero repo edits)
- **Config (identical across all 4 rungs):** `TP1` DP replicas, `--slots 8`, `--ctx 8192`, `--quality balanced` (`q8_0` KV), `--no-vision`, `--dflash DBlaze-V4-Qwen4-35B-A3B`, `B70_HOST_CACHE_MB=256`, **fixed `16` reqs/card**, `reasoning_effort='none'`, `enable_thinking=False`, `max_tokens=512`, `temp=0`.
- **Verdict:** **`208/208` (`100%`) pure-AST + `rsn=0` `PASS`**, scaling from **`881.41 t/s` (`1×`)** → **`1,691.06 t/s` (`2×`, `1.92×`, `95.9%`)** → **`3,055.92 t/s` (`4×`, `3.47×`, `86.7%`)** → **`5,192.71 t/s` (`6×`, `5.89×`, `98.2%`)** with flat `139.35–143.07 t/s` per-user `p50` decode and **`journal_fault_delta=0`**.

## Matched `1× → 2× → 4× → 6×` Scaling Table (`16` AST-Verified Requests / Active Card)

| Cards (Idle) | Burst | `HTTP 200` / `AST` / `rsn=0` | Wall (`s`) | `ct` | **Agg Goodput (`t/s`)** | Tasks/s | `usr_p50` (`t/s`) | `ttft` `p50`/`p95` (`ms`) | `reps` | VRAM (`GiB`) | **`×` vs `1×`** | **Eff.** |
|---|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **`1×`** (`r1..r5` idle) | `burst16_ast` | **`16/16` / `16/16` / `16/16`** | `2.634` | `2,322` | **`881.41`** | `6.073` | `141.07` | `1016.1` / `1860.8` | `[16]` | `21.657` | `1.00×` | **`100.0%`** |
| **`2×`** (`r2..r5` idle) | `burst32_ast` | **`32/32` / `32/32` / `32/32`** | `2.740` | `4,633` | **`1,691.06`** | `11.680` | `140.49` | `1047.0` / `1933.5` | `[16, 16]` | `43.313` | **`1.92×`** | **`95.9%`** |
| **`4×`** (`r4..r5` idle) | `burst64_ast` | **`64/64` / `64/64` / `64/64`** | `3.025` | `9,244` | **`3,055.92`** | `21.157` | `139.35` | `1340.3` / `2254.7` | `[16, 16, 16, 16]` | `86.621` | **`3.47×`** | **`86.7%`** |
| **`6×`** (*ref `8d462803d`*) | `burst96_ast` | **`96/96` / `96/96` / `96/96`** | `2.668` | `13,854` | **`5,192.71`** | `35.982` | `143.07` | `934.0` / `1,801.5` | `[16, 16, 16, 16, 16, 16]` | `129.935` | **`5.89×`** | **`98.2%`** |

- **Idle isolation & load/exit:**
  - `1×`: `load=14.38 s`, idle cards `0.002 GiB` each, `mem_min=3,084.7 MiB`, `SIGTERM 0.864 s`, `orphans=0`, `delta=0`.
  - `2×`: `load=20.40 s`, idle cards `0.004 GiB` each, `mem_min=2,426.6 MiB`, `SIGTERM 1.015 s`, `orphans=0`, `delta=0`.
  - `4×`: `load=53.45 s`, idle cards `0.008 GiB` each, `mem_min=1,206.0 MiB`, `SIGTERM 1.615 s`, `orphans=0`, `delta=0`.
- **Observation:** `usr_p50` decode is invariant across `1 → 2 → 4 → 6` cards (`141.07 → 140.49 → 139.35 → 143.07 t/s`). The modest `4×` wall stretch (`3.025 s` vs `2.634–2.740 s`, `86.7%` efficiency) coincided with transient host memory pressure (`mem_min=1,206.0 MiB`); the `6×` reference run (`8d462803d`) hit **`5.89×` / `98.2%` linear scaling efficiency**.

## Hygiene

- `zero_repo_edits`: `true`; `zero_compiles`: `true`; local lab dirty files: `0`; `orphans_after_exit`: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`): **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted` for unprivileged user).
- Post-wave memory: `MemAvailable=4,118.3 MiB` (`4.02 GiB`), `SwapFree=21,713.5 MiB` (`21.20 GiB`).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
