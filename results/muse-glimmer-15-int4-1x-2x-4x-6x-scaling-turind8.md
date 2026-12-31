# `Muse-Glimmer-1.5-30B-INT4` Matched `1× → 2× → 4× → 6×` DP Scaling Ladder — **`5.89×` / `98.2%` Linear!**

- **Wave:** `turind8-muse-1x-2x-4x-dp-scaling-805`
- **HEAD commit:** `49d0c16ead3d02ed1f9566dd4554e9e87982d7cd` | **Ref `6×` receipt:** `58e717d4186c51e7f277a985b774e750161f5f26` | **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (zero compiles, zero repo edits)
- **Config:** `TP1` DP replicas, `--slots 8`, `--ctx 8192`, `--quality balanced` (`kv=f16`), no `--draft` (matching `58e717d41`), `B70_HOST_CACHE_MB=0`, **fixed `16` reqs/card**, `reasoning_effort='none'`, `enable_thinking=False`, `max_tokens=512`, `temp=0`.
- **Verdict:** **SECOND complete `1× → 6×` pure-AST linear DP scaling ladder alongside Qwen4 (`5.89×` / `98.2%`)!** **`208/208` (`100%`) `HTTP 200` + `stop` + AST-verified `PASS`**, `0` `<think>` tags, scaling **`202.83` (`1×`)** → **`381.70` (`2×`, `1.88×`, `94.1%`)** → **`763.72` (`4×`, `3.77×`, `94.1%`)** → **`1,195.00` (`6×`, `5.89×`, `98.2%`)**, **`journal_fault_delta=0`**.
- **Honest ATEM `low` Disclosure:** `Muse-Glimmer-1.5` maps `enable_thinking=False` / `reasoning_effort='none'` to strength `low` (`1×`: `109–286` chars, mean `140.4`; `2×`: `109–235`, mean `146.2`; `4×`: `109–237`, mean `152.4`; `6×`: `109–237`, mean `130.4`). `strict_rsn0_pass=0/208` and `rsn0=false` per row, with `0` `<think>` tags leaked.
- **Config parity note:** `1×/2×/4×` used `B70_HOST_CACHE_MB=0` vs `256` on `6×` `58e717d41` (distinct single-turn prompts, zero cross-request prefix reuse on either).

## Matched `1× → 2× → 4× → 6×` Scaling Table (`16` AST-Verified Requests / Active Card)

| Cards (Idle) | Burst | `HTTP 200` / `AST` / `tag` | Wall (`s`) | `ct` | **Agg Goodput (`t/s`)** | Tasks/s | `usr_p50` (`t/s`) | `ttft` `p50`/`p95` (`ms`) | `reps` | VRAM (`GiB`) | **`×` vs `1×`** | **Eff.** |
|---|---|---|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| **`1×`** (`r4`; `r0..3,5` idle) | `burst16_ast` | **`16/16` / `16/16` / `0`** | `14.115` | `2,863` | **`202.83`** | `1.134` | `31.30` | `3952.5` / `8229.9` | `[16]` | `17.369` | `1.00×` | **`100.0%`** |
| **`2×`** (`r4,5`; `r0..3` idle) | `burst32_ast` | **`32/32` / `32/32` / `0`** | `15.153` | `5,784` | **`381.70`** | `2.112` | `30.77` | `3974.3` / `8276.9` | `[16, 16]` | `34.738` | **`1.88×`** | **`94.1%`** |
| **`4×`** (`r2..5`; `r0,1` idle) | `burst64_ast` | **`64/64` / `64/64` / `0`** | `15.269` | `11,661` | **`763.72`** | `4.192` | `31.67` | `3955.6` / `8400.7` | `[16, 16, 16, 16]` | `69.476` | **`3.77×`** | **`94.1%`** |
| **`6×`** (*ref `58e717d41`*) | `burst96_ast` | **`96/96` / `96/96` / `0`** | `14.110` | `16,861` | **`1,195.00`** | `6.804` | `31.16` | `3784.5` / `7713.2` | `[16, 16, 16, 16, 16, 16]` | `104.214` | **`5.89×`** | **`98.2%`** |

## Per-Rung Isolation, Memory & Shutdown

- `1×`: `load=8.58 s`, idle cards `0.002 GiB`, `mem_before=5,040.2` / `mem_min=4,145.1` / `mem_after=5,034.9 MiB`, `SIGTERM 0.814 s` (`rc=0`), `orphans=0`, `delta=0`.
- `2×`: `load=12.56 s`, idle cards `0.004 GiB`, `mem_before=5,034.9` / `mem_min=3,831.5` / `mem_after=5,045.4 MiB`, `SIGTERM 0.914 s` (`rc=0`), `orphans=0`, `delta=0`.
- `4×`: `load=27.10 s`, idle cards `0.008 GiB`, `mem_before=5,045.4` / **`mem_min=3,252.8`** / `mem_after=5,054.6 MiB`, `SIGTERM 1.215 s` (`rc=0`), `orphans=0`, `delta=0`.

## Hygiene

- `zero_repo_edits=true`, `zero_compiles=true`, local lab dirty files: `0`, `orphans_after_exit=0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`): **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted` for unprivileged user).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
