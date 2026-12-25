# Muse Glimmer 1.5 30B — Wave-1D (`1× Intel Arc Pro B70`, `muse_tu.o` ONLY)

- **Date:** 2026-12-25 (UTC)
- **Host / Card:** `steve-b70s`, `1× Intel Arc Pro B70` (`0000:43:00.0`, BMG-G31, 32 GiB VRAM, card 0)
- **Binary SHA-256:** `e7d003bceb79ad0dd42a81d74d2d6e006da7e1c97a2365f49be0f4ded85ca19a` (dual-installed `arcane/build/b70_engine` + `~/.local/bin/b70_engine`)
- **ZeInfo (`vs Wave-1C`):** `62` images, `5431` kernels (`+15`), `spills=19` (`+0`), **`new_or_changed=[]`**, **`0` new spills**, **`VRAM=16.19 GiB`** (`+0.10 GiB` scratch for `kPrefill=512`, `0 B` extra weight VRAM), **`TOTAL_NEW_GPU_FAULTS=0`**
- **TU Isolation:** `muse_tu.o` only (`muse_glimmer_{bf16_fast,dflash,gqa16_decode,graph,int8_fast}.hpp` + `test_muse_1x_w1d_gpu.cpp`; zero `arcane/include/**` or `deepseek41_*` edits)

## Summary of Wins

| Mode | Metric | `=0` (Wave-1C) | Wave-1D Default | Delta | vs Wave-1A |
|---|---|---:|---:|---:|---:|
| Plain Lossless (`0-ULP`) | Mean Decode | `33.74 tok/s` | **`33.76 tok/s`** | `0.0%` (`3/3` exact) | **`+4.3%`** |
| DF2 Lossless (`spec=3`, `0-ULP`) | Mean Decode | `56.54 tok/s` | **`56.45 tok/s`** | `-0.2%` (`3/3` exact) | **`+2.4%`** |
| DF2 Balanced (`auto k=6..15`) | Mean Decode | `120.39 tok/s` | `114.77 tok/s` *(see note)* | `-4.7%` (`f100 +1.1%`) | `+26.7%` |
| DF2 Balanced (`team_ks=0`) | Mean Decode | `120.39 tok/s` | **`121.63 tok/s`** *(same SHA)* | **`+1.0%`** (`f100 163.6`) | **`+34.3%`** |
| DF2 Balanced | `P2048` / `P4096` | `1,741.2` / `1,679.2` | **`1,887.6`** / **`1,812.0`** | **`+8.4%`** / **`+7.9%`** | **`2.73×`** / **`2.74×`** |
| DF2 Speed (`auto k=15`) | Mean Decode | `140.36 tok/s` | **`151.45 tok/s`** | **`+7.9%`** (`math +11.0%, f100 322.7!`) | **`+26.5%`** (`119.8 → 151.4`) |
| DF2 Speed | `P2048` / `P4096` | `2,257.9` / `2,170.1` | **`2,707.5`** / **`2,558.3`** | **`+19.9%`** / **`+17.9%`** | **`3.05×`** / **`3.05×`** |

- **Balanced Trajectory Note:** `df2_bal_on` shifted Balanced's greedy trajectory (`steps=95/kept=160` vs `91/164` on `code`), giving `114.77 tok/s` decode with **`+8.4%` `P2048` (`1,887.6`)**. Isolation runs proved:
  - `bal_no_teamks` (`B70_MUSE_PREFILL_TEAM_KS=0`): **`121.63 tok/s`** (`code 119.3 / f100 133.9`, `math 169.6`, `prose 75.9`, `P2048 1,815.5`, `P4096 1,749.5`, **exact same SHAs as `off`/Wave-1C**).
  - `bal_no_bf16f` (`B70_MUSE_DF2_BF16_FAST=0`): `114.09 tok/s` (same SHAs as `on`, so `bf16_fast` gained **`+0.68 tok/s`**).
  - The shift is isolated to `p32` `pair32-k2` (`KP=2`) rounding. Wave-1E will evaluate keeping `p32` on `KP=1` while retaining `pair32-k2` for `p256` Speed (`151.45 tok/s`, `2,707.5 P2048`).
- **Lossless Oracle & Safety Checks:**
  - `Plain LL` (`3/3`) and `DF2 LL` (`spec=3`, `3/3`) match Wave-1A golden oracle SHA-256 exactly (`6c48b26035f1`, `99a6573e921d`, `8696824e2324`).
  - `>512`-token Lossless chunk check (`P600_LL`): default `7db7e7babfdc` == `B70_PREFILL_CHUNK=256` `7db7e7babfdc` (exact match).
  - Live `O mode` round-trip: `init=9f9e10d08d93 → m1=9f9e10d08d93 → m0a=9f9e10d08d93 → m2=016fa6ebf304 → m0b=9f9e10d08d93` (exact match, `faults=0`).
  - Coherence: Speed answered `17 * 23` → **`391`**.

## Standalone Card-0 Test & Audits

- `arcane/tests/test_muse_1x_w1d_gpu.cpp`:
  - Full suite (`task-776`): **`GPU_MUSE_W1D PASS checks=2465 failures=0`**, `400` kernels / `0` spills / `0` private / `0` thread_buffer, `TOTAL_NEW_GPU_FAULTS=0`.
  - Post-audit `PICK` re-verify (`task-852` / `task-860`): `bf16`, `qkv3` (`ks=8`, `1.07–1.115×`, `425 GB/s`), `topk` (`2.18×` submit `18.8→8.6 us`, `100%` bit-exact), `wo`, `gate_up`, `qkv_gate p32` all PASS; updated `Team::balanced` `KP=2` assertion → **`GPU_MUSE_W1D_PARTIAL PASS checks=705 failures=0`**.
  - Key `PICK` ABBA wins: `down p256 M=512` `pair32-k2 x 256` `968.6 us (1.375×, 140.5 TOPS)`, `qkv_gate p256 M=512` `pair32-k2 x 256` `380.6 us (1.511×, 155.9 TOPS)`, `gate_up p256 M=512` `team 512` `1,396.2 us (1.153×, 195.0 TOPS)`, `wo p256 M=512` `pair32 x 256` `199.2 us (1.167×, 140.1 TOPS)`, `conv_proj M=16 ks=4 parts=2` `459.0 us (1.268×, 482.6 GB/s)` / `M=4 ks=26` `465.1 us (1.208×)`, `selector ks=16 parts=2` `171.5–182.9 us (1.34–1.40×)`.
- **Dual Read-Only Audits:**
  - **Carbon Pro (`d3b64683`):** `GO (0 P0, 0 P1, 3 P2, 4 P3)` — all folded.
  - **Codex Astra 6.3 `xhigh` cumulative sweep (Waves 1B+1C+1D):** `FIX-FIRST (0 P0, 2 P1, 5 P2, 3 P3)` — all P0/P1/P2 code fixes folded (`reuse_bf16()` refusal guard, `try/catch` in `ProfFlush` destructor, `n_kv_heads > n_heads` overflow guard, pre-cast `df2_topk` bounds check, `reference()` OOB fix + B70 identity + `_PARTIAL` marker in test).

## Fresh `B70_PROF=1` Profile (`Wave-1D`, Speed)

- `df2_conv_proj`: `2.088 →` **`0.769 ms/step` (`2.72×`, `-1.32 ms/step`!)**
- `df2_selector`: `0.077 →` **`0.014 ms/step` (`5.50×`!)**
- `df2_qkv`: `0.457 →` **`0.387 ms/step` (`1.18×`!)**
- `df2_topk`: `0.145 →` **`0.112 ms/step`** (`M=3`: `0.072→0.041 ms`, `1.76×`!)
- `df2_draft`: `8.345 →` **`6.902 ms/step`** (`df2_host_submit 8.311→4.949 ms`, `wait 0.006→1.926 ms` — `sycl::buffer` stall eliminated!).
- `prof_spd_g64`: `149.69 →` **`166.46 tok/s` (`+11.2%`!)**; `prof_spd_g256`: `117.90 →` **`124.15 tok/s` (`+5.3%`!)**.
- `P2048` (`4 × 512`, `186.70 ms/chunk`, **`746.8 ms` total vs `903.2 ms`**): `gate_up 332→303 ms`, `down 268→202 ms (1.33×)`, `qkv_gate 110→75 ms (1.46×)`, `attention 77→54 ms (1.43×)`, **`post_norm_add = 44.2 ms (5.92%)`**.
- **Top Wave-1E Target:** **`post_norm_add` (`2.30 ms/step` = `5.50%` decode `g256`, `2.73 ms/step` `M=3`, `44.2 ms` `P2048`!)** + `p32` `KP=1` Balanced trajectory fix. *(Note: `df2_attn` shows `10.41 ms × 7 = 72.8 ms` in `g64` vs `1.79 ms × 44 = 78.9 ms` in `g256` vs `0.375 ms/step` at `M=3`, pointing to a `~62 ms` one-time cold-start cost rather than steady-state latency.)*

## Env Controls

- `B70_PREFILL_CHUNK` (default `512` Bal/Spd int8, `256` Lossless)
- `B70_MUSE_PREFILL_TEAM_KS=auto|1|0`
- `B70_MUSE_DF2_BF16_FAST=auto|1|0`
- `B70_MUSE_DF2_QKV3=auto|1|0`
- `B70_MUSE_DF2_TOPK_USM=auto|1|0`
