# Muse Glimmer 1.5 30B — Wave-1C (`1× Intel Arc Pro B70`, `muse_tu.o` ONLY)

- **Date:** 2026-12-25 (UTC)
- **Host / Card:** `steve-b70s`, `1× Intel Arc Pro B70` (`0000:43:00.0`, BMG-G31, 32 GiB VRAM, card 0)
- **Binary SHA-256:** `77136cd8045bd11fff9209d15f564fabfe80a911aeebd782285b82b0cda8469d` (dual-installed `arcane/build/b70_engine` + `~/.local/bin/b70_engine`)
- **ZeInfo (`vs Wave-1B`):** `62` images, `5416` kernels (`+9`), `spills=19`, **`new_or_changed=[]`**, **`0` new spills**, **`0 B` extra VRAM (`16.09 GiB`)**, **`TOTAL_NEW_GPU_FAULTS=0`**
- **TU Isolation:** `muse_tu.o` only (`muse_glimmer_{fa2_128,gqa16_decode,graph,tree,dflash}.hpp` + `test_muse_1x_w1c_attn_gpu.cpp`; zero `arcane/include/**` or `deepseek41_*` edits)

## Summary of Wins

| Mode | Metric | `=0` (Wave-1B) | Wave-1C Default | Delta | vs Wave-1A |
|---|---|---:|---:|---:|---:|
| Plain Lossless (`0-ULP`) | Mean Decode | `32.35 tok/s` | **`33.74 tok/s`** | **`+4.2%`** | **`+4.2%`** |
| DF2 Lossless (`spec=3`, `0-ULP`) | Mean Decode | `55.13 tok/s` | **`56.54 tok/s`** | **`+2.6%`** (`code +3.6%, f100 +6.7%`) | **`+2.6%`** |
| DF2 Balanced (`auto k=6..15`) | Mean Decode | `113.47 tok/s` | **`120.73 tok/s`** | **`+6.4%`** (`code +15.4%, math f100 257.5`) | **`+33.3%`** (`90.6 → 120.7`) |
| DF2 Balanced | `P2048` / `P4096` | `1,457.6` / `1,331.9` | **`1,743.5`** / **`1,675.9`** | **`+19.6%`** / **`+25.8%`** | **`2.52×`** / **`2.53×`** |
| DF2 Speed (`auto k=15`) | Mean Decode | `139.24 tok/s` | **`140.38 tok/s`** | **`+0.8%`** (`code +7.2%, math f100 322.0`) | **`+17.2%`** (`119.8 → 140.4`) |
| DF2 Speed | `P2048` / `P4096` | `1,751.2` / `1,564.3` | **`2,253.4`** / **`2,181.3`** | **`+28.7%`** / **`+39.4%`** | **`2.54×`** / **`2.60×`** |

- **Lossless Oracle Parity:** `Plain LL` (`3/3`) and `DF2 LL` (`3/3`) match Wave-1A golden oracle SHA-256 exactly (`6c48b26035f1`, `99a6573e921d`, `8696824e2324`).
- **Live `O mode` Round-Trip:** `init_0 (9f9e10d08d93) → 1 → 0 (9f9e10d08d93) → 2 (badbe3d04ceb) → 0 (9f9e10d08d93)` exact match, `faults=0`.
- **Coherence:** Speed mode answered `What is 17 * 23?` → **`391`**.

## Standalone Card-0 Test & Audits

- `arcane/tests/test_muse_1x_w1c_attn_gpu.cpp`:
  - Full suite (`task-553`): **`GPU_MUSE_W1C PASS checks=67370 failures=0`**, `TOTAL_NEW_GPU_FAULTS=0`.
  - Final aligned `std::memcpy` re-verify (`task-559`): **`GPU_MUSE_W1C PASS checks=63496 failures=0`**, **`3,888 / 3,888` bit-exact (`0-ULP`) decode parity** (FP16 & Q8, linear & tree).
  - **FA2 Prefill (`hwg8-bk16-grf128`, `0` spills):** `P2048 swa=2048`: `40.39 → 8.99 ms/52L` (**`4.49×`, `24.87 TFLOP/s`**). *(Caught `GRF=256 IN_FLIGHT=8` spilling `3.6–4.9 KB` and running slower at `13.8 ms`; switched default to `H_WG=8, BK=16, GRF=128`.)*
  - **GQA16 Decode/Tree (`0` spills):** `M=4 pos=220 tree` `2.47 → 1.58 (0-ULP) / 0.87 ms (wide, 2.85×)`; `M=16 pos=220 lin` `4.35 → 1.86 (0-ULP) / 1.64 ms (2.64×)`; `M=16 pos=220 tree` `2.60 → 1.81 / 1.63 ms (1.59×)`; `M=3 pos=2048 tree` `4.40 → 3.76 / 2.81 ms (1.57×)`; `M=16 pos=2048 tree` `15.69 → 14.55 / 12.05 ms (1.30×)`.
- **Dual Read-Only Audits:**
  - **Carbon Pro (`838bb544`):** `GO (0 P0, 0 P1, 1 P2, 7 P3)` — all folded.
  - **Codex Astra 6.3 `high`:** `FIX-FIRST (0 P0, 2 P1, 4 P2, 2 P3)` — all folded (`std::memcpy + __builtin_assume_aligned`, `int64_t` split bounds, case-insensitive `parse_auto_switch`, extracted dispatch policy predicates, `df2_conv_proj` dedup, `ProfFlush` RAII closing outer `df2_draft` barrier before folding marks, hardened FA2 test gates).

## Fresh `B70_PROF=1` Profile (`Wave-1C`, Speed)

- Target `attention` collapsed:
  - Decode (`code gen=64`): `15.114 →` **`2.450 ms/step` (`6.17×`!)**
  - Prefill (`P2048`): `43.545 →` **`9.680 ms/chunk` (`4.50×`!)**
- **Exact `df2_draft` Sub-Buckets (Wave-1D Targets!):**
  - `code gen=64` (`wall=55.98 ms/step`, `df2_draft=21.63 ms`, **`df2_host_submit=21.60 ms / df2_host_wait=0.006 ms`**):
    - **`#1 df2_attn = 8.982 ms (16.05%, 1,796 us/L)`** vs `0.358 ms` at `M=3` (`25×` explosion!)
    - **`#2 df2_conv_proj = 8.116 ms (14.50%, 738 us/lnch)`** vs `0.769 ms` at `M=3` (`10.6×` explosion!)
    - `df2_ffn = 2.168 ms`, `df2_head = 1.316 ms`, `df2_qkv = 0.454 ms`, `df2_wo = 0.220 ms`, `df2_topk = 0.121 ms`, `df2_lattice = 0.089 ms`, `df2_selector = 0.052 ms`.
  - `code gen=256` (`wall=43.14 ms/step`, `df2_draft=8.35 ms`): `df2_ffn 2.21 ms`, **`df2_conv_proj 2.09 ms`**, **`df2_attn 1.61 ms`**, `df2_head 1.34 ms`.
  - `P2048` (`112.90 ms/chunk`): `gate_up 41.53 ms (36.8%)`, `down 33.52 ms (29.7%)`, `qkv_gate 13.78 ms (12.2%)`, `attention 9.68 ms (8.6%)` → **`kPrefill 256 → 512`** targets `~2,900–3,300 tok/s`.

## Env Controls

- `B70_MUSE_FA2_128=auto|1|0` (default on in Balanced/Speed, off in Lossless, FP16 KV only)
- `B70_MUSE_GQA16_DECODE=auto|1|0` (default on; `0-ULP` Serial in Lossless, Wide single-pass in Balanced/Speed)
