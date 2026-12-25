# Muse-1x Wave-1G — `0-ULP` DFlash-2 Fusions & Cumulative Audit Hardening (`steve-b70s`)

- **Engine:** `b70_engine` `5aa5d13e94ccc31724cf50d9754f0ba24125695282f4a6ae79646a90ec2dda87` (dual-installed `arcane/build/b70_engine` + `~/.local/bin/b70_engine`, 7/8 TUs reused, strictly `muse_tu.o`).
- **`.ze_info`:** `images=62`, `kernels=5460 (+10)`, `spills=19 (+0)`, `new_or_changed=[]`, `0 B` extra weight VRAM (`16.19 GiB` DF2 / `14.37 GiB` Plain).
- **Controls:** `B70_MUSE_DF2_COMMIT_FUSE=auto|0`, `B70_MUSE_DF2_CONV_FUSE=auto|0`, `B70_MUSE_DF2_QK_FUSE=auto|0` (all default ON, `0-ULP`); `B70_MUSE_P32_DIRECT_FF=1` (opt-in default OFF — standalone `0.936–0.947×`).

## Changes (strictly `muse_tu.o`)
- **Wave-1G (`muse_glimmer_df2_fast.hpp`, `muse_glimmer_dflash.hpp`, `muse_glimmer_int8_fast.hpp`, `muse_glimmer_graph.hpp`):**
  1. Fused `df2_commit`: `RmsNormQuant` + batched `try_project4/4/2` + `Df2CommitKvPrep5Kernel` (`1.14–1.58×` cold DRAM, `1.80×` live `B70_PROF`).
  2. Fused `Df2ConvResidualNormKernel<SkipRow0Norm>` + `Df2ConvQuantKernel<MO>` (`2.22–2.27×` / `1.28–1.37×` cold DRAM, `1.25×` live `B70_PROF`).
  3. Fused `Df2QkNormRopeKernel` (`1.78–1.89×` cold DRAM, `1.39×` live `B70_PROF`).
  4. Opt-in `B70_MUSE_P32_DIRECT_FF` (default OFF).
- **Audit Hardening (Carbon Pro `86eebb5a` `GO 0/0/1/6` + Codex Astra 6.3 `xhigh` cumulative W1E+1F+1G `task-1382` `0/1/5/2`):**
  - `muse_glimmer_graph.hpp`: reject `set_quality_mode` when `pos_ != 0` (`@@ERR bad_option` live verified); invalidate `bf16x2_scratch(queue, E).use.int8 = {}` inside `#ifndef B70_XE_LPG` after `direct_ff`.
  - `muse_glimmer_int8_fast.hpp`: `project2_ok`/`try_project2` refuse mixed 32-alignment under `Team::balanced && Mode::p256 && M >= 129 && K >= 6656`; `quant_row` uses explicit `esx::fma<float, 1>` matching `PART`; `Wire::write` guards `!live` pointer arithmetic.
  - `muse_glimmer_dflash.hpp`: pass `same_input=false` to `project4_ok` pre-check and pass `int8_.team` to `project2_ok`.
  - `muse_glimmer_gqa16_decode.hpp`: hoisted-`k` `bad_v` masked nonfinite-V fallback on `!whole` tiles in `EsimdGqa16SplitK` (production `<16, 1, 2, 1>` `0` spills / `0` priv / `tb=False`).
  - `test_muse_1x_w1{f,g}_gpu.cpp`: added mixed-32-alignment, `+1`/`-1` P32 cancellation, and masked-`Inf` future-`V` tests; fixed pointer UB, `--only drafter` missing-file error, and `TensorInfo` validation.

## Live Card-0 ABBA (`TOTAL_NEW_GPU_FAULTS=0`)
| Cell | OFF | ON | Delta | SHA Parity |
|---|---|---|---|---|
| Plain LL (`--spec 0`) | — | **36.173 tok/s** (`P2048 705.57` / `P4096 676.34`) | — | `3/3` golden oracle |
| DF2 LL (`--spec 3`) | 58.295 tok/s | 58.209 tok/s | `-0.1%` (noise) | `3/3` golden oracle |
| DF2 Balanced | 130.273 tok/s | **131.194 tok/s** (`f100 175.7`, `P2048 1893.63`) | **`+0.71%`** | Exact `0-ULP` vs OFF & W1F |
| DF2 Speed | 162.277 tok/s | **163.783 tok/s** (`f100 196.5`, `P2048 2776.72`) | **`+0.93%`** | Exact `0-ULP` vs OFF & W1F |
| `pos=2048 gen=128` Speed | 247.649 tok/s | **247.985 tok/s** (`PF 2750.2`) | `+0.14%` | Exact `0-ULP` (`f499f672e1f7`) |

- **`B70_PROF=1` (`df2_spd g256`, `44` steps, `255` tok, `5.80 tok/step`):** `df2_commit` **`0.633→0.351 ms/step` (`1.80×`)**, `df2_conv_proj` **`0.794→0.633 ms/step` (`1.25×`)**, `df2_qkv` **`0.389→0.279 ms/step` (`1.39×`)**, `df2_draft` `6.892→6.658 ms/step`, `wall` **`37.878→37.496 ms/step` (`6.536→6.470 ms/tok`)**.
- **Safety checks:** `O mode 1→0→2→0` PASS (`feee0474631c`), mid-sequence `pos_>0` `O mode 1` PASS (`@@ERR bad_option`), `17*23=391` PASS, `DMESG_FAULTS=0`.
