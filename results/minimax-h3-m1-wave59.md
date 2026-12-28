# Wave-59 — MiniMax-H3 M1 Foundation, `xe2_video_ops.hpp` G3 Graduation & `256-GRF` `M=19,348` Win

- **Date:** 2026-12-28
- **models:** `opus=W59 kimi=W59 astra=W59 carbon=W59`
- **playbook:** `no-change(reused WideBf16Alias, grf_size<128>, disjoint TUs, 256-GRF OpenCL C opt-in)`
- **Device:** Card 4 (`0000:a3:00.0`, Intel Arc Pro B70, BMG-G31), `icpx 2026.1` / `ocloc 26.44.40734.8`, canonical `build.sh:132` IEEE-754 flags, `-Wall -Wextra -Werror`, **`TOTAL_NEW_GPU_FAULTS=0`**

## What Landed
1. **G3 Graduation of `arcane/include/kernels/video/xe2_video_ops.hpp` (`@status: stable`, consumers: `ltx25`, `minimax_h3`):**
   - Padded `BidirAttnKernel` odd-`M` work-group local size (`M_q=19,348 -> 2,424` blocks, barrier-safe verified by Astra 6.3).
   - Updated `arcane/include/kernels/video/video_ops_v0_g0_manifest.json` (`"status": "stable"`, `consumers: ["ltx25", "minimax_h3"]`, added `minimax_h3_dit_block_10_tensor` oracle binding).
2. **Track A — Disjoint MiniMax-H3 DiT TU (Opus 5.6 + Astra 6.3 audited, all P1/P2 fixed):**
   - `arcane/src/models/minimax_h3_types.hpp`, `minimax_h3_dit.hpp`, `minimax_h3_dit_tu.cpp` (`22` kernels, `0/0/0` spills/priv/tb).
   - Full `pread`-only bounded streaming, `AdalnLerpProjF32Kernel` (`frac >= 1.0f` fix), `SwiGluKernel`, `SplitQkvKernel`, `MiniMaxH3BlockRunner` with `set_l0_gemm` A/B hook and `quarantined_` guard.
3. **Track B — Disjoint MiniMax-H3 Qwen3-VL 32B INT8 ConvRot TE TU (Kimi K3.2 Flash + Carbon Pro audited, all 3 P1s & top P2s fixed):**
   - `arcane/src/models/minimax_h3_te.hpp`, `minimax_h3_te_tu.cpp` (`17` kernels, `0/0/0` spills/priv/tb).
   - Closed-form ConvRot `R_256 = A4^(⊗4)/16` (`Fwht4Stage256Kernel`), `DequantI8ScaleToBf16Kernel`, `CausalGqaAttn128Kernel` (explicit `j == 0` branch), `EmbedLookupBf16Kernel`, `TeSwiGluMulKernel`, `AddResidualBf16Kernel`.
   - Carbon Pro fixes: required non-null matching `AsyncErrorLatch` on queue factory & encoder ctor; per-copy `wait_and_throw()` on RoPE H2D staging to eliminate synchronous exception UAF; F32 `weight_scale` finiteness/non-negativity validation during streaming upload; `"format": "int8_tensorwise"` check in `check_comfy_quant` (verified against real checkpoint); checked arithmetic (`te_checked_add`/`mul`); `ranges_overlap` check on `dev_out`.
   - Real `text_encoder/config.json` confirmed exact match (`rms_norm_eps=1e-6`, `rope_theta=5000000`, `hidden=5120`, `intermediate=25600`, `heads=64`, `kv_heads=8`, `head_dim=128`, `vocab=151936`).
4. **Tests & CI:**
   - `arcane/tests/test_minimax_h3_m1_cpu.cpp` (ASan/UBSan `-Wall -Wextra -Werror`: **`16/16 PASS`**, includes `int8_t(-128)` and `+Inf` scale checks).
   - `arcane/tests/test_minimax_h3_m1_gpu.cpp` (`5` kernels, `0/0/0` spills/priv/tb, fail-closed BDF gate before context/allocation).
   - `.github/workflows/repository-hygiene.yml` (Wave-59B CPU + `env-check` step).

## Verification Summary (Card 4 `0000:a3:00.0`, `TOTAL_NEW_GPU_FAULTS=0`)

| Gate | Result | Key Metrics |
|---|---|---|
| `test_minimax_h3_m1_cpu` (ASan/UBSan) | **16/16 PASS** | `orth_err=0.000000`, `fwht4 max_abs=1e-6`, 2L `rel_l2=0.005740` |
| LTX 2.5 CPU regressions | **PASS** | `e2e 243/243`, `dit 472/472`, `model 493/493` |
| Blueprint gates | **PASS** | `g0-validate ok`, `env-check` `86/0` strict & `4/0` strict-none, `check-doc-links` `0` broken |
| `.ze_info` (all 5 ELFs) | **PASS** | `dit_tu=22`, `te_tu=17`, `te_gpu=5`, `dit_gpu=1`, `ltx_prof=19` — ALL `0/0/0` spills/priv/tb, `NO_SPILL_LINES` |
| `test_ltx25_dit_prof_gpu` (LTX regression) | **9/9 PASS** | `StageA(Vnni16)=1,711.67 ms`, `StageB(Vnni16)=1,781.86 ms` |
| `test_minimax_h3_m1_gpu --mode synthetic` | **14/14 PASS** | `fwht4=0`, `dequant=0`, `causal_gqa=5.26e-10`, `swiglu=0`, odd-`M` `BidirAttn<=9.51e-5`, 2L TE `rel_l2=0.005025<0.01`, exact SHA-256, `VmHWM=194.0 MiB`, `freed=115.2%` |
| `test_minimax_h3_m1_gpu --mode live-te` (50L Qwen3-VL 32B INT8 ConvRot) | **6/6 PASS** | `26.52 GB` VRAM planned, `655,360` elems (`128×5120`), exact repeat SHA-256 `ed949b2c...`, `nan_inf=0`, **`VmHWM=183.6 MiB`**, **`99.65%` VRAM freed** |
| Real DiT Block 0 (`M=19,348`, `38G` checkpoint) | **PASS** | `synth rel_l2=9.90e-5`; **ESIMD `570.66 ms` vs `256-GRF` OpenCL C `525.73 ms` (`-44.93 ms/block`, `-7.87%`, `1.085×`, `ab_diffs=0`, `ab_rel_l2=0`)**, `l0_launches=3`, `freed=99.97%`, `VmHWM=978.4 MiB` |

## Key Micro-Arch Finding (`256-GRF` Win at `M=19,348`)
Unlike LTX 2.5 (where moderate `M=304..1216` favored `128-GRF` ESIMD by ~1%), on MiniMax-H3's full packed sequence **`M = 19,348`**, `256-GRF` OpenCL C (`qkv`, `fc1`, `fc2` — 3 of 4 GEMMs) beat `128-GRF` ESIMD by **`-44.93 ms/block` (`570.66 → 525.73 ms`, `1.085×` faster)** with **`0` diffs (`rel_l2 = 0`)** over all `104,014,848` BF16 elements (`sha256=1905af62...`). Over 50 blocks × 50 NFE (`2,500` block calls), that is **`~112.3 s` single-card equivalent saved per clip** before even moving `out_proj` (`Vnni16`) onto `256-GRF`.

## Downloads Complete (`minimax-h3-dl`, `rc1=0 rc2=0`)
- `minimax-h3-comfy/` (`68G`): pruned BF16 DiT (`38G`), INT8 ConvRot Qwen3-VL 32B TE (`26G`), FP16 Video VAE (`4.9G`)
- `minimax-h3/` (`11G`): FP32 Video VAE (`3` shards, `10.4G`), Audio VAE (`605M`), `text_encoder/config.json`, `tokenizer/*`, `processor/*`, `scheduler/*`, `audio_scheduler/*`

## Next — Wave-60 (MiniMax-H3 M2/M3)
Wire the full 50+2 single-stream DiT across `2×/4×/6× B70` (defaulting `256-GRF` OpenCL C ON for `M=19,348`), port FP32 Video VAE + Audio VAE + `arcane_minimax_h3` CLI, verify 50-NFE lossless parity, and beat the legacy `396.625 s/clip` `8`-clip duet baseline.
