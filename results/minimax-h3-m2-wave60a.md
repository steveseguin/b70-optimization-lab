# Wave-60A — MiniMax-H3 M2 Full DiT Pipeline, `256-GRF` OpenCL C FA2 (`HD=128`) & FP32 Video/Audio VAEs

- Date: 2026-12-28 (UTC)
- Host: `steve-TURIND8-2L2T` (`6× Intel Arc Pro B70`, `192 GiB` VRAM, `15 GiB` host RAM)
- Toolchain: staged NEO `26.44` (`ocloc 26.44.40734.8`), canonical `build.sh` IEEE-754 flags (`-fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Wno-overriding-option -Wall -Wextra -Werror`)
- models: opus=W60A kimi=W60A astra=W60A carbon=W60A
- playbook: no-change(reused disjoint TUs, grf_size<128> SPMD, 256-GRF OpenCL C 2D block-read contract, AsyncErrorLatch quarantine)

## Summary

Wave-60A delivers the full MiniMax-H3 M2 compute stack in 5 disjoint `.so` TUs — all `0/0/0` spills/private/thread-buffer — with zero edits to `b70_engine` or the 8 LLM TUs:

1. **Full 50+2 DiT Pipeline (`minimax_h3_{types,dit,dit_tu,pipeline,pipeline_tu}`):**
   - Fixed Wave-59 RoPE-96 pairing (`(i, i+48)` over leading 96 channels, `[96:128]` untouched).
   - Switched `MiniMaxH3RunnerOptions::layouts` default to all-`RowMajor` (`4× RowMajor` L0 GEMMs).
   - Added `condition_proj`, 2-block `token_refiner`, `final_layer` (`PrunedAdaLNOut` unfused F16 lerp `lo + (hi - lo) * frac`), dual `shift=12/3` 50-NFE Euler schedules, and host-staged `N`-card pipeline parallelism (`<= 64 MiB` chunks, never P2P).
   - Track A (Opus 5.6) audited by Codex Astra 6.3 (`1 P0 / 3 P1 / 3 P2` — all resolved).
2. **`256-GRF` OpenCL C FA2 `HD=128` (`xe2_bf16_fa2_hd128_256grf.{cl,spv.hpp}`, `xe2_video_l0_fa2.hpp`):**
   - Tuned `BQ_SG=8, NK=6 (BK=96), WG=16 SGs (local_x=256), FA2_PV_2PLANE=0` (`20,548 B` embedded SPIR-V, `1` kernel, `0/0/0` spills/priv/tb).
   - Fixed Astra P0 hook arg-order (`(tokens, heads, head_dim)`, rejects `head_dim != 128`).
   - Card-4 diag: `308.22 → 150.13 ms` (**`2.05×`, `71.5 TF/s`**, `rel_l2=0.002492–0.002611`).
3. **Strict-FP32 Video & Audio VAEs (`minimax_h3_video_vae.{hpp,tu.cpp}`, `minimax_h3_audio_vae.{hpp,tu.cpp}`):**
   - Exact upstream match (`585/585` Video decoder tensors, `914/914` Audio decoder tensors, `kaiser_sinc_filter1d` within `2.6e-8`).
   - Track B (Kimi K3.2 Flash) audited by Carbon Pro (`2 P0 / 4 P1 / P2s` — ALL fixed before live gate):
     - P0.1: added `z_dev` host-to-device staging before `PackLatentKernel` (initial pre-fix `live_vaes` faulted Card 4 once; after fix `NEW_VAES=0`).
     - P0.2: fixed RoPE `inv_freq` double-negation (`1.0f / std::pow(theta, +f * step)` matching `autoencoder_kl_minimax_h3.py:290`).
     - P1.3: bounded/chunked `snake_params_to_dev` and `weight_norm_to_dev`.
     - P1.4: entry `check_async()` + `quarantined_ = true` on catch in both runners.
     - P1.5: checked 64-bit integer math across `validate()`, volume/tensor ctors, `total_output_length()`, and dispatch sizing.
     - P1.6: uniform row-height / col-width validation in `video_vae_stitch_tiles`.
     - P2s: `SgemmKernel` `bs` SLM stride `16 → 17`, `NormKernel` SLM device-cap check, `AddScaledKernel` safe `0.0f` factor, `posix_fadvise` `n > 0`, `video_vae_split_tiles` `int64_t` + alignment check, `weight_norm_rows` `isfinite(g[i])`, fixed `:599` test tautology + added analytical RoPE `inv_freq` oracle, untiled decode test, `stitch_tiles` mismatch test, and video BF16 rejection test.

## Disjoint TU Builds & `.ze_info` Spill Audit

| Library | Kernels | Spills | Private | Thread Buffer | SHA-256 (prefix) |
|---|---:|---:|---:|---:|---|
| `libminimax_h3_dit_tu.so` | 22 | 0 | 0 | 0 | `1e8b3634ce74...` |
| `libminimax_h3_pipeline_tu.so` | 4 | 0 | 0 | 0 | `70303175547f...` |
| `libminimax_h3_te_tu.so` | 17 | 0 | 0 | 0 | `5298b45e3fd0...` |
| `libminimax_h3_video_vae_tu.so` | 7 | 0 | 0 | 0 | `f0c4a4e771d1...` |
| `libminimax_h3_audio_vae_tu.so` | 8 | 0 | 0 | 0 | `00bcb1cd57c3...` |

## Live GPU Benchmarks (`TOTAL_NEW_GPU_FAULTS=0` post-fix)

### 1. Card-4 Real Block-0 All-`RowMajor` A/B (`M=19,348`)

| Path | Median (ms) | Range (ms) | Repeat | NaN | `rel_l2` vs ESIMD | Speedup |
|---|---:|---|---:|---:|---:|---:|
| ESIMD GEMM + ESIMD attn | 560.11 | [565.39, 554.82] | 1 | 0 | 0 | 1.000× |
| L0 GEMM (`4×RM`) + ESIMD attn | 508.12 | [516.27, 499.97] | 1 | 0 | `0.000000e+00` (`hash_eq=1`) | 1.102× |
| **L0 GEMM (`4×RM`) + L0 FA2 (`256-GRF`)** | **339.23** | [346.64, 331.81] | 1 | 0 | `1.178181e-03` | **1.651×** |

### 2. Card-4 Real FP32 VAEs (post-fix, `NEW_VAES=0`)

- **Audio VAE `[2,32,207] → [2,1,165600]`:** `load=146.4 ms`, **`dec=678.6 ms`**, `repeat=1`, `nan=0`, `range=[-1.000, 1.000]`, `dev_mib=365.3`, `vram_freed=82.59%`.
- **Video VAE 1-tile `[1,24,7,16,16] → [1,3,28,256,256]`:** `load=1,899.8 ms`, **`dec=2,446.1 ms`**, `repeat=1`, `nan=0`, `range=[-4.259, 6.927]`, `dev_gib=9.37`, `vram_freed=99.99%`.
  - Projected 105 tiles: `1×=256.8 s`, **`2×=129.6 s`**, **`6×=44.0 s`** *(note: `2×` exceeds `100 s/clip`, flagged for FP32 Video VAE optimization in Wave-60B)*.

### 3. `2× B70` (Cards 0, 1, `split=25`) Real 50-Block + Refiner + `final_layer` (`M=19,330`, `NEW_2X_DIT=0`)

- Load: **`7.26 s`**, VRAM: `card0=22.65 GiB`, `card1=21.16 GiB`, `VmHWM=0.26 GiB`.
- Forward: `pass1=17.27 s`, **`pass2=17.29 s`** (`embed=14.6 ms`, `tr=38.4 ms`, `b0=8,208.5 ms`, `b1=9,018.5 ms`, `final=5.8 ms`).
- Parity & cleanup: `repeat_v=1`, `repeat_a=1`, `nan=0`, `freed_c0=99.68%`, `freed_c1=99.66%`.
- **Projected 50-NFE (`960×544`, `124f`, `24fps`, `32 kHz` stereo):**
  - `2× B70`: `864.3 s` DiT + `129.6 s` Video VAE + `0.7 s` Audio VAE ≈ `995 s`.
  - **`6× B70` (`3×` duet):** `288.1 s` DiT + `44.0 s` Video VAE + `0.2 s` Audio VAE ≈ **`332.3 s/clip`** (already beats legacy `396.625 s/clip` by `1.194×` before Wave-60B VAE optimization!).

## CPU & Policy Gates

- `test_minimax_h3_vae_cpu` (ASan/UBSan `-Werror`): **931 checks, 33 expected throws, 0.61s PASS**.
- `test_minimax_h3_dit_m2_cpu` (ASan/UBSan `-Werror`): **40/40 PASS**.
- `test_minimax_h3_m1_cpu` (ASan/UBSan `-Werror`): **16/16 PASS**.
- `arcane_kernel_gate.py env-check --strict-allowlist`: **ok=true** (`88` scanned, `0` violations, `0` stale).
- `arcane_kernel_gate.py env-check --no-allowlist` (11 Wave-60A files): **ok=true** (`0` violations).
- Privacy scan (15 files): **0 hits**.

## Next — Wave-60B

- `arcane_minimax_h3` standalone CLI (linking the 5 disjoint TUs; zero edits to `b70_engine`), `build.sh`/`build_dev.sh`/`build_windows.ps1`/`make-release.sh`, `b70 video` catalog/HTTP.
- Optimize FP32 Video VAE (`2×=129.6 s`, `6×=44.0 s` → target `<30 s` `2×` / `<15 s` `6×`) and investigate Card-1 vs Card-0 `b1=9,018.5 ms` vs `b0=8,208.5 ms` balance (`split=26` or clock check).
- Run live `2× B70` 50-NFE parity and `6× B70` benchmark beating `396.625 s/clip`.
