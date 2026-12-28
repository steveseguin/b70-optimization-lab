# Wave-60B — MiniMax-H3 Production CLI, `3.63×` FP32 Video VAE, `1.791×` DiT Block-0 & `6× B70` Full 50-NFE E2E

- Date: 2026-12-28 (UTC)
- Host: `steve-TURIND8-2L2T` (`6× Intel Arc Pro B70`, `192 GiB` VRAM, `15 GiB` host RAM; Cards 0 & 3 at `275 W`, Cards 1, 2, 4, 5 at `230 W`)
- Toolchain: staged NEO `26.44` (`ocloc 26.44.40734.8`), canonical IEEE-754 flags (`-fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Wno-overriding-option -Wall -Wextra -Werror`)
- models: opus=W60B kimi=W60B astra=W60B carbon=W60B
- playbook: no-change(reused disjoint TUs, 256-GRF OpenCL C FA2/GEMM, ESIMD 12x64 FP32 SGEMM with denormals preserved, AsyncErrorLatch quarantine)

## Summary

Wave-60B delivers the complete native **`arcane_minimax_h3`** binary (`49/49` kernels, **`0/0/0`** spills/private/thread-buffer, zero edits to `b70_engine` or the 8 LLM TUs), accelerates both DiT Block-0 (`1.791×` vs ESIMD) and strict-FP32 Video VAE (`3.63×` vs Wave-60A), passes `2× B70` bit-exact 5-artifact repeat parity (including MP4), and completes a full `6× B70` `50`-NFE 3-clip `--duet` run at **`312.70 s/clip`** with **`TOTAL_NEW_GPU_FAULTS=0`** (`dmesg 40 → 40`).

### What Landed

1. **Track A — `256-GRF` FA2 & Wide-WG `0-ULP` GEMM (`Kimi K3.1 Pro`, audited by `Codex Astra 6.3`):**
   - `arcane/include/kernels/video/xe2_bf16_fa2_hd128_256grf.{cl,spv.hpp}` (`32,008 B` SPIR-V, `0` spills): K32 transposed reads, V 2-col reads, split full/tail loop, vectorized softmax exp (`163.77 → 138.04 ms`, **`1.1864×`**, `77.75 TF/s` on random BF16 data). Added `M_q/M_k/heads <= 0` guard, `k0 <= M_k - 96` full-block check, and `.even`/`.odd` comment fix.
   - `arcane/include/kernels/video/xe2_video_l0_gemm.hpp`: `wide_wg = M >= 4096 && tiles(N, sg_n) >= 8` selects `wg=1×8, swz=0` (`0-ULP`, `fc2 1.1362×`, `out 1.0546×`, `fc1 1.0429×`, `qkv 1.0370×`; LTX 2.5 shapes `M=1216, 304` untouched).
2. **Track B — ESIMD FP32 Video VAE (`Claude Opus 5.6`, audited by `Carbon Pro` `0/1/4` + `Codex Astra 6.3`):**
   - `arcane/src/models/minimax_h3_video_vae_tu.cpp` (`9` kernels, `0/0/0`): `SgemmTileKernel` (`12×64`, 8 MiB L2 band, `mad` FMA, denormals preserved), `FlashAttnTileKernel` (`8×16`, `HD=64`, `native_exp2` documented; `rel_l2=2.4e-6` vs scalar FP32, closer to FP64 than old kernel), and 64B weight-offset padding (`post_quant_conv` `600` floats previously shifted subsequent tensors 32B off).
   - Fixed all audit items: `flash_attn_tile_ok`, mandatory non-null pointer checks before fallback dispatch, widened `checked_mul_u64` fallback grids, `n0 + c * 16 >= n` epilogue guard, `checked_add_u64` padding.
3. **Track C — CLI, Build, Release, HTTP & Catalog (`Kimi K3.2 Flash`, audited by `Carbon Pro` `0/4/12`):**
   - Created `arcane/tools/arcane_minimax_h3.cpp` & `arcane/tests/test_minimax_h3_cli_http.py`.
   - Wired into `arcane/scripts/{build.sh,build_dev.sh,build_windows.ps1,make-release.sh}` (including `smoke-test.sh` `check_bins` + `env -i --help`, `manifest.json`, and zero-oneAPI `ldd -r` verification), `cli/b70_cli/{catalog,main}.py` (`b70 video --model minimax-h3`), `arcane/serve/universal_server.py` (`POST /v1/videos/generations`), and `.github/workflows/repository-hygiene.yml`.
   - Fixed all 4 P1s (including missing `l0_fa2s.back().init(queues[i])`, redundant 50× `set_clip()`, server model-dir guard, `build_windows.ps1` throw) and stale `--duet` description / `W×H` stderr print.

## Live GPU Benchmarks (`TOTAL_NEW_GPU_FAULTS=0`, `dmesg 40 → 40`)

- **Binary:** `arcane/build/arcane_minimax_h3` (`49/49` images/kernels, `0/0/0` spills/priv/tb; benchmarked SHA-256 `885cc5d1...9f6cf9`, post-nit relink SHA-256 `7de9b830...89720`, comment/help/stderr print only).

### 1. Card-4 Real Block-0 All-`RowMajor` A/B (`M=19,348`)

| Path | Median (ms) | Range (ms) | Repeat | NaN | `rel_l2` vs ESIMD | Speedup |
|---|---:|---|---:|---:|---:|---:|
| ESIMD GEMM + ESIMD attn | 558.98 | [554.61, 563.34] | 1 | 0 | 0 | 1.000× |
| L0 GEMM (`4×RM`) + ESIMD attn | 504.01 | [499.45, 508.56] | 1 | 0 | `0.000000e+00` (`hash_eq=1`) | 1.109× |
| **L0 GEMM (`4×RM`) + L0 FA2 (`256-GRF`)** | **312.17** | [306.25, 318.09] | 1 | 0 | `1.178181e-03` | **1.791×** |

*(Bit-identical output hash `f616908a9ba481cb` to Wave-60A `339.23 ms`.)*

### 2. Card-4 Real FP32 VAEs

- **Audio VAE `[2,32,207] → [2,1,165600]`:** `load=134.5 ms`, **`dec=678.5 ms`**, `repeat=1`, `nan=0`, `dev_mib=365.3`, `vram_freed=82.59%`.
- **Video VAE 1-tile `[1,24,7,16,16] → [1,3,28,256,256]`:** `load=1,841.0 ms`, **`dec=673.7 ms`** (**`3.63×`** vs Wave-60A `2,446.1 ms`, 105 tiles projected `1×=70.7 s`, `2×=35.7 s`, `6×=12.1 s`), `repeat=1`, `nan=0`, `dev_gib=9.37`, `vram_freed=99.98%`.

### 3. `2× B70` E2E Repeat Parity (`--steps 2`, `960×544×124f`, Real 50L TE + 50B DiT + FP32 VAEs + MP4)

- Cards: `0000:03:00.0,0000:23:00.0` (`split=25`), `46` tokens, `seed=42`.
- **`ALL_5_SHA256_EQUAL: True`** (`video_latents`, `audio_latents`, `rgb24`, `wav`, `mp4`), `ffprobe`: `h264 960×544 24/1 124 frames`, `aac 32000 Hz stereo 163 frames`.
- `r1 / r2`: `load=15,875.5 ms` (`te=4,888.4`, `dit=7,132.9`, `vae=3,854.1`), `te=549.9 ms`, **`dit=31,948.2 / 32,135.9 ms`** (`15.97 s/NFE`), **`vvae=38,269.2 / 38,444.0 ms`**, `avae=692.6 / 693.6 ms`, `mux=1,382.7 ms`, `total=89,683.9 / 90,073.0 ms`, `VmHWM=2,050.0 MiB`, `vram_freed=99.660%`, `l0_launches=500`, `NEW_FAULTS=0`.

### 4. `6× B70` Full `50`-NFE `--duet` (3 Clips, `960×544×124f`, Strict FP32 VAE)

- All 6 cards in 3 concurrent 2-card pairs (`split=25`), seeds `[42, 43, 44]`, `46` tokens.
- **`OK: True`**, all 3 MP4s verified valid by `ffprobe` (`h264 960×544 24/1 124 frames`, `aac 32000 Hz stereo 163 frames`).
- `load=37,399.5 ms` (`te=4,906.8`, `dit=20,040.2`, `vae=12,452.5`), `te=1,644.1 ms`, `dit=839,416.7 ms` (per-pair `[803.8 s, 816.4 s, 839.4 s]`; Pair 2 has two `230 W` cards), `vvae=51,138.2 ms` (`17.05 s/clip`), `avae=2,128.3 ms` (`0.71 s/clip` overlapped), `mux=4,615.2 ms`, **`total=938,097.4 ms` (`312.699 s/clip`)**, `VmHWM=2,226.0 MiB`, `vram_freed=99.658%`, `l0_launches=37,500`, `NEW_FAULTS=0`.

## Honest Comparison vs Legacy (`experiments/minimax-h3-b70/README.md`)

| Metric | Legacy PyTorch/ComfyUI | Arcane Wave-60B | Comparison |
|---|---:|---:|---|
| `2× B70` sequential DiT (50 NFE) | `800.8 s` | `803.8 s` (Pair 0 real 50 NFE; `798.7 s` from 2-step) | Tie (`~1.00×`) |
| `2× B70` strict-FP32 Video VAE | `41.1 s/clip` (persistent) | **`38.27 s/clip`** (fresh run) | **`1.074×` faster** |
| End-to-end throughput (`s/clip`) | `396.625 s/clip` (`2×` staggered duet) | **`312.699 s/clip`** (`6×`, 3 concurrent 2-card pairs) | **`1.268×` faster** *(6 cards vs 2 cards)* |

*Note:* Legacy achieved `396.625 s/clip` on `2× B70` by staggering two processes across Stage 0 / Stage 1 so both cards stayed busy 100% of the time. Arcane Wave-60B runs `3` concurrent 2-card pairs sequentially inside each pair; adding intra-pair Stage-0/Stage-1 ping-pong overlap is the clear follow-up lever (`~390–410 s/clip` on `2×`, `~135–155 s/clip` on `6×`).

## Gates & Verification

- ASan/UBSan CPU: `m1 16/16`, `dit_m2 40/40`, `vae 931/931` (`33` expected throws) — PASS.
- Python CLI/HTTP: `test_minimax_h3_cli_http.py` `17/17 OK`, `test_ltx25_cli_http.py` `20/20 OK`.
- `arcane_kernel_gate.py env-check --strict-allowlist`: `ok=true` (`88` scanned, `0` violations, `0` stale).
- `tools/check-doc-links.py`: `0` new broken links across 465 documents.
- `arcane/build/arcane_minimax_h3`: `.ze_info` `49/49`, `0/0/0` spills/priv/tb.
