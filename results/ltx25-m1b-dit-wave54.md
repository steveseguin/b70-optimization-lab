# Wave-54 — LTX 2.5 Milestone 1B: Shared Xe2 Video Ops + 84-Tensor `BasicAVTransformerBlock` + Full Live 5-File / Gemma-4 12B / Block-0 Gates

`models: opus=W54 kimi=W54 astra=W54 carbon=W54`
`playbook: updated(playbook/PATTERNS.md)`
`TOTAL_NEW_GPU_FAULTS=0` (`journal_boot_lines=83263`, `today_lines=4`, `0` faults)

Structured receipt: [`results/ltx25-m1b-dit-wave54.json`](ltx25-m1b-dit-wave54.json).

## Summary
Wave-54 builds Arcane's reusable Xe2 video/DiT kernel library ([`arcane/include/kernels/video/xe2_video_ops.hpp`](../arcane/include/kernels/video/xe2_video_ops.hpp), Blueprint `@status: experimental`, G0 manifest [`video_ops_v0_g0_manifest.json`](../arcane/include/kernels/video/video_ops_v0_g0_manifest.json)) and the exact 84-tensor LTX 2.5 audio-video DiT block ([`arcane/src/models/ltx25_dit.hpp`](../arcane/src/models/ltx25_dit.hpp)), completes **5/5 exact SHA-256 verification** of the full 71.1 GB `Lightricks/LTX-2.5` checkpoint, and qualifies both **live 24.46 GiB Gemma-4 12B** and **live real Block 0 (`737.71 MiB`, 84 tensors)** on Card 4 (`0000:a3:00.0`).

- **Single-block live throughput (`Intel Arc Pro B70`, Card 4, `0000:a3:00.0`, unoptimized v0):**
  - Stage A (`v=304, a=151, txt=1024`): **`6.613 ms/block`** (`2.539 s` for `8 × 48` blocks)
  - Stage B (`v=1216, a=151, txt=1024`): **`15.053 ms/block`** (`2.168 s` for `3 × 48` blocks)
  - **Extrapolated 48-block `8+3` DiT total on 1× B70: `4.707 s`** — already faster than the **4× B70 ComfyUI/PyTorch baseline (`5.2415 s` median)** before any `N=16384` L2 optimization or 4×/6× pipelining. *(Linear 1-block extrapolation excludes connectors, upscaler, VAE, text encoder, and sampler overheads.)*
- **Live 24.46 GiB Gemma-4 12B on Card 4 (`kitten-yawn`, real `tokenizers.Tokenizer`, 49 tokens, `diagnostic_fallback=False`):**
  - VRAM: **`22.47 GiB`** · Peak host RSS (`VmHWM`): **`161.5 MiB`** (`<= 2.5 GiB` cap) · Load: `380.8 s` off spinning HDD
  - Encode: **`315.2 ms`** warm (`pass2`) / `736.3 ms` cold (`pass1`)
  - Outputs: `video [49, 4096]` (`norm 3193.77`), `audio [49, 2048]` (`norm 2304.23`), **`repeat_sha256_equal=true`**, **`nan_inf_count=0`**.

## Static, Audit & Spill Gates
- **Track A (Opus 5.6) + Track B (Kimi K3.2 Flash):**
  - `test_ltx25_dit_cpu` (`-Wall -Wextra -Werror -fsanitize=address,undefined -DB70_SHARED_HOST_ONLY`): **`464/464 PASS`**, `video relL2=0.0000`, `audio relL2=0.0000` vs pinned ComfyUI torch BF16 block (all 84 tensor names/shapes/dtypes match census, `773,546,368 B`, `2 * sigmoid(logit)` attention gate).
  - `env-check --no-allowlist`: `ok=true` (`0` violations); `env-check --strict-allowlist`: `ok=true` (`82` scanned, `0` violations).
  - `g0-validate video_ops_v0_g0_manifest.json`: `ok=true`, `errors=[]`.
  - `check-doc-links.py`: `450` documents, `0` new broken links.
  - All 3 hash-pinned headers unchanged (`7305a849...`, `2ee0de59...`, `2f8e74ae...`); `data/ideal-profiles/` untouched.
- **Dual Independent Read-Only Audits:**
  - **Carbon Pro:** initial `BLOCK` (`2 P0 / 9 P1`) — all fixed.
  - **Codex Astra 6.3 (`high`):** initial `BLOCK` (`3 P0 / 15 P1 / 6 P2`) — all P0/P1 and key P2s fixed.
  - Highlighted catches: 5-arg vs 3-arg `submit_xmx_gemm` call mismatch, oneAPI `es::block_store` 16 B `OWORD` alignment default vs `out % 4 == 0`, `PackVnniKernel`/`XmxGemmKernel` pointer-formation UB, mixed-precision RoPE rounding, `FrameParam` stride overflow, launcher null/overlap/eps/gate validation, Mode 2 silent metadata catch, `run_w54_live_gates.py` fail-open checks / `killpg` / cursor-based journal monitoring, and `test_xe2_video_ops_gpu.cpp` `K=36` test that uncovered Xe2's 16 B `lsc_load_2d` pitch rule!
- **Compiler & `.ze_info` Spill Audit (`icpx 2026.1.1` / `ocloc 26.44.40734.8` / `-fsycl-device-code-split=per_kernel`):**
  - **`24 images / 24 kernels / 0 spills / 0 private_kernels / 0 thread_buffer_kernels`**
  - Compiler log `spill` grep: **`0` lines**; raw ELF `spill_fill_space` scan: **`0` hits**.
- **Mode 1 Synthetic GPU Gate on Card 4 (`0000:a3:00.0`):**
  - **`65/65 PASS`, `nan_inf_count=0`** (including `K=40` partial-tile XMX Vnni16 & RowMajor, `K=36` fallback, `M=1` XMX, misaligned-out fallback, FP32-out GEMM, `N=35 K=21` odd VNNI pack, `1x1`/`9x17`/extreme-logit FA2 `HD=64` & `HD=128`, and synthetic 84-tensor AV block **`rel_l2=0.0000`, `max_abs=0.0000`, `bitwise_equal=true`** vs CPU ref).

## Mode 1 BF16 XMX GEMM Microbenchmark (Card 4, `0000:a3:00.0`)
| M | N | K | Layout | Mean (ms) | TFLOP/s |
|---:|---:|---:|---|---:|---:|
| 304 | 4096 | 4096 | Vnni16 | 0.120 | **85.4** |
| 304 | 4096 | 4096 | RowMajor | 0.161 | 63.5 |
| 304 | 16384 | 4096 | Vnni16 | 0.942 | 43.3 |
| 304 | 16384 | 4096 | RowMajor | 0.815 | 50.1 |
| 304 | 4096 | 16384 | Vnni16 | 0.516 | **79.1** |
| 304 | 4096 | 16384 | RowMajor | 0.916 | 44.5 |
| 1216 | 4096 | 4096 | Vnni16 | 0.534 | **76.4** |
| 1216 | 4096 | 4096 | RowMajor | 0.584 | 69.8 |
| 1216 | 16384 | 4096 | Vnni16 | 4.116 | 39.7 |
| 1216 | 16384 | 4096 | RowMajor | 4.004 | 40.8 |
| 151 | 2048 | 2048 | Vnni16 | 0.039 | 32.5 |
| 151 | 2048 | 2048 | RowMajor | 0.040 | 31.6 |

*Key Wave-55 optimization lead:* `N=16384` (FF gate/up) drops to `39.7–43.3 TF/s` vs `76.4–85.4 TF/s` at `N=4096`, pointing directly at L2/thread-grid blocking for a fast 1.5–2× FF speedup.

## Verified `Lightricks/LTX-2.5` Checkpoint (5/5 Exact SHA-256)
All 5 files downloaded and verified byte-for-byte via `ltx25_header_census.py --verify-sha256` (`16 MiB` streaming chunks, `tokenizer_json` extracted `32,169,626 B`, SHA-256 `cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f`):
- `diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors` (`42,018,190,584 B`)
- `text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors` (exact match)
- `vae/ltx-2.5-video-vae-bf16.safetensors` (exact match)
- `vae/ltx-2.5-audio-vae-bf16.safetensors` (exact match)
- `latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors` (exact match)

## New Xe2 Hardware / Compiler Laws Logged (`playbook/PATTERNS.md`)
1. `es::block_store` defaults to **16 B (`OWORD`) alignment** in oneAPI (unlike `es::block_load`'s 4 B default).
2. Xe2 (`BMG-G31`) `lsc_load_2d` requires **`SurfacePitch % 16 == 0`** (`K % 8 == 0` for BF16; stricter than PVC's 8 B rule).
3. Mixed ESIMD + SPMD TUs require **`-fsycl-device-code-split=per_kernel`**.
4. Avoid `bit_cast`-based `isfinite` checks inside ESIMD (InstCombine folds to `llvm.is.fpclass.f32`, rejected by IGC VLD with `"more than one module with an entry point"`); use plain sub-`FLT_MAX` range checks (`sr > 0.0f && sr <= 3.4e38f`).

## CI Registration
Added `Test Wave-54 shared Xe2 video ops and LTX 2.5 BasicAVTransformerBlock CPU gates` (`test_ltx25_dit_cpu` ASan/UBSan + `g0-validate video_ops_v0_g0_manifest.json` + `env-check --no-allowlist xe2_video_ops.hpp ltx25_dit.hpp`) to `.github/workflows/repository-hygiene.yml`.

## Next (Wave-55)
1. Full **48-block `4×` / `6×` B70 pipeline DiT** + patchify/unpatchify/connectors/Adaln embeddings + distilled `8+3` denoising loop (plus fast `N=16384` XMX L2/grid swizzle optimization).
2. Milestone 2: **Video VAE**, **Audio VAE**, and **x2 Spatial Upscaler** native Xe2 ports toward full end-to-end clip parity against ComfyUI (`5.2415 s` 4× B70 baseline).
