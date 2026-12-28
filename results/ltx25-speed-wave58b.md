# Wave-58B — LTX 2.5 Beats ComfyUI `4× B70` `5.2415 s` (`5.084 s` `6×` / `5.078 s` `4×`, `3.44×` vs W57)

- **Date (UTC):** 2026-12-28
- **models:** `opus=W58B kimi=W58B astra=W58B carbon=W58B`
- **playbook:** `updated(playbook/ANTI-PATTERNS.md)`
- **Verdict:** **PASS** (`ok=1`, `mode1_pass=True`, `mode2a_pass=True`, `mode2b_pass=True`, `match_6x_4x=True`, `mp4_6x_vs_4x_bitwise_equal=True`, `TOTAL_NEW_GPU_FAULTS=0`)

## Summary Headline
| Pipeline | Total Generate | vs ComfyUI `4×` `5.2415 s` | vs Wave-57 | vs Wave-58 |
|---|---:|---:|---:|---:|
| ComfyUI legacy `4× B70` (ref) | `5,241.5 ms` | `1.000×` | — | — |
| Arcane Wave-57 `6× / 4×` | `17,459.6 / 17,486.0 ms` | `0.300× / 0.300×` | `1.00×` | — |
| Arcane Wave-58 `6× / 4×` | `6,493.4 / 6,523.3 ms` | `0.807× / 0.804×` | `2.69× / 2.68×` | `1.00×` |
| **Arcane Wave-58B `6× B70`** | **`5,084.41 ms`** | **`1.031×` faster** | **`3.43×`** | **`1.28×`** |
| **Arcane Wave-58B `4× B70` co-res.** | **`5,078.09 ms`** | **`1.032×` faster** | **`3.44×`** | **`1.28×`** |

## Scope & Files
- [`arcane/include/kernels/video/xe2_video_ops.hpp`](../arcane/include/kernels/video/xe2_video_ops.hpp) — Vectorized 8-BF16 `AdaLnKernel`, `RmsNormKernel`, `GatedAddKernel` (3D division-free grid), `RopeKernel` (2D division-free grid), `inverse_rms` `kAhead=16` (`kWg=64` preserved for `0-ULP`), `XmxGemmNarrowKernel` (`16×16`, `KB=4`, `+2` kernels), `kPrefetchTiles = 0` (reverted `+1,480 ms` `lsc_prefetch_2d` regression), **`esx::lsc_block_load<uint64_t, 64, default_size, cached, cached>`** on `Vnni16` weight tile loads, and UB-free 128-bit **`WideBf16Alias`** (`__may_alias__, __vector_size__(16), __aligned__(16)` + `__builtin_assume_aligned(p, 16)`) replacing `sycl::vec<uint16_t, 8>` (recovered `+301 ms` E2E!).
- [`arcane/src/models/ltx25_e2e.hpp`](../arcane/src/models/ltx25_e2e.hpp) — Parallel `Ltx25E2eNoise::fill_span` (`<= 8` threads, even align=2, `memcmp==0`, **`361.54 → 45.86 ms`, `7.88×`**) & parallel `all_finite`, async `VideoVaeInit` noise overlap during Stage B, concurrent `decode_audio` overlap behind `decode_video` (preserving post-video `check_cancel()`, `audio_vae_ms` = post-video tail wait, full `video_detail`/`audio_detail` breakdowns), RAII `JoinGuard` + `std::bad_alloc` safety.
- [`arcane/src/models/ltx25_upscaler_audio_tu.cpp`](../arcane/src/models/ltx25_upscaler_audio_tu.cpp) — Optional `audio_device` creating isolated `audio_loaded_` (own `AsyncErrorLatch`, `sycl::context`, `sycl::queue`, `PostFreeDrain`) when `!sequential_ && audio_device && *audio_device != device`.
- [`arcane/tests/test_ltx25_e2e_gpu.cpp`](../arcane/tests/test_ltx25_e2e_gpu.cpp) — Places `audio_vae` on Card 3 (`live6`) / Card 2 (`live4`) when VRAM allows, updates `nctx[audio_idx]` and emits `audio_overlapped`, `audio_device_index`, `video_detail`, `audio_detail`.
- [`arcane/tests/test_ltx25_dit_prof_gpu.cpp`](../arcane/tests/test_ltx25_dit_prof_gpu.cpp) — Card-4 single-block event profiler matching `ltx25_ff_in_layout`, `Vnni16 vs RowMajor` delta table, `ff_rows=1216`, `384 MiB` VRAM preflight, `expected_instantiated_kernels=18`, dynamic topology.

## 3-Channel Spill Audit (`ocloc 26.44.40734.8`, Canonical IEEE-754 Flags)
Flags: `-std=c++20 -O2 -Wall -Wextra -Werror -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Wno-overriding-option -fsycl-targets=spir64_gen -fsycl-device-code-split=per_kernel -Xsycl-target-backend=spir64_gen "-device bmg_g31"`.

| Binary / TU | Kernels | `spills` | `private_kernels` | `thread_buffer_kernels` | log spill lines | SHA-256 |
|---|---:|---:|---:|---:|---:|---|
| `libltx25_tu.so` | 13 | 0 | 0 | 0 | 0 | `f8baa1e6ed51...` |
| `libltx25_dit_tu.so` | 23 | 0 | 0 | 0 | 0 | `fe5c59f5ee5a...` |
| `libltx25_video_vae_tu.so` | 22 | 0 | 0 | 0 | 0 | `ba8d0c24049c...` |
| `libltx25_upscaler_audio_tu.so` | 24 | 0 | 0 | 0 | 0 | `6f06b7226c97...` |
| `test_ltx25_dit_prof_gpu` | 19 | 0 | 0 | 0 | 0 | `af8c5db978e3...` |

## Card-4 Single-Block DiT Profiler (`9/9 PASS`, Bitwise & Repeat Exact, `nan_inf=0`)
`WideBf16Alias` recovery vs `sycl::vec<uint16_t, 8>` (Stage A `×384`, Stage B `×144`):

| Bucket | Stage A (`sycl::vec`) | **Stage A (`WideBf16Alias`)** | **Stage B (`WideBf16Alias`)** |
|---|---:|---:|---:|
| `adaln` | `164.63 ms` | **`81.15 ms`** | **`62.76 ms`** |
| `rmsnorm` | `45.46 ms` | **`34.41 ms`** | **`26.08 ms`** |
| `rope` | `21.01 ms` | **`10.56 ms`** | **`14.36 ms`** |
| `gated_add` | `42.43 ms` | **`19.34 ms`** | **`25.32 ms`** |
| `v_sq` / `txt_kv` / `v_cross` | `181.97 / 255.52 / 283.30` | `181.12 / 235.74 / 280.96` | `317.73 / 86.33 / 311.78` |
| `ff_up` / `ff_dn` / `gate` | `266.92 / 171.60 / 57.30` | `276.99 / 170.89 / 56.80` | `276.83 / 332.94 / 25.04` |
| `audio_gemm` | `212.63 ms` | `210.77 ms` | `80.46 ms` |
| `attn_v_self / txt / cross / audio` | `36.87 / 122.72 / 15.69 / 36.46` | `36.83 / 123.56 / 15.38 / 35.79` | `97.60 / 80.32 / 23.75 / 13.56` |
| **`total_block_ms`** | `1,907.45 ms` | **`1,783.86 ms`** | **`1,776.39 ms`** |

## Full Live E2E (`kitten-yawn`, `145f`, `256×256`, `24fps`, `48 kHz` Stereo, `TOTAL_NEW_GPU_FAULTS=0`)
| Metric | `6× B70` W58 | **`6× B70` W58B** | Speedup | `4× B70` W58 | **`4× B70` W58B** | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| Cold load (Text/DiT/Aux) | `10.59 / 17.52 / 3.75 s` | `8.24 / 13.30 / 3.78 s` | — | `7.00 / 14.47 / 3.68 s` | `6.43 / 12.58 / 3.68 s` | — |
| Text encode | `300.6 ms` | `302.8 ms` | `0.99×` | `322.5 ms` | `307.6 ms` | `1.05×` |
| DiT context | `100.7 ms` | `94.0 ms` | `1.07×` | `101.4 ms` | `87.8 ms` | `1.15×` |
| DiT Stage A (8 steps) | `2,490.2 ms` | **`1,882.2 ms`** | **`1.32×`** | `2,484.9 ms` | **`1,883.7 ms`** | **`1.32×`** |
| Upscale + handoff | `28.4 ms` | `30.8 ms` | `0.92×` | `32.6 ms` | `28.0 ms` | `1.16×` |
| DiT Stage B (3 steps) | `2,149.6 ms` | **`1,841.8 ms`** | **`1.17×`** | `2,160.6 ms` | **`1,836.9 ms`** | **`1.18×`** |
| Video VAE | `1,127.4 ms` | **`932.6 ms`** | **`1.21×`** | `1,126.4 ms` | **`933.9 ms`** | **`1.21×`** |
| Audio VAE (tail wait; overlapped!) | `296.4 ms` | **`0.18 ms`** (`281.8 ms` hidden) | **`>1000×`** | `294.9 ms` | **`0.19 ms`** (`298.7 ms` hidden) | **`>1000×`** |
| **Total generate** | `6,493.4 ms` | **`5,084.4 ms`** | **`1.28×`** | `6,523.3 ms` | **`5,078.1 ms`** | **`1.28×`** |
| Media export | `199.2 ms` | **`164.6 ms`** | `1.21×` | `198.0 ms` | **`155.5 ms`** | `1.27×` |
| Peak host `VmHWM` | `553.4 MiB` | **`456.4 MiB`** | — | `475.6 MiB` | **`451.1 MiB`** | — |
| VRAM freed | `98.20%–99.68%` | `97.86%–99.68%` | — | `99.39%–99.63%` | `99.38%–99.63%` | — |

- `video_detail` (`6×`): `upload=59.54 ms`, `context=81.98 ms`, `diffusion=711.04 ms`, `download=48.93 ms`.
- `audio_detail` (`6×` on Card 3 / `4×` on Card 2): `decoder=40.59 / 47.48 ms`, `vocoder=107.68 / 115.10 ms`, `bwe=133.54 / 136.12 ms`.

## Parity, IEEE-754 Flag Alignment & Audits
- **Canonical IEEE-754 flags (`build.sh:132`):** Wave-58 omitted `-foffload-fp32-prec-div -foffload-fp32-prec-sqrt`. Rebuilding Wave-58B without those two flags (`flag_check`) matched Wave-58 **`6/6` tensors bit-for-bit**, proving zero kernel/orchestrator regressions; restoring canonical `build.sh:132` flags matches Wave-54 Block 0 bit-for-bit.
- **Cross-run & cross-topology parity (`live3`):**
  - `live3 6× == live3 4×`: **`6/6` exact SHA-256** (`rgb_frames=3ab3b6a0...`, `audio_48k=5da94b45...`, `video_latent_a=033eab97...`, `audio_latent_a=02dc6184...`, `video_latent_b=3b396773...`, `audio_latent_b=ea40edb2...`) + **`MP4_BIT_IDENTICAL`** (`240 KB`).
  - `live3 6× == live_run2 6×`: **`6/6` exact SHA-256** (proves `WideBf16Alias` bit-identical to `sycl::uint4`).
- **Dual Read-Only Audits:** Carbon Pro (`P0=0, P1=3, P2=9`) and Codex Astra 6.3 (`P0=0, P1=4, P2=10`) — all P1s resolved (RAII `JoinGuard` + `bad_alloc`, post-video `check_cancel()`, `audio_detail` vs tail wait `audio_vae_ms`, `nctx[audio_idx]` + planned VRAM retention check, UB-free `WideBf16Alias` load/store, profiler defaults/preflight/dynamic topology).
- **CPU & Standing Gates:** `e2e` ASan/UBSan `243/243` + TSan (`setarch -R`) `243/243`, `dit` `472/472`, `model` `493/493`, `video_vae` `342/342`; `env-check --strict-allowlist` `84/0`, `--no-allowlist` `5/0`, `check-doc-links.py` `0` broken.

## Next — Wave-58C (Phase 1 Finale)
- Wire the 4 disjoint LTX 2.5 TUs (`ltx25_tu.cpp`, `ltx25_dit_tu.cpp`, `ltx25_video_vae_tu.cpp`, `ltx25_upscaler_audio_tu.cpp`) into `arcane/scripts/build.sh` (+ `build_dev.sh`, `build_windows.ps1`, `make-release.sh`) & CLI/HTTP.
- Evaluate integrating the proven swizzled **`256-GRF` OpenCL C BF16 XMX GEMM** (`grf_count=256`, `eu_thread_count=4`, `0` spills, `rel_l2=0.00e+00`, `1.03–1.43×` vs Wave-58B ESIMD: `ff_in_A` `87.0 TF/s` `1.43×`, `ff_in_B` `113.6 TF/s` `1.13×`, `ff_out_B` `87.3 TF/s` `1.24×`, `v_sq_B` `95.0 TF/s` `1.28×`, `txt_kv` `116.5 TF/s` `1.03×`) to push LTX 2.5 E2E toward `~4.2–4.5 s`.
- Start detached background download of MiniMax-H3 pruned BF16 (`Comfy-Org/MiniMax-H3`) onto `/mnt/fast-ai` (`235 GiB` free) to begin Phase 2 right after Wave-58C.
