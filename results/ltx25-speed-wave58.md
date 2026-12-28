# Wave-58 — LTX 2.5 Stage 5 XMX NA3D (`16.45×`), TU Split & DiT Tier-1 (`17.46 s → 6.49 s`, `2.69×` E2E)

- **Date (UTC):** 2026-12-28
- **models:** `opus=W58 kimi=W57 astra=W58 carbon=W58`
- **playbook:** `no-change(existing Xe2 XMX lsc_load_2d, grf_size<128>, zero-std::array, and -fp-model=precise patterns apply)`
- **Verdict:** **PASS** (`ok=1`, `mode1_pass=True`, `mode2a_pass=True`, `mode2b_pass=True`, `match_6x_4x=True`, `mp4_6x_vs_4x_bitwise_equal=True`, `TOTAL_NEW_GPU_FAULTS=0`)

## Scope & Files
- [`arcane/src/models/ltx25_video_vae.hpp`](../arcane/src/models/ltx25_video_vae.hpp) — Added zero-SLM, zero-barrier ESIMD **`Na3dXmx64Kernel`** (`grf_size<128>`, 3D query tile `(bt=1, bh=2, bw=4)`, `BQ=8, BK=16, HD=64`, `kw <= 13`, direct `[tokens][heads][64]` BF16 reuse via `esx::lsc_load_2d`, `xmx::dpas<8,8,float>`, `p_hi + p_lo` 2-BF16 probability split, `std::numeric_limits<float>::lowest()` masking sentinel, no double `1/sqrt(64)` QK scaling, zero dynamic `std::array` indexing, `Na3dKernel<2>/<8>` kept as fallback). Accelerates Stages 1–4 as well as Stage 5.
- **TU Split (`ltx25_vae_tu.cpp` removed; both new TUs `< 30` kernels):**
  - [`arcane/src/models/ltx25_video_vae_handle.hpp`](../arcane/src/models/ltx25_video_vae_handle.hpp) — Internal handle interface (`#ifndef B70_SHARED_HOST_ONLY` guards, zero SYCL/kernel/env headers).
  - [`arcane/src/models/ltx25_video_vae_tu.cpp`](../arcane/src/models/ltx25_video_vae_tu.cpp) — **`20` ELF kernels** (`< 30`).
  - [`arcane/src/models/ltx25_upscaler_audio_tu.cpp`](../arcane/src/models/ltx25_upscaler_audio_tu.cpp) — **`22` ELF kernels** (`< 30`), preserves `make_ltx25_aux_backend(...)` ABI, `AsyncErrorLatch`, `g_ltx25_drain_or_free_failures` sequential-replace check, and published audio geometry/rate checks.
- **DiT Tier-1 (`0` new kernels):**
  - [`arcane/src/models/ltx25_dit.hpp`](../arcane/src/models/ltx25_dit.hpp), [`arcane/src/models/ltx25_model.hpp`](../arcane/src/models/ltx25_model.hpp) — Per-matrix `vid::WeightLayout::RowMajor` ONLY for video `ff_in` (`v_ff() > 4096`); `ff_out` and all other matrices stay `Vnni16`.
  - [`arcane/src/models/ltx25_e2e.hpp`](../arcane/src/models/ltx25_e2e.hpp) — Raised `Ltx25E2eDitLimits::ff_rows` default `1024 → 1216` (`+6 MiB` scratch, removes Stage B double-read of `268 MiB`/block FF weights).
- Updated [`arcane/tests/test_xe2_video_ops_gpu.cpp`](../arcane/tests/test_xe2_video_ops_gpu.cpp) (`ltx25_stored_layout` for block-0 loader), [`arcane/tests/test_ltx25_dit_cpu.cpp`](../arcane/tests/test_ltx25_dit_cpu.cpp), [`arcane/tests/test_ltx25_video_vae_cpu.cpp`](../arcane/tests/test_ltx25_video_vae_cpu.cpp), [`arcane/tests/test_ltx25_e2e_gpu.cpp`](../arcane/tests/test_ltx25_e2e_gpu.cpp) (comment), [`.github/workflows/repository-hygiene.yml`](../.github/workflows/repository-hygiene.yml) (`ltx25_video_vae_handle.hpp` in `env-check --no-allowlist`).

## Dual Independent Audits (Resolved)
- **Carbon Pro Design Scout & Auditor:** `PASS` (`P0=0, P1=0, P2=4`) — applied `kw > 0`/grid guards in `ltx25_na3d_use_xmx`, `#ifndef B70_SHARED_HOST_ONLY` in `ltx25_video_vae_handle.hpp`, removed `ltx25_vae_tu.cpp`, updated comment in `test_ltx25_e2e_gpu.cpp`.
- **Codex Astra 6.3 read-only audit:** `P0=0`, `P1=1` (intentional `BOUNDED` XMX `p_hi+p_lo` 1-ULP rounding delta `0x3a05` vs `0x3a04`, gated by `BOUNDED` parity + visual inspection — `xe2_video_ops.hpp` is `@status: experimental`, not `0-ULP` lossless), `P2=3` — all fixed: `std::numeric_limits<float>::lowest()` in `Na3dXmx64Kernel`, sequential-replace drain/latch check in `ltx25_upscaler_audio_tu.cpp`, and `lx::ltx25_stored_layout(e, layout) == vid::WeightLayout::Vnni16` in `test_xe2_video_ops_gpu.cpp:744`.

## 3-Channel Spill Audit (`ocloc 26.44.40734.8`, `-fp-model=precise -ffp-contract=off`)
| Binary / TU | Kernels | `spills` | `private_kernels` | `thread_buffer_kernels` | raw `spill_fill_space` | raw `ptmb` | log spill lines | SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `libltx25_tu.so` | 13 | 0 | 0 | 0 | 0 | 0 | 0 | `9b98f2488da3...` |
| `libltx25_dit_tu.so` | 21 | 0 | 0 | 0 | 0 | 0 | 0 | `943de9280acb...` |
| `libltx25_video_vae_tu.so` | 20 | 0 | 0 | 0 | 0 | 0 | 0 | `39c9689a242b...` |
| `libltx25_upscaler_audio_tu.so` | 22 | 0 | 0 | 0 | 0 | 0 | 0 | `5bbf8481cd80...` |
| `test_ltx25_video_vae_gpu` | 20 | 0 | 0 | 0 | 0 | 0 | 0 | `ee36f899010f...` |
| `test_ltx25_e2e_gpu` | 57 | 0 | 0 | 0 | 0 | 0 | 0 | `2bccb97f9baf...` |

## Isolated Card-4 Video VAE (`[1,128,19,8,8] → [1,3,145,256,256]`, `TOTAL_NEW_GPU_FAULTS=0`)
| Metric | Wave-56B (`Na3dKernel<2>`) | Wave-58 (`Na3dXmx64Kernel`) | Speedup |
|---|---:|---:|---:|
| Load | `1.016 s` | `1.017 s` | `1.00×` |
| Stages 1–4 (`pre_diffusion_ms`) | `177.62 ms` | **`80.68 ms`** | **`2.20×`** |
| Stage 5 (`diffusion_ms`, 8 blocks) | `11,543.08 ms` | **`701.60 ms`** | **`16.45×`** |
| Total Video VAE (`incl. H2D/D2H`) | `11,832.04 ms` | **`889.61 ms`** | **`13.30×`** |
| `rms` / 5-way SHA-256 | `0.6398824895` | `0.6398797449` (`a3e0617b...`) | `4.3e-6` rel Δ |
| VRAM freed / `VmHWM` | `96.99%` / `516.4 MiB` | **`97.00%` / `513.6 MiB`** | — |

Mode 1 synthetic (`9/9 PASS`, `6.31 ms`): `rel_l2=0.02418`, `max_abs=0.15625`, NA3D `L>K/L<K` `0.00252/0.00442`.

## Full Live E2E Results (`kitten-yawn`, `145f`, `256×256`, `24fps`, `48 kHz` Stereo, `TOTAL_NEW_GPU_FAULTS=0`)
| Metric | `6× B70` W57 | **`6× B70` W58** | Speedup | `4× B70` W57 | **`4× B70` W58** | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| Cold load (Text/DiT/Aux) | `8.65 / 14.87 / 3.77 s` | `10.59 / 17.52 / 3.75 s` | — | `9.50 / 14.73 / 3.72 s` | `7.00 / 14.47 / 3.68 s` | — |
| Text encode | `302.1 ms` | `300.6 ms` | `1.01×` | `323.6 ms` | `322.5 ms` | `1.00×` |
| DiT context | `100.8 ms` | `100.7 ms` | `1.00×` | `101.0 ms` | `101.4 ms` | `1.00×` |
| DiT Stage A (8 steps) | `2,453.4 ms` | `2,490.2 ms` | `0.99×` (`+36.8 ms`) | `2,448.0 ms` | `2,484.9 ms` | `0.99×` (`+37.0 ms`) |
| Upscale + handoff | `28.3 ms` | `28.4 ms` | `1.00×` | `31.9 ms` | `32.6 ms` | `0.98×` |
| DiT Stage B (3 steps) | `2,246.9 ms` | **`2,149.6 ms`** | **`1.05×` (`-97.3 ms`)** | `2,244.6 ms` | **`2,160.6 ms`** | **`1.04×` (`-84.1 ms`)** |
| **Video VAE** | `12,028.9 ms` | **`1,127.4 ms`** | **`10.67×`** | `12,042.2 ms` | **`1,126.4 ms`** | **`10.69×`** |
| Audio VAE | `299.0 ms` | `296.4 ms` | `1.01×` | `294.6 ms` | `294.9 ms` | `1.00×` |
| **Total generate** | `17,459.6 ms` | **`6,493.4 ms`** | **`2.69×`** | `17,486.0 ms` | **`6,523.3 ms`** | **`2.68×`** |
| Media export | `188.2 ms` | `199.2 ms` | `0.94×` | `200.3 ms` | `198.0 ms` | `1.01×` |
| Peak host `VmHWM` | `559.0 MiB` | `553.4 MiB` | — | `530.9 MiB` | **`475.6 MiB`** | — |
| VRAM freed | `98.20%–99.68%` | `98.20%–99.68%` | — | `99.39%–99.63%` | **`99.39%–99.63%`** | — |

- **Parity vs Wave-57:** 5/6 tensors (`video_latent_a`, `audio_latent_a`, `video_latent_b`, `audio_latent_b`, `audio_48k`) match Wave-57 **bit-for-bit (`EXACT_MATCH`)**; `rgb24` sampled across full `28.5 MB` clip (`n=293,899`): **`rel_l2=0.002874`, `max_abs=2/255`, `mae=0.0767/255`**.
- **Cross-topology `6× == 4×`:** exact 6-tensor SHA-256 parity (`topology_6x_vs_4x_exact_match=true`) + **bit-identical `240 KB` MP4s** (`ffprobe -count_frames`: `145f`, `256×256`, `24/1`, `48 kHz` 2ch).
- **Visual inspection:** `kitten_yawn_6x_f0/f72/f144.png` indistinguishable from Wave-57 — crisp photorealistic tabby kitten yawning on crocheted blanket.

## CPU & Standing Gates
- `test_ltx25_video_vae_cpu`: **`342/342`** · `test_ltx25_e2e_cpu`: **`243/243`** · `test_ltx25_dit_cpu`: **`472/472`** · `test_ltx25_model_cpu`: **`493/493`** (all ASan/UBSan `-Wall -Wextra -Werror`).
- `env-check --strict-allowlist`: `ok=true` (`84/0`); `--no-allowlist` (5 headers): `ok=true` (`5/0`).

## Next — Wave-58B (Beat Legacy ComfyUI `4× B70` `5.2415 s` E2E!)
- Now DiT Stage A (`2.49 s`) + Stage B (`2.15 s`) = **`4.64 s` (`71.4%` of clip!)**; we are **`1.25 s`** away from ComfyUI `5.2415 s`.
- Wave-58B will run the Card-4 DiT single-block event profiler (`test_ltx25_dit_prof_gpu.cpp`), cut the measured top 2–3 DiT bottlenecks (SPMD fusion/vectorization, Stage A `ff_in` layout check, larger/faster XMX GEMM tile or `256-GRF` OpenCL GEMM), trim the `238 ms` E2E-vs-isolated Video VAE gap (`1,127 → ~890 ms`), and wire `ltx25_*_tu.cpp` into `arcane/scripts/build.sh` & CLI/HTTP once speed beats `5.2415 s`.
