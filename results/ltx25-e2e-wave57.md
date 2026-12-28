# Wave-57 — LTX 2.5 Full End-to-End Native Audio-Video Runner (6× & 4× B70)

- **Date (UTC):** 2026-12-28
- **models:** `opus=W57 kimi=W57 astra=W57 carbon=W57`
- **playbook:** `no-change(existing LTX 2.5 patterns, -fp-model=precise -ffp-contract=off, and HostStaging drain-quarantine apply)`
- **Verdict:** **PASS** (`ok=1`, `mode1_pass=True`, `mode2a_pass=True`, `mode2b_pass=True`, `match_6x_4x=True`, `mp4_6x_vs_4x_bitwise_equal=True`, `TOTAL_NEW_GPU_FAULTS=0`)

## Scope & Files
- [`arcane/src/models/ltx25_e2e.hpp`](../arcane/src/models/ltx25_e2e.hpp) — Pure C++20 end-to-end distilled `8+3` `EulerAncestral` orchestrator (`Gemma-4 12B` → `48-block DiT` Stage A → `un_normalize` → `×2 spatial upscaler` → `normalize` → `flow_add_noise(SIGMAS_B[0])` → Stage B → `Video NADiffusionDecoder VAE` + `Audio VAE/Vocoder/BWE` → atomic `RGB24` / `WAV PCM16` / `PPM P6`), cooperative cancellation hook, published `8×16` `48 kHz` audio layout enforcement, zero SYCL headers, zero env reads.
- [`arcane/src/models/ltx25_tu.cpp`](../arcane/src/models/ltx25_tu.cpp) — `make_ltx25_text_backend` (`13` ELF kernels, `< 30`) with shared `AsyncErrorLatch` + `sycl::async_handler` + drain/free failure checks.
- [`arcane/src/models/ltx25_dit_tu.cpp`](../arcane/src/models/ltx25_dit_tu.cpp) — `make_ltx25_dit_backend` (`21` ELF kernels, `< 30`) with `model()`-before-latch guard + shared `AsyncErrorLatch`.
- `arcane/src/models/ltx25_vae_tu.cpp` (split into `ltx25_video_vae_tu.cpp` + `ltx25_upscaler_audio_tu.cpp` in Wave-58) — `make_ltx25_aux_backend` (`29` ELF kernels: `28` user + `1` SYCL helper, `< 30`), shared `AsyncErrorLatch`, published audio VAE geometry/rate validation (`8×16`, `16→48 kHz`, `n_fft=512`, `hop=80`, `vocoder=160×`, `bwe=240×`).
- [`arcane/src/models/ltx25_loader.hpp`](../arcane/src/models/ltx25_loader.hpp), [`arcane/src/models/ltx25_text_enc.hpp`](../arcane/src/models/ltx25_text_enc.hpp), [`arcane/src/models/ltx25_model.hpp`](../arcane/src/models/ltx25_model.hpp) — Astra P1 #2/#3 safety hardening (`AsyncErrorLatch`, `g_ltx25_drain_or_free_failures`, leak-on-drain-failure `ScopedHostStage<T>` in `upload_raw`/`upload_bf16`/`hop()`, `RopeTablesGuard`, quarantined `stage_owner_` + `HostStaged` `transfer()` drain catch).
- [`arcane/tests/test_ltx25_e2e_cpu.cpp`](../arcane/tests/test_ltx25_e2e_cpu.cpp) — Host ASan/UBSan `-Werror` suite (`243 checks, 0 failures`, `mkdtemp`).
- [`arcane/tests/test_ltx25_e2e_gpu.cpp`](../arcane/tests/test_ltx25_e2e_gpu.cpp) — Decoupled GPU harness & live runner (`0` extra kernels, `0` env reads, strict untrimmed/unique canonical PCI BDF gate before any context/factory, bounded non-blocking `O_NOFOLLOW` token reader `<= 64 KiB` + Gemma-4 vocab `< 262144`, cooperative `SIGTERM`/`SIGINT` cancellation, `argv[0]` + media alias exclusions, explicit Mode 1 `async_handler`, 6-tensor SHA-256 repeatability).
- CI registered in [`.github/workflows/repository-hygiene.yml`](../.github/workflows/repository-hygiene.yml).

## Audits & Fixes
- **Carbon Pro independent read-only audit:** `PASS_WITH_FIXES` (`P0=0, P1=3, P2=9`) — all resolved.
- **Codex Astra 6.3 read-only audit:** `FAIL` before fixes (`P0=1, P1=10, P2=10`) — all resolved across C++ and Python live-gate orchestrator (`run_w57_live_gates.py --self-test` **`769/769`**, including strict `-count_frames`, RGB triplet variance, PPM-vs-RGB24 exact payload, exact `1,153,964 B` WAV, atomic MP4 staging, host-wide lock, journal `--all` + cursor/boot-delta dedup, exclusive logs, alias/inode guards, contradictory-receipt rejection).
- **Live-run catches resolved:**
  1. `icpx` defaults to `-fp-model=fast` (which contracted `sigma * n + (1 - sigma) * x` differently across runtime vs constexpr `SIGMAS_B[0]`). Rebuilding all 4 TUs with Arcane's standard `-fp-model=precise -ffp-contract=off -Wno-overriding-option` eliminated the 1-ULP difference cleanly.
  2. Removed `-nostdin` from `ffprobe` in the external gate runner (`ffprobe` 6.1 does not accept `-nostdin`; `stdin=subprocess.DEVNULL` is already set).

## 3-Channel Spill Audit (`ocloc 26.44.40734.8`, `-fp-model=precise -ffp-contract=off`)
| Binary / TU | Kernels | `spills` | `private_kernels` | `thread_buffer_kernels` | raw `spill_fill_space` | raw `ptmb` | log spill lines | SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `libltx25_tu.so` | 13 | 0 | 0 | 0 | 0 | 0 | 0 | `9b98f2488da3...` |
| `libltx25_dit_tu.so` | 21 | 0 | 0 | 0 | 0 | 0 | 0 | `27bd2247a39b...` |
| `libltx25_vae_tu.so` | 29 | 0 | 0 | 0 | 0 | 0 | 0 | `81f532151034...` |
| `test_ltx25_e2e_gpu` | 56 | 0 | 0 | 0 | 0 | 0 | 0 | `9a121bf3188c...` |

## CPU & Standing Gates
- `test_ltx25_e2e_cpu` (ASan/UBSan `-Wall -Wextra -Werror`): **`243 checks, 0 failures`**
- `test_ltx25_foundation_cpu` (ASan/UBSan `-Wall -Wextra -Werror`): **`359 checks, 0 failures`**
- `test_ltx25_model_cpu` (ASan/UBSan `-Wall -Wextra -Werror`): **`493 checks, 0 failures`**
- `run_w57_live_gates.py --self-test`: **`769/769 passed`**
- `arcane_kernel_gate.py env-check --strict-allowlist`: **`ok=true` (`84` scanned, `0` violations, `0` stale)**
- `arcane_kernel_gate.py env-check --no-allowlist` on touched headers: **`ok=true` (`4` scanned, `0` violations)**
- `tools/check-doc-links.py`: **`457` documents, `0` new broken**
- Privacy scan: **`PRIVACY_CLEAN`** (zero `/home/`, `/Users/`, or Windows drive-colon paths)

## Live GPU Results (`kitten-yawn`, `145f`, `256×256`, `24fps`, `48 kHz` Stereo, `TOTAL_NEW_GPU_FAULTS=0`)

| Metric | Mode 2A: `6× B70` (Cards 0..5) | Mode 2B: `4× B70` Co-Resident (Cards 0..3) | Legacy ComfyUI `4× B70` |
|---|---:|---:|---:|
| Cold load (Text / DiT / Aux) | `8.65 s` / `14.87 s` / `3.77 s` (`27.29 s`) | `9.50 s` / `14.73 s` / `3.72 s` (`27.95 s`) | warm resident |
| Text encode (`Gemma-4 12B`) | `302.1 ms` | `323.6 ms` | — |
| DiT context setup | `100.8 ms` | `101.0 ms` | — |
| DiT Stage A (8 steps) | `2,453.4 ms` | `2,448.0 ms` | — |
| Upscale + handoff (`×2`) | `28.3 ms` | `31.9 ms` | — |
| DiT Stage B (3 steps) | `2,246.9 ms` | `2,244.6 ms` | — |
| Video VAE (`NADiffusionDecoder`) | `12,028.9 ms` (`68.9%`) | `12,042.2 ms` (`68.9%`) | — |
| Audio VAE + Vocoder + BWE | `299.0 ms` | `294.6 ms` | — |
| **Total generate** | **`17,459.6 ms`** (`5.43 s` ex-Video-VAE) | **`17,486.0 ms`** (`5.44 s` ex-Video-VAE) | **`5.2415 s`** |
| Media export (`RGB24`/`WAV`/`PPM`) | `188.2 ms` | `200.3 ms` | — |
| Peak host `VmHWM` (cap `2.5 GiB`) | `559.0 MiB` (`586,133,504 B`) | `530.9 MiB` (`556,728,320 B`) | — |
| VRAM freed on teardown | **`98.20%–99.68%`** (`77.7–82.4 MiB` L0 cache) | **`99.39%–99.63%`** (`78.2–87.0 MiB` L0 cache) | — |
| MP4 (`ffmpeg` + `ffprobe -count_frames`) | `240,466 B`, `145f`, `256×256`, `24/1`, `48 kHz` 2ch | `240,466 B`, `145f`, `256×256`, `24/1`, `48 kHz` 2ch | — |

- **Mode 1 (`synthetic_ltx25_e2e_5comp`, Card 4 `0000:a3:00.0`):** PASS (`7/7`, `4.79 ms`, `VmHWM = 182.4 MiB`, `TOTAL_NEW_GPU_FAULTS=0`).
- **Exact 6-tensor `6× == 4×` bitwise SHA-256 parity (`topology_6x_vs_4x_exact_match=true`, `MP4_SHA_EQ=true`):**
  - `rgb_frames`: `10ff262236834265eafc1709b3716c9034d109ed047c6243b3dae85abd282f4d`
  - `audio_48k`: `ef611f62434bb54f630294ff1956172bab433c7bc330e8aba423913df6c16707`
  - `video_latent_a`: `70db3abe0568b604d638bc6295410405a6a791ac97364d2dde1cdb45f489ba11`
  - `audio_latent_a`: `87d374869e075e720edf1c8b0678a121a6c6632e933309e5156f4f0afa4d20fd`
  - `video_latent_b`: `4a33297a1dfed060c10112151f33ae6f853ddb6e584b381500cbb4f754fc2c74`
  - `audio_latent_b`: `401f0605a4b6fb59fc2700eb17b486a31cc07b984c128c6b8ec68766c62a3e66`
- **Visual inspection:** `kitten_yawn_6x_f0/f72/f144.png` and `kitten_yawn_4x_f72.png` visually confirmed coherent photorealistic tabby kitten yawning on a crocheted blanket (eyes open → wide yawn → sleepy eyes closed).
- **Audio & media checks:** `rgb24 = 28,508,160 B` (`rms=0.5031, std=0.3700`, non-flat triplets), `wav = 1,153,964 B` (exact `288,480` stereo PCM16 frames at `48 kHz`, `rms=0.005483`), PPMs byte-identical to RGB24 frames `0/72/144`.

## Next — Wave-58
- Video VAE (`12.03 s` = `68.9%` of total!) is dominated by Stage 5 `Na3dKernel<2>` (`~11.54 s`). Wave-58 will replace it with an XMX-tiled / coalesced NA3D kernel (`11.54 s → < 0.8 s`, splitting `ltx25_vae_tu.cpp` into `ltx25_upscaler_audio_tu.cpp` + `ltx25_video_vae_tu.cpp` to stay `< 30` kernels/TU), accelerate DiT Stage B (`RowMajor` `lsc_load_2d` at `N=16384`), and wire `ltx25_*_tu.cpp` into `arcane/scripts/build.sh` + CLI/HTTP to beat legacy ComfyUI `4× B70` `5.2415 s` end-to-end.
