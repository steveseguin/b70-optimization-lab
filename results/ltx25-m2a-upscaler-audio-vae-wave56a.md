# Wave-56A — LTX 2.5 Milestone 2A: Latent ×2 Spatial Upscaler + Audio VAE / AMP1 16 kHz Vocoder / BWE 48 kHz

- **Date (UTC):** 2026-12-28
- **models:** `opus=W56A kimi=W56A astra=W56A carbon=W56A`
- **playbook:** `no-change(reused Wave-55 Xe2/staging patterns)`
- **Verdict:** **PASS** (`ok=1`, `TOTAL_NEW_GPU_FAULTS=0`, `VmHWM = 182.7 MiB` vs `2.5 GiB` cap)

## Scope & Files
- [`arcane/src/models/ltx25_upscaler.hpp`](../arcane/src/models/ltx25_upscaler.hpp) — Exact 72-tensor BF16 `LatentUpsampler` (`3×3×3` Conv3d, GroupNorm(32), SiLU, 4+4 ResBlocks, `PixelShuffle ×2`), typed `PatchKernel<T>`, bounded `<= 16 MiB` `HostStaging<T>` with drain-failure quarantine, typed `HostWriter` (`uint16_t` + `float` arenas).
- [`arcane/src/models/ltx25_audio_vae.hpp`](../arcane/src/models/ltx25_audio_vae.hpp) — Exact 1,285-tensor BF16 AudioVAE decoder + AMP1 16 kHz vocoder + BWE 48 kHz (`44` `audio_vae.encoder.*` skipped), 3-BF16-split FP32 XMX GEMM (`XmxFp32GemmKernel`), full-range `ltx25_sin_squared` fallback outside `|z| <= 1e6`, chunked `write_floats`, chunked H2D/D2H staging, metadata cross-checks (`win_size`, `sampling_rate`, `preprocessing.stft.hop_length`).
- [`arcane/tests/test_ltx25_upscaler_audio_cpu.cpp`](../arcane/tests/test_ltx25_upscaler_audio_cpu.cpp) — ASan/UBSan `-Wall -Wextra -Werror` host suite (`2,589` checks, `0` failures).
- [`arcane/tests/test_ltx25_upscaler_audio_gpu.cpp`](../arcane/tests/test_ltx25_upscaler_audio_gpu.cpp) — Decoupled Card-4 (`0000:a3:00.0`) Mode 1 synthetic + Mode 2 live harness (`22` kernels, `0/0/0` spills).
- CI registered in [`.github/workflows/repository-hygiene.yml`](../.github/workflows/repository-hygiene.yml).

## Dual Independent Audits (All Resolved)
- **Carbon Pro:** `PASS_WITH_FIXES` (`P0=0, P1=1, P2=9`) — all fixed.
- **Codex Astra 6.3:** `BLOCK` before fixes (`P0=2, P1=12, P2=8`) — all 22 fixed and verified:
  - `P0-01`: templated `PatchKernel<T>` / `launch_patches<T>` (removed `uint32_t*` aliasing).
  - `P0-02`: `O_CREAT | O_EXCL | O_NOFOLLOW` + RAII fd/unlink guard in `--write-synthetic`.
  - `P1-01/02/03/04`: bounded `<= 16 MiB` chunked host staging in both runners, separate typed `uint16_t`/`float` host arenas, `HostStaging<T>` quarantine on drain failure.
  - `P1-05`: full-range `sin()` fallback outside `|z| <= 1e6` in `ltx25_sin_squared` (tested at `485165184.0f`, `+-1.5e6f`, `1e9f`, `+-Inf`, `NaN`).
  - `P1-06/07`: pinned all published live audio config fields (`601` mel / `96,160` @ 16 kHz / `288,480` @ 48 kHz for `T=151`), fail-closed VRAM telemetry, `>= 85%` freed and `<= 128 MiB` retained driver slab gate before launching audio and after audio teardown.
  - `P1-08..12`: runner latches `forced_cleanup`, consumes `--after-cursor` before every stage transition (rotation self-test added), strict 4-key SHA-256 + unique mandatory checks + `checks_pass == len(checks)` + nested audio + positive timings, deferred signal handling around `Popen`/reap, `O_NOFOLLOW` lock/log opens (`148/148` self-test).
  - `P2-01..08`: chunked `write_floats`, preflight micro-allocs, multichunk GroupNorm `{6,5,9}` + split-conv + chunked audio parity checks, schema JSON validation, `int64_t` literal waveform length, immediate `TempFile`/`TempSafetensorsFile` ownership, optional `--json`, right-channel causality, `Writer::metadata` escaping.

## Verification & Spill Audit
- `test_ltx25_upscaler_audio_cpu` (ASan/UBSan `-Werror`): **`2,589` checks, `0` failures**; exact `72` (`995,735,808 B`) & `1,285` (`44` ignored, `322,000,852 B`) schema matches.
- `env-check --no-allowlist`: **`0` violations**; `env-check --strict-allowlist`: **`82` scanned, `0` violations, `0` stale**.
- `tools/check-doc-links.py`: **`453` documents, `0` new broken links**; privacy scan clean; 3 hash-pinned headers untouched.
- GPU build (`ocloc 26.44.40734.8`, `-fsycl-device-code-split=per_kernel`): `NO_SPILL_LINES`, **`22` images / `22` kernels (`< 30`)**, **`0` spills / `0` private / `0` thread buffer / `0` `spill_fill_space` / `0` `ptmb`** (`sha256: f26839d246d53846ef5150543b5d17941b6cb50461524cfdc5d79a0f271792c3`).

## Live Card-4 (`0000:a3:00.0`) Results (`TOTAL_NEW_GPU_FAULTS=0`)

### Mode 1 — Synthetic Parity (`21/21 PASS`, `VmHWM = 162.3 MiB`)
| Check | `rel_l2` | `max_abs` |
|---|---:|---:|
| Upscaler vs CPU ref (`[2,3,5]`) | `0.0146` | — |
| Upscaler multichunk + split-conv + chunked (`[6,5,9]`, `34,560` elems) | `0.0128` | `0.125` |
| Audio VAE mel vs CPU ref | `4.58e-7` | `1.13e-6` |
| AMP1 16 kHz vocoder vs CPU ref | `8.91e-7` | `8.34e-8` |
| BWE 48 kHz vs CPU ref | `7.43e-7` | `4.02e-7` |
| Audio split-conv + chunked (`patch=256 KiB`, `chunk=256 KiB`) | `7.43e-7` / `8.91e-7` / `4.58e-7` | PASS |

### Mode 2 — Live Real Weights (`10/10 PASS`, `VmHWM = 182.7 MiB`, 5-way exact bitwise SHA-256)
| Stage | Input → Output | Load (NVMe) | Mean (3 timed) | VRAM Delta / Freed |
|---|---|---:|---:|---|
| Latent ×2 Spatial Upscaler (`72t`) | `[1,128,19,4,4] → [1,128,19,8,8]` | `3.96 s` | **`32.20 ms`** | `1,023.6 MiB` / **`93.2%`** (`69.8 MiB` L0 cache) |
| Audio VAE Decoder (`1,285t`, `44` enc skipped) | `[1,8,151,16] → 601 mel` | `0.334 s` | **`43.40 ms`** | `692.9 MiB` / **`99.77%`** (`1.57 MiB` retained) |
| AMP1 16 kHz Vocoder | `601 mel → 2×96,160` | (shared) | **`116.30 ms`** | (shared) |
| BWE 48 kHz | `2×96,160 → 2×288,480` | (shared) | **`137.38 ms`** | (shared) |
| **Audio Total (H2D + 3 stages + D2H)** | `6.01 s` stereo 48 kHz | `0.334 s` | **`297.61 ms`** | **`99.77%` freed** |

5-way repeat SHA-256 (`timed_0..2` + `pass1..2`, `nan_inf_count=0`, `bitwise_equal=true`):
- `upscaled_latents`: `dfa004d3285fd75b06a13d52ccd0e51548f5c93ffbebe74fba39e4ccbc884fa6` (`rms=0.688638`)
- `audio_16k`: `f890ee0acc839fd671c36670115901627c898990da85e3cd2a5123ab426a73fe` (`rms=0.021560`)
- `audio_48k`: `d7ceab6ca40d930755069ee6d64e7499da08a4f589429038ca90be7b7b13faf0` (`rms=0.021580`)
- `audio_mel`: `db3a0e741ace4d9e976ff9b0a63877564e0fe5dd517fceeebc16e4f46810f194`

Machine-readable receipt: [`results/ltx25-m2a-upscaler-audio-vae-wave56a.json`](ltx25-m2a-upscaler-audio-vae-wave56a.json).
