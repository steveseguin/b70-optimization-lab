# Wave-56B — LTX 2.5 Milestone 2B: Video `NADiffusionDecoder` VAE (312t Decoder + Stats, 84 Encoder Skipped)

- **Date (UTC):** 2026-12-28
- **models:** `opus=W56B kimi=W56B astra=W56B carbon=W56B`
- **playbook:** `updated(playbook/ANTI-PATTERNS.md)`
- **Verdict:** **PASS** (`ok=1`, `mode1_pass=True`, `mode2_pass=True`, `TOTAL_NEW_GPU_FAULTS=0`, `VmHWM = 516.4 MiB` vs `2.5 GiB` cap)

## Scope & Files
- [`arcane/src/models/ltx25_video_vae.hpp`](../arcane/src/models/ltx25_video_vae.hpp) — Exact 312-tensor BF16 `NADiffusionDecoder` (`84` `encoder.*` tensors skipped; `834,268,000 B` decoder + latent statistics): deterministic stages 1–4 (`NABlock`s + `LinearPixelShuffleUpsample`), stage 5 (`8` `DiffusionNABlock`s with AdaLNZero modulation & Euler `x0`/`v`), 3D RoPE, NATTEN-style inward-shifted window attention (`Na3dKernel<2>`, `Na3dKernel<8>`), bounded `<= 16 MiB` `HostStaging<T>` with drain-failure quarantine and `poisoned_` runner latch, metadata-defaulting convenience constructors, zero transitive `getenv()` / `env_*()`.
- [`arcane/tests/test_ltx25_video_vae_cpu.cpp`](../arcane/tests/test_ltx25_video_vae_cpu.cpp) — ASan/UBSan `-Wall -Wextra -Werror` host suite (`339` checks, `0` failures; pins all published config fields, contiguous original `data_offsets`, and all `84` published `encoder.*` tensor names in `--schema` mode).
- [`arcane/tests/test_ltx25_video_vae_gpu.cpp`](../arcane/tests/test_ltx25_video_vae_gpu.cpp) — Decoupled Card-4 (`0000:a3:00.0`) Mode 1 synthetic (`312 + 84` topology, all GEMMs XMX-aligned) + Mode 2 live harness (`0` extra SYCL kernels; `19` total images/kernels, `0/0/0` spills).
- CI registered in [`.github/workflows/repository-hygiene.yml`](../.github/workflows/repository-hygiene.yml).
- Playbook updated in [`playbook/ANTI-PATTERNS.md`](../playbook/ANTI-PATTERNS.md) (dynamic `std::array` indexing in `Ltx25VaeRope::index` → IGC `private_size=1792, ptmb=True, scratch=2048` despite `spills=0`; branch returns cleared both to `0`).

## Dual Independent Audits (All Resolved)
- **Carbon Pro:** `PASS_WITH_FIXES` (`P0=0, P1=1, P2=6`) — all fixed.
- **Codex Astra 6.3:** `BLOCK` before fixes (`P0=1, P1=6, P2=9`) — all 16 fixed and verified:
  - `P0` / Carbon `P1-01`: chunked `HostStaging<float>` RoPE upload (removed direct `std::vector<float>` DMA UAF risk).
  - `P1-1`: `poisoned_` latch on `Ltx25VideoVaeRunner` after exception-path fallback drain failure.
  - `P1-2`: metadata-defaulting convenience constructors (preserving explicit `config` overloads) + all-field `--schema` comparison.
  - `P1-3..6` (live-gate runner): inclusive `--cursor=` JSON continuity check with anchor match & discontinuity latch, `_CANCELLED`/`SIGHUP`/`_DEFER_CANCEL` wrapping, `completed_normally` gate, `os.path.abspath` binary resolution, plus empty `--since` `rc=0` fix (keeping `--after-cursor=` empty+no-cursor fail-closed).
  - `P2`s: `min_pack_chunk` preflight + chunked modulation upload, decoder metadata key whitelist, `Na3dKernel` `pair < pairs` + `-INFINITY` + `±INFINITY`/finite-sum guard, FP32-representable positive `timestep_scale`, finite positive `vae_stats()`/`normalize()`, `c.validate()` in `plan_ltx25_video_vae()`, all 4 `(drop, pad)` BF16 parity + chunk invariance, nonthrowing RAII `NewFile` fd/unlink guard, contiguous original `data_offsets` + 84 pinned encoder inventory, empty-file & nonfinite `--compare` rejection, strict `int` check, `OverflowError` in `_is_pos_number`, bounded reap wait + post-reap deadline check, `O_NONBLOCK` FIFO guard + bounded 4,000 B log tail read.

## Verification & Spill Audit
- `test_ltx25_video_vae_cpu` (ASan/UBSan `-Werror`): **`339` checks, `0` failures**; `schema: 312 tensors checked, 84 ignored, 834268000 bytes`.
- `env-check --no-allowlist`: **`0` violations**; `env-check --strict-allowlist`: **`82` scanned, `0` violations, `0` stale**.
- Live-gate runner self-test: **`350/350` passed**.
- `tools/check-doc-links.py`: **`455` documents, `0` new broken links**; privacy scan clean; 3 hash-pinned headers untouched.
- GPU build (`ocloc 26.44.40734.8`, `-fsycl-device-code-split=per_kernel`, `-Wall -Wextra -Werror`): `NO_SPILL_LINES`, **`19` images / `19` kernels (`< 30`)**, **`0` spills / `0` private / `0` thread buffer / `0` `spill_fill_space` / `0` `ptmb`** (`sha256: 97d864bc407b3dacece960bd7a55fb7deac49162b25f7bb9e651f8c2bf4d8954`).
  - First compile caught `VaeQkvKernel` `private_size=1792, ptmb=True, scratch=2048` from `pairs[axis]`/`offset[axis]` in `Ltx25VaeRope::index`; replacing dynamic array indexing with branch returns dropped it to `priv=0, ptmb=False`.

## Live Card-4 (`0000:a3:00.0`) Results (`TOTAL_NEW_GPU_FAULTS=0`)

### Mode 1 — Synthetic Parity (`9/9 PASS`, `VmHWM = 203.2 MiB`)
| Check | Metric | Result |
|---|---:|---|
| Full decoder vs CPU ref (`[2,1,2]`, `6` passes) | `rel_l2 = 0.02418`, `max_abs = 0.15625` | PASS (`<= 0.05 / 0.25`) |
| NA3D `L > K` / `L < K` vs CPU ref | `rel_l2 = 0.00252 / 0.00442` | PASS |
| Tiling flags `(F,F) / (F,T) / (T,F)` vs CPU ref | `rel_l2 = 0.02151 / 0.01867 / 0.02023` | PASS |
| Chunked staging (`32 KiB`) vs standard | `rel_l2 = 0`, `max_abs = 0` (`bitwise_equal=true`) | PASS |
| Mean timed pass (`video_vae_ms`) | **`2.99 ms`** | PASS |

5-way repeat SHA-256 (`rgb_frames`, `nan_inf_count=0`, `bitwise_equal=true`): `ed5a4e0c9a9c032a10c235ad90b58b771480d592e1f9f222782a532654ef2095`.

### Mode 2 — Live Real Weights (`6/6 PASS`, `VmHWM = 516.4 MiB`, 5-way exact bitwise SHA-256)
| Metric | Value |
|---|---:|
| Input → Output | `[1, 128, 19, 8, 8] → [1, 3, 145, 256, 256]` (`rms = 0.6398824895`, `nan_inf_count = 0`) |
| Load (`NVMe`, `312t` packed / `84` enc skipped) | **`1.016 s`** |
| Upload (H2D) | **`60.51 ms`** |
| Stages 1–4 (`pre_diffusion_ms`) | **`177.62 ms`** |
| Stage 5 (`diffusion_ms`, 8 `DiffusionNABlock`s, `11×11×11` NA3D) | **`11,543.08 ms`** (`11.54 s/clip`) |
| Download (D2H) | **`50.83 ms`** |
| **Total (`video_vae_total_ms`)** | **`11,832.04 ms`** (`11.83 s/clip`) |
| VRAM delta / freed / retained (L0 cache) | `2,648.2 MiB` / `2,568.6 MiB` (**`96.99%`**) / `79.6 MiB` |
| 5-way exact bitwise SHA-256 (`timed_0..2` + `pass1..2`) | `528dc2b7b305241edde18f2e19634fda0029f4e562490ef7706a091d21c67c78` |

## Wave-58 Optimization Note
Stage 5 `diffusion_ms = 11.54 s/clip` dominates (`97.6%` of total Video VAE wall time) because baseline `Na3dKernel<2>` runs 1 query per sub-group with an inner `reduce_over_group` over all `11×11×11 = 1,331` window keys across `8` blocks × `593,920` tokens × `4` heads (`25.3B` key iterations/clip). This verified, `0`-spill baseline feeds directly into **Wave-57** (full LTX 2.5 E2E native runner) and is flagged as a primary **Wave-58** XMX/tiled NA3D speedup target alongside DiT Stage B `RowMajor` `lsc_load_2d`.

Machine-readable receipt: [`results/ltx25-m2b-video-vae-wave56b.json`](ltx25-m2b-video-vae-wave56b.json).
