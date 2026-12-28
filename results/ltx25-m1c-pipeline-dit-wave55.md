# Wave-55 — LTX 2.5 Milestone 1C: Full 4,349-Tensor 48-Block `4× B70` Pipeline DiT + `8+3` Distilled Loop + `col_tiles > 128` XMX Swizzle

- models: opus=W55 kimi=W55 astra=W55 carbon=W55
- playbook: updated(playbook/PATTERNS.md)
- date_utc: 2026-12-28
- hardware: `steve-TURIND8-2L2T` (`4× Intel Arc Pro B70` Cards 0..3 `0000:03/23/43/83:00.0` for Mode 2; Card 4 `0000:a3:00.0` for Mode 1; `15 GiB` host RAM)
- toolchain: `icpx 2026.1.1` / `ocloc 26.44.40734.8` (staged NEO 26.44, `-fsycl-device-code-split=per_kernel`)
- **TOTAL_NEW_GPU_FAULTS:** `0` (`journal_baseline`: `7,913` matching historical lines, `journal_since_check` since `2026-12-28 05:16:34`: `0` new lines)

## Summary

Wave-55 completes **LTX 2.5 Milestone 1C** — Arcane's full 4,349-tensor (`317` non-block + `4,032` block, `42,017,512,960 B`) 48-block multi-card pipeline DiT (`arcane/src/models/ltx25_model.hpp`), adding `launch_silu`, `launch_layer_norm`, and threshold-gated `col_outer` XMX swizzle (`col_tiles > 128`) in `arcane/include/kernels/video/xe2_video_ops.hpp`, plus safe `<= 16 MiB` anonymous pageable host staging (avoiding unpinned `fuseblk` mmap H2D DMA) and per-card `sycl::context` isolation (avoiding shared-context 1:1 host RAM pressure).

## Key Results — Live `4× B70` Mode 2 (`10/13/13/12`, `HostStaged_PCIe`, Plain Euler `8+3`)

| Metric | Value |
|---|---|
| Schema tensors loaded | **`4,349`** (`317` non-block + `4,032` block, `42,017,512,960 B`) |
| Stream load wall time (spinning HDD) | `606.55 s` (`~69.3 MB/s`) |
| Peak host memory (`VmHWM` / `VmRSS`) | **`189.2 MiB`** (`198,352,896 B`, `7.4%` of `2.5 GiB` cap) |
| Per-card VRAM delta (after load free) | Card 0 `[0,10)`: `12.04 GiB` (`19.73 GiB` free), Card 1 `[10,23)`: `9.56 GiB` (`22.28 GiB`), Card 2 `[23,36)`: `9.56 GiB` (`22.28 GiB`), Card 3 `[36,48)`: `8.84 GiB` (`22.99 GiB`) |
| Video+audio connectors (`896` text + `128` reg → `1024`) | `139.76 ms` (bitwise-identical across all 4 cards) |
| Stage A (`304` v / `151` a, 8 steps) | **`309.35 ms/step`** |
| Stage B (`1216` v / `151` a, 3 steps) | **`748.55 ms/step`** |
| Per-hop PCIe HostStaged (mean over 11×3 steps) | `0→1` `0.836 ms`, `1→2` `0.773 ms`, `2→3` `1.037 ms`, `3→0` `1.023 ms` (`3.67 ms/step`) |
| Prepare / Broadcast / Output | `2.30 / 0.38 / 0.52 ms/step` |
| Warmup `8+3` wall | `4,836.46 ms` |
| Timed `8+3` DiT wall (3-run mean, warmup excluded) | **`4,756.58 ms` (`4.757 s`)** |
| Repeat parity (`timed_0`, `timed_1`, `timed_2`, `pass1`, `pass2`) | **5/5 exact bitwise & SHA-256** (video `8ff920e7...0ad9` `L2=97.405`, audio `a8aef6b2...39cf` `L2=74.322`) |
| `nan_inf_count` / `checks` | `0` / `6/6 PASS` |

*Diagnostic comparison scope:* The `4.757 s` figure is diagnostic plain-Euler `8+3` DiT wall time only (excludes Gemma-4 12B text encoder, video/audio VAEs, weight load, and x2 upscaler VAE; uses synthetic conditioning and deterministic 2× nearest-neighbor upsample between stages). It is **not** a matched end-to-end speedup claim against ComfyUI's `5.2415 s` `4× B70` baseline.

## XMX `col_tiles > 128` Swizzle Results (Card 4 `0000:a3:00.0`)

Unconditional `col_outer` swizzle boosted `N=16384` (`+43%` to `+60%`) while regressing `N=4096` (`-30%` to `-40%`). Gating `col_outer` strictly to `col_tiles > 128` (`N > 4096`) captured both wins simultaneously:

| Layout & Shape | Wave-54 | Wave-55 (`col_tiles > 128`) | Delta |
|---|---:|---:|---:|
| `Vnni16 304×4096×4096` | `85.36 TF/s` (`0.120 ms`) | **`85.32 TF/s`** (`0.120 ms`, `86.83` pipe) | `0.0%` |
| `Vnni16 304×4096×16384` | `79.07 TF/s` (`0.516 ms`) | **`91.84 TF/s`** (`0.444 ms`) | **`+16.2%`** |
| `Vnni16 1216×4096×4096` | `76.38 TF/s` (`0.534 ms`) | **`75.70 TF/s`** (`0.539 ms`) | `-0.9%` |
| `Vnni16 304×16384×4096` | `43.30 TF/s` (`0.942 ms`) | **`56.64 TF/s`** (`0.720 ms`) | **`+30.8%`** |
| `Vnni16 1216×16384×4096` | `39.65 TF/s` (`4.116 ms`) | **`61.85 TF/s`** (`2.639 ms`) | **`+56.0%`** |
| `RowMajor 1216×16384×4096` | `40.76 TF/s` (`4.004 ms`) | **`95.44 TF/s`** (`1.710 ms`) | **`+134.2%`** |
| `Vnni16 151×2048×2048` | `32.46 TF/s` (`0.039 ms`) | **`32.53 TF/s`** (`0.039 ms`) | `+0.2%` |

## Audits, Static Gates & Spill Verification

- **Dual independent read-only audits:** Carbon Pro (`PASS_WITH_FIXES`, `P0=0 P1=1 P2=8`) + Codex Astra 6.3 (`BLOCK` before fixes, `P0=3 P1=13 P2=6`). All findings resolved, notably:
  - **P0-01:** Added missing `gpu.set_clip(clip)` before Mode 1 `gpu.forward()`.
  - **P0-02:** Replaced shared `sycl::context(h.devices)` with per-card `sycl::context(h.devices[i])` for `HostStaged` (kept `VmHWM` at `189.2 MiB`).
  - **P0-03:** Added `<= 16 MiB` anonymous pageable host staging in `upload_raw`, `Ltx25AvBlockRunner::load`, and `Ltx25PipelineModel::load_non_block` so H2D never submits unpinned `fuseblk` mmap pointers.
  - **P1/P2:** `PeerAccessGuard` + `quarantine()` on peer drain failure, public helper validation, LayerNorm `eps > 0`, `int64_t` split/default math, strict `mkstemps` + standalone GPU LayerNorm + multi-WG padded `{600,1120,40}` & `{289,4128,40}` + 16-point CPU reference checks, all-card context bitwise equality, 5-way repeat SHA-256, and fail-closed journal/reap/receipt validation in the live orchestrator.
- **CPU / Blueprint / CI gates:** `test_ltx25_dit_cpu` ASan/UBSan **`464/464 PASS`** (`relL2=0.0000`); `test_ltx25_model_cpu` ASan/UBSan **`493/493 PASS`**; `env-check --no-allowlist` (`4` files, `0` violations); `env-check --strict-allowlist` (`82` scanned, `0` violations); `g0-validate video_ops_v0_g0_manifest.json` `ok=true`; `check-doc-links.py` `451` docs / `0` broken. CI registered in `.github/workflows/repository-hygiene.yml`.
- **3-channel spill audits:**
  - `test_xe2_video_ops_gpu`: `NO_SPILL_LINES`, **`24 images / 24 kernels / 0 spills / 0 priv / 0 tb`**, `spill_fill_space_hits=0`, Card-4 **`65/65 PASS`**.
  - `test_ltx25_pipeline_gpu`: `NO_SPILL_LINES`, **`21 images / 21 kernels / 0 spills / 0 priv / 0 tb`**, `spill_fill_space_hits=0`, Card-4 **`42/42 PASS`**.
- **Next (Wave-56):** LTX 2.5 Milestone 2 — Video VAE + Audio VAE + x2 Spatial Upscaler (also consider A/B testing `RowMajor` transposed `lsc_load_2d` for Stage B `N=16384` FFN weights given `95.4–107.1 TF/s` vs `61.9 TF/s`).
