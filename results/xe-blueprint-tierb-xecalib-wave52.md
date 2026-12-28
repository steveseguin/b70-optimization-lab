# Wave-52 — Blueprint §2 Tier B Feasibility Spike (`GO`), §8.4 Portable `xe-calib`, & `4× B70`/`4× B60 sim` DeepSeek-V4.1 Profile

- **Date (UTC):** 2026-12-28
- **models:** opus=W52 kimi=W52 astra=W52 carbon=W52
- **playbook:** updated(playbook/PATTERNS.md)
- **GPU faults:** `TOTAL_NEW_GPU_FAULTS=0` across Card-4 Tier B spike, Card-4 `xe_calib`, and all 16 `4×` DeepSeek-V4.1 runs
- **Machine-readable receipt:** [`results/xe-blueprint-tierb-xecalib-wave52.json`](xe-blueprint-tierb-xecalib-wave52.json)
- **Full `b70_engine` rebuild:** none required (all Wave-52 GPU binaries are `< 25`-kernel decoupled builds taking ~9 s)

## 1. Blueprint §2 Tier B Feasibility Spike — Verdict: **`GO` (with `sycl-post-link` ESIMD lowering)**

Location: [`arcane/tests/tier_b_spike/`](../arcane/tests/tier_b_spike/) (pure Level Zero host binary links `libze_loader.so.1` only — zero `libsycl` / `libur_`, enforced by `ldd`).

- **Toolchain:** `icpx 2026.1.1 (2026.1.1.20260724)`, `ocloc 26.22.38646.7` vs `ocloc 26.44.40734.8`, Card 4 (`0000:a3:00.0`, driver `1.15.38646+7`).
- **SIMT free-function (`rms_norm_row`):** compiles directly from SPIR-V via both `ocloc` versions (`0` spills/priv/ptmb). `.ze_info` `payload_arguments` are **byte-for-byte identical** across `26.22` vs `26.44` (explicit offsets `0, 8, 16, 24, 28`, `0` hidden args, `required_work_group_size: [32, 1, 1]`).
- **ESIMD free-function (`vec_scale_add`):** `icpx -fsycl-device-only` skips `sycl-post-link`, so `ocloc` rejects raw device-only ESIMD SPIR-V (`Unsupported required sub group size`). Using **`sycl-post-link`-lowered** SPIR-V (`-save-offload-code`), both `ocloc 26.22.38646.7` and `26.44.40734.8` emit `0`-spill `.zebin`s with **identical** `.ze_info` `payload_arguments` (explicit offsets `24, 32, 40, 48`, implicit `local_size` at `0` and `private_base_stateless` at `16`; note ESIMD `.ze_info` omits `required_work_group_size`, so `TierBPlan::validate()` enforces it).
- **Correctness (`0-ULP`):** `0` bit mismatches, `0` signed-zero mismatches, `0` NaN-payload mismatches, `0` oracle mismatches, and `0` repeat mismatches across all 8 Tier B arms (`SIMT`/`ESIMD` × `26.22`/`26.44` × `imm`/`reg`) and both Tier A runs.
- **Measured Latency (single-process-per-arm feasibility check, `N=200` burst, `reps=15`):**

| Run (`Card 4`, `0000:a3:00.0`) | Tier A single | Tier B single | Delta | Tier A burst submit | Tier B burst submit | Delta | Tier B wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tier_b_simt_22_imm` | `27.99 µs` | `16.49 µs` | `-11.50 µs` | `2.16 µs/k` | `2.18 µs/k` | `+0.01 µs/k` | `8.78 µs/k` |
| `tier_b_simt_22_reg` | `27.99 µs` | `18.75 µs` | `-9.24 µs` | `2.16 µs/k` | `1.12 µs/k` | **`-1.04 µs/k`** | `12.04 µs/k` |
| `tier_b_simt_44_imm` | `27.99 µs` | `16.16 µs` | `-11.83 µs` | `2.16 µs/k` | `2.24 µs/k` | `+0.08 µs/k` | `8.54 µs/k` |
| `tier_b_simt_44_reg` | `27.99 µs` | `19.54 µs` | `-8.46 µs` | `2.16 µs/k` | `1.19 µs/k` | **`-0.98 µs/k`** | `12.26 µs/k` |
| `tier_b_esimd_22_imm` | `5.51 µs` | `7.19 µs` | `+1.68 µs` | `2.01 µs/k` | `2.24 µs/k` | `+0.23 µs/k` | `2.26 µs/k` |
| `tier_b_esimd_22_reg` | `5.51 µs` | `10.58 µs` | `+5.07 µs` | `2.01 µs/k` | `1.16 µs/k` | **`-0.85 µs/k`** | `2.57 µs/k` |
| `tier_b_esimd_44_imm` | `5.51 µs` | `9.39 µs` | `+3.89 µs` | `2.01 µs/k` | `2.24 µs/k` | `+0.23 µs/k` | `2.27 µs/k` |
| `tier_b_esimd_44_reg` | `5.51 µs` | `10.80 µs` | `+5.29 µs` | `2.01 µs/k` | `1.19 µs/k` | **`-0.82 µs/k`** | `2.80 µs/k` |

## 2. Blueprint §8.4 Portable Calibration Tool (`tools/xe_calib/`)

Location: [`tools/xe_calib/`](../tools/xe_calib/README.md) (read-only successor to `b70_hw_calib.cpp`, schema `xe-calib.v1`, backward-compatible with `b70-hw-calibration.v1`).

- **AOT Builds (`-Wall -Wextra -Werror`, `0/0/0` spills/priv/thread_buffer):**
  - `bmg_g31`: `BUILD_G31_RC=0`, `images=3 kernels=22 spills=0 private=0 thread_buffer=0` (~9 s).
  - `bmg_g21` (`B70_USE_NEO2644_OCLOC=1`, `ocloc 26.44.40734.8`): `BUILD_G21_RC=0`, `images=3 kernels=22 spills=0 private=0 thread_buffer=0` (~9 s).
- **Fail-closed BDF safety check:** running without `--device 4` exited `3` immediately (`expected 0000:a3:00.0 but device 0 reported 0000:03:00.0`).
- **Card 4 (`0000:a3:00.0`, driver `1.15.38646+7`, `--max-pcie-mib 64`, `profiling_source=device`):**
  - `512 MiB` DRAM: `ro_streaming` **`603.12 GB/s`** (max `604.43`), `ro_default` **`602.59 GB/s`**, `wo_streaming` (PRNG nonrepeating writes) **`525.94 GB/s`**, `wo_default` `550.67 GB/s`, `copy_default` `503.62 GB/s`, `copy_streaming` `451.48 GB/s`, `triad_streaming` `453.12 GB/s`, `sycl_memcpy_d2d` `527.96 GB/s`.
  - SLM: read **`19.83 TB/s`**, write **`10.24 TB/s`**.
  - Compute peaks: BF16 XMX **`183.32 TF/s`**, FP16 XMX **`183.39 TF/s`**, INT8 XMX **`366.61 TOP/s`**, FP32 Vec FMA **`22.93 TF/s`**, FP16 Vec FMA **`40.74 TF/s`**.
  - PCIe `64 MiB` pinned H2D/D2H: **`28.71 / 28.61 GB/s`** (bidir `28.49 GB/s`); pageable H2D/D2H: `20.17 / 10.31 GB/s`.
  - Launch/sync (`driver 1.15.38646+7`): `single_submit_wait` **`6.35 µs`**, `event_wait` **`4.395 µs`**, `barrier` **`5.58 µs`**, `burst N=200` wall **`2.03 µs/k`**, GPU gap **`1.46 µs`** (notably ~`10×` lower than `19.82 µs/k` / `19.06 µs` measured on `1.18.40734+11`).

## 3. Goal-1 Multi-Card DeepSeek-V4.1-Flash-1214 Profile (`4× B70` vs sim `4× B60`)

Installed Wave-51 binary (`2102c837863c6313097ebf7068508c5d4c9379a779c621fc96bcd1b25e2c59bb`), `UD-IQ2_XXS` + `engram-MXFP8` + `DSpark-Q8_0`, `gen=64`, `--kv f16 --spec 5 --temp 0`, `16/16` `status=OK`, `overall_parity_ok=true` (`8/8` `b70_vs_b60_sim` + `8/8` `prof0_vs_prof1` exact SHA-256), `TOTAL_NEW_GPU_FAULTS=0`.

| Config | Mode | Prompt | `tok/s` (`prof0`) | Prefill `tok/s` (`prof0`) | VRAM (`GiB`) | Tier-0 Hit `%` | Top `prof1` stage (`ms`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `4× B70` uncapped | Lossless | `P256` | `53.62` | `49.13` | `122.79` | `34.22%` | `ep_exchange` `4,992+` / `dspark_verify` `1,121` |
| `4× B60` sim (`24G`) | Lossless | `P256` | `53.47` | `45.01` | `91.49` | `25.39%` | `ep_exchange` `5,603` / `dspark_verify` `1,130` |
| `4× B70` uncapped | Lossless | `P1024` | **`59.07`** | **`126.70`** | `122.79` | `59.25%` | `ep_exchange` `6,576` / `dspark_verify` `1,005` |
| `4× B60` sim (`24G`) | Lossless | `P1024` | `55.52` | `116.08` | `91.49` | `52.53%` | `ep_exchange` `7,487` / `dspark_verify` `1,151` |
| `4× B70` uncapped | Balanced | `P256` | `77.66` | `54.93` | `122.79` | `34.13%` | `ep_exchange` `5,309` / `dspark_verify` `847` |
| `4× B60` sim (`24G`) | Balanced | `P256` | `70.61` | `48.92` | `91.49` | `25.30%` | `ep_exchange` `5,911` / `dspark_verify` `908` |
| `4× B70` uncapped | Balanced | `P1024` | **`93.09`** | **`166.27`** | `122.79` | `59.19%` | `ep_exchange` `6,006` / `dspark_verify` `558` |
| `4× B60` sim (`24G`) | Balanced | `P1024` | `89.77` | `147.33` | `91.49` | `52.69%` | `ep_exchange` `7,010` / `dspark_verify` `691` |

**Wave-53 Target:** `ep_exchange` accounts for `72–91%` of `forward_total` (`5.0–7.5 s`, `1,505–4,865 MiB` moved across `513–549` calls) on `4×` DeepSeek-V4.1 (and `dspark_verify` is `0.56–1.15 s` across `11` steps, vs `dspark_draft` `70–78 ms`).

## 4. Dual Audits & Verification Gates

- **Carbon Pro (`3035ad86`):** `PASS_WITH_FIXES` (`0 P0`, `6 P1`, `26 P2`) — all P1s + high-value P2s fixed.
- **Codex Astra 6.3 (`high`):** `BLOCK` before fixes (`2 P0`, `15 P1`, `7 P2`) — caught RMS extent `size_t` overflow in `tier_b_l0_runner.cpp` and concurrent RW data race in `xe_calib.cpp` `cache_sweep`, plus false-pass gaps across ABI checker, spike script, `build_xe_calib.sh`, and `prof_dsv41_multicard.py`. All P0/P1/P2 findings fixed & re-verified (`test_check_tier_b_abi.py` `16/16`, `test_xe_calib_render.py` `7/7`, `77/77` mocked-driver L0 ASan/UBSan checks, `67` offline profiler assertions).
- **CI:** Registered `test_check_tier_b_abi.py` and `test_xe_calib_render.py` in `.github/workflows/repository-hygiene.yml`.
