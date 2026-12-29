# Wave-IKC1A — `steve-b70s` NEO `40734.11` `19.75 µs/k` Launch-Latency Diagnosis & Frozen IKC Core Baseline

- **Date:** 2026-12-29 (UTC)
- **Host:** `steve-b70s` (`1× Intel Arc Pro B70`, `0000:43:00.0`, BMG-G31, `icpx 2026.3.0`, system `ocloc 26.44.40734.11`, `libze_intel_gpu.so.1.18.40734`)
- **Base commit:** `5c18f1151e` (Wave-H1B)
- **models:** `opus=none kimi=none astra=none carbon=ikc-track1-scout(07dfaf69)` *(note: quick probe + 10-line `cli.py` Core baseline freeze; Opus/Kimi/Astra queued on Waves IKC1B–IKC2)*
- **playbook:** `updated(playbook/hardware/intel-bmg-g31.md)`

## 1. Non-ECC Host-RAM Preflight (`steve-b70s`)

- `probe_host_ram_integrity()`: `offline_blocks=[53, 54, 56, 57]` (`8,192 MiB`), `online_blocks=61`, `edac_mc_count=0`, `cmdline_has_badram_persistence=false` (reboot-volatile!).
- `memory55`: **`online`** (matches `notes/2026-10-17-own-runtime-packet58.md` contract: blocks `54/56` mandatory offline, `53/55/57` best-effort margins).
- `MemAvailable`: `109,485 MiB`.

## 2. NEO `40734.11` `19.751 µs/k` Launch-Latency Root Cause — **SOLVED**

Built `tools/xe_calib/probe_neo40734_launch.cpp` with exact BMG-G31 flags (`-Wno-deprecated-declarations` for `it.barrier`), **`0` spill warnings**, `.ze_info`: `images=2, kernels=2, spills=0, private_kernels=0, thread_buffer_kernels=0`, SHA-256 `2cad02b9aef849311774f848757e0eca12e389aac80f8f1d0f9f2a53795a8cee`.

Solo Card 0 (`ZE_AFFINITY_MASK=0`, `ok=True`, `teardown_ok=True`, `TOTAL_NEW_GPU_FAULTS=0`, `rms_norm_row` `max_rel_err=2.127e-07`, `nonfinite=0`):

| Path (`empty_kernel`, `N=500`) | Submit (µs/k) | Wall (µs/k) | GPU (µs) | Gap (µs) |
| --- | ---: | ---: | ---: | ---: |
| `v2_imm` `sycl_prof_off` | **`2.566`** | **`2.575`** | — | — |
| `v2_imm` `sycl_prof_on` | `19.831` | `19.860` | `0.521` | `19.167` |
| `v2_imm` `sycl_prof_on_no_store` | `19.856` | `19.883` | — | — |
| `v2_imm` `l0_imm_prof_off` | **`1.981`** | **`1.989`** | — | — |
| `v2_imm` `l0_imm_prof_on` | **`2.368`** | **`2.394`** | `0.521` | `1.771` |
| `v2_imm` `l0_reg_prof_off` | **`0.404`** | **`0.809`** | — | — |
| `v2_imm` `l0_reg_prof_on` | **`0.740`** | **`2.152`** | `0.417` | `0.938` |
| `v1_reg` `sycl_prof_off` | **`1.689`** | **`1.740`** | — | — |
| `v1_reg` `sycl_prof_on` | `22.535` | `22.548` | `0.833` | `20.625` |
| `v1_reg` `sycl_prof_on_no_store` | `22.827` | `22.842` | — | — |

- **`zeDeviceGetGlobalTimestamps_call_us`:** `16.711 µs` (`v2_imm`) / `16.130 µs` (`v1_reg`).
- **Conclusion:** The `19.751 µs/k` figure was **NOT** a hardware or kernel slowdown and **NOT** event-storage overhead (`sycl_prof_on_no_store` is identical at `19.856 µs/k`). It is a **`~16.7–17.3 µs/launch` per-submit overhead from SYCL `enable_profiling`** inside the `icpx 2026.3.0` UR adapter (`B70_PROF=0` clean speed and raw Level Zero Tier B `0.404–1.981 µs/k` are completely fast).

## 3. Frozen IKC Core Baseline (`tools/ikc/cli.py:33`)

- Added `"default": true` to `tools/ikc/profiles/intel-xe/profile.json` (vendor-neutral — zero banned vendor tokens in `tools/ikc/*.py`).
- Added `default_profile()` in `tools/ikc/cli.py`: validates `isinstance(data["default"], bool)` when present, fails closed on `> 1` default, selects `flagged[0]` else single-profile fallback else `None`.
- Added standalone test `arcane/tests/test_ikc_multi_profile_default.py` (6/6 OK).
- **This commit SHA is the frozen IKC Core baseline** — Phase 3 (`amd-rocm`, `nvidia-cuda`, `vulkan`, Tier B) and Phase 4 (`llama.cpp` SYCL adapter) require **zero edits** to `tools/ikc/*.py` after this commit.

## 4. Verification & Pre-Existing Wave-H1B Note

- `tools/ikc/lint_core.py`: **`0 errors`**
- `arcane/tests/test_ikc_multi_profile_default.py`: **`6/6 OK`**
- `arcane/tests/test_ikc_lints.py`: **`12/12 OK`**
- `arcane/tests/test_ikc_phase0a_negatives.py`: **`PASS` (`EXIT=0`)**
- `tools/ikc/build_pyz.py`: **`29K`** (`< 5 MB`), `ikc.pyz check --demo` → **`pass`** (`corrupted_packing`, `fma_drift`, `spill`, `invalid_timing` all caught).
- `arcane/tests/test_ikc_phase2d_tooling.py`: **`46/47`**; the sole failure (`test_generated_artifacts_consistent_and_drift_proof_and_lint_clean`) flags that `results/ikc-direct-consumers-phase2-v0.json` is stale after Wave-H1B (`dense_graph.hpp` `release_kernel_scratch()` added a `moe_scratch_pool()` reference, moving `dense` count `1 -> 2`). Left untouched per `TURIND8` Wave-73E file-isolation rules.
