# IKC Windows + Live NVIDIA & AMD Verification Receipt

**Machine:** `AI-5090` (Windows 11 x64 `10.0.26200.0`, Python `3.12.10`, MSVC `19.44.35215 x64`)  
**Machine-readable receipt:** [`results/ikc-windows-nvidia-amd.json`](ikc-windows-nvidia-amd.json)  
**Hardware sheets:** [`playbook/hardware/nvidia-titan-rtx.md`](../playbook/hardware/nvidia-titan-rtx.md) · [`playbook/hardware/amd-rx-9060-xt.md`](../playbook/hardware/amd-rx-9060-xt.md)

## 1. Windows Portability & Zero-SYCL C Loader Verification

| Component | Toolchain / Command | Result |
| --- | --- | --- |
| Standalone `ikc/ikc.pyz` (`109,520` B, SHA-256 `b66a8e39...`) | `python -I -S ikc/ikc.pyz check --demo`, `check-layout --list`, `check-layout q8_0-planar`, `check-layout xetile16` | **4/4 PASS** (`rc=0`) |
| Pure C99 layout packers (`test_ikc_layouts_c99.c`) | MSVC `cl 19.44.35215 x64` `/std:c11 /W4 /WX /O2` | **0 warnings, 494/494 checks PASS** |
| Zero-SYCL Level Zero Windows loader (`tier_b_zebin_abi.hpp`) | MSVC `cl` `/std:c++20 /EHsc /W4 /WX /O2` (`LoadLibraryA("ze_loader.dll")` + `GetProcAddress` + `FreeLibrary`) | **0 warnings; loaded `System32\ze_loader.dll`, resolved 16/16 `ze*` symbols, clean `FreeLibrary`** |
| Tier B host CPU facades (`arcane_tier_b_v0`, `arcane_tier_b_q8p`) | MSVC `cl` `/std:c++20 /EHsc /W4 /WX /O2 /fp:precise` | **36,435/36,435 (`v0`) + 33,098/33,098 (`q8p`) PASS** |
| Python test & staging suite on Windows | `lint_core.py`, `test_stage_pages.py`, `test_ikc_*.py`, `stage-pages.py --dry-run` | **0 lint errors, 22/22 stage tests, 277 IKC tests PASS (7 skipped)** |

*Caveat on `tier_b_zebin_abi.hpp`:* Level Zero SDK headers are not installed on `AI-5090`, so compilation used a minimal scratch-only `level_zero/ze_api.h` declaration stub while live execution verified dynamic loading of the real system `C:\Windows\System32\ze_loader.dll` (zero link dependency on `libsycl` or `ze_loader.lib`).

## 2. Live Static Profile Scans (`ikc.pyz scan`)

### NVIDIA (`--profile nvidia-cuda`, CUDA `12.9.41` `sm_75`, `cuobjdump 12.9.26`)

| Artifact | Tool | Verdict | Exit | `spill_bytes` | `stack_frame_bytes` | Notes |
| --- | --- | --- | ---: | --- | ---: | --- |
| `nv_clean.ptxas.log` | `nvcc --ptxas-options=-v` | **PASS** | `0` | `0` (`pass`) | `0` | `38` regs |
| `nv_spill.ptxas.log` | `nvcc --maxrregcount=24 --ptxas-options=-v` | **FAIL** | `1` | **`2088`** (`fail`) | `464` | `24` regs, `960` B stores + `1,128` B loads |
| `nv_stack.ptxas.log` | `nvcc --ptxas-options=-v` | **WARN** | `0` | `0` (`pass`) | `64` | `46` regs, explicit stack only |
| `nv_clean.cuobj.log` | `cuobjdump -res-usage` | **PASS** | `0` | `0` (`pass`) | `0` | `REG:38 STACK:0 LOCAL:0` |
| `nv_spill.cuobj.log` | `cuobjdump -res-usage` | **WARN** | `0` | **`null` (`unsupported`)** | `464` | `cuobjdump` hides the 2,088 B spill inside `STACK:464` — honest `null`, never fake `0` |
| `nv_stack.cuobj.log` | `cuobjdump -res-usage` | **WARN** | `0` | **`null` (`unsupported`)** | `64` | Non-zero `STACK:64` cannot prove 0 spills from `cuobjdump` alone |

### AMD (`--profile amd-rocm`, RDNA 4 `gfx1200`, OpenCL `3661.0 (PAL,LC)` / `amd_comgr_3.dll`)

Real `CL_PROGRAM_BINARIES` ELF64 code objects (`amdhsa.target: amdgcn-amd-amdhsa--gfx1200`, `amdhsa.version: [1, 2]`):

| Artifact | Verdict | Exit | `spill_bytes` | `spill_registers` | `scratch_bytes` | Notes |
| --- | --- | ---: | --- | ---: | ---: | --- |
| `amd_clean.hsaco` | **PASS** | `0` | `0` (`pass`) | `0` | `0` | `54` VGPRs, `13` SGPRs |
| `amd_spill.hsaco` | **FAIL** | `1` | **`null` (`fail`)** | **`205`** | `476` | `256` VGPRs; AMDGPU metadata reports register count, not spill bytes — honest `null` |
| `amd_scratch.hsaco` | **WARN** | `0` | `0` (`pass`) | `0` | `260` | `5` VGPRs, `16` SGPRs, dynamic private array |

*Vulkan caveat:* Both GPUs advertise `VK_KHR_pipeline_executable_properties` (`NVIDIA 1.4.341`, `AMD 1.4.329 LLPC`), but `glslc` is not installed on this host, so live AMD static scanning used real `gfx1200` HSACO ELF64 binaries under `--profile amd-rocm`.

## 3. Calibrated Hardware Comparison (512 MiB PRNG Working Set)

| Metric | NVIDIA TITAN RTX (`sm_75`) | AMD Radeon RX 9060 XT (`gfx1200`) |
| --- | ---: | ---: |
| GDDR6 Read ceiling (`ro` median / max) | **606.15 / 606.90 GB/s** | **316.45 / 316.57 GB/s** (`98.9%` of 320 GB/s) |
| GDDR6 Write ceiling (`wo` median / max) | **577.98 / 585.14 GB/s** | **295.48 / 297.36 GB/s** |
| Copy / Triad (`512 MiB` median) | `539.19 / 565.15 GB/s` | `291.81 / 297.52 GB/s` |
| Runtime D2D copy (`512 MiB` / `256 MiB`) | `548.37 / 547.87 GB/s` | `296.63 / 298.40 GB/s` (HIP `290.80`) |
| Peak cache RO / RW | `7,946.8 / 3,970.2 GB/s` (`6 MiB` L2, cyclic `<=16 MiB`) | `6,078.7 / 4,002.2 GB/s` (`4 MiB` L2); `1,095.8 / 850.7 GB/s` (`32 MiB` IC) |
| Single sync launch latency (median) | **6.40 µs** | **72.55 µs** (WDDM OpenCL sync) |
| 500-kernel burst (host / GPU) | `5.10 / 5.08 µs/k` | `0.401 / 1.879 µs/k` |
| Pinned PCIe `256 MiB` H2D / D2H | **12.84 / 13.17 GB/s** (`22.60` bidir, Gen3 x16) | **1.775 / 1.632 GB/s** (HIP `1.754 / 1.631`; slot-limited despite PnP Gen5 x16) |

## 4. Live Cross-Vendor Hybrid Proof (`ikc:layout/q8_0-planar@1`)

A single CPU pass packed both weight matrices once using [`spec/ikc/reference/ikc_q8_0_planar.h`](../spec/ikc/reference/ikc_q8_0_planar.h) (bijection verified). The **exact same packed byte streams** (`q8p_1024x1024_packed.bin` `sha256=ea4158b9...`, `q8p_4096x4096_packed.bin` `sha256=85ad1c43...`) were uploaded to both NVIDIA TITAN RTX (CUDA) and AMD Radeon RX 9060 XT (OpenCL) and compared against the same FP64 CPU reference and IKC BOUNDED oracle (`q8_planar_gemm_fp16_dpas_v0`: `rel_l2 <= 0.0005`, `max_abs <= 0.003`):

| Shape & Precision | NVIDIA vs FP64 (`max_abs` / `rel_l2`) | AMD vs FP64 (`max_abs` / `rel_l2`) | **AMD vs NVIDIA (`M=8`)** | **`M=1..8` Invariance** | Oracle Verdict |
| --- | --- | --- | --- | --- | --- |
| `1024×1024` FP32-act | `5.65e-6` / `1.28e-7` | `5.65e-6` / `1.28e-7` | **`0.0` / `0.0` (bit-exact)** | **`0.0` (both)** | **PASS** (`rel_l2` & `max_abs`) |
| `4096×4096` FP32-act | `3.83e-5` / `2.15e-7` | `3.83e-5` / `2.15e-7` | **`0.0` / `0.0` (bit-exact)** | **`0.0` (both)** | **PASS** (`rel_l2` & `max_abs`) |
| `1024×1024` FP16-act | `4.43e-3` / `1.81e-4` | `4.43e-3` / `1.81e-4` | **`0.0` / `0.0` (bit-exact)** | **`0.0` (both)** | `rel_l2` **PASS** (`<= 5e-4`)* |
| `4096×4096` FP16-act | `1.09e-2` / `1.86e-4` | `1.09e-2` / `1.86e-4` | **`0.0` / `0.0` (bit-exact)** | **`0.0` (both)** | `rel_l2` **PASS** (`<= 5e-4`)* |

*\*FP16-act `max_abs` note:* The synthetic test activations include unnormalized `4×` outlier entries whose output magnitudes reach ~`25` (`K=1024`) to ~`50` (`K=4096`), so absolute FP16-input quantization noise scales linearly with `||y||` (failing the `0.003` `max_abs` bound at `0.004429` / `0.010909`) while scale-invariant `rel_l2` stays `1.81e-4–1.86e-4` (`2.7×` below the `5e-4` bound). Across both matrices at `M=8` (`8×1024 + 8×4096 = 40,960` FP32 outputs per precision; `8,192` for `1024×1024` and `32,768` for `4096×4096`), **AMD RDNA 4 and NVIDIA Turing match bit-for-bit (`0.0` ULP)**. Note that the simple reference `q8_0-planar` GEMV kernel reaches `225.12 GB/s` (`37.1%` of TITAN RTX's `606.15 GB/s` measured read ceiling) and `77.70 GB/s` (`24.6%` of RX 9060 XT's `316.45 GB/s` read ceiling) — keep kernel effective bandwidth separate from the synthetic PRNG streaming calibration (`98.9%` of `320 GB/s` on RX 9060 XT). Cross-vendor kernel bit-equality on two synthetic shapes proves layout/kernel agreement, not full-model token parity or end-to-end heterogeneous model qualification.
