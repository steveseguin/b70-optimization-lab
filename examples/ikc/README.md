<!-- SPDX-License-Identifier: MIT-0 -->
# IKC External Consumer Adoption Kit (< 15 Minutes)

This directory contains zero-dependency, **MIT-0** (public-domain equivalent) consumer examples for external inference engines (`xe-serve`, `b-line`, `llama.cpp`, or custom OpenCL / SYCL / CUDA / ROCm / Vulkan backends) adopting the **Inference Kernel Contract (IKC)**.

None of these files depend on Arcane internals. All you need is:

1. `ikc/ikc.pyz` — single-file Python stdlib zipapp (`python3 -I -S ikc/ikc.pyz ...`).
2. The two portable C99 layout reference headers in `spec/ikc/reference/`:
   - `ikc_q8_0_planar.h` (`ikc:layout/q8_0-planar@1`)
   - `ikc_xetile16.h` (`xetile16_v0`)

---

## Files in this Kit

| File | Purpose | License |
| --- | --- | --- |
| `c99/ikc_consumer_example.c` | Standalone C99 packer + numerical oracle runner (passes `verify --cmd`, `check-layout --cmd`, and `check-oracle --cmd`) | `MIT-0` |
| `opencl/q8_0_planar_gemv.cl` | Portable OpenCL C GEMV kernel reading `ikc:layout/q8_0-planar@1` directly | `MIT-0` |
| `vulkan/q8_0_planar_gemv.comp` | Portable Vulkan GLSL 450 compute shader reading `ikc:layout/q8_0-planar@1` directly (zero vendor extensions) | `MIT-0` |
| `sycl/xetile16_gemv_ref.cpp` | Portable SYCL 2020 GEMV kernel reading coalesced `xetile16_v0` `Q4_K` tiles directly | `MIT-0` |
| `cuda/xetile16_q4_k_gemv.cu` | Portable CUDA / HIP kernel reading coalesced `xetile16_v0` `Q4_K` tiles directly (zero framework deps) | `MIT-0` |
| `metal/q8_0_planar_gemv.metal` | Portable Apple Metal (MSL 2.4+) GEMV kernel reading `ikc:layout/q8_0-planar@1` directly w/ `simd_sum` | `MIT-0` |
| `github-actions-ikc.yml` | Copy-pasteable ~20-line GitHub Actions CI gate (SARIF spill scan + layout + oracle) | `MIT-0` |

---

## 4-Step Integration Walkthrough

### Step 1 — Compile the Reference Consumer (Linux / WSL / Windows)

Linux / WSL (`gcc` or `clang`):
```bash
gcc -std=c99 -O2 -Wall -Wextra -Werror -Ispec/ikc/reference \
    examples/ikc/c99/ikc_consumer_example.c -o /tmp/ikc_consumer_example
```

Windows (`cl.exe` in a VS Developer Prompt):
```powershell
cl /nologo /TC /W4 /WX /O2 /I spec\ikc\reference `
   examples\ikc\c99\ikc_consumer_example.c /Fe:ikc_consumer_example.exe
```

### Step 2 — Audit Compiled Kernels for Register Spills (`ikc scan`)

Point `ikc.pyz scan` at your compiled device binary or compiler verbose build log (zero GPU required in CI):

```bash
# Intel Xe (ocloc / zeinfo / SYCL ELF, or raw ocloc/icpx compiler log via --log)
python3 -I -S ikc/ikc.pyz scan build/kernel.bin --profile intel-xe --sarif ikc-scan.sarif
python3 -I -S ikc/ikc.pyz scan --log build/ocloc.log --profile intel-xe --sarif ikc-scan.sarif
ocloc compile ... 2>&1 | python3 -I -S ikc/ikc.pyz scan --log - --profile intel-xe --sarif ikc-scan.sarif

# NVIDIA CUDA (nvcc --ptxas-options=-v log)
python3 -I -S ikc/ikc.pyz scan build/ptxas.log --profile nvidia-cuda --sarif ikc-scan.sarif

# AMD ROCm (amdgpu / hipcc / llvm-objdump log or HSACO)
python3 -I -S ikc/ikc.pyz scan build/kernel.hsaco --profile amd-rocm --sarif ikc-scan.sarif

# Vulkan (VK_KHR_pipeline_executable_properties JSON or compiler stats)
python3 -I -S ikc/ikc.pyz scan build/pipeline_stats.json --profile vulkan --sarif ikc-scan.sarif
```

`ikc scan` exits `0` on clean kernels (`PASS`), `0` with warnings on private/stack usage (`WARN`), and `1` on register spills (`FAIL`).

#### Verified 2-Command Intel oneAPI 2026.3.0 Check (Windows / Linux)

After sourcing oneAPI (`setvars.bat intel64 vs2022` on Windows or `source /opt/intel/oneapi/setvars.sh` on Linux), both reference GPU kernels in this kit compile and pass `ikc.pyz scan` with zero spills:

```bash
# 1) Compile OpenCL C 3.0 Q8_0 planar GEMV for BMG-G31 and gate both raw log + compiled binary
ocloc compile -file examples/ikc/opencl/q8_0_planar_gemv.cl -device bmg_g31 -options "-cl-std=CL3.0" -output q8_0_planar_gemv -output_no_suffix -out_dir /tmp \
  | python3 -I -S ikc/ikc.pyz scan --log - --profile intel-xe --exit-code 0 && python3 -I -S ikc/ikc.pyz scan /tmp/q8_0_planar_gemv.bin --profile intel-xe

# 2) Compile-check SYCL 2020 xetile16 Q4_K GEMV against spec/ikc/reference/ikc_xetile16.h
icpx -fsycl -std=c++20 -O2 -Ispec/ikc/reference -c examples/ikc/sycl/xetile16_gemv_ref.cpp -o /tmp/xetile16_gemv_ref.o
```

#### Cross-GPU Reference Compilation (CUDA / HIP & Vulkan)

```bash
# NVIDIA CUDA (zero framework headers; verified 0 spills via ikc.pyz scan --profile nvidia-cuda)
nvcc -O2 --ptxas-options=-v -c examples/ikc/cuda/xetile16_q4_k_gemv.cu -o /tmp/xetile16_q4_k_gemv.o 2> /tmp/ptxas.log
python3 -I -S ikc/ikc.pyz scan /tmp/ptxas.log --profile nvidia-cuda

# AMD HIP (same portable .cu source)
hipcc -O2 -c examples/ikc/cuda/xetile16_q4_k_gemv.cu -o /tmp/xetile16_q4_k_gemv.o

# Vulkan GLSL 450 compute shader (core GLSL 450, zero vendor extensions)
glslc -fshader-stage=compute examples/ikc/vulkan/q8_0_planar_gemv.comp -o /tmp/q8_0_planar_gemv.spv

# Apple Metal (MSL 2.4+, macOS / iOS)
xcrun -sdk macosx metal -std=metal2.4 -c examples/ikc/metal/q8_0_planar_gemv.metal -o /tmp/q8_0_planar_gemv.air
```

### Step 3 — One-Command Full Verification (`ikc verify --cmd`)

Run **every** built-in layout gate (`q8_0-planar` + `xetile16`) and **every** built-in numerical oracle (all 8 FP64/0-ULP oracles) in a single CI command:

```bash
python3 -I -S ikc/ikc.pyz verify --cmd /tmp/ikc_consumer_example
python3 -I -S ikc/ikc.pyz verify --cmd /tmp/ikc_consumer_example --json
```

Or run individual layout and oracle gates directly:

Verify your engine's weight packer against every built-in golden vector (including NaN/Inf/subnormal scale bit-preservation and multi-tile `32x512` band strides):

```bash
python3 -I -S ikc/ikc.pyz check-layout q8_0-planar --cmd /tmp/ikc_consumer_example
python3 -I -S ikc/ikc.pyz check-layout xetile16    --cmd /tmp/ikc_consumer_example
```

Protocol for your own engine CLI:
```text
<CMD> pack|unpack <TYPE> <N> <K> <in_path> <out_path>
```

### Step 4 — Verify Cross-Engine Numerical Parity (`ikc check-oracle --cmd`)

List built-in golden numerical oracles (both `EXACT` 0-ULP and `BOUNDED` FP64-reference + `M=1..8` row-invariance contracts):

```bash
python3 -I -S ikc/ikc.pyz check-oracle --list
```

Run your engine harness against each oracle:

```bash
python3 -I -S ikc/ikc.pyz check-oracle --oracle q8_0_planar_gemv_exact_v0   --cmd /tmp/ikc_consumer_example
python3 -I -S ikc/ikc.pyz check-oracle --oracle q8_0_planar_gemv_fp32_v0    --cmd /tmp/ikc_consumer_example
python3 -I -S ikc/ikc.pyz check-oracle --oracle q8_0_planar_gemm_m1_8_v0    --cmd /tmp/ikc_consumer_example
python3 -I -S ikc/ikc.pyz check-oracle --oracle xetile16_q4_k_gemv_fp32_v0  --cmd /tmp/ikc_consumer_example
python3 -I -S ikc/ikc.pyz check-oracle --oracle xetile16_q4_0_gemv_fp32_v0  --cmd /tmp/ikc_consumer_example
python3 -I -S ikc/ikc.pyz check-oracle --oracle xetile16_q6_k_gemv_fp32_v0   --cmd /tmp/ikc_consumer_example
python3 -I -S ikc/ikc.pyz check-oracle --oracle xetile16_mxfp8_gemv_fp32_v0  --cmd /tmp/ikc_consumer_example
python3 -I -S ikc/ikc.pyz check-oracle --oracle xetile16_iq4_xs_gemv_fp32_v0 --cmd /tmp/ikc_consumer_example
```

Add `--json` for machine-readable receipts. Protocol for your own engine harness:
```text
<CMD> <ORACLE_ID> <M> <N> <K> <packed_weights_path> <activations_f32_path> <output_f32_path>
```

- `packed_weights_path`: weights packed in the oracle's declared IKC layout (`ikc:layout/q8_0-planar@1` or `xetile16_v0`).
- `activations_f32_path`: `M * K` little-endian IEEE-754 `float32` values in row-major `[M][K]` order.
- `output_f32_path`: your runner writes `M * N` little-endian IEEE-754 `float32` values in row-major `[M][N]` order.

---

## Adding to Your Repository CI

Copy `examples/ikc/github-actions-ikc.yml` into your own repository's `.github/workflows/ikc.yml` and point the three commands at your build artifact, layout packer, and kernel runner.
