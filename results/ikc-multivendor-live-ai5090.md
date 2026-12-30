# Live Multi-Vendor IKC Qualification on AI-5090 (Post-#775 / Post-#789)

- **Date (UTC):** `2026-12-30T11:06:48Z` – `2026-12-30T11:06:55Z`
- **Machine-readable receipt:** [ikc-multivendor-live-ai5090.json](ikc-multivendor-live-ai5090.json)
- **Standalone scanner tested:** `ikc/ikc.pyz` (`110,875` bytes, SHA-256 `c6de5ebbd1032bc2555ecd86b685c8112e3bc8acadba94e90fed48a1eb9419e3`, post-`#775` / post-`#789`)
- **Profiles covered:** [nvidia-cuda](../tools/ikc/profiles/nvidia-cuda/__init__.py) · [amd-rocm](../tools/ikc/profiles/amd-rocm/__init__.py) · [vulkan](../tools/ikc/profiles/vulkan/__init__.py) · [intel-xe](../tools/ikc/profiles/intel-xe/__init__.py)
- **Verdict:** **PASS** (`passed: true` across all 4 IKC profiles on real compiled kernels from 3 GPU vendors in one Windows 11 host)

## 1. Host Hardware, Drivers, and Toolchain Inventory

| Component | Identity / Version | Status |
|---|---|---|
| Host OS / Python | Windows 11 (`10.0.26200`), AMD64, Python `3.12.10` | Active |
| **NVIDIA GPU** | NVIDIA TITAN RTX (`PCI\VEN_10DE&DEV_1E02`, `0000:02:00.0`, `sm_75`, 24,576 MiB) — driver `610.47` (`32.0.16.1047`) | **Live verified** |
| **AMD GPU** | AMD Radeon RX 9060 XT (`PCI\VEN_1002&DEV_7590`, RDNA 4 `gfx1200`) — driver `32.0.22042.14002` / OpenCL `3661.0 (PAL,LC)` | **Live verified** |
| **Intel GPU** | Intel(R) Graphics Xe-LPG (`PCI\VEN_8086&DEV_7D67`) — driver `32.0.101.9261` / OpenCL `3.0 NEO` | **Live verified** |
| CUDA Toolchain (on PATH) | `nvcc V12.9.41`, `ptxas V12.9.41`, `cuobjdump V12.9.26` (+ VS 2022 `cl.exe` via `vcvars64.bat`) | **Installed** |
| Vulkan / OpenCL Runtimes | System `vulkan-1.dll`, `vulkaninfo.exe`, `OpenCL.dll` (`amd_comgr_3.dll` + Intel NEO) | **Installed** |
| Intel `ocloc` (staged) | `ocloc.exe` `32.0.101.9176 (26.43)` (local staged compiler) | **Staged** |
| Absent Standalone Toolchains | `glslc`, `glslangValidator`, `spirv-val`, `spirv-as`, `hipcc`, `amdclang++`, `llvm-objdump` | **Not installed** |

### Live-Verified vs Toolchain-Absent Separation
- **Live-verified authoritative spill scanning:** `nvidia-cuda` (`ptxas -v` + `cuobjdump -res-usage` `#775`), `amd-rocm` (real `gfx1200` AMDGPU HSACO ELF64 via Windows `OpenCL.dll` / `amd_comgr_3.dll`; standalone `hipcc`/`amdclang++` absent), and `intel-xe` (real `mtl-h` `.zebin` via staged `ocloc` + OpenCL NEO ELF64 binary).
- **Live-verified fail-closed scanning:** `vulkan` (minimal valid SPIR-V 1.0 compute shaders compiled live via `vulkan-1.dll` across all 3 Windows Vulkan ICDs; `glslc`/`glslangValidator`/`spirv-val` absent; none of the 3 Windows ICDs expose `Spill Count` or `Spill Bytes`, so IKC correctly fails closed with `rc=5 / unsupported`).

## 2. NVIDIA CUDA (`--profile nvidia-cuda`, `sm_75`, Post-#775 Live Proof)

Fresh `.cubin` images were compiled with `nvcc -arch=sm_75 -O3 --ptxas-options=-v -cubin` (plus `--maxrregcount=24` for the forced-spill variant) and inspected with `cuobjdump -res-usage`:

| Variant (`cubin` SHA-256) | Log Source | Exit | Status | `spill_bytes` | `stack_frame_bytes` | Contract Check |
|---|---|---:|---|---|---:|---|
| `nv_clean` (`6eee16a40b2e…`, `4,008` B) | `ptxas -v` | `0` | **PASS** | `0` (`pass`) | `0` | Clean kernel: authoritative `0` spills |
| `nv_spill` (`16ec8703d8ab…`, `28,072` B) | `ptxas -v` (`--maxrregcount=24`) | `1` | **FAIL** | **`2,088`** (`fail`) | `464` | Real positive spill (`960` B stores + `1,128` B loads) |
| `nv_stack` (`bc228e0a5e69…`, `7,976` B) | `ptxas -v` | `0` | **WARN** | `0` (`pass`) | `64` | Explicit local stack frame only, `0` spills |
| `nv_clean` (`6eee16a40b2e…`) | `cuobjdump -res-usage` | `0` | **PASS** | **`null` (`unsupported`)** | `0` | **#775 live proof:** `STACK:0 LOCAL:0` never fabricates `spill_bytes=0` |
| `nv_spill` (`16ec8703d8ab…`) | `cuobjdump -res-usage` | `0` | **WARN** | **`null` (`unsupported`)** | `464` | **#775 live proof:** hides `2,088` B spill inside `STACK:464` → honest `null` |
| `nv_stack` (`bc228e0a5e69…`) | `cuobjdump -res-usage` | `0` | **WARN** | **`null` (`unsupported`)** | `64` | **#775 live proof:** non-zero `STACK:64` stays `null/unsupported` |

### Live `#775` `ikc compare` Unknown-vs-Zero Regression Gate

| Comparison (`ikc.pyz compare --json`) | Exit | Status | Observed Reason |
|---|---:|---|---|
| `nv_clean.ptxas` (`0`) vs `nv_clean.cuobj` (`null`) | **`5`** | **`unsupported`** | `spill coverage is unsupported on baseline or candidate; unknown cannot pass against known zero` |
| `nv_clean.cuobj` (`null`) vs `nv_clean.ptxas` (`0`) | **`5`** | **`unsupported`** | `spill coverage is unsupported on baseline or candidate; unknown cannot pass against known zero` |
| `nv_clean.ptxas` (`0`) vs `nv_spill.ptxas` (`2,088`) | **`1`** | **`fail`** | Real spill regression caught (`0` → `2,088` bytes) |
| `nv_clean.ptxas` (`0`) vs `nv_clean.ptxas` (`0`) | **`0`** | **`pass`** | Known-zero vs known-zero passes |

## 3. AMD RDNA 4 (`--profile amd-rocm`, `gfx1200`, Live OpenCL → HSACO ELF64, Post-#789)

Real `CL_PROGRAM_BINARIES` ELF64 AMDGPU code objects compiled live on RX 9060 XT (`gfx1200`, `OpenCL 2.0 AMD-APP 3661.0 (PAL,LC)` / `amd_comgr_3.dll`; standalone `hipcc`/`amdclang++` absent on host). Raw ELF `.note` (`AMDGPU`, type `32`, MessagePack) inspection confirms that live `amd_comgr_3.dll` explicitly emits **both** `.sgpr_spill_count` and `.vgpr_spill_count` (plus `.private_segment_fixed_size`; no explicit `.spill_bytes` key), satisfying the `#789` complete-coverage requirement for certifying `spill_bytes=0 / pass`:

| Artifact (HSACO ELF64 SHA-256) | Size | Raw `.note` Metadata Fields Present (`.sgpr` / `.vgpr` / `.private`) | Exit | Status | `spill_bytes` | `spill_registers` (`sgpr` / `vgpr`) | `scratch_bytes` |
|---|---:|---|---:|---|---|---:|---:|
| `amd_clean.hsaco` (`2187aec0b6f3…`) | `4,928` B | `.sgpr_spill_count=0`, `.vgpr_spill_count=0`, `.private_segment_fixed_size=0` | `0` | **PASS** | `0` (`pass`) | `0` (`0` / `0`) | `0` |
| `amd_spill.hsaco` (`005ac7bc3500…`) | `60,864` B | `.sgpr_spill_count=0`, `.vgpr_spill_count=133`, `.private_segment_fixed_size=316` | `1` | **FAIL** | **`null` (`fail`)** | **`133`** (`0` / `133`) | `316` |
| `amd_scratch.hsaco` (`a0f3d068712c…`) | `15,568` B | `.sgpr_spill_count=0`, `.vgpr_spill_count=0`, `.private_segment_fixed_size=260` | `0` | **WARN** | `0` (`pass`) | `0` (`0` / `0`) | `260` |

Live `ikc.pyz compare` across the RX 9060 XT artifacts: `clean vs clean → rc=0 (pass)`, `clean vs spill → rc=1 (fail)`, `clean vs scratch → rc=0 (warn)`. Synthetic partial-coverage cases (single-counter zero, scratch-only, mixed complete+partial) are regression-gated to `spill_bytes=null/unsupported` and `ikc compare → rc=5` in [test_ikc_offline_profiles.py](../arcane/tests/test_ikc_offline_profiles.py).

## 4. Live 3-Vendor Windows Vulkan (`--profile vulkan`, `VK_KHR_pipeline_executable_properties`)

Minimal valid SPIR-V 1.0 compute shaders (`clean` and `scratch` `float[64]`) compiled directly via `vulkan-1.dll` (`VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR`, no `glslc` required) across all three Windows ICDs, plus raw `.spv` fail-closed verification:

| Artifact / Windows Vulkan ICD | SHA-256 | Driver-Exposed Stats Observed | Exit | Verdict |
|---|---|---|---:|---|
| `minimal_header.spv` (raw SPIR-V) | `98065727a1ab…` | *(raw SPIR-V, no driver-JIT stats)* | **`5`** | **`unsupported`** (`raw SPIR-V has no driver-JIT statistics; spirv-val is not a spill probe`) |
| Intel `8086:7D67` `clean` / `scratch` | `404eae2f8bab…` / `e6b05e57a160…` | `Instruction Count=20/701`, `Scratch Memory Size=0/8192` | **`5`** | **`unsupported`** (`driver Vulkan statistics lack spill telemetry`) |
| AMD `1002:7590` `clean` / `scratch` | `923129984d3a…` / `3cec84226cc2…` | `numUsedVgprs=2/44`, `scratchMemUsageInBytes=0/272` | **`5`** | **`unsupported`** (`driver Vulkan statistics lack spill telemetry`) |
| NVIDIA `10DE:1E02` `clean` / `scratch` | `7d713bfa516d…` / `89519f4b53a1…` | `Register Count=16/22`, `Stack Size=0/0`, `Local Memory Size=2^36 / 2^36+256` | **`5`** | **`unsupported`** (`driver Vulkan statistics lack spill telemetry`) |

## 5. Intel Xe-LPG (`--profile intel-xe`, `8086:7D67`, `mtl-h` AOT + OpenCL NEO)

| Artifact / Compilation Route | Size / SHA-256 | Exit | Status | Observed Metrics |
|---|---|---:|---|---|
| `xe_clean.bin` (staged `ocloc 32.0.101.9176`, `-device mtl-h`) | `7,128` B / `09a330f65437…` | `0` | **PASS** | `simd_size=32`, `grf_count=128`, `spill_bytes=0`, `ptmb=false` |
| `xe_spill.bin` (staged `ocloc 32.0.101.9176`, `-device mtl-h`) | `148,632` B / `36488613756a…` | `1` | **FAIL** | `simd_size=8`, `grf_count=128`, **`spill_bytes=2432`**, **`ptmb=true`**, `spills=1` |
| `xe_opencl_clean.bin` (live `OpenCL.dll` `3.0 NEO` `32.0.101.9261`) | `5,952` B / `352de2cac496…` | `0` | **PASS** | ELF64 `.zebin` (`7f454c46…`), `simd_size=32`, `grf_count=128`, `spill_bytes=0` |
