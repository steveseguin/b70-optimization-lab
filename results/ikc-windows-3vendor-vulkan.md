# IKC Three-Vendor (Intel + NVIDIA + AMD) & Live Windows Vulkan Verification Receipt

**Machine:** `AI-5090` (Windows 11 x64 `10.0.26200.0`, Intel Core Ultra 7 265K, 3 live GPU vendors in one host)  
**Machine-readable receipt:** [`results/ikc-windows-3vendor-vulkan.json`](ikc-windows-3vendor-vulkan.json)  
**Hardware sheets:** [`playbook/hardware/intel-xe-lpg-265k.md`](../playbook/hardware/intel-xe-lpg-265k.md) · [`playbook/hardware/nvidia-titan-rtx.md`](../playbook/hardware/nvidia-titan-rtx.md) · [`playbook/hardware/amd-rx-9060-xt.md`](../playbook/hardware/amd-rx-9060-xt.md)

## 1. Three-Vendor Bit-Exact `ikc:layout/q8_0-planar@1` Hybrid Proof

One CPU pass packed both weight matrices once with [`spec/ikc/reference/ikc_q8_0_planar.h`](../spec/ikc/reference/ikc_q8_0_planar.h) (`q8p_1024x1024_packed.bin` `sha256=ea4158b9...`, `q8p_4096x4096_packed.bin` `sha256=85ad1c43...`). The exact same byte streams executed across **NVIDIA TITAN RTX (`sm_75`, CUDA)**, **AMD Radeon RX 9060 XT (`gfx1200`, OpenCL)**, and **Intel Core Ultra 7 265K Graphics (`8086:7D67`, OpenCL)** against the same FP64 CPU reference and `q8_planar_gemm_fp16_dpas_v0` oracle (`rel_l2 <= 5e-4`, `max_abs <= 3e-3`):

| Shape & Precision | vs FP64 (`max_abs` / `rel_l2`) | NVIDIA vs AMD | NVIDIA vs Intel | **`M=1..8` Invariance (all 3)** |
| --- | --- | --- | --- | --- |
| `1024×1024` FP32-act | `5.65e-6` / `1.28e-7` | **`0.0` (bit-exact)** | **`0.0` (bit-exact)** | **`0.0`** |
| `4096×4096` FP32-act | `3.83e-5` / `2.15e-7` | **`0.0` (bit-exact)** | **`0.0` (bit-exact)** | **`0.0`** |
| `1024×1024` FP16-act | `4.43e-3` / `1.81e-4` | **`0.0` (bit-exact)** | **`0.0` (bit-exact)** | **`0.0`** |
| `4096×4096` FP16-act | `1.09e-2` / `1.86e-4` | **`0.0` (bit-exact)** | **`0.0` (bit-exact)** | **`0.0`** |

All three GPU vendors match **bit-for-bit (`0.0` ULP)** across every `M=8` output element of both matrices (`8×1024 + 8×4096 = 40,960` FP32 outputs per precision; `8,192` for `1024×1024` and `32,768` for `4096×4096`). Note that FP32-act passes both `rel_l2` (`<= 5e-4`) and `max_abs` (`<= 3e-3`) oracle bounds, while FP16-act passes scale-invariant `rel_l2` (`1.81e-4`/`1.86e-4`) and exceeds `max_abs` (`4.43e-3`/`1.09e-2`) on the unnormalized `4×`-outlier synthetic activations. This proves same-byte cross-vendor kernel agreement on two synthetic matrix shapes, not full-model token parity or end-to-end heterogeneous model qualification.

## 2. Live Windows Vulkan `VK_KHR_pipeline_executable_properties` Audit (All 3 Vendors)

Minimal valid SPIR-V 1.0 compute shaders (`clean`: `data[gid] = data[gid]*1.5f + 0.25f`; `scratch`: runtime-indexed `float tmp[64]` loop) were compiled directly via `vulkan-1.dll` (`VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR`, zero `glslc` required) on all three Windows Vulkan ICDs and scanned with `python -I -S ikc/ikc.pyz scan <receipt.json> --profile vulkan`:

| GPU & Windows Vulkan ICD | `clean` stats observed | `scratch` (`float[64]`) stats observed | Spill stat exposed? | `ikc.pyz scan --profile vulkan` verdict |
| --- | --- | --- | --- | --- |
| **Intel Graphics `8086:7D67`** (`1.4.364`, `0x19642d`) | `Instruction Count=20`, `Scratch Memory Size=0` | `Instruction Count=701`, **`Scratch Memory Size=8192`** | **No** | **`UNSUPPORTED` (`rc=5`)** — *driver Vulkan statistics lack spill telemetry* |
| **AMD RX 9060 XT `1002:7590`** (`1.4.329`, LLPC) | `numUsedVgprs=2`, `numUsedSgprs=5`, `scratchMemUsageInBytes=0` | `numUsedVgprs=44`, **`scratchMemUsageInBytes=272`** | **No** | **`UNSUPPORTED` (`rc=5`)** — *driver Vulkan statistics lack spill telemetry* |
| **NVIDIA TITAN RTX `10DE:1E02`** (`1.4.341`) | `Register Count=16`, `Stack Size=0`, **`Local Memory Size=68719476736`** (`2^36`) | `Register Count=22`, `Stack Size=0`, **`Local Memory Size=68719476992`** (`2^36 + 256`) | **No** | **`UNSUPPORTED` (`rc=5`)** — *driver Vulkan statistics lack spill telemetry* |

### Key Real-World Driver Findings
1. **None of the three Windows Vulkan ICDs expose a `Spill Count` or `Spill Bytes` statistic** (unlike Linux Mesa ANV on Arc Pro B70). IKC's `vulkan` profile therefore **fails closed (`rc=5 / UNSUPPORTED`)** on all three Windows ICDs rather than false-passing — proving why authoritative spill auditing on Windows must use `--profile nvidia-cuda` (`ptxas -v`), `--profile amd-rocm` (HSACO ELF64), and `--profile intel-xe` (`ocloc`/`.zebin`).
2. **AMD LLPC scratch key:** Windows AMD Vulkan names scratch bytes `scratchMemUsageInBytes` (added to `tools/ikc/profiles/vulkan/__init__.py` `_SCRATCH_KEYS`).
3. **NVIDIA Windows Vulkan `Local Memory Size` aperture offset trap:** NVIDIA `1.4.341` reports `Local Memory Size = 68,719,476,736` (`0x1000000000` = `64 GiB`) even on a zero-local-memory clean shader, and `68,719,476,992` (`2^36 + 256`) on the `float[64]` shader — never treat NVIDIA Vulkan `Local Memory Size` as raw per-thread scratch bytes without subtracting the driver's base offset!

## 3. Intel Core Ultra 7 265K Xe-LPG Calibration Highlights

See [`playbook/hardware/intel-xe-lpg-265k.md`](../playbook/hardware/intel-xe-lpg-265k.md) for the complete table:
- **DDR5 PRNG bandwidth (`512 MiB`):** `ro` **`46.90 GB/s`** (`51.14` max), `wo` **`16.77 GB/s`**, `copy` **`29.95 GB/s`**, `triad` **`21.49 GB/s`**, `clEnqueueCopyBuffer` D2D **`62.53 GB/s`** (`64.57` @ `256 MiB`).
- **Cache sweep:** GPU L2/LLC plateau (`8–16 MiB`) peaks at **`919.2 GB/s` RO / `496.9 GB/s` RW**; shared Arrow Lake L3 (`32–64 MiB`) holds **`344–360 GB/s` RO** before dropping to DDR5 (`48.6–51.1 GB/s`).
- **Launch latency & unified transfer:** **`3.80 µs`** single sync median (`1.257 µs/k` host / `1.255 µs/k` GPU on 500-burst); pinned `256 MiB` H2D/D2H **`30.00 / 31.12 GB/s`** (`1 MiB`: **`66.45 / 73.75 GB/s`**).
