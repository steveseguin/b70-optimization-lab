# Hardware Reference: AMD Radeon RX 9060 XT (RDNA 4, `gfx1200`)

Calibrated silicon, memory, PCIe, and toolchain ceilings for the AMD Radeon RX 9060 XT (RDNA 4, AMDGPU ISA `gfx1200`) measured live on Windows x64 (`AI-5090`). Load this sheet alongside the hardware-agnostic `playbook/PATTERNS.md` and `playbook/ANTI-PATTERNS.md` before designing or auditing AMD compute kernels under IKC.

## 1. Identity, Topology & Operating Point

- **Device:** AMD Radeon RX 9060 XT (`PCI 1002:7590`), PCI BDF `0000:85:00.0` (bus `133`).
- **Compute / memory geometry:** RDNA 4 `gfx1200`, `16` OpenCL Work-Group Processors (`32` CUs), native `wave32` wavefront width, `16 GiB` GDDR6 (`17,095,983,104 B` / `15.92 GiB` usable OpenCL global memory, `128`-bit bus, `320 GB/s` theoretical pin bandwidth), `32 KiB` LDS (`CL_DEVICE_LOCAL_MEM_SIZE`) per work-group, max `256` work-items per work-group in OpenCL default query, `2620 MHz` max reported OpenCL engine clock.
- **Software stack (measured node):** Windows 11 x64 (`10.0.26200.0`), AMD Windows driver `32.0.22042.14002`, OpenCL `2.1 AMD-APP (3661.0)` (`3661.0 (PAL,LC)`), AMD HIP runtime `amdhip64_7.dll`, AMD Code Object Manager `amd_comgr_3.dll`, Vulkan `1.4.329` (`25.20.42.14 (LLPC)` with `VK_KHR_pipeline_executable_properties` supported).
- **PCIe link reporting trap (CRITICAL on this host):** Windows PnP reports `CurrentLinkSpeed = 5, CurrentLinkWidth = 16` (PCIe Gen5 x16), yet **real measured host transfers cap at `1.775 GB/s` H2D / `1.632 GB/s` D2H in OpenCL AND `1.754 GB/s` H2D / `1.631 GB/s` D2H in HIP (`amdhip64_7.dll`)**. The two independent runtimes agree within `1.2%`, proving a real physical secondary-slot/PCH/riser transfer bottleneck on this host despite OS-reported Gen5 x16 link status. Never size host-streaming or multi-GPU offload plans from OS PCIe link properties without measuring pinned H2D/D2H.

## 2. Sustained DRAM & Copy Bandwidth (`512 MiB`, 5 warmup + 20 reps)

Measured on an idle card with **incompressible high-entropy PRNG fill** (`uint32_t` xorshift/splitmix) to defeat RDNA 4 delta color compression (DCC).

| Operation (`512 MiB` working set) | Median GB/s | Max GB/s | Interpretation |
| --- | ---: | ---: | --- |
| `ro` (read-only streaming `uint4`) | **316.45** | 316.57 | **Physical GDDR6 read ceiling** (**`98.9%`** of `320 GB/s` pin rate) |
| `wo` (write-only streaming `uint4`) | **295.48** | 297.36 | **Physical GDDR6 write ceiling** |
| `copy` (1R + 1W streaming) | **291.81** | 293.60 | Combined read+write kernel throughput |
| `triad` (2R + 1W streaming) | **297.52** | 298.07 | Combined 2R+1W kernel throughput |
| `clEnqueueCopyBuffer` D2D (`512 MiB`) | **296.63** | 297.43 | Runtime D2D copy (`256 MiB`: `298.40 GB/s`; HIP `hipMemcpy` D2D `256 MiB`: `290.80 GB/s`) |

**Bandwidth rules:**
- Use **`316.45 GB/s`** as the cold single-pass GDDR6 read roofline and **`295.48 GB/s`** as the write ceiling.
- High-entropy PRNG fill is mandatory; RDNA 4 memory compression inflates uniform or affine fills.

## 3. Cache Hierarchy Sweep

Measured across increasing working-set sizes with repeated read-only (`ro`) and read-write (`rw`) OpenCL streaming kernels (medians in GB/s):

| Working set | Regime | Read-only (GB/s) | Read-write (GB/s) |
| --- | --- | ---: | ---: |
| `4–64 KiB` | Small-grid launch-bound sets | `17.8 – 284.7` | `35.6 – 567.2` |
| `256 KiB` | L1 / L2 ramp | `1,101.9` | `2,030.6` |
| `1–4 MiB` | **L2** plateau (`4 MiB` L2) | `3,410.0 – 6,078.7` | `2,181.4 – 4,002.2` |
| `8–16 MiB` | L2 → **Infinity Cache** transition | `2,451.4 – 3,126.9` | `1,031.5 – 1,989.5` |
| `24–32 MiB` | **Infinity Cache** (`32 MiB` L3) | `991.5 – 1,095.8` | `809.2 – 850.7` |
| `48–64 MiB` | Partial Infinity Cache reuse | `888.8 – 929.7` | `589.3 – 741.4` |
| `128 MiB` | Mostly DRAM | `427.3` | `296.3` |
| `256–512 MiB` | **Steady-state GDDR6** | `316.3 – 316.7` | `288.3 – 292.2` |

- **Effective cache targets:** keep hot activation/reduction tiles `<= 4 MiB` for the `~3.4–6.1 TB/s` L2 plateau, and keep active working sets `<= 32 MiB` to stay on the `~1.0–1.1 TB/s` Infinity Cache tier (`3.2×–3.5×` faster than GDDR6).

## 4. Launch, Synchronization & PCIe Transfer Costs

| Metric | Measured value | Notes |
| --- | ---: | --- |
| Single empty kernel `enqueue + clFinish` (median) | **`72.55 µs`** | min `38.00`, p90 `80.20`, max `165.20 µs` (Windows WDDM synchronous finish latency) |
| Queued burst (`N=500` empty kernels) host enqueue | **`0.401 µs/k`** | GPU elapsed **`1.879 µs/k`** — **batch submits aggressively; never sync per kernel** |
| Pinned PCIe H2D / D2H (`256 MiB`, OpenCL) | **`1.775 / 1.632 GB/s`** | Confirmed by HIP `amdhip64_7.dll`: **`1.754 / 1.631 GB/s`** (`16 MiB`: `1.774 / 1.650`; `64 MiB`: `1.775 / 1.636`) |
| Pageable PCIe H2D / D2H (`256 MiB`, OpenCL) | `1.767 / 1.618 GB/s` | Slot-limited on this host (`4 KiB` pinned H2D: `2.74 µs`, `1.495 GB/s`) |

- **Design implication:** synchronizing after every small decode kernel on Windows OpenCL/PAL costs **`~72.6 µs`** per sync, whereas pipelining kernels into an in-order queue drops dispatch cost to **`1.88 µs/k`** GPU / **`0.40 µs/k`** host (**`38.6×`** lower overhead).

## 5. Toolchain Ceilings & IKC Static Audit Laws (`gfx1200` HSACO ELF64)

Verified live on Windows by compiling real OpenCL C kernels on `3661.0 (PAL,LC)` (`amd_comgr`), dumping raw `CL_PROGRAM_BINARIES` ELF64 (`amdhsa.target: amdgcn-amd-amdhsa--gfx1200`, `amdhsa.version: [1, 2]` MessagePack note), and scanning directly with `ikc/ikc.pyz scan --profile amd-rocm`:

- **VGPR ceiling & spill behavior:** `gfx1200` provides `256` VGPRs per lane. A kernel holding `180` live floats fits in `181` VGPRs with `0` spills; pushing past `256` live values (`float v[300]`) spills heavily (`256` VGPRs, **`205` VGPR spills**, `476 B` scratch).
- **Live scan verification (`ikc.pyz scan --profile amd-rocm`):**
  - `amd_clean.hsaco` (`q8_0_planar_gemm_clean`, 54 VGPRs, 13 SGPRs, 0 spills, 0 scratch): **`PASS`** (`rc=0`, `spill_bytes=0`).
  - `amd_spill.hsaco` (`q8_0_planar_spill`, 256 VGPRs, 9 SGPRs, 205 VGPR spills, 476 B scratch): **`FAIL`** (`rc=1`, `spill_registers=205`, `scratch_bytes=476`, `spill_bytes={"value": null, "status": "fail"}` — honest `null` because AMDGPU MessagePack v1.2 reports register spill counts rather than an explicit spill-byte field).
  - `amd_scratch.hsaco` (`q8_0_planar_scratch`, 5 VGPRs, 16 SGPRs, 0 spills, 260 B private scratch from dynamically indexed array): **`WARN`** (`rc=0`, `spill_bytes=0`, `scratch_bytes=260`).
- **FP16 OpenCL C requirement:** using `half` conversions (`convert_half_rte`) in AMD OpenCL C requires `#pragma OPENCL EXTENSION cl_khr_fp16 : enable` (build fails with `-11` without it).

## 6. Cross-Vendor `q8_0-planar` Verification Summary

On the exact same CPU-packed `ikc:layout/q8_0-planar@1` weights (`spec/ikc/reference/ikc_q8_0_planar.h`) tested jointly with NVIDIA TITAN RTX:

- **`1024×1024` (`1.06 MiB` packed, `M=1..8`):** FP32-act `max_abs = 5.65e-6`, `rel_l2 = 1.28e-7`, `M=1` `15.64 µs` (`71.8 GB/s`); FP16-act `rel_l2 = 1.81e-4`; `M=1..8` row invariance = **`0.0`** (bit-exact).
- **`4096×4096` (`17.00 MiB` packed, `M=1..8`):** FP32-act `max_abs = 3.83e-5`, `rel_l2 = 2.15e-7`, `M=1` `229.84 µs` (`77.7 GB/s`, simple single-wavefront-per-row reference kernel); FP16-act `rel_l2 = 1.86e-4`; `M=1..8` row invariance = **`0.0`** (bit-exact).
- **Cross-vendor parity vs NVIDIA TITAN RTX (`sm_75`):** **`max_abs = 0.0`**, **`rel_l2 = 0.0`** (bit-identical across all `40,960` `M=8` outputs per precision: `8,192` for `1024×1024` + `32,768` for `4096×4096`).

## 7. Sources & Cross-References

- Primary live verification receipt: [`results/ikc-windows-nvidia-amd.md`](../../results/ikc-windows-nvidia-amd.md) and [`results/ikc-windows-nvidia-amd.json`](../../results/ikc-windows-nvidia-amd.json).
- Peer calibrated hardware sheets: [`playbook/hardware/nvidia-titan-rtx.md`](nvidia-titan-rtx.md) and [`playbook/hardware/intel-bmg-g31.md`](intel-bmg-g31.md).
- Layout contract & C99 packer: [`spec/ikc/layouts/q8_0_planar_v1.md`](../../spec/ikc/layouts/q8_0_planar_v1.md) and [`spec/ikc/reference/ikc_q8_0_planar.h`](../../spec/ikc/reference/ikc_q8_0_planar.h).
