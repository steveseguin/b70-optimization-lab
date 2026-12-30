# Hardware Reference: Intel Core Ultra 7 265K Integrated Graphics (Arrow Lake, Xe-LPG `8086:7D67`)

Calibrated silicon, unified system memory, cache hierarchy, launch latency, and toolchain ceilings for the integrated Intel Graphics GPU on Intel Core Ultra 7 265K (`PCI 8086:7D67`, Arrow Lake Xe-LPG) measured live on Windows 11 x64 (`AI-5090`). Load this sheet alongside the hardware-agnostic `playbook/PATTERNS.md` and `playbook/ANTI-PATTERNS.md` before designing or auditing integrated Xe kernels under IKC.

## 1. Identity, Topology & Operating Point

- **Device:** Intel(R) Graphics (`PCI 8086:7D67`) integrated in **Intel Core Ultra 7 265K** (20 CPU cores / 20 threads).
- **Compute / memory geometry:** `64` OpenCL compute units (`4` Xe-cores / `64` vector engines), `2000 MHz` max reported OpenCL engine clock, `33.56 GiB` (`36,039,991,296 B`) allocatable shared DDR5 system memory, `64 KiB` (`65,536 B`) SLM per work-group, max `1024` work-items per work-group.
- **Software stack (measured node):** Windows 11 x64 (`10.0.26200.0`), Intel Windows Graphics driver `32.0.101.9261`, OpenCL `3.0`, Level Zero `C:\Windows\System32\ze_loader.dll` (dynamic `LoadLibraryExA` + `16/16` `ze*` symbols verified), Vulkan `1.4.364` (`driver 0x19642d`, `VK_KHR_pipeline_executable_properties` supported).

## 2. Sustained Memory & Copy Bandwidth (`512 MiB`, 5 warmup + 20 reps)

Measured with **incompressible high-entropy PRNG fill** (`uint32_t` xorshift/splitmix) across shared DDR5 system memory.

| Operation (`512 MiB` working set) | Median GB/s | Max GB/s | Interpretation |
| --- | ---: | ---: | --- |
| `ro` (read-only streaming `uint4`) | **46.90** | 51.14 | **Physical integrated DDR5 read ceiling** (OpenCL compute) |
| `wo` (write-only streaming `uint4`) | **16.77** | 17.15 | **Integrated DDR5 write ceiling** (compute write path lags read ~`2.8×`) |
| `copy` (1R + 1W streaming) | **29.95** | 35.44 | Combined read+write kernel throughput |
| `triad` (2R + 1W streaming) | **21.49** | 21.83 | Combined 2R+1W kernel throughput |
| `clEnqueueCopyBuffer` D2D (`512 MiB`) | **62.53** | 65.51 | Runtime blit/copy path (`256 MiB`: `64.57 GB/s`, max `67.83 GB/s`) |

**Bandwidth rules:**
- Use **`46.90 GB/s`** (`~51 GB/s` max) as the cold DDR5 weight-streaming roofline for decode GEMV kernels on this iGPU, and treat compute writes (`16.77 GB/s`) as a `2.8×` narrower pipe than reads — avoid unnecessary intermediate global writes.
- High-entropy PRNG fill is mandatory so hardware memory compression does not inflate apparent bandwidth.

## 3. Cache Hierarchy Sweep

Measured across increasing working-set sizes with repeated read-only (`ro`) and read-write (`rw`) OpenCL streaming kernels (medians in GB/s):

| Working set | Regime | Read-only (GB/s) | Read-write (GB/s) |
| --- | --- | ---: | ---: |
| `4–64 KiB` | Small-grid launch-bound sets | `2.2 – 33.9` | `4.3 – 67.2` |
| `256 KiB – 2 MiB` | L1 / L2 ramp | `124.8 – 533.0` | `187.2 – 423.8` |
| `4–16 MiB` | **GPU L2 / LLC plateau** | `736.8 – 919.2` | `471.7 – 496.9` |
| `24 MiB` | L2 → System LLC transition | `516.0` | `365.3` |
| `32–64 MiB` | **Shared System LLC** (`~30–36 MiB` Arrow Lake L3) | `344.5 – 360.2` | `106.5 – 342.0` |
| `128 MiB` | Spill to DDR5 | `63.2` | `60.7` |
| `256–512 MiB` | **Steady-state DDR5** | `48.6 – 51.1` | `27.7 – 31.7` |

- **Effective cache targets:** keep hot activation/KV reduction tiles `<= 16 MiB` to ride the **`~919 GB/s` RO / `~497 GB/s` RW** on-die cache plateau (`19.6×` faster than DDR5 read!). Even `32–64 MiB` working sets benefit strongly from Arrow Lake's shared LLC (`~360 GB/s` RO, `7.5×` DDR5).

## 4. Launch, Synchronization & Unified Host Transfer Costs

| Metric | Measured value | Notes |
| --- | ---: | --- |
| Single empty kernel `enqueue + clFinish` (median) | **`3.80 µs`** | min `3.20`, p90 `4.00`, max `2,274 µs` (occasional Windows scheduler preempt) — **faster single-sync than both discrete TITAN RTX (`6.40 µs`) and RX 9060 XT (`72.55 µs`)** |
| Queued burst (`N=500` empty kernels) host enqueue | **`1.257 µs/k`** | GPU elapsed **`1.255 µs/k`** |
| Pinned H2D / D2H (`256 MiB`, unified DDR5) | **`30.00 / 31.12 GB/s`** | `1 MiB` hits **`66.45 / 73.75 GB/s`** inside LLC; `16 MiB`: `44.63 / 46.16 GB/s`; `4 KiB`: **`1.67 µs`** |
| Pageable H2D / D2H (`256 MiB`) | `17.27 / 17.28 GB/s` | Zero-copy/pinned host buffers nearly double large transfer bandwidth even on unified memory |

## 5. Windows Vulkan & Level Zero Audit Notes

- **Windows Intel Vulkan (`1.4.364`, `VK_KHR_pipeline_executable_properties`):** live probe confirmed 5 statistics per compute pipeline (`Instruction Count`, `Basic Block Count`, `Scratch Memory Size`, `Loop Count`, `Workgroup Memory Size` — e.g. `Scratch Memory Size = 0` clean vs `8192` on a dynamic `float[64]` array). **No `Spill Count` or `Spill Bytes` statistic is emitted**, so `ikc.pyz scan --profile vulkan` correctly fails closed (`rc=5 / UNSUPPORTED: driver Vulkan statistics lack spill telemetry`). Use `ocloc` / `.zebin` with `--profile intel-xe` for authoritative spill gates.
- **Zero-SYCL Level Zero on Windows:** `LoadLibraryExA("ze_loader.dll", nullptr, LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)` dynamically resolves all `16/16` required `ze*` Tier B symbols on this host with zero `libsycl` or `ze_loader.lib` link dependency.

## 6. Three-Vendor Cross-Vendor `q8_0-planar` Verification Summary

On the exact same CPU-packed `ikc:layout/q8_0-planar@1` weights (`spec/ikc/reference/ikc_q8_0_planar.h`) tested jointly with **NVIDIA TITAN RTX (`sm_75`)** and **AMD Radeon RX 9060 XT (`gfx1200`)**:

- **`1024×1024` (`1.06 MiB` packed, `M=1..8`):** FP32-act `max_abs = 5.65e-6`, `rel_l2 = 1.28e-7`; FP16-act `rel_l2 = 1.81e-4`; `M=1..8` row invariance = **`0.0`**.
- **`4096×4096` (`17.00 MiB` packed, `M=1..8`):** FP32-act `max_abs = 3.83e-5`, `rel_l2 = 2.15e-7`; FP16-act `rel_l2 = 1.86e-4`; `M=1..8` row invariance = **`0.0`**.
- **Three-vendor parity (Intel Xe-LPG vs NVIDIA Turing vs AMD RDNA 4):** **`max_abs = 0.0`**, **`rel_l2 = 0.0`** — **bit-identical across all `40,960` `M=8` outputs per precision (`8,192` for `1024×1024` + `32,768` for `4096×4096`) across all three GPU vendors**.

## 7. Sources & Cross-References

- Three-vendor & Windows Vulkan receipt: [`results/ikc-windows-3vendor-vulkan.md`](../../results/ikc-windows-3vendor-vulkan.md) and [`results/ikc-windows-3vendor-vulkan.json`](../../results/ikc-windows-3vendor-vulkan.json).
- Peer calibrated hardware sheets: [`playbook/hardware/nvidia-titan-rtx.md`](nvidia-titan-rtx.md), [`playbook/hardware/amd-rx-9060-xt.md`](amd-rx-9060-xt.md), and [`playbook/hardware/intel-bmg-g31.md`](intel-bmg-g31.md).
- Native Windows Xe-LPG voice & model receipts: [`results/windows-xelpg-realtime.md`](../../results/windows-xelpg-realtime.md) and [`results/windows-xelpg-muse-iq-and-installer.md`](../../results/windows-xelpg-muse-iq-and-installer.md).
