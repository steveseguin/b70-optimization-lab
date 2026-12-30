# Hardware Reference: NVIDIA TITAN RTX (Turing, `sm_75`)

Calibrated silicon, memory, PCIe, and toolchain ceilings for the NVIDIA TITAN RTX (`TU102`, CUDA compute capability `7.5` / `sm_75`) measured live on Windows x64 (`AI-5090`). Load this sheet alongside the hardware-agnostic `playbook/PATTERNS.md` and `playbook/ANTI-PATTERNS.md` before designing or auditing CUDA kernels under IKC.

## 1. Identity, Topology & Operating Point

- **Device:** NVIDIA TITAN RTX (`PCI 10DE:1E02`), PCI BDF `0000:02:00.0`, VBIOS `90.02.23.00.01`.
- **Compute / memory geometry:** `72` SMs (`4,608` FP32 CUDA cores, warp size `32`), `24,576 MiB` (`25,769,476,096 B`, `24 GiB`) GDDR6 on a `384`-bit bus (`672 GB/s` theoretical pin bandwidth), `6 MiB` (`6,291,456 B`) reported L2 cache, `48 KiB` default / `64 KiB` max shared memory per SM, `65,536` 32-bit registers per SM and per block.
- **Software stack (measured node):** Windows 11 x64 (`10.0.26200.0`), NVIDIA driver `610.47` (`CUDA Driver 13.3` / `13030`), CUDA Toolkit `12.9.41` (`CUDA Runtime 12090`, `ptxas 12.9.41`, `cuobjdump 12.9.26`), MSVC `19.44.35215 x64`, Vulkan `1.4.341` (`VK_KHR_pipeline_executable_properties` supported).
- **Clocks & power:** max boost `2100 MHz` graphics / `7001 MHz` GDDR6 memory, `280.00 W` power cap, idle temperature `30 °C`.
- **Host link:** PCIe **Gen3 x16** (`current = max = Gen3 x16`, ~`15.75 GB/s` raw unidirectional; measured `12.84 H2D / 13.17 D2H GB/s` pinned).

## 2. Sustained DRAM & Copy Bandwidth (`512 MiB`, 5 warmup + 20 reps)

Measured on an idle card with **incompressible high-entropy PRNG fill** (`uint32_t` xorshift/splitmix) to defeat hardware delta color compression (DCC).

| Operation (`512 MiB` working set) | Median GB/s | Max GB/s | Interpretation |
| --- | ---: | ---: | --- |
| `ro` (read-only streaming `uint4`) | **606.15** | 606.90 | **Physical GDDR6 read ceiling** (`90.2%` of `672 GB/s` pin rate) |
| `wo` (write-only streaming `uint4`) | **577.98** | 585.14 | **Physical GDDR6 write ceiling** |
| `copy` (1R + 1W streaming) | **539.19** | 542.74 | Combined read+write kernel throughput |
| `triad` (2R + 1W streaming) | **565.15** | 566.50 | Combined 2R+1W kernel throughput |
| `cudaMemcpy` D2D (`512 MiB`) | **548.37** | 550.15 | Runtime device-to-device copy (`256 MiB`: `547.87 GB/s`) |

**Bandwidth rules:**
- Use **`606.15 GB/s`** as the cold single-pass GDDR6 read roofline (not the `672 GB/s` datasheet pin figure) and **`577.98 GB/s`** as the write ceiling.
- Always initialize calibration buffers with incompressible PRNG data so Turing DCC does not inflate apparent bandwidth.

## 3. Cache Hierarchy Sweep

Measured across increasing working-set sizes with repeated read-only (`ro`) and read-write (`rw`) streaming kernels (medians in GB/s):

| Working set | Regime | Read-only (GB/s) | Read-write (GB/s) |
| --- | --- | ---: | ---: |
| `4–64 KiB` | Launch/grid-underfilled small sets | `9.3–145.4` | `19.0–298.7` |
| `256 KiB – 2 MiB` | Ramp toward L2 saturation | `578.5 – 3,058.9` | `1,168.2 – 3,323.6` |
| `4–6 MiB` | **L2** core (`6 MiB` hardware L2) | `5,058.3 – 6,419.9` | `3,725.0 – 3,832.5` |
| `8–16 MiB` | Cyclic L2 + L1 reuse peak | `7,368.8 – 7,946.8` | `3,901.0 – 3,970.2` |
| `32 MiB` | L2 eviction cliff | `3,710.5` | `747.3` |
| `64 MiB` | Mostly DRAM | `724.8` | `551.4` |
| `128–512 MiB` | **Steady-state GDDR6** | `604.0 – 609.2` | `532.6 – 547.1` |

- **Effective L2 target:** keep hot resident tiles `<= 6 MiB` (`16 MiB` max under high cyclic reuse) to stay on the multi-TB/s L2 plateau. Above `32 MiB`, RW throughput collapses straight to the `~540 GB/s` DRAM floor.

## 4. Launch, Synchronization & PCIe Transfer Costs

| Metric | Measured value | Notes |
| --- | ---: | --- |
| Single empty kernel `launch + cudaDeviceSynchronize` (median) | **`6.40 µs`** | min `5.90`, p90 `16.30`, max `25.20 µs` |
| Queued burst (`N=500` empty kernels) host submit | **`5.10 µs/k`** | GPU elapsed **`5.08 µs/k`** (Windows WDDM command-batching floor) |
| Pinned PCIe H2D / D2H (`256 MiB`) | **`12.84 / 13.17 GB/s`** | Near PCIe Gen3 x16 practical ceiling (`16 MiB`: `12.80 / 13.12`; `64 MiB`: `12.82 / 13.16`) |
| Pinned bidirectional aggregate (`256 MiB`, 2 streams) | **`22.60 GB/s`** | **`1.74×`** single-direction pinned rate (full-duplex PCIe overlap works cleanly) |
| Pageable PCIe H2D / D2H (`256 MiB`) | `12.28 / 12.43 GB/s` | Small pageable transfers lag sharply (`256 KiB` D2H `5.08 GB/s` vs `11.15 GB/s` pinned) |
| Small pinned transfer latency floor (`4 KiB`) | **`5.18 µs`** | `4 KiB` `0.790 H2D / 0.776 D2H GB/s`; `256 KiB` `24.93 µs` (`10.52 GB/s`); `1 MiB` `86.51 µs` (`12.12 GB/s`) |

## 5. Toolchain Ceilings & IKC Static Audit Laws (`nvcc 12.9.41`)

Verified live on Windows with `ikc/ikc.pyz scan --profile nvidia-cuda`:

- **Always gate on `nvcc --ptxas-options=-v` (not `cuobjdump -res-usage` alone):**
  - `nv_clean.cu` (`q8_0_planar_gemm_clean`, 38 regs, 0 stack, 0 spill): `ptxas -v` → **`PASS`** (`spill_bytes=0`); `cuobjdump -res-usage` → **`PASS`** (`REG:38 STACK:0 LOCAL:0`).
  - `nv_spill.cu` (`--maxrregcount=24`, 24 regs, 464 B stack, 960 B spill stores, 1,128 B spill loads): `ptxas -v` → **`FAIL`** (`spill_bytes=2088`); `cuobjdump -res-usage` prints **`REG:24 STACK:464 SHARED:0 LOCAL:0`** with no spill-byte breakdown! Because `cuobjdump` cannot distinguish register spills from explicit stack/local frames when `STACK > 0` or `LOCAL > 0`, IKC reports `status="warn"` and **`spill_bytes={"value": null, "status": "unsupported"}`** rather than fabricating `0`.
  - `nv_stack.cu` (46 regs, 64 B stack frame, 0 spill): `ptxas -v` → **`WARN`** (`stack_frame_bytes=64, spill_bytes=0`); `cuobjdump -res-usage` → **`WARN`** (`stack_frame_bytes=64, spill_bytes=null/unsupported`).
- **Windows shell encoding trap:** Windows PowerShell `>` redirection writes UTF-16LE with BOM, which `ikc.pyz scan --profile nvidia-cuda` rejects as non-UTF-8 (`UNSUPPORTED`). Capture `nvcc --ptxas-options=-v` logs via `cmd /c "... > build.log 2>&1"` or UTF-8 file output.

## 6. Cross-Vendor `q8_0-planar` Verification Summary

On the exact same CPU-packed `ikc:layout/q8_0-planar@1` weights (`spec/ikc/reference/ikc_q8_0_planar.h`) tested jointly with AMD Radeon RX 9060 XT:

- **`1024×1024` (`1.06 MiB` packed, `M=1..8`):** FP32-act `max_abs = 5.65e-6`, `rel_l2 = 1.28e-7`, `M=1` `10.24 µs` (`109.6 GB/s`); FP16-act `rel_l2 = 1.81e-4`; `M=1..8` row invariance = **`0.0`** (bit-exact).
- **`4096×4096` (`17.00 MiB` packed, `M=1..8`):** FP32-act `max_abs = 3.83e-5`, `rel_l2 = 2.15e-7`, `M=1` `79.33 µs` (`225.1 GB/s`, simple single-warp-per-row reference kernel); FP16-act `rel_l2 = 1.86e-4`; `M=1..8` row invariance = **`0.0`** (bit-exact).
- **Cross-vendor parity vs AMD RX 9060 XT (`gfx1200`):** **`max_abs = 0.0`**, **`rel_l2 = 0.0`** (bit-identical across all `40,960` `M=8` outputs per precision: `8,192` for `1024×1024` + `32,768` for `4096×4096`).

## 7. Sources & Cross-References

- Primary live verification receipt: [`results/ikc-windows-nvidia-amd.md`](../../results/ikc-windows-nvidia-amd.md) and [`results/ikc-windows-nvidia-amd.json`](../../results/ikc-windows-nvidia-amd.json).
- Peer calibrated hardware sheets: [`playbook/hardware/amd-rx-9060-xt.md`](amd-rx-9060-xt.md) and [`playbook/hardware/intel-bmg-g31.md`](intel-bmg-g31.md).
- Layout contract & C99 packer: [`spec/ikc/layouts/q8_0_planar_v1.md`](../../spec/ikc/layouts/q8_0_planar_v1.md) and [`spec/ikc/reference/ikc_q8_0_planar.h`](../../spec/ikc/reference/ikc_q8_0_planar.h).
