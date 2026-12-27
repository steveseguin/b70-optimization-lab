# Intel Arc Pro B70, 230 W

Card 0 reported PCI subsystem `8086:1701`, a 230 W power cap and a 2,800 MHz clock limit. The median clock during the PyTorch probes was 2,400 MHz. Match the board and power configuration before reusing these rates.

Use the following rates to design isolated tests. The benchmarks ran on Intel Arc Pro B70 at PCI `0000:43:00.0` with driver `1.18.40734+11` and a Gen4 x16 upstream link. The C++ build used Intel oneAPI 2026.3.0. The separate PyTorch XPU environment used Torch 2.14.0+xpu. See [provenance and measured constants](./measurements.json) and [model settings](./device.json). Source file SHA-256 is `07fe07cc96c3bdec4935b31448e4c4d3f49387cfeb52255b7207583de69094e6`.

## Device memory

The 512 MiB control used two warmups, ten event-timed samples per test and a 128 MiB buffer fill before each repetition. The measured read results depend strongly on the input pattern. Each GB/s entry is logical bytes divided by device event duration. A copy counts a read and a write.

| Input pattern | Read | Write | Copy | Device memcpy | Payload only for memcpy |
| --- | ---: | ---: | ---: | ---: | ---: |
| Randomized | 574.42 | 576.67 | 517.99 | 543.75 | 271.88 |
| Linear stride | 794.57 | 575.67 | 599.30 | 637.61 | 318.81 |
| Zero | 1,233.00 | 838.66 | 2,317.43 | 2,699.11 | 1,349.56 |

Use [the pattern control](./raw/ccs_check.json) for streaming comparisons. The randomized read p10 to p90 range is 573.64 to 576.02 GB/s. Use 574.42 GB/s as an approximate rate for read-dominated stages. The profile applies that proxy to all GPU bytes. For heavier writes, check sensitivity against 517.99 GB/s. The [streaming sweep](./raw/cpp_vram.csv) uses regular data that can compress. For kernel attribution, collect physical traffic separately where counters allow it.

Device-reported global memory is 34,242,297,856 bytes, global cache is 24 MiB and local memory is 128 KiB. The model uses a conservative 32,000,000,000-byte budget. Record actual available VRAM after loading. The [cache sweep](./raw/cpp_cache.csv) peaks at 3,115 GB/s for 8 MiB repeated reads. The 12 MiB mixed test reaches 2,198 GB/s. The 64 KiB per-workgroup SLM test reports 14,767 GB/s. Reuse, compression, concurrency and placement affect these probes. They cannot determine the hit rate of a model.

## Launch and synchronization

| Probe | Median | Scope |
| --- | ---: | --- |
| Single empty device event | 0.521 us | Command start to end |
| Single round trip | 24.697 us | Host submit through wait |
| Batch of 1,000, host enqueue | 20.182 us/kernel | Host submission loop |
| Batch of 1,000, inter-kernel gap | 19.479 us | Previous device end to following start |
| Batch of 1,000, wall | 20.206 us/kernel | Includes final wait |
| Four-byte readback | 26.129 us | Tiny synchronized D2H |

The [launch sweep](./raw/cpp_launch.csv) used an in-order queue with profiling enabled. Several metrics cover overlapping intervals. Never add them together. The model uses only the 0.521 us proxy per logical stage or the larger transfer delay where applicable. It omits runtime queue starvation, CPU selector work, dynamic dispatch and per-kernel host overhead. Measure the production launch path with profiling off first. Compare the same loop with events enabled, then trace the actual fusion and wait pattern. Adding 1 us to the modeled stage delay increases total time by 7.90% for target only and 3.88% with DFlash.

## Host link

| Transfer at 512 MiB | Event GB/s | Wall GB/s |
| --- | ---: | ---: |
| Pinned H2D | 28.74 | 28.70 |
| Pinned D2H | 28.50 | 28.46 |
| Pageable H2D | 28.19 | 13.36 |
| Pageable D2H | 11.92 | 8.29 |

The two-queue, 256 MiB each-way probe measured 28.57 GB/s aggregate wall throughput. Avoid assuming two independent full-speed directions. The model uses the pinned H2D slope plus 26.57 us fixed delay from small probes. The 64 KiB and 1 MiB waits were higher than this approximation. The actual Qwen lookup, host expansion, transfer and GPU consumer can overlap. See [all transfer sizes](./raw/cpp_pcie.csv).

## Arithmetic

| Standalone probe | Median |
| --- | ---: |
| ESIMD FP32 FMA | 22.88 TFLOP/s |
| ESIMD BF16 XMX | 183.20 TFLOP/s |
| ESIMD INT8 XMX | 366.38 TOP/s |
| PyTorch FP16 4,096 square | 138.46 TFLOP/s |
| PyTorch BF16 8,192 square | 148.95 TFLOP/s |

The model uses the FP32 peak for vector work and the catalog FP16 matrix peak of 183.5 TFLOP/s. The measured BF16 peak is a different precision. Check [C++ compute results](./raw/cpp_compute.csv) and [162 PyTorch shapes](./raw/torch_gemm.csv) before choosing a comparator. A single matrix multiply, a packed block and a fused expert pipeline have different scopes. For example, the M=1, K=4096, N=14336 FP16 probe took 236.146 us in C++ and 268.780 us in PyTorch by event time. Neither covers the entire Llama feedforward stage.

The [PyTorch samples](./raw/torch_gemm.json) use three warmups and ten repetitions per shape. Shapes with M up to 32 requested a 128 MiB buffer fill before timing. Power limit PL2 was active in six of 21 [PyTorch telemetry samples](./raw/telemetry.json). Median actual clock was 2,400 MHz. Separate C++ runs have no synchronized power series here. The [C++ JSON](./raw/cpp_calib.json) carries per-sample timings for most probes. Batched launches and peak arithmetic have aggregate statistics only.

## Results from other runs

The [archived lab probes](../../historical/lab-probes.json) include a separate Card 4 MoE layer test at 2,048 rows, 1,382 to 1,323 us, and a gate/up-only result of 528.3 effective GB/s. The complete layer, just gate/up and the modeled routed group are three distinct scopes. The [archived inference records](../../historical/qwen4-single-card.csv) cover older Arcane builds and different prompts. Check the recorded format, output length, quality and KV type before using these for context. They do not validate the three forecasts.

## Dense shape quick lookup

The Muse sweep in `run_hw_calib.py` stopped at M=1,024. Its M=4,096 cells indicate an omitted test. M counts rows in one matrix operation, which can be much smaller than the prompt length.

Median PyTorch event durations in microseconds for [M,K] times [K,N]. The family labels describe probe dimensions. The implementation uses dense inputs in the indicated dtype. A family name alone does not establish equivalence to an inference kernel.

| Family | K | N | Dtype | M=1 | M=8 | M=16 | M=512 | M=1024 | M=4096 |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| llama3_8b | 4096 | 4096 | bf16 | 148.85 | 148.10 | 145.34 | 168.15 | 280.55 | 991.85 |
| llama3_8b | 4096 | 4096 | fp16 | 152.08 | 148.98 | 145.52 | 175.47 | 291.85 | 993.88 |
| llama3_8b | 4096 | 14336 | bf16 | 268.75 | 268.59 | 333.12 | 785.55 | 1120.23 | 3180.52 |
| llama3_8b | 4096 | 14336 | fp16 | 268.78 | 268.15 | 332.84 | 696.04 | 871.90 | 3452.53 |
| llama3_8b | 14336 | 4096 | bf16 | 276.69 | 276.30 | 275.08 | 445.13 | 844.56 | 3138.93 |
| llama3_8b | 14336 | 4096 | fp16 | 275.60 | 278.20 | 275.62 | 462.34 | 863.12 | 3729.04 |
| muse_30b | 6656 | 6656 | bf16 | 253.15 | 230.73 | 257.32 | 444.95 | 693.31 | unmeasured |
| muse_30b | 6656 | 6656 | fp16 | 237.40 | 230.94 | 254.71 | 450.03 | 728.85 | unmeasured |
| muse_30b | 6656 | 19968 | bf16 | 575.96 | 571.98 | 581.85 | 959.24 | 1954.40 | unmeasured |
| muse_30b | 6656 | 19968 | fp16 | 579.37 | 580.34 | 567.58 | 996.38 | 2097.16 | unmeasured |
| muse_30b | 19968 | 6656 | bf16 | 577.50 | 563.28 | 587.29 | 1267.79 | 1879.45 | unmeasured |
| muse_30b | 19968 | 6656 | fp16 | 586.80 | 578.44 | 565.37 | 1267.79 | 1914.79 | unmeasured |
| qwen4_35b_a3b | 2048 | 1024 | bf16 | 194.95 | 146.64 | 144.06 | 142.76 | 142.63 | 174.37 |
| qwen4_35b_a3b | 2048 | 1024 | fp16 | 187.21 | 146.02 | 144.30 | 143.88 | 144.11 | 180.42 |
| qwen4_35b_a3b | 2048 | 4096 | bf16 | 148.75 | 149.27 | 147.16 | 136.90 | 168.02 | 536.77 |
| qwen4_35b_a3b | 2048 | 4096 | fp16 | 147.53 | 146.02 | 137.71 | 137.14 | 181.07 | 541.69 |
| qwen4_35b_a3b | 4096 | 2048 | bf16 | 147.01 | 145.94 | 143.75 | 153.18 | 164.56 | 502.21 |
| qwen4_35b_a3b | 4096 | 2048 | fp16 | 145.42 | 146.46 | 141.98 | 154.84 | 170.31 | 528.00 |
