# Intel Arc Pro B70, 230 W, December 27 sweep

Use [the samples](b70_hw_calib.json) to cross-check the [single-card calibration](../../../ideal-profiles/hardware/intel-b70-230w/README.md). Both runs report subsystem `8086:1701` and driver `1.18.40734+11`. Treat them as separate protocols. Do not count them as two independent machines or substitute either for the six-card measurements.

| Median | This sweep | Earlier control |
| --- | ---: | ---: |
| 512 MiB random read, GB/s | 596.90 | 574.42 |
| 512 MiB copy, GB/s including both directions | 506.03 | 517.99 |
| Empty GPU kernel, us | 0.521 | 0.521 |
| GPU gap between queued kernels, us | 19.063 | 19.479 |

For a sensitivity test, vary read and copy rates separately. Do not apply the 758.66 GB/s default write result to arbitrary data. The streaming write measured 435.21 GB/s. A 500-kernel burst cost 19.751 us per kernel on the host clock. Do not add the full burst cost and GPU gap together.

The FP16 and BF16 register loops reached 183.42 TF/s and the INT8 loop reached 366.84 TOP/s. Use the shape tables to check how much a real operation might sustain. For example, BF16 at M=4096, N=16384, K=6656 reached 51.87 TF/s. The GEMV kernel is a simple baseline. This sweep supplies no model throughput or output parity.

## Repeat on an idle B70

Use an existing oneAPI 2026.3 environment and select the intended GPU. Run from this directory with a new scratch path. The benchmark allocates device memory, exercises PCIe and includes sustained GPU load.

```sh
work=$(mktemp -d)
icpx -fsycl -O2 -std=c++20 -Wall -Wextra -fp-model=precise -ffp-contract=off \
  -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Wno-overriding-option \
  -fsycl-targets=intel_gpu_bmg_g31 b70_hw_calib.cpp -o "$work/probe"
"$work/probe" "$work/measurements.json"
```

Save the effective driver, device, power limits, telemetry and GPU fault delta with the new results. Use fresh [hardware probe records](../../../ideal-profiles/MEASURE.md) for cross-system grouping when the full topology is available. The [capture](capture.json) contains 13 power and temperature samples, the archive digest and the fault count. [Compiler output inspection](b70_hw_calib_ze.json) covers the original binary. The reported maximum 206.08 W is a sampled peak during a short run.
