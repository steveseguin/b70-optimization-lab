# Hybrid Phase 2a · B70 OpenCL and CPU on TurinD8

**PASS** on both eight-layer fixtures. Every measured forward and warmup matched the
monolithic CPU FP32 output byte for byte (0 ULP). Both plugins unloaded (`unloaded=true`).

- Base commit `187719b8c9c625eb991c5f34198fc1cc9faeac70` plus the new plugin and live test sources
- Host `steve-TURIND8-2L2T`, one `Intel(R) Arc(TM) Pro B70 Graphics` at `0000:03:00.0`
- OpenCL global memory of 32,530,182,144 B (30.30 GiB)
- models: deterministic IKC `q8_0-planar` fixture with FP32 activations and 16-bit BF16 KV storage
- playbook: no-change(backend-specific pinned allocation bounds and ABI cleanup fixes)

The [build and run instructions](../arcane/plugins/hybrid/README.md#running-testshybridtest_hybrid_b70_opencl_livecpp)
use GCC C99 and G++ C++20. The plugin loads `libOpenCL.so.1` through `dlopen` and
`dlsym` with zero build-time OpenCL SDK dependencies. The test selects the first B70
by name. The operator supplied the PCI address, exit code and kernel fault counts.
The [JSON receipt](hybrid-phase2a-b70-opencl-turind8.json) includes hashes of the
original `live_results.json` and `live_lsan1.log`.

## Accuracy and lifecycle

The planner put layers 0–4 on the B70 and 5–7 on the CPU. Both shapes verified the
5+3 split and used the same scaled input for the hybrid run and both references.
The FP64 limits were relative L2 ≤ 1e-4 and maximum absolute error ≤ 1e-3.

| H | M | Layers | Input scale | FP64 relative L2 | FP64 max absolute error | CPU FP32 relative L2 / max absolute error |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 4 | 8 | 1 | 5.1832732665951753e-07 | 4.3636260130597293e-05 | 0 / 0 |
| 512 | 8 | 8 | 1/256 | 1.1257646155710073e-06 | 0.00010432588099362761 | 0 / 0 |

Both cases passed byte-exact KV snapshot restoration and rejected truncated snapshots
without modifying either pool. Cancellation after stage 0 left the output untouched,
released both ring slots and allowed a byte-exact rerun after KV restoration.
Teardown passed for both cases.

## Warm wall-clock timings

Two warmups preceded ten timed iterations per shape. These sanitizer-instrumented
fixture timings are diagnostics. Each column is in milliseconds.

| Interval | H=128 median | H=128 mean | H=512 median | H=512 mean |
| --- | ---: | ---: | ---: | ---: |
| `stage0_gpu_ms` | 0.039794999999999997 | 0.053629999999999997 | 1.270659 | 1.3026587999999999 |
| `boundary_ring_ms` | 0.0087999999999999988 | 0.010240000000000001 | 0.016849999999999997 | 0.017097000000000001 |
| `stage1_cpu_ms` | 4.3843874999999999 | 4.3877915000000005 | 132.03967699999998 | 132.429598 |
| `total_ms` | 4.4452425 | 4.4516615000000002 | 133.65024099999999 | 133.74935379999999 |

Stage 0 includes input upload. The boundary ends when the producer DMA wait returns.
Stage 1 includes consuming the pinned ring and returning the output. The test computes
the median of each interval independently, including the end-to-end total.

## Sanitizers and kernel faults

- The corrected ASan + UBSan run exited 0 with `detect_leaks=0` and zero reported
  plugin or test errors. The kernel journal showed `journal_fault_delta=0`.
  Unprivileged Linux access to `dmesg` was restricted, so `dmesg_fault_delta=null`.
- The earlier `detect_leaks=1` run failed the forward check at line 263. LSan reported
  102 bytes in three allocations (48 direct, 48 and 6 indirect). In every trace the
  first caller of `malloc` is `<unknown module>`. No symbolized plugin or test function
  appears at the allocation site. All three stacks **do** include
  `PluginRegistry::load_plugin`, `live` and `main` farther down. ICD or driver-global
  state during dynamic loading is plausible. The log cannot establish ownership or
  whether the leak persists after the fix.

## Audit and follow-up

At H=512, iteration 1, adjacent `CL_MEM_ALLOC_HOST_PTR` buffers exposed a P1 bug.
The second base equaled the first end. The inclusive test attributed that address
to the first buffer and rejected a valid transfer because zero bytes remained.
OpenCL, CUDA and HIP now use `p >= base && p < end` in `valid_host_range`.
**CPU follow-up** remains at [ref_ikc_cpu_plugin.c:152](../arcane/plugins/hybrid/ref_ikc_cpu_plugin.c#L152),
which still uses `p <= end` and was left unchanged.

All three GPU sources match the order and signatures of the 26 V1 callbacks.
They use mutex-protected token lookup, validate hidden widths in multiples of 64
and copy potentially unaligned manifests with `memcpy`. CUDA and HIP now guard
the 64-entry device cache and report failed releases so the host can quarantine
the library. Host-side stubs exercised these paths.

`ikc_cuda_plugin.cu` and `ikc_hip_plugin.cpp` are source-complete. Native compilation
and hardware validation are pending with `nvcc` and the proprietary NVIDIA driver,
and with `hipcc` and the AMD ROCm driver stack, respectively.
