# Issue `#686` (W39 + W42) Live Arc Pro B70 Verification — `steve-b70s`

- **Latest Result (post-Wave-BN):** **PASS** (Host ASan+UBSan `160/160`, Live GPU `220/220`, `.ze_info` `0` Qwen4 W39/W42 spills/private/thread_buffer, `TOTAL_NEW_GPU_FAULTS=0`)
- **Host / GPU:** `steve-b70s` — `Intel(R) Arc(TM) Pro B70 Graphics` (`0000:43:00.0`, `ONEAPI_DEVICE_SELECTOR=level_zero:0`)
- **Toolchain:** Linux `7.0.0-56-generic`, `Intel(R) oneAPI DPC++/C++ Compiler 2026.3.0 (2026.3.0.20261206)`, `ocloc 26.44.40734.11`
- **Base commit (post-BN re-seal):** `adb45443e8` (includes Wave BN commit `6cefde2775` fail-closed NaN/Inf comparators + 4 negative controls)
- **Timestamp (UTC):** `2026-12-30T13:47:38Z`
- **Test source:** [test_qwen4_w39_w42_686_gpu.cpp](../arcane/tests/test_qwen4_w39_w42_686_gpu.cpp) (machine-readable receipt: [qwen4-686-w39-w42-live-steve-b70s.json](qwen4-686-w39-w42-live-steve-b70s.json))

## Post-Wave-BN Live Card-0 Seal (Latest)

| Mode | Result | Checks | Failures | Build Time | Fault Diff |
|---|---|---:|---:|---:|---:|
| Host ASan+UBSan (`-DB70_SHARED_HOST_ONLY -fsanitize=address,undefined -fno-sanitize-recover=all -Werror`) | **PASS** | 160 | 0 | — | — |
| Live GPU (`intel_gpu_bmg_g31`, Card 0) | **PASS** | 220 | 0 | 244 s | `DIFF=0` (`113→113`) |

- `GPU device: Intel(R) Arc(TM) Pro B70 Graphics`
- `QWEN4_W39_W42_686_CPU PASS checks=160 failures=0`
- `QWEN4_W39_W42_686_GPU PASS checks=220 failures=0`
- `.ze_info` (`test_qwen4_w39_w42_686_gpu`, SHA-256 `e01391758b1b5a0f71d982b1fe68ce59881fca535d11dcc97ebba470c9b68cbc`): `15` images, `1640` kernels, `0` private kernels, `3` pre-existing umbrella `xe2_gemv.hpp` spill kernels (`MoeGroupedIQuantXmxFastKernelILj22ELi6ELi8ELb1EEE` 320 B, `GemvMRKernelILj1014ELi8ELi2EEE` 2880 B, `GemvMRKernelILj1014ELi7ELi2EEE` 896 B), and `6` pre-existing `GemvQ40PR2EsimdKernel` `thread_buffer=true` (`0` spills); **0 spills, 0 private, and 0 `thread_buffer` on all Qwen4 W39/W42 `#686` kernels**.
- `PRE_FAULTS=113`, `POST_FAULTS=113`, `DIFF=0` (`journalctl -k -b --no-pager`, case-sensitive pattern `Engine reset|GPU HANG|Page fault|fault`; zero matching-count increase — narrower than the pre-BN pattern, which also matched lowercase `engine reset`/`ban`/`reset failed`).
- Note: the `+4` checks in both CPU (`156→160`) and GPU (`216→220`) modes come from Wave BN (`6cefde2775`)'s fail-closed NaN/Inf comparator upgrades and 4 host-side comparator negative controls (`test_qwen4_w39_w42_686_gpu.cpp:1043-1065`) re-run in both binaries. No engine rebuild was required.

## Prior Pre-Wave-BN Live Card-0 Seal (History)

- **Base commit:** `b3814b4c87005385d6d092303caf03e901c7e166`
- **Timestamp (UTC):** `2026-12-30T09:50:55Z`

| Mode | Result | Checks | Failures | Build Time | Run Time |
|---|---|---:|---:|---:|---:|
| Host ASan+UBSan (`-DB70_SHARED_HOST_ONLY`) | **PASS** | 156 | 0 | — | <1 s |
| Live GPU (`intel_gpu_bmg_g31`, Card 0) | **PASS** | 216 | 0 | 201 s | 1 s |

- `QWEN4_W39_W42_686_CPU PASS checks=156 failures=0`
- `QWEN4_W39_W42_686_GPU PASS checks=216 failures=0`
- `TOTAL_NEW_GPU_FAULTS=0` (`journalctl -k --since "2026-12-30 09:50:55 UTC"`, pattern `xe.*fault|pagefault|GPU HANG|engine reset|catastrophic|ban|reset failed`).

## Suites Covered

- **W39 A2:** `GatherF16NfKernel` (bit-exact, padded zeroing, guard sentinels across `active={16,17,31,32,33,48,64}`) and `MoeSwigluFwhtF16NfKernel<64,128>` (finite-only saturation, padded zero, guards).
- **W39 A3:** `HeadPackT<true>` vs `HeadPackT<false>` and `launch_head_q8p` live dispatch + nonfinite propagation across `M={16,17,31,32,33,48,64}`.
- **W42 B1:** Row-table QSA (`qwen4_wide_qsa_fast.hpp`, GQA4/8, Q8/FP16) ragged slots/positions, `max_slots` fail-closed bounds, causal poison, scratch `required-1` refusal + guard regions.
- **W42 B3:** PLE BF16x2 packed input reuse (`reuse_p=false` then `reuse_p=true`) across consecutive distinct inputs for `M={16,17,31,32,33,48,64}`.
- **Wave BN (`6cefde2775`):** Fail-closed NaN/Inf comparators + 4 negative controls (`+4` CPU and `+4` GPU checks).

## Fix Applied During Initial Live Compile

- In `arcane/tests/test_qwen4_w39_w42_686_gpu.cpp:603-607` (lines `580-584` pre-BN), `k_sc_buf` and `v_sc_buf` were previously declared `uint16_t[64]` unconditionally, while `qwen4_wide_qsa_fast.hpp` defines `HalfPtr` as `const sycl::half*` outside `B70_SHARED_HOST_ONLY`. Guarded the declaration with `#ifdef B70_SHARED_HOST_ONLY` (`uint16_t`) / `#else` (`sycl::half`).
- Note: `-Wno-deprecated-declarations` was only omitted here; pre-existing `it.barrier(...)` deprecation warnings in `xe2_gemv.hpp` (558 warnings) did not block compilation.
