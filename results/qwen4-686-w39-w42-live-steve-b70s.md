# Issue `#686` (W39 + W42) Live Arc Pro B70 Verification — `steve-b70s`

- **Result:** **PASS** (Host ASan+UBSan `156/156`, Live GPU `216/216`, `TOTAL_NEW_GPU_FAULTS=0`)
- **Host / GPU:** `steve-b70s` — `Intel(R) Arc(TM) Pro B70 Graphics` (`0000:43:00.0`, `ONEAPI_DEVICE_SELECTOR=level_zero:0`)
- **Toolchain:** Linux `7.0.0-56-generic`, `Intel(R) oneAPI DPC++/C++ Compiler 2026.3.0 (2026.3.0.20261206)`, `ocloc 26.44.40734.11`
- **Base commit:** `b3814b4c87005385d6d092303caf03e901c7e166`
- **Timestamp (UTC):** `2026-12-30T09:50:55Z`
- **Test source:** [test_qwen4_w39_w42_686_gpu.cpp](../arcane/tests/test_qwen4_w39_w42_686_gpu.cpp) (machine-readable receipt: [qwen4-686-w39-w42-live-steve-b70s.json](qwen4-686-w39-w42-live-steve-b70s.json))

## Summary

| Mode | Result | Checks | Failures | Build Time | Run Time |
|---|---|---:|---:|---:|---:|
| Host ASan+UBSan (`-DB70_SHARED_HOST_ONLY`) | **PASS** | 156 | 0 | — | <1 s |
| Live GPU (`intel_gpu_bmg_g31`, Card 0) | **PASS** | 216 | 0 | 201 s | 1 s |

- `GPU device: Intel(R) Arc(TM) Pro B70 Graphics`
- `QWEN4_W39_W42_686_CPU PASS checks=156 failures=0`
- `QWEN4_W39_W42_686_GPU PASS checks=216 failures=0`
- `TOTAL_NEW_GPU_FAULTS=0` (`journalctl -k --since "2026-12-30 09:50:55 UTC"`, pattern `xe.*fault|pagefault|GPU HANG|engine reset|catastrophic|ban|reset failed`)

## Suites Covered

- **W39 A2:** `GatherF16NfKernel` (bit-exact, padded zeroing, guard sentinels across `active={16,17,31,32,33,48,64}`) and `MoeSwigluFwhtF16NfKernel<64,128>` (finite-only saturation, padded zero, guards).
- **W39 A3:** `HeadPackT<true>` vs `HeadPackT<false>` and `launch_head_q8p` live dispatch + nonfinite propagation across `M={16,17,31,32,33,48,64}`.
- **W42 B1:** Row-table QSA (`qwen4_wide_qsa_fast.hpp`, GQA4/8, Q8/FP16) ragged slots/positions, `max_slots` fail-closed bounds, causal poison, scratch `required-1` refusal + guard regions.
- **W42 B3:** PLE BF16x2 packed input reuse (`reuse_p=false` then `reuse_p=true`) across consecutive distinct inputs for `M={16,17,31,32,33,48,64}`.

## Fix Applied During Live Compile

- In `arcane/tests/test_qwen4_w39_w42_686_gpu.cpp:580-584`, `k_sc_buf` and `v_sc_buf` were previously declared `uint16_t[64]` unconditionally, while `qwen4_wide_qsa_fast.hpp` defines `HalfPtr` as `const sycl::half*` outside `B70_SHARED_HOST_ONLY`. This produced 2 incompatible-pointer-type errors on the first GPU compile. Guarded the declaration with `#ifdef B70_SHARED_HOST_ONLY` (`uint16_t`) / `#else` (`sycl::half`).
- Note: `-Wno-deprecated-declarations` was passed to suppress pre-existing `it.barrier(...)` deprecation warnings in `xe2_gemv.hpp`; no errors or test warnings remained.
