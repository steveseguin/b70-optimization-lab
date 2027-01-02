# Hybrid Phase 2B — Live Arc Pro B70 OpenCL ↔ CPU `Q4_K` Receipt

- **Host:** `steve-TURIND8-2L2T`
- **Base commit:** `95b74a7799b20c590217494bfc1071b2d734aa88`
- **Device (Stage 0, OpenCL via `dlopen("libOpenCL.so.1")`):** `Intel(R) Arc(TM) Pro B70 Graphics` (`0000:03:00.0`, `32,530,182,144` B / `30.30 GiB`)
- **Stage 1 (CPU):** `ref_ikc_cpu_plugin.c` (`gcc -std=c99 -Wall -Wextra -Werror -ffp-contract=off`)
- **Layout:** `Q4_K` (`ARCANE_IKC_LAYOUT_Q4_K_PACKED = 3`, `144` B / `256`-element super-block matching `IKC_XETILE16_Q4_K` and GGML `dequantize_row_q4_K`)
- **Models used:** `kimi-code/k3.2-flash` (`high`) implementation + `codex gpt-6.3-astra` (`high`, read-only) audit (`0` Carbon Pro, `0` `icpx`/`ocloc`)

## Changes
1. **`arcane/plugins/hybrid/ikc_q4_k_common.h` (new):** Pure C99/C++20 header (`<stddef.h>`, `<stdint.h>`, `<string.h>`) with `Q4_K` constants, exact IEEE-754 FP16→FP32 decode, overflow-safe shape/byte helpers, exact `get_scale_min_k4` unpacking, `ikc_q4_k_dequant_elem`, and deterministic row generator `ikc_q4_k_fill_layer`.
2. **All 4 hybrid ABI plugins extended to support `Q4_K` alongside `q8_0-planar`:**
   - `arcane/plugins/hybrid/ref_ikc_cpu_plugin.c` — also fixes `valid_host_range` line 152 (`p <= end` → half-open `p < end` with deferred `at_pin_end` check so adjacent zero-gap pins resolve to the second pin in any list order while dangling `pin + bytes` stays `ARC_INVALID`).
   - `arcane/plugins/hybrid/ikc_opencl_plugin.c` — CL1.2 `ikc_q4_k_forward` kernel (`#pragma OPENCL FP_CONTRACT OFF`, no `-cl-mad-enable`), `dlopen("libOpenCL.so.1")` with zero build-time SDK deps.
   - `arcane/plugins/hybrid/ikc_cuda_plugin.cu` — `__global__ ikc_q4_k_forward` with non-FMA `__fmul_rn`/`__fsub_rn`/`__fadd_rn` (source-complete; awaits `nvcc` + proprietary NVIDIA driver).
   - `arcane/plugins/hybrid/ikc_hip_plugin.cpp` — `__global__ ikc_q4_k_forward` with non-FMA intrinsics (source-complete; awaits `hipcc` + AMD ROCm drivers).
3. **`arcane/plugins/hybrid/README.md`:** Documents `Q4_K` manifest convention (`reserved = 3`, `hidden % 256 == 0`), layout mask, and half-open pin-range fix.
4. **`tests/hybrid/test_hybrid_q4k_b70_opencl_live.cpp` (new):** Live B70 OpenCL ↔ CPU `Q4_K` (`5+3` split) test with FP64 oracle, monolithic CPU FP32 check, `q8_0` (`manifest == NULL`) compatibility smoke, negative checks, KV snapshot save/restore, atomic cancel, reverse-order teardown, and `dlclose` (`RTLD_NOLOAD`).

## Live B70 Results (`ASan+UBSan`, `detect_leaks=0`)
- **`live_rc`:** `0` (`PASS`)
- **`journal_fault_delta`:** `0` (`FAULTS_BEFORE=0`, `FAULTS_AFTER=0`)
- **`dmesg_fault_delta`:** `null` (unprivileged `dmesg` restricted)
- **`unloaded`:** `true`, **`q8_compat_pass`:** `true`, **`negative_checks_pass`:** `true`

| Case (`5+3` split, `warmups=2, iter=10`) | Stage 0 GPU (ms med) | Ring (ms med) | Stage 1 CPU (ms med) | Total (ms med) | FP64 `relative_L2` | FP64 `max_abs_err` | Mono FP32 |
|---|---:|---:|---:|---:|---:|---:|---|
| `Q4_K` `H=256, M=4, N=8` | `0.204466` | `0.008615` | `7.140804` | `7.349685` | `2.415852e-07` | `1.840093e-06` | `0 ULP` (byte-exact) |
| `Q4_K` `H=512, M=8, N=8` | `0.824580` | `0.008620` | `56.754102` | `57.591802` | `3.338047e-07` | `1.564595e-06` | `0 ULP` (byte-exact) |

### Phase 2A `q8_0` Regression (`test_hybrid_b70_opencl_live.cpp`, `LIVE_Q8_RC=0`)
| Case (`5+3` split) | Stage 0 GPU (ms med) | Ring (ms med) | Stage 1 CPU (ms med) | Total (ms med) | FP64 `relative_L2` | FP64 `max_abs_err` | Mono FP32 |
|---|---:|---:|---:|---:|---:|---:|---|
| `q8_0` `H=128, M=4, N=8` | `0.035791` | `0.007835` | `0.737119` | `0.781050` | `5.183273e-07` | `4.363626e-05` | `0 ULP` (byte-exact) |
| `q8_0` `H=512, M=8, N=8` | `0.681439` | `0.008740` | `21.996246` | `22.732110` | `1.125765e-06` | `1.043259e-04` | `0 ULP` (byte-exact) |

## Sanitizers & Honest Notes
- **`ASan+UBSan` (`detect_leaks=0`, `halt_on_error=1`):** `exit_code=0`, `0` plugin or test errors.
- **`LSan` (`detect_leaks=1`):** Reported `102` bytes in `3` allocations (`48` direct + `48` + `6` indirect), first caller `<unknown module>` under `PluginRegistry::load_plugin` — identical signature to Phase 2A (possible OpenCL ICD/driver-global state, ownership unresolved; `0` new leaks from Phase 2B).
- **Evidence SHA-256:**
  - `live_results.json`: `542e6c28f292a2b923998df5d9873515f2a2f92986fd605ef824b1fdd08d68ac`
  - `live_lsan_stderr.log`: `ba47b98a832776efcb41d2debf6a39b11b660399025fcbb735fb16a5ab44985f`

## Codex `gpt-6.3-astra` Read-Only Audit (`VERDICT: PASS — 0 P0, 0 P1`)
- Independently reproduced both `Q4_K` FP64 oracle numbers (`2.415852e-7` / `1.840093e-6` and `3.338047e-7` / `1.564595e-6`).
- Zero path leaks; `git diff --check` PASS; C99 & C++20 `-Wall -Wextra -Werror` PASS.
- **4 P2 follow-ups noted (no P0/P1):**
  1. Explicitly pass `-ffp-contract=off` on CPU plugin builds (GNU dialect with `-march=haswell` can emit `vfmadd231ss`).
  2. Validate CUDA/HIP `grid.y` (`rows`) against device grid limits or chunk dispatch.
  3. Add independently decoded golden blocks and an explicit unmatched pin-endpoint case to `test_hybrid_q4k_b70_opencl_live.cpp`.
  4. Clarify `README.md` (`n * (hidden/256) * 144` is row `n`'s byte offset; total layer bytes = `hidden * (hidden/256) * 144`) and note `-Iarcane/plugins/hybrid` for the new live test.
