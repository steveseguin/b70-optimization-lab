# Hybrid Phase 2C — Live Arc Pro B70 `Q6_K` & Autoregressive KV-Cached Transformer Receipt

- **Host:** `steve-TURIND8-2L2T`
- **Base commit:** `f7e12c3df15ad6c29bd6006104dd94b41bc6a2f9`
- **Device (Stage 0, OpenCL via `dlopen("libOpenCL.so.1")`):** `Intel(R) Arc(TM) Pro B70 Graphics` (`0000:03:00.0`, `32,530,182,144` B / `30.30 GiB`)
- **Stage 1 (CPU):** `ref_ikc_cpu_plugin.c` (`gcc -std=c99 -Wall -Wextra -Werror -ffp-contract=off ... -lm -lpthread`)
- **Models used:** `kimi-code/k3.2-flash` (`high`) implementation + `codex gpt-6.3-astra` (`high`, read-only) audit (`0` Carbon Pro, `0` `icpx`/`ocloc`)

## Summary of Changes
1. **`docs/release-notes/arcane-v2.12-universal.md`:** Added refreshed `f54261f1da` Linux tarball checksums (`bmg_g31` `dfa988f67e0c7b859073f31ff27dc21758d4fc945477b361dce0ffd4396feae9`, `bmg_g21` `b1cf58650723da3a20c157b2c2f0ec430d64c9378fe55d018edb95ebe1a01935`), preserved the initial `d502c7272d` live-receipt row and all 4 `[PENDING_WIN11_BUILD]` table cells, and added Day-1 Ajax-9B / native GGUF `--lora` + encrypted P2P bridge highlights and receipt links.
2. **ABI & shared headers:**
   - `arcane/include/hybrid/arcane_backend_abi.h`: purely additive `ARCANE_IKC_LAYOUT_Q6_K_PACKED = 7`.
   - `arcane/plugins/hybrid/ikc_q6_k_common.h` (new): exact GGML `block_q6_K` (`210` B / `256` elems, `IKC_XETILE16_Q6_K = 14`).
   - `arcane/plugins/hybrid/ikc_transformer_common.h` (new): manifest packing `reserved = (mode << 16) | layout`, IEEE-754 RNE `BF16`/`FP16` conversions, role seeds, norm generator, and geometry validation.
3. **All 4 hybrid ABI plugins (`ref_ikc_cpu_plugin.c`, `ikc_opencl_plugin.c`, `ikc_cuda_plugin.cu`, `ikc_hip_plugin.cpp`):**
   - Added `Q6_K` matvec (`mode=0, layout=7`) and full autoregressive KV-cached Transformer block mode (`mode=1`, `Q4_K`/`Q6_K`): RMSNorm (`eps=1e-5`) + RoPE (`theta=10000`) + `BF16`/`FP16` KV cache + causal online-softmax GQA + SwiGLU + residuals.
   - Folded all 4 Astra P2s from Phase 2B (`#pragma STDC FP_CONTRACT OFF` / `-ffp-contract=off`, CUDA/HIP `grid.y <= 65535` chunking, golden `Q4_K` + unmatched pin-endpoint tests, `README.md` row-offset vs total layer-bytes wording + `-Iarcane/plugins/hybrid`).
   - Fixed both Codex Phase 2C P1 findings prior to final verification: (a) mode-1 `(uint64_t)rows * hidden > UINT32_MAX` guard + `size_t` RoPE offset across OpenCL/CUDA/HIP; (b) deferred `at_pin_end` rejection in `valid_host_range` across OpenCL/CUDA/HIP matching the CPU reference.
4. **Tests:** Added `tests/hybrid/test_hybrid_transformer_b70_opencl_live.cpp` (with unmatched `pin + bytes` checks on BOTH OpenCL and CPU, independent golden `Q6_K` decode with `std::isfinite`, and `memset` null guard) and updated `tests/hybrid/test_hybrid_q4k_b70_opencl_live.cpp`.

## Live B70 Verification (`ASan+UBSan`, `detect_leaks=0:halt_on_error=1`)
- **`TF_RC=0`, `Q4K_RC=0`, `Q8_RC=0`, `RT_RC=0`**
- **`journal_fault_delta`:** `0` (`FAULTS_BEFORE=0`, `FAULTS_AFTER=0`) | **`dmesg_fault_delta`:** `null` (unprivileged `dmesg` restricted)
- **`golden_q6k_pass`:** `true` (`max_abs_err=0`) | **`unmatched_pin_endpoint_pass`:** `true` (`OpenCL=1`, `CPU=1`) | **`negative_checks_pass`:** `true` | **`unloaded`:** `true`

| Workload (`5+3` split: B70 OpenCL `[0,5)` → ring → CPU `[5,8)`) | Prefill (ms) | Decode med (ms/step) | GPU (ms) | Ring (ms) | CPU (ms) | FP64 worst `rel_L2` | FP64 worst `max_abs` | Exactness / KV Checks |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Q6_K` matvec (`H=256, M=4, N=8`) | — | — | `0.605` | `0.0089` | `13.594` | `7.935729e-07` | `2.923884e-06` | `0 ULP` byte-exact vs mono FP32 |
| `Q4_K` Transformer (`BF16` KV, `H=256, 4h/2kv, N=8`) | `86.982` | `12.470` | `1.043` | `0.0097` | `11.418` | `3.025342e-07` | `1.087828e-06` | `prefill8-vs-incr rel_L2=0`; KV rollback bit-exact |
| `Q6_K` Transformer (`FP16` KV, `H=256, 4h/2kv, N=8`) | `120.294` | `22.787` | `3.304` | `0.0101` | `19.479` | `5.375445e-05` | `3.380912e-04` | `prefill8-vs-incr rel_L2=0`; KV rollback bit-exact |

- **Regressions:** Phase 2B `Q4_K` (`golden_q4k_pass=true`, `unmatched_pin_endpoint_pass=true`, `0 ULP`), Phase 2A `q8_0` (`0 ULP`), and Phase 1B runtime (`0 ULP`) all PASS.
- **LSan (`detect_leaks=1`):** Identical `102` bytes in `3` allocations (`48` direct + `48` + `6` indirect), `<unknown module>` under `PluginRegistry::load_plugin` (`0` new leaks vs Phases 2A/2B).
- **Evidence SHA-256:**
  - `live_results.json`: `2c89a30bcf59d8b07ff1d26c03c527594dfd8a1445fbea5266010a26955faeb8`
  - `live_lsan_stderr.log`: `125c424bd34a2bb70fb3065023da3966a0b3bf0a146fbfcc8c0f7670e6060494`

## Codex `gpt-6.3-astra` Read-Only Audit Trail
- **v1 (`high`):** `FAIL (0 P0, 2 P1)` — caught mode-1 32-bit activation index overflow on large GPUs and GPU plugins accepting unmatched `pin + bytes` endpoints.
- **v2 (`high`):** **`VERDICT: PASS — 0 P0, 0 P1`** (both P1s verified resolved across all 3 GPU plugins, OpenCL & CPU endpoint tests verified, `git diff --check` clean, zero path leaks). Residual P2 notes recorded in the JSON receipt.
