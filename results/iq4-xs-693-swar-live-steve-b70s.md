# Issue #693 — IQ4_XS 8-Nibble SWAR Table-Free Decode (Card-0 B70 Live ABBA)

- **Date:** `2026-12-30`
- **Host / Device:** `steve-b70s` — `Intel(R) Arc(TM) Pro B70 Graphics` (`BMG-G31`, `0000:43:00.0`, Card 0)
- **Test / Header:** [test_iq4_xs_tablefree_693_gpu.cpp](../arcane/tests/test_iq4_xs_tablefree_693_gpu.cpp), [xe2_iq4_swar.hpp](../arcane/include/kernels/quant/xe2_iq4_swar.hpp)
- **JSON Receipt:** [iq4-xs-693-swar-live-steve-b70s.json](iq4-xs-693-swar-live-steve-b70s.json)
- **Production changes:** **None** (standalone binary, zero engine rebuild)
- **`.ze_info`:** `images=1, kernels=3, spills=0, spill_kernels=[], resource_kernels=[], private_kernels=0, thread_buffer_kernels=0` (SHA-256 `9f1e61b3bbe408daf441757a09ed372fba5156b32b4d1822feac26600a1400fa`)
- **GPU Faults:** `PRE_FAULTS=113, POST_FAULTS=113, DIFF=0` (`TOTAL_NEW_GPU_FAULTS=0`; measured via `journalctl -k -b --no-pager | grep -cE 'Engine reset|GPU HANG|Page fault|fault'`)

## Summary Verdict

**Keep production `DeviceLut` unchanged**; **`SwarTableFree` beats `InklingConst` by `1.68×–1.71×`** at `0-ULP` with `0` spills/private/thread-buffer across all 3 kernels, while L1-cached `DeviceLut` remains **`1.07%–3.22%` faster** than `SwarTableFree` across `M={1,2,4,8}` on Arc Pro B70 (`N=4096, K=6656`).

## Checks

| Build | Result | Notes |
|---|---|---|
| `g++ -O2 -Wall -Wextra -Werror -ffp-contract=off -DB70_SHARED_HOST_ONLY -fsanitize=address,undefined` | **`44/44 PASS`** | `EXHAUSTIVE_SWAR_PROOF: lanes=2897152 mismatches=0` |
| `icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31 -std=c++20 -O2 -ffp-contract=off` (no `-fp-model=precise`) | `76/96` (host FP-fast mismatch; **GPU 4/4 `0-ULP=PASS`**) | Host-side `test_host_gemv_zero_ulp_parity()` failed lines `196`/`219` under `icpx` default `-fp-model=fast` (note: compiler warns `-ffp-contract=off` overrides `-ffp-model=precise` ordering too) |
| `icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31 -std=c++20 -O2 -fp-model=precise -ffp-contract=off` | **`96/96 PASS`** | `EXHAUSTIVE_SWAR_PROOF: lanes=2897152 mismatches=0`, all 4 `M` values `0-ULP=PASS` |

## Live Card-0 ABBA (`-fp-model=precise`, `N=4096, K=6656`, 6-arm ABBA, 20 iters/arm)

| `M` | `DeviceLut` (ms) | `InklingConst` (ms) | `SwarTableFree` (ms) | `SwarTableFree` vs `InklingConst` | `SwarTableFree` vs `DeviceLut` | `0-ULP` |
|---:|---:|---:|---:|---:|---:|---|
| 1 | `0.0476` | `0.0812` | `0.0484` | **`1.678×` faster** | `+1.68%` slower | `PASS` |
| 2 | `0.0938` | `0.1613` | `0.0948` | **`1.7015×` faster** | `+1.07%` slower | `PASS` |
| 4 | `0.1894` | `0.3298` | `0.1925` | **`1.713×` faster** | `+1.64%` slower | `PASS` |
| 8 | `0.3792` | `0.6678` | `0.3914` | **`1.706×` faster** | `+3.22%` slower | `PASS` |

## Recommendation

1. Do **not** replace L1-cached `DeviceLut` in `xe2_iquant_gguf.hpp` with `SwarTableFree` on BMG-G31 (`DeviceLut` is `1.07%–3.22%` faster in every batch size tested).
2. Consider auditing `InklingConst` call sites (`xe2_inkling_ops.hpp:282-291`) in a dedicated Inkling wave — either `SwarTableFree` (`1.68×–1.71×` faster, zero LUT pointer) or `DeviceLut` (`~1.71×–1.76×` faster) offers a clean `0-ULP` win over `InklingConst`.
