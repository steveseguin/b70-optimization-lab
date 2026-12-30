# Wave-IKC1D — Vulkan Backend Profile on Intel Arc Pro B70 (`steve-b70s`)

- **Host / GPU:** `steve-b70s` — Intel(R) Graphics (BMG G31), `0000:43:00.0`, `vendor=0x8086`, `device=0xe223`, Vulkan API `1.4.318`, driver `0x6402008` (`Mesa 25.2.8-0ubuntu0.24.04.5`).
- **Scope / Isolation:** Second real backend profile (`tools/ikc/profiles/vulkan/`), shader & runner suite (`arcane/tests/ikc_vulkan/`), and test suite (`arcane/tests/test_ikc_vulkan_profile.py`). Zero edits to `tools/ikc/*.py` Core files (empty diff vs frozen Core baseline `2afd494a60`), zero edits to `tools/ikc/profiles/intel-xe/*`, and zero edits under `arcane/include/kernels/**`.
- **models:** `opus=none kimi=impl astra=none carbon=audit(1-round-5p1-fixed)`
- **playbook:** `updated(playbook/hardware/intel-bmg-g31.md)`
- **Receipt JSON:** [`results/ikc-vulkan-b70-steve-b70s.json`](ikc-vulkan-b70-steve-b70s.json)

## Honest ANV `VK_KHR_pipeline_executable_properties` Finding

Mesa `25.2.8` ANV on BMG-G31 exposes 12 `UINT64` statistics (`format=2`): `Instruction Count`, `SEND Count`, `Loop Count`, `Cycle Count`, `Spill Count`, `Fill Count`, `Scratch Memory Size`, `Max dispatch width`, `Max live registers`, `Workgroup Memory Size`, `Source hash`, `Non SSA regs after NIR`.

- **No spill-bytes statistic exists.** `Spill Count` and `Fill Count` are instruction counts, never bytes.
- `profile.json` sets `backend_caps`: `spill_bytes: false`, `spill_count: true`, `scratch_bytes: false`, `private_bytes: false`, `register_gates: false`, and omits `"default"` so bare CLI calls still default to `intel-xe`.
- `probe()` reports `spill_bytes: {"value": null, "status": "unsupported"}` on count-only receipts, places counts in `spill_count` (failing with exit `1` when `> 0`), returns `5/unsupported` on raw SPIR-V or `spirv-val` text (with `exit_code=0/None`), and returns `1/fail` immediately on non-zero `exit_code`.

## Live Card-0 Results (`0000:43:00.0`)

- **L (`ikc:layout/q8_0-planar@1`):**
  - `golden_64x256` (`N=64, K=256`): `planar_sha256 = d78b35ed74eacdce3869d060b87e19da237612fbc260dc56f5995a7e1498f414` (matches registered golden hash; bijection & unpack exact; source unmodified).
  - `non_tile_edge_13x192` (`N=13, K=192`): `planar_sha256 = d3b54cf2cf4798e603bd777d5a106bd93b0faae9f5619dc74971663620ec5b31` (exact bijection & unpack).
  - Non-multiple-of-64 `K` fail-closed rejected.
- **N (`BOUNDED`, FP64 host reference):**
  - `rms_norm_row`: `max_rel_err = 1.53375475e-07` (tol `1e-4`), `rel_l2 = 5.19575788e-08` (tol `1e-5`), `nonfinite = 0`.
  - `q8_planar_gemm` (`M=8, K=2048, N=1024`): `task_gate_pass = true`, `naive_vs_vec_max_abs_diff = 0.0`, `nonfinite = 0`.
- **X (`VK_KHR_pipeline_executable_properties`):** `spill_bytes = null/unsupported`, `spill_count = 0/pass`, `total_fill_count = 0`.
- **P-method (methodology validation only, not rival P):** 24 ABBA blocks (96 timed steps, `timestampPeriod_ns = 52.0833`): `mean_naive_ns = 316706.8`, `mean_vec_ns = 190834.8`, `naive/vec = 1.6596×`, A/A calibration mean ratio `1.0023`.
- **GPU Faults:** `TOTAL_NEW_GPU_FAULTS=0`.

## Audit & Verification

- Carbon Pro 1-round read-only audit (`05fd6c0a`): `0 P0 / 5 P1 / 5 P2` → all 5 P1s and key P2s fixed in 1 pass:
  1. `object_pairs_hook` rejecting duplicate JSON dict keys + `parse_constant` rejecting `NaN`/`Infinity` + rejecting conflicting sibling sections & non-integer `format` entries.
  2. Non-zero `exit_code` checked first and returns `(1, fail)` across all inputs including raw SPIR-V/empty/malformed blobs.
  3. OOB read guard (`if (n < pc.n)`) on `wb.w[s_word]` in `q8_planar_gemm_vec.comp`.
  4. Enabled `VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR { .pipelineExecutableInfo = VK_TRUE }` + `VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR`.
  5. Destroyed `bgx`/`bgw`/`bgy` and freed host arrays before `vkDestroyDevice`; deferred `fopen(json_path, "w")` until receipt emission; poisoned `bgy` before `vec`; checked `st->format == UINT64`.
- Re-verified:
  - `python3 -B arcane/tests/test_ikc_vulkan_profile.py` → **17/17 OK** (`2.056s`, `should_not_exist.json` absent).
  - `tools/ikc/lint_core.py` → `0 errors`; `git diff 2afd494a60 -- tools/ikc/*.py` → empty.
  - `test_ikc_multi_profile_default.py` (`6/6`), `test_ikc_offline_profiles.py` (`34/34`), `test_ikc_lints.py` (`12/12`) → all OK.
  - Zero temp binaries or `.spv` files in repo.
