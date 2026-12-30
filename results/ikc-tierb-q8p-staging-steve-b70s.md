# Wave-IKC1C — Tier B Q8P Facade & ESIMD Free-Function Kernel Staging (`steve-b70s`)

- **Host / GPU:** `steve-b70s` — Intel(R) Arc(TM) Pro B70 Graphics (`BMG G31`, `0000:43:00.0`, `vendor=0x8086`, `device=0xe223`).
- **Toolchain:** `icpx 2026.3.0 (2026.3.0.20261206)` + `ocloc 26.44.40734.11`. *(No `ocloc 26.22` on `steve-b70s`; N/N+1 ABI comparison pending a `26.22` host or staged binary.)*
- **Isolation:** Strictly 5 new files under `arcane/{include,src,tests}/tier_b/`. Zero edits under `arcane/include/kernels/**` (Wave-73E recursive-scan safe), zero edits to `tools/ikc/*.py`, and zero edits to `arcane_tier_b_v0.{h,cpp}`.
- **models:** `opus=impl kimi=none astra=audit-xhigh(1/2/5-fixed) carbon=r1-pass(0/0/5)+r2-pass(0/0/2)`
- **playbook:** `updated(playbook/hardware/intel-bmg-g31.md)`
- **Receipt JSON:** [`results/ikc-tierb-q8p-staging-steve-b70s.json`](ikc-tierb-q8p-staging-steve-b70s.json)

## Real `.ze_info` ABI Discovery (`icpx 2026.3.0` + `ocloc 26.44.40734.11`)

- Without `-fsycl-device-code-split=off`, `sycl-post-link` splits the 20 default Q8P free-function kernels into **6 separate `.spv`/`.zebin` images** grouped by `work_group_size<1, WK>` (`wg4`, `wg8`, `wg11`, `wg16`, `wg20`, `wg24`), plus a 7th image with 34 Tier A functor kernels.
- **With `-fsycl-device-code-split=off`**, all free-function kernels land in a **single `.zebin`** (`all_q8p.zebin`: 54 kernels = 20 free + 34 Tier A; `all48.zebin`: 82 kernels = 48 free + 34 Tier A).
- Observed payload layout (uniform across all 20 default and 48 full variants):
  - `grf_count = 128`, `simd_size = 1`, `barrier_count = 1`, `required_work_group_size = null`.
  - **Single implicit arg:** `private_base_stateless` at offset `0` (`8 B`) — NO `local_size` implicit arg.
  - **Explicit args from offset `8`:** GEMM `4× ptr + 5× u32` (last scalar at offset `56`), QKV `8× ptr + 6× u32` (last scalar at offset `92`).

## Dual Audit Summary & Fixes

- **Carbon Pro R1 (`8c5367bf`):** `PASS` (`P0=0, P1=0, P2=5`).
- **Codex Astra 6.3 `xhigh` R1 (`task-25870`):** `FAIL` (`P0=1, P1=2, P2=5`) — caught 3 real defects, all fixed:
  - **P0-1:** `arcane_tier_b_q8p.cpp` inherited v0's `local_size (0/12) + private_base_stateless (16/8)` / `kExplicitBegin=24` layout, rejecting all real Q8P `.zebin` images. Updated to `private_base_stateless (0/8)` / `kExplicitBegin=8` and updated the mock `.ze_info` generator + negative tests.
  - **P1-1:** Flattened `slm[24][kMaxM]` → `slm[24 * kMaxM]` with offset-based `fold_tree(base, offset, n, stride)` in `tier_b_q8p_kernels.hpp` to eliminate cross-subarray pointer arithmetic UB in the QKV CPU model.
  - **P1-2:** Added `required_slm_bytes()` (`64 * rc * n_tiles * wg_k` for GEMM `wg_k > 1`, `68 * rc * wg_k` for QKV) and `requires_barrier()` validation in `check_execution_env()`, plus `props.localMemSize >= required_slm_bytes()` in `open_kernel()`.
- **Also applied:** 4 `const` removals on `es::simd` temporaries (`v16/v8/v4/v2`) for `icpx 2026.3.0` `select()`, `Buffer::~Buffer()` mock cleanup, and `std::isfinite` checks in `test_tier_b_q8p_cpu.cpp`.
- **Carbon Pro R2 Delta (`5580e5e4`):** `PASS` (`P0=0, P1=0, P2=2`, non-blocking).

## Verification Gates

- **Static / CPU:** `gcc -std=c99` and `gcc -std=c11 -fshort-enums` PASS; `test_tier_b_q8p_cpu` (ASan+UBSan) **`32,659 / 0 failed`**; `test_tier_b_facade_cpu` linked with `arcane_tier_b_q8p.cpp` **`36,384 / 0 failed`**; `libarcane_tier_b_q8p.so` `ldd -r` clean (zero `libsycl`, `libur_`, `libze_loader`); `env-check --no-allowlist` **`66/0/0/0/0`**.
- **Spill audits (`arcane_kernel_gate.py spill-check --require-zero-all` + clean `ocloc` logs):**
  - Default 20-variant image (`54` kernels): `0` spills, `0` private, `0` thread_buffer (`ok: true`).
  - `TIER_B_Q8P_ALL_VARIANTS` (`82` kernels): `0` spills, `0` private, `0` thread_buffer (`ok: true`).
  - Real `arcane_tb_q8p_zebin_check`: `all_q8p.zebin` → `rc=0 mask=0x18`; all 6 split images → `rc=0` (`0x8`/`0x18`); Tier A functor-only image → `rc=6 mask=0x0`.
- **Live Card-0 L0 GPU Smoke (`all48.zebin` via `libarcane_tier_b_q8p.so` + `libze_loader`, zero `libsycl`):**
  - `shortlist_k2048_m4`: `max_abs=0.000e+00`, `rel_l2=0.000e+00`.
  - `shortlist_k2048_m7_bias_add`: `max_abs=0.000e+00`, `rel_l2=0.000e+00`.
  - `generalized_k2816_m3_nt2`: `max_abs=0.000e+00`, `rel_l2=0.000e+00`.
  - `generalized_k4096_m8`: `max_abs=0.000e+00`, `rel_l2=0.000e+00`.
  - `generalized_smallk512_m4`: `max_abs=0.000e+00`, `rel_l2=0.000e+00` *(small-K `< 1024` verified bit-exact on BMG-G31 silicon)*.
  - `generalized_smallk256_m2`: `max_abs=0.000e+00`, `rel_l2=0.000e+00` *(small-K `< 1024` verified bit-exact on BMG-G31 silicon)*.
  - `QKV k=2048 n=(64,32,32)`: `max_abs=3.815e-06`, `rel_l2=1.351e-08`, `row0_bit_diff(M1 vs M4)=0`, `row0_bit_diff(M1 vs M8)=0`.
  - **`TOTAL_NEW_GPU_FAULTS=0`**.
