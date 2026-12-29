# Wave-65 — Blueprint G4 Tier B L0/AOT Facade (`@status: experimental`), `#701` 5-Peer Labeling & `#581` Sources

- **Date (UTC):** 2026-12-29
- **models:** opus=W65 kimi=W65 astra=W65 carbon=W65
- **playbook:** updated(playbook/hardware/intel-bmg-g31.md, playbook/PATTERNS.md, playbook/ANTI-PATTERNS.md)
- **Card / Driver / Toolchain:** Card 4 (`0000:a3:00.0`), NEO driver `17014558`, `Intel(R) oneAPI DPC++/C++ Compiler 2026.1.1 (2026.1.1.20260724)`, `ocloc 26.22.38646.7` / `26.44.40734.8`
- **Gate Result:** **`ok: True`** (`20/20` gates `pass`), `TOTAL_NEW_GPU_FAULTS=0` (`DMESG_FAULT_DIFF=CLEAN`)
- **CPU Gate:** `test_tier_b_facade_cpu` ASan+UBSan+LSan (`-Wall -Wextra -Werror -ffp-contract=off -DTIER_B_V0_HOST_ONLY -DB70_SHARED_HOST_ONLY`): **`36,384` checks, `0` failed**; pure-C `c11 -fshort-enums` and `c99` header checks PASS.

## Track A — Blueprint G4 Tier B C-ABI Facade (`arcane/{include,src,tests}/tier_b/`, `arcane/include/kernels/tier_b/`)

- **Zero-SYCL facade:** Links neither `libsycl` nor `libur_` (`facade_no_sycl: pass`, `runner_no_sycl: pass`).
- **ABI & Spill Gates (`ocloc 26.22` vs `26.44`):** Both `simt` (`rms_norm_row`, `fused_residual_rms_norm`) and `esimd` (`vec_scale_add`) report `abi_identical=true`, `explicit_args_identical=true`, `spill_gate_ok=true`, `diffs=[]`, `spills=[]`.
- **0-ULP Parity (all 6 arms: Tier A first/last + Tier B `22_imm`, `22_reg`, `44_imm`, `44_reg`):** `tier_a_bit_mismatches=0`, `oracle_bit_mismatches=0`, `oracle_signed_zero_mismatches=0`, `oracle_nan_payload_mismatches=0`, `repeat_bit_mismatches=0`, `fused_vs_unfused_bit_mismatches=0`, `event_chain_ok=true`, `event_chain_bit_mismatches=0`, `teardown_ok=true`.
- **Negative Refusals & NEO `17014558` Driver Behavior:** `8/8` driver-enforceable refusals pass on every Tier B arm (`null list`, `misaligned`, `overlap`, `ordinary memory`, `past the allocation`, `list of another context`, `event of another context`, `copy queue`). On real Intel NEO `17014558` (26.44), `zeMemGetAllocProperties` / `zeMemGetAddressRange` track device USM driver-wide across same-device contexts, so `foreign_context_usm` returns `"ok"` (`foreign_context_usm_refused: false`). Documented honestly in [`arcane_tier_b_v0.h`](../arcane/include/tier_b/arcane_tier_b_v0.h) alongside the L0 v1.x `zeEventPoolGetDevices` caller-enforced contract; `check_usm()` stays strict for any per-context-tracking driver.

### Measured Tier B vs Tier A Overhead Table (Card 4 `0000:a3:00.0`)

| Arm | Op | Launches | Single µs (A / B) | Burst Submit µs/op (A / B) | Burst Submit µs/launch (A / B) | Burst Wall µs/op (A / B) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `tier_b_22_imm` | `rms_norm_row` | 1 | 17.84 / 16.42 | 1.86 / 1.73 | 1.86 / 1.73 | 11.89 / 9.25 |
| `tier_b_22_imm` | `vec_scale_add` | 1 | 5.39 / 6.59 | 1.94 / 1.83 | 1.94 / 1.83 | 1.96 / 1.85 |
| `tier_b_22_imm` | `unfused_vec_then_rms` | 2 | 14.78 / 16.08 | 3.80 / 3.50 | 1.90 / 1.75 | 9.43 / 9.26 |
| `tier_b_22_imm` | `fused_residual_rms_norm` | 1 | 14.12 / 14.73 | 1.93 / 1.95 | 1.93 / 1.95 | 9.28 / 9.07 |
| `tier_b_22_reg` | `rms_norm_row` | 1 | 17.84 / 20.36 | 1.86 / 0.90 | 1.86 / 0.90 | 11.89 / 11.49 |
| `tier_b_22_reg` | `vec_scale_add` | 1 | 5.39 / 9.61 | 1.94 / 0.94 | 1.94 / 0.94 | 1.96 / 1.81 |
| `tier_b_22_reg` | `unfused_vec_then_rms` | 2 | 14.78 / 18.77 | 3.80 / 1.84 | 1.90 / 0.92 | 9.43 / 11.07 |
| `tier_b_22_reg` | `fused_residual_rms_norm` | 1 | 14.12 / 17.73 | 1.93 / 1.15 | 1.93 / 1.15 | 9.28 / 10.21 |
| `tier_b_44_imm` | `rms_norm_row` | 1 | 17.84 / 18.48 | 1.86 / 1.67 | 1.86 / 1.67 | 11.89 / 10.75 |
| `tier_b_44_imm` | `vec_scale_add` | 1 | 5.39 / 6.51 | 1.94 / 1.79 | 1.94 / 1.79 | 1.96 / 1.81 |
| `tier_b_44_imm` | `unfused_vec_then_rms` | 2 | 14.78 / 16.02 | 3.80 / 3.53 | 1.90 / 1.76 | 9.43 / 9.31 |
| `tier_b_44_imm` | `fused_residual_rms_norm` | 1 | 14.12 / 14.81 | 1.93 / 2.01 | 1.93 / 2.01 | 9.28 / 9.16 |
| `tier_b_44_reg` | `rms_norm_row` | 1 | 17.84 / 15.38 | 1.86 / 0.89 | 1.86 / 0.89 | 11.89 / 9.42 |
| `tier_b_44_reg` | `vec_scale_add` | 1 | 5.39 / 9.55 | 1.94 / 0.95 | 1.94 / 0.95 | 1.96 / 1.83 |
| `tier_b_44_reg` | `unfused_vec_then_rms` | 2 | 14.78 / 18.82 | 3.80 / 1.81 | 1.90 / 0.91 | 9.43 / 11.11 |
| `tier_b_44_reg` | `fused_residual_rms_norm` | 1 | 14.12 / 17.73 | 1.93 / 1.16 | 1.93 / 1.16 | 9.28 / 10.42 |

### Fused vs Unfused Span (`fused_residual_rms_norm` vs `unfused_vec_then_rms`)

| Arm | Single µs (unfused → fused, saved) | Burst Submit µs/op (unfused → fused, saved) | Burst Wall µs/op (unfused → fused, saved) |
| --- | ---: | ---: | ---: |
| `tier_a_first` | 14.80 → 14.22 (+0.58) | 3.81 → 1.96 (+1.85) | 9.44 → 9.28 (+0.16) |
| `tier_a_last` | 14.76 → 14.01 (+0.75) | 3.79 → 1.90 (+1.88) | 9.41 → 9.27 (+0.14) |
| `tier_b_22_imm` | 16.08 → 14.73 (+1.34) | 3.50 → 1.95 (+1.55) | 9.26 → 9.07 (+0.19) |
| `tier_b_22_reg` | 18.77 → 17.73 (+1.04) | 1.84 → 1.15 (+0.69) | 11.07 → 10.21 (+0.86) |
| `tier_b_44_imm` | 16.02 → 14.81 (+1.21) | 3.53 → 2.01 (+1.52) | 9.31 → 9.16 (+0.15) |
| `tier_b_44_reg` | 18.82 → 17.73 (+1.09) | 1.81 → 1.16 (+0.66) | 11.11 → 10.42 (+0.69) |

Key takeaway: Tier B regular command lists (`reg`) cut burst host submit cost roughly in half (`1.86–1.94 → 0.89–0.95 µs/launch`, `unfused 3.80 → 1.81–1.84 µs/op`), while immediate lists (`imm`) match or slightly edge Tier A on burst wall time (`11.89 → 9.25–10.75 µs` on `rms_norm_row`, `9.28 → 9.07–9.16 µs` on `fused_residual_rms_norm`).

## Track B — `#701` 5-Peer Labeling & `#581` Sources Fold (`Kimi K3.2 Flash`, audited by `Carbon Pro` `PASS_WITH_FIXES` `0/1/5` → ALL fixed)

- **`#701`:** Updated `playbook/hardware/intel-bmg-g31.md`, `playbook/PATTERNS.md`, and `playbook/ANTI-PATTERNS.md` to cleanly separate measured 2-card 1-peer (`20.422/20.419/20.345 GB/s`), isolated W46 Probe 46P (`28.675/28.674/28.535/26.135 GB/s`), and derived W44 (`26.61`/`18.11 GB/s`) estimates with exact formulas; completion-cap labeled unconfirmed hypothesis.
- **`#581`:** Folded 12 new Dec 23–28 sections into `suggestions/findings/sources.md`, updated the LyriC-spec row, kept `Last checked 2026-12-27`, and excluded AGPL-3.0 `urakozz/intel-arc-inference-server` (`0` duplicate headings, `0` broken links).

## Track C — Wave-66 `#716` LFM2.5-24B-A2B DSpark Scout (`Carbon Pro`)

- Located official GGUF sidecar `LiquidAI/LFM2.5-24B-A2B-DSpark-GGUF` (`LFM2.5-24B-A2B-DSpark-F16.gguf`, `632.95 MiB`, SHA-256 `0cd847ca…1a0f`, license `lfm1.0`) and target `LiquidAI/LFM2.5-24B-A2B-GGUF` (`LFM2.5-24B-A2B-Q8_0.gguf`, `23.743 GiB`, SHA-256 `f09bf094…30b6`, `lfm1.0`).

## Audits & CI

- `Claude Opus 5.6`: initial G4 implementation + 14-fix pass.
- `Codex Astra 6.3` (`xhigh` FAST): initial audit (`0/7/7` BLOCK) + delta re-audit (`8/14` fixed) + final 7-item surgical fix pass (`ASTRA_FIX_EXIT=0`).
- `Kimi K3.2 Flash`: Track B (`#701` + `#581`).
- `Gemini 4 Carbon Pro`: Track B audit (`0/1/5` fixed) + Track C `#716` scout.
- CI registered in `.github/workflows/repository-hygiene.yml` (`Test Wave-65 Tier B G4 C-ABI facade CPU & header gates`: ASan/UBSan `-DB70_SHARED_HOST_ONLY`, C11 `-fshort-enums`, C99, and `arcane_kernel_gate.py env-check --no-allowlist`).
