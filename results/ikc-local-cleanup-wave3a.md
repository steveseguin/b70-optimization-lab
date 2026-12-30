# Wave-IKC3A — Local Vendor-Neutral IKC Cleanup, Layout Specs/Vectors & Contract Hardening

- **Date (UTC):** 2026-12-30
- **Host:** `steve-b70s` (local `main` only — NO tags, NO external publish, NO upstream PRs)
- **models:** `opus=task-26766+task-26841 kimi=task-26794 astra=task-26831+task-26927 carbon=a0a436ae+bfa15875`
- **playbook:** `no-change(vendor-neutral IKC Core CLI, contract validator, offline scanner hardening, and layout specs/reference vectors; zero GPU kernel changes)`

## Changes
1. **Vendor-Neutral Core & UX (`tools/ikc/{cli.py,offline.py,build_pyz.py,bindings/arcane_gate.py}`):**
   - Kept all 4 backend profiles (`intel-xe`, `amd-rocm`, `nvidia-cuda`, `vulkan`) and removed hardcoded `arcane/` paths outside `bindings/`.
   - `scan` prints a 1-line summary + offenders (`--json` for machine output), `spills=fail` / `scratch=warn`; added `plan` + `compare`; updated `docs/ikc-consensus-plan.md` to remove stale unimplemented `ikc bench`/`ikc calib` claims.
   - Deleted `/home/steve/src/llama.cpp-ikc-3e9bf4a132b4` (`~1.1 GiB` reclaimed on `/`); `llama.cpp` adapter/PR work is permanently dropped.
2. **Spec-Complete Layouts & Standalone Reference Packers:**
   - Added `spec/ikc/layouts/{q8_0_planar_v1,xetile16_v0}.md`, pure C99 headers `spec/ikc/reference/{ikc_q8_0_planar,ikc_xetile16}.h`, Python reference packers `tools/ikc/layouts.py` (`ikc check-layout`), 32 binary test vectors (`tools/ikc/vectors/*.bin` + `manifest.json`, `55,783 B`), and `arcane/tests/test_ikc_layouts_c99.c` (`494/494`, C++20 cross-check `1,498/1,498`).
   - Added SPDX entries for both reference headers in `tools/ikc/bindings/lint_policy.json` and included `.bin` in `build_pyz.py`.
3. **Dual-Audit Hardening (`R1+R2` Carbon Pro + Codex Astra 6.3 `high`):**
   - `contracts.py`: rejects mode-less `stable` oracles, unpinned `stable` bounds/gates, nested implicit-stable bypasses (keeping explicit `draft`/`experimental` bindings allowed for `pilot2_g0_manifest.json`), nested bound overrides without `oracle_id`, implicit-stable LOSSY waivers, `deprecated` refs, registered label overrides, non-string/blank `canonical_id`, and float64-rounded equality (`Decimal`).
   - `offline.py`: `verify()` enforces `schema`, `plan["block_order"]`, and `plan["buckets"]`; `_validate_plan_doc()` checks `plan_sha256`, `>= 3` blocks/bucket, multi-bucket per-bucket `aa_samples`, variance, zero-denominators, and `max_n_pairs`; `compare` rejects `{}` / mismatched or one-sided `profile_id` / `pass -> unsupported|skipped|native_fallback|missing`, uses tuple keys to avoid duplicate-name `"k#2"` collisions, and compares `max_spill_bytes` in diagnostics (`[4,8] -> [1,10]`).
   - Scanners: `intel-xe` (`exit_code=bool -> 5`, UTF-8 decode -> `5`, `simd_size` ∈ `{8,16,32}` split from spills, non-YAML appended diagnostic scan), `amd-rocm` (conflicting aliases & `amdhsa.kernels`+`kernels` -> `5`, quoted YAML keys, scratch-only `spill_bytes=None`), `nvidia-cuda` (`finditer` same-line duplicates, float values like `8.0 bytes` & pre-header positive spills -> `5`), `vulkan` (rejects nested `executables`/`pipelines`/flat keys next to `stats`, `Scratch Memory Size` warns with exit `0`, honest `None` on mixed-coverage aggregate).
   - `layouts.py`: uses `memoryview(data).nbytes` and bounded `--cmd` stderr/output-file reads.

## Verification
- `python3 -B tools/ikc/lint_core.py`: **0 errors**
- `arcane_kernel_gate.py env-check --no-allowlist`: **`ok`, 66 scanned, 0 violations**
- `arcane_kernel_gate.py g0-validate --all`: **`7/7` OK**
- `test_ikc_wave3a_cleanup.py`: **`26/26` OK**
- `test_ikc_phase0a_negatives.py`: **`120/120` OK**
- `test_ikc_offline_profiles.py`: **`33/33` OK**
- `test_ikc_vulkan_profile.py`: **`16/16` OK (`6` live GPU tests skipped)**
- `test_ikc_lints.py`: **`12/12` OK**
- `test_arcane_kernel_gate.py`: **`10/10` OK**
- `test_ikc_multi_profile_default.py`: **`6/6` OK**
- `test_ikc_phase2d_tooling.py`: `58/59` — 1 pre-existing upstream drift from `94b834c693` (`results/ikc-direct-consumers-phase2-v0.json` stale on `xe_lpg_muse_tiles.hpp`; left untouched).
- Ephemeral `/tmp/ikc.pyz` (`107K`, `55` entries, `BAD_NAMES=[]`, deleted): `check --demo` pass, `check-layout xetile16` `14/14`, `check-layout q8_0-planar` `2/2`.
