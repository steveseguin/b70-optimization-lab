# Wave-IKC3B — Standalone Level Zero Tier B Packaging, `intel-bmg-g31.md` & OpenCL C 3.0 `ocloc`/JIT Scan Tests

- **Date (UTC):** 2026-12-30
- **Host:** `steve-b70s` (local `main` only — NO tags, NO external publish, NO upstream PRs)
- **models:** `opus=task-26786 kimi=wave-ikc3a(task-26794) astra=task-26843 carbon=58b8bd4d`
- **playbook:** `updated(playbook/hardware/intel-bmg-g31.md)`

## Changes
1. **3-Layer Standalone Level Zero Tier B (`arcane/src/tier_b/`, `arcane/include/tier_b/`):**
   - Added `arcane/src/tier_b/tier_b_zebin_abi.hpp` separating Host C ABI, `LogicalKernelSpec`, and `CompilerZebinFingerprint` (hidden visibility, removes duplicated `.ze_info` parser).
   - Updated `arcane/include/tier_b/arcane_tier_b_q8p.h` and `arcane/src/tier_b/arcane_tier_b_q8p.cpp` with distinct opaque handles (`arcane_tb_q8p_module_t` / `arcane_tb_q8p_plan_t`) and standalone `arcane_tb_q8p_status_string` (zero `libsycl`, `libze_loader`, or `v0` link dependency).
   - Folded Astra P1/P2 fixes: `arcane_tier_b_v0.cpp` enforces driver `localMemSize >= spec.min_slm_bytes` on RMS/fused RMS; `tier_b_zebin_abi.hpp` normalizes `m.l0.struct_size = sizeof m.l0` and wraps `append()` in `try/catch (...) -> ARCANE_TB_ERR_L0_RUNTIME`.
   - Added `tier_b_zebin_abi.hpp` and `arcane_tier_b_v0.cpp` to `tools/ikc/bindings/lint_policy.json` (`MIT-0 OR Apache-2.0`). Left `tier_b_v0_free_funcs.cpp` untouched.
2. **Hardware Playbook (`playbook/hardware/intel-bmg-g31.md:104`):**
   - Removed the stale `~1.9 ms` launch-latency note and aligned it with verified `B70_PROF=0` vs `B70_PROF=1` Section 5 data.
3. **Real OpenCL C 3.0 `ocloc 26.44` & Card-0 Driver JIT Dump Scan Verification:**
   - Checked in `arcane/tests/fixtures/opencl_ocloc_26_44/{clean,scratch,spill,jit_dump}.ze_info`.
   - Added `arcane/tests/test_ikc_opencl_ocloc_scan.py` covering all 4 `.ze_info` fixtures plus live `ocloc 26.44.40734.11` `.bin` zebin `PASS`/`WARN`/`FAIL` scans via `ikc.pyz`.
   - Ran live Card-0 OpenCL C 3.0 driver JIT dump (`IGC_ShaderDumpEnable=1`): `OCL_asm5fad53be7a419346.progbin` (`5376 B`, identical to `clGetProgramInfo` binary) scanned `PASS [intel-xe] kernels=1 spills=0 scratch_warn=0`, `TOTAL_NEW_GPU_FAULTS=0`, `/tmp/ikc_jit_dump` deleted.

## Verification
- `python3 -B tools/ikc/lint_core.py`: **0 errors**
- `libarcane_tier_b_v0.so` (`13` disjoint `T` exports) & `libarcane_tier_b_q8p.so` (`11` disjoint `T` exports), zero `libsycl`/`libze_loader`/`v0` deps.
- `test_tier_b_facade_cpu`: **`36,435/36,435` OK**; `test_tier_b_q8p_cpu`: **`33,098/33,098` OK**; C99 dual-`.so` consumer clean (`v0=ok q8p=ok`).
- `test_ikc_opencl_ocloc_scan.py`: **`5/5` OK**.
- Dual read-only audits: Carbon Pro `58b8bd4d` (`PASS 0/0/4`), Codex Astra 6.3 `high` `task-26843` (`FAIL 0/2/3` -> both P1s + `struct_size` P2 fixed & re-verified; `intel-bmg-g31.md` passed).
