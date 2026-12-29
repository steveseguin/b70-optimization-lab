# Wave-68 — IKC Phase 0a (Zero-GPU Registries, Gate Fixes, `ikc.pyz`, Blueprint Fixes & `tools/xe_calib/`)

- **Date:** 2026-12-29 (UTC)
- **models:** `opus=W68 kimi=W68 astra=W68 carbon=W68`
- **playbook:** `no-change (zero-GPU IKC Phase 0a gates, registries, SPDX, and tooling)`
- **Base commit:** `3837588343` (`docs: add IKC v0.3 consensus plan and sync Intel Xe kernel blueprint`)
- **Plan:** [`docs/ikc-consensus-plan.md`](../docs/ikc-consensus-plan.md) §3 Phase 0a / §4 DoD
- **GPU activity:** **Strictly zero** (zero GPU runs, zero AOT `ocloc` links; host `icpx -fsycl -fsyntax-only` only on `tools/xe_calib/xe_calib.cpp`).
- **External publication:** None (no `neural.download/ikc`, public `ikc.pyz`, or upstream PRs).

## Summary of Landed Work (3 Disjoint Tracks + Cross-Model Audits)

### Track 0a-1 — Registries, Manifests & 89-Header Triage (`Claude Opus 5.6`, Carbon Pro audit `0/2/5` → ALL fixed)
- `arcane/include/kernels/registry/layouts_v0.json`: migrated to multi-layout `layouts[]` (`xetile16_v0` 13 types with native GGML `type_key.block_bytes`, `MXFP4` `status: "experimental"`, `nemochonk_mxfp4` `temp_scratch`, plus `bf16_row_major_2d_and_vnni_bf16_weight_pack_v0` and `ikc:layout/q8_0-planar@1` pointer; matches `packed_bytes_v0_sha256.json` 26/26 hashes).
- `arcane/include/kernels/registry/oracles_v0.json`: expanded `13 → 26` oracles (`13`-type byte identity incl. `MXFP4`, `IQ4_XS` split from 8-type ref, `q4kraw_fp32_chain_m8_plus`, `qwen4_iq3_iq12_moe_dpas` downgraded to `experimental` / `declared_limit_unmeasured`, `3` `tier_b_v0.*`, and all `11` video oracles). Per-entry `status`, symbolic `type_key` (0 bare `ggml_id`), `reference_spec` separated from `reference_impl_bindings[]`, `EXACT` (`byte_bijection` vs `arithmetic` + `reference_arithmetic_bound`).
- `arcane/include/kernels/video/video_ops_v0_g0_manifest.json` + `{pilot1,pilot2,nemochonk_mxfp4}_g0_manifest.json`: single canonical `status: "experimental"` on video, `reference_arithmetic_bound: false`, top-level bound `0.005 → 0.01`, `16/32`-col BF16 geometry + `256`-GRF L0 immediate-list ordering + pinned PRNG specs + deferred real-weight parity; removed contradictory `reference_arithmetic_bound: true` from all three `byte_bijection` manifests; aligned `xe2_video_ops.hpp:2` comment to `@status: experimental`.
- `spec/ikc/header_triage_phase0a.{json,md}` (`SPDX-License-Identifier: MIT-0`): triaged all **`89/89`** tracked headers under `arcane/include/kernels/` (`27` graduate, `61` demote-to-model-src, `1` retire `dpas/xe_lpg_qwen4_q6_head.hpp`; env `24` clean / `22` direct `getenv` / `18` wrapper / `25` transitive-only = `65` allowlisted; `13` mutable-state sites in `7` headers).
  - **Exact Phase 1 chokepoint-freed header list (`9` headers, allowlist `65 → 56`):** `dpas/xe2_q4k_uniform.hpp`, `dpas/xe2_q8p_dpas_m8.hpp` (only freed header that also graduates), `dpas/xe2_q8p_qkv_grouped_m8.hpp`, `dpas/xe_lpg_muse_tiles.hpp`, `moe/xe2_shexp_dpas_m8.hpp`, `norm_hc/xe2_depth_mix.hpp`, `quant/xe2_nvfp4.hpp`, `quant/xe2_xebit4_dpas_m8.hpp`, `ssm/xe2_qwen35_gdn_fused.hpp`.

### Track 0a-2 — Failing-Before Negative Tests, `tools/ikc/` (`ikc.pyz`), Gate/Scanner Fixes & CI Lints (`Codex Astra 6.3 xhigh FAST`, Carbon Pro audit `0/3/4` → ALL 6 P1/P2 fixed + 29 tests)
- Captured **`84/84` genuine pre-fix failures** in `/tmp/ikc0a/negatives_before.log` (0 import/syntax/ERRORs) before editing gates.
- Scaffolded `tools/ikc/` (`SPDX-License-Identifier: Apache-2.0`, pure Python 3 stdlib, dynamic profile discovery via `importlib.resources`, `.ze_info` parser strictly under `tools/ikc/profiles/intel-xe/`, Core zero-vendor word-boundary & SPDX lints in `tools/ikc/lint_core.py`, zipapp builder `tools/ikc/build_pyz.py`).
- Converted `arcane/tests/arcane_kernel_gate.py` and `arcane/tests/arcane_zeinfo.py` into thin backward-compat shims (`build_parser`, `cmd_*`, public exports preserved; `--write-allowlist` removed).
- Added shrink-only `arcane/tests/kernel_gate_mutable_state_allowlist.json` (`13` verified declarations across `7` headers, incl. newly discovered `xe2_xebit4.hpp:170` and `xe2_iquant_gguf.hpp:1392`, excluding `static const` caches like `xe2_gemv.hpp:9745`).
- Scoped mutable-state enforcement strictly to `--root` (and out-of-repo temp fixtures) with opt-in `--check-mutable-all`, keeping all `8` existing LTX/H3 `env-check --no-allowlist` CI checks green without modifying `ltx25_loader.hpp:536`; updated `arcane/tests/test_minimax_h3_cli_http.py:789` to check H3 headers cleanly + verify only the single `::posix_spawnp(..., ::environ)` passthrough exists in `arcane_minimax_h3.cpp`.

### Track 0a-3 — Blueprint C++ Fixes, SPDX Headers & `tools/xe_calib/` (`Kimi K3.2 Flash`, Astra audit `1/3/9` → fixed → Astra delta re-audit `0/0/2` → both P2s fixed)
- `arcane/include/kernels/registry/xetile16_v0.hpp` (`SPDX-License-Identifier: MIT-0 OR Apache-2.0`): zero heap allocation on caller-scratch path (stack `std::array`), overflow/wrap/empty-safe `ranges_overlap_or_wrap()` rejecting before any write, `uint64_t` `data_bytes` computation.
- `arcane/include/kernels/tier_b/tier_b_v0_kernels.hpp` & `arcane/include/tier_b/arcane_tier_b_v0.h` (`SPDX-License-Identifier: MIT-0 OR Apache-2.0`): documented opaque `void* ze_context/ze_device` migration before leaving `experimental`.
- `arcane/src/tier_b/arcane_tier_b_v0.cpp`: extended ELF (`e_shnum == 0`, `e_shstrndx == 0xffff`, `e_shoff != 0`, `names > 0`, skip section `0`, duplicate `.ze_info` immediate reject), strict `access_type` / unknown `user_attributes` / `per_thread_payload_arguments` presence checks, prefix-extensible vtable (`struct_size >= sizeof(m.l0)`).
- `tools/xe_calib/{xe_calib.cpp,render_hardware_md.py,test_xe_calib_render.py,build_xe_calib.sh}`: fixed P0 >64-bit PCIe PRNG seeds, separated device-timestamp vs host-fallback samples, `>= 32 MiB` read-only cold-DRAM flush floor / `"unavailable"` + actual `flush_bytes` rendering, bounded finite FP32/BF16 activations (`[-1,1]`) and dual BF16/FP16 weights (`(-2,2)`), unconditional disjoint `16,384`-slot sinks, fill-provenance ceiling gates (`uniform_0x3c` rejected), strict `dropped_device_samples`, `driver_version` priority + `ikc.hw-profile.v1` `compiler_version`/`ocloc_version`, CRLF-safe strict `26.44` regex, early stale `.zeinfo.json` cleanup, and binary-first atomic publish.
- `arcane/tests/test_ikc_phase0a_cpp_negatives.cpp`: `noinline` replacement `operator delete`, `39` frozen FNV-1a-64 hashes, nonperiodic SplitMix64 inputs, max `K=1<<20`, empty/overlap/undersized/oversized scratch, extended ELF `sh_link=0`/`e_shstrndx=0`/duplicate `.ze_info`, and vtable prefix-extension tests.

## Verification Results (All Green, `set -euo pipefail`)

| Gate | Result |
| --- | --- |
| Pre-fix `test_ikc_phase0a_negatives.py` (`/tmp/ikc0a/negatives_before.log`) | **`84/84` genuine FAIL** (0 import/syntax ERRORs) |
| Post-fix `test_ikc_phase0a_negatives.py` | **`113/113` OK** (`0.227 s`) |
| `test_ikc_lints.py` (Core zero-vendor + SPDX) | **`12/12` OK** (`0.948 s`) |
| `test_arcane_kernel_gate.py` / `test_arcane_zeinfo_{g2,cpu}.py` / `test_check_tier_b_abi.py` | **`10/10`, `8/8`, `3/3`, `16/16` OK** |
| `test_minimax_h3_cli_http.py` / `test_ltx25_cli_http.py` | **`24/24`, `30/30` OK** |
| `g0-validate --all` (4 auto-discovered manifests) | **`4/4` PASS (`errors: []`)** |
| `env-check --strict-allowlist` (env + mutable allowlists) | **`89` scanned, `65` env, `13` mutable, `0` violations, `0` stale** |
| All 9 CI `env-check --no-allowlist` checks (LTX/H3/`xetile16`/`tier_b`/`lfm3`) | **ALL PASS** |
| Standalone `ikc.pyz check --demo` (from `/tmp`, `python3 -I -S`) | **PASS in `0.05 s`** (`27.8 KB` zipapp) |
| `icpx -fsycl -fsyntax-only` (`tools/xe_calib/xe_calib.cpp`, zero GPU) | **PASS (`ICPX_SYNTAX_OK`)** |
| `tools/xe_calib/test_xe_calib_render.py` & `bash -n build_xe_calib.sh` + `26.44` regex | **`22/22` OK**, syntax & regex **PASS** |
| `xetile16_v0_registry_cpu` / `pilot2_cpu` / `test_tier_b_facade_cpu` (ASan+UBSan) | **`655/0`, `774/0`, `36,384/0` PASS** |
| `test_ikc_phase0a_cpp_negatives` (nosan `-O2 -Werror` & ASan+UBSan+LSan `detect_leaks=1`) | **`4,019/0` & `4,019/0` PASS** |
| `gcc -std=c11 -fshort-enums` & `-std=c99` (`arcane_tier_b_v0.h`) | **PASS** |
| `.github/workflows/repository-hygiene.yml` YAML & `tools/check-doc-links.py` | **`YAML_OK`**, `482` docs / **`0` broken** |

Registered offline Phase 0a gates in `.github/workflows/repository-hygiene.yml`. Ready for **Phase 0b** (`xe2_gqa_splitk.hpp:362` global scratch pool removal across 13 direct acquisitions in 5 headers).
