# Wave-73D1 — IKC Phase 2D Part 1 Receipt

**Date (UTC):** 2026-12-29 · **Host:** `steve-TURIND8-2L2T` (6× Arc Pro B70, zero GPU / zero binary rebuild wave)  
**Base Commit:** `60405860778f3fc792b9e03f4c4460af03a1092f`  
**models:** `opus=W73D1 kimi=W73D1 astra=W73D1 carbon=W73D1`  
**playbook:** `no-change(zero GPU/kernel tuning; static IKC Phase 2D Part 1 contracts, host q8_0_planar bijection, and Phase 2 ledger/consumer tooling)`

## Summary

Wave-73D1 completed **IKC Phase 2D Part 1** (strictly zero-GPU, zero binary rebuild): registered `ikc:layout/q8_0-planar@1` (`q8_0_planar_v0.hpp` host pack/unpack bijection, 6 golden SHA-256 vectors, `docs/ikc-phase3-tierb-q8p-spec.md`), authored experimental G0 manifests and 16 registered oracles (`q8_0_planar_g0_manifest.json`, `shared_dpas_moe_g0_manifest.json`, `shared_attn_ssm_g0_manifest.json`), built drift-proof direct-consumer and Phase 2 ledger v1 tooling under `tools/ikc/bindings/`, and drove **Codex Astra 6.3 `xhigh` (`-s read-only`)** audits from **`BLOCK 0/11/7` (R1) → `0/8/6` (R2) → `0/5/5` (R3) → `0/2/1` (R4) → `0/2/0` (R5) → `0/1/0` (R6) → `VERDICT: PASS 0/0/0` (R7)**.

- **Stage 3A hold preserved:** `0/21` `xe2_dsv41_*` headers demoted (`21` on disk).
- **Video isolation preserved:** `0` edits under `arcane/include/kernels/video/`.
- **Core IKC isolation preserved:** `0` edits to `tools/ikc/*.py` outside `tools/ikc/bindings/`.
- **Publication & claim boundaries preserved:** Zero external IKC publication; zero unmeasured `stable` claims (`1/7` manifests `stable` = existing Pilot 2; both shared manifests fail closed under `check --static`).
- **Legacy paths removed:** `spec/ikc/direct_consumers_phase2_v0.json` and `spec/ikc/ledgers_phase2_v1.json` remain absent; generated inventories live as plain UTF-8 under `results/`.

## 1. Deliverables by Track

- **Track 73D1-A (Claude Opus 5.6 + Neon R3 fixes):**
  - `arcane/include/kernels/registry/q8_0_planar_v0.hpp` — env-free, mutable-free host-only pack/unpack bijection (`1/17` scale-plane in-place scratch, empty-range guard in `overlap_or_wrap`).
  - `arcane/include/kernels/registry/q8_0_planar_v0_sha256.json` — 3 shapes (`16x64`, `32x128`, `64x256`) raw + planar SHA-256 vectors (`6/6` independently reproduced).
  - `arcane/tests/test_q8_0_planar_v0_cpu.cpp` — runtime JSON loader, per-refusal arena mutation checks, and fixed `FlatJson` (`#include <set>`, per-object duplicate key tracking, root prefix alignment, 3 duplicate-key negative checks).
  - `docs/ikc-phase3-tierb-q8p-spec.md` — aligned `q8_planar_gemm_fp16_dpas_v0` spec (`N<=2^24, K<=2^22`, Qwen4 `M=5..8` vs `1..4` fallback wording, §4.3 wrong-op/validation precedence over poisoned-plan `ERR_L0_RUNTIME`).
- **Track 73D1-B (Kimi K3.2 Flash + Neon R4–R7 fixes):**
  - `arcane/include/kernels/registry/{layouts_v0,oracles_v0,q8_0_planar_g0_manifest,shared_dpas_moe_g0_manifest,shared_attn_ssm_g0_manifest}.json` — host-only caller scratch contract, `declared_limit_unmeasured` on 15/15 new arithmetic oracles, valid `fma_policy` enums across 42/42 oracles, portable `reference_spec` strings, exact domain/scratch formulas (`629,252 / 629,264 B` MoE scratch, `98,304 B` pooled QKV example, `25,984 B` / `41,792 B` GQA XMX SLM examples, `K<=2304` IQ12 repack, QSA `[0, nv)` write range, `N<=2^24, K<=2^22` Q8 ceilings).
  - `tools/ikc/bindings/scan_direct_consumers.py` — `SPDX-License-Identifier: Apache-2.0`, include reachability gate, namespace-scope-only header extraction, C++17 forward `_NUM_LITERAL_RE` digit-separator lexer, equal-length `_blank_member_select` preserving 1:1 byte offsets, alias-resolved brace-block-scoped `using namespace` / `using Q::sym`, intermediate qualified chain matching (`QTileArm`).
  - `tools/ikc/bindings/build_phase2_ledgers.py` — `SPDX-License-Identifier: Apache-2.0`, strict `S_contracted = T_G1 / T_total_dev` and `S_g2_passed = T_G2_nonfallback / T_G1` (`null` without verified G2 evidence), unmeasured oracle rejection, per-key boundary-delimited flag parser, duplicate/untagged baseline row rejection, strict `_PASS_STATUS_RE` allowlist + recursive `_value_has_failure` receipt validation.
  - `arcane/tests/test_ikc_phase2d_tooling.py` & `.github/workflows/repository-hygiene.yml` — CI-registered suite (`47/47` PASS).
- **Wave-73D2 Scout (Gemini 4 Carbon Pro, `4e5c1862`):** Read-only instrumentation blueprint ready for Wave-73D2 (`inkling2`, `deepseek41`, `ltx25`, `minimax_h3`, `mla_moe`, `dense` capture-only, `nemochonk` waiver).

## 2. Generated Inventories

- **[`results/ikc-direct-consumers-phase2-v0.json`](ikc-direct-consumers-phase2-v0.json)** (`56,589 B`, SHA-256 `c3ec3b8c60486b8e40685541e224fdb73ce89e1bfb528bdf78d513efd7e3b6f1`):
  - `total_headers=66`, `non_registry_headers=64`, `g3_eligible_headers=19`, `non_registry_g3_eligible_headers=18`, `headers_with_g0_manifest=17`, `non_registry_headers_with_g0_manifest=15`, `g3_eligible_and_g0_headers=11`, `g3_eligible_without_g0_headers=8`.
  - All 6 R3 false positives removed; `xe2_dsv41_mla_qtile.hpp` (`deepseek41=4`), `xe2_df2_attn.hpp` (`qwen4=5`, `inkling2=4`, `muse_glimmer=3`), and `xe2_xebit4.hpp` (`["qwen4"]`) verified exact.
- **[`results/ikc-ledgers-phase2-v1.json`](ikc-ledgers-phase2-v1.json)** (`40,765 B`, SHA-256 `432a9667ba31ec204e2c3581ab7d0bfff1ca7ee0665ae9a0e0835def0b5f3d9a`):
  - `total_rows=24` (`lossless_rows=12`, `optin_rows=12`), `lossless_measured_t_total=7`, `optin_measured_t_total=5`, `s_contracted_non_null_rows=12`, `s_g2_passed_non_null_rows=0`, `g0_manifests_discovered=7` (`1` stable, `6` non-stable).
  - Explicit Wave-73D2 gaps: `inkling2_split_decode_prefill_draft`, `deepseek41_ram_safe_device_span_and_optin`, `ltx25_minimax_h3_dit_vae_spans`, `dense_mla_moe_optin_and_op_level_buckets`, `nemochonk_host_ram_waiver`.

## 3. Verification Gates

| Gate | Result |
|---|---|
| `env-check --strict-allowlist` & `--no-allowlist` | `ok: true`, **`66/0/0/0/0`**, both allowlists `[]`/`[]` |
| `g0-validate --all` | `ok: true`, **`7/7`** manifests |
| `check --static` (shared manifests) | Fails closed (`rc=1`, `"unmeasured registered oracle"`) on both `shared_attn_ssm` and `shared_dpas_moe` |
| `test_q8_0_planar_v0_cpu` (ASan+UBSan+LSan) | **`checks=402 fails=0`** (`6/6` golden SHA-256s) |
| `test_ikc_phase2d_tooling.py` | **`47/47 OK`** (in-memory regen byte-identical) |
| `tools/ikc/lint_core.py` | **`0 errors`** |
| `test_ikc_lints.py` | **`12/12 OK`** |
| `test_ikc_phase0a_negatives.py` | **`120/120 OK`** |
| `test_arcane_kernel_gate.py` | **`10/10 OK`** |
| `ikc.pyz` build + `check --demo` | **`pass`** |
| `tools/check-doc-links.py` | **`504` docs, `0` new broken** |
| Codex Astra 6.3 `xhigh -s read-only` (R1→R7) | `0/11/7` → `0/8/6` → `0/5/5` → `0/2/1` → `0/2/0` → `0/1/0` → **`PASS 0/0/0`** |
