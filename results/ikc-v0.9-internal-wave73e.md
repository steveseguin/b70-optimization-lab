# Wave-73E — `ikc-v0.9-internal` Internal Freeze Receipt

- **Date (UTC):** 2026-12-29
- **Tag:** `ikc-v0.9-internal` (**internal repo tag only — zero GitHub Release, zero `neural.download/ikc`, zero external publication**)
- **Base commit:** `6f505a6a54` (Wave-73D2)
- **models:** `opus=W73D2 kimi=W73E astra=W73E carbon=W73D2`
- **playbook:** `no-change(IKC v0.9 internal freeze, SPDX alignment, direct-consumer inventory refresh, and Phase 3/4 handoff docs; zero GPU runs or kernel edits)`

## Purpose

Freezes the verified Phase 0a–2D2 IKC baseline inside `b70-optimization-lab` as `ikc-v0.9-internal` to unlock **`steve-b70s` Track 2** under the 2026-12-29 3-machine fleet split. **No external publication, public `ikc.pyz`, or upstream PRs** are authorized by this tag (`AGENTS.md` Authorization Boundary #4).

## Fleet Handoff Table (Handed Off, Not Abandoned)

| Track | Owner | Scope |
| --- | --- | --- |
| **Phase 0a–2D2 (`ikc-v0.9-internal`)** | `steve-TURIND8-2L2T` (`6× B70`) | Frozen here (`0/0` env/mutable allowlists, `7/7` G0 manifests, `11/12` + `11/12` `T_total_dev`, `22/24` `S_contracted`, `0/24` `S_g2_passed`, `nemochonk` waived on 6-card lab and qualified on `steve-b70s` in Wave-IKC1B) |
| **Phase 3 (Tier B + 2nd Backend + Offline Scanners)** | `steve-b70s` (`1× B70 / 117.65 GiB RAM`) | Tier B `q8_planar_gemm` + `rms_norm_q8_planar_qkv`, `profiles/vulkan/` on B70, offline `amd-rocm`/`nvidia-cuda` scanners (Wave-IKC1B already landed typed L0 handles + offline ROCm/CUDA parsers) |
| **Phase 4 (`llama.cpp` SYCL → `IKC v1.0`)** | `steve-b70s` (`1× B70 / 117.65 GiB RAM`) | Local pinned `llama.cpp` SYCL Tier A adapter + `IKC v1.0` freeze |
| **Next on 6-Card Lab** | `steve-TURIND8-2L2T` (`6× B70`) | `arcane-v2.9-universal` → `Hy4.1-flash` (`#649`) → `6×` DeepSeek-V4.1-Flash |

## Changes in Wave-73E (Zero GPU Runs, Zero Engine Rebuilds, Zero Off-Limits Paths)

1. **SPDX Alignment:** Updated `arcane/include/kernels/registry/q8_0_planar_v0.hpp:1` to `MIT-0 OR Apache-2.0` (matching §5.4 and peer reference headers) and registered it in `tools/ikc/bindings/lint_policy.json`. Verified `q8_0_planar_v0_cpu: checks=402 fails=0` (ASan+UBSan+LSan).
2. **Direct-Consumer Inventory Refresh:** Re-ran `scan_direct_consumers.py` → `results/ikc-direct-consumers-phase2-v0.json` (`56,589 B`, SHA-256 `d6ddafe0…`), capturing solely the upstream Wave-H1B `dense: 1 → 2` delta (`dense_graph.hpp` `release_kernel_scratch()`) and restoring `test_ikc_phase2d_tooling.py` to `59/59 OK`.
3. **Ephemeral `ikc.pyz` Smoke:** Built `/tmp/ikc.pyz` (`36,184 B`, SHA-256 `abb175f694a353dca128213e9513fc67fea11f49dca3214d596ed1f7849baac5`), verified `python3 -I -S /tmp/ikc.pyz check --demo` → `pass` (all 4 seeded faults caught), then deleted `/tmp/ikc.pyz` (not committed).
4. **Docs Updated:** `docs/ikc-consensus-plan.md`, `docs/ikc-phase3-tierb-q8p-spec.md`, `docs/README.md`, and `CURRENT.md`. Zero edits to `tools/ikc/cli.py`, Core `tools/ikc/*.py`, or any `steve-b70s` / Windows off-limits path.

## Pinned Artifact SHA-256s

| Artifact | SHA-256 |
| --- | --- |
| `results/ikc-ledgers-phase2-v1.json` (`40,765 B`, frozen) | `432a9667ba31ec204e2c3581ab7d0bfff1ca7ee0665ae9a0e0835def0b5f3d9a` |
| `results/ikc-ledgers-phase2-v2.json` (`62,191 B`) | `3a21306788d566b7621114e12e9cdb5e4d1e5ee390586e977032c4cc64b89034` |
| `results/ikc-phase2d2-wave73d2-live.json` (`319,984 B`) | `dee376f849da93c81baf0bff424e28230c3e18e72cf36aca2d665a183d1df473` |
| `results/ikc-direct-consumers-phase2-v0.json` (`56,589 B`) | `d6ddafe0bc1ed5712f60e1c0f7d2334632d9af86309f4105e5faaee20dfacb52` |
| `spec/ikc/baselines_phase0c_v0.json` | `326c325fac0bce446af69a71934ca5a0d22ff07ca186fd45a20121e86f865218` |
| `spec/ikc/roster_12_families_v0.json` | `fc7d1f375bd0c0aabcd859f85706fc17ae98de526a9d3c6c153bca88420020a0` |
| `spec/ikc/roster_12_families_v0.md` | `c6f4a514727773a47915004542bba32f74cb4b0696e247c870617cba77356625` |
| `spec/ikc/header_triage_phase0a.json` | `7c38e7ad5a0c9524d2ba872309f76da7f00e7c0c914c5930ad8823e3250543d0` |
| `spec/ikc/header_triage_phase0a.md` | `1b96d791674065a48b0ba7a80739d642f542e5e5d53c0b8c65463b0b2902a606` |
| `arcane/include/kernels/registry/pilot1_g0_manifest.json` | `d89feaa9f2e82ad6066eb2b90844cb37f03413118c17e86285019c888464e8aa` |
| `arcane/include/kernels/registry/pilot2_g0_manifest.json` | `d37f7ed1049af10aa83ce53951b4836a46df683cc6048c2677f782c26757f2aa` |
| `arcane/include/kernels/registry/nemochonk_mxfp4_g0_manifest.json` | `bd9a3e8946ae7c4eb0078486e605cfb7adb67e5bd9949b776396d6c778004e63` |
| `arcane/include/kernels/registry/q8_0_planar_g0_manifest.json` | `dc1f98219302b1a1124c98d1e6b946530d96307937dcb235186c4e9e9012923b` |
| `arcane/include/kernels/registry/shared_attn_ssm_g0_manifest.json` | `f56ec46eb6f7faa153e9ce56af127dc713f185ae727769df9f2f706e5b3e5f12` |
| `arcane/include/kernels/registry/shared_dpas_moe_g0_manifest.json` | `d44376dffbde7aed3ab81b7a86916944b4d534de2227a111e891dece725ae073` |
| `arcane/include/kernels/video/video_ops_v0_g0_manifest.json` | `0707e178a90f821806eee796a26c9bb09e82d4883ba8ae7d14190a76a9240872` |
