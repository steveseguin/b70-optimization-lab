# Pilot #1 — `XeTile16 v0` Registry Dedup (`@status: experimental`, Muse Glimmer 1.5, 1× Arc Pro B70)

- **Status:** `@status: experimental` (1 internal consumer: `muse_glimmer`; promotes to `stable` only after a second distinct model family adopts it per `docs/intel-xe-kernel-blueprint.md` §7–§8)
- **models:** `opus=none(Wave-2AM) kimi=none(Wave-2AM/v2.7-prep) astra=gpt-6.3-astra(high-audit) carbon=pro(pilot1-scout,pilot1-audit)`
- **playbook:** `updated(playbook/PATTERNS.md)`
- **Baseline binary (`Wave-2AM`):** `b9a5844c8d19c60976439cfa19b1c2d0f00937ead6cc83b0ec2433d558d16529` (backup `/tmp/pilot1_b70_engine.bak`)
- **Candidate binary:** `8f6b473bc39cd7b01f8c03af2ebbbbf96e0975bc04aacc32606620f4eeae5798` (`arcane/build/b70_engine` + `~/.local/bin/b70_engine`)

## What Changed (Strictly Scoped, Zero Kernel Body Edits)
- Added pure-CPU STD-C++20 registry header `arcane/include/kernels/registry/xetile16_v0.hpp` (zero `gguf.hpp`/`platform.hpp`/`getenv()` reads, header-local `kGgml*` IDs, explicit `kInvalidField`/`kInvalidRawPos` sentinels, `required_scratch_hw()` + caller-workspace `convert_cpu()` overload, fail-closed-before-mutation contract, `static_assert(bijective(...))` for all 12 types).
- Added committed manifests & frozen golden hashes:
  - `arcane/include/kernels/registry/layouts_v0.json` (`arch=xe2_bmg_g31`, exact per-path `temp_scratch` bytes + `buffer_contract`)
  - `arcane/include/kernels/registry/oracles_v0.json` (independent numerics namespace with §4.2 fields, `IQ4_XS` prefill explicit vISA `mul` + accumulator FMA, `LOSSY` `error_bound=0.001` separated from measured `observed_max_rel_l2`)
  - `arcane/include/kernels/registry/pilot1_g0_manifest.json` (conversion-only `workload_buckets` + separate `downstream_compute_oracle_bindings`)
  - `arcane/include/kernels/registry/packed_bytes_v0_sha256.json` (24 frozen Wave-2AM SHA-256 vectors)
- Added pure-CPU standalone test `arcane/tests/test_xetile16_v0_registry_cpu.cpp` (compiled with ONLY `-Iarcane/include`, self-contained SHA-256 checker).
- Deduplicated `band_map`/tile-layout helpers in `arcane/src/models/muse_glimmer_{iquant_fast,k23_fast,q4k_raw_fast}.hpp` onto `xetile16_v0`, with caller `static_assert`s on `kGgml*` + `block_bytes_per_256` and `supported_type(t)` gating on all forwarding helpers (`raw_field`/`raw_pos`).

## Dual Read-Only Audits
- **Carbon Pro (`afe1bbe2`):** `PASS_WITH_FIXES` (`P0=0, P1=2, P2=5`) — all folded.
- **Codex Astra 6.3 `high`:** `PASS_WITH_FIXES` (`P0=0, P1=3, P2=4`) — zero UB/overflow/permutation regressions; all P1/P2 fixes folded and G2 evidence completed below.

## G0–G2 Verification Summary
| Gate | Check | Result |
|---|---|---|
| G0 | `arcane_kernel_gate.py g0-validate pilot1_g0_manifest.json` | **`ok=True, errors=[]`** |
| G1 | `env-check --strict-allowlist` | **`ok=True, scanned=81, total_env_headers=65, violations=[], stale_allowlist=[]`** |
| G1 | `env-check --no-allowlist xetile16_v0.hpp` | **`ok=True, scanned=1, total_env_headers=0`** |
| G1 | `test_arcane_kernel_gate.py` | **`10/10 OK`** |
| G1 | `test_xetile16_v0_registry_cpu` (normal + ASan/UBSan) | **`612/612` (`fails=0`), 24/24 golden SHA-256 vectors PASS** |
| G1 | Forwarding sentinel gate + wiring CPU suites | **`FWD_GATE ok=111111`**, `2ak=170/170`, `2al=681/681`, `2am=271/271` |
| G2 | Packed bytes vs frozen Wave-2AM baseline | **`24/24` exact match** |
| G2 | Standalone GPU AOT + `spill-check --require-zero-all` + `isa-diff` | **`iqfast`/`k23fast`/`q4kraw` ALL `spill_ok=True, isa_ok=True, identical=True, resources_match=True, diff_lines=0`** |
| G2 | Unified `arcane_zeinfo.py --baseline` | **`images=64 kernels=6162 spills=19 priv=17 tb=42 new_or_changed=[]`** |
| G2 | Fresh-process E2E ABBA (`GSQ-RCO-IQ3_XXS`, `--kv f16`, `old1→new1→new2→old2`) | **4/4 PASS, 5/5 golden SHAs, `df2_parity=True`, `vram=12.29 GiB`, `TOTAL_NEW_GPU_FAULTS=0`** |

## Fresh-Process E2E Sanity ABBA (`GSQ-RCO-IQ3_XXS`, `--kv f16`, `ctx=8192`)
| Run | Binary | Load (s) | Elapsed (s) | `code` P/D | `math` P/D | `prose` P/D | `P2048` P/D | `P4096` P/D |
|---|---|---:|---:|---|---|---|---|---|
| `old1` | `b9a5844c` | `5.810` | `56.80` | `226.17 / 34.48` | `235.71 / 34.62` | `229.65 / 34.50` | `236.77 / 41.80` | `234.94 / 30.59` |
| `new1` | `8f6b473b` | `5.792` | `57.12` | `224.51 / 34.00` | `232.59 / 34.36` | `229.02 / 34.27` | `235.54 / 41.73` | `234.13 / 30.50` |
| `new2` | `8f6b473b` | `5.688` | `57.08` | `224.55 / 33.98` | `232.88 / 34.27` | `228.01 / 34.30` | `235.11 / 41.61` | `233.78 / 30.43` |
| `old2` | `b9a5844c` | `5.863` | `57.28` | `224.53 / 33.95` | `233.00 / 34.28` | `227.92 / 34.24` | `234.95 / 41.61` | `233.63 / 30.28` |

Means: `elapsed old=57.040s vs new=57.100s (ratio=0.9989)`, `load old=5.837s vs new=5.740s (ratio=1.0168)`. All 4 runs matched exact golden SHAs (`a2e320edcb1c`, `81831be76784`, `c393a6c2e504`, `3ea5268c8b1f`, `e3e04cea2f5e`), `df2_parity=True`, `TOTAL_NEW_GPU_FAULTS=0`.

## Scratch, Rollback & Exception Policy
- Peak temporary scratch declared in `layouts_v0.json`: `fast_loader_cpu` `100,667,904 B` host (`0 B` dev), `convert_cpu_standalone` `9,441,792 B` host (`0 B` dev), `convert_gpu_iqfast` `67,113,216 B` dev / `4,352 B` host, `convert_gpu_k23fast` `33,557,952 B` dev / `3,520 B` host, `convert_gpu_q4kraw` `33,559,040 B` dev / `4,608 B` host.
- Precondition/allocation failure returns `false` without mutating data. Mid-loop device exception inside `convert_gpu` requires caller discard/reload (documented in header and `layouts_v0.json`).
- Pre-refactor rollback binary retained at `/tmp/pilot1_b70_engine.bak`.

JSON receipt: `results/muse-glimmer-1x-pilot1.json`.
