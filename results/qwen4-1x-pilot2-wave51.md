# Wave-51 — Pilot #2: `xetile16_v0` Graduated to `@status: stable` (Qwen4 + Muse) & `AGENTS.md` Trimmed Below Codex 32 KiB Cap

- **Date (UTC):** 2026-12-28
- **Status:** `@status: stable` (2+ internal consumers: `muse_glimmer`, `qwen4`; shared transitively by `qwen35` and `deepseek41` via `xe2_iq{3,12}_moe_dpas_m8.hpp`)
- **Base commit:** `49f15f03df`
- models: opus=W51 kimi=W51 astra=W51 carbon=W51
- playbook: updated(playbook/PATTERNS.md)
- **Baseline binary (W50 `bmg_g31`):** `3fbd59187f246a793894eac73c21e484df58e2b476aa9f5beb854d7c3aa27801` (backup `/tmp/w50_b70_engine.bak`)
- **Candidate binary (W51 `bmg_g31`):** `2102c837863c6313097ebf7068508c5d4c9379a779c621fc96bcd1b25e2c59bb` (dual-installed at `arcane/build/b70_engine` + `~/.local/bin/b70_engine`)

## What Changed
- **Qwen4 tile descriptor adoption (Track A, Opus 5.6 `high`):**
  - `arcane/include/kernels/moe/xe2_iq3_moe_dpas_m8.hpp` and `xe2_iq12_moe_dpas_m8.hpp` now delegate `block_bytes(wtype)` and `tile_dw<WType>()` to `arcane/include/kernels/registry/xetile16_v0.hpp`, with `static_assert`s verifying all 7 GGML IDs, byte sizes, and tile dword counts.
  - Kept the original `raw_halfword_for_xmx<WType>` affine arithmetic rather than calling `xt16::raw_pos()` directly because `raw_pos()` partitions tiles into different segments and changed the ISA of all 14 `ConvertIq*BandKernel` kernels; added `consteval matches_xetile16_v0()` `static_assert` proofs across `nb=1..3` and `nb=9` (`K=256..2304`) so any drift fails to compile. Zero DPAS math kernels or kernel launch geometries touched.
- **Registry `@status: stable` graduation:**
  - Updated `arcane/include/kernels/registry/{xetile16_v0.hpp,layouts_v0.json,oracles_v0.json}` to `stable` (`consumers: ["muse_glimmer", "qwen4"]`, `shared_transitive_consumers: ["qwen35", "deepseek41"]`), declared exact SLM peak scratch (`14,080 B/WG` IQ3_S / `11,808 B/WG` IQ2_S; `0 B` extra global VRAM), 2-byte alignment, and marked `qwen4_iq3_iq12_moe_dpas` `0.001` `rel_l2` as `declared_limit_unmeasured` (`observed_max_rel_l2: null`; `observed_min_cosine: 0.99999993` for 6 types, `IQ1_S` unmeasured).
  - Added `arcane/include/kernels/registry/pilot2_g0_manifest.json` and `arcane/tests/test_xetile16_v0_pilot2_cpu.cpp`, and registered Wave-51 CPU/G0/env/gate checks in `.github/workflows/repository-hygiene.yml`.
- **`AGENTS.md` trim + Blueprint pointer (Track B, Kimi K3.2 Flash `high`):**
  - Trimmed `AGENTS.md` from `35,143` B to **`30,181` B** (safely under Codex's `32,768` B default instruction cap).
  - Moved 3 verbose historical blocks verbatim into `docs/AGENTS-historical-rules.md` (with active 15 GiB single-job, MiniMax-H3 watchdog, Docker overlay applicability, and raw pin-failure rules kept inline in `AGENTS.md` after dual audits).
  - Added the 3-bullet **Intel Xe Kernel Blueprint** section referencing `docs/intel-xe-kernel-blueprint.md`, `xetile16_v0.hpp`, and `arcane_kernel_gate.py`.

## Dual Independent Read-Only Audits
- **Carbon Pro (`1dd09e8f`):** `PASS_WITH_FIXES` (`0 P0`, `6 P1`, `6 P2`) — all folded & re-verified.
- **Codex Astra 6.3 `high`:** `PASS_WITH_FIXES` (`0 P0`, independently verified `61/61` legal type-width combinations / `177,984` halfwords and `14/14` SHA-256 goldens) — all folded & re-verified.

## G0–G3 Verification Summary
| Gate | Check | Result |
| --- | --- | --- |
| G0 | `arcane_kernel_gate.py g0-validate` (`pilot1` + `pilot2`) | **`ok=true, errors=[]`** |
| G1 | `env-check --strict-allowlist` | **`ok=true, scanned=81, total_env_headers=65, violations=[], stale_allowlist=[]`** |
| G1 | `env-check --no-allowlist xetile16_v0.hpp` | **`ok=true, total_env_headers=0`** |
| G1 | `test_xetile16_v0_registry_cpu` + `test_xetile16_v0_pilot2_cpu` (ASan/UBSan `-Werror`) | **`612/612` + `774/774` (`192,960` halfwords, `14/14` goldens)** |
| G1 | `test_arcane_kernel_gate.py` + `tools/check-doc-links.py` | **`10/10 OK`**, **`0` new broken links** |
| G2 | Decoupled standalone GPU `spill-check --require-zero-all` | **`ok=true` (`images=4, kernels=137, spills=0, private=0, tb=0, ocloc_spill_matches=[]`)** |
| G2 | Normalized `isa-diff` (all 14 `ConvertIq*BandKernel` vs pinned `49f15f03df`) | **`ok=true, identical=true, 3088/3088 lines, diff_lines=0, resources_match=true`** |
| G2 | Live Card-4 (`0000:a3:00.0`) round-trip + CPU parity (`K=512/2048/2304`) | **`19/19 PASS, 0 byte diffs, TOTAL_NEW_GPU_FAULTS=0`** |
| G2 | Unified `arcane_zeinfo.py --baseline /tmp/w50_g31_zeinfo.json` | **`images=65 (+1), kernels=6218 (+8), spills=6 (+0), private=19 (+0), tb=31 (+0), new_or_changed=[]`** |
| G2 | Fresh-process Qwen4 `GSQ-RCO-IQ3_S` ABBA (`--kv f16`, `old1→new1→new2→old2` + Lossless) | **`ok=true, balanced_all_exact=true, lossless_exact=true, TOTAL_NEW_GPU_FAULTS=0`** |

*(Note: the `+1` image / `+8` zero-spill kernels in unified `.ze_info` vs W50 are Wave-LFM2's `HD=64` global attention kernels merged when Wave-50 rebased onto `35b462928c`.)*

## Fresh-Process Qwen4 `GSQ-RCO-IQ3_S` E2E ABBA (`--card 0 --ctx 8192 --kv f16 --dflash Qwen4-35B-A3B-Dflash2 --spec 7 --temp 0`)
| Run | Mode | Binary | `code` P/D (tok/s) | `math` P/D (tok/s) | `prose` P/D (tok/s) | `P2048` P/D (tok/s) |
| --- | --- | --- | --- | --- | --- | --- |
| `old1` | Balanced | `3fbd5918` | `842.4 / 233.6` | `1026.5 / 269.5` | `1035.1 / 182.9` | `1204.5 / 592.0` |
| `new1` | Balanced | `2102c837` | `836.8 / 231.9` | `1000.5 / 264.5` | `1031.8 / 182.5` | `1201.7 / 591.0` |
| `new2` | Balanced | `2102c837` | `832.2 / 232.7` | `1018.4 / 267.4` | `1033.6 / 182.3` | `1200.0 / 576.0` |
| `old2` | Balanced | `3fbd5918` | `842.2 / 233.0` | `1022.2 / 268.4` | `1033.3 / 182.7` | `1202.8 / 592.0` |
| `lossless_old` | Lossless (`gen=32`) | `3fbd5918` | `583.9 / 142.2` | — | — | — |
| `lossless_new` | Lossless (`gen=32`) | `2102c837` | `563.1 / 145.2` | — | — | — |

- **Exact greedy SHAs across all 4 Balanced arms (`gen=128/128`, `eos=False`):** `code=7b8e29b767ae`, `math=610f52fd3830`, `prose=3c53aae635ca`, `P2048=fcbeade041a5`.
- **Exact greedy SHA across both Lossless arms (`gen=32/32`, `eos=False`):** `code=7fd2ca99bc92`.
- **Overall `native_time / candidate_time` ratios:** prefill `0.9931` (`0.9931` geomean), decode `0.9920` (`0.9920` geomean), `gross_regression_failures=[]`, `TOTAL_NEW_GPU_FAULTS=0`.

Machine-readable receipt: `results/qwen4-1x-pilot2-wave51.json`.
