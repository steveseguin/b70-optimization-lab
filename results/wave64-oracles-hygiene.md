# Wave-64 — Video GPU Oracles (`#725`/`#729`), Planner VRAM Caps (`#719`), `xe-calib` Provenance (`#721`) & Efficiency Audit Discovery (`#722`)

- Date: 2026-12-29 (UTC)
- Host: `steve-TURIND8-2L2T` (`6× Intel Arc Pro B70`, spare Card 4 `0000:a3:00.0`, `15 GiB` host RAM)
- Toolchain: staged NEO `26.44`, canonical IEEE-754 flags (`-fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Wno-overriding-option -Wall -Wextra -Werror`)
- models: opus=W64 kimi=W64 astra=W64 carbon=W64
- playbook: no-change(test-only video GPU oracles preserving .src_sha256, native VRAM cap parity, profiling_source provenance, canonical results/ audit discovery)

## Summary

Wave-64 resolves **5 open verification/tooling issues (`#725`, `#729`, `#719`, `#721`, `#722`)** and closes **4 already-landed draft PRs (`#633`, `#629`, `#621`, `#617`)** with **`TOTAL_NEW_GPU_FAULTS=0`** (`dmesg 190 → 190`), **`0/0/0` spills** across both standalone GPU oracle binaries, **zero edits to production video headers/sources** (`.src_sha256` stamps preserved), and zero overlap with `steve-b70s`'s `muse_tu.o` / `nemochonk_tu.o` / `data/ideal-profiles/`.

## Track A — Video GPU Oracles (`Claude Opus 5.6`, audited by `Codex Astra 6.3`)

- **Audit (`Codex Astra 6.3 -s read-only`):** `0 P0 / 4 P1 / 5 P2` (`BLOCK` pending fixes). All 4 P1s and 5 P2s resolved before compiling (teardown latch moved outside queue/context/`PostFreeDrain` scope, strict `0.01/0.05` on direct kernel cases + explicit `admission_inferred` & `0.05/0.25` note on compact 24-block BF16 decoder, per-slice re-poisoning, DMA buffer leak/quarantine on throwing wait in H3 harness, zero-ref checks, NaN/Inf dedup, RAII temp files, strict PCI BDF range checks + second-query equality).
- **Zero-spill builds (`-Wall -Wextra -Werror` on test files):**
  - `/mnt/fast-ai/tmp/w64a/test_ltx25_video_vae_gpu` (`0185fb69…c253`): **`22/22` images/kernels, `0/0/0` spills/priv/tb**.
  - `/mnt/fast-ai/tmp/w64a/test_minimax_h3_dit_m1_gpu` (`ef06d187…d897f`): **`22/22` images/kernels, `0/0/0` spills/priv/tb**.

### `#725` — LTX 2.5 HD64 XMX Neighborhood Attention Oracle (`0000:a3:00.0`, `9/9` PASS)

| Case | `xmx_vs_cpu` (`rel_l2` / `max_abs`) | `spmd_vs_cpu` (`rel_l2` / `max_abs`) | `xmx_vs_spmd` (`rel_l2` / `diff`) | NaN/Inf |
|---|---|---|---:|---:|
| `t3_h5_w7_k3x5x5` | `0.001636` / `0.001952` | `0.001636` / `0.001952` | `5.31e-5` (`16/13,440`) | `0/0` |
| `t4_h9_w11_k3x5x5` | `0.001660` / `0.001953` | `0.001660` / `0.001953` | `2.75e-5` (`39/50,688`) | `0/0` |
| `t3_h7_w9_k5x5x5` | `0.001670` / `0.001950` | `0.001670` / `0.001950` | `6.66e-5` (`27/24,192`) | `0/0` |
| Compact 24-block `hd=64` decoder (`aligned=1, repeat=1`) | `0.018774` / `0.115234` | — | — | `0/0` |

*(Direct `Na3dXmx64Kernel` cases enforce strict `rel_l2 <= 0.01 && max_abs <= 0.05` with explicit `ltx25_na3d_use_xmx == true` before every dispatch; full 24-block BF16 decoder uses Mode-1 `0.05/0.25`, with `passes_strict_001_005=0` and `decoder_xmx_dispatch_proof="admission_inferred"` recorded explicitly.)*

### `#729` — MiniMax-H3 Block-0 A/B GPU Harness (`0000:a3:00.0`, `NEW_FAULTS=0`)

- **Synthetic (`--mode synthetic`):** vs manifest oracle **`rel_l2=0.0005381, max_abs=0.0078125`** (`0/0` NaN/Inf); vs independent FP32 **`rel_l2=0.0027429, max_abs=0.0109789`** (`0/0` NaN/Inf).
- **Live Block-0 (`--mode live-block0 --model /mnt/fast-ai/llm-models/minimax-h3-comfy --warmups 2 --reps 10`, `104,014,848` output elements, `PASS weight_file_matches_published_sha256`):**
  - ESIMD (128 GRF, `l0_launches_per_run=0`): **`median=560.45 ms`** (`mean=560.05`, `sha256=a82b7b2a…39bb`).
  - L0 256-GRF (`l0_launches_per_run=4`): **`median=498.52 ms`** (`mean=498.06`, `sha256=a82b7b2a…39bb`, **`1.124×` faster**, **`-11.05%` latency**).
  - **A/B diff (`104,014,848` elems):** **`rel_l2=0`, `max_abs=0`, `differing_elements=0`, `0/0` NaN/Inf**. *(Receipt notes A/B equality does not imply full PyTorch parity.)*

## Track B — Planner & Tooling Hygiene (`Kimi K3.2 Flash`, audited by `Carbon Pro`)

- **Audit (`Carbon Pro`):** `PASS_WITH_FIXES` (`0 P0 / 3 P1 in #722 / P2s` + spotted 6 missing geometry fields in Wave-63 `test_dblaze_v4_optin_does_not_steal_default`). All findings resolved and re-verified with `set -o pipefail`:
  - **`#719` (`cli/b70_cli/planner.py`, `cli/test_b70.py`):** strict native-semantics `_parse_vram_cap_mib` + `_resolve_vram_caps_mib` matching `device.hpp` / `dsv41_ep.hpp`, wired into both `estimate_model_info()` and `_dsv41_may_stream_1214()`. `cli.test_b70`: **`155/155 OK`** (`skipped=10`).
  - **`#721` (`tools/xe_calib/render_hardware_md.py`, `tools/xe_calib/test_xe_calib_render.py`):** `profiling_source` column across all tables (incl. `launch_sync.bursts`), no fake physical GDDR ceiling or `0.0` GB/s on `host_fallback`/`unavailable`/`unknown`/`n<=0`/`median<=0`. **`13/13 OK`**.
  - **`#722` (`scripts/efficiency-audit-metrics.py`, `tools/tests/test_efficiency_auditors.py`):** canonical tracked `results/` wave discovery, alias normalization (`W49` == `Wave-49`), strict explicit campaign-level outcome combination, separated prose infra mentions vs structured fault counts + journal delta merge. **`19/19 OK`**.
- **Static gates:** `arcane_kernel_gate.py env-check --strict-allowlist` **`ok: true` (`88/0/0`)**, `tools/check-doc-links.py` **`474` docs, `0` broken**.

## Track C — PR Triage & Wave-65 Scout (`Gemini 4 Carbon Pro`)

- **Closed 4 already-landed draft PRs:** `#633` (`23c080ebee`), `#629` (`8951478ae1`), `#621` (`31d7435b8e`), `#617` (`8951478ae1`).
- **Remaining 3 open PRs:** `#581` (`rebase-and-merge`, link-only `sources.md`), `#475` (`rebase-and-merge`, Dependabot npm bump), `#539` (`keep-draft`, needs rebase + `WR` snapshot test).
- **Top-3 Wave-65 candidates (disjoint from `steve-b70s`):** (1) **`#716`** LiquidAI `328M` DSpark on `LFM2.5-24B-A2B Q8_0` (`lfm3_tu.o`, `~1.3×–2.0×` c1), (2) **Blueprint G4** Tier B L0/AOT `plan()`/`append()` facade (`0 B` download), (3) **Blueprint External Adapter #1** (`llama.cpp` SYCL local patch consuming `xetile16_v0.hpp`). *(Deprioritized: Qwen4 HC fusion — already fused `<1.8%` left; `MiniMax-H3-Image` — US/EU/UK/ROK license exclusion; `#693` — `xe2_iquant_gguf.hpp` overlaps `muse_tu.o`.)*
