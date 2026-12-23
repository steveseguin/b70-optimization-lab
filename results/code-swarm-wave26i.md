# Wave-26I Report — Qwen4 Unified Prefill Fusion Bundle (**`XeBit4 P4096 9,122.8 tok/s [1.059×]`**, **`P8192 8,906.0 tok/s [1.051×]`**, **`UD-Q4_K_XL P4096 7,774.1 tok/s [1.057×]`**, **`6×1 8K shared Q4G 1,487.2 out / 70,845.6 PF [broke 70K!]`**, **`XeBit4 1,461.9 out / 67,615.6 PF`**), 4 Draft PRs Landed (`#555`/`#554`, `#550`, `#544`, `#537`), & Issue `#600` Qualified (`60/60 both_pass`, `0 new_only_fail`, `57/60 same_sha`)

- **Date:** 2026-12-22
- **Base Commit:** `2cf7579011` (Wave-26H)
- **Tracked Source, Test, Docs & Result Files (strict 1-TU `qwen4_tu.o` rebuild: `7/8` TUs reused!):**
  - Track A (`qwen4_tu.o`): `arcane/src/models/qwen4_prefill_fusion_fast.hpp` (new, 580 lines), `arcane/src/models/qwen4_graph.hpp` (+95/-2 across 4 call sites)
  - Track B (host/docs/CI only — 0 `arcane/` edits): PR `#555` (64 renamed `:` → `-` capture files + `experiments/qwen38-27b-b70/scripts/hang-capture.sh`), PR `#550` (`README.md`, `docs/README.md`, `downloads.html`, `index.html`, `docs/assets/arcane-six-b70-code-swarm-selected.svg`), PR `#544` (`cli/README.md`, `docs/release-notes/arcane-v2.4-universal.md`), PR `#537` (`experiments/muse-glimmer-30b-b70/scripts/{sample-b70-telemetry,validate-b70-energy,test_validate_b70_energy}.py`)
  - Reports: `results/code-swarm-wave26i.{md,json}`, `results/w26i-issue600-hc-prefill-qual.json`
- **Final Static Unified Binary (`arcane/build/b70_engine` & `/home/steve/.local/bin/b70_engine`, plus `arcane_tokenizer`):**
  - SHA-256: `b4e5624d4e9cdacc313f7fcc7587b06076d6046b0385cbc795d93fcdc1af5e13` (`215 MiB`, `W26I_BUILD_SEC=801`, **`7/8` TUs reused**)
  - `.ze_info` vs W26H (`6b5c552b...`): **`images=61 (+0) kernels=5103 (+18) spills=6 (+0, all pre-existing) private_kernels=21 (+0) thread_buffer_kernels=33 (+0) new_or_changed=[]`**
  - `CLEAN_LPG_SYNTAX_RC=0` (with pre-existing `-Wno-unused-command-line-argument -Wno-unused-parameter`).
- **Independent Read-Only Audits (Gemini 4 Carbon Pro):**
  - Track A (`2663ecc1`): **`GO`** (`0 P0 / 0 P1 / 0 P2`, 5 minor non-blocking `[P3]` notes).
  - Track B (`4077b299`): **`GO`** (`0 P0 / 0 P1 / 0 P2`, 5 minor non-blocking `[P3]` notes).
- **Host Hygiene & Safety:**
  - `test_validate_b70_energy`: **`13/13 OK`**; `tools.test_repository_hygiene`: **`16/16 OK`**; `build-family-pages.py --check`: **`0` drift**; `analyze_arcane_tu_coupling.py --check`: **`0` violations**; `check-doc-links.py`: **`0` new broken** (300 docs); `check-manifest-paths.py`: **`0` missing** (6,961 paths); `arcane/scripts/lint-do-not-repeat.py`: **`OK`**
  - **PR `#555` Windows filename audit:** `64/64` exact SHA-256 renames, **`0`** remaining `:` filenames across repo on disk or in `git ls-files` after staging.
  - **Kernel Fault Audit:** **`TOTAL_NEW_GPU_FAULTS=0`** since `2026-12-22 19:41:30` (across build, Part 4A, Part 4B `#600`, and all 4 Part 4C `6×1` live HTTP swarms).

---

## 1. Track A — Qwen4 Unified Prefill Fusion Bundle (`Claude Opus 5.6 high`, **20-for-20**, Card `4` `0000:a3:00.0`)

Four single-card non-Lossless flat-prefill optimizations (`B70_QWEN4_PREFILL_FUSE_FAST=1`, per-component overrides `B70_QWEN4_PF_{CONV1D,ROUTER,BA,SHEXP}`, excluded from Lossless/TP>1/wide/tree/verify/LPG):
1. **Tiled Multi-Row ESIMD `gdn_conv1d`** (`M >= 64, S == 128, !conv_ring`, separate race-free `ConvState` tail kernel) — Card-4 `1.49× cold / 1.41× warm`.
2. **Fused Single-Launch `moe_router` + Free `shexp_sig`** (`M >= 384`, BF16 hi/lo split → exact expert & order match vs FP64 on every row; `sig[0..M-1]` stored in `rk.d_router_logits`) — Card-4 `1.54–1.56× cold / 2.30–2.37× warm` (dropped `<8,4,64>` tile that had `1,088 B` spill).
3. **Fused `shexp_down` + Scaled-Add** (`Q8_0_P` & `XeBit4`, guarded by `router_emitted_shexp_sig`, reads `rk.d_router_logits[0..M-1]`) — Card-4 `2.29–2.35× cold / 3.13–3.14× warm`.
4. **Fused Single-Launch `gdn_beta_alpha`** (`M >= 64, Q8_0_P & BF16`, `+-Inf` clamped to `+-65504`, `NaN` preserved) — Card-4 `1.59–2.45× cold / 5.94–6.71× warm`.

All 18 new kernels: `GRF=128`, `0 B` spill/priv/scr/tb.

### 1.1 Live Card-0 Parity, Paired Quality, Coherence & `PROF=0` ABBA (`restored=0`, NEO 26.44)
- **`0-ULP` Lossless Parity (`3/3 EXACT=True` vs W26H):** `xeb_df2_ll` (`next=71093`), `xeb_p4096_ll` (`next=18034`), `q4g_p4096_ll` (`next=18034`).
- **Paired `4K`/`8K` Quality (`F0` vs `F1`, `B70_HOST_CACHE_MB=0`, `gen_n=80`, `ap.tokenize` chat template):** **`12/12 PASS`, `new_only_fail=0`, `11/12 same=True` (`1.045×–1.141×` faster!)**.
  *(Note: initial `task-103510` used raw `tok.encode(txt).ids` without a chat template and saw `5/12` `new_only_fail` from filler continuation; `bisect_qual.py` proved `6/6` chat-templated arms `ALL_0`/`ALL_1`/`CONV1D`/`ROUTER`/`BA`/`SHEXP` answered `'ALPHA-7492-KESTREL'` cleanly.)*
- **Coherence (`6/6 bad=False`):** `XeBit4` (`bal_q8 6/6 EOS`, `bal_f16 34/48`, `spd_q8 6/6 EOS`) + `UD-Q4_K_XL` (`bal_q8/bal_f16/spd_q8` all `40/48`).
- **Wide `s32` Decode Non-Regression:** `xeb_s32_bal_q8` (`EXACT_ROWS=True`, `26.47→26.50 ms`), `q4g_s32_bal_q8` (`EXACT_ROWS=True`, `29.13→29.10 ms`).

| Test (`--dflash DBlaze-FT --spec 7`) | W26H Base ms | W26I `F0` ms | **W26I `F1` ms (`tok/s`)** | Speedup vs `F0` / W26H |
|---|---:|---:|---:|---:|
| **`XeBit4 P4096 Bal q8_0`** | `478.2` | `478.4` | **`453.3` (`9,035.4`)** | **`1.055×` / `1.055×`** |
| **`XeBit4 P8192 Bal q8_0`** | `966.1` | `966.3` | **`919.8` (`8,906.0`)** | **`1.051×` / `1.050×`** |
| **`XeBit4 P4096 Spd q8_0`** | `475.3` | `473.1` | **`449.0` (`9,122.8`)** | **`1.054×` / `1.059×`** |
| **`XeBit4 P4096 Bal f16`** | `478.1` | `478.4` | **`451.8` (`9,065.2`)** | **`1.059×` / `1.058×`** |
| **`UD-Q4_K_XL P4096 Bal q8_0`** | `557.3` | `557.1` | **`528.5` (`7,749.7`)** | **`1.054×` / `1.054×`** |
| **`UD-Q4_K_XL P8192 Bal q8_0`** | `1,130.0` | `1,131.8` | **`1,075.3` (`7,618.4`)** | **`1.053×` / `1.051×`** |
| **`UD-Q4_K_XL P4096 Spd q8_0`** | `557.3` | `558.0` | **`528.8` (`7,746.5`)** | **`1.055×` / `1.054×`** |
| **`UD-Q4_K_XL P4096 Bal f16`** | `556.7` | `555.9` | **`526.9` (`7,774.1`)** | **`1.055×` / `1.057×`** |

### 1.2 Live `[B70_PROF:prefill]` (`P4096 Bal q8_0`, `2,048` tok/step, `F0 → F1`)
- **`XeBit4`:** `wall` **`227.714 → 213.975 ms/step` (`-13.74 ms`, `1.064×`)**, `launches` **`1,459.5 → 1,199.5` (`-260 lnch/step`)**
  - `gdn_conv1d`: `11.553 → 7.806 ms` (`1.480×`)
  - `moe_router`: `6.469 → 3.655 ms` (`1.770×`, `160 → 40` lnch)
  - `shexp_gate_add + shexp_down`: `5.505 + 1.866 = 7.371 → 3.172 ms` (`2.324×`, `160 → 80` lnch)
  - `gdn_beta_alpha`: `3.841 → 2.357 ms` (`1.630×`, `90 → 30` lnch) *(Wave-26J lead: why `XeBit4` is `2.357 ms` vs `Q4G` `0.578 ms`!)*
- **`UD-Q4_K_XL`:** `wall` **`266.714 → 253.871 ms/step` (`-12.84 ms`, `1.051×`)**, `launches` **`1,499.5 → 1,199.5` (`-300 lnch/step`)**
  - `gdn_conv1d`: `11.825 → 8.362 ms` (`1.414×`)
  - `moe_router`: `6.044 → 3.481 ms` (`1.736×`, `160 → 40` lnch)
  - `shexp_gate_add + shexp_down`: `5.193 + 2.549 = 7.742 → 3.253 ms` (`2.380×`, `200 → 80` lnch)
  - `gdn_beta_alpha`: **`3.171 → 0.578 ms` (`5.486×`, `90 → 30` lnch)**

---

## 2. Issue `#600` Native HC Prefill Qualification (`results/w26i-issue600-hc-prefill-qual.json`)

Same Wave-26I binary, `B70_QWEN4_HC_PREFILL_FAST=0` vs `1` (`--spec 0`, `temp=0`, fresh process per arm):
- **`LL_BOUNDARY_EXACT` (`192`/`256`):** **`4/4 PASS`**.
- **Row Boundaries (`191,192,193,255,256,257,511,512,513,1023,1024,1025`):** `XeBit4 bad_h1=0/12`, `UD-Q4_K_XL bad_h1=0/12`.
- **Cached-Prefix Transition (`1024` prefix → `+64` short FP32 suffix → `+384` long FP16 suffix vs cold):** `H1` `short_match_cold=True` and `long_match_cold=True` on both `XeBit4` (`restored=1024/1089`) and `UD-Q4_K_XL` (`restored=1024/1088`).
- **Scored `4K`/`8K` Tasks (`early`/`mid`/`late` needle, `tool_json` `gen_n=80`, executable Python `fib_n` × 6 configs):** **`60/60 both_pass`, `0 legacy_only_fail`, `0 new_only_fail`, `0 both_fail`, `57/60 same_sha` (`95.0%`)**.
- **Same-Build `H0→H1` `B70_PROF:prefill` Proof:** `XeBit4 wall 241.962 → 214.137 ms` (`hc_down_inject 24.12→10.59 ms`, `hc_up 18.52→13.33 ms`, `hc_combine 36.99→27.10 ms`); `UD-Q4_K_XL wall 293.686 → 265.185 ms` (`hc_down_inject 24.51→10.82 ms`, `hc_up 21.23→14.69 ms`, `hc_combine 36.50→26.66 ms`).

---

## 3. Live `8K` HTTP `6×1` Code-Swarm Showcase (`run_neo2644.sh`, `slots=32`, `bal`, `q8_0`, `B70_HOST_CACHE_MB=256`, **`err=0, faults=0`**)

| Model / Topo | Workload (`ctx`) | Prompt | C | N | Out tok/s | Steady tok/s | Prefill tok/s | Hit % | Completed req/min | TTFT p50/p95 ms | ITL p50/p95 ms | Peak VRAM/card |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`XeBit4 6×1`** | `shared_prefix` (`10240`) | `7301` | 96 | 96/96 | **`1,461.9`** | `1,791.0` | **`67,615.6`** | `71.8%` | **`342.6`** | **`5,573`** / `8,693` | `25.9 / 108.7` | `23.297 GiB` |
| **`XeBit4 6×1`** | `independent` (`12288`) | `7617` | 48 | 48/48 | **`685.2`** | `1,213.2` | **`29,900.8`** | `0.0%` | **`160.6`** | **`10,603`** / `11,567` | `22.3 / 25.7` | `22.356 GiB` |
| **`UD-Q4_K_XL 6×1`** | `shared_prefix` (`10240`) | `7301` | 96 | 96/96 | **`1,487.2`** (`+4.6%` vs W26H!) | **`1,853.6`** | **`70,845.6`** (`+6.3%` — **broke 70K!**) | `71.8%` | **`348.6`** | `6,262 / 8,316` | `27.1 / 115.4` | `27.045 GiB` |
| **`UD-Q4_K_XL 6×1`** | `independent` (`12288`) | `7617` | 48 | 48/48 | **`616.7`** (`+2.6%` vs W26H!) | `1,113.7` | **`25,890.6`** (`+3.8%`) | `0.0%` | **`144.5`** | `12,218 / 13,939` | `22.9 / 25.6` | `26.108 GiB` |

---

## 4. Track B — 4 Open Draft PRs Synthesized (`Kimi K3.2 Flash high`, `omp/19.8.10`, **`1m 12s`**, Host/Docs/CI ONLY)

- **`#555`** (fixes `#554`: renamed 64 Windows-invalid `:` PCI capture files to `-` byte-for-byte + `hang-capture.sh` `0755` `${bdf//:/-}`; `0` remaining `:` paths)
- **`#550`** (`README.md`, `docs/README.md`, `downloads.html`, `index.html`, `docs/assets/arcane-six-b70-code-swarm-selected.svg` — matched 6× B70 chart framing)
- **`#544`** (`cli/README.md`, `docs/release-notes/arcane-v2.4-universal.md` — `--engine-bin` and request JSON `reasoning_effort`)
- **`#537`** (`experiments/muse-glimmer-30b-b70/scripts/{sample-b70-telemetry,validate-b70-energy,test_validate_b70_energy}.py` — explicit `--bdf` energy sampler & fail-closed validator, `13/13 OK`)
