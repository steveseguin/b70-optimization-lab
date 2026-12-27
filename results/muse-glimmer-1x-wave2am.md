# Muse Glimmer 1.5 (1× Arc Pro B70) — Wave-2AM Receipt

- **Date (UTC):** 2026-12-27
- **Host / Device:** `steve-b70s` — `1× Intel Arc Pro B70` (BMG-G31, `0000:43:00.0`, 32 GiB GDDR6)
- **Scope:** Strictly `muse_tu.o` (`8` modified + `3` new code/test files + `5` doc files; zero edits to `deepseek41_*.hpp`, `mla_moe_tu.o`, `arcane/include/**`)
- **Stamps:**
  - `models: opus=claude-opus-5-6(track-a-iqfast-k23-q4kraw) kimi=k3.2-flash(track-b-wiring,gqa16-k2-ablation) astra=gpt-6.3-astra(high-audit,re-audit) carbon=pro(scout,audit)`
  - `playbook: updated(playbook/PATTERNS.md,playbook/ANTI-PATTERNS.md)`

## Headline Results
1. **Grid-SLM Aliasing (`share_slm`)** in `muse_glimmer_iquant_fast.hpp` boosts **`M=16` DPAS by `1.27×–1.54×`** across all 8 LUT-bearing I-quants with `0` extra kernels (`Q2_0` flat `1.00×`, skips post-K-loop barrier since `grid == 0`).
2. **L1-X Sharing Multi-Team Prefill (`TEAMS=2`)** in `iqfast` + `k23fast` delivers **`1.15×–1.25×` standalone at `M=188/512`** across all 9 I-quant/`Q2_0` types (incl. `Q2_0 1.22×`), and **`+12.97%` live `GSQ-RCO-IQ3_XXS` Balanced `P2048`** (`593.8 → 670.8 tok/s`, `-386.3 ms`). `wide_rows(t)=32` only helps `IQ4_XS` / `Q3_K` (`Q3_K 19968×6656 M=188` `47.2 GB/s`, `24.4×`).
3. **Permuted Non-Uniform `Q4_K` Raw Fast Path (`muse_glimmer_q4k_raw_fast.hpp`, default `false`):** Bijective `16×256` tile (`block_hw=72, tile_dw=576`, `0 B` LUT, `0 B` extra weight VRAM). Standalone `4096×6656 M=16`: `105.57 → 449.6 GB/s` (**`4.26×`** vs `GemvMRKernel`, **`6.10×`** vs `launch_gemm 75.30 GB/s`); `M=188 8.97×`, `M=512 10.47×`. Live `GSQ` ABBA (`off→on→on→off`): **`DF2 LL 121.116 → 132.839 tok/s (+9.68%)`**, `DF2 Bal 139.404 → 140.851 (+1.04%)`, `DF2 Spd 140.079 → 140.801 (+0.52%)`, `Plain LL 30.259 → 30.441 (+0.60%)` (`q4k_raw_permuted=4`, `shas_ok=True`, `df2_par=True`). Kept default `false` per Astra P1-1.
4. **Cold-JIT Root Cause Confirmed:** Steady `GSQ` Balanced `B70_PROF` hit **`99.8%` prefill `gpu_busy` (`0.432 ms` idle gaps)** and **`98.2%` decode `gpu_busy` (`0.681 ms` idle gaps)** — proving Wave-2AL's `15.58 ms` `qkv_gate→qkv_gate` gap was cold first-step JIT, not a steady-state host bottleneck.
5. **Killed Ablation:** `EsimdGqa16SplitKQ8RolesK2` (`H_WG: 16→8` to split K-threads) **regressed `0.63×–0.72×` cold-DRAM** across `M=8,16,32`, `pos=65K/131K/262K` (`Roles 309.79/616.47/1255.64 us` vs `K2 428.66/865.64/1777.57 us` at `M=16`). Dead `459` lines + `test_muse_2am_gqa16_k2_gpu.cpp` deleted. `EsimdGqa16SplitKQ8Roles` received `if (upper)` guards + deduplicated `b[j]` SLM load loop, verified live on `UD-Q4_K_XL` `32K q8_0` (`P=1597.456`, `D=121.789 tok/s`, `niah=True`).

## Binary & `.ze_info`
- **Build 1 SHA-256:** `b9a5844c8d19c60976439cfa19b1c2d0f00937ead6cc83b0ec2433d558d16529` (dual-installed `arcane/build/b70_engine` + `~/.local/bin/b70_engine`, backup `/tmp/w2am_b70_engine.bak`). `6/8` TUs reused (`muse_tu.o` + `mla_moe_tu.o` from Wave-46 rebase mtime).
- **`.ze_info --baseline` (vs Wave-2AL `b40c7362...`):** `images=64`, **`kernels=6151 (+36)`**, **`spills=19 (+0)`**, **`private_kernels=17 (+0)`**, **`thread_buffer_kernels=42 (+0)`**, **`new_or_changed=[]`**.

## Standalone & Audit Verification
- **CPU (`-O2 -Werror`):** `test_muse_2am_wiring_cpu 271/271` (normal + ASan/UBSan), `test_muse_2al_k23_wiring_cpu 681/681`, `test_muse_2ak_iq_wiring_cpu 170/170`, `test_muse_2r_loader_cpu 377/377`.
- **GPU & ELF (`-fp-model=precise -ffp-contract=off`):**
  - `t2am_f2`: `kernels=19 bad=0`, `perm 33/33`, `exact 2032/2032` (`10,958,592 diffs=0`, `scalar_model 28,896 diffs=0`, `976` `-0.0f` clean, `nonfinite x + add_to_y diffs=0 nan_payload_diffs=1`), `dpas 1126/1126` (`relL2 <= 0.000291`).
  - `t2am_real --only exact`: **`10,958,592 diffs=0` (`2027/2027`)** vs real `b70::launch_gemm`.
  - `t2am_f --only gguf`: 4 real GSQ tensors **`705/705` (`relL2 <= 0.000274`)**.
  - `t2aj_2`: `kernels=164 bad=0` (`IQ3_S 944/944 + 1618/1618`, `IQ4_XS 3359/3359 + 1618/1618`).
  - `t2al_2`: `kernels=34 bad=0` (`perm 59/59`, `ex0/ex1 1489/1489`, `dp0/dp1 1389/1389`, `bench 24/24`).
  - Syntax: `BMG_SYNTAX_OK`, `XE_LPG_SYNTAX_OK`.
- **Dual Read-Only Audits:**
  - Carbon Pro (`b6c16370`): **`PASS_WITH_FIXES`** (`P0=0, P1=0, P2=3` + 2 nits — all folded).
  - Codex Astra 6.3 `high`: initial `BLOCK` (`0/2/4`, all 6 folded) → re-audit **`PASS_WITH_FIXES`** (`P0=0, P1=0, P2=2` test-only nits — both folded; prior `BLOCK` lifted).

## Live Card-0 ABBA & Goldens (`--kv f16` default, `TOTAL_NEW_GPU_FAULTS=0`)
| Suite / Arm | Result |
|---|---|
| `GSQ q4k_raw_abba` (`off→on→on→off`) | `DF2 LL 121.116 → 132.839 (+9.68%)`, `DF2 Bal 139.404 → 140.851 (+1.04%)`, `DF2 Spd 140.079 → 140.801 (+0.52%)`, `Plain LL 30.259 → 30.441 (+0.60%)`, `P2048 8699.16 → 8751.28 ms`, `P4096 17531.28 → 17612.92 ms` (`shas_ok=True`, `df2_par=True`, `q4k_raw_permuted=0/4`) |
| `GSQ iq_mt16_abba` (`1→0→0→1`) | `DF2 Bal 139.106 → 139.684 (+0.42%)`, `DF2 Spd 139.932 → 140.383 (+0.32%)`, `Plain LL 30.137 → 30.152` (`shas_ok=True`, `df2_par=True`) |
| `UD-Q4_K_XL ctx32k_q8_smoke` (`HYBRID_KV=0`) | `P=1597.456 tok/s`, `D=121.789 tok/s`, `niah=True`, `q4k_zero=True`, `load=10.868s` |
| `UD-Q5_K_XL golden` | `pass=True`, `df2_parity=True`, `5/5` SHAs exact (`dfddca5525e4`/`6b8fa94bc693`/`2876ef1b54c0`/`72bbf20b2ce6`/`e3e04cea2f5e`), `q4k_raw=0 k23=0 iq=0 luts=0`, `faults=0` |
| `UD-Q4_K_XL golden` | `pass=True`, `df2_parity=True`, `5/5` SHAs exact (`6c48b26035f1`/`99a6573e921d`/`8696824e2324`/`0f095ae84a0d`/`e3e04cea2f5e`), `q4k_raw=0 k23=0 iq=0 luts=0`, `faults=0` |

## Grid-SLM Aliasing (`16/1` at `M=16`) & `TEAMS=2` (`M=188/512`) Standalone GB/s
| Type | `M=16` `old → 16/1` | `M=188` `old → t2` | `M=512` `old → t2` |
|---|---|---|---|
| `IQ3_S` | `232.2 → 309.0 (1.33×)` | `37.9 → 44.4 (1.17×)` | `13.1 → 15.5 (1.18×)` |
| `IQ3_XXS` | `268.7 → 379.3 (1.41×)` | `32.8 → 39.8 (1.21×)` | `11.9 → 14.5 (1.22×)` |
| `IQ2_S` | `250.7 → 326.2 (1.30×)` | `27.1 → 33.3 (1.23×)` | `9.9 → 12.4 (1.25×)` |
| `IQ4_XS` (`32/2`) | `321.2 → 409.3 (1.27×)` | `38.7 → 48.7 (1.26×)` | `14.5 → 17.7 (1.22×)` |
| `IQ2_XS` | `215.8 → 324.3 (1.50×)` | `25.9 → 31.4 (1.21×)` | `9.5 → 11.4 (1.20×)` |
| `IQ2_XXS` | `193.0 → 291.6 (1.51×)` | `24.4 → 30.4 (1.25×)` | `9.0 → 11.2 (1.25×)` |
| `Q2_0` | `391.5 → 389.9 (1.00×)` | `36.4 → 42.4 (1.16×)` | `12.5 → 15.3 (1.22×)` |
| `IQ1_M` (`32/2`) | `133.3 → 203.8 (1.53×)` | `16.9 → 20.8 (1.23×)` | `6.2 → 7.6 (1.23×)` |
| `IQ1_S` | `137.9 → 211.9 (1.54×)` | `17.3 → 20.1 (1.16×)` | `6.4 → 7.4 (1.15×)` |

## Next Steps
Rebase `60eb5ad1b7` + `cc6e805d26` + Wave-2AM onto `origin/main` (`83f2c5d790`), run `arcane_kernel_gate.py env-check --strict-allowlist` (handle `xe_lpg_qwen4_expert.hpp`), push, freeze Wave-2AM ISA/spill/packed-byte baselines, then run the full 3-quant `bench_muse_suite.py` scorecard.
