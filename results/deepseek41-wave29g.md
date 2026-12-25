# Wave-29G — DeepSeek-V4.1-Flash-1214 Balanced Single-FP16 `Q` MLA + Unsplit `IQ2_S` Gate/Up

- **Date (UTC):** 2026-12-25
- **Binary SHA-256:** `1d9830777bbd30d5dec79aa6749556906d2b8bc7d7730197620b21f75909f3a6` (`237 MiB`, baseline W29F `d29df7642771cd9ec7263e3b0c0d9c764926bd2f1b710228a2207efcdc4b205b`)
- **Build:** `mla_moe_tu.o` only (`7/8` `.o` reused; relinked `8/8` cached after `timeout 900`), `images=63`, `kernels=5576 (+5)`, `spills=6`, `priv=21`, `tb=37`, **`new_or_changed=[]`**
- **Syntax:** `BMG rc=0 79s`, `XELPG rc=0 56s` (`0` warnings each)
- **Flags & `HostCacheKey` bits:**
  - `B70_DSV41_MLA_SINGLE_Q=1` (Balanced/Speed only, `0` in Lossless, exact-`"0"` disables, `HostCacheKey` bit **`21`**; requires `mla_single_p`)
  - `B70_DSV41_MOE_V5=1` (Balanced/Speed only, `0` in Lossless, exact-`"0"` disables, `HostCacheKey` bit **`22`**; requires `moe_iq2s_int8_xmx` + `v2/v3/v4`)
- **VRAM Delta:** `0 B` extra (`165.98 GiB` LL / `166.21 GiB` Bal / `27.544 GiB/card` `1×6 s32`)
- **Parity / Coherence / Faults:** **`4/4` Lossless `0-ULP`**, **`6/6` Bal off-repeat**, **`6/6` Bal on-repeat**, **`5/6` Bal off-vs-on exact** (`code/math/prose/P2048/P4096` identical; `P8192` diverges at token 5), **`0` WARN**, `C=20` coherence **`20/20 OK`**, **`TOTAL_NEW_GPU_FAULTS=0`**.

## Shipped Levers (Balanced/Speed Only, `0 B` VRAM)

1. **`B70_DSV41_MLA_SINGLE_Q=1` (`deepseek41_mla_int8_fast.hpp`, `deepseek41_graph.hpp`):** Adds `SPLIT_Q = false` on `RaggedH64Kernel` and `WideDirectH64Kernel` (on top of W29E `SPLIT_P = false`), cutting 4 more DPAS per 16-key tile and freeing `16` GRFs. Card-4 cold-DRAM ABBA: **`1.054–1.069×`** ragged (`M=32..256`), **`1.070–1.081×`** wide (`M=17..32`). Accuracy vs FP64: `relL2 = 3.66e-4` normal, `4.05e-4` 40× outlier (`2.51e-3` at `|Q|=1e3`; live `code/math/prose/P2048/P4096` remained 100% token-identical and `C=20` `20/20 OK`). `test_w29g_dsv41_mla_single_q_gpu.cpp`: **`46/46 PASS`**, `spills=0 priv=0 tb=0`.
2. **`B70_DSV41_MOE_V5=1` (`deepseek41_moe_int8_fast.hpp`, `deepseek41_graph.hpp`):** Runs fused `IQ2_S` gate/up **without a K split** (`GateUpWideKernel`) for `129..300` rows (`unsplit_wins`). Card-4 cold-DRAM ABBA: **`1.042–1.099×`** pass, **`1.027–1.066×`** whole rank (`15/40` layers). `test_w29g_dsv41_moe_v5_gpu.cpp`: **`904/904 PASS`**, worst `relL2` vs `v5=0` **`1.54e-4`**, `spills=0 priv=0`.

## Cleanly Rejected on Card 4 (Do Not Repeat)

- `Down P=3 kWG=15`: `0.969–1.011×` mean (worst `0.950×`; tile-count dependent).
- `Down P=1`: `0.943–0.976×` (`M=17..64`), `0.982–1.015×` (`M=129..300`).
- `Down P=4` / `P=6 kWG=12`: `0.925–1.001×`.
- `GateUp P=5 kWG=20`: `0.970–1.006×`.
- `IQ1_S GateUp P=4 / P=2` (`M=129..300`): `1.007× / 1.000×` mean.
- `IQ2_XXS GateUp P=2` (`M=129..300`): `1.029×` pass, `1.012–1.017×` rank at `M=129..194` (missed `1.02×` gate).
- `IQ2_S` unsplit at `M=65..128`: `0.98×` at `M=96`.
- *Diagnostic (no edit):* unsplit `IQ2_S` token rows now run **`1.006–1.010×`** vs `FP16 + QuantKernel`.

## Dual Audits & Fixes

- **Codex Astra 6.3 `high` (`task-114289`, `2m23s`):** `FIX-FIRST` (`0/1/3`).
- **Gemini 4 Carbon Pro (`b46a4c12`):** `FIX-FIRST` (`0/1/3`).
- Folded shared eligibility helpers into `deepseek41_graph.hpp` (`mla_single_pq_path_ok()`, `mla_single_p_effective()`, `mla_single_q_effective()`, `moe_v5_effective()`) so startup banner and `HostCacheKey` bits `20/21/22` stay matched to runtime eligibility (`mla_fused_q5k_pack_`, wide-only `wide_attn_batch_`/`woa_fuse_`, `max_chunk >= 129`, eligible `IQ2_S` banks). Verified live `code/math/prose/P2048/P4096` exact match + `C=20` `20/20 OK`.

## Live `6× B70 EP=6` Verification (`slots=1` Balanced ABBA)

| Metric | W29G=0 | W29G=1 | Delta |
|---|---:|---:|---:|
| Lossless parity (`code/math/prose/P2048`) | — | **`4/4` exact** | `0-ULP` (`mla_single_q=0 moe_v5=0`) |
| `canon_mean` (Balanced ABBA) | `99.85` | `99.76` | `-0.09%` |
| **`P2048`** | `1,787.40` | **`1,811.11`** | **`+1.33%` (`-15.0 ms` ATH)** |
| **`P4096`** | `1,953.34` | **`1,975.88`** | **`+1.15%` (`-23.9 ms`, peak `1,978.12` ATH)** |
| **`P8192`** | `2,248.08` | **`2,271.47`** | **`+1.04%` (`-37.5 ms`, peak `2,271.59` ATH)** |
| **`ep_prof_P4096`** | `1,825.07` (`d2h 1.290` / `enq 0.702 s`) | **`1,857.82`** (**`1.267` / `0.685 s`**) | **`+1.79%` (`-23` / `-17 ms` ATH)** |

## Live `6× B70 EP=6` `1×6 s32` Code-Swarm A/B (`w29g_s32_off` vs `w29g_s32_on`)

| Workload | C | Off / On Wall (s) | Off / On Out | Off / On Steady | Off / On PF | Off / On RPM | Off / On TTFT p50/p95 (ms) | Off / On ITL p50/p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `independent` | 16 | `29.482 / `**`29.373`** | `138.9 / `**`139.4 (ATH)** | `212.1 / `**`212.2`** | `1,590.5 / `**`1,598.5 (ATH)** | `32.6 / `**`32.7 (ATH)** | `16577/17808 / `**`16305/17719`** | `45.8/47.4 / 45.8/47.5` |
| `independent` | 32 | `48.539 / `**`48.074`** | `168.8 / `**`170.4 (ATH)** | `275.4 / `**`281.2 (ATH)** | `1,581.1 / `**`1,599.3 (ATH)** | `39.6 / `**`39.9 (ATH)** | `33759/36290 / `**`33352/35873`** | `47.4/193.8 / `**`47.2/191.4`** |
| `shared_prefix` | 16 | `15.218 / `**`15.173`** | `269.1 / `**`269.9`** | `286.4 / `**`287.1`** | `6,847.4 / `**`6,930.1`** | `63.1 / `**`63.3`** | `2270/3532 / `**`2260/3495`** | `45.6/47.0 / 45.6/47.0` |
| `shared_prefix` | 32 | `18.326 / `**`18.318`** | `432.2 / `**`442.0 (+2.27% ATH)** | `453.0 / `**`463.4 (+2.30% ATH)** | `6,957.1 / `**`7,004.3 (>7K ATH)** | `104.8 / `**`104.8 (ATH)** | `3681/6245 / `**`3654/6203 (ATH)** | `46.8/178.3 / `**`46.9/177.1 (ATH)** |

## `BLOCK_PROFILE=1` (`shared_prefix C=32`, `355` chunks)

| Metric | W29F (`17,127` tok) | W29G (`17,134` tok) | Delta |
|---|---:|---:|---:|
| **`mla_attn_s`** | `2.087435 s` | **`1.976570 s`** | **`-110.9 ms (-5.31%)`** |
| **`ep_moe_s`** | `10.094379 s` | **`10.063041 s`** | **`-31.3 ms (-0.31%)`** |
| `handoff_engram_s` | `0.913243 s` | `0.904135 s` | `-9.1 ms` |
| `hc_norm_s` | `1.431673 s` | `1.426565 s` | `-5.1 ms` |
| `qkv_proj_s` | `1.999086 s` | `1.998864 s` | `-0.2 ms` |
| `shexp_s` | `2.010841 s` | `2.010596 s` | `-0.2 ms` |
| `wo_ab_s` | `2.453227 s` | `2.455050 s` | `+1.8 ms` |
| `head_s` | `0.437674 s` | `0.438427 s` | `+0.8 ms` |
| `select_topk_s` | `0.423432 s` | `0.425261 s` | `+1.8 ms` |
| `router_top6_s` | `0.469621 s` | `0.469722 s` | `+0.1 ms` |
| `commit_src_s` | `0.111133 s` | `0.111572 s` | `+0.4 ms` |
| **`wall_s`** | `19.8740 s` | **`19.7590 s`** | **`-115.0 ms`** |
