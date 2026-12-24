# Wave-28L — DeepSeek-V4.1-Flash-1214 `ep_moe_s` K-Split INT8 XMX (`SplitKernel`) + `IQ2_XXS` `M=17..47` Unlock

- **Date (UTC):** 2026-12-24
- **Model:** `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` `UD-IQ2_XXS` (`00001..00005`) + `--ple` `engram-MXFP8.gguf_file` + `dspark-Q8_0.gguf`
- **Binary:** `eb3e9db70a8e6d3b8ec2fc646faddce69e411c93cf3efea384be1f97daf2a0cc` (baseline `292c1e33b2ef...`, `223 MiB`, `859 s`, 1-TU `mla_moe_tu.o` only, `7/8` reused)
- **`.ze_info`:** `images=62`, `kernels=5269 (+9)`, `spills=6 (+0)`, `private_kernels=21 (+0)`, `thread_buffer_kernels=33 (+0)`, `new_or_changed=[]` (`22/22` Card-4 kernels `grf=128`, `0` spill/priv/tb)
- **Flag:** `B70_DSV41_MOE_V2=1` (default ON; `=0` restores exact pre-28L W28F path; `0 B` extra VRAM; `HostCacheKey` XOR `0x2810e200u` when `k.has_mtp && moe_v2_`)
- **Files:** `arcane/src/models/deepseek41_moe_int8_fast.hpp` (`+240/-10` incl. guards), `arcane/src/models/deepseek41_graph.hpp` (`+11/-1` total `+229/-32`) — zero edits to `arcane/include/**` or `model_factories.hpp`

## Design & Card-4 ABBA (`/mnt/fast-ai/tmp/w28l/`)
- **Root cause:** At `M=17..128` (`13–41` active expert tiles), Wave-28F kernels left B70 WGs under-occupied (`300–400 GB/s`), and `IQ2_XXS` `M=17..47` fell back to FP16.
- **Solution:** `GateUpSplitKernel` (`K` split `4`-way) + `DownSplitKernel` (`K` split `2`-way) with `kGroups=128`, `ONE_W=true` `IQ2_S` activation masking (frees 8 GRFs), WG-uniform `cnt==1/2` (`RC=1,2`) skip, and `ws.d_meta`/`ws.d_luts` disjointness check; unlocks `IQ2_XXS` `M=17..47` (`18` passes) & `IQ2_S` down `M=17..19`. Keeps W28F kernels when `n_tiles_9to16 > 0` (`M=512`) or `IQ1_S M>128`.
- **Card-4 full-layer ABBA vs W28F (and vs FP16):**
  - `M=17..24`: **`1.206–1.310×`** vs W28F (**`1.273–1.653×`** vs FP16)
  - `M=32..48`: **`1.089–1.191×`** vs W28F (**`1.336–1.585×`** vs FP16)
  - `M=64`: **`1.057–1.113×`** vs W28F (**`1.423–1.633×`** vs FP16)
  - `M=274`: **`1.003–1.048×`** vs W28F (**`1.267–1.460×`** vs FP16)
  - `M=512`: `0.999–1.000×` vs W28F (unchanged by design)
- **Unlocked `IQ2_XXS` `M=17..47` vs FP16:** **`1.216–1.440×`** (`gu 1.072–1.230×`, `dn 1.056–1.186×`).
- **Edge & accuracy:** `RESULT PASS`, `27/27` refusals, `v2=false` bit-identical to W28F, `v2=true` `relL2 < 5e-4` vs W28F.
- **Early prototype fault disclosure:** During offline Card-4 prototyping, the discarded `x3` `OPT & 4` bank-boundary prefetch triggered 6 logged CCS faults (`06:22:47–06:24:04`). That prefetch was completely removed in `x4`/final — **`0` faults since `06:24:10`** and **`0` live faults** across all 6-card tests.

## Dual Audits & Syntax
- **Codex Astra 6.3 `high` (`-s read-only`):** **`GO` (`0 P0, 0 P1, 0 P2`)**; independently confirmed removed `x3` `OPT & 4` prefetch caused all 6 logged Card-4 fault addresses.
- **Carbon Pro (`ced67eaa`):** **`GO` (`0 P0, 0 P1, 3 minor P2`)** — folded `HostCacheKey` mix (`deepseek41_graph.hpp:8777`).
- Sequential `-fsyntax-only`: `BMG rc=0 (74 s, 0 warnings)`, `Xe-LPG rc=0 (57 s, 0 warnings)`.

## Live `6× B70 EP=6` Verification (`TOTAL_NEW_GPU_FAULTS=0`)
- **`LOSSLESS_PARITY` (`MOE_V2=0` vs `=1`):** `code`, `math`, `prose`, `P2048` all **EXACT** (`0-ULP`, `0` WARN).
- **`slots=1` Balanced `0/1/1/0` ABBA:** `math pf 789→836 (+6.0%)`, `math gen 95.1→99.8 (+4.9%)`, `prose pf 449→464 (+3.1%)`, `canon_mean 84.31→82.77` (raw un-templated DSpark variance: `prose 72 vs 99 tok`); `P2048/P4096/P8192 = 1,679.7 / 1,813.0 / 2,097.1` (`M=512` unchanged by design).

### Wide `1×6 s32` Balanced HTTP Code-Swarm A/B (`B70_HOST_CACHE_MB=256`, `27.541 GiB`/card, `err=0`, `faults=0`)
| Workload | C | `MOE_V2=0` Out / Steady / PF | `MOE_V2=1` Out / Steady / PF | Out Δ | ITL p50/p95 | Req/min |
|---|---:|---:|---:|---:|---:|---:|
| `independent` | 16 | `129.3 / 192.4 / 1,493.6` | **`129.6 / 199.1 / 1,498.8`** | `+0.2%` (`+3.5%` steady) | `50.1/51.6 → 50.1/51.5` | `30.3 → 30.4` |
| `independent` | 32 | `151.5 / 238.8 / 1,492.0` | **`153.9 / 245.0 / 1,492.7`** | **`+1.6%` (`+2.6%` steady ATH!)** | **`61.5/215.6 → 58.0/204.0`** | **`35.5 → 36.1`** |
| `shared_prefix` | 16 | `247.0 / 262.4 / 6,251.4` | **`247.6 / 263.1 / 6,277.6`** | `+0.2%` | `49.7/51.2 → 49.7/51.0` | `57.9 → 58.0` |
| `shared_prefix` | 32 | `365.4 / 380.3 / 6,226.4` | **`377.8 / 394.4 / 6,293.3`** | **`+3.4%` (`+3.7%` steady ATH!)** | **`60.7/201.0 → 57.2/199.4`** | **`85.6 → 89.3`** |

### `s32` `BLOCK_PROFILE` (`MOE_V2=1`, `463` chunks / `66,288` tok / `56.447 s` forward vs W28K `56.975 s`)
- **`ep_moe_s`: `24.922826 → 24.249098 s` (`-673.7 ms`, `-2.70%`!)** — entire saving comes from `M=17..128` (`M=512` unchanged by design).
- Remaining: `ep_moe_s=24.249 (43.0%)`, `mla_attn_s=8.810 (15.6%)`, `wo_ab_s=5.265 (9.3%)`, `hc_norm_s=3.984 (7.1%)`, `qkv_proj_s=3.937 (7.0%)`, `shexp_s=3.694 (6.5%)`, `handoff_engram_s=2.693 (4.8%)`, `select_topk_s=1.429 (2.5%)`, `router_top6_s=1.315 (2.3%)`, `commit_src_s=0.602 (1.1%)`, `head_s=0.469 (0.8%)`.

## Cumulative Gain (W28B–L vs Wave-28A Baseline)
- `shared_prefix C=32`: `259.7 →` **`377.8 tok/s` (`+45.5%`, `394.4` steady ATH!)**, PF `4,279.4 →` **`6,293.3 tok/s` (`+47.1%`)**
- `independent C=32`: `116.3 →` **`153.9 tok/s` (`+32.3%`, `245.0` steady ATH!)**, PF `1,167.8 →` **`1,492.7 tok/s` (`+27.8%`)**
- `P8192` prefill: `1,666.2 →` **`2,097.1 tok/s` (`+25.9%`)**
