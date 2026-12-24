# Wave-28K — DeepSeek-V4.1-Flash-1214 `head_s` 1-Pass Pure-FP16 `M=9..32` `Q6_K` `output.weight`

- **Date (UTC):** 2026-12-24
- **Model:** `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` `UD-IQ2_XXS` (`00001..00005`) + `--ple` `engram-MXFP8.gguf_file` + `dspark-Q8_0.gguf`
- **Binary:** `292c1e33b2ef524d6837a33b16b11885acf63f1eb12b4a3dba54ff78da864dbb` (baseline `50c4cdba2fab...`, `222 MiB`, `849 s`, 1-TU `mla_moe_tu.o` only, `7/8` reused)
- **`.ze_info`:** `images=62`, `kernels=5260 (+4)`, `spills=6 (+0)`, `private_kernels=21 (+0)`, `thread_buffer_kernels=33 (+0)`, `new_or_changed=[]` (`HeadKernel<2/3/4, hf>` & `PackKernel`: `grf=128`, `0` spill/priv/scratch/tb)
- **Flag:** `B70_DSV41_HEAD_FAST=1` (default ON; `=0` restores exact pre-28K path; `0 B` extra VRAM reusing `rk.q5k_hf`)
- **Files:** `arcane/src/models/deepseek41_head_fast.hpp` (new, 170 lines), `arcane/src/models/deepseek41_graph.hpp` (`+37/-5`, incl. Astra `xhigh` W28I `free_f32_shadows()` drain-or-retain guard) — zero edits to `arcane/include/**` or `model_factories.hpp`

## Design & Card-4 ABBA (Real `542,976,000 B` `output.weight.q6k`)
- **Root cause:** For `Q6_K (5120, 129280)`, `select_cfg` returns `{1, 1, 8}` bypassing `PREFILL_MT`, so `M=9..32` previously launched `dispatch_cfg_rc<8>` `2×–4×` reading up to `2.17 GiB` from Rank-5 DRAM.
- **Solution:** `PackKernel` + `HeadKernel<MT, hf>` (`MT = 2/3/4` for `M = 9..16 / 17..24 / 25..32`) reads each 16-col × 256-K XMX tile ONCE and reproduces the exact 8-way partial-sum addition order (`0-ULP` bit-exact!).
- **Cold-DRAM ABBA:** `M=9..16` `1,880–1,920 → 967–982 µs` (**`1.93–1.95×`**, `553–561 GB/s`), `M=17..24` `2,836–2,878 → 994–1,008 µs` (**`2.85–2.86×`**, `539–546 GB/s`), `M=25..32` `3,785–3,811 → 1,027–1,033 µs` (**`3.68–3.69×`**, `525–528 GB/s`, **`-2.78 ms/step`**).
- **Accuracy:** **`0` differing words** (`relL2=0`, `maxabs=0`, `argmax` exact) across ALL 24 widths `M=9..32`, all 129,280 columns; `20/20` bad calls refused.

## Dual Audits & Pre-Build Fixes
- **Codex Astra 6.3 `high` (`-s read-only`):** **`GO` (`0 P0, 0 P1, 0 P2`)**.
- **Carbon Pro (`8d417b8a`):** **`GO` (`0 P0, 0 P1, 3 minor P2`)** — added direct `#include <type_traits>`.
- Folded Astra `xhigh` sweep's W28I P2 fix in `free_f32_shadows()` (drain `q->wait()` + `sycl::free` + `release()`, retain ownership & fail closed if drain/free throws).
- Sequential `-fsyntax-only`: `BMG rc=0 (73 s, 0 warnings)`, `Xe-LPG rc=0 (56 s, 0 warnings)`.

## Live `6× B70 EP=6` Verification (`TOTAL_NEW_GPU_FAULTS=0`)
- **`LOSSLESS_PARITY` (`HEAD_FAST=0` vs `=1`):** `code`, `math`, `prose`, `P2048` all **EXACT** (`0-ULP`, `0` WARN).
- **Zero-code `B70_DSV41_EP_PEER_FIRST=1` A/B (`1×6 s32`, on W28J binary):** clean **`NO-GO`** (keep default `0`): `indep C=32 149.8→148.5 / 1,492.5→1,485.4 PF`, `shared C=32 352.4→347.2 / 6,178.1→6,161.4 PF`.

### Wide `1×6 s32` Balanced HTTP Code-Swarm A/B (`B70_HOST_CACHE_MB=256`, `27.541 GiB`/card, `err=0`, `faults=0`)
| Workload | C | `HEAD_FAST=0` Out / Steady / PF | `HEAD_FAST=1` Out / Steady / PF | Out Δ | ITL p50/p95 | Req/min |
|---|---:|---:|---:|---:|---:|---:|
| `independent` | 16 | `128.7 / 196.7 / 1,499.5` | **`129.0 / 194.7 / 1,493.1`** | `+0.2%` | `51.1/52.5 → 50.4/52.3` | `30.1 → 30.2` |
| `independent` | 32 | `149.7 / 234.2 / 1,491.3` | **`150.0 / 238.1 / 1,471.9`** | `+0.2%` | **`64.2/216.8 → 61.6/216.5`** | `35.1 → 35.1` |
| `shared_prefix` | 16 | `243.4 / 258.4 / 6,251.9` | **`246.0 / 261.7 / 6,197.1`** | **`+1.1%`** | **`50.7/52.2 → 49.8/51.3`** | `57.0 → 57.7` |
| `shared_prefix` | 32 | `354.7 / 369.1 / 6,226.2` | **`364.3 / 379.5 / 6,190.8`** | **`+2.7%`** | **`63.5/202.4 → 60.9/202.0`** | **`83.1 → 85.4`** |

### `s32` `BLOCK_PROFILE` (`HEAD_FAST=1`, `464` chunks / `66,288` tok / `56.975 s` forward vs W28J `57.904 s`)
- **`head_s`: `1.171290 → 0.455005 s` (`-716.3 ms`, `-61.15%`, `2.574×`!!)** — now only **`0.8%`** of `s32` forward!
- **Forward total: `-930 ms`** (also `-109 ms` lower cold NVMe Engram wait `487.6→374.0 ms`). Remaining: `ep_moe_s=24.923 (43.7%)`, `mla_attn_s=8.811 (15.5%)`, `wo_ab_s=5.269 (9.2%)`, `hc_norm_s=3.984 (7.0%)`, `qkv_proj_s=3.900 (6.8%)`, `shexp_s=3.684 (6.5%)`, `handoff_engram_s=2.601 (4.6%)`, `select_topk_s=1.426 (2.5%)`, `router_top6_s=1.318 (2.3%)`, `commit_src_s=0.603 (1.1%)`, `head_s=0.455 (0.8%)`.

## Cumulative Gain (W28B–K vs Wave-28A Baseline)
- `shared_prefix C=32`: `259.7 →` **`364.3 tok/s` (`+40.3%`, `379.5` steady ATH!)**, PF `4,279.4 →` **`6,190.8 tok/s` (`+44.7%`)**
- `independent C=32`: `116.3 →` **`150.0 tok/s` (`+29.0%`, `238.1` steady ATH!)**, PF `1,167.8 →` **`1,471.9–1,493.8 tok/s` (`+26.0–27.9%`)**
- `P8192` prefill: `1,666.2 →` **`2,094.2 tok/s` (`+25.7%`)**
