# Issue #579 — DeepSeek-V4.1 EP6 Dense Row-Lend Feasibility Gate (TurinD8)

- **Stage-1.5 Verdict:** **`DEFER / NO-GO`**
- **Lane:** `b70-579-rowlend-feasibility-turind8`
- **Host / GPUs:** `steve-TURIND8-2L2T`, `6x Intel Arc Pro B70 32 GiB BMG-G31` (`EP6`, `0000:03:00.0..0000:e3:00.0`)
- **Engine Binary:** `b70_engine` (`19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b`, zero edits, zero compiles)
- **Results JSON:** `results/deepseek41-579-rowlend-feasibility-turind8.json` *(schema v2: corrects `shexp+wo_ab` to `4` rounds/layer and adds `1.25x w=6` latency sensitivity)*

## Executive Verdict: **`DEFER / NO-GO`**

Zero Balanced EP6 dense row-lend candidates clear the **`>= 10%` end-to-end gain bar** under realistic `w=6` latency (`1.25x w=4` `#589` lower bound) with true per-projection collective rounds (`2` rounds/layer for single projections; **`4` rounds/layer** for non-adjacent `wo_ab` + `shexp`). Live `--spec 5` DSpark (`7.917 GiB`) leaves only **`2.135 GiB` free on `r5` at `ctx=8K`** (exact match to auditor flag) and **`2.066 GiB` at `ctx=64K`** (`1.066 GiB` usable after `1.0 GiB` reserve), blocking 6-way duplication of `wo_ab` (`2.536 GiB`) and `shexp+wo_ab` (`3.686 GiB`).

## 1. Exact GGUF Dense Tensor Byte Census (Direct Shard Header Parse)

Parsed across all 5 model shards (`00001..00005` of 6, shard 6 is engram) + `DeepSeek-V4.1-Flash-1214-DSpark.gguf` (**zero guesses**). Balanced repacks `Q8_0 -> Q8_0_P` and `Q5_K/Q6_K` **in-place** (`deepseek41_graph.hpp:720`, zero VRAM expansion).

| Projection Group | Roles & GGML Types (40 blocks) | Total (MiB) | Total (GiB) | Max Dup/Rank 6-way (GiB) | Max Dup/Rank 5-way excl. `r5` (GiB) |
|---|---|---:|---:|---:|---:|
| `shexp` | `sh_gate/sh_up/sh_down` (`27x Q8_0`, `13x Q5_K`) | 1269.8 | 1.240 | 1.149 | 0.968 |
| `wo_ab` | `wo_a/wo_b` (`27x Q8_0`, `13x Q6_K`) | 2833.3 | 2.767 | 2.536 | 2.075 |
| `shexp + wo_ab` | combined | 4103.2 | 4.007 | 3.686 | 3.043 |
| `qkv_proj` | `wq_a/wq_b/wkv_a` (`27x Q8_0`, `13x Q6_K`) | 1918.4 | 1.873 | 1.717 | 1.405 |
| `all_block_dense` | all above | 6021.5 | 5.880 | 5.403 | 4.448 |
| *(non-block refs)* | `token_embd` (`r4`, `Q8_0`): `670.7 MiB`; `output_head` (`r5`, `Q6_K`): `517.8 MiB`; **`DSpark` (`r5`): `7.917 GiB`**; `routed_moe`: `146.107 GiB` | — | — | — | — |

EP6 ownership (`dsv41_ep::block_owner`): `r0: 0–7`, `r1: 8–13`, `r2: 14–19`, `r3: 20–27`, `r4: 28–31 + embd`, `r5: 32–39 + head + DSpark`.

## 2. Live 6x B70 Per-Rank (`r0..r5`) VRAM Headroom Audit (`--kv f16 --mode balanced`)

| Cell | `--spec` | `--ctx` | Loaded (GiB) | `r0` Free | `r1` Free | `r2` Free | `r3` Free | `r4` Free | **`r5` Free** | `r5` Usable (-1G) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `spec0_ctx8k` | 0 | 8192 | 158.71 | 5.022 | 5.608 | 5.427 | 5.266 | 5.467 | **5.049** | **4.049** |
| `spec0_ctx16k` | 0 | 16384 | 158.76 | 5.017 | 5.603 | 5.422 | 5.256 | 5.458 | **5.039** | **4.039** |
| `spec0_ctx64k` | 0 | 65536 | 159.02 | 4.988 | 5.573 | 5.393 | 5.198 | 5.399 | **4.981** | **3.981** |
| `spec5_ctx8k` | 5 | 8192 | 167.69 | 3.764 | 4.350 | 4.222 | 4.061 | 4.262 | **2.135** | **1.135** |
| `spec5_ctx16k` | 5 | 16384 | 167.74 | 3.759 | 4.345 | 4.217 | 4.051 | 4.252 | **2.125** | **1.125** |
| `spec5_ctx64k` | 5 | 65536 | 168.00 | 3.730 | 4.316 | 4.187 | 3.992 | 4.194 | **2.066** | **1.066** |

### Duplication Fit vs Usable Budget (`free - 1.0 GiB` reserve)

| Candidate | Total (GiB) | Max 6w Dup (GiB) | Max 5w excl. `r5` (GiB) | Fits 6w `spec5@64K` | Fits 5w `spec5@64K` (min margin) | Fits 6w `spec0@64K` |
|---|---:|---:|---:|---|---|---|
| `shexp` | 1.240 | 1.149 | 0.968 | YES | YES (+1.951G) | YES |
| `wo_ab` | 2.767 | 2.536 | 2.075 | NO | YES (+1.022G) | YES |
| `shexp_plus_wo_ab` | 4.007 | 3.686 | 3.043 | NO | YES (+0.151G) | YES |
| `qkv_proj` | 1.873 | 1.717 | 1.405 | NO | YES (+1.574G) | YES |
| `all_block_dense` | 5.880 | 5.403 | 4.448 | NO | NO (-1.254G) | NO |

## 3. Measured Comm Cost (`#589`) vs Unprofiled Step Savings (`#579`)

Unprofiled `#579` baselines: `balanced_spec0` (`PF=3929.9ms`, `D64=1881.7ms`), `balanced_dspark5` (`PF=1939.4ms`, `D64=480.6ms`). Measured `#589` `w=4` P2P (`H=5120`: `M=1: 23.52us`, `M=4: 23.44us`, `M=8: 33.05us`, `M=16: 55.06us`, eff BW `6.34 GB/s`). Non-adjacent `shexp+wo_ab` requires **`4` rounds/layer** (`160` rounds/step).

| Config | Phase | Projection | Ways/Rds | Exposed % | Ideal Gain % | Comm w4-opt | **Net (w4-opt)** | **Net (w6 1.25x)** | >=10% (w6)? |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `balanced_spec0` | `decode` | `shexp` | 6w/2r | 9.18% | 7.65% | 120.4ms | **+1.25%** | **-0.35%** | NO |
| `balanced_spec0` | `decode` | `shexp` | 5w/2r | 9.18% | 7.34% | 120.4ms | **+0.94%** | **-0.66%** | NO |
| `balanced_spec0` | `decode` | `wo_ab` | 6w/2r | 18.69% | 15.58% | 120.4ms | **+9.18%** | **+7.58%** | NO |
| `balanced_spec0` | `decode` | `wo_ab` | 5w/2r | 18.69% | 14.95% | 120.4ms | **+8.55%** | **+6.95%** | NO |
| `balanced_spec0` | `decode` | `shexp_plus_wo_ab` | 6w/4r | 27.87% | 23.23% | 240.8ms | **+10.43%** | **+7.23%** | NO |
| `balanced_spec0` | `decode` | `shexp_plus_wo_ab` | 5w/4r | 27.87% | 22.30% | 240.8ms | **+9.50%** | **+6.30%** | NO |
| `balanced_spec0` | `decode` | `qkv_proj` | 6w/2r | 15.67% | 13.06% | 120.4ms | **+6.66%** | **+5.06%** | NO |
| `balanced_spec0` | `decode` | `qkv_proj` | 5w/2r | 15.67% | 12.54% | 120.4ms | **+6.14%** | **+4.54%** | NO |
| `balanced_dspark5` | `decode` | `shexp` | 6w/2r | 10.90% | 9.08% | 27.1ms | **+3.44%** | **+2.03%** | NO |
| `balanced_dspark5` | `decode` | `shexp` | 5w/2r | 10.90% | 8.72% | 27.1ms | **+3.08%** | **+1.67%** | NO |
| `balanced_dspark5` | `decode` | `wo_ab` | 6w/2r | 15.97% | 13.31% | 27.1ms | **+7.67%** | **+6.26%** | NO |
| `balanced_dspark5` | `decode` | `wo_ab` | 5w/2r | 15.97% | 12.78% | 27.1ms | **+7.13%** | **+5.72%** | NO |
| `balanced_dspark5` | `decode` | `shexp_plus_wo_ab` | 6w/4r | 26.87% | 22.39% | 54.2ms | **+11.11%** | **+8.29%** | NO |
| `balanced_dspark5` | `decode` | `shexp_plus_wo_ab` | 5w/4r | 26.87% | 21.50% | 54.2ms | **+10.21%** | **+7.39%** | NO |
| `balanced_dspark5` | `decode` | `qkv_proj` | 6w/2r | 12.68% | 10.57% | 27.1ms | **+4.92%** | **+3.51%** | NO |
| `balanced_dspark5` | `decode` | `qkv_proj` | 5w/2r | 12.68% | 10.14% | 27.1ms | **+4.50%** | **+3.09%** | NO |
| `balanced_spec0` | `prefill` | `shexp` | 6w/2r | 12.95% | 10.79% | 529.1ms | **-2.67%** | **-6.04%** | NO |
| `balanced_spec0` | `prefill` | `shexp` | 5w/2r | 12.95% | 10.36% | 529.1ms | **-3.10%** | **-6.47%** | NO |
| `balanced_spec0` | `prefill` | `wo_ab` | 6w/2r | 6.67% | 5.56% | 529.1ms | **-7.90%** | **-11.27%** | NO |
| `balanced_spec0` | `prefill` | `wo_ab` | 5w/2r | 6.67% | 5.34% | 529.1ms | **-8.13%** | **-11.49%** | NO |
| `balanced_spec0` | `prefill` | `shexp_plus_wo_ab` | 6w/4r | 19.61% | 16.34% | 1058.2ms | **-10.58%** | **-17.32%** | NO |
| `balanced_spec0` | `prefill` | `shexp_plus_wo_ab` | 5w/4r | 19.61% | 15.69% | 1058.2ms | **-11.24%** | **-17.97%** | NO |
| `balanced_spec0` | `prefill` | `qkv_proj` | 6w/2r | 15.52% | 12.93% | 529.1ms | **-0.53%** | **-3.90%** | NO |
| `balanced_spec0` | `prefill` | `qkv_proj` | 5w/2r | 15.52% | 12.42% | 529.1ms | **-1.05%** | **-4.41%** | NO |
| `balanced_dspark5` | `prefill` | `shexp` | 6w/2r | 12.64% | 10.53% | 529.1ms | **-16.75%** | **-23.57%** | NO |
| `balanced_dspark5` | `prefill` | `shexp` | 5w/2r | 12.64% | 10.11% | 529.1ms | **-17.17%** | **-23.99%** | NO |
| `balanced_dspark5` | `prefill` | `wo_ab` | 6w/2r | 6.99% | 5.83% | 529.1ms | **-21.46%** | **-28.28%** | NO |
| `balanced_dspark5` | `prefill` | `wo_ab` | 5w/2r | 6.99% | 5.59% | 529.1ms | **-21.69%** | **-28.51%** | NO |
| `balanced_dspark5` | `prefill` | `shexp_plus_wo_ab` | 6w/4r | 19.63% | 16.36% | 1058.2ms | **-38.20%** | **-51.84%** | NO |
| `balanced_dspark5` | `prefill` | `shexp_plus_wo_ab` | 5w/4r | 19.63% | 15.70% | 1058.2ms | **-38.86%** | **-52.50%** | NO |
| `balanced_dspark5` | `prefill` | `qkv_proj` | 6w/2r | 13.87% | 11.56% | 529.1ms | **-15.72%** | **-22.54%** | NO |
| `balanced_dspark5` | `prefill` | `qkv_proj` | 5w/2r | 13.87% | 11.10% | 529.1ms | **-16.18%** | **-23.01%** | NO |

## 4. Hygiene

- **Kernel fault check (`journalctl -k --after-cursor`, broad regex):** pre=`14`, post=`14`, **`PRE/POST DIFF=0`**.
- **`dmesg_fault_delta`:** `null` (`dmesg` restricted: Operation not permitted).
- **Stderr faults:** `0/6`; **orphans:** `0/6`; **local repo untouched:** `True`; **strict JSON (`allow_nan=False`):** `True`; **forbidden host path leaks:** `0`.
