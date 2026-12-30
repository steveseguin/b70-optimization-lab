# Issue #579 — DeepSeek-V4.1 EP6 Dense Row-Lend Feasibility Gate (TurinD8)

- **Stage-1.5 Verdict:** **`GO`**
- **Lane:** `b70-579-rowlend-feasibility-turind8`
- **Host / GPUs:** `steve-TURIND8-2L2T`, `6x Intel Arc Pro B70 32 GiB BMG-G31` (`EP6`, `0000:03:00.0..0000:e3:00.0`)
- **Engine Binary:** `b70_engine` (`19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b`, zero edits, zero compiles)
- **Results JSON:** `results/deepseek41-579-rowlend-feasibility-turind8.json`

## Executive Verdict: **`GO`**

Neither `shexp`, `wo_ab`, `qkv_proj`, nor `shexp+wo_ab` dense row-lending clears the **`>= 10%` end-to-end gain bar** on Balanced EP6 (`spec0` OR `spec5` DSpark) once real measured `#589` device-local P2P communication costs are deducted from unprofiled `#579` step times — **even under optimistic `w=4` lower-bound P2P latency (`23.52 us` @ `M=1`, `6.34 GB/s` @ `M=16`)**. In addition, live `--spec 5` DSpark (`7.917 GiB`) leaves only **`2.135 GiB` free on `r5` at `ctx=8K` and `2.066 GiB` at `ctx=64K`** (`1.066 GiB` usable after `1.0 GiB` safety reserve), blocking 6-way duplication of `wo_ab` (`2.536 GiB`) and `shexp+wo_ab` (`3.686 GiB`).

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

EP6 block ownership (`dsv41_ep::block_owner`): `r0: 0–7`, `r1: 8–13`, `r2: 14–19`, `r3: 20–27`, `r4: 28–31 + embd`, `r5: 32–39 + head + DSpark`.

## 2. Live 6x B70 Per-Rank (`r0..r5`) VRAM Headroom Audit (`--kv f16 --mode balanced`)

| Cell | `--spec` | `--ctx` | Loaded (GiB) | `r0` Free | `r1` Free | `r2` Free | `r3` Free | `r4` Free | **`r5` Free** | `r5` Usable (-1G) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `spec0_ctx8k` | 0 | 8192 | 158.71 | 5.022 | 5.608 | 5.427 | 5.266 | 5.467 | **5.049** | **4.049** |
| `spec0_ctx16k` | 0 | 16384 | 158.76 | 5.017 | 5.603 | 5.422 | 5.256 | 5.458 | **5.039** | **4.039** |
| `spec0_ctx64k` | 0 | 65536 | 159.02 | 4.988 | 5.573 | 5.393 | 5.198 | 5.399 | **4.981** | **3.981** |
| `spec5_ctx8k` | 5 | 8192 | 167.69 | 3.764 | 4.350 | 4.222 | 4.061 | 4.262 | **2.135** | **1.135** |
| `spec5_ctx16k` | 5 | 16384 | 167.74 | 3.759 | 4.345 | 4.217 | 4.051 | 4.252 | **2.125** | **1.125** |
| `spec5_ctx64k` | 5 | 65536 | 168.00 | 3.730 | 4.316 | 4.187 | 3.992 | 4.194 | **2.066** | **1.066** |

*(Confirms auditor's flagged `r5 ~2.135 GiB --spec 5` ceiling **to the exact thousandth of a GiB** at `ctx=8K`, narrowing further to `2.066 GiB` at `ctx=64K`!)*

### Duplication Fit vs Usable Budget (`free - 1.0 GiB` reserve)

| Candidate | Total (GiB) | Max 6-way Dup (GiB) | Max 5-way excl. `r5` (GiB) | Fits 6w `spec5@64K` | Fits 5w `spec5@64K` | Fits 6w `spec0@64K` |
|---|---:|---:|---:|---|---|---|
| `shexp` | 1.240 | 1.149 | 0.968 | YES | YES | YES |
| `wo_ab` | 2.767 | 2.536 | 2.075 | NO | YES | YES |
| `shexp_plus_wo_ab` | 4.007 | 3.686 | 3.043 | NO | YES | YES |
| `qkv_proj` | 1.873 | 1.717 | 1.405 | NO | YES | YES |
| `all_block_dense` | 5.880 | 5.403 | 4.448 | NO | NO | NO |

## 3. Measured Comm Cost (`#589`) vs Unprofiled Step Savings (`#579`)

Using **unprofiled** `#579` step times (`balanced_spec0`: `PF=3929.9ms`, `D64=1881.7ms`; `balanced_dspark5`: `PF=1939.4ms`, `D64=480.6ms`; `lossless_spec0`: `PF=7736.2ms`, `D64=2505.2ms`) and optimistic `#589` `w=4` P2P lower bounds (`H=5120`: `M=1: 23.52us`, `M=4: 23.44us`, `M=8: 33.05us`, `M=16: 55.06us`, eff BW `6.34 GB/s`; **2 rounds/layer = 80 rounds/step** for broadcast + gather):

| Config | Phase | Projection | Ways | Exposed Share (ms) | Ideal Save (ms) | Comm FP16-opt (ms) | **Net Gain (FP16-opt)** | Net Gain (FP32) | >=10%? |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `balanced_spec0` | `decode` | `shexp` | 6w | 9.18% (172.7ms) | 7.65% (143.9ms) | 120.4ms | **+1.25%** | +1.25% | NO |
| `balanced_spec0` | `decode` | `shexp` | 5w | 9.18% (172.7ms) | 7.34% (138.2ms) | 120.4ms | **+0.94%** | +0.94% | NO |
| `balanced_spec0` | `decode` | `wo_ab` | 6w | 18.69% (351.7ms) | 15.58% (293.1ms) | 120.4ms | **+9.18%** | +9.18% | NO |
| `balanced_spec0` | `decode` | `wo_ab` | 5w | 18.69% (351.7ms) | 14.95% (281.4ms) | 120.4ms | **+8.55%** | +8.55% | NO |
| `balanced_spec0` | `decode` | `shexp_plus_wo_ab` | 6w | 27.87% (524.4ms) | 23.23% (437.0ms) | 120.4ms | **+16.83%** | +16.83% | YES |
| `balanced_spec0` | `decode` | `shexp_plus_wo_ab` | 5w | 27.87% (524.4ms) | 22.30% (419.6ms) | 120.4ms | **+15.90%** | +15.90% | YES |
| `balanced_spec0` | `decode` | `qkv_proj` | 6w | 15.67% (294.9ms) | 13.06% (245.7ms) | 120.4ms | **+6.66%** | +6.66% | NO |
| `balanced_spec0` | `decode` | `qkv_proj` | 5w | 15.67% (294.9ms) | 12.54% (235.9ms) | 120.4ms | **+6.14%** | +6.14% | NO |
| `balanced_dspark5` | `decode` | `shexp` | 6w | 10.90% (52.4ms) | 9.08% (43.6ms) | 27.1ms | **+3.44%** | +3.44% | NO |
| `balanced_dspark5` | `decode` | `shexp` | 5w | 10.90% (52.4ms) | 8.72% (41.9ms) | 27.1ms | **+3.08%** | +3.08% | NO |
| `balanced_dspark5` | `decode` | `wo_ab` | 6w | 15.97% (76.8ms) | 13.31% (64.0ms) | 27.1ms | **+7.67%** | +7.67% | NO |
| `balanced_dspark5` | `decode` | `wo_ab` | 5w | 15.97% (76.8ms) | 12.78% (61.4ms) | 27.1ms | **+7.13%** | +7.13% | NO |
| `balanced_dspark5` | `decode` | `shexp_plus_wo_ab` | 6w | 26.87% (129.1ms) | 22.39% (107.6ms) | 27.1ms | **+16.75%** | +16.75% | YES |
| `balanced_dspark5` | `decode` | `shexp_plus_wo_ab` | 5w | 26.87% (129.1ms) | 21.50% (103.3ms) | 27.1ms | **+15.85%** | +15.85% | YES |
| `balanced_dspark5` | `decode` | `qkv_proj` | 6w | 12.68% (60.9ms) | 10.57% (50.8ms) | 27.1ms | **+4.92%** | +4.92% | NO |
| `balanced_dspark5` | `decode` | `qkv_proj` | 5w | 12.68% (60.9ms) | 10.14% (48.8ms) | 27.1ms | **+4.50%** | +4.50% | NO |
| `balanced_spec0` | `prefill` | `shexp` | 6w | 12.95% (508.9ms) | 10.79% (424.1ms) | 529.1ms | **-2.67%** | -16.13% | NO |
| `balanced_spec0` | `prefill` | `shexp` | 5w | 12.95% (508.9ms) | 10.36% (407.1ms) | 529.1ms | **-3.10%** | -16.57% | NO |
| `balanced_spec0` | `prefill` | `wo_ab` | 6w | 6.67% (262.1ms) | 5.56% (218.4ms) | 529.1ms | **-7.90%** | -21.37% | NO |
| `balanced_spec0` | `prefill` | `wo_ab` | 5w | 6.67% (262.1ms) | 5.34% (209.7ms) | 529.1ms | **-8.13%** | -21.59% | NO |
| `balanced_spec0` | `prefill` | `shexp_plus_wo_ab` | 6w | 19.61% (770.6ms) | 16.34% (642.2ms) | 529.1ms | **+2.88%** | -10.58% | NO |
| `balanced_spec0` | `prefill` | `shexp_plus_wo_ab` | 5w | 19.61% (770.6ms) | 15.69% (616.5ms) | 529.1ms | **+2.22%** | -11.24% | NO |
| `balanced_spec0` | `prefill` | `qkv_proj` | 6w | 15.52% (609.9ms) | 12.93% (508.3ms) | 529.1ms | **-0.53%** | -13.99% | NO |
| `balanced_spec0` | `prefill` | `qkv_proj` | 5w | 15.52% (609.9ms) | 12.42% (487.9ms) | 529.1ms | **-1.05%** | -14.51% | NO |
| `balanced_dspark5` | `prefill` | `shexp` | 6w | 12.64% (245.1ms) | 10.53% (204.3ms) | 529.1ms | **-16.75%** | -44.03% | NO |
| `balanced_dspark5` | `prefill` | `shexp` | 5w | 12.64% (245.1ms) | 10.11% (196.1ms) | 529.1ms | **-17.17%** | -44.45% | NO |
| `balanced_dspark5` | `prefill` | `wo_ab` | 6w | 6.99% (135.6ms) | 5.83% (113.0ms) | 529.1ms | **-21.46%** | -48.74% | NO |
| `balanced_dspark5` | `prefill` | `wo_ab` | 5w | 6.99% (135.6ms) | 5.59% (108.5ms) | 529.1ms | **-21.69%** | -48.97% | NO |
| `balanced_dspark5` | `prefill` | `shexp_plus_wo_ab` | 6w | 19.63% (380.7ms) | 16.36% (317.3ms) | 529.1ms | **-10.92%** | -38.20% | NO |
| `balanced_dspark5` | `prefill` | `shexp_plus_wo_ab` | 5w | 19.63% (380.7ms) | 15.70% (304.6ms) | 529.1ms | **-11.58%** | -38.86% | NO |
| `balanced_dspark5` | `prefill` | `qkv_proj` | 6w | 13.87% (269.0ms) | 11.56% (224.2ms) | 529.1ms | **-15.72%** | -43.00% | NO |
| `balanced_dspark5` | `prefill` | `qkv_proj` | 5w | 13.87% (269.0ms) | 11.10% (215.2ms) | 529.1ms | **-16.18%** | -43.47% | NO |

### Lossless Reference (`lossless_spec0`, 5-way excl. `r5`, informational)

| Phase | Projection | Exposed Share | Ideal Save | Comm FP16-opt (ms) | **Net Gain (FP16-opt)** | >=10%? |
|---|---|---:|---:|---:|---:|---|
| `decode` | `shexp` | 7.29% | 5.83% | 120.4ms | **+1.03%** | NO |
| `decode` | `wo_ab` | 17.36% | 13.89% | 120.4ms | **+9.08%** | NO |
| `decode` | `shexp_plus_wo_ab` | 24.65% | 19.72% | 120.4ms | **+14.91%** | YES |
| `decode` | `qkv_proj` | 14.87% | 11.90% | 120.4ms | **+7.09%** | NO |
| `prefill` | `shexp` | 10.91% | 8.73% | 529.1ms | **+1.89%** | NO |
| `prefill` | `wo_ab` | 22.35% | 17.88% | 529.1ms | **+11.04%** | YES |
| `prefill` | `shexp_plus_wo_ab` | 33.26% | 26.61% | 529.1ms | **+19.77%** | YES |
| `prefill` | `qkv_proj` | 17.20% | 13.76% | 529.1ms | **+6.92%** | NO |

*(Only `lossless_spec0` decode `wo_ab` approaches `+10%`, and only if `w=6` latency matches `w=4` with FP16 wire and zero dispatch overhead. On **Balanced** — both `spec0` and `spec5` DSpark — **every** single candidate falls well below `10%`, and prefill is **net negative** at `6.34 GB/s` P2P!)*

## 4. Recommended Path

- **Recommendation:** **`DEFER / NO-GO`** on EP6 dense row-lending (`#579`). Do **not** spend kernel/graph budget on 6-way dense duplication unless a **single-round fused 6-rank collective** with `<= 10 us` latency and `>= 20 GB/s` aggregate BW becomes available.
- **Better ROI targets:** Focus on single-rank/in-place kernel throughput and KV/attention efficiency (e.g., Muse `#580` DPAS, Vision Sprint) where zero cross-GPU barrier rounds are added.

## 5. Hygiene

- **Kernel fault check (`journalctl -k --after-cursor`, broad regex):** pre=`14`, post=`14`, **`PRE/POST DIFF=0`**.
- **`dmesg_fault_delta`:** `null` (`dmesg` restricted: Operation not permitted).
- **Stderr faults:** `0/6`; **orphans:** `0/6`; **local repo untouched:** `True`; **strict JSON (`allow_nan=False`):** `True`; **forbidden host path leaks:** `0`.
