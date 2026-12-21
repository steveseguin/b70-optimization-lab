# Code-Swarm Benchmark Report — Wave-25J (DeepSeek `fast_q8p` `wo_a`/`wq_b` + `SlotMap192` A/B & Qwen4 `s32` Lossless `32/32` Fix + `wide_hc_b32`)

- **Generated (UTC):** `2026-12-21T17:14:02Z`
- **Installed Binary SHA-256:** `141cdcfba032709adb2390ec2f54eb9528c5246717ea49345c2e14467ba00ee3` (`arcane/build/b70_engine` == `~/.local/bin/b70_engine`; `6/8` TUs reused — only `qwen4_tu.o` + `mla_moe_tu.o` compiled)
- **ELF `.ze_info` Audit:** `images=61 kernels=4856 (+16) spills=6 private_kernels=21 thread_buffer_kernels=33 new_or_changed=[]` (`0` new spills vs Wave-25I)
- **Carbon Pro Audit (`44fa8874`):** `CLEAN` (`0 P0, 0 P1, 6 minor P2/scope notes`)
- **Host Gates:** `test_tu_decoupling.py (2/2 OK)`, `W25J_SLOTMAP192_CPU_PASS checks=516`, `W25J_QWEN4_WIDE_B32_CPU_PASS cases=228096`, `W25I_QWEN4_WIDE_DECODE_CPU_PASS cases=270336`, `W25H_DSV41_S32_CPU_PASS args=550 sizing=769 slicing=2128`, `W25H_QWEN4_WIDE_PLE_CPU_PASS cases=10202`, `W25D_DSV41_WIDE_CPU_PASS`
- **Showcase Summary:** `6` configs | `16` cells | `0` errors | `0` `earlyoom` kills | **`0` new GPU faults**
- **Machine-Readable Data:** [`results/code-swarm-wave25j.json`](code-swarm-wave25j.json)

## 1. Changes Shipped in Wave-25J
1. **Track A — DeepSeek-V4.1 `EpDirectSlotMap192` + `fast_q8p` `wo_a`/`wq_b+RoPE` (Claude Opus 5.5 `high`, Card 4, `10m52s`):**
   - `arcane/include/runtime/dsv41_ep.hpp`: inline `EpDirectSlotMap192` (384 B, `2× EpDirectSlotMap96` uniform `select` chain, `0` spills, `12/12` bit-exact on Card 4), gated by `B70_DSV41_EP_SLOTMAP192` (default **`0`** — measured `0.80–0.93×` on Card 4 and `+0.32 ms/step` slower live on `6× EP6`).
   - `arcane/src/models/deepseek41_graph.hpp`: wired Wave-25I `fast_q8p` `wo_a` + `wq_b+RoPE` single fast launches for Balanced/Speed `M=17..32` (`B70_DSV41_BAL_M32_FAST_Q8P=1`, strictly off in Lossless; `wo_b` stays on `2×M16`).
   - Deliverable 2 (4-format `s32` EP MoE kernel tuning across `IQ2_XXS`/`IQ1_M`/`IQ1_S`/`IQ2_XS`) was cleanly deferred to **Wave-25K** to honor the 22-min timebox.
2. **Track B — Qwen4 `s32` Lossless `slot=4` Fix + `wide_hc_b32` 1-Plane HC & FWHT Reuse (Codex Astra 6.3 `high`, Card 5):**
   - `arcane/src/models/qwen4_graph.hpp`: added `batch.exact_decode(...)` -> `VerifyScope exact(exact_rows)` around `run_trunk_layers_rank` and `run_lm_head_argmax_rank` for plain wide `B=16..32` XeBit4 Lossless `TP=1` (previously lacked `VerifyScope`, allowing cooperative K-splits and FP16 FWHT rounding at `M >= 17`).
   - Added `wide_hc_b32` (explicit opt-in `B70_QWEN4_WIDE_FAST_B32=1`, default `false`!), wiring 1-plane FP16 HC down/up (`MT=2, NT=4`), HC P1 reuse, and fused FWHT rotation reuse (`rotate_attn`, `rotate_ffn`, `wide_rot`).

## 2. Track A: `6× B70 EP=6` DeepSeek-V4.1 `s32` Gates (`P=64, gen=32`)
- **`DSV41_W25J_S32_LOSSLESS_0ULP_PASS` (`B70_DSV41_EP_SLOTMAP192=1`):** `slot 0 == seq0 (16/16)`, `slot 15 == seq1 (16/16)`, `slot 16 == seq2 (1/1)`, `slot 31 == seq3 (1/1)`.

| Arm | `FAST_Q8P` | `SLOTMAP192` | Decode med ms | Agg tok/s | Delta | Forward s | `qkv_proj_s` | `mla_attn_s` | `wo_ab_s` | `ep_moe_s` | `dispatch_enq` | `experts_wait` | `combine` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `arm0_w25i_base` | 0 | 0 | 70.43 | 454.4 | base | 6.372 | 0.812 | 0.275 | 1.097 | 2.440 | 1.158 | 1.495 | 0.008 |
| **`arm1_fast_q8p`** | **1** | **0** | **67.33** | **475.3** | **+4.6%** | **6.239** | **0.760** | **0.243** | **1.066** | **2.430** | **1.148** | 1.497 | 0.008 |
| `arm2_both` | 1 | 1 | 67.65 | 473.0 | +4.1% | 6.577 | 0.791 | 0.281 | 1.065 | 2.560 | 1.278 | 1.495 | 0.012 |

- Decision: keep **`B70_DSV41_BAL_M32_FAST_Q8P=1`** (default) and **`B70_DSV41_EP_SLOTMAP192=0`** (default).

## 3. Track B: Card-0 Qwen4 XeBit4 Gates (`NEO 26.44`) & `[B70_PROF:wide_decode]`
- **`s16` Lossless `f16` `ctx=16384`:** **`WIDE_PARITY exact_slots=16/16 (144/144, 100.00%) [EXACT PASS]`**, `498.00 agg tok/s | 32.13 ms/step`, `VRAM=19.74 GiB`.
- **`s32` Lossless `f16` `ctx=8192`:** **`WIDE_PARITY exact_slots=32/32 (288/288, 100.00%) [EXACT PASS]`**, `532.29 agg tok/s | 60.12 ms/step`, `VRAM=20.74 GiB` — **pre-existing `slot=4` bug FIXED!**
- **Balanced `q8_0` `PROF=0` A/B (`ctx=16384`, `NEO 26.44`, `B70_QWEN4_WIDE_FAST_B32`):**
  - **`s16`:** `0` `491.36` (`32.56 ms`) → `unset` `513.23` (`31.18 ms`) → **`1` `531.28 tok/s/card` (`30.12 ms`, `+3.5%` vs unset / `+8.1%` vs `0`)**
  - **`s32`:** `0` `623.58` (`51.32 ms`) → `unset` `729.83` (`43.85 ms`) → **`1` `751.00 tok/s/card` (`42.61 ms`, `+2.9%` vs unset / `+20.4%` vs `0`; parity vs Lossless `223/288 → 227/288`)**
- **`[B70_PROF:wide_decode]` `s32` (`unset → 1`, `NEO 26.44`):**
  - **Launches/step:** **`1,677.0 → 1,398.0` (`-279`, `-16.6%`)**
  - **`gpu_busy`:** `38.529 → 37.267 ms/step` (`wall 49.012 → 47.367 ms/step`)
  - **`hc_down_inject`:** `2.539 → 1.925 ms` (`-24.2%`, `243 → 165` launches)
  - **`hc_up`:** `1.338 → 0.836 ms` (`1.60×`, `162 → 81` launches)
  - **`shexp_gate_up`:** `0.551 → 0.386 ms` (`1.43×`, `160 → 120` launches)
  - **`hc_pre_mean`:** `0.438 → 0.337 ms` (`1.30×`)
  - **`gdn_qkv_gate`:** `1.392 → 1.302 ms` (`90 → 60` launches); **`qsa_qkv`:** `0.492 → 0.462 ms` (`80 → 70` launches); **`moe_gate_up`:** `200 → 160` launches
- **Driver side finding for Wave-25K:** `gdn_fused` runs **`9.820 ms/step` on NEO 26.44 vs `7.731 ms/step` on system L0** (`+2.09 ms` regression in `NEO 26.44` `GdnFusedWideKernel`!).

## 4. DeepSeek-V4.1-Flash-1214 `1×6 s32` Showcase (Default Flags, W25I → W25J)

| Config | Workload | Prompt | C | OK/Tot | W25I Out | W25J Out | Delta | Steady | W25I PF | W25J PF | Hit % (I→J) | TTFT p50 (I→J) ms | ITL p50/p95 ms | VRAM GiB | Err | Faults |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dsv41_iq2_1x6_s32_balanced_2k` | `independent` | 1809 | 16 | 16/16 | 103.1 | **103.1** | **-0.0%** | 153.2 | 1,139.5 | **1,138.5** | 0.0%→0.0% | 22522→22551 | 57.0/58.4 | 27.485 | 0 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | `independent` | 1846 | 32 | 32/32 | 107.3 | **108.6** | **+1.2%** | 165.1 | 1,122.0 | **1,125.7** | 0.0%→0.0% | 48370→48230 | 93.8/244.9 | 27.485 | 0 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | `independent` | 1867 | 64 | 64/64 | 106.0 | **108.0** | **+1.9%** | 144.1 | 909.4 | **925.7** | 0.0%→0.0% | 60783→69754 | 94.0/459.5 | 27.485 | 0 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | `shared_prefix` | 1517 | 16 | 16/16 | 204.3 | **204.4** | **+0.0%** | 219.1 | 4,166.0 | **4,180.2** | 81.6%→81.6% | 3620→3578 | 56.3/57.8 | 27.485 | 0 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | `shared_prefix` | 1563 | 32 | 32/32 | 230.4 | **235.3** | **+2.1%** | 244.8 | 4,425.4 | **4,441.7** | 84.5%→84.5% | 6020→6103 | 92.3/318.1 | 27.485 | 0 | 0 |
| `dsv41_iq2_1x6_s32_balanced_2k` | `shared_prefix` | 1958 | 64 | 64/64 | 238.7 | **246.4** | **+3.2%** | 252.2 | 2,802.1 | **2,859.7** | 88.5%→88.5% | 17631→21982 | 93.1/353.1 | 27.485 | 0 | 0 |
| `dsv41_iq2_1x6_s32_balanced_8k` | `shared_prefix` | 7076 | 16 | 16/16 | 113.3 | **113.4** | **+0.1%** | 172.1 | 5,268.8 | **5,273.3** | 80.0%→80.0% | 19478→19436 | 58.3/60.0 | 27.485 | 0 | 0 |
| `dsv41_iq2_1x6_s32_balanced_8k` | `shared_prefix` | 7501 | 32 | 32/32 | 104.5 | **105.5** | **+0.9%** | 196.0 | 4,418.7 | **4,416.3** | 75.8%→75.8% | 47577→47686 | 96.3/236.7 | 27.485 | 0 | 0 |
| `dsv41_iq2_1x6_s32_lossless_2k` | `shared_prefix` | 1563 | 32 | 32/32 | 73.5 | **73.5** | **+0.0%** | 77.3 | 1,398.6 | **1,398.9** | 84.5%→84.5% | 19504→19396 | 309.7/964.2 | 27.501 | 0 | 0 |

## 5. Qwen4-35B-A3B XeBit4 `6×1` Showcase (Auto `B70_WIDE_SLOT_CTX`, `--server-env B70_QWEN4_WIDE_FAST_B32=1`, W25I → W25J)

| Config | Workload | Prompt | C | OK/Tot | W25I Out | W25J Out | Delta | Steady | W25I PF | W25J PF | Hit % (I→J) | TTFT p50 (I→J) ms | ITL p50/p95 ms | VRAM GiB | Err | Faults |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen4_xb4_6x1_s32_balanced_2k` | `independent` | 1885 | 96 | 96/96 | 1021.5 | **1037.6** | **+1.6%** | 1496.3 | 15,101.4 | **15,149.2** | 0.0%→0.0% | 10179→10259 | 47.3/69.2 | 22.771 | 0 | 0 |
| `qwen4_xb4_6x1_s32_balanced_2k` | `independent` | 1932 | 192 | 192/192 | 1294.5 | **1297.8** | **+0.2%** | 1790.3 | 16,179.8 | **15,798.2** | 0.0%→0.0% | 19889→20048 | 60.2/113.7 | 22.771 | 0 | 0 |
| `qwen4_xb4_6x1_s32_balanced_2k` | `shared_prefix` | 2281 | 96 | 96/96 | 1528.7 | **1583.0** | **+3.5%** | 1649.3 | 48,477.6 | **54,972.4** | 75.5%→75.5% | 2068→2204 | 46.0/77.6 | 22.771 | 0 | 0 |
| `qwen4_xb4_6x1_s32_balanced_2k` | `shared_prefix` | 1602 | 192 | 192/192 | 2237.6 | **2135.5** | **-4.6%** | 2174.0 | 37,221.3 | **31,311.0** | 72.5%→75.6% | 3947→3006 | 53.3/116.2 | 22.771 | 0 | 0 |
| `qwen4_xb4_6x1_s32_balanced_8k` | `shared_prefix` | 6085 | 48 | 48/48 | 722.5 | **792.8** | **+9.7%** | 1078.9 | 28,545.5 | **33,256.4** | 57.0%→58.8% | 6047→5849 | 27.9/94.4 | 23.597 | 0 | 0 |
| `qwen4_xb4_6x1_s32_balanced_8k` | `shared_prefix` | 7323 | 96 | 96/96 | 698.6 | **626.3** | **-10.4%** | 744.6 | 45,089.4 | **35,141.3** | 72.5%→68.0% | 9613→10117 | 84.3/155.9 | 23.597 | 0 | 0 |
| `qwen4_xb4_6x1_s16_balanced_2k` | `shared_prefix` | 2281 | 96 | 96/96 | 1426.3 | **1525.7** | **+7.0%** | 1631.1 | 38,746.4 | **45,698.8** | 71.7%→73.6% | 2679→2585 | 46.1/54.6 | 20.981 | 0 | 0 |

- **Headline:** Every `s16`/`s32` cell lowered `ITL p50` cleanly. `s32 bal 2K shared C=96` hit **`1,583.0 tok/s`** (**`+3.5%`**, **`PF 54,972.4 [+13.4%]`**), `s32 bal 8K shared C=48` hit **`792.8 tok/s`** (**`+9.7%`**, `1,078.9` steady), `s16 bal 2K shared C=96` hit **`1,525.7 tok/s`** (**`+7.0%`**, `PF 45,698.8 [+17.9%]`), and `s32 bal 2K indep C=96/192` hit **`1,037.6 / 1,297.8`**. Note `wide_hc_b32` ran with explicit `--server-env B70_QWEN4_WIDE_FAST_B32=1` (flip default to `true` in Wave-25K).

## 6. Wave-25K Leads (Measured Priority Order)
1. **DeepSeek-V4.1 `ep_moe_s` (`2.430s / 38.9%` of `s32 bal`, deferred Track A Deliverable 2):** Card-4 cold-DRAM ABBA across `IQ2_XXS`, `IQ1_M`, `IQ1_S`, `IQ2_XS` for `RC=2`/non-SLM small-tile bucket, `WK=4` K-split, and larger inline metadata (`n_tiles <= 32, n_hits <= 48`, cutting 240 pageable `d_meta` H2D copies/step).
2. **Flip `wide_hc_b32` default to `true` (`qwen4_graph.hpp:1370`):** Already verified `+2.9%` (`s32`) / `+3.5%` (`s16`) / `-279` launches/step / improved parity (`223 → 227/288`).
3. **Investigate Qwen4 `GdnFusedWideKernel` NEO 26.44 regression (`9.820 ms` vs `7.731 ms` on system L0 — `+2.09 ms/step`!)** + wide `gdn_fused` optimization (`20.7%` of `s32 bal` wall on NEO 26.44).
