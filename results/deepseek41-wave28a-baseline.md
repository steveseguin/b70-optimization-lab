# Wave-28A: DeepSeek-V4.1-Flash-1214 Ground-Truth Baseline & Profile Map (`arcane-v2.5-universal`)

- **Binary:** `arcane/build/b70_engine` SHA-256 `030b8306d924e8490d712b16f1dfafc10ac32baf1252253d71e11bffd6cba82f` (`arcane-v2.5-universal`, NEO `26.44.40734.8` + IGC `2.43.9`)
- **Model:** `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` `UD-IQ2_XXS` (`00001..00005`) + `--ple engram-MXFP8.gguf_file` + `dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` (`--spec 5`)
- **GPU Faults:** **`TOTAL_NEW_GPU_FAULTS=0`** across every run (`slots=1`, wide `1×6 s32`, flag A/B, and `4×` offload).

---

## 1. `slots=1` `6× B70 EP=6` Baseline (`ctx=16384`, `kv=f16`, `B70_HOST_CACHE_MB=0`, `PROF=0`)

| Mode | Code | Math | Prose | Mean | `P2048` | `P4096` | `P8192` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Lossless (`0-ULP`)** | `63.33` | `85.49` | `52.98` | **`67.27 tok/s`** | `329.3` (`6,219 ms`) | `389.3` (`10,523 ms`) | `443.8` (`18,459 ms`) |
| **Balanced (`FP16 KV`)** | `86.32` | `131.58` | `72.31` | **`96.74 tok/s`** | `1,363.6` (`1,502 ms`) | `1,441.0` (`2,843 ms`) | `1,666.2` (`4,917 ms`) |

## 2. Wide Continuous-Batch `1×6` Code-Swarm (`slots=32`, Balanced, `kv=f16`, `B70_HOST_CACHE_MB=256`, `27.486 GiB`/card)

| Workload | Prompt | `C` | Out tok/s | Steady tok/s | Prefill tok/s | Hit % | TTFT p50/p95 ms | ITL p50/p95 ms | Err/Faults |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `independent` | `1720` | `1` | `31.5` | `34.0` | `1,251.4` | `0.0%` | `1,374 / 1,520` | `26.4 / 26.7` | `0 / 0` |
| `independent` | `1779` | `8` | `95.4` | `157.5` | `1,201.7` | `0.0%` | `11,157 / 11,786` | `37.8 / 38.3` | `0 / 0` |
| `independent` | `1778` | `16` | `108.9` | `165.3` | `1,187.7` | `0.0%` | `21,931 / 23,868` | `54.4 / 56.0` | `0 / 0` |
| `independent` | `1811` | `32` | **`116.3`** | `179.0` | `1,167.8` | `0.0%` | `44,950 / 49,126` | `85.0 / 320.3` | `0 / 0` |
| `shared_prefix` | `1576` | `1` | `33.8` | `37.1` | `1,875.5` | `43.0%` | `841 / 1,341` | `26.3 / 26.5` | `0 / 0` |
| `shared_prefix` | `1805` | `8` | `142.7` | `158.9` | `3,006.4` | `67.4%` | `3,828 / 4,710` | `37.5 / 38.1` | `0 / 0` |
| `shared_prefix` | `1571` | `16` | `211.7` | `227.7` | `4,377.0` | `81.8%` | `3,570 / 5,517` | `54.0 / 55.4` | `0 / 0` |
| `shared_prefix` | `1423` | `32` | **`259.7`** | `269.9` | `4,279.4` | `83.7%` | `5,769 / 10,115` | `84.2 / 297.3` | `0 / 0` |

## 3. Clean `PROF=0` Existing EP6 Flag A/B (`slots=1`, `6× B70`)

| Flag | Mode | Canon Mean | `P4096` | Lossless Parity | Verdict |
| --- | --- | ---: | ---: | --- | --- |
| Default | Lossless | **`67.27`** | `389.3` | baseline | keep default |
| `B70_DSV41_TARGET_EP_GPU_ROUTE=1` | Lossless | `60.20` (`-10.5%`) | `390.9` (`+0.4%`) | `3/3` exact | **NO-GO** (raw GGUF path slower) |
| `B70_DSV41_EP6_PARALLEL_DISPATCH=1` | Lossless | `66.67` (`-0.9%`) | `398.9` (`+2.5%`) | `3/3` exact | keep default `0` |
| Default | Balanced | **`96.74`** | **`1,441.0`** | — | keep default |
| `B70_DSV41_EP6_PARALLEL_DISPATCH=1` | Balanced | `95.78` (`-1.0%`) | `1,440.6` (`0.0%`) | — | keep default `0` |

## 4. RAM-Safe `4×` Offload Spot-Check (`--embed-host --moe-host-gb 1`, Balanced, `123.10 GiB` VRAM, `FAULTS=0`)

- Boot: `14.27 s` (`70.9%–71.9%` Tier-0+probation hit rate, `~30%` Tier-2 `O_DIRECT` miss rate, `~20 GiB/rank` direct reads).
- `code`: **`16.72 tok/s`** (`ep_moe_s=5.97 s / 7.11 s` = `84.1%`); `P512`: **`99.47 tok/s`** (`ep_moe_s=4.90 s / 5.21 s` = `94.0%`).

## 5. Ranked Bottleneck Map (`B70_DSV41_BLOCK_PROFILE=1` + `B70_DSV41_EP_PROFILE=1`)

| Rank | Bucket | `wide s32` (73.80 s) | `slots=1` Bal `P4096` | `slots=1` Bal Dec | `slots=1` LL `P4096` | `slots=1` LL Dec | Root Cause Found in Source |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **1** | **`ep_moe_s`** | **`27.52 s` (`37.3%`)** | **`1.27 s` (`42.7%`)** | **`0.64 s` (`35.7%`)** | **`3.40 s` (`32.6%`)** | **`0.95 s` (`38.2%`)** | `xe2_dsv41_iquant_moe_dpas.hpp` uses **FP16 DPAS** only (zero INT8 XMX!) + CPU `router_d2h` (`2.17 s` wide) + host meta pack (`dispatch_enq=7.29 s` wide, `1.05 s` Bal `slots=1`). |
| **2** | **`wo_ab_s`** | **`10.43 s` (`14.1%`)** | `0.35 s` (`11.9%`) | **`0.39 s` (`22.2%`)** | **`2.25 s` (`21.6%`)** | **`0.46 s` (`18.6%`)** | `deepseek41_q8p_prefill_fast.hpp` & `deepseek41_unsloth_bal_*.hpp` use **FP16 DPAS** only (zero INT8 XMX!) on planar `GGML_Q8_0_P` weights. |
| **3** | **`mla_attn_s`** | **`10.17 s` (`13.8%`)** | **`0.43 s` (`14.6%`)** | `0.08 s` (`4.7%`) | `1.24 s` (`11.9%`) | `0.17 s` (`6.8%`) | `xe2_dsv41_mla_dpas.hpp` Q2P2 exact FP16-split DPAS (`H32_SPLIT_SLM`). |
| **4** | **`qkv_proj_s`** | **`7.40 s` (`10.0%`)** | `0.24 s` (`8.0%`) | `0.21 s` (`11.7%`) | `1.55 s` (`14.8%`) | `0.29 s` (`11.7%`) | FP16 DPAS on `Q8_0_P` (blocks 0..26) / `Q6_K` (blocks 27..39). |
| **5** | **`shexp_s`** | `5.27 s` (`7.1%`) | `0.20 s` (`6.6%`) | `0.14 s` (`8.0%`) | `1.11 s` (`10.7%`) | `0.23 s` (`9.2%`) | FP16 DPAS on `Q8_0_P` shared expert. |
| 6 | `hc_norm_s` | `4.32 s` (`5.9%`) | `0.17 s` (`5.8%`) | `0.13 s` (`7.5%`) | `0.16 s` (`1.6%`) | `0.16 s` (`6.5%`) | HC norm / residual. |
| 7 | `handoff_engram_s` | `3.91 s` (`5.3%`) | `0.14 s` (`4.6%`) | `0.04 s` (`2.5%`) | `0.42 s` (`4.0%`) | `0.06 s` (`2.3%`) | NVMe `engram-MXFP8` (`703.4 ms` wait across `2,095` wide handoffs). |
| 8 | `ddtree` (`slots=1` Bal code) | — | — | `47 trees, 7 branched, 0 branch_wins` | — | — | Code acceptance already high; branch wins matter mostly on prose. |

## 6. Key Architectural Discovery — Zero INT8 XMX DPAS in `deepseek41`!

Every `xmx::dpas` call across `xe2_dsv41_iquant_moe_dpas.hpp`, `xe2_iq12_moe_dpas_m8.hpp`, `xe2_iq3_moe_dpas_m8.hpp`, `deepseek41_q8p_prefill_fast.hpp`, `deepseek41_unsloth_bal_m32.hpp`, `deepseek41_unsloth_bal_m16.hpp`, and `deepseek41_unsloth_bal_decode.hpp` is **still FP16 DPAS**. On Intel Arc Pro B70 (`Xe2`), INT8 XMX DPAS provides **`2×` peak systolic throughput** — the exact lever that lifted Qwen4 `1×` prefill from `6K → 13.1K tok/s` (Waves `26K–26Z`). All targeted headers sit strictly inside **`mla_moe_tu.o`**.

- **Wave-28B (Next):** Track A (Opus 5.6 `high`, Card `4`, `mla_moe_tu.o` ONLY) — **INT8 XMX DPAS for `Q8_0_P` dense prefill & wide (`M >= 17`)** (`wo_ab_s` + `qkv_proj_s` + `shexp_s` = `31.2%` of wide s32, `26.5%` of `P4096` Bal; zero weight repacking!). Track B (Kimi K3.2 Flash `high`) — refresh the 5 stale Wave-8V assertions in `cli/test_b70.py`.
- **Wave-28C:** **INT8 XMX DPAS for grouped I-quant routed MoE (`ep_moe_s`: `37.3%–42.7%`!)**.
- **Open DeepSeek GitHub issues:** `#429` (`AD-IQ1_M` + `Q4_K` Engram), `#531` (DSpark width under skewed offload), `#576` (DFly2 B6 drafter), `#583` (cache-aware batching), `#586` (draw-informed tree ranking).
