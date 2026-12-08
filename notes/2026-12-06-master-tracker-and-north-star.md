# Arcane Master Tracker & North Star Roadmap (2026-12-06)

This is the single authoritative living checklist tracking our **North Star goals** and **every user request & suggestion made today**, prioritized so nothing is ever lost across waves or context compactions.

---

## North Star Goals
1. **One Genuine Unified Xe2 Inference Framework (`Arcane` / `build/arcane`):** Every supported architecture (`Qwen4`, `Inkling-2-Mini`, `Gemma4`, `Qwen3.5/3.8`, `Llama/Qwen2/3/Phi3`, future models) built on ONE shared kernel & runtime layer (`shared/` + `b70-engine/src/models/*`), ZERO legacy sub-runtime silos, `0` warnings, `0 B` spill/private/scratch, `ZERO_GPU_FAULTS`, pageable host RAM only.
2. **Peak `100%` Lossless Speed Across All 4 Qwen4-35B-A3B Variants (`1×`, `2×`, `4×` Intel Arc Pro B70):**
   - `XeBit4`: push `1×` (`300+` lossless / `330+` speed), `2×` (`380+`), `4×` (**`450–500+ tok/s`** lossless avg, `520+` maths) & `8K+ tok/s` P2048 prefill.
   - `GGUF UD-Q4_K_XL` (lossless BF16 PLE): push `1×` toward `240–260+ tok/s` lossless & `5K+ tok/s` prefill.
   - `Full Unquantized BF16 OBLITERATED (KL=0.000)`: push `4×` toward `320–350+ tok/s` lossless / `360+` speed & `7K+ tok/s` prefill.
   - `GSQ-RCO-IQ3_S`: add the 7 shared I-quant GPU kernels (`IQ1_M..IQ4_XS`) so `16.6 GB` Qwen4 runs natively on `1×` 16–32 GB Intel GPUs.
3. **100% Mode Honesty:** `--mode lossless` (default) is always bit-exact (`MTP=0 == MTP == DFlash-2 linear == DFlash-2 DDTree == P2P == Host`).

---

## Complete Inventory of Today's User Requests & Priority Queue

### A. Completed Today (Verified & Shipped)
| # | User Request | Status | Evidence / Commit |
|---|---|---|---|
| **1** | **Check whether PLE is lossless BF16 on NVMe & consolidate redundant PLEs** (zero deletions!) | **DONE** | Verified 10,000/10,000 bit-exact rows; consolidated all 4 Qwen4 variants (`XeBit4`, `UD-Q4_K_XL`, `GSQ-RCO-IQ3_S`, `OBLITERATED`) onto ONE canonical 39 GiB lossless `Qwen4-35B-A3B-ngram-BF16.gguf` on `/mnt/fast-ai` NVMe. Archived redundant copies safely to `/media/steve/extended-ssd`. Freed **+80 GiB** on NVMe (`18 -> 98 GiB` free). Added Safetensors `--ple <file.gguf>` + `ngram_bf16.gguf` auto-discovery (`45e2d587bf`). |
| **2** | **Audit `nxtlvlyt/b-line` (read-only, safety + claims) & add to reference repos list** | **DONE** | Clean read-only audit (`wave8g-bline-audit-report.md`); added to `suggestions/findings/sources.md` and `notes/2026-12-06-arcane-ideas-backlog-and-references.md`. |
| **3** | **Review Hugging Face & official model/drafter recommendations (fix Qwen3.5 -> Qwen4 drafter/template mistake)** | **DONE** | Fixed `shared/tokenizer.hpp` + `universal_server.py` to match official `chat_template.jinja` (`+40.5%` to `+49.6%` acceptance, `a1b4d822e3`). Audited HF: confirmed `RadixArk/Qwen4-35B-A3B-Dflash2` exact SHA-256 match with latest live drafter; tracking Apache-2.0 `dymoo/Qwen4-35B-A3B-DFlash2` on watchlist. |
| **4** | **Review all repos in our reference list & catalog all adoptable ideas** | **DONE** | Comprehensive read-only survey across `b-line`, `Xenithium`, `urakozz`, `XeStrata`, `arcangel`, `inferzero`, `otaliptus`, `GRIMOIRE`, `machx`, `c0ven`, `XeFP4` recorded in `notes/2026-12-06-repo-survey-and-wave8h-ideas.md` & `notes/2026-12-06-arcane-ideas-backlog-and-references.md`. |
| **5** | **Evaluate replacing SYCL with direct Level Zero calls** | **DONE (Evaluated)** | Live `B70_PROF=1` proved Arcane is `97.0%` GPU-busy (`58 µs/step` host overhead). Full rewrite away from SYCL rejected (multi-month risk for `~3%` ceiling); adopted targeted `L0FastApi` (direct L0 IPC/BCS/driver queries) + future optional `L0Module` `.zebin` loader (`Q4`) where surgical. |
| **6** | **Re-try direct GPU-to-GPU P2P for TP=2 / TP=4** | **DONE** | Shipped Wave-8K (`9b5d5ae825`): direct GPU P2P AllReduce (`B70_TP_P2P=1` default, `<0.1 ms` bitmask self-test, 0-ULP pairwise tree, `ZERO_GPU_FAULTS`). Lifted `2×` `+11.7%`, `4× XeBit4` `+17.0%`, `4× Full BF16` `+20.2%`! |
| **7** | **Audit all host GPU/compute drivers & re-test historical driver limits** | **DONE** | Full read-only stack audit + live testing of userspace `NEO 26.44.40734.8 + L0 1.36.0 + IGC 2.43.9` (`/mnt/fast-ai/neo-26.44`, zero `sudo`). Proved all 4 legacy `NEO 26.22` limits (IPC FD-reuse, shared-ctx 1:1 RAM mirror, L0 v2 adapter, ESIMD `WG<=8` lock cap) are FIXED in `26.44`. Shipped `l0_driver_at_least_neo_26_44()` auto-detection, `scripts/run_neo2644.sh`, and `notes/2026-12-06-driver-stack-and-historical-limits-audit.md` (Wave-8M). |

---

### B. Completed Wave-8M (Verified, Committed & Pushed)
| # | Item | Status | Verified Results |
|---|---|---|---|
| **M1** | **GGUF `UD-Q4_K_XL` fast ESIMD `Q5_K`/`Q6_K` `moe_down_reduce` + `Q6_K` `lm_head`/shortlist** (`shared/xe2_gguf_moe_fast.hpp` + raw `Q6_K` default) | **DONE** | `1× GGUF lossless` avg `202.6 →` **`215.79 tok/s` (`+6.5%`, code `235.1`, maths `247.6`)**, P2048 prefill `3,730 →` **`4,643 tok/s` (`+24.5%`!)**, `df2_lm_head` `2.31×` faster (`0.709 → 0.307 ms`), `lm_head` `-36%`, `moe_down` `190 → 40` launches/step. `100%` `MTP=0 == DFlash-2` exact. |
| **M2** | **DFlash-2 fused trunk** (`qwen4_dflash2.hpp`) | **DONE** | `100%` bit-exact (`max_err=0`), `87 → 62–67` launches, `4× df2_trunk` `0.831 → 0.771 ms`, `1×` `0.844 → 0.789 ms`, `0 B` spill at `128-GRF`. |
| **M3** | **NEO `>= 26.44.40734.8` auto-lift + `scripts/run_neo2644.sh`** | **DONE** | Zero manual env overrides: `4× XeBit4 lossless` warm code **`491.31 tok/s`** (`speed` avg `401.19`), `4× Full BF16 OBLITERATED` `316.12` lossless code / **`394.14` speed code (`323.86` avg)**, `0` non-inkling warnings, `9,548/9,548` non-inkling `.ze_info` `0 B` spill, `ZERO_NEW_GPU_FAULTS`. |

---

### C. Completed Wave-8N (Verified, Committed & Pushed — FIRST 500+ TOK/S 100% LOSSLESS!)
| ID | Task | Status | Verified Results |
|---|---|---|---|
| **N1** | **Fused `TpP2pReduce + hc_post_combine_and_norm`** (`shared/tp_p2p_hc_fused.hpp` -> `TpP2pHcCombineNorm2048Kernel<TP>` + `TpP2pHcCombine2048Kernel<TP>`) | **DONE** | `105/105` `memcmp`-exact (0-ULP), `0 B` spill at `128-GRF`; eliminated all 80 `hc_combine` launches/step + `d_partial` DRAM write & 4× re-read! Live `4× XeBit4 lossless` jumped `366.51 →` **`434.24 tok/s` avg (`+18.5%`, code `502.82`, maths `503.88`, prose `296.02`)**! Live A/B proved `1 WG/m` (`FUSED_ROW`) beats `1 WG/(m,s)` by `+60.5 tok/s` on real PCIe P2P (`434.2` vs `373.8`). |
| **N2** | **True Unified Framework Phase 1: Shared Fast DFlash-2 Attention (`shared/xe2_df2_attn.hpp`) + `inkling2/` Retirement Blueprint (`notes/2026-12-06-inkling2-unification-plan.md`)** | **DONE** | Parameterized for BOTH Qwen4 (`HQ=16/HKV=2/G=8`) AND Inkling-2-Mini drafter (`HQ=32/HKV=8/G=4`), `0 B` spill at `128-GRF`. Default `ATTN=1` is `100%` bitwise identical and cuts `df2_trunk` `0.771 →` **`0.648 ms/step`** (`-16.0%` vs W8M, `-22.0%` vs W8L); opt-in `ATTN=2` (`DK_SPLIT`) hits **`435.15 tok/s` avg / `505.41` maths**! `4× Full BF16` hits `319.9` lossless code / **`397.6` speed code**; `1× XeBit4 speed` **`318.19` avg**. `2,630/2,630` non-inkling `.ze_info` `0 B` spill, `5/5` lanes `PARITY=EXACT`, `ZERO_NEW_GPU_FAULTS`. |

---

### D. Completed Wave-8O (Verified, Committed & Pushed — ALL 4 QWEN4 VARIANTS LIVE + INKLING2 M1/M2a!)
| ID | Task | Status | Verified Results |
|---|---|---|---|
| **O1** | **True Unified Framework Phase 2 (`inkling2/` Retirement Milestones `M1` Parity Harness + `M2a` Shared `xe2_nvfp4.hpp`)** | **DONE** | `M1` (`b70-engine/tools/ink2_parity.cpp`): `426/426` tensors bit-identical (`0 ULP`, planted 1-ULP flip caught at exact tensor/index). `M2a` (`shared/xe2_nvfp4.hpp`, Codex `xhigh` audited & hardened): `68/68` `.ze_info` `0 B` spill/priv/scratch at `128-GRF`, `0` `-Wall -Wextra` warnings, **`100%` bit-identical (`0 ULP`)** across all 20 real `Inkling-2-Mini` NVFP4 layers (`71.1M` H, `142.3M` Y, `35.6M` C, cross-M & TP halves), **`1.48–2.39×` FASTER prefill** than Win #62 (`M=64`: `3,051 -> 1,277 µs`), `0.86–0.88×` decode (3 clear Wave-8P levers: lossless compressed scales, M=1 fused down-combine, M=6..8 SLM input staging). |
| **O2** | **7 Shared I-Quant GPU Kernels (`Q5`: `shared/xe2_iquant_gguf.hpp` -> `IQ1_M`, `IQ2_XXS/XS/S`, `IQ3_XXS/S`, `IQ4_XS` dense + MoE)** | **DONE** | Kimi `max` + Codex `xhigh` audited & hardened (`discard_events`-safe dedicated LUT upload queue, `size_t` overflow guards, strict-aliasing-free loads, unsupported embed guard, gate/up mismatch guard). `56/56` I-quant `.ze_info` `0 B` spill/priv/scratch (`2,686/2,686` non-inkling `0` register spills). **Live `Qwen4-35B-A3B-GSQ-RCO-IQ3_S` (`16.77 GiB` VRAM w/ DFlash-2 + lossless BF16 PLE):** `MTP=0 == MTP=2 == DFlash-2` **100% EXACT parity**, **`152.31 tok/s` lossless avg** (`169.7` code, `167.3` maths, `119.9` prose), **`164.47 tok/s` speed avg** (`188.9` maths), P2048 `427.9 tok/s`. Regressions: `4× XeBit4 P2P lossless` **`434.50 tok/s` avg (`502.2` code, `503.4` maths, `297.9` prose)**, `1× GGUF UD-Q4_K_XL lossless` **`215.08 tok/s` avg**, `ZERO_NEW_GPU_FAULTS`. |
| **BG1** | **Tier-1 Small Canary Trio Staged on USB SSD (`/media/steve/extended-ssd/llm-models/canary-bench/`, ~10.5 GB) & Smoke-Tested on Card 0** | **STAGED & DIAGNOSED** | `Qwen3.5-4B-Q4_K_M` (`2.92 GiB`) **PASS out of the box** (`17*23=391`); `MiniCPM5-2B-Q4_K_M` (`1.81 GiB`, `146.8 tok/s`) surfaced a quick shared tokenizer/chat-template/`muP` gap; `Nemotron-3.5-Bolt-E4B-Q4_K_M` (`5.8 GB`) confirmed Gemma-4 E4B PLE/shared-KV path (unlocks 3 trending models when added to `gemma4_graph.hpp`). |

---

### E. Completed Wave-8P (Verified, Committed & Pushed — ALL INKLING2 SHARED KERNELS DONE + IGC 2.43.9 PROMOTED!)
| ID | Task | Status | Verified Results |
|---|---|---|---|
| **P1a** | **True Unified Framework Phase 3: Inkling2 `M2b` (`shared/xe2_swa_relpe.hpp`) + `M2c` (`shared/xe2_depth_mix.hpp`)** | **DONE** | Opus `xhigh` + Codex `xhigh` audited & hardened: `74/74` `b70::swa_relpe` + `238/238` `b70::depth_mix` = **`312/312` `.ze_info` `0 B` spill/priv/scratch**, `0` warnings, `0 ULP` across **`8.85 billion`** words vs Win #62; **beats Win #62 almost everywhere** (`prep+window attn` `5–7%` faster, `full attn` `8–29%` faster dec / up to `3×` pref, `conv+res` `12–26%` faster, `mix+norm` `12–13%` dec / `2.0–2.4×` pref). Directly unblocks **`M3` (`b70-engine/src/models/inkling2_graph.hpp`)**! |
| **P1b** | **Inkling2 `M2a` Decode Parity Rocket (`shared/xe2_nvfp4.hpp` `COMPACT` lossless scales + fused `M=1` down)** | **DONE** | Kimi `max` + Codex `xhigh` audited & hardened (`P0` top-8 bounds check + `12-step` tail residual fix + repeated-expert leader + overlap & rollback guards): `100/100` `.ze_info` `0 B` spill, `0 ULP` across all 20 real `p0–19` layers & cross-M `1..64` vs `300`; lifted decode `0.85–0.88× ->` **`0.94–0.96×` Win #62** (`M=1`: `86.5 -> 76.4 µs`, `M=6/7/8`: `274/312/333 µs`), prefill **`1.51–2.49×` faster** than Win #62! |
| **O3** | **`ocloc 26.44.40734.8 + IGC 2.43.9` Full AOT A/B & Auto-Detection in `scripts/build.sh`** | **DONE** | `-16 MiB` binary (`342 -> 326 MiB`), `2,672/2,672` non-inkling `.ze_info` **`0` spills**, `HOST_NEO2622_COMPAT_OK`, `FAULTS_DELTA=0`, `100%` bit-exact hashes across all 4 lanes: `1× XeBit4` `+1.0%` (`264.64`, code `315.6`), `1× GGUF UD-Q4_K_XL` `+1.9%` (`217.57`, maths `249.5`), `1× GSQ-RCO-IQ3_S` `+3.0%` (`154.65`, code `172.9`), `4× XeBit4 P2P` `431.11` under load. Auto-enabled in `scripts/build.sh` (without touching `obj_is_fresh` so PR `#144` stays conflict-free!). |

---

### F. Completed Wave-8Q (Verified, Committed & Pushed — NATIVE `inkling2_graph.hpp` BEATS WIN #62 + `#131`/`#134`/`#129` AUDIT WINS!)
| ID | Task | Status | Verified Results |
|---|---|---|---|
| **Q1a** | **True Unified Framework Phase 4 (`M3` + `M3b`: Clean-Room Native `b70-engine/src/models/inkling2_graph.hpp` + `shared/xe2_inkling_ops.hpp` — 1-Card Prefill + `M=1` Decode Greedy on `shared/`!)** | **DONE** | Codex `high` on Card 5 (`429/429` `.ze_info` kernels `128 GRF`, `SG16`, `0 B` spill/priv/scratch, `0` warnings, `0` GPU faults, `10.22 GiB` free VRAM): **0 ULP across ALL M3 gates A–E** (`s5` `426/426`, `p300` `426/426`, Haiku `64×200,058`, Code `128×200,058`, Long `3127+16` single & 512-chunk), **BEATS frozen Mega-Win #62 on ALL 3 workloads in fresh ABBA**: M=1 decode **`104.36`** vs `100.67 tok/s` (**`1.037×`**), p300 **`1,446.78`** vs `984.70 tok/s` (**`1.469×`**), p3127 **`1,843.12`** vs `1,827.00 tok/s` (**`1.009×`**)! |
| **Q1b** | **Audit `#131` (`TP=2` GGUF `FF_local=256` Fast ESIMD `Q5_K`/`Q6_K` MoE Down) + Audit `#134` (0-VRAM DFlash-2 Long-Prefill Skip) + Audit `#129` (Tighter Grouped-MoE XMX Tile Bound)** | **DONE** | Codex `xhigh` audited (`0` P0, P2 closed via `df2_valid_from_pos` aborted-prefill guard; `1,588/1,588` non-inkling `.ze_info` `0` spills, `0` non-inkling warnings, `ZERO_NEW_GPU_FAULTS`): **`#131`** (`shared/xe2_gguf_moe_fast.hpp` `NB=1/2` with `EP>=2` guard) hits `549.6 GB/s` cold DRAM on `Q6_K FF=256 M=8` (`2.04×` scalar), keeps `622.5 GB/s` on `FF=512` (`0%` regression), and lifts live **`2× GGUF UD-Q4_K_XL lossless`** **`+7.2%` to `+13.5%` (`259.13–260.20 tok/s`, `PARITY=EXACT`)**; **`#134`** (`model_graph.hpp`/`engine.hpp`/`qwen4_graph.hpp`) cuts `P9018` `df2_inject` **`4.13×`** (`4.181 -> 1.012 ms`, `-21.8 ms` wall, **0 B extra VRAM**, `100%` bit-exact output & identical acceptance); **`#129`** (`shared/xe2_gemv.hpp`) removes up to 32 empty WGs (`+3.6%` at M=256). |

---

### G. Completed Wave-8R (Verified, Codex `xhigh` Audited, Committed & Pushed — NATIVE INKLING2 `M2d + M4` DFLASH-2 + `IQ3_S` XMX PREFILL `1.85×`!)
| ID | Task | Status | Verified Results |
|---|---|---|---|
| **R1a** | **True Unified Framework Phase 5 (`M2d` + `M4`: Clean-Room Native `b70-engine/src/models/inkling2_dflash2.hpp` + `inkling2_graph.hpp` + `shared/xe2_inkling_ops.hpp` — DFlash-2 Drafter on `shared/xe2_df2_attn.hpp`!)** | **DONE** | Opus `xhigh` + Codex `xhigh` audited & hardened (`P0` 16-bit `RowsJob`/`CompactJob` row-count overflow on 200,064-row full-vocab shortlist fixed + 4 P1s + 4 P2s; `0`-line diff on `shared/xe2_df2_attn.hpp` & `inkling2/`): **0 ULP across ALL gates** (`s5`/`p300` 426/426, `Haiku 64`, `Code 128`, `Long 3127+32`, teacher-forced `M=2..8` 63/63, post-Codex full 200K vocab `187.9 tok/s` `EXACT_MATCH`, shortlist **`194.0 tok/s` `EXACT_MATCH`**, plain `M=1` **`105.2–105.6 tok/s`** `[+4.5% vs Win #62]`, prefill w/ DFlash-2 context inject `1.41×` faster on 39 tok & `1.017×` faster on 3127 tok), **higher acceptance than Win #62 on ALL 4 workloads** (`Haiku 3.53/3.10`, `Code128 4.56/4.43`, `Code256 4.75/4.60`, `Long 2.76/2.44`; `0.82–0.90×` Win #62 DF2 speed with 3 clear `M4b` levers), `10/10` `ink_df2` + `7/7` `df2_attn` + `118/118` `inkling_ops` + `49/49` `nvfp4` + `74/74` `swa_relpe` `0 B` spill, `0` warnings, `0` Card-5 GPU faults! |
| **R1b** | **`GSQ-RCO-IQ3_S` XMX DPAS MoE Prefill (`5.50×` kernel / `+84.9%` live P2048!) + Fast `M=1` Down (`shared/xe2_iquant_gguf.hpp` + `shared/xe2_gemv.hpp`)** | **DONE** | Kimi `max` + Codex `xhigh` audited & hardened (`0` P0; P1/P2 fixed: `M >= 64` threshold avoids `M=32` dip, `float4` 16B alignment guard, `size_t` launch bounds, `exp_hi - exp_lo <= 512` span guard, exact scratch sizing, mixed exact fallback, `#129` comment typo): `62/62` `.ze_info` `0 B` spill, `0` non-inkling spills in unified `326 MiB` IGC 2.43.9 `build/b70_engine`, `0` warnings, AVX-512F + scalar `test_shared_cpu -Werror` PASS, `ZERO_NEW_GPU_FAULTS`. Cold-DRAM Card 4: `M=1` down `-12.5%` (`19.12 -> 16.72 µs`), XMX grouped MoE `M=64` `1.16×`, `M=256` `3.91×`, `M=512` **`5.50×` (`6.60 TFLOP/s`)**, `LOSSLESS_0_ULP` `M=1..8`. Live `1× Qwen4-35B-A3B-GSQ-RCO-IQ3_S` (`16.77 GiB`): **P2048 `427.9 -> 791.2 tok/s` (`+84.9%`, `1.85×`)**, lossless 3-prompt avg **`156.01 tok/s`** (`192.3` maths), `MTP=0 == MTP=2 == DFlash-2` **`EXACT_100PCT`**! Zero regression on `2× GGUF` (`285.52 tok/s` avg, `380.9` maths) and `4× XeBit4 P2P` (`537.0` maths). |

---

### H. Completed Wave-8S (Verified, Codex `xhigh` Audited, Committed & Pushed — `K1` `+2.4%` LIVE `2×` GGUF, `R3 --ple-vram` `+50.6%` COLD P2048 AT 0-ULP, & `500/500` 0-SPILL `M4b`!)
| ID | Task | Status | Verified Results |
|---|---|---|---|
| **S1a** | **True Unified Framework Phase 6 (`M4b`: Packed 4-Bit Q4 DFlash-2 Drafter + `xe2_nvfp4.hpp` `M=2..8` Tuning + Eliminate Last 2 `xe2_depth_mix.hpp` Spills)** | **DONE** | Kimi `max` + Codex `xhigh` audited & hardened (`0` P0; P1 `GuListK` always writes `H` when non-null + 3 P2s fixed): **`500/500` native Inkling2 `.ze_info` kernels `0` failing (`0 B` spill/priv/scratch, `depth_mix` 238/238)**, `0` warnings, `0` Card-5 GPU faults, **0 ULP across ALL gates** (`s5`/`p300` 426/426, `63/63` teacher-forced rows, `FULL_VOCAB_PARITY_PASS`, `POSTCODEX_M4B_Q4` & `INK_DF2_Q8=1` `EXACT_MATCH`). Lifted `Code 128` `192.1 ->` **`207.1 tok/s` (`+7.8%`, `0.919×` Win #62, `5.12` vs `4.43` tok/check)**, `Code 256` `199.9 ->` **`205.0 tok/s`**, Q4 drafting `43 -> 26–29 ms`, `19.93 GiB` VRAM (`-150 MiB`). |
| **S1b** | **Audit `#135 K1` (Parallel 8-Lane `Q5_K`/`Q6_K` ESIMD MoE-Down Epilogue in `shared/xe2_gguf_moe_fast.hpp`) + `R3` Opt-In `--ple-vram` (`B70_PLE_VRAM=1|partial` in `qwen4_graph.hpp` + `b70_engine.cpp`)** | **DONE** | Opus `xhigh` + Codex `xhigh` audited & hardened (`0` P0; K1 passed 100% clean; all 3 R3 P1s + P2s fixed; PR `#156` untouched): **`#135 K1`** delivers `+40.0%` (`Q6_K FF=256 M=1`), `+50.0%` (`Q5_K FF=256 M=1`), `+20.5–29.8%` (`FF=512 M=1`), `+6.2–19.4%` (`M=6/8`) cold DRAM on Card 4 (`0 ULP` across 4.27M outputs, `35%` smaller code), lifting live **`2× GGUF UD-Q4_K_XL lossless`** `285.52 ->` **`292.31 tok/s` avg (`+2.4%`, `389.5` maths!)** & `1× GGUF` **`217.80 tok/s` (`296.3` maths, `PARITY=EXACT`)**! **`R3 --ple-vram`** shards all `16/16` BF16 PLE heads across `4× B70` (`9.54 GiB/card`, `14.5+ GiB/card` still free, zero `malloc_host`/`mlock`, graceful `1×` fallback), slashing cold diverse **`P2048` prefill `572.5 -> 380.2 ms` (`3,577 -> 5,386 tok/s`, `+50.6%` faster!!)**, warm decode `408.9 ->` **`410.40 tok/s`** (`537.5` maths), **`768/768` tokens `EXACT_100PCT`** vs NVMe, `0` non-inkling spills in unified `326 MiB` IGC 2.43.9 `build/b70_engine`, `TOTAL_NEW_GPU_FAULTS=0`! |

---

### I. Completed Wave-8T (Verified, Codex `xhigh` Audited, Committed & Pushed — NATIVE INKLING2 `M5` TP=1/2/4 0-ULP + DENSE `IQ3_S`/`IQ4_XS` XMX PREFILL!)
| ID | Task | Status | Verified Results |
|---|---|---|---|
| **T1a** | **True Unified Framework Phase 7 (`M5`: Native Inkling-2-Mini Multi-GPU TP=1 / TP=2 / TP=4 in `inkling2_graph.hpp` + `shared/xe2_inkling_ops.hpp`)** | **DONE** | Opus `xhigh` + Codex `xhigh` audited & hardened (all 5 P0 + 4 P1 + 3 P2 fixed: late-worker epoch capture, multi-rank host-buffer drain-all guards, L0 event `resync()`, NaN-safe argmax + `0` all-NaN across TP=1/2/4, NaN-safe distinct `0..127` `ExpertRoute` + `SplitGate`/`SplitDown` bounds clamp, `extract_l0_imm_cl` check + host-waited SYCL fallback, 4 KiB `PageAlignedBuffer` staging, `dump_head` + DFlash rejection, post-commit delivery failure marking): **`508/508` `.ze_info` kernels `0` failing (`0 B` spill/priv/scratch, `128-GRF`, `SG16`)**, `0` warnings, `TOTAL_NEW_GPU_FAULTS=0` across all 6 cards! **0-ULP bit-exact** across **TP=1 (Card 5), TP=2 (Cards 4–5), AND TP=4 (Cards 0–3)**: `s5` `426/426` (default & `INK_TP_MOE=1`), `p300` `426/426`, `rows M=2..8` `63/63` `bad=0`, `Haiku 64`, `Code 128`, `Long 3127+32` plain & DFlash-2 (`5.12` tok/check); TP=1 `104.9` plain / `207.0` DF2; TP=4 `110.17` plain / `216.43` DF2; TP=2 ABBA `0.71–0.88×` Win #62 (direct GPU P2P + head-split TP speed pass queued for `M8`!). |
| **T1b** | **Dense `IQ3_S` / `IQ4_XS` XMX DPAS Prefill (`shared/xe2_gemv.hpp`, `IQuantXmxGemmKernel<WType, 2, 8>`)** | **DONE** | Kimi `max` + Codex `xhigh` audited & hardened (`0` P0; P1/P2 fixed: convergent subgroup-uniform `scale_eff` + per-element nonfinite propagation `58/58` PASS on Card 3, `allow_fp16` propagated, `size_t` launch/Mpad guards): cold DRAM Card 3 **`13.39×`** `IQ3_S` (`12.48 TFLOP/s`) & **`10.30×`** hot `IQ4_XS` (`16.54 TFLOP/s`, `M=512`), `0` non-inkling spills in unified `326 MiB` IGC 2.43.9 `build/b70_engine`, `0` warnings, `TOTAL_NEW_GPU_FAULTS=0`. Live **`1× Qwen4-35B-A3B-GSQ-RCO-IQ3_S` lossless (`16.77 GiB`)**: **P2048 `791.2 -> 901.8 tok/s` (`+14.0%`, `2.11×` vs Wave-8O!)**, 3-prompt lossless avg **`162.61 tok/s`** (`170.7` maths), `PARITY_CODE_128` & `PARITY_P2048_8` (`MTP=0 == MTP=2 == DFlash-2`) **`EXACT_100PCT`**! Census revealed 13 remaining scalar MoE layers (`IQ3_XXS`/`IQ2_XXS`/`IQ2_S`/`IQ2_XS`/`IQ1_M`) -> directly targeted in Wave-8U! |

---

### J. Completed Wave-8U (Verified, Codex `xhigh` Audited, Committed & Pushed — `M6` WIDE `B<=32` 0-ULP + `1× GSQ-RCO-IQ3_S` P2048 `2,450 tok/s` [`5.73×` vs W8O]!)
| ID | Task | Status | Verified Results |
|---|---|---|---|
| **U1a** | **True Unified Framework Phase 8 (`M6`: Native Inkling-2-Mini Wide `B <= 32` + Ring9 Admission in `b70-engine/src/models/inkling2_wide.hpp` + `shared/xe2_swa_relpe.hpp`)** | **DONE (Standalone Harness Gate)** | Opus `xhigh` + Codex `xhigh` audited & hardened (all 2 P0 + 5 P1 + 2 P2 fixed: snapshotted `slots` in `decode_wide`, `q.is_in_order()` in `launch_wide_attn_full`, `from && to && nb <= 0` race fix, typed `staged_rows`/`rows_dev` + live-row upload, drain-on-failure in `upload`/`download`/`init()`, `prefill_seq` length-before-scan, overflow-safe state/window & both-view cache-copy bounds; `0` `inkling2/` includes/diff, `inkling2_graph.hpp` untouched): **`545/545` `.ze_info` kernels `0` failing (`0 B` spill/priv/scratch, `128-GRF`, `SG16`)**, `0` source warnings, `TOTAL_NEW_GPU_FAULTS=0`. **0-ULP bit-exact (`IDENTICAL`)** on Card 5 across 3,531 rows (`W=1..32` + Ring9 wrap past `1,024` & `1,152` to `pos=2,023`, 492 rows past 1,152) and 2,746 rows vs Win #62 (`W=1`: `102.7` vs `98.8` [`1.04×`], `W=4..8`: `0.95–0.96×`, `W=32`: `427.9` vs `624.1` [`0.69×`]). *(Not yet wired into `b70_engine.cpp` — directly wired in Wave-8V!)* |
| **U1b** | **Remaining 5 Grouped-MoE I-Quant XMX DPAS Prefill Formats (`IQ3_XXS`, `IQ2_S`, `IQ2_XXS`, `IQ2_XS`, `IQ1_M` in `shared/xe2_iquant_gguf.hpp` + `shared/xe2_gemv.hpp`)** | **DONE (Live `build/arcane` Verified)** | Kimi `max` + Codex `xhigh` audited & hardened (all 5 tile decoders verified bit-for-bit; fixed `n_exp_total` + `q.is_in_order()` guards, per-projection `exact_fp32` mixed-format dispatch, `size_t` overflow/launch bounds & `N-n0>=16`, direct XMX `K%256==0`/`m_tile` checks, strict-aliasing-safe `sycl::float4::load/store`, branchless nonfinite scale): Card-3 cold DRAM **`15.13×`** `IQ3_XXS`, **`16.26×`** `IQ2_XXS`, **`12.67×`** `IQ2_XS`, **`9.65×`** `IQ1_M`, **`9.22×`** `IQ2_S` (`10/10` new `.ze_info` `0 B` spill, `RESULT PASS failures=0`, `LOSSLESS 0-ULP PASS` `M=1..64`, AVX-512F + scalar CPU pass). Unified 327 MiB `build/b70_engine`: `0` non-inkling warnings, `0` non-inkling spills, `TOTAL_NEW_GPU_FAULTS=0`. **Live `build/arcane` `1× Qwen4-35B-A3B-GSQ-RCO-IQ3_S` lossless (Card 0):** **P2048 jumped `901.8 -> 2,450.0 tok/s` (`835.9 ms`, `+171.7%` / `2.72×` vs W8T, `5.73×` vs W8O!!)**, 3-prompt lossless avg **`163.57 tok/s`**, `MTP=0 == MTP=2 == DFlash-2` **`EXACT_100PCT`** on Code 128 and P2048! *(Closes out `IQ3_S` prefill track cleanly!)* |

---

### K. Active Priority Queue (Wave-8V NEXT — REAL `build/arcane` INKLING2 CUTOVER & PR TRIAGE!)

#### P0 — PR Backlog Triage & Merge (RIGHT NOW, Before Wave-8V Edits `inkling2_graph.hpp` / `b70_engine.cpp`)
- Merge high-value clean PRs: **`#159`** (broken README quick-start installer P0), **`#164` & `#163`** (`inkling2_graph.hpp` prefill tap-skip & full `INK_SPEC_COST` validation), **`#142`** (`--ple` weight-overwrite guard), **`#146`** (`EINTR` read retry), **`#156`** (`pair_bytes` profiler), **`#127` / `#141`** (fixes red CI `#140`), **`#157` / `#158` / `#161` / `#162`** (CLI + LocalMaxxing `#160` metadata fix), and review **`#144`** (`build.sh` AOT cache stamp).

#### P1 — Wave-8V (NEXT — BOTH Tracks Dedicated to Finishing the Real Inkling-2-Mini Cutover!)
| ID | Task | Status | Why / Impact |
|---|---|---|---|
| **V1a** | **Real `build/arcane` Cutover (`b70_engine.cpp` wiring for native `Inkling2Graph` + `Inkling2WideGraph`, `--inkling2-legacy` fallback) + Direct GPU P2P Expert-Sharded TP=2/4** | **NEXT (Opus `xhigh`, Cards 4–5)** | Actually migrates `build/arcane --model Inkling-2-Mini...` off the legacy `inkling2_single_tu.o`/`inkling2_wide_tu.o` silos onto the unified native engine AND replaces 19 GiB/card host-staged TP replication with direct GPU P2P (`zeMemOpenIpcHandle`, pairwise tree) to match/beat Win #62 TP2/TP4 (~9 GiB/card)! |
| **V1b** | **Close Wide `W=16..32` (`428 -> 624+ tok/s`) & `1× DF2` (`0.92× -> >=1.00×`) Speed Gaps (`M6b`/`M8` prep)** | **NEXT (Kimi `max`, Card 3)** | Single-pass 32-user projections, one-pass 32-user Q6_K output head, wide tail experts (`p20..23`), and 1–4 user/expert NVFP4 tuning so native Inkling2 passes **`M8` (`<= 1%` vs Win #62)** and lets us **DELETE** the 5.6 MB / 7,100-kernel legacy `inkling2` TUs (`M9`)! |
| **V2** | **`M7` (Native Vision `mmproj` + KV cache/snapshot) -> `M8` Full ABBA Speed Gate -> `M9` Deletion of `inkling2_single_tu.cpp`, `inkling2_wide_tu.cpp`, `B70_NO_INKLING`** | **QUEUED** | Cuts unified AOT link time by ~3× and completes North Star Pillar #1 (One Genuine Unified Xe2 Framework). |
| **O4** | **Official Qwen4 NVFP4 QAT KV (`Q1`) + Remaining `M4c` (`M=2..8` NVFP4/dense to clear `>=1.00×` Win #62 DF2 on all 4 workloads)** | **QUEUED** | 4× context capacity (512K–1M on `1× B70`) + final `M8` speed gate polish. |
| **O5** | **Remaining Kernel Micro-Levers:** `hc_down_inject` / `hc_up` fusion (`K8`), planar-repacked GGUF MoE (`K3` v2), `Q8_K4` / single-launch FlashDecoding (`K5`), opt-in 16-bit GDN state (`K6`), 16-tok prompt lookup (`Q3`). | **QUEUED** | Pushes every remaining decode & long-ctx bottleneck. |

#### P2 — Wave-8Q (Serving, Multi-Turn UX & Build Speed)
| ID | Task | Why / Impact |
|---|---|---|
| **S1** | **Multi-Request Batched DFlash-2 + Shared-Prompt Prefill** + medium-batch `M=9..31` ESIMD bucket (`K7`) | Massive multi-user concurrency with DFlash-2 active. |
| **S2** | **Live Multi-Turn State Continuation + Post-EOS Rollback** + Production Server Polish (`S3`: official Qwen4 sampling defaults, thinking budget, loop guard, SSE `timings`) | Near-zero multi-turn TTFT & best coding-agent UX. |
| **Q4** | **Split `b70_engine_main.cpp` into 3–4 TUs** (accelerated once `inkling2` TUs retire at `M9`!) | Cuts full AOT link to ~2–3 min across EPYC cores. |
| **Q2** | **Monitor `dymoo/Qwen4-35B-A3B-DFlash2`** | Apache-2.0 post-PLE Layer-1 drafter once weights upload. |

#### P3 — Low-Priority Background Track (Opportunistic on Spare CPU / Network, USB SSD Only)
| ID | Task | Why / Impact |
|---|---|---|
| **BG1b** | **Fix Tier-1 Canary Findings:** `MiniCPM5-2B` tokenizer/template/`muP` check + `gemma4_graph.hpp` E4B PLE/shared-KV support (`Gemma-4-E4B`, `Nemotron-3.5-Bolt-E4B`, `CellGemma-E4B`) | Fast shared-framework wins unlocking 4 popular `<= 16 GB` models. |
| **BG2** | **Tier-2 Broad-Support & Cross-Pollination Models (`<= 16 GB` Intel GPUs):** `openai/gpt-oss-20b` (`MXFP4`, `H=2880`, `HD=64`, sinks), `prism-ml/Ternary-Bonsai-2.5-27B` (`PTQ1_0` ternary + MTP on existing `qwen35_graph`), `MiniCPM5-15B-A2.5B` (`top_k=16, gqa=16`), `LFM3-1.7B` (`NVFP4` + conv/SWA) | Hardens shared quant/attention/MoE primitives for 12–16 GB Arc users + harvest read-only third-party Intel Xe optimization ideas that feed back into Qwen4 & all Arcane models. |

---

### F. GitHub PRs & 105-Item Arcane Source Audit Backlog (`#124–#164`, Index `#139`, Issue `#160`)

#### Open PRs (Actively Triaging & Merging Clean Wins Before Wave-8V!)
| PR | Files | Summary & Triage Status |
|---|---|---|
| **#159** | `scripts/install-b70.sh`, `cli/test_b70_installer.py`, CI | **P0 User Bug — MERGE NOW:** Quick-start `curl \| bash` installer omitted `b70_cli/tokenizer.py`, breaking fresh installs. |
| **#164** | `b70-engine/src/models/inkling2_graph.hpp` | **High-Value Win (`#134 D20`) — MERGE BEFORE W8V:** Skips 4 DFlash target tap copies for wholly discarded prefill chunks (`72 -> 20` launches, `-234 MiB` dead writes at P9018). |
| **#163** | `inkling2_graph.hpp`, `inkling2_spec_cost.hpp`, test | **MERGE BEFORE W8V:** Validates full `INK_SPEC_COST` override (rejects trailing garbage/commas/>8 entries before allocation). |
| **#161 / #162** | `universal_server.py`, `bench_qwen4_localmaxxing.py`, tests | **Fixes Issue `#160`:** Separates native draft mode/depth in `/health` and prevents DFlash-2 runs from being emitted with `--mtp 7` LocalMaxxing command snippets. |
| **#157 / #158** | `cli/b70_cli/catalog.py`, `cli/b70_cli/main.py`, test | Fixes v1.1 GGUF timings in `b70 list` (`#157`) and rejects ignored `--tarball`/`--force` flags on `b70 pull` (`#158`). |
| **#144** | `scripts/build.sh`, `scripts/aot-cache-key.py`, test | Replaces 4-level mtime check in `B70_REUSE_OBJ=1` with real dep/flag/object content stamp (check `B70_AOT_TOOLCHAIN_MANIFEST` default before merging). |
| **#142** | `shared/gguf.hpp`, `shared/test_shared_cpu.cpp` | **MERGE NOW:** Restricts `--ple <file.gguf>` override to `per_layer_token_embd.weight` only (prevents silently overwriting model weights). |
| **#146** | `shared/platform.hpp`, `shared/test_mapped_file_pread.cpp` | **MERGE NOW:** Retries `EINTR` in `MappedFile::read_at` (`pread` on NVMe PLE reads) without advancing offset/count. |
| **#145 / #148–#150 / #155** | `serve/universal_server.py` | Startup replica cleanup (`#145`) + server lifecycle/handshake/HTTP fixes (`#148–#150/#155`). |
| **#143 / #153 / #154** | `scripts/bench_qwen4_localmaxxing.py`, generic bench | First-reasoning vs. visible-content latency & SSE stream completion guards. |
| **#147 / #151 / #152** | Offline tools / CI hygiene | Prompt-lookup offline replay (`#147`), Inkling ledger coverage (`#151`), closure scanner unknown target (`#152`). |
| **#156** | `qwen4_graph.hpp` (+2/-2) | **MERGE NOW:** Fixes submitted `pair_bytes` accounting in Qwen4 argmax readback profiler event (`#133 B11`). |
| **#127 / #141** | CI / repro validators (`#140`) | **MERGE NOW:** Unblocks red Guide CI (`#140`) replay-digest hash drift (`Inkling d2d1c7db`, `Qwen3.8 FP8` prefill harness). |
| **#124 / #125** | Merged references | `#124` (`dot/arcane-mtp-startup-cap`, keep intact in `qwen4_graph.hpp`); `#125` (`dominick253` Qwen4-35B-A3B-FP8 vLLM XPU TP2 on 2× B70). |

#### Bucketed High-Leverage Audit Issues (`#128–#140`, `#160`, Index `#139` — 105 Candidates + 12 Controls)
| Priority | Issue | Bucketed Target | Why / Impact |
|---|---|---|---|
| **DONE (W8Q)** | **#131** | `shared/xe2_gguf_moe_fast.hpp` | Shipped `NB=1/2` (`FF_exp=256/512`) with `EP>=2` guard: **`+7.2%` to `+13.5%`** live `2× GGUF` (`259–260 tok/s`, `PARITY=EXACT`), `0%` regression on `1×`/`4×`. |
| **DONE (W8Q)** | **#129** | `shared/xe2_gemv.hpp` (Grouped-MoE XMX) | Tighter `moe_max_tiles_bound` removes up to 32 empty WGs (`+3.6%` at M=256; exact across 37,248 combos). |
| **DONE (W8Q)** | **#134 (D1)** | `model_graph.hpp` / `engine.hpp` / `qwen4_graph.hpp` | 0-VRAM `df2_skip_rows` + `df2_valid_from_pos` aborted-prefill guard cuts `P9018` `df2_inject` **`4.13×`** (`4.18 -> 1.01 ms`). New `#134` additions: `D17–D18` Inkling shortlist boundary isolation, `D20` -> PR `#164`. |
| **DONE (W8S)** | **#135 (K1)** | `shared/xe2_gguf_moe_fast.hpp` | Shipped 8-lane parallel epilogue (`+40–50%` cold DRAM `FF=256 M=1`, `+20–30%` `FF=512 M=1`, `2× GGUF` `292.31 tok/s`). Open `#135` candidates queued after Inkling cutover: `K2` (pack activation once/tok), `K3` (expert-aware tile raster), `K4` (hot Q6_K head pitch), `K9` (320-row draft shortlist), `K21`. |
| **P1 (CI & Provenance)** | **#140, #160** | CI / repro validators / LocalMaxxing metadata | Unblock Guide CI (`#127` + `#141`); prevent DFlash-2 `--mtp 7` metadata bug (`#161` + `#162`). |
| **P2 (Serving)** | **#130, #128, #136** | `serve/universal_server.py` (after `#145/#148–#155/#161`) | Move HTTP prompt tokenization outside decode worker lock (`#130`); chunked prefill interleaving (`#128`); serving queue/lifecycle polish (`#136`). |
| **P2–P3 (Loader / Host)** | **#137 (H10) & #138 (28 items: L1/L3/L6/L15/L18/L20)** | `device.hpp`, `qwen4_graph.hpp`, `inkling2_graph.hpp` | `#137 H10` host dispatch polish; `#138 L1` double-buffered 8 MiB H2D upload overlap; `L3` cold PLE 4 KiB page coalescing; `L6` actual draft hash verification; `L15` `io_uring` fixed files. |
