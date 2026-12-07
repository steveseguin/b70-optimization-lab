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

### E. Active Priority Queue (Wave-8P NEXT & Beyond)

#### P1 — Wave-8P (NEXT — Two Parallel Tracks)
| ID | Task | Status | Why / Impact |
|---|---|---|---|
| **P1a** | **True Unified Framework Phase 3 (`inkling2/` Retirement Milestones `M2b` `shared/xe2_swa_relpe.hpp` + `M2c` `shared/xe2_depth_mix.hpp` + `M2a` decode parity levers)** | **NEXT** | Completes ALL remaining shared Inkling-2-Mini kernels (shortconv + clips + tau + rel-bias/sink/gate SWA, `attn_res`/`ffn_res`/loop depth-mix, and closing the `12–14%` NVFP4 decode gap) -> directly unblocks **`M3` (`b70-engine/src/models/inkling2_graph.hpp`)**! |
| **P1b** | **Driver / Compiler & Qwen4 Speed Track (`O3`: `ocloc 26.44 + IGC 2.43.9` full AOT A/B + `IQ3_S` XMX MoE prefill / ESIMD decode optimization OR `R3` opt-in `--ple-vram`)** | **NEXT** | Quantifies whether compiling AOT with IGC `2.43.9` lifts ALL lanes (`XeBit4`, `GGUF`, `Full BF16`, `IQ3_S`) with `0 B` spill, and pushes `GSQ-RCO-IQ3_S` (`51.7%` decode in I-quant MoE, `428 tok/s` P2048) & `4× XeBit4` even higher! |
| **O4** | **Opt-in `--ple-vram` on 2×/4×/6× (`R3`) + Official Qwen4 NVFP4 QAT KV (`Q1`)** | **QUEUED** | Eliminates cold NVMe prefill stalls (`30–100 ms -> <0.02 ms`) and gives 4× context capacity (512K–1M on `1× B70`). |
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
