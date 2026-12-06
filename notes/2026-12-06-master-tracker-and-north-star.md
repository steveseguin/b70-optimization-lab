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

### C. Active Priority Queue (Wave-8N IN PROGRESS & Beyond)

#### P0 — Wave-8N (IN PROGRESS — Two Parallel Tracks)
| ID | Task | Status | Why / Impact | Target Track |
|---|---|---|---|---|
| **N1** | **Fused `TpP2pReduce + hc_post_combine_and_norm`** (`shared/tp_p2p_hc_fused.hpp` -> `TpP2pHcCombineNorm2048Kernel<TP>`) | **IN PROGRESS** | Cuts **79 kernel launches/step** + eliminates `d_partial` DRAM write & 4× re-read across **ALL TP=2/4 lanes** (`XeBit4`, `GGUF`, `Full BF16`), 100% 0-ULP lossless. Pushes `4× XeBit4` toward **`460–510+ tok/s`** and `4× Full BF16` toward **`330+ tok/s`**! | Parallel Track A (Kimi `max` on Cards 4–5/4) |
| **N2** | **True Unified Framework Phase 1: Shared Fast DFlash-2 Attention (`shared/xe2_df2_attn.hpp`) + `inkling2/` Retirement Blueprint** | **IN PROGRESS** | Promotes `inkling2`'s `DK_SPLIT` short-ctx DFlash-2 attention (`df2_attn_short1c`, `CH=32/64`) into `shared/` (directly attacking Opus's #1 remaining 24–43% `df2_trunk` bottleneck on Qwen4!) AND establishes the phased `inkling2_graph.hpp` migration plan to delete `inkling2_single_tu.cpp` / `inkling2_wide_tu.cpp` / `B70_NO_INKLING`. | Parallel Track B (Opus `xhigh` on Card 5) |

#### P1 — Wave-8O (High-Impact Performance & Coverage)
| ID | Task | Why / Impact |
|---|---|---|
| **O1** | **Complete `inkling2/` Silo Retirement** (`inkling2_graph.hpp` parity & Mega-Win #62 speed gate, then remove `inkling2_single_tu.cpp`, `inkling2_wide_tu.cpp`, `B70_NO_INKLING`) | Achieves true 100% unified Arcane framework. |
| **O2** | **7 Shared I-Quant GPU Kernels (`Q5`: `IQ1_M`, `IQ2_S/XS/XXS`, `IQ3_S/XXS`, `IQ4_XS`)** | Unlocks `Qwen4-35B-A3B-GSQ-RCO-IQ3_S` (`16.6 GB`, fits 16 GB cards + huge KV on 32 GB B70) AND `Inkling-2-Mini-GSQ-RCO-GGUF`. |
| **O3** | **Driver / Compiler Follow-Ups (`ocloc 26.44 + IGC 2.43.9` full AOT A/B; optional `oneAPI 2026.2` side-by-side; sysfs `pcie_aspm` / `min_freq` note)** | Quantifies whether compiling AOT with newer IGC `2.43.9` yields extra kernel speed with `0 B` spill. |
| **O4** | **Opt-in `--ple-vram` on 2×/4×/6× (`R3`) + Official Qwen4 NVFP4 QAT KV (`Q1`)** | Eliminates cold NVMe prefill stalls (`30–100 ms -> <0.02 ms`) and gives 4× context capacity (512K–1M on `1× B70`). |
| **O5** | **Remaining Kernel Micro-Levers:** `hc_down_inject` / `hc_up` fusion (`K8`), planar-repacked GGUF MoE (`K3` v2), `Q8_K4` / single-launch FlashDecoding (`K5`), opt-in 16-bit GDN state (`K6`), 16-tok prompt lookup (`Q3`). | Pushes every remaining decode & long-ctx bottleneck. |

#### P2 — Wave-8P (Serving, Multi-Turn UX & Build Speed)
| ID | Task | Why / Impact |
|---|---|---|
| **P1** | **Multi-Request Batched DFlash-2 + Shared-Prompt Prefill (`S1`)** + medium-batch `M=9..31` ESIMD bucket (`K7`) | Massive multi-user concurrency with DFlash-2 active. |
| **P2** | **Live Multi-Turn State Continuation + Post-EOS Rollback (`S2`)** + Production Server Polish (`S3`: official Qwen4 sampling defaults, thinking budget, loop guard, SSE `timings`) | Near-zero multi-turn TTFT & best coding-agent UX. |
| **P3** | **Split `b70_engine_main.cpp` into 3–4 TUs (`Q4`)** | Cuts full AOT link to ~2–3 min across EPYC cores. |
| **P4** | **Monitor `dymoo/Qwen4-35B-A3B-DFlash2` (`Q2`)** | Apache-2.0 post-PLE Layer-1 drafter once weights upload. |

#### P3 — Low-Priority Background Track (Opportunistic on Spare CPU / Network, USB SSD Only)
| ID | Task | Why / Impact |
|---|---|---|
| **BG1** | **Download Tier-1 Small Canary Trio (~9.7 GB) to `/media/steve/extended-ssd/llm-models/canary-bench/`:** `MiniCPM5-2B-GGUF` (1.45 GB), `NVIDIA-Nemotron-3.5-Bolt-E4B-4GB` (5.76 GB), `Qwen3.5-4B` (2.5 GB) | Ultra-fast shared-framework regression & micro-launch stress tests (`dense_graph`, dense `gemma4_graph` SWA=512/HD=256 unlocking 3 trending models, fast GDN/FA2 canary). |
| **BG2** | **Tier-2 Broad-Support & Cross-Pollination Models (`<= 16 GB` Intel GPUs):** `openai/gpt-oss-20b` (`MXFP4`, `H=2880`, `HD=64`, sinks), `prism-ml/Ternary-Bonsai-2.5-27B` (`PTQ1_0` ternary + MTP on existing `qwen35_graph`), `MiniCPM5-15B-A2.5B` (`top_k=16, gqa=16`), `LFM3-1.7B` (`NVFP4` + conv/SWA) | Hardens shared quant/attention/MoE primitives for 12–16 GB Arc users + harvest read-only third-party Intel Xe optimization ideas that feed back into Qwen4 & all Arcane models. |
