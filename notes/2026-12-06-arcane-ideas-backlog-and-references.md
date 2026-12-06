# Arcane Optimization Ideas Backlog & Ecosystem Reference Compendium

Date: 2026-12-06  
Status: Living master backlog (follow-up to [2026-12-06-repo-survey-and-wave8h-ideas.md](2026-12-06-repo-survey-and-wave8h-ideas.md) and [suggestions/findings/sources.md](../suggestions/findings/sources.md)).

**Method & Hygiene:** All third-party repository inspections were **strictly read-only** via GitHub API / raw files and Hugging Face model cards (nothing cloned or executed). Any idea adopted into Arcane (`b70_engine`) is implemented clean-room, gated by `0` C++ warnings, `0 B` spill/private/scratch in `.ze_info`, `ZERO_GPU_FAULTS`, and `100%` bit-exact parity in `--mode lossless`.

---

## 0. Current Baseline & What Is Already Done / In Flight

### Already Landed (`HEAD = b1e35fd859`, Waves 8G–8I)
- **Official Qwen4 chat template** (`a1b4d822e3`, span-by-span special-token escaping, `+40.5%` to `+49.6%` DFlash-2 acceptance).
- **Lossless `128-GRF` `0 B`-spill `M=6..8` XeBit4 verify kernels** (`a1b4d822e3`, `4c40215fb1`: register-only unique-expert MoE grouping, single-WG shexp prep, single-pass `DenseSingleW8HKernel`).
- **4-gram lossless prompt-lookup drafting** (`B70_LOOKUP_N=4`) + **`--decode-wire bf16`** for `balanced`/`speed` TP (`a1b4d822e3`).
- **Lossless 7-node best-first `DDTree` draft trees** (adaptive `n_req` bounded, `<= 3` live GDN slots, `TP=1/2/4`), **planar 4-bit `Q4_0_P` ESIMD DFlash-2 trunk**, and **CJK shortlist auto-widening with 32-token hysteresis** (`b1e35fd859`).
  - Current 100% lossless averages (`code / maths / prose`): `1× XeBit4` **274.3**, `2× XeBit4` **301.3**, `4× XeBit4` **340.0**, `4× Full BF16 OBLITERATED (KL=0.000)` **231.8 tok/s**.
- **PCIe 5.0 NVMe PLE streaming** (`io_uring` + async Layer-0 overlap; all 3 PLE tables including 40 GiB lossless BF16 PLE live on `/mnt/fast-ai` Samsung 9100 PRO; `1×` decode PLE cost is `0.018 ms/step`).
- **Fast SPIR64 JIT dev loop** (`scripts/build_dev.sh`, ~2 min vs ~10 min full AOT).

### Currently In Flight (Wave-8J)
- Fixing `speed` mode's DFlash-2 `topk=6` MoE-pruning regression (`topk=8` lifts `1× speed` code `282 -> 324 tok/s`).
- Lowering `hc_up` prefill XMX threshold (`Md >= 64 -> 33`, eliminating `6.78 ms` short-prompt idle gap).
- Attacking the `29.5 ms` P2048 `ple_host_gather` idle gap & `146 µs` decode gap.
- Cooperative-SLM / fast-unpack `128-GRF` `EsimdXeBit4XmxKernel` prefill rocket (Card-4 ablation proved unpack + W loads are `60%` of the `73.2 ms` dense prefill cost: `62.4` baseline vs `119.6` `no_unpack` / `156.4 TFLOPs` `no_W_load`).

---

## 1. Tier 1 — Hardware, Driver & Placement Experiments

| ID | Idea | Mode / Exactness | Expected Impact | Notes & Next Step | References |
|---|---|---|---|---|---|
| **R1** | **Re-test Direct GPU-to-GPU P2P (`TP=2` / `TP=4`)** | **100% Lossless** (if FP32 peer reduce) or `balanced`/`speed` (BF16 peer) | Potential `~0.5–1.5 ms/step` trim on `TP=2`/`4` decode if peer DMA beats host-RAM AVX-512F cleanly | Build a **standalone 5-min Level Zero micro-probe** (`zeDeviceCanAccessPeer` + `zeCommandListAppendMemoryCopy` latency & 10K-iter soak test) on this EPYC topology *before* touching Arcane. Verify `ZERO_GPU_FAULTS` and compare vs pageable host-RAM AVX-512F + `L0FastApi`. | [nxtlvlyt/b-line](https://github.com/nxtlvlyt/b-line) (`XEN_UNCOMPRESSED=peer`), [Niluthon/Xenithium](https://github.com/Niluthon/Xenithium) |
| **R2** | **Test Userspace `NEO 26.44` + `IGC 2.43.9` (`LD_LIBRARY_PATH`, zero `sudo`)** | All modes (runtime drop-in) | Possible free kernel/compiler gains + improved P2P / command-graph stability vs stock `NEO 26.22` | Unpack official Intel release `.deb`s into `$HOME` (zero host apt changes, zero `sudo`, SHA-256 verified) and A/B benchmark `build/arcane` + P2P probe. | [intel/compute-runtime](https://github.com/intel/compute-runtime), [intel/intel-graphics-compiler](https://github.com/intel/intel-graphics-compiler), [nxtlvlyt/b-line `get-neo-26.44.sh`](https://github.com/nxtlvlyt/b-line/blob/main/scripts/b70/get-neo-26.44.sh) |
| **R3** | **Opt-In Sharded VRAM-Resident PLE (`--ple-vram`) on `2×`/`4×`/`6×`** | **100% Lossless** | **~0% on decode** (`18 µs/step` already hidden), **HUGE on cold long prefill / TTFT** (`30–100+ ms` NVMe stall -> `< 0.02 ms` on-GPU gather!) | Easily fits sharded on `2×`/`4×` XeBit4 (`10`/`5 GiB/card`), `2×`/`4×` GGUF (`5.5`/`2.75 GiB/card`), and tightly on `4×` Full BF16 (`10 GiB/card`, leaving ~3.6 GiB/card KV) or easily on `6×`. Keep opt-in / headroom-gated so tight KV setups stay on NVMe. | Internal `B70_PROF=1` P2048 trace (`29.5 ms` gap) |

---

## 2. Tier 2 — Prefill & GPU Kernel Ideas

| ID | Idea | Mode / Exactness | Expected Impact | Technical Summary | References |
|---|---|---|---|---|---|
| **K1** | **`XeBit4` Exact-Weight `INT8 × INT8` XMX Prefill (`s8 × s8 -> s32` DPAS)** | `balanced` / `speed` (check KL — may be near-lossless!) | **Up to `1.4–2.0×` prefill XMX speedup** (`1×` toward `8K–10K tok/s`, `4×` toward `15K+ tok/s`) | **Unique `XeBit4` advantage:** `XeBit4` weights are *already* Hadamard-rotated and `(q - 8) * (u + 1)` lies **exactly in `[-128, +112]` (`int8`) with ZERO weight rounding and ZERO weight rotation!** Quantize our already-computed `P_rot = FWHT(X)` per-token/block to `int8` and run Xe2 `s8 × s8` XMX DPAS (**~360 TOPS vs ~180 TFLOPs FP16**) while eliminating FP16 unpack ALU! | [urakozz `docs/16-int8-prefill.md`](https://github.com/urakozz/intel-arc-inference-server/blob/main/docs/16-int8-prefill.md), [kinoqdev/XeFP4](https://github.com/kinoqdev/XeFP4) |
| **K2** | **Chunkwise WY XMX DPAS GDN Prefill Scan** | **100% Lossless** (FP32/BF16 parity check `< 1e-4`) | **`~4×` faster GDN prefill** (`27.4 ms -> ~6 ms` on P2048, `109 ms -> ~25 ms` on P8192) across **XeBit4, GGUF, and Full BF16** | Replaces token-by-token sequential `launch_gdn_step` loop with `BT = 64` chunkwise WY formulation (intra-chunk triangular solve + 3 inter/intra-chunk XMX DPAS GEMMs). | [MistVVK/XeStrata `14e6e895`](https://github.com/MistVVK/XeStrata/commit/14e6e895), [MistVVK/XeStrata](https://github.com/MistVVK/XeStrata) |
| **K3** | **Planar-Repacked GGUF `Q4_K`/`Q5_K`/`Q6_K` MoE Experts on Load** | **100% Lossless** (same dequant values, repacked layout) | **`~1.5–2.0×` faster GGUF Q4 decode** (lifts `1× UD-Q4_K_XL` from `182 tok/s` toward `XeBit4` territory!) | Repack GGUF K-quant expert blocks into coalesced planes at load time (`3–5×` faster expert kernels per `arcangel` measurements). | [itstxl/arcangel `8227a53`](https://github.com/itstxl/arcangel/commit/8227a53) |
| **K4** | **ESIMD XMX FlashAttention-2 (`HD=256, GQA 8:1`) + Row-Owning FA2 Everywhere for Long Prefill** | **100% Lossless** | **`38.3 ms -> ~7 ms` (`-31 ms` on P2048, `-500 ms` on P8192)** + eliminates `67 MB` materialized FP16 attention scratch | Current `GqaFlashAttn256Fa2Kernel` uses SYCL `joint_matrix` + heavy SLM round-trips and runs at only `8.9 TFLOPs` on P2048. Moving to register-resident ESIMD `xmx::dpas` + 2D LSC VNNI loads and row-owning FA2 accelerates all 3 formats (`XeBit4`, `GGUF`, `Full BF16`). | [itstxl/arcangel `a83fb3c`](https://github.com/itstxl/arcangel/commit/a83fb3c), internal `w8j_diag/p2048.log` |
| **K5** | **SLM `uint4` `Q8_K4` Attention + Single-Launch ESIMD FlashDecoding** | **100% Lossless** (Q8 KV path in `balanced`/`speed`; FlashDecoding also lossless FP16) | **`+50%` long-context (`32K–256K`) QSA decode** (`64.4 -> 96.7 tok/s` at 100K in `otaliptus`) + tighter Q8 tile loop (`1,074 -> 973` insns) | Pack `Q8_0` keys in SLM as `uint4`/lane (`Q8_K4`) and collapse split-KV FlashDecoding reduction into a single launch for long contexts. | [rizagp/inferzero `1f6f4e4`](https://github.com/rizagp/inferzero/commit/1f6f4e4), [rizagp/inferzero `2869346`](https://github.com/rizagp/inferzero/commit/2869346), [otaliptus/b70-llm-notes `ab22ca3`](https://github.com/otaliptus/b70-llm-notes/commit/ab22ca3) |
| **K6** | **Opt-In 16-Bit (`FP16`/`BF16`) GDN Recurrent State** | `balanced` / `speed` (opt-in; verify KL on long-ctx) | **`~-0.3 ms/step`** on `1×` decode + **2× smaller GDN state VRAM** for multi-slot / prefix snapshots | `gdn_step` + `mtp_gdn_replay` currently reads/writes `60 MB` of FP32 state every step (`0.64 ms/step`). Halving to 16-bit cuts BW in half. | [rizagp/inferzero `55f0113`](https://github.com/rizagp/inferzero/commit/55f0113) |
| **K7** | **Medium-Batch `9..31`-Row ESIMD GEMM Bucket** | **100% Lossless** | Bridges `M=1..8` decode and `M>=33` XMX prefill | Needed for multi-user batched DFlash-2 verify (`M = 16..32`) and fast short-prompt chunks (`M = 9..31`). | [doopeworld/GRIMOIRE](https://github.com/doopeworld/GRIMOIRE) |
| **K8** | **HC & MTP Micro-Launch Compression / Fusion** | **100% Lossless** | Cuts `hc_up` (`0.82 ms`, `150` launches) + `hc_down_inject` (`0.75 ms`, `81` launches) + `hc_combine` (`0.18 ms`, `80` launches) | Fuse adjacent HC/QSA/MTP micro-kernels (`k_proj+v_proj` pair, `T=1 k_norm+rope`, batched QSA gate, Q8_0 MTP HC projections). | [MistVVK/XeStrata `8c213fb`](https://github.com/MistVVK/XeStrata/commit/8c213fb), [rizagp/inferzero](https://github.com/rizagp/inferzero) (`ARC_GDN_CONV_EPI`) |
| **K9** | **Recorded SYCL Command-Buffer / L0 Command-List Replay (`1×` Decode)** | **100% Lossless** | Currently **`~0.45 ms/step` (`~3%`) ceiling** on `1×` (Arcane is already `97.0%` GPU-busy with `58 µs/step` host overhead); grows in value as kernel times drop | Capture fixed-shape `M=1..8` decode trunk into an in-order L0 command list with a device-side control block `(pos, tok, M)`. Revisit after K1–K8 / NEO 26.44. | [urakozz `docs/15-step-anatomy.md`](https://github.com/urakozz/intel-arc-inference-server/blob/main/docs/15-step-anatomy.md), [nxtlvlyt/b-line](https://github.com/nxtlvlyt/b-line), [otaliptus `ab22ca3`](https://github.com/otaliptus/b70-llm-notes/commit/ab22ca3) |

---

## 3. Tier 3 — Quantization, Context Capacity, Drafters & Build System

| ID | Idea | Mode / Exactness | Expected Impact | Notes | References |
|---|---|---|---|---|---|
| **Q1** | **Official Qwen4 NVFP4 QAT KV Cache (`--kv nvfp4`) + FP8 Indexer KV** | `balanced` / opt-in (model was QAT-trained specifically for NVFP4 KV!) | **`4×` context capacity vs FP16 (`2×` vs Q8_0)** -> **512K–1M context on `1× B70`** with far better fidelity than RTN `int8-v4` | Keep DFlash-2 draft KV in FP16/BF16 (~10 MiB for W=2048), per official SGLang/RadixArk guidance. | [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) |
| **Q2** | **Drafter Watchlist: `dymoo/Qwen4-35B-A3B-DFlash2`** | **100% Lossless** (target verifies bit-exact) | **Apache-2.0** licensed + post-PLE Layer-1 tap `[1, 10, 19, 28, 38]` + `selector_top_k=32` | Started training 2026-12-05 (no weights uploaded yet). Re-check periodically; could replace unlicensed RadixArk drafter and boost code/agent AL. | [dymoo/Qwen4-35B-A3B-DFlash2](https://huggingface.co/dymoo/Qwen4-35B-A3B-DFlash2) |
| **Q3** | **Cost-Model Adaptive Spec Depth + 16-Token Copy-Draft Window** | **100% Lossless** | Higher code-editing throughput (16-token copy-draft matches vs current 7-token cap) + tighter adaptive depth | Prompt lookup costs zero drafter pass; allowing lookup proposals up to 12–16 tokens on high-confidence code-edit spans can jump edit speed dramatically. | [itstxl/arcangel](https://github.com/itstxl/arcangel) |
| **Q4** | **Split `b70_engine_main.cpp` into 3–4 TUs + Optional `L0Module` `.zebin` Loader** | N/A (Build / Infra) | Cuts full AOT `build.sh` link from `~10 min` (1 core) to `~2–3 min` (parallel `ocloc` across EPYC cores) + lets hot kernels compile offline in seconds | Keep SYCL/ESIMD for our 2,490+ kernel library; add `B70_NO_INKLING=1` for AOT + fix `B70_REUSE_OBJ=1` header timestamp checks (`find -newer`) + optional `zeModuleCreate` loader for surgical micro-kernels. | [avra-m3/c0ven](https://github.com/avra-m3/c0ven), [rizagp/inferzero](https://github.com/rizagp/inferzero), [itstxl/arcangel](https://github.com/itstxl/arcangel) |
| **Q5** | **`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ3_S`, 16.6 GB) + Official Lossless `ngram-BF16.gguf` PLE (41.0 GB)** | **Lossless BF16 PLE** (also upgrades `UD-Q4_K_XL` from `11 GB` `IQ4_NL` PLE!) + 3.50 bpw `GSQ-RCO-IQ3_S` | Leaves `~15 GiB` free VRAM on `1× B70` for huge context + brings true lossless BF16 PLE to all base-Qwen4 GGUFs | Verified via HF API: `ngram/Qwen4-35B-A3B-ngram-BF16.gguf` (`40.96 GB`, `sha256=7acac59cc1bc60d7`) is the lossless BF16 base-Qwen4 PLE (distinct from `UD-Q4_K_XL-00002` `11 GB` `IQ4_NL` and `OBLITERATED` safetensors). `GSQ-RCO-IQ3_S` (`16.61 GB`) mixes `IQ1_M(2), IQ2_S(5), IQ2_XS(2), IQ2_XXS(4), IQ3_S(91), IQ3_XXS(16), IQ4_XS(10)` + `Q4_K/Q5_K/Q6_K/Q8_0/BF16` -> requires adding GPU dequant kernels for those 7 I-quant types in Arcane. | [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF), [arXiv:2604.18556](https://arxiv.org/abs/2604.18556), [arXiv:2605.00649](https://arxiv.org/abs/2605.00649) |

---

## 4. Tier 4 — Multi-User Serving, Prefix Caching & Server UX

| ID | Idea | Mode / Exactness | Expected Impact | Notes | References |
|---|---|---|---|---|---|
| **S1** | **Multi-Request Batched DFlash-2 + Shared-Prompt Prefill + Shared Conv Rings** | **100% Lossless** | Massive concurrent throughput (`urakozz` hits `432` TP / `876 tok/s` 2-card replica across 4–8 concurrent users with DFlash-2!) | Currently Arcane's DFlash-2 is `--slots 1` while wide-batch runs without DFlash-2. Batching 2–4 DFlash-2 slots per card + coalescing simultaneous prompt prefills unlocks both peak latency and high concurrency. | [urakozz `668dc2d`](https://github.com/urakozz/intel-arc-inference-server/commit/668dc2d), [urakozz `3cb6777`](https://github.com/urakozz/intel-arc-inference-server/commit/3cb6777), [doopeworld/GRIMOIRE](https://github.com/doopeworld/GRIMOIRE), [Red-Weasel/machx-inference-engine `75e18be`](https://github.com/Red-Weasel/machx-inference-engine/commit/75e18be), [machx `e41e296`](https://github.com/Red-Weasel/machx-inference-engine/commit/e41e296) |
| **S2** | **Live Multi-Turn State Continuation (`prefix_live`) + Snapshot Resume Points + Post-EOS Slot Rollback** | **100% Lossless** | Near-zero TTFT on multi-turn chat / coding agents (`opencode`, Claude Code) | Keep live recurrent + KV state resumable across turns and roll back cleanly past `<|im_end|>` so follow-up turns only prefill the new user delta. | [Niluthon/Xenithium `acb5b13`](https://github.com/Niluthon/Xenithium/commit/acb5b13), [Xenithium `d265117`](https://github.com/Niluthon/Xenithium/commit/d265117), [otaliptus `91692b1`](https://github.com/otaliptus/b70-llm-notes/commit/91692b1) |
| **S3** | **Production Server Polish (Sampling, Thinking Budget, Loop Guard, Timings)** | Exact sampling parity | Better real-world quality & front-end compatibility (`llama-swap`, coding agents) | Add: (1) official Qwen4 sampling defaults (`presence_penalty=1.5`, `frequency_penalty`, `top_k=20`, `min_p`); (2) per-request `thinking_budget_tokens` / `--reasoning-budget`; (3) verbatim repetition-loop guard (3× 16–256-tok cycle outside code fences/tool calls); (4) per-request `timings` (`prompt_n`, `cache_n`, `prompt_ms`, `predicted_n`, `predicted_ms`) on OpenAI SSE finish frame; (5) page-cache-aware startup. | [urakozz `5c23847`](https://github.com/urakozz/intel-arc-inference-server/commit/5c23847), [urakozz `4ec81c9`](https://github.com/urakozz/intel-arc-inference-server/commit/4ec81c9), [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) |
| **S4** | **Asymmetric Layer Groups Across Mixed/Many Cards (1–8 Cards)** | **100% Lossless** | Flexibility for uneven card counts (e.g., 3/5/6 cards or mixing B70 + B60/B580) | Split layers asymmetrically across card groups when uniform TP doesn't divide evenly. | [avra-m3/c0ven PR #193 `bee4bb3`](https://github.com/avra-m3/c0ven/commit/bee4bb3) |

---

## 5. Known Negative Screens / Do Not Re-Test Without New Evidence

| Rejected Idea | Measured Evidence | Why Rejected |
|---|---|---|
| **`int8-v4` (`V=int4`) RTN KV cache** | `KL = 0.0445`, `92.0%` top-1 match vs BF16 (`b-line` cookbook); `qsa_attn` is `<2%` of decode | Too lossy for negligible short/mid-ctx gain. Use official Qwen4 QAT **`nvfp4` KV (`Q1`)** instead for 4-bit long context. |
| **ESIMD streaming/uncached load hints (`L1_UC/L3_UC`)** | `-38%` to `-75%` regression (`1.6–4.0×` slower on Card 4) | Destroys Xe2 L1/L2 coalescing & reuse. |
| **Global `-ze-opt-large-register-file` / `grf_size<256>` on explicit-ESIMD** | oneAPI 2026.1 ignores `grf_size<256>` on explicit-ESIMD and spills | Always design ESIMD kernels for `128-GRF` with `0 B` spill in `.ze_info`. |
| **MoE `topk=6` pruning when DFlash-2 is attached** | Card-4 AOT: crashes DFlash-2 code AL `5.20 -> 3.49` (`-42 tok/s`, making `speed` slower than `lossless`) | Shifts target distribution away from unpruned drafter (being fixed in Wave-8J; keep `topk=6` only for non-DFlash serial/MTP). |
| **`sycl::malloc_host` / `mlock` / 21 GB RAM-resident PLE** | Host has 15 GiB RAM | Blows out host memory; use 4096B page-aligned pageable RAM + NVMe `io_uring` (or opt-in `--ple-vram` `R3` on multi-GPU). |
| **Full rewrite away from SYCL to raw Level Zero** | Live `B70_PROF=1`: `97.0%` GPU-busy, `58 µs/step` `host_outside_gpu` | High multi-month rewrite risk for `~3%` ceiling; keep SYCL/ESIMD + targeted `L0FastApi` / optional `L0Module` (`Q4`). |

---

## 6. Recommended Execution Order After Wave-8J
1. **Quick Probes (1 session):** `R1` (standalone Level Zero P2P micro-probe on `TP=2`/`4`) + `R2` (userspace `NEO 26.44` A/B benchmark).
2. **Wave-8K (Prefill + GGUF Rocket):** `K1` (`XeBit4` exact-weight `INT8 × INT8` XMX prefill) + `K2` (chunkwise WY XMX DPAS GDN prefill) + `K3` (planar-repacked GGUF K-quant MoE experts).
3. **Wave-8L (Long Context + Multi-Turn Agent Power):** `Q1` (official Qwen4 NVFP4 QAT KV) + `R3` (opt-in `--ple-vram`) + `S2` (live prefix continuation + post-EOS rollback) + `S3` (official Qwen4 sampling defaults, thinking budget, loop guard, timings).
4. **Wave-8M (In Flight — GGUF Decode Rocket, DFlash-2 Trunk Fusion & NEO 26.44 Auto-Lift):** `K3` (`shared/xe2_gguf_moe_fast.hpp` grouped `Q5_K`/`Q6_K` MoE down + fast `Q6_K` `lm_head`/shortlist), `qwen4_dflash2.hpp` fused trunk (`87 -> 62-67` launches, 100% bit-exact), and `l0_driver_at_least_neo_26_44()` + `scripts/run_neo2644.sh`.
5. **Wave-8N+ (Next):** Fused `TpP2pReduce + hc_post_combine_and_norm` (-79 launches/step across all TP=2/4 lanes), DFlash-2 `AttnSpanK` kernel optimization (24-43% of `df2_trunk`), `Q5` I-quant GPU kernels (`GSQ-RCO-IQ3_S`), `Q1` NVFP4 QAT KV, `R3` `--ple-vram`, `S1`/`S2`/`S3`.

---

## 7. Low-Priority Background Track — Small-Model Framework Hardening & Ecosystem Bench (<= 16 GB Intel GPUs)

**Goal (Strategic, Non-Blocking):** Use popular, tiny-footprint (`1–13 GB`) trending Hugging Face models targeting `<= 16 GB` Intel Arc GPUs (B580 12 GB, A770/B50 16 GB, Lunar/Panther Lake iGPUs) as **rapid shared-framework stress tests, CI canaries, and cross-pollination sources** — NOT to overfit model-specific hacks, but to harden Arcane's shared primitives (`dense_graph`, `gemma4_graph`, `qwen35_graph`, FA2, MoE router, quant formats) and harvest third-party Intel Xe/SYCL optimization ideas from ecosystems around these models.

**Placement & Priority Policy:**
- Strictly **low priority** — never preempts Qwen4 North Star waves or touches `/mnt/fast-ai` NVMe.
- Download/stage opportunistically on spare CPU/network cycles into `/media/steve/extended-ssd/llm-models/canary-bench/` (160 GiB free).
- Any third-party Intel repo optimizations discovered around these models follow the same strict **read-only inspection + clean-room implementation** policy.

| Priority | Model (HF) | Disk / VRAM | Arch / Quant | Shared-Framework Benefit & Ecosystem Pull |
|---|---|---|---|---|
| **B1 (Tier 1 Canary)** | `openbmb/MiniCPM5-2B-GGUF` (`Q4_K_M`, 1.45 GB) | 1.5–2.5 GB | `llama` (`L=42, H=2048, 16/2, HD=128, θ=5M`) | Ultra-fast CI canary for `dense_graph.hpp`; stresses deep `L=42` launch overhead, `gqa=8`, and `5M` RoPE theta at `400+ tok/s`. |
| **B2 (Tier 1 Canary)** | `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB` / `google/gemma-4-E4B-it` / `google/cellgemma-e4b` (`Q4_K_M`, 5.76 GB) | 4–6 GB | Dense `gemma4_text` (`L=42, H=2560, 8/2, HD=256, SWA=512`, PLE + KV sharing) | Unlocks **three** trending models at once by generalizing `gemma4_graph.hpp` from 26B MoE to dense E2B/E4B; stresses `SWA=512` + `HD=256` + KV sharing. |
| **B3 (Tier 1 Canary)** | `Qwen/Qwen3.5-4B` (`Q4_K_M`, ~2.5 GB) | ~2.5 GB | `qwen3_5` (GDN + Attn hybrid) | Instant ~1 s load regression canary for `qwen35_graph.hpp`, GDN, and FA2 kernels without loading 27B/35B checkpoints. |
| **B4 (Tier 2 Quant/Graph)** | `openai/gpt-oss-20b` (~11–13 GB MXFP4/Q4) | 11–13 GB | `gpt_oss` (`L=24, H=2880, 64/8, HD=64, 32×4 MoE, SWA=128`, attn bias+sinks, native `MXFP4`) | Highest 12–16 GB user magnet; forces non-power-of-2 `H=2880` alignment, `HD=64` FA2, attention sinks, and native Xe2 `MXFP4` (`E2M1 + E8M0`) kernels. |
| **B5 (Tier 2 Quant)** | `prism-ml/Ternary-Bonsai-2.5-27B-GGUF` (`PTQ1_0-mtp`, 5.8 GB) | < 6 GB | `qwen3_5` (`Qwen3.8-27B + MTP`) in 1.58-bit ternary (`PTQ1_0`) | Graph + MTP already exist in Arcane — only needs a shared Xe2 ESIMD `PTQ1_0` ternary GEMV kernel to run 27B+MTP on 8–12 GB Intel GPUs. |
| **B6 (Tier 2 MoE)** | `openbmb/MiniCPM5-15B-A2.5B-GGUF` (`Q4_K_M` 8.5 GB / `Q8_0` 14.9 GB) | 8.5–15 GB | `minicpm5_moe` (`L=28, H=2048, 32/2, HD=128, top_k=16`) | Hardens shared MoE router & kernels at `top_k=16` and `gqa=16` (2× current Qwen4/Gemma4 `top_k=8, gqa=8`). |
| **B7 (Tier 2 Hybrid/NVFP4)** | `LiquidAI/LFM3-1.7B-GGUF` (`Q4_K_M` 1.0 GB / `NVFP4` 1.2 GB) | 1.0–1.2 GB | `lfm3` (`L=24`: conv + full + SWA, `HD=128`) | Tiny 1.2 GB testbed for shared `NVFP4` (`UE4M3`) GPU weight kernels and short-conv + SWA hybrids. |
| **B8 (Shared I-Quants)** | `ISTA-DASLab/Inkling-2-Mini-GSQ-RCO-GGUF` & `Qwen4-35B-A3B-GSQ-RCO-GGUF` | 5–16 GB | `inkling2` / `qwen4exp` (`IQ1_M..IQ4_XS`) | Overlaps directly with `Q5` — adding the 7 shared I-quant GPU kernels unlocks both trending GSQ-RCO lines and fits Qwen4-35B-A3B core weights on 16 GB cards. |

**Recommended First Opportunistic Prep (when spare CPU/network is free):**
1. Download `B1` (`MiniCPM5-2B-GGUF Q4_K_M`, 1.45 GB) + `B2` (`NVIDIA-Nemotron-3.5-Bolt-E4B-4GB Q4_K_M`, 5.76 GB) + `B3` (`Qwen3.5-4B Q4_K_M`, 2.5 GB) to `/media/steve/extended-ssd/llm-models/canary-bench/` (~9.7 GB total) as an ultra-fast shared-framework regression & micro-launch testbed.
2. Survey read-only Intel Arc / SYCL / OpenVINO / llama.cpp-SYCL / community optimizations for `MXFP4`, `PTQ1_0`, `SWA`, and `top_k=16` MoE to extract framework-wide Xe2 techniques that also feed back into Qwen4 (`XeBit4` / `GGUF` / `BF16`).

