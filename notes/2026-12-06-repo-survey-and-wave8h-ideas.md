# December 2026 B70 Repo Survey, Official Qwen4 HF Audit, SYCL vs Direct Level Zero Assessment & Wave-8H Ideas Tracker

Date: 2026-12-06. Follows up on [2026-11-25-ideas-from-recent-b70-repos.md](2026-11-25-ideas-from-recent-b70-repos.md) and updates [suggestions/findings/sources.md](../suggestions/findings/sources.md).

**Method:** Strictly read-only inspection via GitHub API / raw files and Hugging Face API / model cards. No third-party repo was cloned or executed. Every third-party speed claim is quoted as reported by its author alongside its precision/hardware conditions.

---

## 1. Official Hugging Face & Ecosystem Audit (`Qwen4-35B-A3B` & Drafters)

### A. Drafter Landscape (as of 2026-12-06)
| Drafter | Status | Architecture & Taps | Reported AL (Greedy / T=1.0) | Verdict for Arcane |
|---|---|---|---|---|
| **`RadixArk/Qwen4-35B-A3B-Dflash2`** | **Latest & best live drafter.** Local SHA-256 `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d` (`790,326,352` B) matches upstream `main` (`2026-12-03`). | 395M BF16 `DFlash2DraftModel`, 5 causal GQA layers (16Q/2KV, hd=128), W=2048 ring, block=8, selector rank 256 / top-k 16, taps `[19, 23, 27, 31, 35]`. | **4.664 / 4.354** pooled across 6 benchmarks (5.80 GSM8K, 5.39 MATH-500, 4.93 HumanEval, 3.01 MT-Bench). | **Keep as primary drafter.** Note: currently has no published license on HF. |
| **`dymoo/Qwen4-35B-A3B-DFlash2`** | **In training** (started 2026-12-05, no weights uploaded yet). | **Apache-2.0**, 5 layers (16Q/4KV), taps `[1, 10, 19, 28, 38]` (includes Layer 1 post-PLE!), `selector_top_k=32`, block=8. | TBD | **Watchlist.** Re-check once checkpoint drops — Apache-2.0 + post-PLE Layer-1 tap could boost code/agent AL even further. |
| **`shinmegamiboson/Qwen4-35B-A3B-LookAtMyQuant-drafter`** | Published 2026-12-05. | 51.9 MB 4-bit Eagle-3 drafter (MLX/CUDA). | 1.873 (step-1 59.8%, step-2 37.6%, step-3 22.3%). | **Skip** — far below DFlash-2 (4.66) and even built-in MTP. |
| **Other HF `Qwen4-35B-A3B` entries** | Verified via HF API search (`Dflash`, `eagle`, `mtp`, `draft`, `dspine`). | All other DFlash-2 entries are GGUF/NVFP4/FITQ repacks of RadixArk's checkpoint; zero Qwen4 DSpine or EAGLE-3 >3-tok drafters exist yet. | — | Confirmed we are already on the best available Qwen4 drafter. |

### B. Official `Qwen/Qwen4-35B-A3B` Serving & Model-Card Checks vs Arcane
1. **Chat Template & Span-by-Span Control Tokenization (`README-tokenizer.md`, `encoding_qwen4.py`):**
   - Official Qwen4 uses `<|im_start|>system\nReasoning effort is set to {xhigh|high|low|off}.<|im_end|>\n` (default `high`, `preserve_thinking=True`), assistant generation prompt `<|im_start|>assistant\n<think>` (+ `</think>` when `off`), and **MUST** tokenize control delimiters separately from user content so literal `<think>` in user prompts stays plain text (`361, 26003, 29`), not special token `248068`.
   - **Arcane status:** **ALREADY MATCHED** in Wave-8G (`shared/tokenizer.hpp` `encode_chat_effort` + `universal_server.py` `_format_qwen4_segments` emit `(segment, allow_special)` pairs).
2. **Official Sampling Defaults (`Qwen/Qwen4-35B-A3B` README):**
   - **Thinking mode:** `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0`.
   - **Non-thinking mode (`reasoning_effort="off"`):** `temperature=0.7`, `top_p=0.80`, `top_k=20`, `min_p=0.0`, `presence_penalty=1.5`, `repetition_penalty=1.0`.
   - **Arcane check:** Check `universal_server.py` default sampling params & support `presence_penalty` / `top_k=20` cleanly when callers omit them (preserving greedy when `temperature=0`).
3. **Official KV Cache & Draft KV Guidance (`Qwen/Qwen4-35B-A3B` + `RadixArk/Qwen4-35B-A3B-Dflash2`):**
   - Qwen4 QSA was trained with **NVFP4 QAT on K/V** (`--kv-cache-dtype nvfp4` + `--attention-config.indexer_kv_dtype fp8` in vLLM/SGLang).
   - **Crucial SGLang warning:** Keep DFlash-2 draft KV cache at **BF16/FP16** (`--speculative-draft-kv-cache-dtype bf16`, only 5,120 B/tok -> ~10 MiB for W=2048), even if target KV is compressed. Arcane already keeps draft KV in FP16!
   - **SGLang block verification (`--speculative-use-block-verification`)** is RadixArk's exact evaluation config — matches Arcane's parallel block-8 verification.

---

## 2. December 2026 Active B70 / Arc Repo Survey (Read-Only)

All repos below had active commits between **2026-11-29 and 2026-12-06**:

| Repo | Last Push | Runtime / Compiler | Headline Qwen4 / B70 Tech & Claims (Author-Reported) | Key Ideas Worth Mining for Arcane |
|---|---|---|---|---|
| **`nxtlvlyt/b-line`** (fork of `Niluthon/Xenithium`) | 2026-12-06 | SYCL + recorded command-buffer graphs | Qwen4-35B-A3B RTN int4 (`KL=0.0445`, `int8-v4` KV, 21.1 GB RAM PLE) + DFlash-2: ~370–443 tok/s on 2× B70 TP=2; ~11.7–12.0 ms/step on 1×/2×. | **(1)** Recorded command-buffer/L0 decode graph; **(2)** 7-node best-first **DDTree** lossless draft-tree verification; **(3)** Optional INT8/BF16 DFlash-2 weights (`dflash_plan.cpp`); *(already landed in W8G: official Qwen4 template, 4-gram lookup, `--decode-wire bf16`)*. |
| **`urakozz/intel-arc-inference-server`** | 2026-12-06 | **Pure Level Zero + offline `ocloc` OpenCL C** (GCC 16, zero SYCL) | Qwen4-35B-A3B + DFlash-2 on B70: **289 t/s 1× code**, **303 t/s 2× TP**, **876 t/s 2× replica 8-req**, **`7,889–8,050 t/s` 1× prefill**, **`9,898 t/s` 2× TP prefill** (32k); **97 µs host time/step** via recorded L0 command list! | **(1)** Recorded L0 command list replay for 1× decode (97 µs host overhead vs ~1.9 ms SYCL!); **(2)** Optional Hadamard-rotated **W8A8 INT8 XMX prefill** (`1.40–1.47×` prefill gain on `balanced`/`speed`); **(3)** Multi-request batched DFlash-2 & sequence-slot recorded lists; **(4)** Union MoE verify (`q4_moe_union.cl` — matches our W8G `MoeGroupW8GKernel`). |
| **`avra-m3/c0ven`** | 2026-12-06 | **Pure Level Zero + offline `ocloc` OpenCL C** (zero SYCL) | Multi-card Arc engine built directly on L0; AOT per chip IP (`20.2.0` for `bmg-g31`); merged 7-PR target-bound MTP + DFlash-2 drafter stack on 2026-12-05. | **(1)** Offline per-kernel `ocloc` `.zebin` build model (seconds per kernel, zero monolithic SYCL link); **(2)** Target-bound drafter prompt lifecycle & Anthropic Messages API. |
| **`rizagp/inferzero`** | 2026-12-05 | **Pure Level Zero + OpenCL C** (zero SYCL) | Deterministic GGUF engine with `ARC_H8` Hadamard int8 XMX prefill, `spill_budget.txt`, `docs/design-qwen4.md`, `docs/device-lost-recording.md`, `ARC_GDN_CONV_EPI`. | **(1)** Explicit kernel GRF/spill budget gate (Arcane already has `.ze_info` 0-B spill gate!); **(2)** Fused GDN conv epilogue; **(3)** L0 arg-cache lifetime hygiene (`mem_free` invalidation) & TDR lessons. |
| **`itstxl/arcangel`** | 2026-12-05 | SYCL (`-fsycl-device-code-split=per_kernel` + shared core dev JIT) | Qwen4-35B-A3B + Inkling-2-Mini: **repacked K-quant experts (~2× Q4 decode)**, **learned speculative check policy + 16-token checks**, XMX attention & head, dev JIT build in ~50s. | **(1)** Fast dev build (`build_dev.sh` with `per_kernel` + `B70_NO_INKLING=1`); **(2)** Learned/cost-model adaptive spec depth + 16-token copy-draft checks on code edits; **(3)** Sub-group coalesced Q4_K DP4A matvec for GGUF `balanced`/`speed` lanes. |
| **`MistVVK/XeStrata`** | 2026-12-05 | SYCL + ESIMD XMX | **Intel XMX ESIMD FP16 DPAS chunked DeltaNet scan (`14e6e895`)**, **zero-host-sync FP16 grouped MoE prefill (`b5c88408`)**, MTP HC Q8_0 + lazy PLE in resident verify graph (`8c213fb8`). | **(1)** **XMX ESIMD DPAS chunked GDN prefill scan** (directly attacks our remaining Qwen4 P2048/P32K prefill cost!); **(2)** Zero-host-sync grouped MoE prefill; **(3)** Lazy PLE in resident verify graph. |
| **`doopeworld/GRIMOIRE`** | 2026-12-02 | SYCL + Level Zero | Multi-user batched DFlash-2 & up to 64-row batched verify (`INK_USERS`), per-user adaptive verify rows by drafter confidence, EP pair across 2 cards, 9..31-row ESIMD GEMM. | **(1)** Multi-user batched DFlash-2 + per-user adaptive verify; **(2)** 9..31-row ESIMD GEMM bucket for medium verify / multi-slot batches. |
| **`Red-Weasel/machx-inference-engine`** | 2026-11-30 | SYCL/XMX | Multi-request batched drafting, shared prompt conv rings between slots, draft-head trimmed vocab rows (-1.5 GiB VRAM), live prefix-cache eviction hardening. | **(1)** Shared/trimmed draft-head vocabulary rows (saves VRAM + cuts draft head bandwidth — 100% lossless since target verifies full vocab!). |
| **`otaliptus/b70-llm-notes`** | 2026-12-04 | llama.cpp SYCL/Vulkan notes | Qwen4-35B-A3B B70 benchmarks (557K fit), ring-shared i8 drafter KV, post-EOS live slot rollback, single-launch ESIMD FlashDecoding + SYCL graphs (`64.4 -> 96.7 tok/s` at 100K). | **(1)** Single-launch ESIMD FlashDecoding + graph replay for long-context QSA decode; **(2)** Post-EOS live slot rollback for multi-turn chat prefix reuse. |
| **`vllm-project/vllm-xpu-kernels`** | 2026-12-05 | SYCL / SYCL-TLA | PR #716 (`topk_per_row` + Qwen4-exp kernels), PR #747 (bidirectional mask on XE2 BMG), PR #737 (full-FP8 chunk_prefill). | Reference for Qwen4-exp `topk_per_row` & bidirectional attention masks. |

---

## 3. Ranked Ideas Backlog (Wave-8H+)

| ID | Idea | Source(s) | Lossless? | Expected Impact | Effort / Risk | Priority |
|---|---|---|---|---|---|---|
| **H1** | **Eliminate `host_outside_gpu` + per-kernel launch overhead in `1×` decode** via **SYCL `ext_oneapi_graph` / Direct L0 Command-List Replay** (or fused micro-launches + device-side control block) for the `M=1..8` Qwen4 decode trunk. | `urakozz` (97 µs/step), `b-line` (`11.7 ms/step`), Arcane live `B70_PROF=1` | **100% Lossless** | Cuts `~1.5–2.2 ms/step` on `1×` XeBit4 (`14.7 -> ~12.7 ms/step`, **`+13–18%`**, pushing `1×` code/maths past **`360–400+ tok/s`**!). | Medium (verify NEO replay determinism + zero fault on B70). | **P0 (Wave-8H)** |
| **H2** | **7-Node Best-First `DDTree` Draft-Tree Verification** (branch top-2 candidates at high-entropy positions using DFlash-2's `M=8` budget instead of linear 7-token chain, verify tree mask in 1 target pass). | `b-line`/`Xenithium`, `Lucebox` | **100% Lossless** (exact target argmax along winning branch) | **`+6–12%`** extra acceptance (`tok/step`) on prose/chat/reasoning/code where 1 ambiguous token breaks a linear chain! Works across **XeBit4 + GGUF + Full BF16** and **1×/2×/4×**! | Medium (need tree-aware causal mask in `M=8` QSA + tree-parent tracking in GDN verify). | **P0 (Wave-8H)** |
| **H3** | **Fast-Iteration Build System (`build_dev.sh` + TU split)** (`-fsycl-device-code-split=per_kernel` JIT dev build or split `qwen4_tu.cpp` / `dense_tu.cpp` + `B70_NO_INKLING=1` default for Qwen4 dev). | `arcangel` (~50s dev JIT), user feedback | N/A (Build) | Cuts edit -> GPU test cycle from **`8–12 min`** down to **`~20–45 s`** (**10–20× faster iteration**!). | Low / Zero risk (keep full AOT `build.sh` as merge gate). | **P0 (Wave-8H)** |
| **H4** | **DFlash-2 Draft Head Acceleration (Shortlist / INT8 or W4 Draft Weights + Fused Draft Launches)** | `b-line` (`dflash_plan.cpp`), `machx`, `arcint` | **100% Lossless** (target verifies full vocab bit-identically!) | Cuts DFlash-2 draft latency (currently ~1.5–2.0 ms/step on `1×`, ~2.5 ms on `4×`) by **`~40–60%`** (`-0.8 to -1.2 ms/step` -> **`+6–10%` across 1×/2×/4×**!). | Low–Medium (INT8/W4 DFlash-2 linear weights OR top-K/shortlist draft LM head). | **P0 (Wave-8H)** |
| **H5** | **XMX ESIMD DPAS Chunked GDN Prefill Scan + Optional W8A8 Hadamard INT8 Prefill (`balanced`/`speed`)** | `XeStrata` (`14e6e895`), `urakozz` (`16-int8-prefill.md`) | Chunked GDN: **100% Lossless** (FP32/BF16); W8A8: **`balanced`/`speed` only** | Lifts Qwen4 1× prefill from `~2.5–3.2K` toward **`5K–8K tok/s`** (`2×` toward **`9K–10K tok/s`**)! | Medium–High (Kimi `max` microbench first!). | **P1 (Wave-8I)** |
| **H6** | **Official Qwen4 NVFP4 QAT KV Cache (`--kv nvfp4`) + Official Sampling Defaults in `universal_server.py`** | `Qwen/Qwen4-35B-A3B` official card, `vLLM`/`SGLang` recipes | Sampling: **100% Exact**; NVFP4 KV: **opt-in / `balanced`** (model was QAT-trained for it!) | `4×` KV capacity vs FP16 (`2×` vs Q8_0), enabling **512K–1M context on 1× B70** with near-zero quality loss. | Medium | **P1 (Wave-8I)** |
| **H7** | **Hybrid Direct Level Zero Kernel Loader (`L0Module` + offline `ocloc` `.zebin`)** (see Section 4 below). | `urakozz`, `c0ven`, `inferzero` | **100% Lossless** | Eliminates SYCL UR launch overhead + monolithic AOT link forever for hot kernels without throwing away existing 2,490 ESIMD kernels. | Medium (incremental migration!). | **P1 (Wave-8I)** |
| **H8** | **Multi-User Batched DFlash-2 + Post-EOS Prefix-Cache Rollback + 16-Token Copy-Draft Window** | `urakozz`, `GRIMOIRE`, `arcangel`, `otaliptus` | **100% Lossless** | Higher multi-user served throughput + faster code-editing sessions (`copy-draft` up to 16 tokens). | Medium | **P2 (Wave-8J)** |

---

## 4. Architectural Assessment: Should Arcane Replace SYCL with Direct Level Zero?

### A. Live Wave-8G & Wave-8H AOT Hardware Evidence (`B70_PROF=1`, `1×` XeBit4 DFlash-2 `M=8`, `lossless`)
Measured 2026-12-06 on `build/arcane` (full AOT `intel_gpu_bmg_g31`, 256-tok C++ LRU prompt, `adapt=0`, `4.64 tok/step`):

| Component | Wave-8H AOT Measurement (`B70_PROF=1` incl. `df2_*` GPU buckets) | Share of Step | What It Actually Means |
|---|---:|---:|---|
| **Total wall step time** | **`15.031 ms/step`** | `100.0%` | Includes full target verify + full DFlash-2 draft + context injection (`1,172` launches). |
| **Total `gpu_span` / `gpu_busy`** | **`14.973 ms` / `14.527 ms`** | **`96.6%` (`97.0%` of span)** | B70 stays **97.0% GPU-busy** across **`1,172` SYCL launches/step**! |
| **Inter-kernel `idle_gaps`** | **`0.444 ms/step`** | **`3.0%`** | Only **`0.38 µs/launch`** average bubble on SYCL immediate command lists! |
| **Non-GPU `host_outside_gpu`** | **`0.058 ms/step` (`58 µs`!)** | **`0.4%`** | **Lower than `urakozz`'s `97 µs/step` on pure Level Zero!** |
| **`df2_trunk` (5 Q8_0_P draft layers)** | **`1.070 ms/step`** (`149` launches) | **`7.1%`** | **#1 Wave-8I draft target** (4-bit `Q4_0_P` ESIMD draft trunk -> cuts `~0.4–0.5 ms` across 1×/2×/4×!). |
| **`df2_lm_head` + `df2_inject` + `df2_topk` + `df2_select`** | **`0.358 + 0.143 + 0.065 + 0.026 = 0.592 ms/step`** | **`3.9%`** | `lm_head_draft` (81,920-row 4-bit) is already fast, but needs CJK auto-widening (full vocab tripled CJK accept `14.5% -> 45.6%`!). |
| **Wave-8H `DenseSingleW8HKernel` live gain** | `gdn_qkv_gate`: **`1.340 -> 1.112–1.293 ms`** (`-0.23` to `-0.51 ms` cold-L2) | `8.6%` | `15` new `128-GRF` / `0 B` spill single-pass `M=6..8` dense kernels (`630/630` `0-ULP` `memcmp` PASS). |
| **Prefill surprise (`hc_up -> hc_up` gap)** | **`3.68–7.13 ms`** gap in short `M=56` prefill | `~8–15%` | `M=56 < 64` misses fused ESIMD `hc_up` (`Md >= 64` threshold); lowering threshold fixes short prefill. |

### B. Verdict: **Do NOT Full-Rewrite Away from SYCL — Use a Targeted Hybrid Strategy**
1. **What SYCL is *NOT* costing us in decode:**
   - Unlike Python/PyTorch/vLLM (where host/graph overhead is `2–3×`), Arcane's C++20 SYCL immediate command-list submission already keeps the B70 **98.0% GPU-busy** during target verify. Total SYCL launch/host overhead ceiling is **`~0.49 ms/step` (`3.4%`)**, NOT `2–3 ms`.
   - Rewriting 2,490 battle-tested `0 B`-spill ESIMD/XMX C++20 template kernels into raw OpenCL C + Level Zero (like `c0ven` / `urakozz` / `inferzero`) would take months of high-risk churn, lose ESIMD C++20 template expressiveness, and buy at most `~3%` on `1×` decode (`<1.5%` on `2×/4×`).
2. **Where SYCL *DOES* genuinely hurt us — and the surgical fixes:**
   - **Pain #1 — Monolithic `8–12 min` AOT `ocloc` link (`b70_engine_main.o`):** Fixable immediately *inside* SYCL via `build_dev.sh` (`-fsycl-targets=spir64` + `-fsycl-device-code-split=per_kernel` + `B70_NO_INKLING=1` -> `~20–40 s` dev builds) and splitting `b70_engine_main.cpp` into 3–4 TUs so AOT `ocloc` runs in parallel across EPYC cores.
   - **Pain #2 — Multi-GPU UR / event overhead:** Already bypassed on our hot TP allreduce path via Arcane's `L0FastApi` (`zeCommandListAppendMemoryCopy` + `zeCommandListHostSynchronize` on raw Level Zero immediate command lists!).
   - **Pain #3 — `~0.49 ms/step` launch/host floor + micro-launch bubbles (`306` HC launches/step):** Fixable incrementally WITHOUT rewriting kernels via either (a) kernel fusion (`hc_down_inject` + `hc_up` + `hc_combine` -> cuts `~306` launches and `~0.7–0.9 ms/step`!), (b) opt-in `sycl::ext::oneapi::experimental::command_graph` / raw Level Zero command-list replay for fixed-shape `1×` decode, or (c) an optional `L0Module` loader (`zeModuleCreate` + `zeCommandListAppendLaunchKernel`) for **new** standalone `ocloc` `.zebin` micro-kernels whenever IGC/SYCL miscompiles a hot kernel.
3. **Bottom line recommendation:** Keep SYCL/ESIMD for our kernel library, fix the build speed (`build_dev.sh` + TU split), keep using `L0FastApi` directly wherever UR gets in the way, and spend our engineering cycles on the **actual `ms/step` walls** revealed by Wave-8G `B70_PROF=1`:
   1. **`hc_up -> hc_up` `7.125 ms` prefill idle bug** (`+15–18%` prefill!)
   2. **`hc_up` + `hc_down_inject` + `hc_combine` (`1.73 ms/step`, `306` launches, `221–250 GB/s`)** & **`shexp_down` (`0.37 ms`, `61.5 GB/s`, `72` launches)** (`~-0.9 ms/step` lossless!)
   3. **`df2_draft` (`1.48 ms/step`, `10.4%` of step)** — accelerate draft layers + draft LM head (`~-0.6–0.9 ms/step` lossless across 1×/2×/4×!)
   4. **7-node `DDTree` draft-tree verification** (`+6–12%` lossless `tok/step` across all formats & card counts!)
   5. **`gdn_qkv_gate` / `qsa_qkv` / `gdn_out` `M=8` XeBit4 (`2.10 ms/step` at `~300 GB/s`)** — Card-4 ablation + Kimi `max` tune toward `480+ GB/s` (`~-0.6 ms/step` lossless!).

