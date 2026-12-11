# Intel Arc Pro B70 Optimization Lab

**How fast can a local model run on Intel Arc while producing the same answer?** We build and tune inference engines on 32 GB Arc Pro B70 cards, from single-card chat to long-context runs across six GPUs. This is an independent community lab maintained by Steve Seguin.

[Download Prebuilt Binaries & `b70` CLI](https://neural.download/downloads.html) · [Browse model guides](https://neural.download/guides.html) · [Compare results](results/scoreboard.md) · [Meet the contributors](community/README.md#runnable-contribution-index)

## Quick Start (Zero-oneAPI B70 Runtime & `b70` CLI)

**Choose the entry point by model format.** The `b70` CLI now downloads **[Arcane v1.6-universal](https://github.com/steveseguin/b70-optimization-lab/releases/tag/arcane-v1.6-universal)** (`48.5 MiB` tarball / `113 MiB` unified binary, 38 zebins / 5,079 kernels with `0` spills, zero-oneAPI) by default for all GGUF models (including `UD-Q4_K_XL`, `GSQ-RCO-IQ3_S`, `LFM3-1.7B-NVFP4`, `Gemma-4 E4B` & `26B-A4B`, `Qwen3.8-27B`, `MiniCPM5-2B`, `Inkling-2-Mini IQ2_S`, and `Ternary-Bonsai 27B PTQ1_0`). For a Qwen4 XeBit4 or Full BF16 Safetensors checkpoint directory, pass the checkpoint directory (not an individual shard) directly to `bin/arcane --model <dir>`.

From the extracted Arcane archive, check that the native tokenizer can open the directory without loading model weights or using a GPU:

```bash
LD_LIBRARY_PATH="$PWD/lib" ./bin/arcane \
  --model /path/to/qwen4-checkpoint --tokenize-only --prompt "Hello"
```

This should print `TOKENS` followed by token IDs. It checks tokenizer discovery, not weight loading, inference speed, or BF16/PLE configuration. The model timings below are tied to the builds in their linked results.

### Arcane v1.6-universal (latest release)

[`arcane-v1.6-universal`](https://github.com/steveseguin/b70-optimization-lab/releases/tag/arcane-v1.6-universal) (commit `ac6d3d9e0e`, Waves 15F–15S): one `48.5 MiB` zero-oneAPI tarball, `arcane-v1.6-universal-bmg_g31-ubuntu2404-x86_64.tar.gz`, SHA-256 `c5159bd10aa5ab5805612b23eb2fb07b8941570e4b9eda45924a5e2577d464d5`. Full notes, receipts and per-wave changes: [docs/release-notes/arcane-v1.6-universal.md](docs/release-notes/arcane-v1.6-universal.md).

Single-user decode tok/s from the idle-box sweep [receipt](docs/release-notes/arcane-v1.6-sweep-receipts.json) (`arcane-v16-sweep-20261211T013343` plus two follow-up sweeps on the same binary; mean of 3 fixed prompts, `gen=256`, `ctx=8192`, `temp=0`, fresh process per prompt; 33/33 lane-modes OK, 0 new GPU faults). **Lossless** is bit-exact with an FP16 KV cache and is the headline. **Balanced** and **Speed** are lossy options (Q8_0 KV for Qwen4/Qwen3.8/Gemma-4; Inkling Balanced keeps FP16 KV but uses partial TP sums / NVFP4 DPAS).

| Model · cards | Lossless | Balanced (lossy) | Speed (lossy) |
| --- | --- | --- | --- |
| Qwen4-35B-A3B XeBit4 + DFlash-2 · 1× / 2× / 4× | **306.1 / 395.9 / 473.4** | 333.2 / 416.3 / 510.2 | 387.1 / 525.1 / 592.3 |
| Qwen4-35B-A3B UD-Q4_K_XL + DFlash-2 · 1× / 2× | **252.8 / 329.5** | 274.0 / 385.8 | 315.1 / 457.9 |
| Qwen4-35B-A3B GSQ-RCO-IQ3_S + DFlash-2 · 1× / 2× | **197.9 / 279.6** | 341.2 / 423.2 | 333.1 / 426.0 |
| Inkling-2-Mini UD-IQ4_XS · 1× / 4× | **165.4 / 244.2** | 175.3 / 275.7 | — |
| Qwen3.8-27B Q4_K_M + MTP · 1× / 2× | **54.3 / 84.5** | 73.2 / 104.7 | — |
| Gemma-4 26B-A4B Q8_K_XL + MTP · 1× / 2× | **122.1 / 151.1** | 122.3 / 145.6 | — |

The 4× Qwen4 full-BF16 row was not measured: the 105 GiB checkpoint is on external USB cold storage and was skipped to avoid USB I/O timeouts.

![Arcane v1.6 on Intel Arc Pro B70: single-user decode, Lossless vs Balanced vs Speed](docs/assets/arcane-v1.6-b70-qwen4-chart.png)

The previous `45.4 MiB` zero-oneAPI Linux release ([`arcane-v1.5-universal`](https://github.com/steveseguin/b70-optimization-lab/releases/tag/arcane-v1.5-universal)) shipped **ONE single unified `100 MiB` native Xe2 SYCL/ESIMD/XMX binary (`bin/arcane`, with `b70_engine` / `ink_run` compat symlinks, `0` spilling kernels)** — zero `llama.cpp`, zero Intel oneAPI install required — with **`4×` Qwen4 Direct GPU P2P Full `M=2048` Prefill (`5,293 tok/s` XeBit4, `4,726 tok/s` GGUF, `+16.5–28.4%`)**, **Official `Gemma-4 26B-A4B` `TP=2` Direct GPU P2P + 4-Layer MTP (`157.6 tok/s` greedy [`2.02×`] / `155.9 tok/s` sampled, `14.15 GiB/card`; `1×` `130.3 tok/s`, `30/30` ESIMD MoE)**, **Official `Qwen3.8-27B` `TP=2` Direct GPU P2P + `nextn` MTP (`78.1 tok/s` [`2.45×`], `98.0%` GPU-busy; `1×` `44.8 tok/s`)**, **Universal Seeded Philox Gumbel-Max Speculative Sampling** across all 6 graphs (`0.0%` greedy overhead), **Clean-Room OpenAI Tool Calling (`tools`, `tool_choice`, SSE `delta.tool_calls`)**, **Open WebUI / Ollama Drop-In API (`/api/version`, `/api/tags`, `/api/show`, `/api/chat` NDJSON, CORS)**, **Model-Agnostic Vision (`ModelGraph::add_picture()` / `vision=1`)**, **Capability-Driven `/ui` Dashboard**, **`0 B` VRAM Pageable `HostPrefixCache` across ALL 5 architectures**, and **Hardware-MMU `2 MiB` Unified Paged KV (`0-ULP`)**:

**LFM3 memory:** The [Wave-9J canary](https://github.com/steveseguin/b70-optimization-lab/commit/62b642c357bba9d678f9572f4403dd79024a850a) reported 6.73 GiB without paged KV and 1.23 GiB with it while configured for 262,144 positions. The receipt does not record occupied positions or when memory was sampled. This is not a filled-256K VRAM measurement. On the reported FP16 geometry, filling all 262,144 positions would commit 5.50 GiB for K/V alone, before weights and other buffers (source-derived, not measured). [Full-context measurement and sliding-window follow-up](https://github.com/steveseguin/b70-optimization-lab/issues/212).

![Arcane v1.2 Intel Arc Pro B70 Qwen4-35B-A3B + Multi-User & New Models Benchmark](docs/assets/arcane-v1.2-b70-qwen4-chart.png)

```bash
curl -fsSL https://raw.githubusercontent.com/steveseguin/b70-optimization-lab/main/scripts/install-b70.sh | bash
b70 doctor
b70 run qwen4-35b-a3b                      # 1x B70 (161.8 LMX / 182.6 CLI Adapt5) or --gpus 4 (221.3 LMX #1!)
b70 run inkling-2-mini                     # Embedded Mega-Win #62 (195-255 1x, 246-308 2x, 262-339 4x, 807 wide)
b70 serve qwen3.8-27b-q4km --gpus 2        # 2x B70 TP=2 (23.6 tok/s, 291.6 tok/s XMX prefill)
b70 serve /path/to/any-model.gguf          # Gemma 4 (dense & MoE 854 tok/s XMX), Qwen 3.5/3.6/3.8, Qwen 2/3, Llama, Phi-3/4
b70 top     # Live per-card B70 temps, watts, tok/s & TTFT
# For native Gemma 4 MoE or Qwen3/3.5 MoE, see the direct server example below.
b70 ui      # Built-in live Web Dashboard at http://127.0.0.1:8001/ui
```

Or download the single self-contained Linux `x86_64` tarball directly from [GitHub Releases (`arcane-v1.6-universal`)](https://github.com/steveseguin/b70-optimization-lab/releases/tag/arcane-v1.6-universal) or [neural.download/downloads.html](https://neural.download/downloads.html).

**Upgrading an existing installation?** After updating the CLI, run `b70 pull --engine-only` before trying new models or multi-card options. Updating `b70` alone can leave it using an older runtime. This command updates the runtime without downloading model weights again. Run `b70 doctor` to verify the bundle name matches the linked release.

## Model highlights

### Serve a native MoE model directly

With CLI 0.8.0, `b70 serve` still selects `llama-server` for Gemma 4 MoE, Qwen3-MoE and Qwen3.5-MoE GGUFs, including the `gemma4` catalog alias for Gemma 4 26B-A4B. The native Gemma 4 prefill result below does not apply to that fallback. Qwen4-35B-A3B is a separate case: the CLI selects the native engine for it. To serve Gemma 4 26B-A4B natively, run this example from the extracted `v0.9-universal` release directory with the GGUF already downloaded and card 0 available:

```bash
python3 serve/universal_server.py \
  --engine-bin bin/b70_engine --tokhelper bin/tokhelper \
  --model /path/to/gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf \
  --card 0 --host 127.0.0.1 --port 8001
```

Send OpenAI-compatible requests directly to `http://127.0.0.1:8001/v1`, without the `b70` daemon.

| Model | B70s | What we measured |
| --- | ---: | --- |
| **Qwen4-35B-A3B** · XeBit4 / UD-Q4_K_XL / IQ3_S / Full BF16 | 1–4 | **Pure native single-binary `Arcane v1.2-universal` (`94 MiB` binary / `43.9 MiB` zero-oneAPI tarball · IGC 2.43.9 AOT · Direct GPU P2P + Fused P2P-HC + 2 MiB VMM Paged KV + Batched MTP/DFlash-2 + Priority Prefill Preemption):** **8K-ctx DFlash-2 means (Lossless / Balanced / Speed):** `XeBit4` 1× **263.6 / 282.5 / 307.8**, 2× **337.2 / 340.2 / 349.7**, 4× **402.7 tok/s** (`473–503` maths); `UD-Q4_K_XL` 1× **221.1 / 216.5 / 230.4**, 2× **281.6 / 251.1 / 296.5**, 4× **292.4 / 277.4 / 305.2**; `GSQ-RCO-IQ3_S (16.8 GiB)` 1× **174.8 / 168.6 / 184.0** (`+13.7%` vs v1.1, `8.65×` XMX pref `3,702 tok/s`); `Full Unquantized BF16 (KL=0.000)` 4× **271.9 / 277.0 / 302.8 tok/s**. **Multi-user 100% lossless serving:** Batched MTP (`1207` weights) 1× **296.2** (C=2) / **378.1** (C=4), 4× **469.4** (C=2) / **614.6 agg tok/s** (C=4); Batched DFlash-2 1× **264.2** (C=2), 4× **420.7** (C=2) / **453.6 agg tok/s** (C=4); **`25.9×` faster short-turn HTTP TTFT** (`0.32s` vs `8.27s`); **`-5.45` to `-5.82 GiB`** VRAM saved via 2 MiB VMM Paged KV; **APPROVED LocalMaxxing:** `4× XeBit4 305.94`, `4× UD-Q4_K_XL 262.27`, `1× UD-Q4_K_XL 165.13`. [4× XeBit4 Receipt](data/localmaxxing-qwen4-35b-a3b-xebit4-b70-4x-tp4-v11-20261207.json) · [4× UD-Q4_K_XL Receipt](data/localmaxxing-qwen4-35b-a3b-ud-q4kxl-b70-4x-tp4-v11-20261207.json) · [Downloads](https://neural.download/downloads.html) |
| **MiniCPM5-2B, LFM3-1.7B, Gemma-4 E4B, Inkling IQ2_S & Ternary-Bonsai 27B** | 1 | **NEW in `Arcane v1.2-universal` (native 1× B70 lossless + 2 MiB VMM Paged KV):** `MiniCPM5-2B` **181.0 tok/s**, `LFM3-1.7B-NVFP4` **113.8 tok/s** (`1.23 GiB` reported with a `256K` configured limit; occupied positions unreported), `Qwen3.5-4B` **108.0 tok/s**, `Gemma-4 E4B` / `Nemotron-3.5-Bolt-E4B` **86.3 tok/s** (`3.00 GiB` @ `64K` VMM, fused 0-ULP PLE), `Inkling-2-Mini IQ2_S` **40.3 tok/s** (`9.18 GiB`, 12 GB-ready), `Ternary-Bonsai-2.5-27B PTQ1_0` **16.7 tok/s** (`5.99 GiB`, native Prism FWHT). |
| **Inkling-2-Mini** · UD-IQ4_XS | 1–4 | **1×B70:** **102.94–103.67** plain (**109.93** CLI), **138.59–141.44** DSpark, **191.13–195.23 tok/s** CB100 (**ALL 5 NEW/TIED 1×B70 c3 RECORDS: FIRST 195+ CB100 / 196.30 med100 / FIRST 160+ full `160.26` / 149.17 wall / `225.4 ms` TTFT & FIRST 191+ c1 `191.13`** Mega-Win #62, all 6,144 tokens bit-identical; **250.02** peak code, **222.1 `reasoning-v1` [NEW ALL-TIME 1×B70 WORLD RECORD — FIRST 220+ & `367.73 ms` TTFT!] / 219.8 `code-v1` [NEW 1× code RECORD `+7.2`!]** 1024t LocalMaxxing, **692.89** `W=32` / **669.14+** `c=32`). **2×B70 TP=2:** **245.89 tok/s** cold (**FIRST 245+ TP=2 RECORD `+5.05` & ALL 4 NEW TP=2 DECODE RECORDS: 237.05 med100 / 187.71 full / 174.69 wall**, `166.6 ms` TTFT), **306.71 / peak 307.85** code, **278.5 `code-v1` (Win #62 `276.0`) / 259.8 `reasoning-v1`** 1024t, **1M ctx live**. **4×B70 TP=4 (`INK_TP4`):** **262.16 tok/s** CB100 peak (`259.04` Win #62 `+2.79` vs Win #61), **125.43 tok/s** Plain `M=1` (**`+3.35%` NEW ALL-TIME M=1 WORLD RECORD!**), **336.19 / peak 336.64** code (**ALL-TIME RECORD!**), **257.89** DSpark, **295.4 `code-v1` / 286.5 `reasoning-v1`** (Win #62 `283.3` / `267.3`) 1024t & **326.3** 256t LocalMaxxing (**128/128** verified!), **806.59 tok/s** `2× Split+Pipe W=32` (**NEW ALL-TIME 2× WIDE RECORD!**), **1,524.1** 3K / **1,442.0** 100K prefill, **339.78** @ 60K, **299.95** @ 100K, and **2M context live on 4×B70**! [Quickstart](experiments/own-xpu-runtime/inkling2/QUICKSTART.md) · [Recipe and measurements](repro/inkling-2-mini-iq4xs-ownrt-b70/README.md) |
| **Qwen3.5 4B** · W4A16 | 1 | **191.7 tok/s** on the single-user suite with vLLM XPU. The model’s own draft head proposed three tokens at a time using a 67K-token shortlist. [Recipe and measurements](repro/qwen35-4b-w4a16-b70/README.md) |
| **Gemma 4 26B-A4B** · UD-Q8_K_XL | 1 | **122.2 tok/s** across six prompt classes with a Q4 draft and patched llama.cpp SYCL; **62.15 tok/s** (`f16`) / **61.71 tok/s** (`q8_0`) target-only & **854.1 tok/s** steady / `729.2` cold (**`4.30×`** vs v0.7, **`7.06×`** vs scalar; 77t `641.5 tok/s` `3.22×`) 256t Grouped MoE exact-split XMX prefill natively in `b70_engine v0.8`. [Result and reconstruction guide](repro/gemma4-26b-a4b-q8-b70-125tps-20260701/README.md) |
| **Qwen3.8 27B** · AutoRound INT4 | 2 | **117.5 tok/s** with four-token speculative decoding on vLLM XPU (native `b70_engine v0.8` Q4_K_M exact-split XMX prefill **291.6 tok/s** steady / `276.5` cold, **`+24.0%`** vs v0.7 / **`13.31×`** vs scalar). The guide also reports how speed changes with context and concurrent users. [Recipe and measurements](repro/qwen38-27b-autoround-int4-b70/README.md) |
| **Qwen3.8 Flash-Next** · SC117 IQ3_S | 4 | Compiling the kernels ahead of time brought two fresh servers online **142 seconds sooner** in each matched pair. Decode held at **94.3 tok/s** with 64K context capacity. [Startup and decode measurements](experiments/own-xpu-runtime/research/aot-tp-2026-10-31/RESULT.md) |
| **DeepSeek V4.1 Flash** · UD-IQ2_XXS | 6 | After reading a **194,000-token prompt** in 302 seconds, our engine generated 1,024 tokens at **130.3 tok/s** on that request. Every token matched plain decoding. [Run log](experiments/own-xpu-runtime/data/dsv41-bringup-20261109/round19-serve/t135-summary.txt) |

On a shorter **Inkling** code prompt (`code 319t`–`320t` full EOS), the finale Mega-Win #62 engine (`d2d1c7db82`, 8 hardware-verified `0-ULP` levers `#62A-1`–`#62C-4`: `XSmall3SlmDnStripTail<1,{0,4},2>` TP=4 `M=5..8`, `XWideWoTailK<4,1>` `grf_size<128>` `+35%` `w:attn_output`, Direct-B `XSmallQWideD` L20–23 `XQ`, K-only L3 entry prefetch for Wide `W<=32`, fused single-seq SWA `attn_prep+attn_win` `-40L/step`, coalesced `xlane`+512B DF2 injection, full-chain DPAS-packed DF2 + 1-bar `Conv1Resid` + `3.68×` `sel_score`, and `M=1` parallel router sigmoid+bias fusion, plus `step_local` `-2.7 KiB` outlining; `71/71` new kernels `0 B priv/spill`) sweeps **`15/15` SOLO `ABBAAB` wins** over Win #61 across every topology: `4× B70 TP=4` `Plain M=1` **`125.43 tok/s`** (**`+3.35%` — NEW ALL-TIME `M=1` WORLD RECORD!**), `DF2 code` **`336.19 tok/s`** (`+3.05%`, peak `336.64`), `DF2 p300` **`316.88 tok/s`** (`+3.64%`), `long3k` **`168.25 / pk 169.09`**, `DSpark` **`256.85 / pk 257.89`**, `0.0%` idle CPU, **1,524.1 / 1,506.2 / 1,442.0 tok/s** prefill, **339.78** @ 60K, **299.95** @ 100K, and **live 2M context on 4× B70**; **2× B70 TP=2** **`300.76`** (`+0.66%` SOLO, peak `307.85`), `DSpark` `235.95 / pk 242.64`, **live 1M context**; and `1×B70` `DF2` **`248.90`** (peak `250.02`), `Plain M=1` peak `109.93`, alongside **128/128 LocalMaxxing `verifiedRun: true` submissions** (1×B70 **NEW ALL-TIME WORLD RECORDS** **222.1** `reasoning-v1` [FIRST 220+ ON 1×B70! `367.73 ms` TTFT RECORD!] / **219.8** `code-v1` [`+7.2`!]; 2×B70 TP=2 records **278.5** `code-v1` [Win #62 `276.0`] / **259.8** `reasoning-v1`; 4×B70 TP=4 records **295.4** `code-v1` [**ALL-TIME WORLD RECORD!**] / **286.5** `reasoning-v1` [Win #62 `283.3` / `267.3`] 1024t, **326.3** 256t). The promoted Mega-Win #62 wide engine (`ink_run_multi` `d2d1c7db82`, `6/6` widths `IDENTICAL` vs frozen Win #19 oracle) hits **`806.59 tok/s`** (**`+0.64%` — NEW ALL-TIME `2×B70` WIDE RECORD!**) on `2×B70 Split+Pipe W=32` and **`692.89 tok/s`** (`+1.17%`) on `1×B70 W=32`, building on **669.14+ tok/s** `c=32 @ code/2K` / **596.0 tok/s** HTTP SSE `lmx` matrix, scaling to `~1,338+ tok/s` on 2× B70 DP `c=64`, **460.67 tok/s** `c=16`, **506.90 tok/s** `1600t/2K`, **499.94 tok/s** `3000t/8K RING9=1`, and **1,622.3–1,633 tok/s** wide prefill. [Inkling quickstart](experiments/own-xpu-runtime/inkling2/QUICKSTART.md) · [Inkling scoreboard](experiments/own-xpu-runtime/inkling2/SCOREBOARD.md)

For **video**, our four-card LTX 2.5 setup generated six seconds of new 256 × 256 footage in **5.24 seconds** per continuation, measured in two early, unthrottled windows. [LTX measurements](repro/ltx25-continuation-stream-b70-145f-20261010/README.md) · [MiniMax-H3 video with audio](repro/minimax-h3-pruned-bf16-tp2-b70-20261004/README.md)

The text rates above measure output tokens per second. The linked runs specify the weights, prompt lengths, runtime, and output checks. For installation, each guide says whether someone has reproduced it on a clean machine. [Full package catalog](packages/README.md#model-packages) · [Guide classifications](repro/README.md)

## Find your way around

| If you want to… | Start here |
| --- | --- |
| Run a model on your hardware | [Model guides by card count and runtime](https://neural.download/guides.html) · [Packages in Git](packages/README.md#model-packages) · [Hardware FAQ](docs/faq.md) |
| Explore the lab’s own engines | [Xe engine source and build instructions](experiments/own-xpu-runtime/engine/) · [Inkling performance by context and card count](experiments/own-xpu-runtime/inkling2/SCOREBOARD.md) · [DeepSeek server](https://github.com/steveseguin/deepseek-v4.1-flash-b70) |
| Trace a result back to its evidence | [Model effort index](docs/model-effort-index.md) · [Results and measurements](results/README.md) · [Retained patches](patches/README.md) |
| Pick an experiment | [Model intake queue](model-intake/README.md) · [Optimization guide](docs/model-optimization-guide.md) · [Ideas to investigate](suggestions/README.md) · [External B70, Arc and XPU repositories](suggestions/findings/sources.md#b70-arc-and-xpu-repository-directory) |
| Resume work as a contributor or agent | [Working rules](AGENTS.md) · [Current lab handoff](CURRENT.md) · [Experiment index](experiments/README.md). Check the model’s recorded negative results before retrying an idea. [Inkling example](experiments/own-xpu-runtime/inkling2/DO-NOT-REPEAT.md) |
| Find documentation or machine-readable data | [Documentation index](docs/README.md) · [Package catalog JSON](packages/catalog.json) · [Guide classifications JSON](repro/guide-catalog.json) |

## Community

A rerun on another Intel GPU, a patch, or a well-documented failed experiment is welcome. Include the card, model and quantization, runtime version, exact command, and what you compared. The contribution index credits the people behind each entry and records what the lab has verified.

[How to contribute](CONTRIBUTING.md) · [Contributors and their work](community/README.md#runnable-contribution-index) · [Field reports](community/README.md#field-report-index) · [Community build photos](docs/community-results.md#build-photos)

<details>
<summary>Inside the lab’s four-card B70 host</summary>

<img width="460" alt="Four Intel Arc Pro B70 cards installed in the lab host" src="https://github.com/user-attachments/assets/e6ce5633-17ff-4a73-924d-31dcbc913ede" />

</details>

[License](LICENSE) · [Experimental use](DISCLAIMER.md)
