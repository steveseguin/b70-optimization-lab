# Intel Arc Pro B70 Optimization Lab

**How fast can a local model run on Intel Arc while producing the same answer?** We build and tune inference engines on 32 GB Arc Pro B70 cards, from single-card chat to long-context runs across six GPUs. This is an independent community lab maintained by Steve Seguin.

[Download Prebuilt Binaries & `b70` CLI](https://neural.download/downloads.html) · [Browse model guides](https://neural.download/guides.html) · [Compare results](results/scoreboard.md) · [Meet the contributors](community/README.md#runnable-contribution-index)

## Quick Start (Zero-oneAPI All-in-One Binary Release)

Run our custom Mega-Win #57 Intel Arc Pro B70 engine (`engine-inkling2-win57` — bundles Intel SYCL + Level Zero UR runtime libs, **no Intel oneAPI install required**) or any local GGUF model via universal `llama-server` fallback:

```bash
curl -fsSL https://raw.githubusercontent.com/steveseguin/b70-optimization-lab/main/scripts/install-b70.sh | bash
b70 doctor
b70 run inkling-2-mini
b70 top     # Live per-card B70 temps, watts, tok/s & TTFT
```

Or download the self-contained Linux `x86_64` tarball directly from [GitHub Releases (`engine-inkling2-win57`)](https://github.com/steveseguin/b70-optimization-lab/releases/tag/engine-inkling2-win57) or [neural.download/downloads.html](https://neural.download/downloads.html).

## Model highlights

| Model | B70s | What we measured |
| --- | ---: | --- |
| **Inkling-2-Mini** · UD-IQ4_XS | 1–4 | **1×B70:** **102.94–103.67** plain (**108.65** CLI c3 / **108.35** c1), **138.59–141.44** DSpark, **178.46–182.05 tok/s** CB100 (**FIRST 182+! 183.34 med100 / 149.87 full / 140.09 wall [FIRST 140+!] / `225.9 ms` TTFT** Mega-Win #57 RECORDS, all 6,144 tokens bit-identical; **241.49** code, **198.7 `reasoning-v1` / 198.6 `code-v1`** [`349.99 ms` TTFT] 1024t LocalMaxxing RECORDS, **663.32** `c=32`). **2×B70 TP=2:** **234.31 tok/s** cold RECORD (**228.66 med100 / 181.53 full [FIRST 180+!] / 169.26 wall**), **295.23** peak code (**FIRST 295+!**) / **115.25** `M=1` (**ALL-TIME M=1 RECORD!**), **253.9 `reasoning-v1` (FIRST 250+!) / 249.0 `code-v1`** 1024t, **1M ctx live**. **4×B70 TP=4 (`INK_TP4`):** **249.85–253.09 tok/s** CB100 (**258.92 med100 / 201.34 full / 190.32 wall / `137.9 ms` TTFT** ALL-TIME RECORDS!), **330.93** peak code (**FIRST 330+ ALL-TIME RECORD!**), **286.5 `reasoning-v1` (FIRST 285+!) / 269.6 `code-v1`** 1024t & **326.3** 256t & **1,151.4 / 1,031.4 tok/s** prefill LocalMaxxing records (**86/86** verified!), **1,524.1** 3K / **1,442.0** 100K prefill, **339.78** @ 60K, **299.95** @ 100K, and **2M context live on 4×B70**! [Quickstart](experiments/own-xpu-runtime/inkling2/QUICKSTART.md) · [Recipe and measurements](repro/inkling-2-mini-iq4xs-ownrt-b70/README.md) |
| **Qwen3.5 4B** · W4A16 | 1 | **191.7 tok/s** on the single-user suite with vLLM XPU. The model’s own draft head proposed three tokens at a time using a 67K-token shortlist. [Recipe and measurements](repro/qwen35-4b-w4a16-b70/README.md) |
| **Gemma 4 26B-A4B** · UD-Q8_K_XL | 1 | **122.2 tok/s** across six prompt classes with a Q4 draft and patched llama.cpp SYCL. [Result and reconstruction guide](repro/gemma4-26b-a4b-q8-b70-125tps-20260701/README.md) |
| **Qwen3.8 27B** · AutoRound INT4 | 2 | **117.5 tok/s** with four-token speculative decoding on vLLM XPU. The guide also reports how speed changes with context and concurrent users. [Recipe and measurements](repro/qwen38-27b-autoround-int4-b70/README.md) |
| **Qwen3.8 Flash-Next** · SC117 IQ3_S | 4 | Compiling the kernels ahead of time brought two fresh servers online **142 seconds sooner** in each matched pair. Decode held at **94.3 tok/s** with 64K context capacity. [Startup and decode measurements](experiments/own-xpu-runtime/research/aot-tp-2026-10-31/RESULT.md) |
| **DeepSeek V4.1 Flash** · UD-IQ2_XXS | 6 | After reading a **194,000-token prompt** in 302 seconds, our engine generated 1,024 tokens at **130.3 tok/s** on that request. Every token matched plain decoding. [Run log](experiments/own-xpu-runtime/data/dsv41-bringup-20261109/round19-serve/t135-summary.txt) |

On a shorter **Inkling** code prompt (`code 319t`–`320t` full EOS), the Mega-Win #57 engine (`86c0c94756`, clean-sweep 4-lever barrier/SLM-free all-8 TP combine, DF2 conv+residual fuse `−2.21 MB/draft`, 5-layer batched DF2 injection `15→2` launches, and zero-priv `RmsNorm3NoPrivK` `8,960 B→0 B` + lazy-template cleanup `138→137 MiB` on top of Wins #49–#56) hits `8/9` positive paired `ABBAAB` suites bit-identically: `1×B70` `M=1` **`108.29 / pk 108.35`** c1 (`+0.35%`, c3 `check-exact` **`108.65`** `code` / `189.3` `4-seq`!), `code320` **`238.96`** c1 (`+0.30%`) / **241.49** c0; **2× B70 TP=2** **`294.76 / peak 295.23 tok/s`** (`+1.55%` **FIRST 295+ TP=2 RECORD!**), `M=1` **`114.13 / pk 115.25`** (**NEW ALL-TIME M=1 RECORD!**), `DSpark` `216.08 / pk 216.28` (`+1.42%`), **live 1M context**; and **4× B70 TP=4** **`330.24 / peak 330.93 tok/s`** (`+1.05%` **FIRST 330+ ALL-TIME RECORD!**), `long3k` **`166.56 / pk 167.11`** (`+0.98%` **NEW ALL-TIME RECORD!**), `DSpark` `233.11 / pk 233.68`, `M=1` `114.53–114.92`, `0.0%` idle CPU, **1,524.1 / 1,506.2 / 1,442.0 tok/s** prefill, **339.78** @ 60K, **299.95** @ 100K, and **live 2M context on 4× B70**), alongside **86/86 LocalMaxxing `verifiedRun: true` submissions** (4×B70 TP=4 records **286.5** `reasoning-v1` [**+9.1! FIRST 285+!**] / **269.6** `code-v1` 1024t, **326.3** 256t, **1,151.4 / 1,031.4 tok/s** prefill & **256.20 / 235.14 ms** TTFT; 2×B70 TP=2 records **253.9** `reasoning-v1` [**FIRST 250+!**] / **249.0** `code-v1`; 1×B70 records **198.7** `reasoning-v1` / **198.6** `code-v1` / `689.6` prefill / **`349.99 ms`** code TTFT). The Win #42/#43 wide engine (`586f898204`) reaches **663.32 tok/s** (`20.73 tok/s/user`) at `c=32` on 1× B70 (**596.0 tok/s** HTTP SSE `lmx` matrix, `~1,327 tok/s` on 2× B70 DP `c=64`), **492.57 tok/s** at `c=32 @ 3000t/8K RING9=1`, and **1,622.3–1,633 tok/s** wide prefill. [Inkling quickstart](experiments/own-xpu-runtime/inkling2/QUICKSTART.md) · [Inkling scoreboard](experiments/own-xpu-runtime/inkling2/SCOREBOARD.md)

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
