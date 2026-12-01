# Intel Arc Pro B70 Optimization Lab

**How fast can a local model run on Intel Arc while producing the same answer?** We build and tune inference engines on 32 GB Arc Pro B70 cards, from single-card chat to long-context runs across six GPUs. This is an independent community lab maintained by Steve Seguin.

[Browse model guides](https://neural.download/guides.html) · [Compare results](results/scoreboard.md) · [Meet the contributors](community/README.md#runnable-contribution-index)

## Model highlights

| Model | B70s | What we measured |
| --- | ---: | --- |
| **Inkling-2-Mini** · UD-IQ4_XS | 1–4 | **1×B70:** **102.94–103.67** plain (`104.28` CLI), **138.59–141.44** DSpark, **175.35–179.42 tok/s** DFlash2 on 12 cold prompts (`6.18–6.33 s` boot, all 6,144 tokens bit-identical; **241.49 tok/s** code, **197.7 tok/s** 1024t LocalMaxxing, **663.32 tok/s** `c=32`). **2×B70 TP=2:** **213.15** cold (`7.73 s` boot), **281.68** peak code, **249.0 `code-v1` / 243.4 `reasoning-v1`** 1024t, **1M ctx live**. **4×B70 TP=4 (`INK_TP4`):** **246.82 tok/s** cold (`140.5 ms` TTFT, `10.05 s` boot), **306.13** peak code, **270.7 `reasoning-v1` / 254.5 `code-v1`** 1024t & **326.3** 256t & **1,142.7 tok/s** prefill (`257.28 ms` TTFT) LocalMaxxing records (**39/39** verified!), **1,517.3** 3K / **1,442.0** 100K prefill, **339.78** @ 60K, **299.95** @ 100K, and **2M context live on 4×B70**! [Quickstart](experiments/own-xpu-runtime/inkling2/QUICKSTART.md) · [Recipe and measurements](repro/inkling-2-mini-iq4xs-ownrt-b70/README.md) |
| **Qwen3.5 4B** · W4A16 | 1 | **191.7 tok/s** on the single-user suite with vLLM XPU. The model’s own draft head proposed three tokens at a time using a 67K-token shortlist. [Recipe and measurements](repro/qwen35-4b-w4a16-b70/README.md) |
| **Gemma 4 26B-A4B** · UD-Q8_K_XL | 1 | **122.2 tok/s** across six prompt classes with a Q4 draft and patched llama.cpp SYCL. [Result and reconstruction guide](repro/gemma4-26b-a4b-q8-b70-125tps-20260701/README.md) |
| **Qwen3.8 27B** · AutoRound INT4 | 2 | **117.5 tok/s** with four-token speculative decoding on vLLM XPU. The guide also reports how speed changes with context and concurrent users. [Recipe and measurements](repro/qwen38-27b-autoround-int4-b70/README.md) |
| **Qwen3.8 Flash-Next** · SC117 IQ3_S | 4 | Compiling the kernels ahead of time brought two fresh servers online **142 seconds sooner** in each matched pair. Decode held at **94.3 tok/s** with 64K context capacity. [Startup and decode measurements](experiments/own-xpu-runtime/research/aot-tp-2026-10-31/RESULT.md) |
| **DeepSeek V4.1 Flash** · UD-IQ2_XXS | 6 | After reading a **194,000-token prompt** in 302 seconds, our engine generated 1,024 tokens at **130.3 tok/s** on that request. Every token matched plain decoding. [Run log](experiments/own-xpu-runtime/data/dsv41-bringup-20261109/round19-serve/t135-summary.txt) |

On a shorter **Inkling** code prompt (`code 319t`–`320t` full EOS), the Mega-Win #51 engine (`2511afcb8e`, combining half-SLM tile-tightened `XSmall3SlmGu`, `G2` K-group folded dense/WO, `OutQ6StreamK<2..5>`, and `RouterKSplitKernel<2..7>` on top of Win #49's `7.0×` DF2 load `6.18–10.05 s` cold boot) reaches **241.49 tok/s** with lossless DFlash2 on 1× B70 (`+2.10%` vs Win #50A / `+4.92%` vs Win #48, `M=8` `225.25`, `haiku` `180.07`, `M=1` plain `104.28`, `4-seq` `183.7`, **168.0 tok/s** @ 60K), **280.78 / peak 281.68 tok/s** on **2× B70 TP=2** (**live 1M context**), and **304.73 / peak 306.13 tok/s** on **4× B70 TP=4** (`INK_TP4`, zero P2P/pinned memory, `0.0%` idle CPU, **1,517.3 / 1,506.2 / 1,442.0 tok/s** 3K/36K/100K prefill, **339.78 tok/s** @ 60K, **299.95 tok/s** @ 100K, and **live 2M context on 4× B70**), alongside **39/39 LocalMaxxing `verifiedRun: true` submissions** (4×B70 TP=4 all-time records **270.7** `reasoning-v1` / **254.5** `code-v1` 1024t, **326.3** 256t, **1,142.7 tok/s** prefill & **257.28 ms** TTFT; 2×B70 TP=2 records **249.0** `code-v1` / **243.4** `reasoning-v1` 1024t; 1×B70 **197.7** 1024t). The Win #42/#43 wide engine (`586f898204`) reaches **663.32 tok/s** (`20.73 tok/s/user`) at `c=32` on 1× B70 (**596.0 tok/s** HTTP SSE `lmx` matrix, `~1,327 tok/s` on 2× B70 DP `c=64`), **492.57 tok/s** at `c=32 @ 3000t/8K RING9=1`, and **1,622.3–1,633 tok/s** wide prefill. [Inkling quickstart](experiments/own-xpu-runtime/inkling2/QUICKSTART.md) · [Inkling scoreboard](experiments/own-xpu-runtime/inkling2/SCOREBOARD.md)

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
