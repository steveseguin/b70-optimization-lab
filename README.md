# Intel Arc Pro B70 Optimization Lab

**How fast can a local model run on Intel Arc while producing the same answer?** We build and tune inference engines on 32 GB Arc Pro B70 cards, from single-card chat to long-context runs across six GPUs. This is an independent community lab maintained by Steve Seguin.

[Browse model guides](https://neural.download/guides.html) · [Compare results](results/scoreboard.md) · [Meet the contributors](community/README.md#runnable-contribution-index)

## Model highlights

| Model | B70s | What we measured |
| --- | ---: | --- |
| **Inkling-2-Mini** · UD-IQ4_XS | 1–4 | **1×B70:** **102.94–103.67** plain (`105.90` CLI c3), **138.59–141.44** DSpark, **175.60–179.27 tok/s** CB100 (**180.48 med100 / 147.59 full / 138.10 wall** Mega-Win #54, **`6.19 s` boot**, all 6,144 tokens bit-identical; **241.49** code, **198.7 `reasoning-v1` / 198.6 `code-v1`** 1024t LocalMaxxing RECORDS, **663.32** `c=32`). **2×B70 TP=2:** **226.54 tok/s** cold RECORD (`+5.81%`, **174.56 full / `166.3 ms` TTFT**), **289.75** peak code / **110.74** `M=1`, **249.2 / 249.0** 1024t, **1M ctx live**. **4×B70 TP=4 (`INK_TP4`):** **248.11 tok/s** CB100 (**254.26 med100 / 196.36 full / 185.83 wall / `138.1 ms` TTFT** ALL-TIME RECORDS!), **324.82** peak code (**264.66** `M=8`, **109.29** `M=1`), **270.7 `reasoning-v1` / 268.2 `code-v1`** 1024t & **326.3** 256t & **1,151.4 / 1,031.4 tok/s** prefill (`256.20 / 235.14 ms` TTFT) LocalMaxxing records (**62/62** verified!), **1,524.1** 3K / **1,442.0** 100K prefill, **339.78** @ 60K, **299.95** @ 100K, and **2M context live on 4×B70**! [Quickstart](experiments/own-xpu-runtime/inkling2/QUICKSTART.md) · [Recipe and measurements](repro/inkling-2-mini-iq4xs-ownrt-b70/README.md) |
| **Qwen3.5 4B** · W4A16 | 1 | **191.7 tok/s** on the single-user suite with vLLM XPU. The model’s own draft head proposed three tokens at a time using a 67K-token shortlist. [Recipe and measurements](repro/qwen35-4b-w4a16-b70/README.md) |
| **Gemma 4 26B-A4B** · UD-Q8_K_XL | 1 | **122.2 tok/s** across six prompt classes with a Q4 draft and patched llama.cpp SYCL. [Result and reconstruction guide](repro/gemma4-26b-a4b-q8-b70-125tps-20260701/README.md) |
| **Qwen3.8 27B** · AutoRound INT4 | 2 | **117.5 tok/s** with four-token speculative decoding on vLLM XPU. The guide also reports how speed changes with context and concurrent users. [Recipe and measurements](repro/qwen38-27b-autoround-int4-b70/README.md) |
| **Qwen3.8 Flash-Next** · SC117 IQ3_S | 4 | Compiling the kernels ahead of time brought two fresh servers online **142 seconds sooner** in each matched pair. Decode held at **94.3 tok/s** with 64K context capacity. [Startup and decode measurements](experiments/own-xpu-runtime/research/aot-tp-2026-10-31/RESULT.md) |
| **DeepSeek V4.1 Flash** · UD-IQ2_XXS | 6 | After reading a **194,000-token prompt** in 302 seconds, our engine generated 1,024 tokens at **130.3 tok/s** on that request. Every token matched plain decoding. [Run log](experiments/own-xpu-runtime/data/dsv41-bringup-20261109/round19-serve/t135-summary.txt) |

On a shorter **Inkling** code prompt (`code 319t`–`320t` full EOS), the Mega-Win #54 engine (`ddd54face1`, adding `INK_TP_NFF_SPLIT=1` `n_ff`-split row/col-parallel MoE TP `576+576` TP=2 / `320+320+256+256` TP=4 eliminating Binomial expert-routing skew on top of Wins #49–#53) sets all-time records on every TP topology: `1×B70` `M=1` **`105.75–105.90` c3**, `6.19 s` boot, `code320` up to **241.49** c0; **2× B70 TP=2** **`288.69 / peak 289.75 tok/s`** (`+1.48%` NEW RECORD, **`110.40 / pk 110.74`** `M=1` `+4.31%` ALL-TIME M=1 RECORD, **live 1M context**); and **4× B70 TP=4** **`322.09 / peak 324.82 tok/s`** (`+3.83%` **NEW ALL-TIME RECORD >324!**, `M=8` **`264.16 / pk 264.66`** `+2.85%`, `M=1` **`109.00 / pk 109.29`** `+2.69%`, `0.0%` idle CPU, **1,524.1 / 1,506.2 / 1,442.0 tok/s** prefill, **339.78** @ 60K, **299.95** @ 100K, and **live 2M context on 4× B70**), alongside **62/62 LocalMaxxing `verifiedRun: true` submissions** (4×B70 TP=4 records **270.7** `reasoning-v1` / **268.2** `code-v1` 1024t, **326.3** 256t, **1,151.4 / 1,031.4 tok/s** prefill & **256.20 / 235.14 ms** TTFT; 2×B70 TP=2 records **249.2** `reasoning-v1` / **249.0** `code-v1`; 1×B70 records **198.7** `reasoning-v1` / **198.6** `code-v1` / **`689.6`** `code-v1` prefill / `350.13 ms` code TTFT). The Win #42/#43 wide engine (`586f898204`) reaches **663.32 tok/s** (`20.73 tok/s/user`) at `c=32` on 1× B70 (**596.0 tok/s** HTTP SSE `lmx` matrix, `~1,327 tok/s` on 2× B70 DP `c=64`), **492.57 tok/s** at `c=32 @ 3000t/8K RING9=1`, and **1,622.3–1,633 tok/s** wide prefill. [Inkling quickstart](experiments/own-xpu-runtime/inkling2/QUICKSTART.md) · [Inkling scoreboard](experiments/own-xpu-runtime/inkling2/SCOREBOARD.md)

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
