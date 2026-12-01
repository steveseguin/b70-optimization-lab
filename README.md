# Intel Arc Pro B70 Optimization Lab

**How fast can a local model run on Intel Arc while producing the same answer?** We build and tune inference engines on 32 GB Arc Pro B70 cards, from single-card chat to long-context runs across six GPUs. This is an independent community lab maintained by Steve Seguin.

[Browse model guides](https://neural.download/guides.html) · [Compare results](results/scoreboard.md) · [Meet the contributors](community/README.md#runnable-contribution-index)

## Model highlights

| Model | B70s | What we measured |
| --- | ---: | --- |
| **Inkling-2-Mini** · UD-IQ4_XS | 1–4 | **1×B70:** **102.94–103.67** plain (`104.28` CLI), **138.59–141.44** DSpark, **175.22–179.42 tok/s** CB100 (**147.21 full / 137.78 wall** Mega-Win #52, `6.21 s` boot, all 6,144 tokens bit-identical; **241.49 tok/s** code, **198.7 tok/s** 1024t LocalMaxxing RECORD, **663.32 tok/s** `c=32`). **2×B70 TP=2:** **214.41** cold RECORD (`7.79 s` boot), **285.17** peak code, **249.2 `reasoning-v1` / 249.0 `code-v1`** 1024t, **1M ctx live**. **4×B70 TP=4 (`INK_TP4`):** **245.99–246.82 tok/s** cold (`140.5 ms` TTFT, `9.85 s` boot RECORD), **306.13** peak code (`250.45` `M=8`), **270.7 `reasoning-v1` / 254.5 `code-v1`** 1024t & **326.3** 256t & **1,142.7 / 1,028.9 tok/s** prefill (`235.14 ms` code TTFT) LocalMaxxing records (**46/46** verified!), **1,517.3** 3K / **1,442.0** 100K prefill, **339.78** @ 60K, **299.95** @ 100K, and **2M context live on 4×B70**! [Quickstart](experiments/own-xpu-runtime/inkling2/QUICKSTART.md) · [Recipe and measurements](repro/inkling-2-mini-iq4xs-ownrt-b70/README.md) |
| **Qwen3.5 4B** · W4A16 | 1 | **191.7 tok/s** on the single-user suite with vLLM XPU. The model’s own draft head proposed three tokens at a time using a 67K-token shortlist. [Recipe and measurements](repro/qwen35-4b-w4a16-b70/README.md) |
| **Gemma 4 26B-A4B** · UD-Q8_K_XL | 1 | **122.2 tok/s** across six prompt classes with a Q4 draft and patched llama.cpp SYCL. [Result and reconstruction guide](repro/gemma4-26b-a4b-q8-b70-125tps-20260701/README.md) |
| **Qwen3.8 27B** · AutoRound INT4 | 2 | **117.5 tok/s** with four-token speculative decoding on vLLM XPU. The guide also reports how speed changes with context and concurrent users. [Recipe and measurements](repro/qwen38-27b-autoround-int4-b70/README.md) |
| **Qwen3.8 Flash-Next** · SC117 IQ3_S | 4 | Compiling the kernels ahead of time brought two fresh servers online **142 seconds sooner** in each matched pair. Decode held at **94.3 tok/s** with 64K context capacity. [Startup and decode measurements](experiments/own-xpu-runtime/research/aot-tp-2026-10-31/RESULT.md) |
| **DeepSeek V4.1 Flash** · UD-IQ2_XXS | 6 | After reading a **194,000-token prompt** in 302 seconds, our engine generated 1,024 tokens at **130.3 tok/s** on that request. Every token matched plain decoding. [Run log](experiments/own-xpu-runtime/data/dsv41-bringup-20261109/round19-serve/t135-summary.txt) |

On a shorter **Inkling** code prompt (`code 319t`–`320t` full EOS), the Mega-Win #52 engine (`dde107901b`, adding `OutQ6StreamR4K<8>` `M=8` `421 GB/s`, `XSmallQSLM` layers 20–23, `FXLS` dead-store skip `−3.54 MB/step`, and `TP=4` AVX2 `REDUCE4_AVX2_MIN=4096` + cache-line isolated `SyncBarrier` on top of Wins #49–#51) lifts paired ABBA across all 3 topologies (`1×B70` `4-seq` **`187.6 tok/s`**, `haiku128` `186.42`, `code320` up to **241.49 tok/s** c0; **2× B70 TP=2** **`282.96 / peak 285.17 tok/s`** `+0.93%`, `M=8` `+1.43%`, **live 1M context**; **4× B70 TP=4** **`304.16 / peak 306.13 tok/s`** `+1.12%`, `M=8` **`250.05 / peak 250.45`** `+1.49%`, **`9.85 s`** cold boot, `0.0%` idle CPU, **1,517.3 / 1,506.2 / 1,442.0 tok/s** prefill, **339.78** @ 60K, **299.95** @ 100K, and **live 2M context on 4× B70**), alongside **46/46 LocalMaxxing `verifiedRun: true` submissions** (4×B70 TP=4 records **270.7** `reasoning-v1` / **254.5** `code-v1` 1024t, **326.3** 256t, **1,142.7 / 1,028.9 tok/s** prefill & **235.14 ms** code TTFT; 2×B70 TP=2 records **249.2** `reasoning-v1` / **249.0** `code-v1`; 1×B70 **198.7** `reasoning-v1` 1024t record). The Win #42/#43 wide engine (`586f898204`) reaches **663.32 tok/s** (`20.73 tok/s/user`) at `c=32` on 1× B70 (**596.0 tok/s** HTTP SSE `lmx` matrix, `~1,327 tok/s` on 2× B70 DP `c=64`), **492.57 tok/s** at `c=32 @ 3000t/8K RING9=1`, and **1,622.3–1,633 tok/s** wide prefill. [Inkling quickstart](experiments/own-xpu-runtime/inkling2/QUICKSTART.md) · [Inkling scoreboard](experiments/own-xpu-runtime/inkling2/SCOREBOARD.md)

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
