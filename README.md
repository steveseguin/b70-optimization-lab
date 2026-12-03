# Intel Arc Pro B70 Optimization Lab

**How fast can a local model run on Intel Arc while producing the same answer?** We build and tune inference engines on 32 GB Arc Pro B70 cards, from single-card chat to long-context runs across six GPUs. This is an independent community lab maintained by Steve Seguin.

[Download Prebuilt Binaries & `b70` CLI](https://neural.download/downloads.html) · [Browse model guides](https://neural.download/guides.html) · [Compare results](results/scoreboard.md) · [Meet the contributors](community/README.md#runnable-contribution-index)

## Quick Start (One Unified Zero-oneAPI Release & `b70` CLI v0.3.1)

One `78.9 MiB` zero-oneAPI Linux bundle ([`b70-runtime-v0.3-win57`](https://github.com/steveseguin/b70-optimization-lab/releases/tag/b70-runtime-v0.3-win57)) ships **both** our flagship **Inkling-2-Mini** engine (Mega-Win #57) AND our **Universal Xe2 multi-architecture engine** (`b70_engine` for `llama`, `qwen2`, `qwen3`, `phi3` with FP16 & Q8_0 KV) sharing one Intel SYCL runtime — managed automatically by `b70` with multi-card serving and a built-in Web Dashboard (`/ui`):

```bash
curl -fsSL https://raw.githubusercontent.com/steveseguin/b70-optimization-lab/main/scripts/install-b70.sh | bash
b70 doctor
b70 run inkling-2-mini
b70 serve /path/to/Qwen3-14B-Q4_K_M.gguf --quality balanced   # native Xe2 b70_engine (Q8_0 KV)
b70 top     # Live per-card B70 temps, watts, tok/s & TTFT
b70 ui      # Built-in live Web Dashboard at http://127.0.0.1:8001/ui
```

Or download the single self-contained Linux `x86_64` tarball directly from [GitHub Releases (`b70-runtime-v0.3-win57`)](https://github.com/steveseguin/b70-optimization-lab/releases/tag/b70-runtime-v0.3-win57) or [neural.download/downloads.html](https://neural.download/downloads.html).

**Upgrading an existing installation?** After updating the CLI, run `b70 pull --engine-only` before trying new models or multi-card options. Updating `b70` alone can leave it using an older runtime. This command updates the runtime without downloading model weights again. Run `b70 doctor` to verify the bundle name matches the linked release.

## Model highlights

| Model | B70s | What we measured |
| --- | ---: | --- |
| **Inkling-2-Mini** · UD-IQ4_XS | 1–4 | **1×B70:** **102.94–103.67** plain (**109.93** CLI), **138.59–141.44** DSpark, **187.10–191.50 tok/s** CB100 (**FIRST 190+! 192.26 med100 / 157.01 full [FIRST 155+!] / 146.34 wall [FIRST 145+!] / `225.4 ms` TTFT** Mega-Win #58 RECORDS, all 6,144 tokens bit-identical; **249.41** code, **206.7 `reasoning-v1` [FIRST 200+ `1×B70`!] / 198.6 `code-v1`** [`349.99 ms` TTFT] 1024t LocalMaxxing RECORDS, **669.14** `c=32`). **2×B70 TP=2:** **235.62 tok/s** cold RECORD (**228.66 med100 / 181.53 full / 169.26 wall**), **299.71** peak code / **116.56** `M=1` (**ALL-TIME M=1 RECORD!**), **253.9 `reasoning-v1` (FIRST 250+!) / 249.0 `code-v1`** 1024t, **1M ctx live**. **4×B70 TP=4 (`INK_TP4`):** **255.42 tok/s** CB100 (**FIRST 255+! 261.17 med100 [FIRST 260+!] / 202.96 full / 191.75 wall / `137.9 ms` TTFT** ALL-TIME RECORDS!), **332.62** peak code (**ALL-TIME RECORD!**), **257.89** DSpark, **286.5 `reasoning-v1` (FIRST 285+!) / 269.6 `code-v1`** 1024t & **326.3** 256t & **1,151.4 / 1,031.4 tok/s** prefill LocalMaxxing records (**94/94** verified!), **1,524.1** 3K / **1,442.0** 100K prefill, **339.78** @ 60K, **299.95** @ 100K, and **2M context live on 4×B70**! [Quickstart](experiments/own-xpu-runtime/inkling2/QUICKSTART.md) · [Recipe and measurements](repro/inkling-2-mini-iq4xs-ownrt-b70/README.md) |
| **Qwen3.5 4B** · W4A16 | 1 | **191.7 tok/s** on the single-user suite with vLLM XPU. The model’s own draft head proposed three tokens at a time using a 67K-token shortlist. [Recipe and measurements](repro/qwen35-4b-w4a16-b70/README.md) |
| **Gemma 4 26B-A4B** · UD-Q8_K_XL | 1 | **122.2 tok/s** across six prompt classes with a Q4 draft and patched llama.cpp SYCL. [Result and reconstruction guide](repro/gemma4-26b-a4b-q8-b70-125tps-20260701/README.md) |
| **Qwen3.8 27B** · AutoRound INT4 | 2 | **117.5 tok/s** with four-token speculative decoding on vLLM XPU. The guide also reports how speed changes with context and concurrent users. [Recipe and measurements](repro/qwen38-27b-autoround-int4-b70/README.md) |
| **Qwen3.8 Flash-Next** · SC117 IQ3_S | 4 | Compiling the kernels ahead of time brought two fresh servers online **142 seconds sooner** in each matched pair. Decode held at **94.3 tok/s** with 64K context capacity. [Startup and decode measurements](experiments/own-xpu-runtime/research/aot-tp-2026-10-31/RESULT.md) |
| **DeepSeek V4.1 Flash** · UD-IQ2_XXS | 6 | After reading a **194,000-token prompt** in 302 seconds, our engine generated 1,024 tokens at **130.3 tok/s** on that request. Every token matched plain decoding. [Run log](experiments/own-xpu-runtime/data/dsv41-bringup-20261109/round19-serve/t135-summary.txt) |

On a shorter **Inkling** code prompt (`code 319t`–`320t` full EOS), the Mega-Win #58 engine (`94d6e57f70`, partial NVFP4 scale-pack admission `#58A` [`42/44` visits on `1×B70 64K+DF2`, `+6.85%`], fused DF2 QKV `#58B` [`15→5`], zero-priv mix-save + dup-save skip `#58C` [`10,496 B→0 B`], and zero-priv `ApoDc/RtNoPrivK` `#58D` [`256 B→0 B`] on top of Wins #49–#57) sweeps `10/10` paired `ABBAAB` suites strictly positive (`29/30` pairs, `BIT_EXACT`): `1×B70` `M=1` **`109.63 / pk 109.93`** (`+0.17%`), `code320` **`249.35 / pk 249.41`** (`+0.69%` NEW `1×B70` RECORD; `64K+DF2` **`247.12 / pk 247.27`** `+6.85%`); **2× B70 TP=2** **`297.68 / peak 299.71 tok/s`** (`+1.10%` NEW `2×B70` RECORD!), `M=1` **`116.08 / pk 116.56`** (**NEW ALL-TIME M=1 RECORD!**), `DSpark` `235.95 / pk 242.64`, **live 1M context**; and **4× B70 TP=4** **`331.99 / peak 332.62 tok/s`** (`+2.16%` **NEW ALL-TIME WORLD RECORD!**), `long3k` **`168.25 / pk 169.09`** (`+2.13%` **NEW ALL-TIME LONG RECORD!**), `DSpark` **`256.85 / pk 257.89`** (`+2.56%` **NEW ALL-TIME DSPARK RECORD!**), `M=1` `112.59 / pk 113.23` (`+2.73%`), `0.0%` idle CPU, **1,524.1 / 1,506.2 / 1,442.0 tok/s** prefill, **339.78** @ 60K, **299.95** @ 100K, and **live 2M context on 4× B70**), alongside **94/94 LocalMaxxing `verifiedRun: true` submissions** (4×B70 TP=4 records **286.5** `reasoning-v1` [**FIRST 285+!**] / **269.6** `code-v1` 1024t, **326.3** 256t, **1,151.4 / 1,031.4 tok/s** prefill & **256.20 / 235.14 ms** TTFT; 2×B70 TP=2 records **253.9** `reasoning-v1` [**FIRST 250+!**] / **249.0** `code-v1`; 1×B70 records **206.7** `reasoning-v1` [**FIRST 200+ `1×B70`!** `804.3` pref] / **198.6** `code-v1` / **`349.99 ms`** code TTFT). The promoted Wide Win #57 engine (`ink_run_multi` `86c0c94756`) sets all 4 new `1×B70` wide records: **669.14 tok/s** (`20.91 tok/s/user`) at `c=32 @ code/2K` (**596.0 tok/s** HTTP SSE `lmx` matrix, scaling to `~1,338 tok/s` on 2× B70 DP `c=64`), **460.67 tok/s** (`28.79/u`) at `c=16`, **506.90 tok/s** (**FIRST 500+!**) at `c=32 @ 1600t/2K`, **499.94 tok/s** at `c=32 @ 3000t/8K RING9=1`, and **1,622.3–1,633 tok/s** wide prefill. [Inkling quickstart](experiments/own-xpu-runtime/inkling2/QUICKSTART.md) · [Inkling scoreboard](experiments/own-xpu-runtime/inkling2/SCOREBOARD.md)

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
