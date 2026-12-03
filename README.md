# Intel Arc Pro B70 Optimization Lab

**How fast can a local model run on Intel Arc while producing the same answer?** We build and tune inference engines on 32 GB Arc Pro B70 cards, from single-card chat to long-context runs across six GPUs. This is an independent community lab maintained by Steve Seguin.

[Download Prebuilt Binaries & `b70` CLI](https://neural.download/downloads.html) · [Browse model guides](https://neural.download/guides.html) · [Compare results](results/scoreboard.md) · [Meet the contributors](community/README.md#runnable-contribution-index)

## Quick Start (Zero-oneAPI B70 Runtime & `b70` CLI)

One `79.5 MiB` zero-oneAPI Linux release ([`b70-runtime-v0.5-win59`](https://github.com/steveseguin/b70-optimization-lab/releases/tag/b70-runtime-v0.5-win59)) runs **Inkling-2-Mini** (Mega-Win #59) plus **Gemma 4 (dense), Qwen 3.5 / 3.8 (hybrid Gated DeltaNet), Llama, Mistral, Qwen2, Qwen3, DeepSeek-R1-Distill, and Phi-3/4** natively on Intel Arc Pro B70 (FP16 & Q8_0 KV, 1×/2×/4× TP), with multi-card serving and a built-in Web Dashboard (`/ui`):

```bash
curl -fsSL https://raw.githubusercontent.com/steveseguin/b70-optimization-lab/main/scripts/install-b70.sh | bash
b70 doctor
b70 run inkling-2-mini
b70 serve qwen3.8-27b-q4km --gpus 2      # 2x B70 TP=2 (23.6 tok/s)
b70 serve /path/to/any-model.gguf        # Gemma 4, Qwen 3.5/3.8, Qwen 2/3, Llama, Mistral, Phi-3/4
b70 top     # Live per-card B70 temps, watts, tok/s & TTFT
b70 ui      # Built-in live Web Dashboard at http://127.0.0.1:8001/ui
```

Or download the single self-contained Linux `x86_64` tarball directly from [GitHub Releases (`b70-runtime-v0.5-win59`)](https://github.com/steveseguin/b70-optimization-lab/releases/tag/b70-runtime-v0.5-win59) or [neural.download/downloads.html](https://neural.download/downloads.html).

## Model highlights

| Model | B70s | What we measured |
| --- | ---: | --- |
| **Inkling-2-Mini** · UD-IQ4_XS | 1–4 | **1×B70:** **102.94–103.67** plain (**109.93** CLI), **138.59–141.44** DSpark, **188.51–192.27 tok/s** CB100 (**ALL 4 NEW 1×B70 RECORDS: 193.20 med100 / 157.61 full / 146.87 wall / `225.7 ms` TTFT** Mega-Win #59, all 6,144 tokens bit-identical; **250.02** peak code [FIRST 250+!] / **249.26** @ 64K+DF2, **206.7 `reasoning-v1` / 205.9 `code-v1`** [NEW `code-v1` RECORD, `349.5 ms` TTFT] 1024t LocalMaxxing, **669.14+** `c=32`). **2×B70 TP=2:** **237.59 tok/s** cold (**ALL 5 NEW TP=2 RECORDS: 231.58 med100 / 183.23 full / 170.83 wall / `165.4 ms` TTFT**), **302.86** peak code (**FIRST 300+!**) / **116.56** `M=1` (**ALL-TIME M=1 RECORD!**), **258.1 `reasoning-v1` (FIRST 255+ / `310.3` tot!) / 249.0 `code-v1`** 1024t, **1M ctx live**. **4×B70 TP=4 (`INK_TP4`):** **259.09 tok/s** CB100 (**ALL 5 NEW ALL-TIME WORLD RECORDS: 265.20 med100 / 205.75 full / 194.27 wall / `137.7 ms` TTFT**!), **336.64** peak code (**ALL-TIME RECORD!**), **257.89** DSpark, **295.4 `code-v1` (ALL-TIME WORLD RECORD! `+25.8` code / `+8.9` overall!) / 286.5 `reasoning-v1`** 1024t & **326.3** 256t & **1,151.4 / 1,031.4 tok/s** prefill LocalMaxxing records (**102/102** verified!), **1,524.1** 3K / **1,442.0** 100K prefill, **339.78** @ 60K, **299.95** @ 100K, and **2M context live on 4×B70**! [Quickstart](experiments/own-xpu-runtime/inkling2/QUICKSTART.md) · [Recipe and measurements](repro/inkling-2-mini-iq4xs-ownrt-b70/README.md) |
| **Qwen3.5 4B** · W4A16 | 1 | **191.7 tok/s** on the single-user suite with vLLM XPU. The model’s own draft head proposed three tokens at a time using a 67K-token shortlist. [Recipe and measurements](repro/qwen35-4b-w4a16-b70/README.md) |
| **Gemma 4 26B-A4B** · UD-Q8_K_XL | 1 | **122.2 tok/s** across six prompt classes with a Q4 draft and patched llama.cpp SYCL. [Result and reconstruction guide](repro/gemma4-26b-a4b-q8-b70-125tps-20260701/README.md) |
| **Qwen3.8 27B** · AutoRound INT4 | 2 | **117.5 tok/s** with four-token speculative decoding on vLLM XPU. The guide also reports how speed changes with context and concurrent users. [Recipe and measurements](repro/qwen38-27b-autoround-int4-b70/README.md) |
| **Qwen3.8 Flash-Next** · SC117 IQ3_S | 4 | Compiling the kernels ahead of time brought two fresh servers online **142 seconds sooner** in each matched pair. Decode held at **94.3 tok/s** with 64K context capacity. [Startup and decode measurements](experiments/own-xpu-runtime/research/aot-tp-2026-10-31/RESULT.md) |
| **DeepSeek V4.1 Flash** · UD-IQ2_XXS | 6 | After reading a **194,000-token prompt** in 302 seconds, our engine generated 1,024 tokens at **130.3 tok/s** on that request. Every token matched plain decoding. [Run log](experiments/own-xpu-runtime/data/dsv41-bringup-20261109/round19-serve/t135-summary.txt) |

On a shorter **Inkling** code prompt (`code 319t`–`320t` full EOS), the Mega-Win #59 engine (`e031f99056`, lowered TP=4/TP=2 host-staging sync threshold `#59B-v2`, fused wide softcap+argmax `#59E` [`nl >= 8`], zero-priv/zero-spill loop-mix `#59G` [standard + wide], and Tier-2 in-place scratch NVFP4 scale-pack `#59J` [`20/20` layers on `1×B70 64K+DF2`, `0 B` weight VRAM] on top of Wins #49–#58) sweeps `10/11` standard paired `ABBAAB` suites (`30/33` pairs, `11/11 BIT_EXACT`) and `5/5` wide `ABBAAB` suites (`15/15` pairs): `1×B70` `DF2` **`249.98 / pk 250.02`** (`+0.42%` **FIRST 250+ `1×B70` RECORD!**; `64K+DF2` **`249.26`** `+0.58%` via `#59J`), `M=1` `109.63 / pk 109.93`; **2× B70 TP=2** **`301.25 / peak 302.86 tok/s`** (`+0.65%` **FIRST 300+ `2×B70` RECORD!**), `M=1` **`116.08 / pk 116.56`** (**ALL-TIME M=1 RECORD!**), `DSpark` `235.95 / pk 242.64`, **live 1M context**; and **4× B70 TP=4** **`335.50 / peak 336.64 tok/s`** (`+2.09%` **NEW ALL-TIME WORLD RECORD!**), `M=1` **`113.84`** (`+4.05%`), `long3k` **`168.25 / pk 169.09`**, `DSpark` **`256.85 / pk 257.89`**, `0.0%` idle CPU, **1,524.1 / 1,506.2 / 1,442.0 tok/s** prefill, **339.78** @ 60K, **299.95** @ 100K, and **live 2M context on 4× B70**), alongside **102/102 LocalMaxxing `verifiedRun: true` submissions** (4×B70 TP=4 records **295.4** `code-v1` [**ALL-TIME WORLD RECORD! `+25.8` code / `+8.9` overall!**] / **286.5** `reasoning-v1` 1024t, **326.3** 256t, **1,151.4 / 1,031.4 tok/s** prefill & **256.20 / 235.14 ms** TTFT; 2×B70 TP=2 records **258.1** `reasoning-v1` [**FIRST 255+ / `310.3` tot!**] / **249.0** `code-v1`; 1×B70 records **206.7** `reasoning-v1` / **205.9** `code-v1` [**ALL-TIME `1×B70 code-v1` RECORD!**, `693.4` pref / `349.5 ms` code TTFT]). The promoted Mega-Win #59 wide engine (`ink_run_multi` `e031f99056`, `6/6` widths `IDENTICAL` vs frozen Win #19 oracle) sweeps `5/5` wide `ABBAAB` suites (`15/15` pairs): **`670.98 / pk 671.31 tok/s`** (`+0.61%`, `3/3`) on `2×B70 Split+Pipe W=32`, **`537.65 / pk 538.31 tok/s`** (`+0.24%`, `3/3`) on `1×B70 W=32` (building on **669.14 tok/s** `c=32 @ code/2K` / **596.0 tok/s** HTTP SSE `lmx` matrix, scaling to `~1,338 tok/s` on 2× B70 DP `c=64`, **460.67 tok/s** `c=16`, **506.90 tok/s** `1600t/2K`, **499.94 tok/s** `3000t/8K RING9=1`, and **1,622.3–1,633 tok/s** wide prefill). [Inkling quickstart](experiments/own-xpu-runtime/inkling2/QUICKSTART.md) · [Inkling scoreboard](experiments/own-xpu-runtime/inkling2/SCOREBOARD.md)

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
