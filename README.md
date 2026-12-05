# Intel Arc Pro B70 Optimization Lab

**How fast can a local model run on Intel Arc while producing the same answer?** We build and tune inference engines on 32 GB Arc Pro B70 cards, from single-card chat to long-context runs across six GPUs. This is an independent community lab maintained by Steve Seguin.

[Download Prebuilt Binaries & `b70` CLI](https://neural.download/downloads.html) · [Browse model guides](https://neural.download/guides.html) · [Compare results](results/scoreboard.md) · [Meet the contributors](community/README.md#runnable-contribution-index)

## Quick Start (Zero-oneAPI B70 Runtime & `b70` CLI)

One `80.1 MiB` zero-oneAPI Linux release ([`b70-runtime-v0.6-win60`](https://github.com/steveseguin/b70-optimization-lab/releases/tag/b70-runtime-v0.6-win60)) runs **Inkling-2-Mini** (Mega-Win #60) plus **Gemma 4 (dense & 128-expert MoE), Qwen 3.5 / 3.6 / 3.8 (hybrid Gated DeltaNet & MoE), Llama, Mistral, Qwen2, Qwen3/Qwen3-MoE, DeepSeek-R1-Distill, and Phi-3/4** natively on Intel Arc Pro B70 (`b70_engine v0.6` unified `shared/` Xe2 core: FP16 & Q8_0 KV, XMX DPAS prefill, 1×/2×/4× TP, wide batching `--slots 1..32`), with multi-card serving and a built-in Web Dashboard (`/ui`):

```bash
curl -fsSL https://raw.githubusercontent.com/steveseguin/b70-optimization-lab/main/scripts/install-b70.sh | bash
b70 doctor
b70 run inkling-2-mini
b70 serve qwen3.8-27b-q4km --gpus 2      # 2x B70 TP=2 (23.6 tok/s)
b70 serve /path/to/any-model.gguf        # Gemma 4 (dense & MoE), Qwen 3.5/3.6/3.8, Qwen 2/3, Llama, Mistral, Phi-3/4
b70 top     # Live per-card B70 temps, watts, tok/s & TTFT
# For native Gemma 4 MoE or Qwen3/3.5 MoE, see the direct server example below.
b70 ui      # Built-in live Web Dashboard at http://127.0.0.1:8001/ui
```

Or download the single self-contained Linux `x86_64` tarball directly from [GitHub Releases (`b70-runtime-v0.6-win60`)](https://github.com/steveseguin/b70-optimization-lab/releases/tag/b70-runtime-v0.6-win60) or [neural.download/downloads.html](https://neural.download/downloads.html).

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
| **Inkling-2-Mini** · UD-IQ4_XS | 1–4 | **1×B70:** **102.94–103.67** plain (**109.93** CLI), **138.59–141.44** DSpark, **189.56–193.91 tok/s** CB100 (**ALL 4 NEW 1×B70 RECORDS: 194.77 med100 / 158.94 full / 148.04 wall / `225.5 ms` TTFT** Mega-Win #60, all 6,144 tokens bit-identical; **250.02** peak code / **248.14** Win #60 `+1.12%` ABBAAB, **218.0 `reasoning-v1` [NEW 1× WORLD RECORD `+11.3`!] / 212.6 `code-v1` [`347.23 ms` TTFT RECORD!]** 1024t LocalMaxxing, **669.14+** `c=32`). **2×B70 TP=2:** **239.71 tok/s** cold (**ALL 4 NEW TP=2 DECODE RECORDS: 233.42 med100 / 184.99 full / 172.18 wall**, `166.1 ms` TTFT), **304.41 / peak 307.85** code (**NEW 2× CLI RECORD `+2.33%`!**) / **116.56** `M=1` (**ALL-TIME M=1 RECORD!**), **278.5 `code-v1` (NEW ALL-TIME 2× WORLD RECORD `+20.4` overall / `+32.5` code!) / 258.1 `reasoning-v1`** 1024t, **1M ctx live**. **4×B70 TP=4 (`INK_TP4`):** **262.16 tok/s** CB100 (**FIRST 260+ ALL-TIME WORLD RECORD! `267.63` med100 / `209.01` full / `197.20` wall / `137.6 ms` TTFT**!), **336.64** peak code (**ALL-TIME RECORD!**), **257.89** DSpark, **295.4 `code-v1` (ALL-TIME WORLD RECORD!) / 286.5 `reasoning-v1`** 1024t & **326.3** 256t & **1,151.4 / 1,031.4 tok/s** prefill LocalMaxxing records (**110/110** verified!), **1,524.1** 3K / **1,442.0** 100K prefill, **339.78** @ 60K, **299.95** @ 100K, and **2M context live on 4×B70**! [Quickstart](experiments/own-xpu-runtime/inkling2/QUICKSTART.md) · [Recipe and measurements](repro/inkling-2-mini-iq4xs-ownrt-b70/README.md) |
| **Qwen3.5 4B** · W4A16 | 1 | **191.7 tok/s** on the single-user suite with vLLM XPU. The model’s own draft head proposed three tokens at a time using a 67K-token shortlist. [Recipe and measurements](repro/qwen35-4b-w4a16-b70/README.md) |
| **Gemma 4 26B-A4B** · UD-Q8_K_XL | 1 | **122.2 tok/s** across six prompt classes with a Q4 draft and patched llama.cpp SYCL; **62.15 tok/s** (`f16`) / **61.71 tok/s** (`q8_0`) target-only natively in `b70_engine v0.6` (`B70_XMX_PREFILL=1`). [Result and reconstruction guide](repro/gemma4-26b-a4b-q8-b70-125tps-20260701/README.md) |
| **Qwen3.8 27B** · AutoRound INT4 | 2 | **117.5 tok/s** with four-token speculative decoding on vLLM XPU. The guide also reports how speed changes with context and concurrent users. [Recipe and measurements](repro/qwen38-27b-autoround-int4-b70/README.md) |
| **Qwen3.8 Flash-Next** · SC117 IQ3_S | 4 | Compiling the kernels ahead of time brought two fresh servers online **142 seconds sooner** in each matched pair. Decode held at **94.3 tok/s** with 64K context capacity. [Startup and decode measurements](experiments/own-xpu-runtime/research/aot-tp-2026-10-31/RESULT.md) |
| **DeepSeek V4.1 Flash** · UD-IQ2_XXS | 6 | After reading a **194,000-token prompt** in 302 seconds, our engine generated 1,024 tokens at **130.3 tok/s** on that request. Every token matched plain decoding. [Run log](experiments/own-xpu-runtime/data/dsv41-bringup-20261109/round19-serve/t135-summary.txt) |

On a shorter **Inkling** code prompt (`code 319t`–`320t` full EOS), the Mega-Win #60 engine (`9824cb27ce`, 10 hardware-verified `0-ULP` levers `#60A`–`#60E`: `FULLK_32` fused NVFP4 `moe_down+tp2_combine` at `M=2..3`, wide `attn_flash_dec<3,1,1>` + 2-row-block `XWideEJR2`, parallel router sigmoid+bias, fused `df2_o`/`df2_down` `CONV1_RESID` `-10` launches, register-resident `NormBothRegK` + `FinalNormCast16K`, 2-barrier `CtlDownFusedMDirectK<16,3>`, zero-SLM `FfnTailWideNoSlmK<8>` + `FfnTailReuseFastK`, and `WG=768` fused `CtlOut+RMSNorm[+PE]` on top of Wins #49–#59, `24/24`+`11/11` new kernels `0 B priv/spill`) delivers clean `BIT_EXACT` paired `ABBAAB` wins over Win #59 across every topology: `1×B70` `DF2` **`248.14`** (`+1.12%`, `3/3`; `64K+DF2` **`244.04`** `+1.18%`, `3/3`; peak `250.02`), `M=1` `109.63 / pk 109.93`; **2× B70 TP=2** **`304.41 / peak 307.85 tok/s`** (`+2.33%`, `3/3` — **NEW ALL-TIME `2×B70` DF2 CLI RECORD!**), `M=1` **`116.08 / pk 116.56`** (**ALL-TIME M=1 RECORD!**), `DSpark` `235.95 / pk 242.64`, **live 1M context**; and **4× B70 TP=4** **`335.50 / peak 336.64 tok/s`** (**ALL-TIME WORLD RECORD!**), `M=1` **`114.35`** (`+2.93%`, `3/3`), `long3k` **`168.25 / pk 169.09`**, `DSpark` **`256.85 / pk 257.89`**, `0.0%` idle CPU, **1,524.1 / 1,506.2 / 1,442.0 tok/s** prefill, **339.78** @ 60K, **299.95** @ 100K, and **live 2M context on 4× B70**), alongside **110/110 LocalMaxxing `verifiedRun: true` submissions** (4×B70 TP=4 records **295.4** `code-v1` [**ALL-TIME WORLD RECORD!**] / **286.5** `reasoning-v1` 1024t, **326.3** 256t, **1,151.4 / 1,031.4 tok/s** prefill & **256.20 / 235.14 ms** TTFT; 2×B70 TP=2 records **278.5** `code-v1` [**NEW ALL-TIME `2×B70` WORLD RECORD `+20.4` overall / `+32.5` code!**] / **258.1** `reasoning-v1`; 1×B70 records **218.0** `reasoning-v1` [**NEW ALL-TIME `1×B70` WORLD RECORD `+11.3`!**] / **212.6** `code-v1` [**`347.23 ms` TTFT RECORD!**]). The promoted Mega-Win #60 wide engine (`ink_run_multi` `9824cb27ce`, `6/6` widths `IDENTICAL` vs frozen Win #19 oracle) sweeps all wide `ABBAAB` pairs (`code 64t`): **`778.68 / pk 778.70 tok/s`** (`+0.92%`, `3/3`) on `2×B70 Split+Pipe W=32` (`436.58` `W=16`, `+0.68%`), **`618.88 / pk 619.09 tok/s`** (`+1.24%`, `3/3`) on `1×B70 W=32` (`427.52` `W=16` `+1.11%`, `296.79` `W=8` `+0.38%`), building on **669.14+ tok/s** `c=32 @ code/2K` / **596.0 tok/s** HTTP SSE `lmx` matrix, scaling to `~1,338+ tok/s` on 2× B70 DP `c=64`, **460.67 tok/s** `c=16`, **506.90 tok/s** `1600t/2K`, **499.94 tok/s** `3000t/8K RING9=1`, and **1,622.3–1,633 tok/s** wide prefill. [Inkling quickstart](experiments/own-xpu-runtime/inkling2/QUICKSTART.md) · [Inkling scoreboard](experiments/own-xpu-runtime/inkling2/SCOREBOARD.md)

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
