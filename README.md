# Intel Arc Pro B70 Optimization Lab

**How fast can a local model run on Intel Arc while producing the same answer?** We build and tune inference engines on 32 GB Arc Pro B70 cards, from single-card chat to long-context runs across six GPUs. This is an independent community lab maintained by Steve Seguin.

[Download Prebuilt Binaries & `b70` CLI](https://neural.download/downloads.html) · [Browse model guides](https://neural.download/guides.html) · [Compare results](results/scoreboard.md) · [Meet the contributors](community/README.md#runnable-contribution-index)

## Quick Start (Zero-oneAPI B70 Runtime & `b70` CLI)

One `82.0 MiB` zero-oneAPI Linux release ([`b70-runtime-v0.7-win61`](https://github.com/steveseguin/b70-optimization-lab/releases/tag/b70-runtime-v0.7-win61)) runs **Inkling-2-Mini** (Mega-Win #61) plus **Gemma 4 (dense & 128-expert MoE), Qwen 3.5 / 3.6 / 3.8 (hybrid Gated DeltaNet & MoE), Llama, Mistral, Qwen2, Qwen3/Qwen3-MoE, DeepSeek-R1-Distill, and Phi-3/4** natively on Intel Arc Pro B70 (`b70_engine v0.7` unified `shared/` Xe2 core: FP16 & Q8_0 KV, in-flight exact-split Xe2 XMX DPAS prefill up to **`8.88×`** faster on Qwen3.8-27B Q4_K_M & **`1.38×`** on Gemma-4-26B-A4B, 1×/2×/4× TP, wide batching `--slots 1..32`), with multi-card serving and a built-in Web Dashboard (`/ui`):

```bash
curl -fsSL https://raw.githubusercontent.com/steveseguin/b70-optimization-lab/main/scripts/install-b70.sh | bash
b70 doctor
b70 run inkling-2-mini
b70 serve qwen3.8-27b-q4km --gpus 2      # 2x B70 TP=2 (23.6 tok/s, 230 tok/s XMX prefill)
b70 serve /path/to/model.gguf            # CLI selects the backend; see the MoE note below
b70 top     # Live per-card B70 temps, watts, tok/s & TTFT
b70 ui      # Built-in live Web Dashboard at http://127.0.0.1:8001/ui
```

Or download the single self-contained Linux `x86_64` tarball directly from [GitHub Releases (`b70-runtime-v0.7-win61`)](https://github.com/steveseguin/b70-optimization-lab/releases/tag/b70-runtime-v0.7-win61) or [neural.download/downloads.html](https://neural.download/downloads.html).

### Serve a native MoE model directly

The v0.6 and v0.7 bundles support Gemma 4 MoE, Qwen3-MoE and Qwen3.5-MoE in `b70_engine`, but `b70 serve` in CLI 0.5.0 and 0.6.0 selects the `llama-server` adapter for these models. This includes the built-in `gemma4` alias for Gemma 4 26B-A4B. To use the native engine, run the bundled server from the extracted release directory. For example, with the already-downloaded Gemma 4 GGUF and an idle card 0:

```bash
python3 serve/universal_server.py \
  --engine-bin bin/b70_engine --tokhelper bin/tokhelper \
  --model /path/to/gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf \
  --card 0 --host 127.0.0.1 --port 8001
```

The direct server exposes the OpenAI-compatible API on localhost without going through the `b70` dashboard.

## Model highlights

| Model | B70s | What we measured |
| --- | ---: | --- |
| **Inkling-2-Mini** · UD-IQ4_XS | 1–4 | **1×B70:** **102.94–103.67** plain (**109.93** CLI), **138.59–141.44** DSpark, **190.34–194.36 tok/s** CB100 (**ALL 5 NEW 1×B70 c3 RECORDS: 195.35 med100 / 159.52 full / 148.55 wall / `225.4 ms` TTFT & FIRST 190+ c1 `190.34`** Mega-Win #61, all 6,144 tokens bit-identical; **250.02** peak code / **248.90** Win #61 `+0.39%` ABBAAB, **218.0 `reasoning-v1` / 212.6 `code-v1` [`347.23 ms` TTFT RECORD!]** 1024t LocalMaxxing, **669.14+** `c=32`). **2×B70 TP=2:** **240.84 tok/s** cold (**FIRST 240+ TP=2 RECORD [`241.01` on `a75fc3ec95`] & ALL 4 NEW TP=2 DECODE RECORDS: 234.55 med100 / 185.65 full / 172.89 wall**, `166.3 ms` TTFT, `12.98 s` boot), **306.71 / peak 307.85** code (`+0.64%` Win #61), **278.5 `code-v1` / 259.8 `reasoning-v1` [NEW 2× `reasoning-v1` & `291.09 ms` TTFT RECORD!]** 1024t, **1M ctx live**. **4×B70 TP=4 (`INK_TP4`):** **262.16 tok/s** CB100 peak (`256.25` Win #61 `8c76e143b7`), **122.20 / peak 123.01** Plain `M=1` (**`+10.28%` NEW ALL-TIME M=1 WORLD RECORD!**), **336.64** peak code (**ALL-TIME RECORD!**), **257.89** DSpark, **295.4 `code-v1` / 286.5 `reasoning-v1`** (Win #61 **`285.7` / `343.0` tot / `1,140.5` pref**) 1024t & **326.3** 256t LocalMaxxing (**122/122** verified!), **802.85 / pk 803.31 tok/s** `2× Split+Pipe W=32` (**FIRST 800+ ON 2×B70!**), **1,524.1** 3K / **1,442.0** 100K prefill, **339.78** @ 60K, **299.95** @ 100K, and **2M context live on 4×B70**! [Quickstart](experiments/own-xpu-runtime/inkling2/QUICKSTART.md) · [Recipe and measurements](repro/inkling-2-mini-iq4xs-ownrt-b70/README.md) |
| **Qwen3.5 4B** · W4A16 | 1 | **191.7 tok/s** on the single-user suite with vLLM XPU. The model’s own draft head proposed three tokens at a time using a 67K-token shortlist. [Recipe and measurements](repro/qwen35-4b-w4a16-b70/README.md) |
| **Gemma 4 26B-A4B** · UD-Q8_K_XL | 1 | **122.2 tok/s** across six prompt classes with a Q4 draft and patched llama.cpp SYCL; **62.15 tok/s** (`f16`) / **61.71 tok/s** (`q8_0`) target-only & **197.6 tok/s** (`1.38×`, `19.42 TFLOPS`) 256t exact-split XMX prefill natively in `b70_engine v0.7`. [Result and reconstruction guide](repro/gemma4-26b-a4b-q8-b70-125tps-20260701/README.md) |
| **Qwen3.8 27B** · AutoRound INT4 | 2 | **117.5 tok/s** with four-token speculative decoding on vLLM XPU (native `b70_engine v0.7` Q4_K_M exact-split XMX prefill **229.7 tok/s**, **`8.88×`** vs v0.6 / `10.45×` vs XMX=0). The guide also reports how speed changes with context and concurrent users. [Recipe and measurements](repro/qwen38-27b-autoround-int4-b70/README.md) |
| **Qwen3.8 Flash-Next** · SC117 IQ3_S | 4 | Compiling the kernels ahead of time brought two fresh servers online **142 seconds sooner** in each matched pair. Decode held at **94.3 tok/s** with 64K context capacity. [Startup and decode measurements](experiments/own-xpu-runtime/research/aot-tp-2026-10-31/RESULT.md) |
| **DeepSeek V4.1 Flash** · UD-IQ2_XXS | 6 | After reading a **194,000-token prompt** in 302 seconds, our engine generated 1,024 tokens at **130.3 tok/s** on that request. Every token matched plain decoding. [Run log](experiments/own-xpu-runtime/data/dsv41-bringup-20261109/round19-serve/t135-summary.txt) |

On a shorter **Inkling** code prompt (`code 319t`–`320t` full EOS), the Mega-Win #61 engine (`a75fc3ec95` + alignment/outlining polish `8c76e143b7`, 9 hardware-verified `0-ULP` FMA & `-DINK_NO_FMA` levers `#61A`–`#61D`: `M=1` NVFP4 `SEP_PACK` `moe_gate_up` `K9_9SG` [`+55.6%` TP4 256 / `+49.1%` TP4 320], loop-free 1-barrier `M=2..4` `K9_9SG_M24`, dynamic Wide `WGT ∈ {128..1024}` + folded `WidePrepDirectK` + PE-only `xw_split` `-80L`, accepted-prefix deferred DF2 injection, `ConvSide0PackedTileHalfK` + DPAS-packed `df2_qkv`/`df2_ffn_gus`, 1-chunk short `df2_attn`, fused `mix_out+ctl_down`, Wide `RmsPeNoPrivK`+`MixPeNoPrivK`, and `CtlDownWideTok4TiledK<16,3,false>`, plus 11 Codex static safety fixes, `__builtin_assume_aligned` 128-bit vector loads, and `Engine::step_local` outlining `336.7 → 322.1 KiB`, all `0 B priv/spill`) delivers clean `BIT_EXACT` SOLO `ABBAAB` wins over Win #60 across every topology: `4× B70 TP=4` `Plain M=1` **`122.20 / peak 123.01 tok/s`** (**`+10.28%` — NEW ALL-TIME `M=1` WORLD RECORD!**) alongside **`335.50 / peak 336.64 tok/s`** DF2 (**ALL-TIME WORLD RECORD!**), `long3k` **`168.25 / pk 169.09`**, `DSpark` **`256.85 / pk 257.89`**, `0.0%` idle CPU, **1,524.1 / 1,506.2 / 1,442.0 tok/s** prefill, **339.78** @ 60K, **299.95** @ 100K, and **live 2M context on 4× B70**; **2× B70 TP=2** **`306.71 / peak 307.85 tok/s`** (`+0.64%`), `DSpark` `235.95 / pk 242.64`, **live 1M context**; and `1×B70` `DF2` **`248.90`** (`+0.39%`; `haiku` **`196.00`** `+0.42%`; `64K+DF2` **`244.48`** `+0.37%`; peak `250.02`), `Plain M=1` `104.10` (`+0.71%`; peak `109.93`), alongside **122/122 LocalMaxxing `verifiedRun: true` submissions** (4×B70 TP=4 records **295.4** `code-v1` [**ALL-TIME WORLD RECORD!**] / **286.5** `reasoning-v1` [Win #61 **`285.7` / `343.0` tot / `1,140.5` pref**] 1024t, **326.3** 256t; 2×B70 TP=2 records **278.5** `code-v1` / **259.8** `reasoning-v1` [**NEW ALL-TIME `2×` `reasoning-v1` & `291.09 ms` TTFT RECORD!**]; 1×B70 records **218.0** `reasoning-v1` / **212.6** `code-v1` [**`347.23 ms` TTFT RECORD!**]). The promoted Mega-Win #61 wide engine (`ink_run_multi` `8c76e143b7`, `6/6` widths `IDENTICAL` vs frozen Win #19 oracle) hits SOLO `ABBAAB` wins (`code 64t`): **`802.85 / pk 803.31 tok/s`** (**`+1.29%` — FIRST 800+ tok/s ON 2×B70!**) on `2×B70 Split+Pipe W=32` (`449.15` `W=16`, `+1.38%`), **`668.04 / pk 668.57 tok/s`** (`+3.46%`) on `1×B70 W=32` (`451.03` `W=16`, `+1.49%`), building on **669.14+ tok/s** `c=32 @ code/2K` / **596.0 tok/s** HTTP SSE `lmx` matrix, scaling to `~1,338+ tok/s` on 2× B70 DP `c=64`, **460.67 tok/s** `c=16`, **506.90 tok/s** `1600t/2K`, **499.94 tok/s** `3000t/8K RING9=1`, and **1,622.3–1,633 tok/s** wide prefill. [Inkling quickstart](experiments/own-xpu-runtime/inkling2/QUICKSTART.md) · [Inkling scoreboard](experiments/own-xpu-runtime/inkling2/SCOREBOARD.md)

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
