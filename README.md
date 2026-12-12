# Intel Arc Pro B70 Optimization Lab

**Arcane** runs local AI models on 32 GB Intel Arc Pro B70 cards. Use `b70` to download weights, chat in a terminal or serve a model and a multimodal dashboard on one port. The [native Xe2 engine](arcane/README.md) uses SYCL, ESIMD and XMX.

[Quickstart](#60-second-quickstart) · [API examples](#try-the-apis) · [Supported architectures](#supported-architectures) · [Quality modes](#choose-a-quality-mode) · [Build from source](arcane/README.md#from-this-checkout) · [Contribute](CONTRIBUTING.md)

On the [v1.6 release benchmark](#intel-arc-pro-b70-benchmarks), Qwen4-35B-A3B XeBit4 with DFlash-2 averaged **306.1 tokens/s on one B70** and **473.4 tokens/s on four** in Lossless mode.

## 60-second quickstart

Start with one B70 on Ubuntu 24.04 x86-64, an Intel GPU driver with Level Zero, Python 3 and `curl`. The [installer](scripts/install-b70.sh) sets up the CLI. The [prebuilt v1.6 bundle](https://github.com/steveseguin/b70-optimization-lab/releases/tag/arcane-v1.6-universal) includes the runtime libraries, so you can skip oneAPI. Allow extra time for the first download.

```bash
curl -fsSL https://raw.githubusercontent.com/steveseguin/b70-optimization-lab/main/scripts/install-b70.sh | bash
export PATH="$HOME/.local/bin:$PATH"
b70 doctor
b70 pull qwen3.5-4b --vision
b70 run qwen3.5-4b --prompt "Explain a solar eclipse in one sentence."
b70 serve qwen3.5-4b --port 8001
```

`pull` fetches the runtime, Q4_K_M weights and matching vision projector. `run` answers once and exits. Omit `--prompt` for interactive chat and type `/exit` when done. `serve` stays in the foreground until you press **Ctrl+C**.

Open the [dashboard](http://127.0.0.1:8001/ui) and check [worker health](http://127.0.0.1:8001/health). For a first image test, install Pillow (`python3-pil`), drop a screenshot into **Multimodal Quick-Test** and ask “What text do you see?” In a second terminal, `b70 ui` prints the URL and `b70 top` shows per-card statistics.

**Already have weights?** Use `b70 serve /path/to/model.gguf` or, for Qwen4 XeBit4 or full BF16, `b70 serve /path/to/qwen4-checkpoint`. Run `b70 list` for the [catalog](cli/b70_cli/catalog.py) and local models.

### Try the APIs

In a second terminal, run `curl -fsS http://127.0.0.1:8001/health` and check that the model is ready. The default loopback server needs no API key. **OpenAI and Ollama chat work with v1.6.**

```bash
# OpenAI chat
curl -fsS http://127.0.0.1:8001/v1/chat/completions --json '{"model":"qwen3.5-4b","messages":[{"role":"user","content":"Say hello."}],"max_tokens":128}'
# Ollama chat
curl -fsS http://127.0.0.1:8001/api/chat --json '{"model":"qwen3.5-4b","messages":[{"role":"user","content":"Say hello."}],"stream":false}'
```

**Anthropic Messages** requires the [current engine and server](arcane/README.md#use-your-build-with-b70), as do Ollama `/api/generate`, native video and audio transcription.

```bash
curl -fsS http://127.0.0.1:8001/v1/messages --json '{"model":"qwen3.5-4b","max_tokens":128,"messages":[{"role":"user","content":"Say hello."}]}'
```

### Connect Open WebUI

These URLs assume both programs share the host network.

| Connection | Base URL | Client settings |
| --- | --- | --- |
| OpenAI | `http://127.0.0.1:8001/v1` | Select the ID from `GET /v1/models`. Choose **Native** function calling on tool-capable models. |
| Ollama | `http://127.0.0.1:8001` | Discover models with `GET /api/tags` and `POST /api/show`. Chat streams by default. |
| Speech to text | `http://127.0.0.1:8001/v1` | Choose OpenAI transcription with an [audio helper](arcane/README.md#audio-on-the-main-port) on the current server. |

OpenAI chat accepts `tools` and `tool_choice`. The client executes calls streamed as `delta.tool_calls`. Check `tool_dialect` at `/health`.

### Multimodal inputs

| Input | How to enable it | What reaches the model |
| --- | --- | --- |
| Images | Keep the matching `mmproj-*.gguf` beside the weights. On a compatible single slot, the CLI attaches it automatically. Use `--no-vision` to disable it. | Native image embeddings, or OCR and descriptions via `--vision-helper` on a text model. |
| Video | Install FFmpeg and send `video_url`. Check `native_video` at `/health`. | Qwen4 and Qwen3.5-family video workers encode ordered frame pairs. Other vision paths get labeled stills. |
| Audio | Start the current server with `--audio-helper asr`. Send `input_audio` in chat or upload a file to `POST /v1/audio/transcriptions`. | A speech helper supplies text. Add `--video-audio` to include the soundtrack of a clip. |

[Media formats and request bodies](arcane/README.md#http-and-multimodal-inputs) · [Troubleshooting](arcane/README.md#troubleshooting) · [Downloads](https://neural.download/downloads.html) · [Model guides](https://neural.download/guides.html)

## Choose a quality mode

Use `--quality` with `b70 run` or `b70 serve`. Lossless compares against plain decoding of the **same checkpoint and quantization**. Changing the weights changes the reference.

| Mode | KV cache | Effect on output |
| --- | --- | --- |
| **Lossless** · `--quality lossless` | Full FP16 | Default. The unchanged target verifies draft tokens using strict arithmetic. Use this mode for exact-token comparisons. |
| **Balanced** · `--quality balanced` | Usually Q8_0 | Lossy. Reduces cache memory. Inkling keeps FP16 KV but can change expert arithmetic and multi-card sums. |
| **Speed** · `--quality speed` | As in Balanced | Lossy. Qwen4 can relax draft acceptance or prune experts. Throughput depends on the prompt. |

Use `--strict-quality` to reject a fallback. Check `mode` and `kv` at `/health` for the effective settings.

## Intel Arc Pro B70 benchmarks

**Arcane v1.6-universal · Lossless · single-user decode in tokens/s**

Each value averages three fixed prompts (code, math and prose), with a fresh process per prompt, a 256-token output cap and temperature 0. The prompts used 48–89 tokens of the 8,192-token context window. A dash marks an unmeasured configuration.

| Model | Weights | Draft method | 1× B70 | 2× B70 | 4× B70 |
| --- | --- | --- | ---: | ---: | ---: |
| Qwen4-35B-A3B | XeBit4 | DFlash-2 | **306.1** | **395.9** | **473.4** |
| Qwen4-35B-A3B | UD-Q4_K_XL | DFlash-2 | 252.8 | 329.5 | — |
| Qwen4-35B-A3B | GSQ-RCO-IQ3_S | DFlash-2 | 197.9 | 279.6 | — |
| Inkling-2-Mini | UD-IQ4_XS | DFlash-2 | 165.4 | — | 244.2 |
| Qwen3.8-27B | Q4_K_M | MTP | 54.3 | 84.5 | — |
| Gemma-4 26B-A4B | UD-Q8_K_XL | MTP | 122.1 | 151.1 | — |

All 33 combinations tested across the three quality modes completed with zero new GPU faults. The sweep skipped four-card Qwen4 BF16 because the checkpoint was unavailable. The [benchmark script](scripts/bench_arcane_v16_chart_sweep.py) lists the exact drafts and flags.

[Per-prompt measurements](docs/release-notes/arcane-v1.6-sweep-receipts.json) · [Release notes and checksums](docs/release-notes/arcane-v1.6-universal.md) · [Lab scoreboard](results/scoreboard.md)

<details>
<summary>Compare Balanced and Speed on the same v1.6 prompts and view the full chart</summary>

Each cell shows **Balanced / Speed** decode tokens/s. The sweep measured Speed only for Qwen4. Two IQ3_S math responses in Speed mode ended early (250 tokens on one card and 239 on two).

| Model and weights | 1× B70 | 2× B70 | 4× B70 |
| --- | ---: | ---: | ---: |
| Qwen4 XeBit4 | 333.2 / 387.1 | 416.3 / 525.1 | 510.2 / 592.3 |
| Qwen4 UD-Q4_K_XL | 274.0 / 315.1 | 385.8 / 457.9 | — |
| Qwen4 GSQ-RCO-IQ3_S | 341.2 / 333.1 | 423.2 / 426.0 | — |
| Inkling-2-Mini UD-IQ4_XS | 175.3 / — | — | 275.7 / — |
| Qwen3.8-27B Q4_K_M | 73.2 / — | 104.7 / — | — |
| Gemma-4 26B-A4B UD-Q8_K_XL | 122.3 / — | 145.6 / — | — |

The middle panel shows a separate long-context test with 128,000 input tokens and a 192-token output cap.

![Arcane v1.6 single-user decode by model, quality mode and B70 count, including the separate 128K test](docs/assets/arcane-v1.6-b70-qwen4-chart.png)

</details>

## Supported architectures

The [current engine](arcane/README.md#supported-models) recognizes **17 GGUF architecture keys**. Several models share a key. Only `qwen4exp` also loads a **safetensors** target directory. The table covers source builds, including features added after v1.6. Weights are examples, and available features depend on the checkpoint.

| Model family | GGUF architecture keys | Weights | Drafting and native media |
| --- | --- | --- | --- |
| Qwen4-35B-A3B | `qwen4exp` | UD-Q4_K_XL, GSQ-RCO-IQ3_S, or XeBit4 / BF16 safetensors | Block 40 with optional 1207 MTP weights, or DFlash-2 + DDTree. Images and video. |
| Inkling-2-Mini | `inkling2`, `inkling2_loop` | UD-IQ4_XS, IQ2_S, mixed NVFP4 experts | DFlash-2 and images on one slot. |
| Qwen3.5 / 3.6 / 3.8, Ornith-1.5 | `qwen35`, `qwen35moe` | Q4_K_M, Q8_0 | Embedded `nextn` or external MTP. Images and video with a compatible projector. |
| Ternary-Bonsai-2.5-27B | `qwen35` | Prism PTQ1_0 and PQ2_0 | Embedded MTP on one card. |
| Gemma-4 26B-A4B, 12B, E4B | `gemma4` | Mixed GGUF including UD-Q8_K_XL | Matching assistant MTP. 12B supports images. |
| GLM-4.7-Flash, DeepSeek-Coder-V2-Lite | `glm4moelite`, `deepseek2` | UD-Q4_K_XL, Q4_K_M | [Absorbed-latent FlashMLA](arcane/include/kernels/attention/xe2_mla_attn.hpp) and PromptLookup. |
| LFM3, LFM2 / 2.5, LFM2-VL | `lfm3`, `lfm2`, `lfm2moe` | NVFP4, Q8_0, Q2_K | PromptLookup. LFM2-VL supports images. |
| Llama, Qwen2, Qwen3, Qwen3 MoE, Phi3, MiniCPM5 | `llama`, `qwen2`, `qwen3`, `qwen3moe`, `phi3`, `minicpm5` | Dense and MoE GGUF, including Q4_K_M | PromptLookup on one slot. |

**Quantization.** The [tensor format table](arcane/README.md#weight-formats) lists standard blocks, K-quants (`Q2_K` through `Q6_K`), I-quants (`IQ1` through `IQ4`), NVFP4, Prism and XeBit4. A filename such as `Q4_K_M` describes a mix of tensor formats.

**Drafting.** [PromptLookup, multi-token prediction (MTP) and DFlash-2](arcane/README.md#drafting) propose tokens from repeated text, a prediction head or a separate model. Choose one method. On eligible Qwen4 text requests DDTree lets the target check multiple DFlash-2 continuations at once.

<details>
<summary>See model-specific B70 measurements and exactness checks</summary>

The [current source](arcane/src/models/) includes models and features added after v1.6. The 16-series tests below used development builds and different prompts. Look up each test ID in the [experiment tracker](notes/2026-12-06-master-tracker-and-north-star.md). Rates are Lossless decode unless labeled otherwise.

| Model | Native architecture | B70 evidence |
| --- | --- | --- |
| Qwen4-35B-A3B | Hybrid attention and four hyper-connection streams | [16X](docs/release-notes/arcane-v1.6x-qwen4-ink-p2p-receipts.json) · 4× XeBit4 processed a 10,240-token prompt at 6,341.5 tok/s **prefill**. |
| Inkling-2-Mini | Looped mixture of experts (MoE) | [16V](docs/release-notes/arcane-v1.6v-xebit4-ink-dpas-receipts.json) · With DFlash-2, all 128 tokens matched across 1, 2 and 4 cards. |
| Ornith-1.5-35B-A3B | Qwen3.5 MoE with embedded MTP | [16U](docs/release-notes/arcane-v1.6u-shexp-vit-fp16-receipts.json) · Q4_K_M, MTP depth 2, 220.29 tok/s on 2× and 237.54 on 4×. |
| Qwen3.8-27B | Gated DeltaNet and full attention | [16T](docs/release-notes/arcane-v1.6t-p2p-push-receipts.json) · 4× Q4_K_M + MTP averaged 122.62 tok/s on code and math with P2P push off. |
| Gemma-4 26B-A4B, 12B, E4B | MoE and dense models | [15A–15S](docs/release-notes/arcane-v1.6-universal.md) · 26B MTP, 12B image input and bit-exact E4B per-layer embedding fusion. |
| GLM-4.7-Flash | Multi-head latent attention (MLA) MoE | 16F · 4× UD-Q4_K_XL, 137.84 tok/s over 128 tokens. [16W](docs/release-notes/arcane-v1.6w-mla-bonsai-receipts.json) · 1×, 1,089.5 tok/s **prefill** at 256 tokens. |
| DeepSeek-Coder-V2-Lite | [MLA MoE](arcane/src/models/mla_moe_graph.hpp) | 16F · 4× Q4_K_M, 208.35 tok/s. All 128 tokens matched one-card decoding. |
| Ternary-Bonsai-2.5-27B | PTQ1_0 ternary weights | [16W](docs/release-notes/arcane-v1.6w-mla-bonsai-receipts.json) · 1×, 21.09 tok/s plain and 43.89 with MTP depth 3. [16Y](docs/release-notes/arcane-v1.6y-ptq1-xmx-serving-receipts.json) measured 678.3 tok/s **Balanced prefill** at 256 tokens. |
| LFM3-1.7B | NVFP4, short convolution and attention | 16K · 1× with `--lookup 5`, 199.60 tok/s on code and 137.78 on refactoring. Both matched 129/129 tokens. |
| LFM2-VL-1.6B | SigLIP2 vision encoder | [16S](docs/release-notes/arcane-v1.6s-vit-gdn-receipts.json) · 1× cold image encoding took 121 ms with Q8_0 and 96 ms with Q2_K. Both read the 512 × 512 OCR sample exactly. |
| MiniCPM5-2B | Dense transformer | 16I · 2× Q4_K_M with peer transfers, 154.28 tok/s. All 128 tokens matched one-card decoding. |
| Llama, Qwen3, Phi | [Dense GGUF](arcane/src/models/dense_graph.hpp) | Native dispatch for `llama`, `qwen3` and `phi3`. No comparable release sweep. |

</details>

## Build and contribute

Start with [CPU-only tests](CONTRIBUTING.md#cpu-only-checks) on a machine with Python 3, Git and a C++20 compiler. For engine work, choose a build from the repository root with Intel oneAPI installed.

```bash
source /opt/intel/oneapi/setvars.sh
bash arcane/scripts/build_dev.sh  # portable spir64 for quick iteration
B70_REUSE_OBJ=1 bash arcane/scripts/build.sh arcane/build/b70_engine  # B70 validation
```

The [seven translation units](arcane/ARCHITECTURE.md#dispatch-and-translation-units) let the B70 build reuse unchanged model code. Follow the [developer workflow](CONTRIBUTING.md#develop-arcane) to check kernels and [try your build with the CLI](arcane/README.md#use-your-build-with-b70).

## How Arcane uses Xe2

**Direct GPU peer-to-peer (P2P) transfers** use Level Zero to read peer memory over PCIe. On Qwen4, one [fused kernel](arcane/include/runtime/tp_p2p_hc_fused.hpp) sums the cards’ partial results, combines four hyper-connection (HC) streams and applies RMS normalization without a round trip through host RAM.

**Unified paged KV** reserves a contiguous address range for the key/value cache. The [hardware MMU maps 2 MiB pages](arcane/include/runtime/xe2_vmm_kv.hpp) as the sequence grows. Single-card tests configured 262,144 positions for Qwen4 and LFM3 and 524,288 (512K) for Inkling. The [LFM3 test](https://github.com/steveseguin/b70-optimization-lab/commit/62b642c357bba9d678f9572f4403dd79024a850a) recorded 1.23 GiB without reporting how many positions were occupied. [Memory use at full context remains open.](https://github.com/steveseguin/b70-optimization-lab/issues/212)

**Multimodal inference** uses Xe2 XMX matrix engines and DPAS instructions for the [vision transformer (ViT)](arcane/include/kernels/dpas/xe2_vit_ops.hpp). [Native video](docs/release-notes/arcane-v1.6q-video-receipts.json) encodes frame pairs and preserves their order with 3D rotary positions. A separate [automatic speech recognition (ASR) helper](docs/release-notes/arcane-v1.6r-preproc-audio-receipts.json) runs Whisper or Qwen3-ASR on Intel XPU or CPU and passes the transcript to the language model.

## Find your way around

| Goal | Start here |
| --- | --- |
| Run a model | [Hardware FAQ](docs/faq.md) · [Model packages](packages/README.md#model-packages) · [Reproduction guides](repro/README.md) |
| Build or extend Arcane | [Architecture](arcane/ARCHITECTURE.md) · [Build script](arcane/scripts/build.sh) · [Kernels](arcane/include/kernels/) · [CLI](cli/b70_cli/) |
| Verify a result | [Results](results/README.md) · [Model effort index](docs/model-effort-index.md) · [Patches](patches/README.md) · [Documentation](docs/README.md) |
| Work on an experiment | [Current handoff](CURRENT.md) · [Working rules](AGENTS.md) · [Experiments](experiments/README.md) · [Optimization guide](docs/model-optimization-guide.md) |
| Suggest a model or technique | [Intake queue](model-intake/README.md) · [Ideas](suggestions/README.md) · [External B70, Arc and XPU repositories](suggestions/findings/sources.md#b70-arc-and-xpu-repository-directory) |
| Use the data | [Package catalog JSON](packages/catalog.json) · [Guide classifications JSON](repro/guide-catalog.json) |

<details>
<summary>Earlier releases, result packets and other lab runtimes</summary>

- **Arcane** · [v1.5 release](https://github.com/steveseguin/b70-optimization-lab/releases/tag/arcane-v1.5-universal) · [v1.2 chart](docs/assets/arcane-v1.2-b70-qwen4-chart.png) · [Earlier Xe engine](experiments/own-xpu-runtime/engine/)
- **Qwen4 LocalMaxxing** · [4× XeBit4](data/localmaxxing-qwen4-35b-a3b-xebit4-b70-4x-tp4-v11-20261207.json) · [4× UD-Q4_K_XL](data/localmaxxing-qwen4-35b-a3b-ud-q4kxl-b70-4x-tp4-v11-20261207.json)
- **Inkling-2-Mini** · [Quickstart](experiments/own-xpu-runtime/inkling2/QUICKSTART.md) · [Recipe](repro/inkling-2-mini-iq4xs-ownrt-b70/README.md) · [Scoreboard](experiments/own-xpu-runtime/inkling2/SCOREBOARD.md) · [Negative results](experiments/own-xpu-runtime/inkling2/DO-NOT-REPEAT.md)
- **Other text benchmarks** · [Qwen3.5 4B W4A16](repro/qwen35-4b-w4a16-b70/README.md) · [Qwen3.8 27B INT4](repro/qwen38-27b-autoround-int4-b70/README.md) · [Flash-Next startup](experiments/own-xpu-runtime/research/aot-tp-2026-10-31/RESULT.md) · [Gemma 4 26B Q8](repro/gemma4-26b-a4b-q8-b70-125tps-20260701/README.md)
- **DeepSeek V4.1 Flash** · [Six-card run](experiments/own-xpu-runtime/data/dsv41-bringup-20261109/round19-serve/t135-summary.txt) · [Server](https://github.com/steveseguin/deepseek-v4.1-flash-b70)
- **Video generation** · [LTX 2.5](repro/ltx25-continuation-stream-b70-145f-20261010/README.md) · [MiniMax-H3](repro/minimax-h3-pruned-bf16-tp2-b70-20261004/README.md)

</details>

## Community

Steve Seguin maintains this independent community lab. Reruns on other Intel GPUs, patches and failed experiments are welcome. Include the GPU count, model and quantization, runtime version, exact command and what you compared.

[How to contribute](CONTRIBUTING.md) · [Contributors and their work](community/README.md#runnable-contribution-index) · [Field reports](community/README.md#field-report-index) · [Community build photos](docs/community-results.md#build-photos)

<details>
<summary>Inside the lab’s four-card B70 host</summary>

<img width="460" alt="Four Intel Arc Pro B70 cards installed in the lab host" src="https://github.com/user-attachments/assets/e6ce5633-17ff-4a73-924d-31dcbc913ede" />

</details>

[License](LICENSE) · [Experimental use](DISCLAIMER.md)
