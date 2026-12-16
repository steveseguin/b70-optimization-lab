# Intel Arc Pro B70 Optimization Lab

**Arcane** runs local AI models on Intel Arc Pro B70 GPUs. Use the [b70 CLI](cli/README.md)
to download a model, chat in a terminal or serve an API and browser dashboard on
one port. This lab also keeps the source code, test inputs and results behind each release.

| I want to… | Start here |
| --- | --- |
| Try a model | [Quickstart](#60-second-quickstart) · [CLI guide](cli/README.md) · [FAQ](docs/faq.md) |
| Check my hardware | [Intel GPU support matrix](docs/intel-gpu-support-matrix.md) · [Windows port and validation plan](docs/windows-port-and-validation-plan.md) · [Multiple GPUs](cli/README.md#multiple-gpus) |
| Connect an app | [API examples](#try-the-apis) · [Open WebUI](#connect-open-webui) · [Constrained JSON](docs/faq.md#constrained-json) · [Images, video and audio](#multimodal-inputs) |
| Compare models | [Supported architectures](#supported-architectures) · [Quality modes](#choose-a-quality-mode) · [Measured performance](#intel-arc-pro-b70-benchmarks) |
| Work on the engine | [Directory map](DIRECTORY_MAP.md) · [Architecture](#how-arcane-uses-xe2) · [Build](arcane/README.md#from-this-checkout) · [Contribute](CONTRIBUTING.md) |

## 60-second quickstart

Start with one B70, Ubuntu 24.04 x86-64, an Intel GPU driver with Level Zero,
Python 3 and curl. The [prebuilt v2.1 bundle](https://github.com/steveseguin/b70-optimization-lab/releases/tag/arcane-v2.1-universal)
includes the Intel runtime libraries. Allow extra time for the first download.

**1. Install the CLI and check the machine.** If you already have a checkout, use
`bash scripts/install-b70.sh` in place of the first line.

```bash
curl -fsSL https://raw.githubusercontent.com/steveseguin/b70-optimization-lab/main/scripts/install-b70.sh | bash
export PATH="$HOME/.local/bin:$PATH"
b70 doctor
b70 list
```

**2. Try one answer.** The [installer](scripts/install-b70.sh) sets up the CLI.
`pull` fetches the runtime, Qwen3.5-4B Q4_K_M weights and matching image projector.
`info` estimates memory use without loading the model.

```bash
b70 pull qwen3.5-4b --vision
b70 info qwen3.5-4b --ctx 8k
b70 run qwen3.5-4b --ctx 8k --prompt "Explain a solar eclipse in one sentence."
```

For interactive chat, omit `--prompt` and type `/exit` when done. Already have
weights? Pass a local GGUF file or a Qwen4 XeBit4 or BF16 checkpoint directory
in place of the [catalog ID](cli/b70_cli/catalog.py).

**3. Open the dashboard.** Start the server in the foreground.

```bash
b70 serve qwen3.5-4b --port 8001
```

Open **[the dashboard](http://127.0.0.1:8001/ui)** and check [worker health](http://127.0.0.1:8001/health).
With Pillow installed, drop a screenshot into **Multimodal Quick-Test** and ask
“What text do you see?” In a second terminal, `b70 ui` prints the URL and
`b70 top` shows per-card statistics. Press **Ctrl+C** in the server terminal to stop.

### Try the APIs

With the server running, try one request in a second terminal. **OpenAI,
Ollama, and Anthropic Messages APIs** share one server alongside native video,
Whisper ASR (`--audio-helper`), and local GPU TTS (`--tts-helper` -> `POST /v1/audio/speech`).
These examples use the default loopback setup.

```bash
# OpenAI chat
curl -fsS http://127.0.0.1:8001/v1/chat/completions \
  --json '{"model":"qwen3.5-4b","messages":[{"role":"user","content":"Say hello."}],"max_tokens":128}'

# Ollama chat
curl -fsS http://127.0.0.1:8001/api/chat \
  --json '{"model":"qwen3.5-4b","messages":[{"role":"user","content":"Say hello."}],"stream":false}'
```

**Anthropic Messages** is also served on the same port (`POST /v1/messages`):

```bash
curl -fsS http://127.0.0.1:8001/v1/messages \
  --json '{"model":"qwen3.5-4b","max_tokens":128,"messages":[{"role":"user","content":"Say hello."}]}'
```

For [structured replies](docs/faq.md#constrained-json), check the current
worker's `/health` response for `capabilities.json_schema` set to `true`
before requesting a JSON object or schema.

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
| Images | Keep the matching `mmproj-*.gguf` beside the GGUF weights. For a compatible model with one slot, the CLI attaches it automatically. Use `--no-vision` to disable it. | Native image embeddings, or OCR and descriptions via a [vision helper](arcane/README.md#images-and-video) on a text model. |
| Video | Install FFmpeg and send `video_url`. Check `native_video` at `/health`. | Qwen4 and Qwen3.5-family video workers encode ordered frame pairs. Other vision paths get labeled stills. |
| Audio | Start the current server with `--audio-helper asr`. Send `input_audio` in chat or upload a file to `POST /v1/audio/transcriptions`. | A speech helper supplies text. Add `--video-audio` to include the soundtrack of a clip. |

[Media formats and request bodies](arcane/README.md#http-and-multimodal-inputs) · [Troubleshooting](arcane/README.md#troubleshooting) · [Downloads](https://neural.download/downloads.html) · [Model guides](https://neural.download/guides.html)

## Choose a quality mode

Use `--quality` with `b70 run` or `b70 serve`. Lossless compares against plain decoding of the **same checkpoint and quantization**. Changing the weights changes the reference.

| Mode | KV cache | Effect on output |
| --- | --- | --- |
| **Lossless** · `--quality lossless` | Full FP16 | Default. The unchanged target verifies draft tokens using strict arithmetic. Use this mode for exact-token comparisons. |
| **Balanced** · `--quality balanced` | Usually Q8_0 | Lossy. Reduces cache memory. Inkling keeps FP16 KV but can change expert arithmetic and multi-card sums. |
| **Speed** · `--quality speed` | As in Balanced | Lossy. Qwen4 can relax draft acceptance or prune experts; `deepseek41` keeps FP16 KV, uses `top-5/6` routed expert pruning and `DSpark p_min=0.30`. Throughput depends on the prompt. |

Use `--strict-quality` to reject a fallback. Check `mode` and `kv` at `/health` for the effective settings.

## Intel Arc Pro B70 benchmarks

**Arcane v2.0-universal · Lossless · single-user decode in tokens/s**

The [release sweep](docs/release-notes/arcane-v2.0-sweep-receipts.json) measures
how fast one user receives generated tokens after prompt processing. Each cell
averages three fixed prompts (code, math and prose), with a fresh process per
prompt, a 256-token output cap and temperature 0. Inputs used **48–113 tokens**
of the 8,192-token window. A dash marks an unmeasured configuration.

| Model | Weights | Draft method | 1× B70 | 2× B70 | 4× B70 | 6× B70 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Qwen4-35B-A3B | XeBit4 | DFlash-2 | **313.1** | **414.0** | **473.1** | — |
| Qwen4-35B-A3B | UD-Q4_K_XL | DFlash-2 | 250.7 | 327.2 | — | — |
| Qwen4-35B-A3B | GSQ-RCO-IQ3_S | DFlash-2 | 217.7 | 289.6 | — | — |
| Inkling-2-Mini | UD-IQ4_XS | DFlash-2 | 162.8 | 213.4 | 252.7 | — |
| Qwen3.8-27B | Q4_K_M | MTP | 53.9 | 85.0 | — | — |
| Gemma-4 26B-A4B | UD-Q8_K_XL | MTP | 122.4 | 150.3 | — | — |
| Ternary-Bonsai-2.5-27B | PTQ1_0 | MTP | 83.4 | — | — | — |
| DeepSeek-V4.1-Flash-1017 | UD-IQ2_XXS | DSpark | — | — | — | 42.5 |

Prompt choice matters. The one-card XeBit4 mean of **313.1** spans **207.63 to
376.38 tokens/s** across those three prompts. The sweep skipped four-card
Qwen4 BF16 because the checkpoint was unavailable on the fast model disk. See the [benchmark script](scripts/bench_arcane_v16_chart_sweep.py)
for the exact drafts and flags.

![Qwen4-35B-A3B with DFlash-2. Blue shows Lossless decode, orange and green show the two lossy modes.](docs/assets/arcane-v2.0-b70-qwen4-chart-qwen4-35b-a3b-dflash-2.png)

[Per-prompt measurements](docs/release-notes/arcane-v2.0-sweep-receipts.json) · [v2.0 sweep notes](docs/release-notes/arcane-v2.0-universal.md) · [v2.1 release notes](docs/release-notes/arcane-v2.1-universal.md) · [Lab scoreboard](results/scoreboard.md)

<details>
<summary>Compare the two lossy modes on the same prompts</summary>

Each cell shows **Balanced / Speed** decode tokens/s. The sweep measured Speed only for Qwen4. DeepSeek-V4.1-Flash keeps FP16 KV in Balanced while enabling XMX DPAS expert kernels. Two IQ3_S math responses in Speed mode ended cleanly at EOS (250 tokens on one card and 239 on two).

| Model and weights | 1× B70 | 2× B70 | 4× B70 | 6× B70 |
| --- | ---: | ---: | ---: | ---: |
| Qwen4 XeBit4 | 328.6 / 367.8 | 450.3 / 492.1 | 533.0 / 574.0 | — |
| Qwen4 UD-Q4_K_XL | 277.9 / 301.7 | 377.0 / 437.8 | — | — |
| Qwen4 GSQ-RCO-IQ3_S | 331.0 / 343.8 | 373.6 / 398.5 | — | — |
| Inkling-2-Mini UD-IQ4_XS | 178.7 / — | 237.1 / — | 271.6 / — | — |
| Qwen3.8-27B Q4_K_M | 67.3 / — | 100.3 / — | — | — |
| Gemma-4 26B-A4B UD-Q8_K_XL | 122.1 / — | 144.3 / — | — | — |
| Ternary-Bonsai-2.5-27B PTQ1_0 | 82.4 / — | — | — | — |
| DeepSeek-V4.1-Flash-1017 UD-IQ2_XXS | — | — | — | 69.5 / — |

![v2.0 Lossless and Balanced rates for Inkling, Qwen3.8, Gemma-4, Bonsai and DeepSeek-V4.1 on the tested card counts](docs/assets/arcane-v2.0-b70-qwen4-chart-flagship-multi-model-stack.png)

</details>

**Arcane v2.1-universal DeepSeek-V4.1-Flash-1214 benchmarks (6× B70 `EP=6`, Wave-21O/P)**

| Model release | Weights &amp; Engram | Context | Lossless (tok/s) | Balanced FP16 KV (tok/s) | Prefill &amp; HostCache |
| --- | --- | ---: | --- | --- | --- |
| [DeepSeek-V4.1-Flash-1214 (Wave-21N)](docs/release-notes/arcane-v2.1n-deepseek41-1214-q5k-dual-shexp-v6-video-nostdin-receipts.json) | `GSQ-RCO-IQ2_XXS` (`IQ4_NL` NVMe Engram) + `DSpark-BF16` (`k=5`) | `16K` | **57.2** mean (`62.8` code / `68.2` math / `40.6` prose) | **99.9** mean (`110.4` code / `127.6` math / `61.5` prose) | Balanced uncached `1,375.1` (`P2048`) / `1,397.1` (`P8192`); `HostCache` `2.2 ms` (`711×`) |
| [DeepSeek-V4.1-Flash-1214 (Wave-21O)](docs/release-notes/arcane-v2.1o-deepseek41-1214-mxfp8-ple-ctx32k-release-436-receipts.json) | `GSQ-RCO-IQ2_XXS` + `--ple` **lossless `MXFP8`** NVMe Engram (`188.8 GiB`, type `43`) + `DSpark-BF16` (`k=5`) | `32K` | **55.0** mean (`57.6` code / `67.8` math / `39.6` prose) | **96.4** mean (`103.8` code / `124.0` math / `61.4` prose) | Balanced uncached `1,322.5` (`P2048`) / `1,396.2` (`P8192`) |
| [DeepSeek-V4.1-Flash-1214 (Wave-21P)](docs/release-notes/arcane-v2.1p-deepseek41-1214-q5k-dual-qkv-wqb-rope-v6-norm-rope-fuse-460-receipts.json) | `GSQ-RCO-IQ2_XXS` + `--ple` **lossless `MXFP8`** + `QKV` Norm+RoPE &amp; `Q5_K` V6 (`DSpark k=5`) | `32K` | **53.3** mean (`0-ULP`, `O mode`, `--spec 0`, `--no-p2p` exact) | **97.6** mean (`113.9` code / `116.4` math / `62.7` prose) | Balanced warm `1,448.1` (`P2048`) / `1,402.8` (`P8192`); `HostCache` `2.3 ms` (`797×`) |
| [DeepSeek-V4.1-Flash-1214 (Wave-21Q)](docs/release-notes/arcane-v2.1q-deepseek41-1214-unsloth-ud-iq2xxs-mxfp8-cutover-receipts.json) | **Unsloth `UD-IQ2_XXS` (v3.1, shards `1..5`)** + `--ple` **lossless `MXFP8`** + `DSpark` (`k=5`) | `32K`/`64K` | **50.2** mean (`52.9` code / `65.6` math / `32.1` prose, `0-ULP`) | **89.4** mean (`97.5` code / `117.0` math / `53.7` prose) | Balanced `986.4` (`P256`) / `992.6` (`P2048`) / `963.2` (`P8192`); `HostCache` `2.8 ms` (`890×`); `64K` smoke |
| [DeepSeek-V4.1-Flash-1214 (Wave-21S)](docs/release-notes/arcane-v2.1s-deepseek41-1214-causal-cone-q6k-head-dspark-mre-receipts.json) | **Unsloth `UD-IQ2_XXS` (v3.1, shards `1..5`)** + `--ple` `MXFP8` + Causal-Cone + `Q6_K` Head (`dspark-Q8_0` / `DSpark-MRE-IQ2_XXS` / `BF16`, `k=5`) | `32K` | **51.7** `Q8_0` / **51.4** `MRE` (`54.5` code / `67.5` math / `33.1` prose, `0-ULP`) | **89.9** `Q8_0` / **87.7** `MRE` / **89.4** `BF16` (`97.1` code / `119.4` math / `53.3` prose) | Balanced `1,296.4` (`P2048`) / **`1,430.7`** (`P8192`) / **`1,631.7`** (`P16384`, `+36.5%`); `HostCache` `6.0 ms` (`1,036×` `8K`) |
| [DeepSeek-V4.1-Flash-1214 (Wave-21T)](docs/release-notes/arcane-v2.1t-deepseek41-1214-unsloth-q8p-q6k-decode-q8-lossless-speed-ramp256-receipts.json) | **Unsloth `UD-IQ2_XXS` (v3.1)** + `--ple` `MXFP8` + `Q8_0` `0-ULP` + `Ramp256` + `--mode speed` (`top-5/6`, `dspark-Q8_0 k=5`) | `32K` | **56.0** mean (`+8.5%`: `59.0` code / **`72.9` math** / `36.1` prose, `0-ULP`) | **91.5–91.9** Balanced / **94.5** Speed (**`106.2`** code / **`127.6`** `0-ULP` math; `--speed-delta 0.15`: `113.5` code / `94.9` mean) | Balanced **`1,541.1`** (`P8192`, `+8.2%`) / **`1,736.9`** (`P16384`, `+6.4%`); Speed **`1,628.7`** (`P8192`); `HostCache` **`2.5 ms`** (`P8192`) |
| [DeepSeek-V4.1-Flash-1214 (Wave-21U source build)](docs/release-notes/arcane-v2.1u-deepseek41-1214-unsloth-q6k-q8p-qtile-dspark-lossless-slice-receipts.json) | **Unsloth `UD-IQ2_XXS` (v3.1)** + `--ple` `MXFP8` + `qtile` (`40/40` blocks overall, including `27` `Q8_0_P`) + `Q6_K` dec + DSpark dense + sliced `0-ULP` pf (`dspark-Q8_0 k=5`) | `32K` | **56.6** avg (`58.7` code / **`74.3` math** / `36.6` prose, `P4096 pf +22.1%` **`136.4`**, `0-ULP`) | **93.9** avg Balanced (`+1.9%`, `94.3` peak) / **96.7** avg Speed (**`108.5`** code / **`130.5`** math `0-ULP`) | Balanced **`1,637.2`** (`P8192`, `+5.9%`, **`127.7` avg / `131.6` peak dec**) / **`1,852.2`** (`P16384`, `+6.5%`, **`126.3` avg / `126.5` peak dec**); Speed **`1,724.7`** (`P8192`, `134.5` dec); `HostCache` **`2.5 ms`** (`P8192`) |
| [DeepSeek-V4.1-Flash-1214 (Wave-21V source build)](docs/release-notes/arcane-v2.1v-deepseek41-1214-unsloth-q6k-wo-hf-lossless-mla-h8-serve-drain-receipts.json) | **Unsloth `UD-IQ2_XXS` (v3.1)** + `--ple` `MXFP8` + `qtile` (`40/40` overall, `27` `Q8_0_P`) + `Q6_K` `wo_a->wo_b` FP16 hand-off + gated `H8` MLA (`dspark-Q8_0 k=5`) | `32K` | **56.7** avg (`59.7` code / **`73.8` math** / `36.6` prose, uncached `P4096` `131.9` `+0.9%`, `0-ULP`) | **94.9** avg Balanced (`+0.6%`, `95.0` peak; `102.2` code / `126.3` math) / **96.9** avg Speed (**`107.9`** code / **`131.2`** math `0-ULP`) | Uncached Balanced **`1,610.2`** (`P8192`, `134.8` dec) / **`1,865.6`** (`P16384`, `86.1` dec); Uncached Speed **`1,699.0`** (`P8192`, `141.3` dec); `HostCache` **`2.5 ms`** Spd / **`6.2 ms`** Bal (`P8192`) |

> See [`arcane-v2.1-universal.md`](docs/release-notes/arcane-v2.1-universal.md) for tarball digests and clean `b70 pull` `#436` verification receipts. `b70` now defaults `deepseek-v4.1-flash-1214` to `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` `UD-IQ2_XXS` (`00001..00005`) with auto-attached `--ple` `engram-MXFP8.gguf_file` (`deepseek-v4.1-flash-1214-gsq` remains available; `AD-IQ1_M` [#429](https://github.com/steveseguin/b70-optimization-lab/issues/429) is also supported).

<details>
<summary>Explore filled context and image inputs in separate development tests</summary>

**Long prompts.** The [Wave 17E journal entry](notes/2026-12-06-master-tracker-and-north-star.md),
[Wave 17E 128K receipts](docs/release-notes/arcane-v1.7e-128k-mla338-win344-receipts.json), and
[Wave 17Q Inkling receipts](docs/release-notes/arcane-v1.7q-inkling2-128k-full-attn-363-receipts.json)
record separate cold tests with up to 128,000 real input tokens and a 192-token
output cap. The release JSON above covers the short prompts and excludes filled-context runs.

![Decode tests at four filled context lengths, grouped by quality mode](docs/assets/arcane-v2.0-b70-long-context-128k-chart.png)

**Vision.** The [image and OCR runs](docs/release-notes/arcane-v1.6s-vit-gdn-receipts.json)
measure a different workload. The [chart guide](docs/README.md#arcane-charts-and-receipts)
explains the cached follow-up, replica tests and earlier measurements.

![Image encoding and multimodal responses with separate replica and cached helper rows](docs/assets/arcane-v2.0-b70-vision-multimodal-chart.png)

</details>

## Supported architectures

The [current engine](arcane/README.md#supported-models) recognizes **18 GGUF architecture keys**. Several models share a key. Only `qwen4exp` also loads a **safetensors** target directory. Weights are examples, and available features depend on the checkpoint.

| Model family | GGUF architecture keys | Weights | Drafting and native media |
| --- | --- | --- | --- |
| Qwen4-35B-A3B | `qwen4exp` | UD-Q4_K_XL, GSQ-RCO-IQ3_S, or XeBit4 / BF16 safetensors | Block 40 with optional 1207 MTP weights, or DFlash-2 (DBlaze-FT / RadixArk) + DDTree. Images and video. |
| Inkling-2-Mini | `inkling2`, `inkling2_loop` | UD-IQ4_XS, IQ2_S, mixed NVFP4 experts | DFlash-2 and images on one slot. |
| Qwen3.5 / 3.6 / 3.8, Ornith-1.5 | `qwen35`, `qwen35moe` | Q4_K_M, Q8_0 | Embedded `nextn` or external MTP. Images and video with a compatible projector. |
| Ternary-Bonsai-2.5-27B | `qwen35` | Prism PTQ1_0 and PQ2_0 | Embedded MTP on one card. |
| Gemma-4 26B-A4B, 12B, E4B | `gemma4` | Mixed GGUF including UD-Q8_K_XL | Matching assistant MTP. 12B supports images. |
| GLM-4.7-Flash, DeepSeek-Coder-V2-Lite | `glm4moelite`, `deepseek2` | UD-Q4_K_XL, Q4_K_M | [Absorbed-latent FlashMLA](arcane/include/kernels/attention/xe2_mla_attn.hpp) and PromptLookup (`1×` B70). |
| DeepSeek-V4.1-Flash-1214 | `deepseek41` | `GSQ-RCO-IQ2_XXS`, `UD-IQ2_XXS`, `AD-IQ1_M` + 7-format NVMe Engram (incl. lossless `MXFP8` `--ple`) | 6× B70 `EP=6` with `30/30` Level Zero IPC P2P, `DSpark-BF16` (`--spec 5`), and `mmproj-BF16` vision. |
| LFM3, LFM2 / 2.5, LFM2-VL | `lfm3`, `lfm2`, `lfm2moe` | NVFP4, Q8_0, Q2_K | PromptLookup. LFM2-VL supports images. |
| Llama, Qwen2, Qwen3, Qwen3 MoE, Phi3, MiniCPM5 | `llama`, `qwen2`, `qwen3`, `qwen3moe`, `phi3`, `minicpm5` | Dense and MoE GGUF, including Q4_K_M | PromptLookup on one slot. |

**Quantization.** The [tensor format table](arcane/README.md#weight-formats) lists standard blocks, K-quants (`Q2_K` through `Q6_K`), I-quants (`IQ1` through `IQ4`), NVFP4, Prism and XeBit4. A filename such as `Q4_K_M` describes a mix of tensor formats.

**Drafting.** [PromptLookup, multi-token prediction (MTP) and DFlash-2](arcane/README.md#drafting) propose tokens from repeated text, a prediction head or a separate model. Choose one method. On eligible Qwen4 text requests DDTree lets the target check multiple DFlash-2 continuations at once.

<details>
<summary>Check individual features against development builds</summary>

These tests use their own prompts and builds. Read each receipt for the exact
workload before comparing it with another result.

| Feature | What the lab checked |
| --- | --- |
| Multi-card communication | [Qwen4 and Inkling](docs/release-notes/arcane-v1.6x-qwen4-ink-p2p-receipts.json) compare peer transfers and exactness. [Qwen3.8 and Ornith](docs/release-notes/arcane-v1.6t-p2p-push-receipts.json) compare push on and off. |
| Shared experts | [Qwen3.5 family](docs/release-notes/arcane-v1.6u-shexp-vit-fp16-receipts.json) checks stacked experts. [Inkling](docs/release-notes/arcane-v1.6v-xebit4-ink-dpas-receipts.json) checks Lossless output across card counts. |
| Attention and drafting | [GLM-4.7-Flash](docs/release-notes/arcane-v1.6z-flashmla-multimodal-ux-receipts.json) compares FlashMLA with the reference. [Bonsai](docs/release-notes/arcane-v1.6w-mla-bonsai-receipts.json) checks plain decoding against MTP. |
| Cache and worker state | [Mode switches and slot reuse](docs/release-notes/arcane-v1.6y-ptq1-xmx-serving-receipts.json) · [Qwen4 prefix restoration](docs/release-notes/arcane-v1.7a-7tu-gpumtp-k18-shortconv-receipts.json) |

[Experiment tracker](notes/2026-12-06-master-tracker-and-north-star.md) · [Evidence by feature](arcane/ARCHITECTURE.md#evidence-by-feature)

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

![The b70 CLI, HTTP APIs and worker pipe reach one ModelGraph engine and shared Xe2 kernels. Features include peer transfers, virtual KV memory, prefix snapshots and media.](docs/assets/arcane-architecture-overview.svg)

The [Python server](arcane/serve/universal_server.py) schedules requests and talks
to each worker over a [line-oriented pipe](arcane/ARCHITECTURE.md#worker-pipe-protocol).
Each worker loads one model. Its graph calls the same shared GPU kernels as
the other graphs.

| Feature | What happens |
| --- | --- |
| [Peer-to-peer transfers](arcane/include/runtime/tp_p2p_hc_fused.hpp) | On supported multi-card setups, Level Zero lets GPUs read peer memory over PCIe. Host staging is the fallback. |
| [Paged KV cache](arcane/include/runtime/xe2_vmm_kv.hpp) | The runtime reserves virtual addresses and maps physical pages as the sequence grows, with a 2 MiB minimum page size. A configured window alone tells you little about [memory at full context](https://github.com/steveseguin/b70-optimization-lab/issues/212). |
| [Host prefix cache](arcane/README.md#qwen4-prefix-reuse-over-http) | A worker can restore a matching prefix from host RAM. Count reused tokens separately from fresh prompt processing. |
| [Images](arcane/include/kernels/dpas/xe2_vit_ops.hpp), [video](docs/release-notes/arcane-v1.6q-video-receipts.json) and [speech](docs/release-notes/arcane-v1.6r-preproc-audio-receipts.json) | Compatible graphs encode images and ordered frame pairs. A speech helper turns audio into text for the model. |

## Find your way around

[Full directory map](DIRECTORY_MAP.md) · [Documentation index](docs/README.md) · [b70 commands](cli/README.md)

![Repository layout with the Arcane source tree expanded alongside the CLI, tools, documentation and lab records](docs/assets/arcane-repo-layout.svg)

| Goal | Start here |
| --- | --- |
| Run a model | [Arcane and B70 FAQ](docs/faq.md) · [Model packages](packages/README.md#model-packages) · [Reproduction guides](repro/README.md) |
| Build or extend Arcane | [Architecture](arcane/ARCHITECTURE.md) · [Build script](arcane/scripts/build.sh) · [Kernels](arcane/include/kernels/) · [CLI](cli/README.md) |
| Verify a result | [Results](results/README.md) · [Model effort index](docs/model-effort-index.md) · [Patches](patches/README.md) · [Documentation](docs/README.md) |
| Work on an experiment | [Current handoff](CURRENT.md) · [Working rules](AGENTS.md) · [Experiments](experiments/README.md) · [Optimization guide](docs/model-optimization-guide.md) |
| Suggest a model or technique | [Intake queue](model-intake/README.md) · [Ideas](suggestions/README.md) · [External B70, Arc and XPU repositories](suggestions/findings/sources.md#b70-arc-and-xpu-repository-directory) |
| Use the data | [Package catalog JSON](packages/catalog.json) · [Guide classifications JSON](repro/guide-catalog.json) |

<details>
<summary>Earlier releases, result packets and other lab runtimes</summary>

- **Arcane** · [Earlier v1.6 release](https://github.com/steveseguin/b70-optimization-lab/releases/tag/arcane-v1.6-universal) · [v1.5 release](https://github.com/steveseguin/b70-optimization-lab/releases/tag/arcane-v1.5-universal) · [v1.2 chart](docs/assets/arcane-v1.2-b70-qwen4-chart.png) · [Earlier Xe engine](experiments/own-xpu-runtime/engine/)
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
