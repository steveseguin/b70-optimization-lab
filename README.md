# Arcane for Intel Arc Pro B70

**Arcane** runs local AI models on Intel Arc Pro B70 graphics cards: chat, images and
video with sound, on one card or several. The [b70 command](cli/README.md) downloads a model, chats in a
terminal and serves an API that works with OpenAI, Ollama and Anthropic apps.

This repository also holds the source code, the tests and the results behind each release.
The newest release is **<!-- ARCANE_LIVE_DATA:START version -->v2.7.1<!-- ARCANE_LIVE_DATA:END -->**.

| I want to… | Start here |
| --- | --- |
| See if my model runs | [Supported models](#supported-models) · [Should work, not tested yet](#should-work-not-tested-yet) |
| Try a model | [Quickstart](#60-second-quickstart) · [Command guide](cli/README.md) · [FAQ](docs/faq.md) |
| Make a video | [Video with sound](#video-with-sound) |
| Check my hardware | [Intel GPU support](docs/intel-gpu-support-matrix.md) · [Windows plan](docs/windows-port-and-validation-plan.md) · [Several GPUs](cli/README.md#multiple-gpus) |
| Connect an app | [API examples](#try-the-apis) · [Open WebUI](#connect-open-webui) · [Images, video and audio](#multimodal-inputs) · [JSON replies](docs/faq.md#constrained-json) |
| Compare speeds | [Benchmarks](#intel-arc-pro-b70-benchmarks) · [Quality modes](#choose-a-quality-mode) |
| Work on the engine | [Directory map](DIRECTORY_MAP.md) · [How it works](#how-arcane-uses-xe2) · [Build](arcane/README.md#from-this-checkout) · [Contribute](CONTRIBUTING.md) |

## Supported models

Newest support comes first. **Tested** means we ran that exact weight format on that many
B70 cards and kept the results. Speeds are on the results pages and [further down](#intel-arc-pro-b70-benchmarks).

| Model | Good for | Tested weights and B70 cards | Extras | Tuning | Details |
| --- | --- | --- | --- | --- | --- |
| **MiniMax-H3** | Video + stereo sound | BF16 (pruned) with an INT8 text encoder: **2 or 6 cards** | Two clips at a time per pair of cards | Deep | [Results](results/minimax-h3-duet-wave62.md) |
| **LTX 2.5 22B** | Video + stereo sound | BF16 distilled: **4 or 6 cards** | Sound and picture in one run | Deep | [Results](results/ltx25-speed-wave58c.md) |
| **NemoChonk Nano 95B-A7B Preview** | Chat | UD-Q4_K_XL: **1 card** | MTP draft. Experts sit in about 45 GiB of system RAM. Source build only | Tuned | [Results](results/nemochonk-1x-wave7.md) |
| **Muse Glimmer 1.5 30B** | Chat, images | INT4 Q4_K: **1, 2 or 4 cards**<br>UD-Q4_K_XL, UD-Q5_K_XL, GSQ-RCO-IQ3_XXS: **1 card** | DFlash-2 draft | Deep | [Results](results/2026-12-19-glimmer-deepseek.md) |
| **DeepSeek V4.1 Flash 1214 748B** | Chat, code | UD-IQ2_XXS: **1 to 6 cards**<br>UD-Q3_K_XL: **4 or 6 cards**<br>GSQ-RCO-IQ2_XXS: **6 cards** | DSpark draft. Uses system RAM and NVMe when the cards are full | Deep | [Results](docs/release-notes/arcane-v2.6-universal.md) |
| **Qwen4 35B-A3B** | Chat, images, video input | XeBit4, UD-Q4_K_XL, GSQ-RCO-IQ3_S: **1, 2 or 4 cards**<br>BF16: **4 cards** | DFlash-2 or MTP draft. Also tested as six one-card copies | Deep | [Results](docs/release-notes/arcane-v2.0-sweep-receipts.json) |
| **Inkling-2-Mini** | Chat, images | UD-IQ4_XS with NVFP4 experts: **1, 2 or 4 cards**<br>GSQ-RCO-IQ2_S: **1 card** | DFlash-2 draft. Also tested as six one-card copies | Deep | [Results](docs/release-notes/arcane-v2.0-sweep-receipts.json) |
| **LFM2.5 24B-A2B and 2.6B** | Chat | Q8_0: **1 card** | Prompt lookup. The 24B model also has a DSpark draft, in source builds only: faster on short prompts, slower on long ones | Tuned | [Results](results/lfm25-1x-wave2.md) · [Draft](results/lfm25-dspark-wave67.md) |
| **LFM3 1.7B** | Small chat model | NVFP4: **1 card** | Prompt lookup | Tuned | [Results](docs/release-notes/arcane-v2.2q-gemma4-swa-ring-242-lfm3-scale-fold-216-fresh-concurrency-177-receipts.json) |
| **LFM2-VL 1.6B** | Images, reading text in screenshots | Q8_0: **1 card** | Can act as an image helper for a text model | Tuned | [Results](docs/release-notes/arcane-v1.6s-vit-gdn-receipts.json) |
| **Gemma 4 26B-A4B** | Chat | UD-Q8_K_XL: **1 or 2 cards** | MTP draft | Tuned | [Results](docs/release-notes/arcane-v2.0-sweep-receipts.json) |
| **Gemma 4 12B** | Chat, images | Q8_0: **1 card** | Bring your own GGUF file | Tuned | [Results](docs/release-notes/arcane-v1.6-universal.md) |
| **Qwen3.8 27B** | Chat, images, video input | Q4_K_M: **1, 2 or 4 cards**<br>Q8_0: **1 or 2 cards** | MTP draft | Tuned | [Results](docs/release-notes/arcane-v1.6t-p2p-push-receipts.json) |
| **GLM-4.7-Flash 30B-A3B** | Chat, code | UD-Q4_K_XL: **1, 2 or 4 cards** | Prompt lookup | Tuned | [Results](docs/release-notes/arcane-v1.6z-flashmla-multimodal-ux-receipts.json) |
| **Ornith 1.5 35B-A3B** | Chat, images | Q4_K_M: **1, 2 or 4 cards** | MTP draft | Tuned | [Results](docs/release-notes/arcane-v1.6u-shexp-vit-fp16-receipts.json) |
| **Ternary-Bonsai 2.5 27B** | Chat in under 6 GiB | PTQ1_0: **1 card** | MTP draft | Tuned | [Results](docs/release-notes/arcane-v2.0-sweep-receipts.json) |
| **MiniCPM5 2B** | Small chat model | Q4_K_M: **1, 2 or 4 cards** | Up to 16 chats in one batch tested | Runs | [Results](docs/release-notes/arcane-v2.2g-deepseek41-1214-moe-prefill-hot8-dense-tp4-kv-rep-receipts.json) |

**Tuning.** *Deep* means the model has its own GPU code and we keep measuring and speeding it up.
*Tuned* means it has GPU code for its design and its answers were checked, with fewer speed tests.
*Runs* means it uses our shared GPU code and its answers were checked. A **draft** is a small helper that
guesses the next words so replies come faster.

**Also runs:** Ornith 1.5 9B, Qwen3.5 4B and 9B, DeepSeek-Coder-V2-Lite, Nemotron 3.5 Bolt E4B (a Gemma 4 E4B model), Qwen2.5-Coder 0.5B and SmolLM2 135M.

### Should work, not tested yet

We expect these to work because the engine accepts them. We have no test results for them,
so please [tell us](CONTRIBUTING.md#before-opening-an-issue-discussion-or-pull-request) how they go.

| Model or setup | Why we expect it to work |
| --- | --- |
| MiniMax-H3 on four cards | The program takes any even number of cards. We ran two and six. |
| DeepSeek V4.1 Flash 1214 in other sizes: UD-IQ1_S, UD-IQ1_M, UD-Q2_K_XL, UD-IQ3_XXS, UD-IQ3_S, UD-Q4_K_XL, UD-Q8_K_XL, Q8_0, BF16 and AD-IQ1_M | Same loader and model code as the tested files. All but AD-IQ1_M are in the catalog. The engine also accepts seven or eight cards. |
| Gemma 4 26B-A4B on four cards, and Google's own Gemma 4 E4B files | The engine can split Gemma 4 across four cards, and a different E4B model passed our tests. |
| Qwen3.8 27B UD-IQ4_XS, LFM2.5 24B-A2B Q4_K_M, LFM2.5 8B-A1B Q4_K_M, LFM3 1.7B Q8_0 and MiniCPM5 2B Q8_0 | In the catalog. Same model family as a tested file, in a weight format the loader reads. |
| Other Llama, Qwen2, Qwen3, Qwen3 MoE and Phi-3 GGUF files | The loader recognizes these families. We have only checked a few small ones. |
| Arc Pro B60 and B50 | Only simulated so far, by limiting the memory of a B70. The download is built for the B70. |

<a id="supported-architectures"></a>

<details>
<summary>Check a file you already have: model families and weight formats</summary>

Run `b70 inspect /path/to/model` to see what the engine makes of a local file. The
[current source](arcane/README.md#supported-models) reads **20 GGUF model families**:

`qwen4exp`, `inkling2`, `inkling2_loop`, `qwen35`, `qwen35moe`, `gemma4`, `glm4moelite`, `deepseek2`,
`deepseek41`, `muse-glimmer`, `nemochonk`, `lfm3`, `lfm2`, `lfm2moe`, `llama`, `qwen2`, `qwen3`,
`qwen3moe`, `phi3` and `minicpm5`.

Only `qwen4exp` also loads a safetensors folder (XeBit4 or BF16). The
[weight format table](arcane/README.md#weight-formats) lists the rest: `Q2_K` to `Q6_K`, `Q8_0`,
`IQ1` to `IQ4`, NVFP4, Prism and XeBit4. A name such as `Q4_K_M` describes a mix of formats.

[Drafting](arcane/README.md#drafting) speeds up replies. A small helper guesses the next words and the
main model checks them. The helpers are prompt lookup, MTP, DFlash-2 and DSpark. Use one at a time.

Other models in this lab run on vLLM, llama.cpp or ComfyUI instead of Arcane. Browse them in the
[model library](https://neural.download/models/#families).

</details>

## 60-second quickstart

You need one B70, Ubuntu 24.04 on x86-64, an Intel GPU driver with Level Zero,
Python 3 and curl. The [prebuilt <!-- ARCANE_LIVE_DATA:START version -->v2.7.1<!-- ARCANE_LIVE_DATA:END --> bundle](https://github.com/steveseguin/b70-optimization-lab/releases/tag/arcane-v2.7.1-universal)
includes the Intel runtime libraries. The first download takes longer.

**1. Install the command and check the machine.** If you already have a checkout, use
`bash scripts/install-b70.sh` in place of the first line.

```bash
curl -fsSL https://raw.githubusercontent.com/steveseguin/b70-optimization-lab/main/scripts/install-b70.sh | bash
export PATH="$HOME/.local/bin:$PATH"
b70 doctor
b70 list
```

**2. Get one answer from a small model.** These are the same commands the installer prints. Qwen3.5 4B is
about 3.5 GB with its image reader, so it can look at pictures too. `pull` fetches the engine and
the model. `info` estimates memory use without loading anything.

```bash
b70 pull qwen3.5-4b --vision
b70 info qwen3.5-4b --ctx 8k
b70 run qwen3.5-4b --ctx 8k --prompt "Explain a solar eclipse in one sentence."
```

For a newer and smaller text-only model, use `lfm3-1.7b` and leave out `--vision`.
For a back-and-forth chat, leave out `--prompt` and type `/exit` when done.

**3. Move up to a bigger model and open the dashboard.** Inkling-2-Mini fits on one card.

```bash
b70 pull inkling-2-mini
b70 serve inkling-2-mini --port 8001
```

Open **[the dashboard](http://127.0.0.1:8001/ui)** and check [server health](http://127.0.0.1:8001/health).
In a second terminal, `b70 ui` prints the address and `b70 top` shows each card. Press
**Ctrl+C** in the server terminal to stop.

Other good picks are `qwen4-35b-a3b` and `muse-glimmer-1.5-30b`. To use weights you already have, pass a
GGUF file, or a Qwen4 XeBit4 or BF16 folder, in place of the [model name](cli/b70_cli/catalog.py).

### Try the APIs

With the server running, send a request from a second terminal. The **OpenAI, Ollama and
Anthropic** styles all work on the same port. These examples only accept connections from your own machine.

```bash
# OpenAI chat
curl -fsS http://127.0.0.1:8001/v1/chat/completions \
  --json '{"model":"inkling-2-mini","messages":[{"role":"user","content":"Say hello."}],"max_tokens":128}'

# Ollama chat
curl -fsS http://127.0.0.1:8001/api/chat \
  --json '{"model":"inkling-2-mini","messages":[{"role":"user","content":"Say hello."}],"stream":false}'

# Anthropic Messages
curl -fsS http://127.0.0.1:8001/v1/messages \
  --json '{"model":"inkling-2-mini","max_tokens":128,"messages":[{"role":"user","content":"Say hello."}]}'
```

For [JSON replies](docs/faq.md#constrained-json), first check that `/health` shows
`capabilities.json_schema` as `true`. The same server can also turn speech into text
(`--audio-helper`) and text into speech (`--tts-helper`).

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
| Video input | Install FFmpeg and send `video_url`. Check `native_video` at `/health`. | Qwen4 and Qwen3.5-family video workers encode ordered frame pairs. Other vision paths get labeled stills. |
| Audio | Start the current server with `--audio-helper asr`. Send `input_audio` in chat or upload a file to `POST /v1/audio/transcriptions`. | A speech helper supplies text. Add `--video-audio` to include the soundtrack of a clip. |

[Media formats and request bodies](arcane/README.md#http-and-multimodal-inputs) · [Troubleshooting](arcane/README.md#troubleshooting) · [Downloads](https://neural.download/downloads.html) · [Model guides](https://neural.download/guides.html)

### Video with sound

The <!-- ARCANE_LIVE_DATA:START version -->v2.7.1<!-- ARCANE_LIVE_DATA:END --> bundle includes two video makers: **MiniMax-H3** (two or more cards, in pairs) and **LTX 2.5**
(four or six cards). They are for advanced users today, because they take a file of prompt
**token numbers** instead of plain text. You also need to download the model files yourself.

```bash
b70 video --model minimax-h3 --model-dir /models/minimax-h3 --tokens-file prompt.tokens --out clip
b70 video --model ltx-2.5 --model-dir /models/ltx-2.5 --tokens-file prompt.tokens --out clip --devices 0,1,2,3
```

Add `--dry-run` to see the full command without running it. With six cards, `--duet` makes two MiniMax-H3
clips at a time on each pair. `--vae-bf16` speeds up the last step with a tiny loss in picture accuracy.
[Release notes](docs/release-notes/arcane-v2.7.1-universal.md) · [Video speeds](#video)

## Choose a quality mode

Use `--quality` with `b70 run` or `b70 serve`. Lossless compares against plain decoding of the **same checkpoint and quantization**. Changing the weights changes the reference.

| Mode | KV cache | Effect on output |
| --- | --- | --- |
| **Lossless** · `--quality lossless` | Full FP16 | Default. The unchanged target verifies draft tokens using strict arithmetic. Use this mode for exact-token comparisons. |
| **Balanced** · `--quality balanced` | Usually Q8_0 | Lossy. Many models reduce cache memory. Glimmer 1.5, DeepSeek 1214 and Inkling retain FP16 KV. Other changes to arithmetic can affect output. |
| **Speed** · `--quality speed` | As in Balanced | Lossy. Qwen4 can relax draft acceptance or prune experts. DeepSeek 1214 defaults to keeping five of six routed experts with `DSpark p_min=0.30`. The Glimmer CLI falls back to Balanced. |

Use `--strict-quality` to reject a fallback. Check `mode` and `kv` at `/health` for the effective settings.

## Intel Arc Pro B70 benchmarks

Speeds are in tokens per second, and a token is about three quarters of a word. **Reading** is how fast the model takes in
your prompt. **Writing** is how fast it answers. Each group below used its own prompts and
builds, so compare numbers within a group and not across groups.

### Video

MiniMax-H3 was measured for v2.7.1 and LTX 2.5 for v2.7.

| Model | Cards | Weights | What it made | Time |
| --- | ---: | --- | --- | ---: |
| [MiniMax-H3](results/minimax-h3-duet-wave62.md) | 6 | Pruned BF16, INT8 text encoder | 960×544, 124 frames, stereo sound, 50 steps | **170.87 s per clip**, six clips at once |
| [LTX 2.5](docs/release-notes/arcane-v2.7-universal.md) | 4 | BF16, distilled | 256×256, 145 frames, stereo sound | **4.95 s**. ComfyUI took 5.24 s on the same cards |

The optional `--vae-bf16` decoder for MiniMax-H3 ran that step 2.55 times as fast on two cards. Its picture
is not identical (66.14 dB PSNR). [How we checked](results/wave63-minimax-vae-bf16-dblaze-v4.md)

### [Prefill and decode speeds](https://neural.download/#recent-benchmarks)

Source builds tested December 27 and 28, 2026, with one chat at a time. **Prefill** is how fast the model reads your
prompt. **Decode** is how fast it writes. Lossless gives the same words these weights give without our shortcuts.
Balanced is faster, but answers can change. All speeds are in tokens/s.

**Muse Glimmer 1.5 30B on one B70.** Weights: UD-Q5_K_XL. Draft: DFlash-2 Q4_K_M. [Test details](results/muse-glimmer-1x-3quant-scorecard.md)

| Test | Lossless | Balanced |
| --- | ---: | ---: |
| Prefill, 8K prompt | 784.3 | 1,953.6* |
| Prefill, 262K prompt | 469.5 | 962.0* |
| Decode with draft, 12 short prompts | 55.5 | 128.6 |
| Decode without draft, 8K prompt | 23.8 | 24.7* |
| Decode without draft, 262K prompt | 12.1 | 19.0* |

\* Uses 8-bit memory (Q8_0 KV). The other numbers use full 16-bit KV.

**DeepSeek V4.1 Flash 1214 on six B70s.** Weights: UD-IQ2_XXS (about 2-bit) with MXFP8 Engram. Draft: DSpark Q8_0, up to
five tokens at a time. Full 16-bit KV in both modes. Test details: [prefill](results/deepseek41-wave49.md), [decode](results/deepseek41-wave33.md)

| Test | Lossless | Balanced |
| --- | ---: | ---: |
| Prefill, 2K prompt | 476.9 | 2,580.5 |
| Prefill, 8K prompt | 645.8 | 3,485.0 |
| Decode with draft, code | 62.9 | 93.1 |
| Decode with draft, math | 89.6 | 141.2 |
| Decode with draft, prose | 56.3 | 87.0 |

In Lossless mode, the first token of a 2K prompt took [4.29 seconds](data/inference-results/c660787d9475eeade0a3132d88aa0f49131f22ac85b714ef3ec6fe6e9600a90c.json).
Decode speed depends on how often the draft guesses right. The [12-task test](#glimmer-15-and-deepseek-flash-1214) below also shows speeds without it.

**Also new in source builds**

- **Muse Glimmer 1.5, very long prompts:** with UD-Q4_K_XL and 4-bit KV in Balanced mode, it read a 262K-token prompt at
  [909.4 tokens/s](results/muse-glimmer-1x-wave2au.md).
- **LFM2.5 24B-A2B:** a DSpark draft raised writing from 143.9 to
  [165.5 tokens/s](results/lfm25-dspark-wave67.md) on 2K prompts, in Lossless mode with the same answers. On a 16K prompt it was
  slower than no draft, 59.4 against 88.7. The draft's license allows personal research and evaluation only.

### Glimmer 1.5 and DeepSeek Flash 1214 on 12 tasks

<a id="glimmer-15-and-deepseek-flash-1214"></a>

**Source build · <!-- ARCANE_LIVE_DATA:START /native/date_utc -->2026-12-20<!-- ARCANE_LIVE_DATA:END --> UTC.** One chat at a time on 32 GiB B70s in Lossless mode. We ran the same
[12 tasks](repro/gemma4-26b-a4b-q8-b70/realistic-suite-v1.json) with the main model alone, then with a draft helper.

<!-- ARCANE_LIVE_DATA:START native -->
| Model and weights | B70s | Read 512 | First token | Target only | 1st 100 | Full reply | Gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Muse Glimmer 1.5 30B · INT4 Q4_K](data/2026-12-20-glimmer-lossless/muse_1_suite.json) | 1 | [488.1](data/2026-12-20-glimmer-lossless/muse_1_quality.json) | 1,049 ms | 31.54 | 63.19 | 48.51 | +100.4% |
| [Muse Glimmer 1.5 30B · INT4 Q4_K](data/2026-12-20-glimmer-lossless/muse_2_suite.json) | 2 | [719.0](data/2026-12-20-glimmer-lossless/muse_2_quality.json) | 712 ms | 48.45 | 100.28 | 76.89 | +107.0% |
| [Muse Glimmer 1.5 30B · INT4 Q4_K](data/2026-12-20-glimmer-lossless/muse_4_suite.json) | 4 | [901.7](data/2026-12-20-glimmer-lossless/muse_4_quality.json) | 568 ms | 66.36 | 131.92 | 101.94 | +98.8% |
| [DeepSeek V4.1 Flash 1214 · UD-IQ2_XXS](data/2026-12-19-arcane-lossless/iq2_6_suite.json) | 6 | [234.9](data/2026-12-19-arcane-lossless/iq2_6_quality.json) | 2,180 ms | 32.26 | 48.55 | 45.91 | +50.5% |
<!-- ARCANE_LIVE_DATA:END -->

Rates are in tokens/s. **Read 512** and **First token** use a separate 512-token prompt. **1st 100** covers the first 100
tokens of a reply and **Full reply** covers all of it. Thinking and control tokens count. Loading the model does not.

<details>
<summary>Settings and limits for this test</summary>

Greedy decoding, FP16 KV, no prompt reuse. Glimmer used low reasoning effort and DFlash-2 at depth 3. DeepSeek used chat mode without thinking, DSpark at depth 5 and MXFP8 Engram. Glimmer was measured again on 20 December on a faster engine, with every output token, stop and draft count identical to the 19 December run. The DeepSeek row is from 19 December. **1st 100** is the median of six task-class medians averaged across two runs. The timer excludes model loading, tokenization and HTTP. Lossless results for DeepSeek layouts that stream experts from system RAM or NVMe are [held](results/2026-12-19-glimmer-deepseek.md#checks) while a fault is investigated.

</details>

[Commands and full results](results/2026-12-19-glimmer-deepseek.md) · [What made it faster](results/2026-12-19-glimmer-deepseek.md#what-the-optimizations-changed) · [Build from source](arcane/README.md#from-this-checkout)

<a id="code-swarm-charts"></a>

### Six cards, many requests at once

Total writing speed for everyone sharing a six-card server. These tests differ in prompts and
settings, so they do not show which model is faster.

| Model and layout | Requests at once | Lossless | Balanced (lossy) | Test |
| --- | ---: | ---: | ---: | --- |
| Qwen4 XeBit4, six one-card copies, shared 2K prompt | 192 | — | **3,330.8** | [Report](results/code-swarm-wave25n.md) |
| Qwen4 XeBit4, six copies, every prompt different, DFlash-2 | 48 | — | **1,432.6** | [Report](results/code-swarm-wave27e.md) |
| Qwen4 UD-Q4_K_XL, six copies, every prompt different, DFlash-2 | 48 | — | **1,399.8** | [Report](results/code-swarm-wave27e.md) |
| DeepSeek V4.1 Flash 1214 UD-IQ2_XXS, one copy, shared 2K prompt | 32 / 64 | **73.5** | **262.4** | [Report](results/code-swarm-wave25n.md) |
| DeepSeek V4.1 Flash 1214 UD-IQ2_XXS, one copy, compressed 4-bit memory | 128 | — | **1,205 to 1,248.6** | [Report](results/deepseek41-wave38.md) |

![Selected six-card writing and reading speeds for Qwen4, Inkling-2-Mini and DeepSeek V4.1 Flash 1214](docs/assets/arcane-six-b70-code-swarm-selected.svg)

![One-user writing speed and fresh prompt reading speed across Arcane models on B70 cards](docs/assets/arcane-v2.5-b70-single-decode-prefill-chart.png)

### DeepSeek V4.1 Flash 1214 on one to six cards

This 748B model fits on six cards at UD-IQ2_XXS. With fewer cards it keeps part of itself in system RAM and on
an NVMe drive, so it still runs but slows down. Writing speeds are for one user with an 8K window,
averaged over code, math and prose. They are **warm** runs. The first run is slower while the engine learns which parts to keep on
the cards: in a [later test](docs/release-notes/arcane-v2.3k-deepseek41-1214-prob64-ddtree-receipts.json), a first run on four cards wrote 30.0 tokens/s.

| B70 cards | 6 | 5 | 4 | 3 | 2 | 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lossless, tokens/s | 67.8 | 59.0 | 54.2 | 21.9 | 9.25 | 3.91 (code only) |
| Balanced (lossy), tokens/s | 107.5 | 83.2 | 66.4 | 23.8 | 9.36 | — |

[Two, four and six cards](docs/release-notes/arcane-v2.2v-deepseek41-offload-velocity-receipts.json) ·
[One, three and five cards](docs/release-notes/arcane-v2.2w-deepseek41-stage3-formats-ep135-asym-503-508-receipts.json) ·
[UD-Q3_K_XL on four and six cards](docs/release-notes/arcane-v2.3a-deepseek41-1214-ud-q3-k-xl-live-6x-4x-receipts.json) ·
[GSQ-RCO-IQ2_XXS on six cards](docs/release-notes/arcane-v2.1n-deepseek41-1214-q5k-dual-shexp-v6-video-nostdin-receipts.json)

<details>
<summary>Longer windows and compressed memory on six cards</summary>

These v2.6 tests used Balanced mode, which is lossy. Each row read one prompt with no draft (`--spec 0`) and `--kv fp4`,
which shrinks the KV part of memory to 890 bytes per token, 3.60 times smaller. The model found the hidden
code each time. **The window was set to the size shown, but the prompts were shorter.**

| Window set | Prompt used | Reading | Writing | Free memory per card |
| --- | ---: | ---: | ---: | ---: |
| 256K | 65,584 tokens | 3,030.3 | 29.19 | 4.95 GiB |
| 512K | 32,816 tokens | 2,958.6 | 25.98 | 4.89 GiB |
| 1M | 16,432 tokens | 2,765.6 | 30.02 | 4.71 GiB |

With 16-bit KV, Balanced mode read a 4K prompt at 2,666 tokens/s and an 8K prompt at 2,976. Lossless read a 4K prompt at 487.5.
[v2.6 release notes](docs/release-notes/arcane-v2.6-universal.md) · [Six-card report](results/deepseek41-wave38.md)

</details>

<details>
<summary>Windows and integrated graphics</summary>

The [Windows 265K tests](arcane/tests/xe_lpg_265k/README.md) cover short text and memory checks for Qwen4, Gemma and Muse on
the graphics built into a Core Ultra 7 265K. They are experiments with a source build. In a
[long-prompt test](notes/windows-xe-lpg/2026-12-27-qwen4-32k.md), Qwen4 took nearly 18 minutes to read 32,760
tokens. It found the answer, but one of 29 CPU checks differed. The
[checkpoint explorer](https://mlbottleneck.com/checkpoints.html#desktop) compares saved Desktop measurements.

</details>

### Earlier release measurements

**Arcane v2.0-universal · Lossless · single-user writing speed in tokens/s**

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
Qwen4 BF16. See the [benchmark script](scripts/bench_arcane_v16_chart_sweep.py)
for the exact drafts and flags.

![Qwen4-35B-A3B with DFlash-2. Blue shows Lossless decode, orange and green show the two lossy modes.](docs/assets/arcane-v2.0-b70-qwen4-chart-qwen4-35b-a3b-dflash-2.png)

[Per-prompt measurements](docs/release-notes/arcane-v2.0-sweep-receipts.json) · [previous v2.0 sweep notes](docs/release-notes/arcane-v2.0-universal.md) · [previous v2.1 notes](docs/release-notes/arcane-v2.1-universal.md) · [v2.3 release notes](docs/release-notes/arcane-v2.3-universal.md) · [Lab scoreboard](results/scoreboard.md)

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

## Build and contribute

Start with [CPU-only tests](CONTRIBUTING.md#cpu-only-checks) on a machine with Python 3, Git and a C++20 compiler. For engine work, choose a build from the repository root with Intel oneAPI installed.

```bash
source /opt/intel/oneapi/setvars.sh
bash arcane/scripts/build_dev.sh  # portable spir64 for quick iteration
B70_REUSE_OBJ=1 bash arcane/scripts/build.sh arcane/build/b70_engine  # B70 validation
```

The [eight translation units](arcane/ARCHITECTURE.md#dispatch-and-translation-units) let the B70 build reuse unchanged model code. Follow the [developer workflow](CONTRIBUTING.md#develop-arcane) to check kernels and [try your build with the CLI](arcane/README.md#use-your-build-with-b70).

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
- **Inkling-2-Mini** · [Quickstart](archive/own-xpu-runtime-legacy/inkling2/QUICKSTART.md) · [Recipe](repro/inkling-2-mini-iq4xs-ownrt-b70/README.md) · [Scoreboard](archive/own-xpu-runtime-legacy/inkling2/SCOREBOARD.md) · [Negative results](archive/own-xpu-runtime-legacy/inkling2/DO-NOT-REPEAT.md)
- **Other text benchmarks** · [Qwen3.5 4B W4A16](repro/qwen35-4b-w4a16-b70/README.md) · [Qwen3.8 27B INT4](repro/qwen38-27b-autoround-int4-b70/README.md) · [Flash-Next startup](archive/own-xpu-runtime-legacy/research/aot-tp-2026-10-31/RESULT.md) · [Gemma 4 26B Q8](repro/gemma4-26b-a4b-q8-b70-125tps-20260701/README.md)
- **DeepSeek V4.1 Flash** · [Six-card run](archive/own-xpu-runtime-legacy/data/dsv41-bringup-20261109/round19-serve/t135-summary.txt) · [Server](https://github.com/steveseguin/deepseek-v4.1-flash-b70)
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
